# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
DRAM Streaming Matmul with Compressed Weights - Tests

Tests the combined DRAM streaming + compressed tensor matmul where:
- Input A is REPLICATED on compute cores (each core has full [M, K])
- Input B (compressed weights) is WIDTH_SHARDED in DRAM with mixed BFP formats
- Output is WIDTH_SHARDED in L1 on compute cores

Key difference from test_matmul_custom_compressed.py (L1 version):
B lives in DRAM and is streamed in variable-size subblocks.
"""

import numpy as np
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3_b1.compressed_tensor import CompressedTensor, CompressedTensorAssigner
from models.demos.deepseek_v3_b1.micro_ops.dram_streaming_matmul_compressed.op import DRAMStreamingMatmulCompressed
from models.demos.deepseek_v3_b1.tests.unit_tests.test_dram_streaming_matmul import shuffle_tensor_tiles
from models.demos.deepseek_v3_b1.tests.unit_tests.test_eltwise_add_compressed import scale_tiles_for_mixed_formats


def pad_to_dram_banks(num, tile_w, lcm):
    """Pad number to be aligned with DRAM banks."""
    remainder = num % lcm
    if remainder == 0:
        return num
    return num + (lcm - remainder)


def _run_dram_matmul_custom_compressed(
    device,
    M,
    K,
    N,
    formats,
    subblock_k=None,
    cores_per_bank=1,
    threshold=0.993,
    pcc_threshold=0.98,
):
    """Helper: run DRAM streaming compressed A @ decompress(B_compressed).

    B [K, N] is WIDTH_SHARDED in DRAM across DRAM banks.
    A [M, K] is replicated on compute cores.
    Output [M, N] is WIDTH_SHARDED on compute cores.
    """
    tile_w = 32

    # Get DRAM bank grid and compute cores
    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)
    assert (
        num_banks == device.dram_grid_size().x
    ), f"num_banks ({num_banks}) != dram_grid_size ({device.dram_grid_size().x})"

    # Build expanded compute core list: primary + partner cores
    compute_cores_list = []
    for primary_core in primary_cores_list:
        for offset in range(cores_per_bank):
            compute_cores_list.append(ttnn.CoreCoord(primary_core.x + offset, primary_core.y))
    num_cores = len(compute_cores_list)

    # Pad N to align with DRAM banks (total N per bank must be divisible by cores_per_bank)
    n_padded = pad_to_dram_banks(N, tile_w, tile_w * num_banks * cores_per_bank)
    per_core_N = n_padded // (num_banks * cores_per_bank)

    logger.info(
        f"DRAM compressed matmul: M={M}, K={K}, N={N}, n_padded={n_padded}, "
        f"per_core_N={per_core_N}, num_cores={num_cores}, cores_per_bank={cores_per_bank}"
    )

    Kt = K // tile_w
    if subblock_k is None:
        # Default: use K/4 for large K, full K for small K
        if Kt > 8:
            subblock_k = Kt // 4
        else:
            subblock_k = Kt
    # Ensure subblock_k is even
    if subblock_k % 2 != 0:
        subblock_k = max(2, subblock_k - 1)
    assert Kt % subblock_k == 0, f"Kt ({Kt}) must be divisible by subblock_k ({subblock_k})"
    num_subblocks_k = Kt // subblock_k

    logger.info(f"Kt={Kt}, subblock_k={subblock_k}, num_subblocks_k={num_subblocks_k}")

    # Build CoreRangeSet for compute cores
    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in compute_cores_list]
    )

    # Create test data
    torch.manual_seed(0)
    torch_a = torch.randn((M, K), dtype=torch.bfloat16)
    torch_b = torch.randn((K, n_padded)).float()
    scale_tiles_for_mixed_formats(torch_b, formats)

    # Shuffle torch_b to column-major tile order within each DRAM shard.
    # DRAM streaming reads K tiles contiguously per N column, but ttnn stores
    # tiles row-major. Pre-shuffling ensures the compressed data in DRAM is in
    # the order the kernel expects.
    torch_b_shuffled = shuffle_tensor_tiles(torch_b, tile_w, num_banks)

    # Create CompressedTensor in DRAM from the shuffled tensor
    bfp0_mae = 1e-3 if "bfp0" in formats else 0.01
    assigner = CompressedTensorAssigner(metric="pcc", threshold=threshold, formats=formats, bfp0_mae_threshold=bfp0_mae)

    # DRAM bank grid for B tensor
    dram_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(device.dram_grid_size().x - 1, device.dram_grid_size().y - 1),
            )
        ]
    )
    total_N_per_bank = per_core_N * cores_per_bank
    b_shard_spec = ttnn.ShardSpec(dram_grid, [K, total_N_per_bank], ttnn.ShardOrientation.ROW_MAJOR)
    b_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, b_shard_spec)

    ct = CompressedTensor.from_torch(torch_b_shuffled, assigner, device=device, memory_config=b_mem_config)

    logger.info(f"DRAM compressed B: {ct}")
    logger.info(f"Tile counts: {ct.tile_counts}")

    # Verify all requested formats are used
    counts = ct.tile_counts
    for fmt in formats:
        assert counts.get(fmt, 0) > 0, f"Expected tiles with format {fmt}, got counts: {counts}"

    # Golden: A @ B (original unshuffled, unquantized)
    # PCC threshold accounts for BFP quantization error.
    torch_expected = (torch_a.float() @ torch_b.float()).bfloat16()

    # Input A — replicated: HEIGHT_SHARD so each compute core gets [M, K]
    a_tile = ttnn.Tile([M, tile_w])
    torch_a_replicated = torch_a.repeat(num_cores, 1)  # [M*num_cores, K]
    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR)
    a_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec)
    ttnn_a = ttnn.from_torch(
        torch_a_replicated,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=a_mem_config,
        tile=a_tile,
    )

    # Output — WIDTH_SHARDED on compute cores
    out_tile = ttnn.Tile([M, tile_w])
    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N], ttnn.ShardOrientation.ROW_MAJOR)
    out_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec)
    ttnn_output = ttnn.from_torch(
        torch.zeros((M, n_padded), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=out_mem_config,
        tile=out_tile,
    )

    # Run DRAM streaming compressed matmul
    ttnn_result = DRAMStreamingMatmulCompressed.op(
        ttnn_a,
        ct,
        ttnn_output,
        subblock_k=subblock_k,
        cores_per_bank=cores_per_bank,
    )

    output_torch = ttnn.to_torch(ttnn_result)
    # Slice to original N if padded
    if n_padded != N:
        output_torch = output_torch[..., :N]
        torch_expected = torch_expected[..., :N]

    assert (
        output_torch.shape == torch_expected.shape
    ), f"Shape mismatch: got {output_torch.shape}, expected {torch_expected.shape}"

    passing, pcc_message = comp_pcc(torch_expected, output_torch, pcc_threshold)
    logger.info(pcc_message)
    assert passing, pcc_message


# --- Basic tests ---


def test_dram_matmul_compressed_small_bfp8(device):
    """[1, 64] x [64, N_padded], bfp8 only. K=2 tiles."""
    _run_dram_matmul_custom_compressed(device, 1, 64, 64, formats=["bfp8"], subblock_k=2)


def test_dram_matmul_compressed_multi_n_bfp8(device):
    """[1, 128] x [128, N_padded], bfp8 only. Kt=4, single subblock, multi-N columns."""
    _run_dram_matmul_custom_compressed(device, 1, 128, 256, formats=["bfp8"], subblock_k=4)


def test_dram_matmul_compressed_multi_subblock_bfp8(device):
    """[1, 128] x [128, 64], bfp8 only. Kt=4, subblock_k=2, 2 subblocks, single N column."""
    _run_dram_matmul_custom_compressed(device, 1, 128, 256, formats=["bfp8"], subblock_k=2)


def test_dram_matmul_compressed_bfp8(device):
    """[1, 7168] x [7168, 2048], bfp8 only. DeepSeek shape."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp8"])


def test_dram_matmul_compressed_mixed(device):
    """[1, 7168] x [7168, 2048], mixed bfp8+bfp4."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp8", "bfp4"])


def test_dram_matmul_compressed_reversed_shape(device):
    """[1, 2048] x [2048, 7168], bfp8+bfp4. Transposed DeepSeek shape."""
    _run_dram_matmul_custom_compressed(device, 1, 2048, 7168, formats=["bfp8", "bfp4"])


# --- Multi-core per bank tests ---


def test_dram_matmul_compressed_2cores_small_bfp8(device):
    """[1, 64] x [64, N_padded], bfp8 only, 2 cores per bank."""
    _run_dram_matmul_custom_compressed(device, 1, 64, 64, formats=["bfp8"], subblock_k=2, cores_per_bank=2)


def test_dram_matmul_compressed_2cores_bfp4(device):
    """[1, 7168] x [7168, 2048], bfp4 only, 2 cores per bank."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp4"], cores_per_bank=2)


def test_dram_matmul_compressed_2cores_mixed(device):
    """[1, 7168] x [7168, 2048], mixed bfp4+bfp2, 2 cores per bank."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp4", "bfp2"], cores_per_bank=2)


def test_dram_matmul_compressed_4cores_bfp4(device):
    """[1, 7168] x [7168, 2048], bfp4 only, 4 cores per bank."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp4"], cores_per_bank=4)


def test_dram_matmul_compressed_4cores_mixed(device):
    """[1, 7168] x [7168, 2048], mixed bfp4+bfp2, 2 cores per bank."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp4", "bfp2"], cores_per_bank=4)


def test_dram_matmul_compressed_4cores_mixed_bfp024(device):
    """[1, 7168] x [7168, 2048], mixed bfp4+bfp2, 2 cores per bank."""
    _run_dram_matmul_custom_compressed(device, 1, 7168, 2048, formats=["bfp4", "bfp2", "bfp0"], cores_per_bank=4)


# --- BSPM integration tests ---


def test_dram_matmul_bspm_direct(device):
    """[1, 7168] x [7168, 2048] using CompressedTensor.from_bspm() with real BSPM assignment.

    Tests the BSPM assignment → packed representation → DRAMStreamingMatmulCompressed path
    at R1 expert gate_proj shape using layer 4 expert 0 codes.

    Requires BSPM_DIR env var pointing to BitSculpt results root.
    """
    import os
    from pathlib import Path

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        import pytest

        pytest.skip("BSPM_DIR not set")

    from models.demos.deepseek_v3_b1.compressed_tensor.bspm_loader import load_bspm_for_expert

    bspm_path = Path(bspm_dir) / "deepseek-r1-0528" / "layer_4" / "precision_eval" / "precision_map_B_3.5.bspm"
    if not bspm_path.exists():
        import pytest

        pytest.skip(f"BSPM file not found: {bspm_path}")

    M, K, N = 1, 7168, 2048
    tile_w = 32
    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)

    n_padded = pad_to_dram_banks(N, tile_w, tile_w * num_banks)
    per_core_N = n_padded // num_banks

    assignment = load_bspm_for_expert(
        str(bspm_path), expert_idx=0, proj_idx=0, tile_rows=K // tile_w, tile_cols=N // tile_w
    )
    # Pad assignment columns if n_padded > N
    if n_padded > N:
        pad_cols = (n_padded - N) // tile_w
        assignment = np.pad(assignment, ((0, 0), (0, pad_cols)), constant_values=1)  # pad with bfp4

    torch.manual_seed(0)
    torch_a = torch.randn((M, K), dtype=torch.bfloat16)
    torch_b = torch.randn((K, n_padded)).float()

    # Shuffle for DRAM column-major tile order (same as existing tests)
    torch_b_shuffled = shuffle_tensor_tiles(torch_b, tile_w, num_banks)

    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in primary_cores_list]
    )
    dram_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0), ttnn.CoreCoord(device.dram_grid_size().x - 1, device.dram_grid_size().y - 1)
            )
        ]
    )
    b_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [K, per_core_N], ttnn.ShardOrientation.ROW_MAJOR),
    )

    ct = CompressedTensor.from_bspm(torch_b_shuffled, assignment, device=device, memory_config=b_mem_config)
    logger.info(f"BSPM tile counts: {ct.tile_counts}")
    assert ct.tile_counts.get("bfp4", 0) > 0, "Expected bfp4 tiles from BSPM assignment"
    low_p = ct.tile_counts.get("bfp2", 0) + ct.tile_counts.get("bfp0", 0)
    assert low_p > 0, "Expected bfp2/bfp0 tiles from BSPM assignment at 3.5 b/e"

    torch_expected = (torch_a.float() @ torch_b.float()).bfloat16()

    num_cores = len(primary_cores_list)
    a_tile = ttnn.Tile([M, tile_w])
    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_a = ttnn.from_torch(
        torch_a.repeat(num_cores, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec),
        tile=a_tile,
    )
    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_output = ttnn.from_torch(
        torch.zeros((M, n_padded), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    Kt = K // tile_w
    subblock_k = Kt // 4 if Kt > 8 else Kt
    if subblock_k % 2 != 0:
        subblock_k = max(2, subblock_k - 1)

    ttnn_result = DRAMStreamingMatmulCompressed.op(ttnn_a, ct, ttnn_output, subblock_k=subblock_k)
    output_torch = ttnn.to_torch(ttnn_result)[..., :N]
    torch_expected = torch_expected[..., :N]

    passing, pcc = comp_pcc(torch_expected, output_torch, 0.90)
    logger.info(f"BSPM direct matmul PCC: {pcc}")
    assert passing, f"BSPM direct matmul PCC too low: {pcc}"


def test_dram_matmul_bspm_via_blitz(device):
    """[1, 7168] x [7168, 2048] via BlitzDecodeWeights(bspm_dir=...) full integration path.

    Tests: BlitzDecodeWeights(bspm_dir) → get_tt_moe_routed_expert_weights()
    → CompressedTensor.from_bspm() → DRAMStreamingMatmulCompressed.

    This is the first end-to-end hardware test of the real mixed-precision path
    (as opposed to the simulation path in convert_bspm_weights.py).

    Requires BSPM_DIR env var pointing to BitSculpt results root.
    """
    import os
    from pathlib import Path

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        import pytest

        pytest.skip("BSPM_DIR not set")

    bspm_path = Path(bspm_dir) / "deepseek-r1-0528" / "layer_4" / "precision_eval" / "precision_map_B_3.5.bspm"
    if not bspm_path.exists():
        import pytest

        pytest.skip(f"BSPM file not found: {bspm_path}")

    from models.demos.deepseek_v3_b1.blitz_decode_weights import BlitzDecodeWeights

    M, K, N = 1, 7168, 2048
    K_down, N_down = 2048, 7168
    tile_w = 32
    layer_idx = 4

    torch.manual_seed(0)
    gate_w = torch.randn(1, K, N).float()
    up_w = torch.randn(1, K, N).float()
    down_w = torch.randn(1, K_down, N_down).float()

    bdw = BlitzDecodeWeights(device, bspm_dir=Path(bspm_dir))
    gate_list, _, _ = bdw.get_tt_moe_routed_expert_weights(
        gate_w, up_w, down_w, layer_idx=layer_idx, move_to_device=True
    )

    ct = gate_list[0]
    assert isinstance(ct, CompressedTensor), f"Expected CompressedTensor, got {type(ct)}"
    logger.info(f"BlitzDecodeWeights BSPM tile counts: {ct.tile_counts}")
    assert ct.tile_counts.get("bfp4", 0) > 0, "Expected bfp4 tiles"
    low_p = ct.tile_counts.get("bfp2", 0) + ct.tile_counts.get("bfp0", 0)
    assert low_p > 0, "Expected bfp2/bfp0 tiles at 3.5 b/e"

    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)
    num_cores = len(primary_cores_list)
    n_padded = pad_to_dram_banks(N, tile_w, tile_w * num_banks)
    per_core_N = n_padded // num_banks

    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in primary_cores_list]
    )

    torch_a = torch.randn((M, K), dtype=torch.bfloat16)
    # Golden uses the original (unshuffled, unquantized) weight
    torch_expected = (torch_a.float() @ gate_w[0].float()).bfloat16()

    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_a = ttnn.from_torch(
        torch_a.repeat(num_cores, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )
    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_output = ttnn.from_torch(
        torch.zeros((M, n_padded), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    Kt = K // tile_w
    subblock_k = Kt // 4 if Kt > 8 else Kt
    if subblock_k % 2 != 0:
        subblock_k = max(2, subblock_k - 1)

    ttnn_result = DRAMStreamingMatmulCompressed.op(ttnn_a, ct, ttnn_output, subblock_k=subblock_k)
    output_torch = ttnn.to_torch(ttnn_result)[..., :N]
    torch_expected = torch_expected[..., :N]

    passing, pcc = comp_pcc(torch_expected, output_torch, 0.90)
    logger.info(f"BlitzDecodeWeights BSPM matmul PCC: {pcc}")
    assert passing, f"BlitzDecodeWeights BSPM matmul PCC too low: {pcc}"


def test_dram_matmul_bspm_down_proj(device):
    """[1, 2048] x [2048, 7168] via BlitzDecodeWeights — down-proj shape (proj_idx=2).

    The down projection has transposed K/N relative to gate/up (K_down=2048, N_down=7168).
    This test verifies BSPM assignment lookup for proj_idx=2 and the DRAM matmul at
    this shape. Requires BSPM_DIR env var.
    """
    import os
    from pathlib import Path

    import pytest

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        pytest.skip("BSPM_DIR not set")

    bspm_path = Path(bspm_dir) / "deepseek-r1-0528" / "layer_4" / "precision_eval" / "precision_map_B_3.5.bspm"
    if not bspm_path.exists():
        pytest.skip(f"BSPM file not found: {bspm_path}")

    from models.demos.deepseek_v3_b1.blitz_decode_weights import BlitzDecodeWeights

    M = 1
    K_gate, N_gate = 7168, 2048
    K_down, N_down = 2048, 7168
    tile_w = 32
    layer_idx = 4

    torch.manual_seed(0)
    gate_w = torch.randn(1, K_gate, N_gate).float()
    up_w = torch.randn(1, K_gate, N_gate).float()
    down_w = torch.randn(1, K_down, N_down).float()

    bdw = BlitzDecodeWeights(device, bspm_dir=Path(bspm_dir))
    _, _, down_list = bdw.get_tt_moe_routed_expert_weights(
        gate_w, up_w, down_w, layer_idx=layer_idx, move_to_device=True
    )

    ct = down_list[0]
    assert isinstance(ct, CompressedTensor), f"Expected CompressedTensor for down_proj, got {type(ct)}"
    logger.info(f"Down-proj BSPM tile counts: {ct.tile_counts}")
    assert ct.tile_counts.get("bfp4", 0) > 0, "Expected bfp4 tiles from BSPM"
    # Note: expert 0 layer 4 down_proj has all-bfp4 in this BSPM file; experts differ.
    # The test validates the code path (proj_idx=2), not a specific tile distribution.

    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)
    num_cores = len(primary_cores_list)
    n_padded = pad_to_dram_banks(N_down, tile_w, tile_w * num_banks)
    per_core_N = n_padded // num_banks

    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in primary_cores_list]
    )

    torch_a = torch.randn((M, K_down), dtype=torch.bfloat16)
    torch_expected = (torch_a.float() @ down_w[0].float()).bfloat16()

    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K_down], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_a = ttnn.from_torch(
        torch_a.repeat(num_cores, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )
    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_output = ttnn.from_torch(
        torch.zeros((M, n_padded), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    Kt = K_down // tile_w
    subblock_k = Kt // 4 if Kt > 8 else Kt
    if subblock_k % 2 != 0:
        subblock_k = max(2, subblock_k - 1)

    ttnn_result = DRAMStreamingMatmulCompressed.op(ttnn_a, ct, ttnn_output, subblock_k=subblock_k)
    output_torch = ttnn.to_torch(ttnn_result)[..., :N_down]
    torch_expected = torch_expected[..., :N_down]

    passing, pcc = comp_pcc(torch_expected, output_torch, 0.90)
    logger.info(f"Down-proj BSPM matmul PCC: {pcc}")
    assert passing, f"Down-proj BSPM matmul PCC too low: {pcc}"


def test_dram_matmul_bspm_fallback(device):
    """BlitzDecodeWeights(bspm_dir=...) falls back to uniform bfloat4_b when BSPM absent.

    Uses layer_idx=0 which has no BSPM file in the results directory (layer 0 is a
    dense layer, only MoE layers 3+ have BSPM). Verifies the returned tensor is a
    plain ttnn.Tensor (not CompressedTensor) and that it can be used as-is for compute.

    Requires BSPM_DIR env var pointing to a real BitSculpt results root.
    """
    import os
    from pathlib import Path

    import pytest

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        pytest.skip("BSPM_DIR not set")

    from models.demos.deepseek_v3_b1.blitz_decode_weights import BlitzDecodeWeights

    M, K, N = 1, 7168, 2048
    layer_idx = 0  # Dense layer — no BSPM file exists

    torch.manual_seed(0)
    gate_w = torch.randn(1, K, N).float()
    up_w = torch.randn(1, K, N).float()
    down_w = torch.randn(1, 2048, 7168).float()

    bdw = BlitzDecodeWeights(device, bspm_dir=Path(bspm_dir))
    gate_list, _, _ = bdw.get_tt_moe_routed_expert_weights(
        gate_w, up_w, down_w, layer_idx=layer_idx, move_to_device=True
    )

    t = gate_list[0]
    assert not isinstance(t, CompressedTensor), (
        f"Expected plain ttnn.Tensor fallback for layer {layer_idx}, got CompressedTensor. "
        "Check that no BSPM file exists for layer 0 in the BSPM_DIR."
    )
    assert isinstance(t, ttnn.Tensor), f"Expected ttnn.Tensor, got {type(t)}"
    assert t.dtype == ttnn.bfloat4_b, f"Fallback tensor should be bfloat4_b, got {t.dtype}"
    logger.info(f"Fallback gate tensor: dtype={t.dtype}, shape={t.shape}")


def test_dram_matmul_bspm_multi_expert(device):
    """3 experts via BlitzDecodeWeights — validates per-expert offset table (F1a).

    F1a replaces the old fixed-stride expert addressing with a per-expert byte offset
    table stored on BlitzDecodeWeights.expert_byte_offsets. This test allocates 3
    BSPM-compressed experts and checks:
      1. All experts are CompressedTensors with the expected mixed-precision tile distribution.
      2. Expert data tensors are allocated at monotonically increasing addresses.
      3. The offset table has the right shape, starts at 0, and is monotonically increasing.
      4. Offset table values match the actual DRAM address differences between experts.

    Requires BSPM_DIR env var.
    """
    import os
    from pathlib import Path

    import pytest

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        pytest.skip("BSPM_DIR not set")

    bspm_path = Path(bspm_dir) / "deepseek-r1-0528" / "layer_4" / "precision_eval" / "precision_map_B_3.5.bspm"
    if not bspm_path.exists():
        pytest.skip(f"BSPM file not found: {bspm_path}")

    from models.demos.deepseek_v3_b1.blitz_decode_weights import BlitzDecodeWeights

    num_experts = 3
    K_gate, N_gate = 7168, 2048
    K_down, N_down = 2048, 7168
    layer_idx = 4

    torch.manual_seed(0)
    gate_w = torch.randn(num_experts, K_gate, N_gate).float()
    up_w = torch.randn(num_experts, K_gate, N_gate).float()
    down_w = torch.randn(num_experts, K_down, N_down).float()

    bdw = BlitzDecodeWeights(device, bspm_dir=Path(bspm_dir))
    gate_list, up_list, down_list = bdw.get_tt_moe_routed_expert_weights(
        gate_w, up_w, down_w, layer_idx=layer_idx, move_to_device=True
    )

    assert len(gate_list) == num_experts
    assert len(up_list) == num_experts
    assert len(down_list) == num_experts

    # All gate experts should be CompressedTensors with BSPM tile distributions
    for i, ct in enumerate(gate_list):
        assert isinstance(ct, CompressedTensor), f"gate_list[{i}] expected CompressedTensor, got {type(ct)}"
        counts = ct.tile_counts
        assert counts.get("bfp4", 0) > 0, f"gate_list[{i}]: no bfp4 tiles"
        low_p = counts.get("bfp2", 0) + counts.get("bfp0", 0)
        assert low_p > 0, f"gate_list[{i}]: no bfp2/bfp0 tiles at 3.5 b/e"
        logger.info(f"gate_list[{i}] tile counts: {counts}")

    # Check DRAM addresses are monotonically increasing (experts do not overlap)
    gate_addrs = [gate_list[i].get_data_l1_address() for i in range(num_experts)]
    logger.info(f"Gate expert DRAM addresses: {gate_addrs}")
    for i in range(num_experts - 1):
        assert gate_addrs[i + 1] > gate_addrs[i], f"Expert addresses not increasing at i={i}"

    # Validate per-expert byte offset table (F1a)
    offsets = bdw.expert_byte_offsets.get((layer_idx, 0))  # proj_idx=0 is gate
    assert offsets is not None, "expert_byte_offsets not populated for (layer_idx=4, proj_idx=0)"
    assert offsets.shape == (num_experts,), f"Offset table shape {offsets.shape} != ({num_experts},)"
    assert offsets[0] == 0, f"offsets[0] must be 0, got {offsets[0]}"
    assert all(
        offsets[i + 1] > offsets[i] for i in range(num_experts - 1)
    ), f"Offset table not monotonically increasing: {offsets.tolist()}"
    logger.info(f"Gate expert byte offsets: {offsets.tolist()}")

    # Offset table must match actual DRAM address differences
    for i in range(num_experts - 1):
        expected_delta = int(offsets[i + 1]) - int(offsets[i])
        actual_delta = gate_addrs[i + 1] - gate_addrs[i]
        assert expected_delta == actual_delta, (
            f"Offset table mismatch at i={i}: expected delta {expected_delta}, " f"actual DRAM delta {actual_delta}"
        )
    logger.info("Offset table matches DRAM addresses — F1a validated")


def test_dram_matmul_bspm_cache_roundtrip(device, tmp_path):
    """BSPM CompressedTensor → save → load → matmul round-trip.

    Exercises the production weight caching path:
      BlitzDecodeWeights.get_tt_moe_routed_expert_weights()
        → save_routed_expert_weights()   (writes .tensorbin + _assignment.npy)
        → load_moe_routed_experts()      (reconstructs CompressedTensor via from_packed_data())
        → DRAMStreamingMatmulCompressed  (run matmul on loaded tensor)

    Verifies that save/load is lossless: PCC between matmul on original vs cached weights
    must be ≥ 0.999 (same quantized data, no re-quantization on load).

    Requires BSPM_DIR env var.
    """
    import os
    from pathlib import Path

    import pytest

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        pytest.skip("BSPM_DIR not set")

    bspm_path = Path(bspm_dir) / "deepseek-r1-0528" / "layer_4" / "precision_eval" / "precision_map_B_3.5.bspm"
    if not bspm_path.exists():
        pytest.skip(f"BSPM file not found: {bspm_path}")

    from models.demos.deepseek_v3_b1.blitz_decode_weights import BlitzDecodeWeights
    from models.demos.deepseek_v3_b1.prepare_weights import (
        MoERoutedExpertWeights,
        load_moe_routed_experts,
        save_routed_expert_weights,
    )

    M, K, N = 1, 7168, 2048
    tile_w = 32
    layer_idx = 4

    torch.manual_seed(0)
    gate_w = torch.randn(1, K, N).float()
    up_w = torch.randn(1, K, N).float()
    down_w = torch.randn(1, 2048, 7168).float()

    # Create BSPM-compressed expert weights
    bdw = BlitzDecodeWeights(device, bspm_dir=Path(bspm_dir))
    gate_list, up_list, down_list = bdw.get_tt_moe_routed_expert_weights(
        gate_w, up_w, down_w, layer_idx=layer_idx, move_to_device=True
    )

    ct_orig = gate_list[0]
    assert isinstance(ct_orig, CompressedTensor), f"Expected CompressedTensor, got {type(ct_orig)}"

    # Save to tmp_path
    routed = MoERoutedExpertWeights(
        routed_gate_proj=gate_list,
        routed_up_proj=up_list,
        routed_down_proj=down_list,
    )
    save_routed_expert_weights(routed, tmp_path, layer_idx=layer_idx, is_moe=True)

    # Verify assignment file was written alongside tensorbin
    assignment_path = tmp_path / f"layer_{layer_idx:03d}" / "experts" / "e_000" / "gate_proj_assignment.npy"
    assert assignment_path.exists(), f"Assignment .npy not saved: {assignment_path}"

    # Load back — should reconstruct CompressedTensor via from_packed_data()
    loaded = load_moe_routed_experts(tmp_path, device, layer_idx=layer_idx, num_experts=1)
    ct_loaded = loaded.routed_gate_proj[0]
    assert isinstance(ct_loaded, CompressedTensor), (
        f"Loaded tensor should be CompressedTensor, got {type(ct_loaded)}. "
        "Check that _load_expert_proj() detects _assignment.npy and calls from_packed_data()."
    )

    # Tile counts must be identical (same assignment)
    assert (
        ct_orig.tile_counts == ct_loaded.tile_counts
    ), f"Tile counts changed after round-trip: orig={ct_orig.tile_counts}, loaded={ct_loaded.tile_counts}"
    logger.info(f"Round-trip tile counts: {ct_loaded.tile_counts}")

    # Run matmul on both and compare outputs — should be identical (no re-quantization)
    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)
    num_cores = len(primary_cores_list)
    n_padded = pad_to_dram_banks(N, tile_w, tile_w * num_banks)
    per_core_N = n_padded // num_banks

    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in primary_cores_list]
    )

    torch_a = torch.randn((M, K), dtype=torch.bfloat16)

    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR)
    a_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec)
    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N], ttnn.ShardOrientation.ROW_MAJOR)
    out_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec)

    def _run_matmul(ct):
        ttnn_a = ttnn.from_torch(
            torch_a.repeat(num_cores, 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=a_mem,
            tile=ttnn.Tile([M, tile_w]),
        )
        ttnn_output = ttnn.from_torch(
            torch.zeros((M, n_padded), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=out_mem,
            tile=ttnn.Tile([M, tile_w]),
        )
        Kt = K // tile_w
        subblock_k = Kt // 4 if Kt > 8 else Kt
        if subblock_k % 2 != 0:
            subblock_k = max(2, subblock_k - 1)
        result = DRAMStreamingMatmulCompressed.op(ttnn_a, ct, ttnn_output, subblock_k=subblock_k)
        return ttnn.to_torch(result)[..., :N]

    out_orig = _run_matmul(ct_orig)
    out_loaded = _run_matmul(ct_loaded)

    # Same packed bytes → same output (PCC should be 1.0, allow tiny float rounding)
    passing, pcc = comp_pcc(out_orig, out_loaded, 0.999)
    logger.info(f"Cache round-trip PCC (orig vs loaded): {pcc}")
    assert passing, f"Cache round-trip PCC too low ({pcc}) — save/load may have re-quantized the data"


def test_dram_matmul_experts_compressed_synthetic(device):
    """Minimal 2-expert DRAMStreamingExpertsMatmulCompressed smoke test (no BSPM files).

    Uses uniform bfloat4_b on a small K=256, N=256 shape with subblock_k=4 so the
    triple-buffer pipeline wraps several times per expert.  This is the smallest
    config that exercises the inter-expert CB handoff and will deadlock if the
    dangling-slot bug (last-iteration cb_reserve_back) is present.
    """
    from models.demos.deepseek_v3_b1.micro_ops.dram_streaming_experts_matmul_compressed import (
        DRAMStreamingExpertsMatmulCompressed,
    )

    M, K, N = 1, 256, 256
    num_experts = 2
    tile_w = 32

    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)

    n_padded = pad_to_dram_banks(N, tile_w, tile_w * num_banks)
    per_core_N = n_padded // num_banks

    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in primary_cores_list]
    )
    dram_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(device.dram_grid_size().x - 1, device.dram_grid_size().y - 1),
            )
        ]
    )
    b_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [K, per_core_N], ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch.manual_seed(0)
    torch_a = torch.randn((M, K), dtype=torch.bfloat16)

    cts = []
    torch_bs = []
    Kt = K // tile_w  # 8
    Nt_per_core = per_core_N // tile_w
    for _ in range(num_experts):
        torch_b = torch.randn((K, n_padded)).float()
        torch_b_shuffled = shuffle_tensor_tiles(torch_b, tile_w, num_banks)
        # Uniform bfloat4_b assignment (code 1 = bfp4)
        assignment = np.ones((Kt, n_padded // tile_w), dtype=np.int32)
        ct = CompressedTensor.from_bspm(torch_b_shuffled, assignment, device=device, memory_config=b_mem_config)
        cts.append(ct)
        torch_bs.append(torch_b)

    # subblock_k=4 tiles → 2 subblocks per expert → per_expert_iterations = 2 * per_core_N/tile_w
    subblock_k = 4

    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_a = ttnn.from_torch(
        torch_a.repeat(num_banks, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N * num_experts], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_output = ttnn.from_torch(
        torch.zeros((M, n_padded * num_experts), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    ttnn_result = DRAMStreamingExpertsMatmulCompressed.op(ttnn_a, cts, ttnn_output, subblock_k=subblock_k)
    result_torch = ttnn.to_torch(ttnn_result)

    # The output is WIDTH_SHARDED with each core's shard holding per_core_N * num_experts
    # elements in expert-outer order: [E0 tiles, E1 tiles, ...] per core.  After assembly
    # the columns are interleaved by core:
    #   core k: cols [k*per_core_N*num_experts : (k+1)*per_core_N*num_experts]
    #     expert e: cols [k*per_core_N*num_experts + e*per_core_N : ... + (e+1)*per_core_N]
    # De-interleave: gather each expert's tiles from all cores.
    per_core_N_total = per_core_N * num_experts
    for e in range(num_experts):
        expert_parts = []
        for k in range(num_banks):
            col_start = k * per_core_N_total + e * per_core_N
            col_end = col_start + per_core_N
            expert_parts.append(result_torch[:, col_start:col_end])
        expert_out = torch.cat(expert_parts, dim=1)[:, :N]
        torch_expected = (torch_a.float() @ torch_bs[e][:, :N]).bfloat16()
        passing, pcc = comp_pcc(torch_expected, expert_out, 0.90)
        logger.info(f"Synthetic expert {e} PCC: {pcc}")
        assert passing, f"Synthetic expert {e} PCC too low: {pcc}"

    logger.info(f"DRAMStreamingExpertsMatmulCompressed synthetic: all {num_experts} experts pass")


def test_dram_matmul_bspm_experts_compressed(device):
    """3 BSPM experts via DRAMStreamingExpertsMatmulCompressed (F1b kernel).

    Creates 3 compressed experts from a real BSPM assignment (gate_proj shape,
    layer 4) and runs them through the multi-expert compressed kernel.
    Output is stacked [M, selected_k * N]; each per-expert slice is compared
    against the single-expert DRAMStreamingMatmulCompressed golden.

    Validates F1b: per-expert offset table CB drives variable-size DRAM addressing.

    Requires BSPM_DIR env var.
    """
    import os
    from pathlib import Path

    import pytest

    bspm_dir = os.environ.get("BSPM_DIR")
    if not bspm_dir:
        pytest.skip("BSPM_DIR not set")

    bspm_path = Path(bspm_dir) / "deepseek-r1-0528" / "layer_4" / "precision_eval" / "precision_map_B_3.5.bspm"
    if not bspm_path.exists():
        pytest.skip(f"BSPM file not found: {bspm_path}")

    from models.demos.deepseek_v3_b1.compressed_tensor.bspm_loader import load_bspm_for_expert
    from models.demos.deepseek_v3_b1.micro_ops.dram_streaming_experts_matmul_compressed import (
        DRAMStreamingExpertsMatmulCompressed,
    )

    M, K, N = 1, 7168, 2048
    num_experts = 3
    tile_w = 32

    primary_cores_list = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_banks = len(primary_cores_list)

    n_padded = pad_to_dram_banks(N, tile_w, tile_w * num_banks)
    per_core_N = n_padded // num_banks

    compute_core_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in primary_cores_list]
    )
    dram_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(device.dram_grid_size().x - 1, device.dram_grid_size().y - 1),
            )
        ]
    )
    b_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [K, per_core_N], ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch.manual_seed(42)
    torch_a = torch.randn((M, K), dtype=torch.bfloat16)

    cts = []
    torch_bs = []
    for expert_idx in range(num_experts):
        assignment = load_bspm_for_expert(
            str(bspm_path), expert_idx=expert_idx, proj_idx=0, tile_rows=K // tile_w, tile_cols=N // tile_w
        )
        if n_padded > N:
            pad_cols = (n_padded - N) // tile_w
            assignment = np.pad(assignment, ((0, 0), (0, pad_cols)), constant_values=1)

        torch_b = torch.randn((K, n_padded)).float()
        torch_b_shuffled = shuffle_tensor_tiles(torch_b, tile_w, num_banks)
        ct = CompressedTensor.from_bspm(torch_b_shuffled, assignment, device=device, memory_config=b_mem_config)
        cts.append(ct)
        torch_bs.append(torch_b)

    logger.info(f"Expert tile counts: {[ct.tile_counts for ct in cts]}")

    # Expert offsets must be monotonically increasing (variable shard sizes, no padding)
    base_addr = cts[0].data.buffer_address()
    expert_offsets = [int(ct.data.buffer_address()) - int(base_addr) for ct in cts]
    assert expert_offsets[0] == 0
    assert all(
        expert_offsets[i + 1] > expert_offsets[i] for i in range(num_experts - 1)
    ), f"Expert DRAM addresses not monotonically increasing: {expert_offsets}"
    logger.info(f"Expert byte offsets: {expert_offsets}")

    # Activation tensor — replicated on all compute cores
    a_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_a = ttnn.from_torch(
        torch_a.repeat(num_banks, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, a_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    # Output tensor: stacked per-expert results, shape [M, num_experts * n_padded]
    out_shard_spec = ttnn.ShardSpec(compute_core_grid, [M, per_core_N * num_experts], ttnn.ShardOrientation.ROW_MAJOR)
    ttnn_output = ttnn.from_torch(
        torch.zeros((M, n_padded * num_experts), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, out_shard_spec),
        tile=ttnn.Tile([M, tile_w]),
    )

    Kt = K // tile_w
    subblock_k = Kt // 4 if Kt > 8 else Kt
    if subblock_k % 2 != 0:
        subblock_k = max(2, subblock_k - 1)

    ttnn_result = DRAMStreamingExpertsMatmulCompressed.op(ttnn_a, cts, ttnn_output, subblock_k=subblock_k)
    result_torch = ttnn.to_torch(ttnn_result)  # [M, num_experts * n_padded]

    # De-interleave: each core's shard holds per_core_N * num_experts columns in expert-outer
    # order ([E0 tiles, E1 tiles, ...]).  Gather each expert's tiles from all cores.
    per_core_N_total = per_core_N * num_experts
    for e in range(num_experts):
        expert_parts = []
        for k in range(num_banks):
            col_start = k * per_core_N_total + e * per_core_N
            col_end = col_start + per_core_N
            expert_parts.append(result_torch[:, col_start:col_end])
        expert_out = torch.cat(expert_parts, dim=1)[:, :N]

        torch_expected = (torch_a.float() @ torch_bs[e][:, :N]).bfloat16()

        passing, pcc = comp_pcc(torch_expected, expert_out, 0.90)
        logger.info(f"Expert {e} PCC: {pcc}")
        assert passing, f"Expert {e} PCC too low: {pcc}"

    logger.info(f"DRAMStreamingExpertsMatmulCompressed: all {num_experts} experts pass")
