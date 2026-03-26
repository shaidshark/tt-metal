# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.sdpa.sdpa_test_utils import (
    fa_rand,
    get_chunk_size,
    nearest_n,
    nearest_pow_2,
)


# Share_cache must be part of compute_program_hash
@pytest.mark.timeout(600)
def test_share_cache_false_then_true_program_cache_distinct(device):
    device.enable_program_cache()
    device.clear_program_cache()

    b, nh, nkv, s, d = 1, 8, 1, 512, 64
    grid_size = (8, 4)
    grid = device.compute_with_storage_grid_size()
    if grid_size[0] > grid.x or grid_size[1] > grid.y:
        pytest.skip(f"Need compute grid at least {grid_size}, got {grid}")

    torch.manual_seed(42)
    dram = ttnn.DRAM_MEMORY_CONFIG
    padded_heads = nearest_pow_2(nearest_n(nh, n=32))
    scale = d**-0.5
    cur_pos = [min(127, s - 1)]
    k_chunk_size = get_chunk_size(cur_pos[0] + 1, s)

    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid_size,
        q_chunk_size=padded_heads,
        k_chunk_size=k_chunk_size,
        exp_approx_mode=False,
    )
    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    k = fa_rand(b, nkv, s, d)
    v = fa_rand(b, nkv, s, d)
    q = fa_rand(1, b, nh, d)

    tt_k = ttnn.as_tensor(k, device=device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_v = ttnn.as_tensor(v, device=device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_q = ttnn.as_tensor(
        q[:, :, :nh],
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram,
    )

    ttnn.transformer.scaled_dot_product_attention_decode(
        tt_q,
        tt_k,
        tt_v,
        is_causal=True,
        cur_pos=cur_pos,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram,
        share_cache=False,
    )
    assert (
        device.num_program_cache_entries() == 1
    ), f"Expected 1 cache entry after share_cache=False, got {device.num_program_cache_entries()}"

    ttnn.transformer.scaled_dot_product_attention_decode(
        tt_q,
        tt_k,
        tt_v,
        is_causal=True,
        cur_pos=cur_pos,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram,
        share_cache=True,
    )
    assert device.num_program_cache_entries() == 2, (
        "Expected a second program-cache entry when share_cache toggles (same B=1 K/V shapes). "
        f"Got {device.num_program_cache_entries()} — compute_program_hash may omit share_cache."
    )

    device.disable_and_clear_program_cache()
