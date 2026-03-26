# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# BUG #1: test_share_cache_false_then_true_program_cache_distinct
# BUG #2: test_cur_pos_list_values_change_program_cache_distinct
# BUG #3: test_attn_mask_dtype_bf16_then_bfp8_program_cache_distinct (minimal mask-only cache split)
# BUG #3: test_attn_mask_smaller_then_larger_seq_program_cache_distinct (short vs long seq + dtype probe)

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.sdpa.sdpa_test_utils import (
    comp_pcc,
    fa_rand,
    get_chunk_size,
    nearest_n,
    nearest_pow_2,
)


def test_mask_dtype_bf16_then_bfp8(device):
    """Same Q/K/V/program_config; only attn_mask dtype BF16 vs BFP8 (test_sdpa_decode_cache_hash.py::test_mask_dtype_bf16_then_bfp8)."""
    device.enable_program_cache()
    device.clear_program_cache()

    b, nh, nkv, s, d = 2, 8, 1, 1024, 64
    grid_size = (8, 4)
    grid = device.compute_with_storage_grid_size()
    if grid_size[0] > grid.x or grid_size[1] > grid.y:
        pytest.skip(f"Need compute grid at least {grid_size}, got {grid}")

    torch.manual_seed(20250322)

    padded_heads = nearest_pow_2(nearest_n(nh, n=32))
    dram = ttnn.DRAM_MEMORY_CONFIG
    q_dtype = ttnn.bfloat16
    kv_dtype = ttnn.bfloat8_b
    k_chunk_size = get_chunk_size(s // 4 + 1, s)
    scale = d**-0.5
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
    tt_k = ttnn.as_tensor(k, device=device, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    tt_v = ttnn.as_tensor(v, device=device, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, memory_config=dram)
    mask_torch = torch.bernoulli(torch.full((b, nh, 1, s), 0.25)) * torch.finfo(torch.float32).min
    q = fa_rand(1, b, nh, d)
    tt_q = ttnn.as_tensor(
        q[:, :, :nh],
        device=device,
        dtype=q_dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram,
    )

    q_s = q[:, :, :nh, :].permute(1, 2, 0, 3)
    k_s = k[:, :, :s, :]
    k_s = torch.cat([k_s[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
    v_s = v[:, :, :s, :]
    v_s = torch.cat([v_s[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
    m_s = mask_torch[:, :nh, :, :]
    ref = (
        torch.nn.functional.scaled_dot_product_attention(q_s, k_s, v_s, m_s, scale=scale, is_causal=False)
        .squeeze(2)
        .unsqueeze(0)
    )

    tt_mask_bf16 = ttnn.as_tensor(
        mask_torch.transpose(1, 2).contiguous(),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram,
    )
    out_bf16 = ttnn.transformer.scaled_dot_product_attention_decode(
        tt_q,
        tt_k,
        tt_v,
        is_causal=False,
        attn_mask=tt_mask_bf16,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram,
    )
    data_bf16 = ttnn.to_torch(out_bf16)[:, :, :nh, :]
    assert (
        device.num_program_cache_entries() == 1
    ), f"Expected 1 cache entry after first decode (BFLOAT16 mask), got {device.num_program_cache_entries()}"

    tt_mask_bfp8 = ttnn.as_tensor(
        mask_torch.transpose(1, 2).contiguous(),
        device=device,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=dram,
    )
    out_bfp8 = ttnn.transformer.scaled_dot_product_attention_decode(
        tt_q,
        tt_k,
        tt_v,
        is_causal=False,
        attn_mask=tt_mask_bfp8,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram,
    )
    data_bfp8 = ttnn.to_torch(out_bfp8)[:, :, :nh, :]
    assert device.num_program_cache_entries() == 2, (
        "BUG #3: expected 2 cache entries after BFLOAT8_B mask (compile-time mask dtype differs); "
        f"got {device.num_program_cache_entries()}. If 1, compute_program_hash likely omits full attn_mask — "
        "see transformer_sdpa_decode_audit.md Bug #3."
    )

    min_pcc = 0.97
    for label, tt_data in (("BFLOAT16 mask", data_bf16), ("BFLOAT8_B mask", data_bfp8)):
        ok, pcc = comp_pcc(ref, tt_data, min_pcc)
        assert ok, f"{label}: output vs PyTorch PCC failed ({pcc}); possible wrong cached program."

    device.disable_and_clear_program_cache()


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


# Operation_attributes.cur_pos must be in compute_program_hash when cur_pos_tensor is None.
@pytest.mark.timeout(600)
def test_cur_pos_list_values_change_program_cache_distinct(device):
    device.enable_program_cache()
    device.clear_program_cache()

    b, nh, nkv, s, d = 2, 8, 1, 512, 64
    grid_size = (8, 4)
    grid = device.compute_with_storage_grid_size()
    if grid_size[0] > grid.x or grid_size[1] > grid.y:
        pytest.skip(f"Need compute grid at least {grid_size}, got {grid}")

    torch.manual_seed(43)
    dram = ttnn.DRAM_MEMORY_CONFIG
    padded_heads = nearest_pow_2(nearest_n(nh, n=32))
    scale = d**-0.5

    cur_pos_a = [10, 20]
    cur_pos_b = [min(300, s - 1), min(310, s - 1)]
    max_pos = max(max(cur_pos_a), max(cur_pos_b))
    k_chunk_size = get_chunk_size(max_pos + 1, s)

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
        cur_pos=cur_pos_a,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram,
    )
    assert device.num_program_cache_entries() == 1, (
        f"Expected 1 cache entry after first causal decode (cur_pos={cur_pos_a}), "
        f"got {device.num_program_cache_entries()}"
    )

    ttnn.transformer.scaled_dot_product_attention_decode(
        tt_q,
        tt_k,
        tt_v,
        is_causal=True,
        cur_pos=cur_pos_b,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        memory_config=dram,
    )
    assert device.num_program_cache_entries() == 2, (
        "BUG #2: causal decode with cur_pos=list (no cur_pos_tensor) must not reuse cache when "
        f"cur_pos values change. Got {device.num_program_cache_entries()} entries; "
        "compute_program_hash may omit operation_attributes.cur_pos."
    )

    device.disable_and_clear_program_cache()


# attn_mask must contribute tensor shape (and dtype/layout), not a boolean "has mask".
@pytest.mark.timeout(600)
def test_attn_mask_smaller_then_larger_seq_program_cache_distinct(device):
    device.enable_program_cache()
    device.clear_program_cache()

    b, nh, nkv, d = 2, 8, 1, 64
    s_short, s_long = 128, 512
    grid_size = (8, 4)
    grid = device.compute_with_storage_grid_size()
    if grid_size[0] > grid.x or grid_size[1] > grid.y:
        pytest.skip(f"Need compute grid at least {grid_size}, got {grid}")

    torch.manual_seed(44)
    dram = ttnn.DRAM_MEMORY_CONFIG
    padded_heads = nearest_pow_2(nearest_n(nh, n=32))
    scale = d**-0.5
    q_dtype = ttnn.bfloat16
    kv_dtype = ttnn.bfloat8_b
    compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    def run_masked_decode(s: int):
        k_chunk_size = get_chunk_size(s // 4 + 1, s)
        program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid_size,
            q_chunk_size=padded_heads,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
        )
        k = fa_rand(b, nkv, s, d)
        v = fa_rand(b, nkv, s, d)
        q = fa_rand(1, b, nh, d)
        mask_torch = torch.bernoulli(torch.full((b, nh, 1, s), 0.25)) * torch.finfo(torch.float32).min

        tt_k = ttnn.as_tensor(k, device=device, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        tt_v = ttnn.as_tensor(v, device=device, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, memory_config=dram)
        tt_q = ttnn.as_tensor(
            q[:, :, :nh],
            device=device,
            dtype=q_dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dram,
        )
        tt_mask = ttnn.as_tensor(
            mask_torch.transpose(1, 2).contiguous(),
            device=device,
            dtype=q_dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dram,
        )
        out = ttnn.transformer.scaled_dot_product_attention_decode(
            tt_q,
            tt_k,
            tt_v,
            is_causal=False,
            attn_mask=tt_mask,
            scale=scale,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            memory_config=dram,
        )

        q_s = q[:, :, :nh, :].permute(1, 2, 0, 3)
        k_s = k[:, :, :s, :]
        k_s = torch.cat([k_s[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
        v_s = v[:, :, :s, :]
        v_s = torch.cat([v_s[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
        ref = (
            torch.nn.functional.scaled_dot_product_attention(
                q_s, k_s, v_s, mask_torch[:, :nh, :, :], scale=scale, is_causal=False
            )
            .squeeze(2)
            .unsqueeze(0)
        )
        tt_back = ttnn.to_torch(out)[:, :, :nh, :]
        return ref, tt_back

    ref_short, tt_short = run_masked_decode(s_short)
    ok_s, pcc_s = comp_pcc(ref_short, tt_short, 0.97)
    assert ok_s, f"Short-seq decode PCC too low ({pcc_s}); possible setup issue."
    assert device.num_program_cache_entries() == 1, (
        f"Expected 1 cache entry after short-seq masked decode (s={s_short}), "
        f"got {device.num_program_cache_entries()}"
    )

    ref_long, tt_long = run_masked_decode(s_long)
    assert device.num_program_cache_entries() == 2, (
        "BUG #3: longer attn_mask / KV seq must not reuse the short-seq cached program. "
        f"Got {device.num_program_cache_entries()} entries; compute_program_hash may omit full attn_mask."
    )
    ok, pcc = comp_pcc(ref_long, tt_long, 0.97)
    assert ok, f"Long-seq decode PCC too low ({pcc}); possible wrong cached program."

    device.disable_and_clear_program_cache()
