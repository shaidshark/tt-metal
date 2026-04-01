"""TTNN TurboQuant tests — run on a machine with Tenstorrent hardware.

Usage:
    # On a TTNN machine (Wormhole or Blackhole):
    PYTHONPATH=/path/to/tt-metal python turbo_quant/benchmarks/test_ttnn.py

    # With specific device:
    PYTHONPATH=/path/to/tt-metal python turbo_quant/benchmarks/test_ttnn.py --device-id 0

    # With specific bit-width:
    PYTHONPATH=/path/to/tt-metal python turbo_quant/benchmarks/test_ttnn.py --bits 2
"""

from __future__ import annotations

import argparse
import time
import torch
import sys

try:
    import ttnn
except ImportError:
    print("ERROR: ttnn not available. This test requires Tenstorrent hardware.")
    sys.exit(1)

from turbo_quant.ttnn_integration import (
    TTNNTurboQuantSetup,
    TTNNTurboQuantCache,
    turbo_quant_quantize,
    turbo_quant_dequantize,
    validate_against_cpu_reference,
)
from turbo_quant.quantizer import TurboQuantMSE


def test_setup_tensors(device, head_dim=128, bits=3):
    """Test that setup tensors are correctly pushed to device."""
    print("  test_setup_tensors...", end=" ", flush=True)

    setup = TTNNTurboQuantSetup(device, head_dim=head_dim, bits=bits)

    # Verify shapes
    rot_shape = ttnn.to_torch(setup.rotation).shape
    assert rot_shape == (1, 1, head_dim, head_dim), f"rotation shape: {rot_shape}"

    rot_t_shape = ttnn.to_torch(setup.rotation_t).shape
    assert rot_t_shape == (1, 1, head_dim, head_dim), f"rotation_t shape: {rot_t_shape}"

    # Verify rotation is orthogonal (Π @ Πᵀ ≈ I)
    rot_cpu = ttnn.to_torch(setup.rotation).squeeze().float()
    rot_t_cpu = ttnn.to_torch(setup.rotation_t).squeeze().float()
    identity = torch.eye(head_dim)
    orth_err = (rot_cpu @ rot_t_cpu - identity).abs().max().item()
    assert orth_err < 0.05, f"Orthogonality error too high: {orth_err}"  # BF16 precision

    setup.deallocate()
    print(f"PASS (orth_err={orth_err:.4f})")


def test_quantize_shapes(device, head_dim=128, bits=3):
    """Test that quantize produces correct output shapes."""
    print("  test_quantize_shapes...", end=" ", flush=True)

    setup = TTNNTurboQuantSetup(device, head_dim=head_dim, bits=bits)

    x = ttnn.from_torch(
        torch.randn(1, 8, 32, head_dim),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    indices, norms = turbo_quant_quantize(x, setup)

    idx_shape = ttnn.to_torch(indices).shape
    norm_shape = ttnn.to_torch(norms).shape

    assert idx_shape == (1, 8, 32, head_dim), f"indices shape: {idx_shape}"
    assert norm_shape == (1, 8, 32, 1), f"norms shape: {norm_shape}"

    # Verify indices are in valid range
    idx_cpu = ttnn.to_torch(indices).int()
    assert idx_cpu.min() >= 0, f"min index: {idx_cpu.min()}"
    assert idx_cpu.max() < (1 << bits), f"max index: {idx_cpu.max()}, expected < {1 << bits}"

    ttnn.deallocate(x)
    ttnn.deallocate(indices)
    ttnn.deallocate(norms)
    setup.deallocate()
    print(f"PASS (idx range: [{idx_cpu.min()}, {idx_cpu.max()}])")


def test_dequantize_shapes(device, head_dim=128, bits=3):
    """Test that dequantize produces correct output shapes."""
    print("  test_dequantize_shapes...", end=" ", flush=True)

    setup = TTNNTurboQuantSetup(device, head_dim=head_dim, bits=bits)

    x = ttnn.from_torch(
        torch.randn(1, 8, 32, head_dim),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    indices, norms = turbo_quant_quantize(x, setup)
    x_rec = turbo_quant_dequantize(indices, norms, setup)

    rec_shape = ttnn.to_torch(x_rec).shape
    assert rec_shape == (1, 8, 32, head_dim), f"reconstructed shape: {rec_shape}"

    # Verify no NaNs
    rec_cpu = ttnn.to_torch(x_rec).float()
    assert not torch.isnan(rec_cpu).any(), "NaN in reconstructed tensor"

    ttnn.deallocate(x)
    ttnn.deallocate(indices)
    ttnn.deallocate(norms)
    ttnn.deallocate(x_rec)
    setup.deallocate()
    print("PASS")


def test_roundtrip_quality(device, head_dim=128, bits=3):
    """Test that quantize → dequantize preserves signal (MSE within bounds)."""
    print(f"  test_roundtrip_quality (bits={bits})...", end=" ", flush=True)

    setup = TTNNTurboQuantSetup(device, head_dim=head_dim, bits=bits)

    torch.manual_seed(42)
    x_cpu = torch.randn(1, 8, 32, head_dim)

    x_device = ttnn.from_torch(x_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    indices, norms = turbo_quant_quantize(x_device, setup)
    x_rec = turbo_quant_dequantize(indices, norms, setup)

    x_rec_cpu = ttnn.to_torch(x_rec).float()
    mse = ((x_cpu - x_rec_cpu) ** 2).mean().item()

    # Expected MSE bounds (slightly higher than CPU due to BF16 precision)
    expected_mse = {1: 0.5, 2: 0.2, 3: 0.1, 4: 0.05}
    max_mse = expected_mse.get(bits, 0.5)
    assert mse < max_mse, f"MSE too high: {mse:.6f} > {max_mse}"

    ttnn.deallocate(x_device)
    ttnn.deallocate(indices)
    ttnn.deallocate(norms)
    ttnn.deallocate(x_rec)
    setup.deallocate()
    print(f"PASS (MSE={mse:.6f})")


def test_cpu_reference_match(device, head_dim=128, bits=3):
    """Test that TTNN results match CPU reference implementation."""
    print(f"  test_cpu_reference_match (bits={bits})...", end=" ", flush=True)

    results = validate_against_cpu_reference(
        device, head_dim=head_dim, bits=bits, seq_len=32, num_heads=8,
    )

    print(
        f"PASS (cosine={results['reconstruction_cosine']:.4f}, "
        f"index_match={results['index_match_pct']:.1f}%)"
        if results["passed"]
        else f"FAIL (cosine={results['reconstruction_cosine']:.4f}, "
        f"index_match={results['index_match_pct']:.1f}%)"
    )
    return results["passed"]


def test_monotonic_mse(device, head_dim=128):
    """Test that more bits → lower MSE (monotonicity)."""
    print("  test_monotonic_mse...", end=" ", flush=True)

    torch.manual_seed(42)
    x_cpu = torch.randn(1, 8, 32, head_dim)

    mse_values = {}
    for bits in [2, 3, 4]:
        setup = TTNNTurboQuantSetup(device, head_dim=head_dim, bits=bits)
        x_device = ttnn.from_torch(x_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        indices, norms = turbo_quant_quantize(x_device, setup)
        x_rec = turbo_quant_dequantize(indices, norms, setup)
        x_rec_cpu = ttnn.to_torch(x_rec).float()
        mse_values[bits] = ((x_cpu - x_rec_cpu) ** 2).mean().item()

        ttnn.deallocate(x_device)
        ttnn.deallocate(indices)
        ttnn.deallocate(norms)
        ttnn.deallocate(x_rec)
        setup.deallocate()

    assert mse_values[2] > mse_values[3] > mse_values[4], (
        f"MSE not monotonically decreasing: {mse_values}"
    )
    print(f"PASS ({', '.join(f'{b}bit={v:.4f}' for b, v in sorted(mse_values.items()))})")


def test_latency(device, head_dim=128, bits=3, seq_len=32, num_iters=10):
    """Benchmark quantize/dequantize latency on device."""
    print(f"  test_latency (seq={seq_len}, bits={bits})...", end=" ", flush=True)

    setup = TTNNTurboQuantSetup(device, head_dim=head_dim, bits=bits)
    x = ttnn.from_torch(
        torch.randn(1, 8, seq_len, head_dim),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    # Warmup
    for _ in range(3):
        indices, norms = turbo_quant_quantize(x, setup)
        x_rec = turbo_quant_dequantize(indices, norms, setup)
        ttnn.deallocate(indices)
        ttnn.deallocate(norms)
        ttnn.deallocate(x_rec)

    # Benchmark quantize
    t0 = time.perf_counter()
    for _ in range(num_iters):
        indices, norms = turbo_quant_quantize(x, setup)
        ttnn.deallocate(indices)
        ttnn.deallocate(norms)
    quant_ms = (time.perf_counter() - t0) / num_iters * 1000

    # Benchmark dequantize
    indices, norms = turbo_quant_quantize(x, setup)
    t0 = time.perf_counter()
    for _ in range(num_iters):
        x_rec = turbo_quant_dequantize(indices, norms, setup)
        ttnn.deallocate(x_rec)
    dequant_ms = (time.perf_counter() - t0) / num_iters * 1000

    ttnn.deallocate(x)
    ttnn.deallocate(indices)
    ttnn.deallocate(norms)
    setup.deallocate()

    print(f"PASS (quant={quant_ms:.2f}ms, dequant={dequant_ms:.2f}ms)")
    return quant_ms, dequant_ms


def main():
    parser = argparse.ArgumentParser(description="TTNN TurboQuant tests")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--head-dim", type=int, default=128)
    args = parser.parse_args()

    print(f"Opening device {args.device_id}...")
    device = ttnn.open_device(args.device_id)

    passed = 0
    failed = 0

    print(f"\n=== TTNN TurboQuant Tests (bits={args.bits}, head_dim={args.head_dim}) ===\n")

    tests = [
        ("setup_tensors", lambda: test_setup_tensors(device, args.head_dim, args.bits)),
        ("quantize_shapes", lambda: test_quantize_shapes(device, args.head_dim, args.bits)),
        ("dequantize_shapes", lambda: test_dequantize_shapes(device, args.head_dim, args.bits)),
        ("roundtrip_quality", lambda: test_roundtrip_quality(device, args.head_dim, args.bits)),
        ("cpu_reference_match", lambda: test_cpu_reference_match(device, args.head_dim, args.bits)),
        ("monotonic_mse", lambda: test_monotonic_mse(device, args.head_dim)),
        ("latency", lambda: test_latency(device, args.head_dim, args.bits)),
    ]

    for name, test_fn in tests:
        try:
            result = test_fn()
            if result is False:
                failed += 1
            else:
                passed += 1
        except Exception as e:
            print(f"  {name}... FAIL ({e})")
            failed += 1

    print(f"\n=== Results: {passed} passed, {failed} failed ===")

    ttnn.close_device(device)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
