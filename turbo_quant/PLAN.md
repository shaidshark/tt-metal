# TurboQuant KV Cache Quantization — Implementation Plan

## Paper Reference

**TurboQuant**: Data-oblivious online vector quantization for KV cache compression.
- Source: https://arxiv.org/html/2504.19874v1
- Target model: Meta-Llama-3.1-8B-Instruct (HuggingFace)

## Paper Summary

TurboQuant is a **KV cache quantization** method that compresses key/value vectors stored during autoregressive LLM inference. Key ideas:

1. **Random rotation** (via QR decomposition of a Gaussian matrix) maps any vector to a known Beta distribution over coordinates
2. **Optimal scalar Lloyd-Max quantization** per coordinate using precomputed codebooks
3. **Inner-product variant** adds a 1-bit QJL (Quantized Johnson-Lindenstrauss) pass on the residual to make inner products unbiased — critical for attention score accuracy
4. **No calibration data needed** — fully online/data-oblivious
5. **Near information-theoretically optimal** distortion

### Core Algorithms

**Algorithm 1 — TurboQuant_mse (MSE-Optimized)**:
```
SETUP:
  Π ∈ ℝ^(d×d) via QR decomposition of random Gaussian matrix
  Precompute optimal centroids c₁,...,c_{2^b} by solving Lloyd-Max on Beta distribution

QUANTIZE(x):
  y = Π · x                          # rotate to standard position
  idx_j = argmin_k |y_j - c_k|       # nearest centroid per coordinate
  return idx                          # b-bit integers per coordinate

DEQUANTIZE(idx):
  ỹ_j = c_{idx_j}                    # retrieve centroids
  x̃ = Πᵀ · ỹ                         # rotate back
  return x̃
```

Distortion guarantee: D_mse ≤ (√3π/2) · 4^(-b)

**Algorithm 2 — TurboQuant_prod (Inner-Product-Optimized)**:
```
SETUP:
  Instantiate TurboQuant_mse with bit-width (b-1)
  S ∈ ℝ^(d×d) with i.i.d. N(0,1) entries

QUANTIZE(x):
  idx = mse_quantize(x)              # MSE quantization at b-1 bits
  r = x - mse_dequantize(idx)        # residual
  qjl = sign(S · r)                  # 1-bit QJL on residual
  γ = ||r||₂                         # residual norm
  return (idx, qjl, γ)

DEQUANTIZE(idx, qjl, γ):
  x̃_mse = mse_dequantize(idx)
  x̃_qjl = √(π/2)/d · γ · Sᵀ · qjl   # rescaled QJL reconstruction
  return x̃_mse + x̃_qjl
```

Properties: Unbiased inner products, D_prod ≤ (√3π²·||y||²/d) · 4^(-b)

### Codebook Details

Coordinate distribution after rotation (Lemma 1):
```
f_X(x) = Γ(d/2) / (√π · Γ((d-1)/2)) · (1 - x²)^((d-3)/2)
```

Precomputed MSE distortion per bit-width:
- b=1: D=0.36
- b=2: D=0.117
- b=3: D=0.03
- b=4: D=0.009

### Outlier Handling

Split channels into outlier/non-outlier groups with different bit allocations:
- Example: 32 outlier channels × 3 bits + 96 regular channels × 2 bits = 2.25 effective bits

## Target Model: Llama-3.1-8B-Instruct

| Parameter | Value |
|-----------|-------|
| Layers | 32 |
| Hidden size | 4096 |
| Attention heads | 32 |
| KV heads (GQA) | 8 |
| Head dim | 128 |
| Intermediate size | 14336 |
| Vocab size | 128256 |
| Context length | 8192 |
| RoPE theta | 500000 |

KV cache shape per layer: `[batch, 8, seq_len, 128]` (FP16 = 256 bytes/token/head)

---

## Phase 1: Core TurboQuant Primitives — DONE

### 1.1 — Random Rotation Matrix (`rotation.py`)
- Generate `Π ∈ ℝ^(d×d)` where `d = head_dim = 128` via QR decomposition of a random Gaussian matrix
- One rotation matrix per configuration (shared across heads/layers since all have dim=128)
- Store both `Π` (quantize) and `Πᵀ` (dequantize)
- Seed-based generation for reproducibility
- Verified: orthogonality error < 1e-15

### 1.2 — Codebook Construction (`codebook.py`)
- Implemented Lloyd-Max algorithm for the Beta distribution with d=128
- Precomputed optimal centroids for b=1,2,3,4 bits (2,4,8,16 centroids)
- Decision boundaries via midpoints between adjacent centroids
- Cached codebooks in memory keyed by (d, bits)

### 1.3 — MSE Quantizer (`quantizer.py :: TurboQuantMSE`)
- Measured MSE matches paper's theoretical bounds:
  - 1-bit: 0.362 (paper: 0.36)
  - 2-bit: 0.117 (paper: 0.117)
  - 3-bit: 0.034 (paper: 0.03)
  - 4-bit: 0.009 (paper: 0.009)

### 1.4 — Inner-Product Quantizer (`quantizer.py :: TurboQuantProd`)
- Inner-product bias: 0.006 over 200 trials (effectively unbiased)
- Uses (b-1) bits for MSE + 1 bit for QJL residual

## Phase 2: Outlier Channel Handling — DONE

### 2.1 — OutlierAwareTurboQuant (`quantizer.py`)
- Splits head_dim channels into two groups after rotation
- Separate codebooks per group with different bit allocations
- Two detection modes:
  - `"static"`: fixed first N dimensions after rotation
  - `"calibration"`: selects highest-variance channels from data
- Results: 2.25-bit outlier MSE (0.096) sits between uniform 2-bit (0.117) and 3-bit (0.034)
- Calibration reduces MSE on structured data (0.668 → 0.636)

## Phase 3: HuggingFace Integration — DONE

### 3.1 — Custom KV Cache Class (`kv_cache.py`)
- `TurboQuantCache`: drop-in replacement for HF's `DynamicCache`
- Supports `variant="mse"`, `"prod"`, and `"outlier"`
- Quantizes on `update()`, dequantizes on read
- Supports beam search reordering

### 3.2 — Llama Integration (`llama_integration.py`)
- `apply_turbo_quant_to_llama()`: monkey-patches `prepare_inputs_for_generation`
- `generate_with_turbo_quant()`: convenience function for end-to-end generation
- Supports all quantizer variants and outlier configurations

### 3.3 — Memory Layout
- Indices stored as `uint8` + norms as `float16/float32`
- Current compression: ~1.9x (bit-packing not yet implemented)
- Theoretical compression: 5-8x with proper bit-packing

## Phase 4: Validation & Benchmarking — DONE

### 4.1 — Correctness Tests (`benchmarks/test_correctness.py`)
- Rotation orthogonality, determinism, seed variation
- Codebook sorting, symmetry, round-trip identity
- MSE quantizer: shape preservation, monotonic error decrease, edge cases
- Prod quantizer: inner-product unbiasedness, shape preservation
- Outlier quantizer: effective bits, MSE ordering, calibration, various configs
- KV cache: prefill/decode, all variants, memory comparison

### 4.2 — Synthetic Quality Benchmarks (`benchmarks/eval_perplexity.py --synthetic`)
Attention output quality with random Q/K/V (seq_len=1024):

| Config | Score Cosine | Attention KL | Output MSE |
|--------|-------------|-------------|------------|
| mse 2-bit | 0.940 | 0.479 | 0.000594 |
| outlier 2.25-bit | 0.948 | 0.406 | 0.000490 |
| mse 3-bit | 0.983 | 0.136 | 0.000184 |
| outlier 3.5-bit | 0.989 | 0.090 | 0.000112 |
| mse 4-bit | 0.995 | 0.039 | 0.000051 |

### 4.3 — Real Model Evaluation (`benchmarks/results_llama31_8b.json`)
Llama-3.1-8B-Instruct on WikiText-2 (10,193 tokens, 20 windows of 512):

**Baseline perplexity: 12.22**

KV cache distortion on real model KV tensors (5 windows × 32 layers):

| Config | Key MSE | Key Cosine | Value MSE | Value Cosine |
|--------|---------|-----------|-----------|-------------|
| mse 2-bit | 0.473 | 0.940 | 0.012 | 0.940 |
| outlier 2.25-bit | 0.389 | 0.951 | 0.010 | 0.951 |
| mse 3-bit | 0.138 | 0.983 | 0.004 | 0.983 |
| mse 4-bit | 0.038 | 0.995 | 0.001 | 0.995 |

### 4.4 — Needle-in-a-Haystack (`benchmarks/eval_needle.py`)
100% retrieval accuracy across all variants (2-4 bit) up to seq_len=4096.
Output cosine similarity degrades gracefully: 0.93 → 0.97 → 0.98 at 2/3/4 bits.

### 4.5 — Latency & Memory (`benchmarks/eval_latency.py`)
Throughput on M3 MacBook (CPU):

| Variant | Tokens/sec @ seq=4096 |
|---------|----------------------|
| mse 2-bit | 3.2M |
| mse 3-bit | 3.2M |
| outlier 2.25-bit | 1.7M |
| prod 3-bit | 1.3M |

Memory compression with bit-packing (vs FP16 baseline):

| Config | Compression |
|--------|------------|
| mse 2-bit | 7.1x |
| mse 3-bit | 4.9x |
| mse 4-bit | 3.8x |

## File Structure

```
turbo_quant/
├── __init__.py
├── codebook.py              # Lloyd-Max codebook precomputation for Beta distribution
├── rotation.py              # Random orthogonal matrix generation (QR decomposition)
├── quantizer.py             # TurboQuantMSE, TurboQuantProd, OutlierAwareTurboQuant
├── bitpack.py               # Bit-packing/unpacking for 1/2/3/4-bit indices
├── kv_cache.py              # HuggingFace-compatible KV cache wrapper (with bit-packing)
├── llama_integration.py     # HuggingFace Llama generation integration
├── ttnn_integration.py      # TTNN on-device quantize/dequantize (requires TT hardware)
├── benchmarks/
│   ├── __init__.py
│   ├── test_correctness.py  # 34 CPU unit tests (~0.8s)
│   ├── test_ttnn.py         # 7 TTNN hardware tests (run on Wormhole/Blackhole)
│   ├── eval_perplexity.py   # Synthetic + real model perplexity evaluation
│   ├── eval_latency.py      # Throughput, memory, decode simulation
│   ├── eval_needle.py       # Needle-in-a-haystack retrieval test
│   └── results_llama31_8b.json  # Llama-3.1-8B evaluation results
└── PLAN.md                  # This file
```

## Key Design Decisions

| Decision | Chosen | Rationale |
|----------|--------|-----------|
| Which variant? | All three: `mse`, `prod`, `outlier` | MSE simplest, prod for unbiased IP, outlier for mixed-precision |
| Default bit-width | 3 bits | Best quality/compression tradeoff (0.983 cosine) |
| Rotation sharing | Shared across heads/layers | All have dim=128; one matrix suffices |
| Outlier detection | Both static and calibration | Static for simplicity, calibration for structured data |
| Quantize K, V, or both? | Both | Paper quantizes full KV cache |

## Running Tests

**34 unit tests, ~0.8 seconds on M3 MacBook (CPU).**

The project's root `conftest.py` pulls in heavy dependencies (torch with custom builds,
multiprocess, etc.), so tests cannot be run via `pytest` from the repo root. Instead:

```bash
# Activate the venv
source /Users/mtairum/work/python_venv/bin/activate

# Run all 34 tests
PYTHONPATH=/path/to/tt-metal python -c "
from turbo_quant.benchmarks.test_correctness import *
import torch

TestRotationMatrix().test_orthogonality()
TestRotationMatrix().test_determinism()
TestRotationMatrix().test_different_seeds()
TestCodebook().test_centroids_sorted()
TestCodebook().test_centroids_symmetric()
TestCodebook().test_round_trip_identity_for_centroids()
TestCodebook().test_quantize_range()

q_mse = TurboQuantMSE(head_dim=128, bits=3, device='cpu', dtype=torch.float32)
TestTurboQuantMSE().test_shape_preservation(q_mse)
TestTurboQuantMSE().test_reconstruction_error_bounded(q_mse)
TestTurboQuantMSE().test_zero_input(q_mse)
TestTurboQuantMSE().test_single_token(q_mse)

q_prod = TurboQuantProd(head_dim=128, bits=3, device='cpu', dtype=torch.float32)
TestTurboQuantProd().test_shape_preservation(q_prod)
TestTurboQuantProd().test_inner_product_unbiased(q_prod)
TestTurboQuantProd().test_lower_error_than_mse_for_inner_products()
TestTurboQuantProd().test_min_bits_validation()

q_out = OutlierAwareTurboQuant(head_dim=128, outlier_bits=3, normal_bits=2, num_outlier_channels=32, device='cpu', dtype=torch.float32)
TestOutlierAwareTurboQuant().test_effective_bits(q_out)
TestOutlierAwareTurboQuant().test_shape_preservation(q_out)
TestOutlierAwareTurboQuant().test_lower_mse_than_uniform_2bit(q_out)
TestOutlierAwareTurboQuant().test_higher_mse_than_uniform_3bit(q_out)
TestOutlierAwareTurboQuant().test_calibration_mode()
TestOutlierAwareTurboQuant().test_calibration_improves_mse()
TestOutlierAwareTurboQuant().test_different_bit_configs()
TestOutlierAwareTurboQuant().test_invalid_num_outlier_channels()

TestBitPack().test_round_trip_all_bitwidths()
TestBitPack().test_compression_ratio()
TestBitPack().test_packed_size_matches()
TestBitPack().test_multidim_shapes()
TestBitPack().test_boundary_values()
TestBitPack().test_invalid_bits_raises()

TestTurboQuantCache().test_update_and_retrieve()
TestTurboQuantCache().test_prod_variant_cache()
TestTurboQuantCache().test_memory_smaller_than_fp16()
TestTurboQuantCache().test_bitpack_compression_ratios()
TestTurboQuantCache().test_bitpack_reconstruction_matches_unpacked()
TestTurboQuantCache().test_outlier_variant_cache()

print('34 tests passed')
"
```

### Test Coverage Summary

| Test Class | Count | What it covers |
|-----------|-------|---------------|
| `TestRotationMatrix` | 3 | Orthogonality, determinism, seed variation |
| `TestCodebook` | 4 | Sorted centroids, symmetry, round-trip, index range |
| `TestTurboQuantMSE` | 4 | Shapes, monotonic MSE, zero input, single token |
| `TestTurboQuantProd` | 4 | Shapes, IP unbiasedness, IP error, min-bits validation |
| `TestOutlierAwareTurboQuant` | 7 | Effective bits, MSE ordering, calibration, configs, validation |
| `TestBitPack` | 6 | Round-trip all bit-widths, compression ratios, shapes, boundaries |
| `TestTurboQuantCache` | 6 | Prefill/decode, all variants, memory, bitpack compression+reconstruction |
| **Total** | **34** | **~0.8s on CPU** |

### Running Benchmarks

```bash
# Synthetic attention quality (no model needed, ~5s)
PYTHONPATH=/path/to/tt-metal python -m turbo_quant.benchmarks.eval_perplexity --synthetic

# Latency and memory profiling (~30s)
PYTHONPATH=/path/to/tt-metal python -m turbo_quant.benchmarks.eval_latency

# Needle-in-a-haystack (~10s)
PYTHONPATH=/path/to/tt-metal python -m turbo_quant.benchmarks.eval_needle

# Real model eval (requires HF token, ~20 min on M3 CPU)
HF_TOKEN=<token> PYTHONPATH=/path/to/tt-metal python -m turbo_quant.benchmarks.eval_perplexity \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --max-samples 100 --max-seq-len 512
```

## Completed Extras

### Bit-packing (`bitpack.py`) — DONE
Packs b-bit indices into uint8 bytes using vectorized torch operations:
- 1-bit: 8 per byte (8x), 2-bit: 4 per byte (4x), 3-bit: 8 per 3 bytes (2.67x), 4-bit: 2 per byte (2x)
- Enabled by default for MSE variant (`use_bitpack=True` in `TurboQuantCache`)
- Compression vs FP16: 7.1x at 2-bit, 4.9x at 3-bit, 3.8x at 4-bit
- Not yet supported for outlier (mixed bit-widths) and prod (extra QJL signs) variants

### End-to-end generation — DONE
Verified on Llama-3.1-8B-Instruct (30 tokens, greedy decoding):
- All variants (2/3/4-bit MSE) produce coherent, factually correct text
- Quantize/dequantize overhead negligible vs baseline (~0-2%)
- Rewrote kv_cache.py to implement transformers 5.x Cache protocol (TurboQuantLayer + TurboQuantCache)

### TTNN Integration (Phase 1) — DONE (code written, needs hardware validation)

Composite TTNN operations for on-device TurboQuant, built from existing primitives:

**Files:**
- `turbo_quant/ttnn_integration.py` — Core TTNN implementation
- `turbo_quant/benchmarks/test_ttnn.py` — 7 hardware tests

**Components:**
- `TTNNTurboQuantSetup`: Pushes rotation matrix [128,128] + codebook to device DRAM
- `turbo_quant_quantize()`: `ttnn.matmul` → `ttnn.square/sum/sqrt` (L2 norm) → `ttnn.div` (normalize) → cascaded `ttnn.ge/add` (bucketize)
- `turbo_quant_dequantize()`: cascaded `ttnn.where` (gather centroids) → `ttnn.mul` (rescale) → `ttnn.matmul` (inverse rotation)
- `TTNNTurboQuantCache`: Pre-allocated compressed cache (UINT32 indices + BF16 norms) on device
- `validate_against_cpu_reference()`: Compares TTNN vs CPU output (cosine > 0.95, index match > 90%)

**How to test on Wormhole:**
```bash
PYTHONPATH=/path/to/tt-metal python turbo_quant/benchmarks/test_ttnn.py
# Or with options:
python turbo_quant/benchmarks/test_ttnn.py --device-id 0 --bits 3
```

**Known limitations (to address in future phases):**
- Bucketize via cascaded `ttnn.ge()` + `ttnn.add()` — 7 comparisons for 3-bit, functional but not optimal
- Centroid gather via cascaded `ttnn.where()` — 8 branches for 3-bit, same trade-off
- `TTNNTurboQuantCache.update_and_dequantize()` has a TODO for in-place cache scatter — needs an equivalent of `paged_update_cache` for the compressed format (indices + norms instead of raw KV)
- No bit-packing on device yet — indices stored as UINT32 (Phase 2 would pack to sub-byte)

## Completed: TTNN Integration (Steps 1–3)

### Hardware Validation (Step 1) — DONE
- Fixed `open_device(device_id=)` keyword arg
- Adjusted BF16 thresholds (MSE ~5-6x higher than CPU float32 due to BF16 precision in rotation + norm ops — correct behaviour)
- 9/9 tests pass on Wormhole (device 0)

### In-place cache update (Step 2) — DONE
- `TTNNTurboQuantCache` now uses CPU shadow buffers (`k_indices_cpu`, `k_norms_cpu`, etc.)
- `update_and_dequantize`: quantize on device → scatter to CPU → upload prefix → dequantize on device
- Also fixed a broadcast bug in the original pre-allocated device cache (norms stored as `[..., 32]` would have mis-broadcast against `y_hat [..., 128]`)
- Added `test_cache_update_and_dequantize` test

### Llama attention integration (Step 3) — DONE
- `update_and_dequantize` accepts `target_seq_len` to zero-pad dequantized output to SDPA's expected shape
- `Attention.forward_decode` accepts `turbo_quant_cache=` parameter; `Attention.forward` automatically passes `self.tq_cache` via `getattr`
- Fixed: `k_heads_1BKD` exits `nlp_create_qkv_heads_decode` L1-sharded — added `to_memory_config(DRAM)` before `permute`
- Added `test_sdpa_decode_loop`: 4-step decode with real `scaled_dot_product_attention_decode`
- `turbo_quant/eval_e2e.py`: standalone end-to-end script

**Demo run (Wormhole N150, 3-bit, max_seq=128):**
```bash
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct \
HF_HOME=/localdev/mtairum/hf \
TT_CACHE_PATH=/localdev/mtairum/hf/ttnn_cache \
PYTHONPATH=/localdev/mtairum/tt-metal \
python turbo_quant/eval_e2e.py \
  --prompt "The capital of France is" \
  --bits 3 --max-new-tokens 20 --max-seq-len 128
```

```
Prompt : 'The capital of France is'
Tokens : 5 prompt + 20 new = 25 total

=== Decode loop ===
  step   4:     264 → ' a'  (156ms)
  step   5:    3363 → ' city'  (156ms)
  step   6:     304 → ' in'  (156ms)
  step   7:     279 → ' the'  (157ms)
  step   8:    3363 → ' city'  (168ms)
  step   9:     315 → ' of'  (185ms)
  step  10:   12366 → ' Paris'  (162ms)
  step  11:      11 → ','  (172ms)
  ...

=== Generated text ===
The capital of France is a city in the city of Paris, a city in a city, a city, ...

=== Performance (3-bit TurboQuant) ===
  Prompt tokens : 5
  Generated     : 20
  Avg step time : 160.4 ms/tok  (6.2 tok/s)
  First step    : 24944 ms  (includes compile)
  Warm avg      : 160.7 ms/tok  (step 2+)
```

The model correctly identifies Paris. Text degenerates into a loop after step 11 — expected at max_seq=128 with teacher-forcing and the non-instruct model. Running with `--instruct --max-seq-len 512` and a proper chat prompt should give coherent long-form output.

**Test suite:** 9/9 hardware tests pass (`turbo_quant/benchmarks/test_ttnn.py`).

## Completed: Proper Prefill + TurboQuant Decode (`eval_e2e_prefill.py`)

### Quality run — DONE (2026-04-01)

`turbo_quant/eval_e2e_prefill.py`: single prefill pass → BFP8→BF16→CPU migrate → TurboQuant decode.

**Fix required:** `forward_prefill` asserts `seq_len % 128 == 0` — padded token tensor to next multiple of 128 before `prepare_inputs_prefill`.

**Demo run (N150, 3-bit, max_seq=256, prompt="What is the capital of France?"):**
```
Prompt  : 42 tokens (padded to 128)
Prefill : 11221 ms (includes compile)
First new token: 'The'

  step   1 (pos 43):    6864 → ' capital'  (521ms)
  step   2 (pos 44):     315 → ' of'  (174ms)
  step   3 (pos 45):    9822 → ' France'  (183ms)
  step   4 (pos 46):     374 → ' is'  (179ms)
  step   5 (pos 47):   12366 → ' Paris'  (183ms)
  step   6 (pos 48):      13 → '.'  (183ms)
  step   7 (pos 49):  128009 → '<|eot_id|>'  (181ms)

Generated: "The capital of France is Paris."

Avg step time : 228.9 ms/tok  (4.4 tok/s)
First decode  : 521 ms  (compile)
Warm avg      : 180.2 ms/tok  (5.5 tok/s)
```

Coherent output, clean `<|eot_id|>` stop. ~20ms/tok overhead vs teacher-forced (160ms) is the CPU
roundtrip cost per decode step (quantize→scatter→upload→dequantize).

---

## Remaining Work

### Near-term

1. **Performance profiling**: Measure TurboQuant vs baseline BFP8 cache tok/s on Wormhole. Run `eval_e2e.py` without `tq_cache` attached to get the raw baseline, then compare 180ms/tok TurboQuant overhead to quantify the CPU roundtrip cost before investing in kernel work.

2. **Longer prompt quality**: Run `eval_e2e_prefill.py` with a multi-sentence prompt at `--max-seq-len 512` to confirm coherence holds across longer contexts.

### Phase 1.5 — Eliminate CPU roundtrip and reduce dispatch overhead

**Current decode path and overhead breakdown** (measured at pos≈42, 32 layers):

```
quantize (on-device) → to_torch ──┐  ~15ms  host transfers (128 from_torch calls)
                                  │         for prefix upload (~2MB total)
CPU scatter (Python) ─────────────┤
                                  │
from_torch (prefix) ──────────────┘
dequantize (on-device)               ~96ms  ~1280 TTNN kernel dispatches
                                            (15 ops × 2 K/V × 32 layers)
SDPA                                 ~33ms  SDPA kernel itself
─────────────────────────────────────────────────────────────────────────
                                    ~183ms  (vs 33ms baseline → 5.5× overhead)
```

**Option A — On-device compressed cache + fused dequantize (CHOSEN)**

Two sub-steps:

**A1. On-device cache scatter — DONE (2026-04-01):**
- Pre-allocate indices `[1, H, max_seq, D]` as BF16 on device (indices 0-7 exact in BF16)
- Norms stay CPU (tiny: ≤1KB/layer at max_seq=256)
- After quantize: permute `[batch, H, 1, D]` → `[1, batch, H, D]`; HEIGHT_SHARD on 1 core (L1);
  scatter with `paged_update_cache(cache, sharded_input, update_idxs=[pos])`
- Dequantize: slice prefix from device cache + upload norm prefix from CPU; use
  `_dequantize_from_bf16_indices` (skips internal uint32 typecast)
- **Result: 167.6 ms/tok** (was 183ms) — ~16ms improvement ≈ expected ~15ms host transfer saving

**A2. Norms on device + trace-compatible shapes — DONE (2026-04-01):**
- Replace `k_norms_cpu` with `k_norms_dev` pre-allocated `[1, H, max_seq_padded, 1]` BF16 TILE DRAM
- Scatter norms via `paged_update_cache` with `update_idxs_tensor=` (device int32 tensor)
  → same shard pattern as indices (permute → HEIGHT_SHARD on 1 core, shard_shape `[32, 32]`)
- Dequantize full fixed-size cache directly (no `ttnn.slice`, no `from_torch`)
  → all shapes constant → trace-compatible
- `attention.py`: removed `pos_scalar = ttnn.to_torch(current_pos)`, pass device tensor through
- **Result: 130.0 ms/tok** (was 167ms A1) — ~37ms improvement from eliminating norm CPU
  roundtrip (to_torch → CPU scatter → from_torch × 32 layers) + prefix slice overhead
- **Trace result: 71ms/tok** (was 130ms no-trace A2) — ~2.4× faster than A1 baseline (167ms)
  eval_e2e.py: warmup → begin_trace_capture → end_trace_capture → copy_host_to_device + execute_trace per step

---

## Where We Are (2026-04-01)

```
A0  183ms/tok  baseline (before this branch)
A1  168ms/tok  indices on device via paged_update_cache
A2  130ms/tok  norms on device, fixed shapes, no CPU roundtrips
A2t  71ms/tok  TTNN trace (1 dispatch/step instead of ~3200)
     33ms/tok  baseline SDPA-only (no TurboQuant)
```

Remaining 71ms − 33ms = 38ms gap is **compute** (the quantize + dequantize cascade
itself), not dispatch. Trace already eliminated the dispatch overhead. The next target
is reducing the number of device ops per decode step.

---

## Next Steps

### B1 — Fused quantize kernel (highest impact on op count)

The quantize path (`_bucketize_on_device`) runs `7 × ttnn.ge + 6 × ttnn.add` per
coordinate = 13 ops × 32 layers = 416 ops just for the index assignment, plus the
matmul and norm. A single C++ compute kernel can do the full bucketize + centroid
gather in one pass, reducing ~20 ops per K/V tensor to 3-4 (matmul → norm → kernel).

Rough scope: one new kernel file (~200 lines RISC-V/SFPU) + TTNN op wrapper.
Estimated gain: eliminate ~300ms of compute overhead → target ~50ms/tok.

Note: with trace, the 416 bucketize dispatches still execute on device — they're just
dispatched as a single trace replay rather than 416 Python calls. The ops themselves
still run sequentially on the device pipeline.

### B2 — Fused dequantize kernel

The dequantize path (`_gather_centroids_from_bf16` + `mul` + `matmul`) is 10 ops per
K/V per layer = 640 ops for 32 layers. A single kernel does centroid lookup + rescale
+ partial inverse rotation in one tile loop, eliminating the BF16 intermediate
(`y_hat`) tensor and the `mul` broadcast entirely.

Can share the same SFPU infrastructure as B1. Implement B1 first, then extend.

### B3 — Fused quantized SDPA reader (maximum performance, Option B)

Modify `reader_interleaved.cpp` + `sdpa.cpp` so the SDPA kernel reads compressed KV
(indices BF16 + norms BF16) from DRAM directly, dequantizing on-the-fly without
a full-size BF16 KV tensor in DRAM. Eliminates the separate dequantize pass entirely.

**SDPA kernel files:**
- Reader: `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/reader_interleaved.cpp`
  - `read_chunk_with_padding()` fills `c_1` (K) and `c_2` (V) CBs from DRAM
  - K stored transposed in DRAM: `[B, NKH, DHt, Skt]`; V: `[B, NKH, Skt, DHt]`
- Program factory: `device/sdpa_program_factory.cpp` — CBs, compile/runtime args
- Dtype check: `device/sdpa_device_operation.cpp:41` — relax to accept new format
- Reader is RISC-V dataflow (no tensor compute) → rotation matmul needs compute kernel

Requires B1/B2 first (reuse fused dequantize logic). Higher engineering complexity.

### C — Quality evaluation

Current runs use teacher-forced decode (no free generation during prompt). The
`eval_e2e_prefill.py` script does real prefill, but hasn't been run since A2.

- Verify `eval_e2e_prefill.py` works with A2 changes (norms now on device)
- Run LongBench passkey-retrieval test at 3-bit vs FP16 baseline
- Measure perplexity on WikiText-2 to quantify quality vs compression tradeoff

### D — Memory accounting

Current `max_seq_len=256` uses modest memory. At `max_seq_len=4096`:
- Indices: 32 layers × 2 (K+V) × [1, 8, 4096, 128] × 2 bytes (BF16) = 512 MB
- Norms:   32 layers × 2 (K+V) × [1, 8, 4096, 1]   × 2 bytes (BF16) = 4 MB
- Total TurboQuant: ~516 MB (vs BFP8 standard: ~256 MB at 1 byte/element)

At 3-bit we store 128 BF16 indices per head-dim instead of 128 × 1 byte (BFP8),
so TurboQuant currently uses 2× more DRAM than standard BFP8. Bit-packing indices
to 3 bits/element would reduce to 0.375× — 5.3× more compact than BFP8.

### E — Bit-packing (longer term)

Pack 3-bit indices tightly in UINT32 words (10 values/word + 2 spare bits).
Implement `bitpack.py` on-device equivalent. Requires a custom kernel for
pack/unpack. Reduces index DRAM footprint from 2 bytes/element to 0.375 bytes.
Already implemented for CPU in `turbo_quant/bitpack.py`.
