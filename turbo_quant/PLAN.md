# TurboQuant KV Cache Quantization — Implementation Plan

## Paper Reference

**TurboQuant**: Data-oblivious online vector quantization for KV cache compression.
- Source: https://arxiv.org/html/2504.19874v1
- Target model: Meta-Llama-3-8B-Instruct (HuggingFace)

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
- Example 2.5-bit config: 32 outlier channels × 3 bits + 96 regular channels × 2 bits

## Target Model: Llama-3-8B-Instruct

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

## Phase 1: Core TurboQuant Primitives (pure PyTorch)

### 1.1 — Random Rotation Matrix (`rotation.py`)
- Generate `Π ∈ ℝ^(d×d)` where `d = head_dim = 128` via QR decomposition of a random Gaussian matrix
- One rotation matrix per configuration (shared across heads/layers since all have dim=128)
- Store both `Π` (quantize) and `Πᵀ` (dequantize)
- Seed-based generation for reproducibility

### 1.2 — Codebook Construction (`codebook.py`)
- Implement Lloyd-Max algorithm for the Beta distribution with d=128
- Precompute optimal centroids for b=1,2,3,4 bits (2,4,8,16 centroids)
- Precompute decision boundaries (midpoints between adjacent centroids)
- Store as constant tensors; cache to disk for reuse

### 1.3 — MSE Quantizer (`quantizer.py :: TurboQuantMSE`)
```python
def quantize(x):          # x: [batch, heads, seq, head_dim]
    y = x @ Π             # rotate
    y_norm = ||y||         # save norm for rescaling
    y_hat = y / y_norm     # normalize to unit sphere
    idx = nearest_centroid(y_hat, codebook)  # per-coordinate lookup
    return (idx, y_norm)   # idx: b-bit ints [batch, heads, seq, head_dim]

def dequantize(idx, norm):
    y_hat = codebook[idx]  # retrieve centroids
    y = y_hat * norm       # rescale
    x_rec = y @ Πᵀ        # rotate back
    return x_rec
```

### 1.4 — Inner-Product Quantizer (`quantizer.py :: TurboQuantProd`)
```python
def quantize(x):
    idx, norm = mse_quantize(x, bits=b-1)
    x_rec = mse_dequantize(idx, norm)
    r = x - x_rec                         # residual
    qjl = sign(S @ r)                     # 1-bit QJL
    gamma = ||r||₂
    return (idx, qjl, gamma)

def dequantize(idx, qjl, gamma):
    x_mse = mse_dequantize(idx)
    x_qjl = sqrt(pi/2) / d * gamma * Sᵀ @ qjl
    return x_mse + x_qjl
```

## Phase 2: Outlier Channel Handling

### 2.1 — Channel Splitting
- Identify outlier channels (top-k by magnitude, or fixed heuristic: 32 out of 128)
- Allocate higher bits to outlier channels (e.g., 3 bits), lower to rest (e.g., 2 bits)
- Run separate TurboQuant instances per group
- For 2.5-bit effective: 32 channels × 3 bits + 96 channels × 2 bits

## Phase 3: Integration with HuggingFace Llama-3-8B-Instruct

### 3.1 — Custom KV Cache Class (`kv_cache.py`)
- Subclass or wrap HuggingFace's `DynamicCache`
- Override `update()` to quantize incoming K/V vectors before storing
- Override key/value retrieval to dequantize on access
- Store quantized representations: `(indices, norms)` or `(indices, qjl_signs, residual_norms)`

### 3.2 — Hook into Model Generation (`llama_integration.py`)
- Patch `LlamaAttention.forward()` or use HF's `cache_implementation` parameter
- During each decode step:
  1. Compute Q, K, V projections (normal)
  2. **Quantize** new K, V tokens → store compressed in cache
  3. **Dequantize** full K, V cache → compute attention scores
  4. Continue as normal

### 3.3 — Memory Layout
- Instead of `float16 [batch, 8, seq, 128]` per layer:
  - MSE variant: `uint8 [batch, 8, seq, 128]` (indices) + `float16 [batch, 8, seq, 1]` (norms)
  - Prod variant: additionally `int8 [batch, 8, seq, 128]` (QJL signs) + `float16 [batch, 8, seq, 1]` (residual norms)
- Compression ratio at 2 bits: ~8× vs FP16; at 3 bits: ~5.3×

## Phase 4: Validation & Benchmarking

### 4.1 — Correctness Tests
- Unit test: quantize → dequantize random vector, check MSE matches theoretical bound
- Unit test: inner-product preservation (`<y, dequant(x)>` vs `<y, x>`)
- Integration test: run model with quantized cache, compare logits vs FP16 baseline

### 4.2 — Quality Benchmarks
- Perplexity on WikiText-2 with various bit-widths (2, 2.5, 3, 4)
- LongBench evaluation (paper: 49.44 at 2.5-bit, 50.06 at 3.5-bit for Llama-3.1-8B)
- Needle-in-a-haystack retrieval test

### 4.3 — Performance Benchmarks
- KV cache memory usage vs sequence length
- End-to-end generation latency (quantize/dequantize overhead vs memory savings)
- Compare against KIVI baseline

## File Structure

```
turbo_quant/
├── __init__.py
├── codebook.py          # Lloyd-Max codebook precomputation for Beta distribution
├── rotation.py          # Random orthogonal matrix generation (QR decomposition)
├── quantizer.py         # TurboQuantMSE and TurboQuantProd classes
├── kv_cache.py          # HuggingFace-compatible KV cache wrapper
├── llama_integration.py # Patch/hook for LlamaForCausalLM
├── benchmarks/
│   ├── test_correctness.py
│   ├── eval_perplexity.py
│   └── eval_longbench.py
└── PLAN.md              # This file
```

## Key Design Decisions

| Decision | Options | Recommendation |
|----------|---------|----------------|
| Which variant? | `mse` vs `prod` | Start with `mse` (simpler), add `prod` for attention accuracy |
| Default bit-width | 2, 2.5, 3, 4 | 3 bits (good quality/compression tradeoff) |
| Rotation sharing | Per-head vs shared | Shared (all heads have dim=128) |
| Outlier detection | Static vs calibration | Start static, add calibration later |
| Quantize K, V, or both? | K-only, V-only, both | Both (paper quantizes full KV cache) |
