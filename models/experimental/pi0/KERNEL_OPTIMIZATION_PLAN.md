# Pi-0 C++ Kernel Optimization Plan

**Current:** 162ms (6.18 FPS) on single Blackhole chip, 99.10% accuracy  
**Target:** <100ms (>10 FPS)  
**Gap:** 62ms to cut from pure device compute time  

Python-level TTNN optimizations are exhausted. The remaining gains require C++ kernel-level work within the tt-metal framework.

## Hardware Context (Blackhole p300c, 1 chip)

- 110 Tensix cores (13x10 grid, 2 rows harvested on this chip)
- 1464 KB L1 per core
- 8 DRAM banks, ~4 GB each
- Matrix engine: 5.4 TFLOPS/core LoFi, 2.7 TFLOPS HiFi2 at 1.35 GHz
- Theoretical peak: 594 TFLOPS (LoFi), 297 TFLOPS (HiFi2)

## Profiling Breakdown (162ms total)

| Component | Time | % | Notes |
|-----------|------|---|-------|
| VLM MLP (18 blocks, 3 chunks each) | 37.6ms | 23% | down_proj is 0.41ms/chunk (BW-limited) |
| Expert loop (18 blocks x 10 steps) | 57ms | 35% | 0.57ms/block, incl 17ms KV concat |
| SigLIP vision (27 blocks) | 30ms | 19% | 0.54ms/block + 0.43ms patch embed |
| VLM attention (18 blocks) | 16.6ms | 10% | QKV 0.52ms + SDPA+O-proj ~0.4ms |
| Other (projector, lang embed, etc.) | 5ms | 3% | |

## Optimization Plan

### Phase 1: Low-Risk, High-Impact (target: ~24ms savings -> 138ms)

#### 1. Eliminate Expert KV Cache Concat (17ms -> ~1ms)

**Savings: ~16ms** | Risk: Low | Effort: 2-3 days

The expert attention concatenates prefix KV (544 tokens) with expert KV (51 tokens) at every block of every denoising step -- 360 concat operations total. The prefix KV is identical across all 10 steps.

**Approach:** Pre-allocate a full KV cache tensor `[batch, heads, 595, head_dim]` once. Write prefix KV into positions 0-543 once after VLM forward. Use `update_cache` to write expert KV into positions 544-594 in-place during each denoising step. Pass the full cache to SDPA with sequence length masking.

**Key files:**
- Python: `ttnn_gemma.py` (attention forward), `ttnn_pi0_model.py` (denoising loop)
- C++: `ttnn/cpp/ttnn/operations/kv_cache/device/kernels/compute/update_cache.cpp` (verify in-place update)
- `ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_device_operation_types.hpp` (page_table support)

#### 2. VLM MLP Last-Chunk Optimization (37.6ms -> ~31ms)

**Savings: ~7ms** | Risk: Low-Medium | Effort: 2-3 days

The VLM MLP processes 544 tokens in 3 chunks: [256, 256, 32]. The last chunk pads 32 tokens to 256, wasting ~88% compute. Three matmuls on the padded chunk cost ~0.7ms vs ~0.08ms for the real 32-token work.

**Approach:**
- Process the last chunk with `per_core_M=1` (1 tile row = 32 tokens) instead of padding to 256
- Fuse gate_proj + up_proj into a single matmul `[256, 2048] x [2048, 32768]` then split the output (already partially done for expert path; extend to VLM chunked path)
- This eliminates 18 blocks x (1 padded matmul trio + padding ops) = ~7ms

**Key files:**
- Python: `ttnn_gemma.py` (`GemmaMLPTTNN.forward`)

#### 3. DRAM-Sharded down_proj Matmul (7.4ms -> ~3.5ms)

**Savings: ~4ms** | Risk: Low-Medium | Effort: 1-2 days

The down_proj matmul `[256, 16384] x [16384, 2048]` reads a 32MB weight matrix from DRAM per layer. With interleaved layout, NoC congestion limits DRAM utilization to ~50-60%.

**Approach:** Use `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` which shards the weight across 8 DRAM banks with reader cores adjacent to banks. This achieves 82-90% DRAM BW utilization (per `tech_reports/Saturating_DRAM_bandwidth`).

Config: `in0_block_w=2, per_core_M=8, per_core_N=8`, input HEIGHT_SHARDED, weight WIDTH_SHARDED across DRAM banks.

**Key files:**
- Python: Matmul config for `ttnn.linear` in MLP
- C++ (existing): `matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp`

#### 4. L1 Data Cache Enablement (~2ms)

**Savings: ~2ms** | Risk: Low | Effort: 1 day

Enable Blackhole's L1 data cache for compute kernels operating on repeatedly-accessed small tensors (RoPE tables, norm weights, residual connections). This is a transparent cache that requires only `set_l1_data_cache<true/false>()` calls in kernels.

**Key files:**
- `tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md:67-79` (API documentation)
- Kernel files for RoPE, norms, residuals
- Env var: `TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS=BR,NC,TR`

### Phase 2: Medium Effort (target: ~4ms savings -> 134ms)

#### 5. Fused GELU + Multiply Kernel (2.3ms -> ~0.7ms)

**Savings: ~1.5ms** | Risk: Medium | Effort: 3-4 days

Create a custom compute kernel that takes two L1 inputs (gate_proj output and up_proj output), applies GELU to the first, multiplies element-wise with the second. Eliminates separate GELU dispatch + intermediate L1 write.

The infrastructure exists: SFPU operations (`unary_op_utils.cpp`), binary operations (`eltwise/binary_ng/device/`), and fused activation in matmul (`bmm_large_block_zm_fused_bias_activation.cpp:191-193`).

**Key files:**
- New: `ttnn/cpp/ttnn/operations/eltwise/gelu_multiply/` (new fused op)
- Reference: `ttnn/cpp/ttnn/operations/eltwise/unary/common/unary_op_utils.cpp` (GELU SFPU)

#### 6. Fused RMSNorm + Linear (3.6ms -> ~1.8ms)

**Savings: ~1.8ms** | Risk: High | Effort: 1-2 weeks

Fuse RMSNorm into the matmul reader kernel. Instead of writing norm output to L1 then reading it back for matmul, the matmul reader performs the norm inline. Eliminates ~200 intermediate memory writes across all transformer blocks.

The sharded LayerNorm config already supports `inplace=true` (`layernorm_types.hpp:29`). The matmul reader in `matmul_multicore_reuse_mcast_1d_program_factory.cpp` reads from L1 -- the fusion chains norm compute into the matmul input CB.

**Key files:**
- `ttnn/cpp/ttnn/operations/normalization/layernorm/device/layernorm_sharded.cpp`
- `ttnn/cpp/ttnn/operations/matmul/device/matmul_multicore_reuse_mcast_1d_program_factory.cpp`

### Phase 3: High Effort, High Reward (target: ~5ms savings -> 129ms)

#### 7. Intra-Layer Pipelining via Sub-Device Partitioning (~5ms)

**Savings: ~5ms** | Risk: High | Effort: 2-3 weeks

Overlap layer N's MLP with layer N+1's norm+attention using core sub-device partitioning. The `sub_device_id` field already exists in `MatmulParams` (`matmul_device_operation_types.hpp:29`).

Partition 110 cores: 40 for attention, 70 for MLP. Layer N attention feeds layer N MLP AND layer N+1 attention. MLP and attention execute concurrently on separate core subsets.

**Key files:**
- Python: Sub-device assignment per operation
- C++: Kernel configs to respect sub-device boundaries

## Summary

| Phase | Optimizations | Estimated Savings | Projected Latency |
|-------|--------------|-------------------|-------------------|
| Current | Python-level optimized | - | 162ms |
| Phase 1 | KV cache + MLP chunks + DRAM shard + L1 cache | ~29ms | ~133ms |
| Phase 2 | Fused GELU*Mul + Fused Norm+Linear | ~3ms | ~130ms |
| Phase 3 | Intra-layer pipelining | ~5ms | ~125ms |
| **Total** | | **~37ms** | **~125ms** |

**Honest assessment:** The plan projects ~125ms, still above the 100ms target. The remaining ~25ms gap would require:
- SigLIP-specific optimizations (currently ~30ms, largely unaddressed)
- More aggressive kernel fusion (e.g., fuse entire attention block into single kernel)
- Exploiting Blackhole-specific features not yet documented

The 100ms target may require a combination of all Phase 1-3 optimizations plus SigLIP kernel work, or accepting that the single-chip compute ceiling for Pi-0's architecture is ~120-130ms.

## Key References

- `tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md` - BH hardware specs, L1 cache API
- `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md` - Matrix engine throughput numbers
- `tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md` - DRAM sharding patterns
- `ttnn/cpp/ttnn/operations/matmul/device/` - Matmul program factories and configs
- `ttnn/cpp/ttnn/operations/kv_cache/device/` - KV cache update kernels
- `ttnn/cpp/ttnn/operations/transformer/sdpa/device/` - SDPA program factory
- `ttnn/cpp/ttnn/operations/normalization/layernorm/device/` - Sharded LayerNorm
