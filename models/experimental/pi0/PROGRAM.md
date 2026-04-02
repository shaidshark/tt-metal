# pi0 Blackhole autoresearch

This is an experiment to have the LLM implement and optimize HuggingFace LeRobot Pi-0 on Tenstorrent Blackhole p300c.

## Mission

The task is to optimize HuggingFace's LeRobot Pi-0 model on a **single Blackhole chip** using `tt-metal` to achieve **under 100ms latency** (>10 FPS) while preserving at least 99% accuracy relative to the reference implementation.

Note: The p300c board contains **2 Blackhole chips**. We target only **1 chip** for performance measurement.

## Constraints

- **Single Blackhole chip only.** All optimization must target 1 Blackhole chip (not the full p300c board). Multi-chip parallelism is out of scope.
- **Algorithm must stay exactly the same.** Same 10 denoising steps, same architecture, same numerical flow. No algorithmic shortcuts (fewer steps, distillation, pruning, etc.). The speedup must come purely from hardware optimization.
- **Optimization scope:** From Python-level model implementation (operator selection, memory configs, sharding strategies, data types) all the way down to C++ kernel optimization (custom compute kernels, fused ops, optimized dispatch).

## Current status

The model is implemented and running on a single p300c chip.

**Current performance (after Python-level optimization):**
- **6.18 FPS** (162ms per inference)
- **99.10% accuracy** (PCC = 0.9910)
- ~31x faster than CPU reference

**Target: <100ms latency** (>10 FPS) — need to cut **62ms** from current.

**Python-level optimizations are exhausted.** The 162ms is real device compute time — trace capture confirmed zero dispatch overhead (async dispatch already pipelined with device execution).

### What has been tried

**Kept (cumulative 189ms → 162ms, 14.3% speedup):**
- Removed `WormholeComputeKernelConfig` from attention (let Blackhole auto-select — biggest single win)
- Fused gate+up MLP for expert fast path (single matmul for small sequences)
- Fast path skipping chunking loop for expert (51 tokens < 256 chunk size)
- bfloat8_b for ALL expert weights (QKV, O-proj, MLP)
- bfloat8_b for VLM MLP weights (VLM attention stays bfloat16)
- bfloat8_b for SigLIP MLP weights
- Pre-sliced timestep embeddings
- L1 interleaved QKV (fix for Blackhole width-sharding incompatibility)
- Fused GELU activation in gate_proj linear

**Discarded (no improvement or accuracy below 99%):**
- 2CQ + Trace capture: zero speedup (compute-bound, async dispatch already pipelined)
- bfloat8_b for VLM QKV weights: accuracy drops below 99%
- bfloat8_b for VLM o_proj weights: accuracy drops to 98.99%
- bfloat4_b weights: zero speedup (matmuls are compute-bound, not BW-bound)
- Larger MLP chunk sizes (288, 544): L1 overflow, slower and less accurate
- Fused gate+up for VLM (chunked path): 2x intermediate overflows L1
- DRAM-backed MLP (no chunking): DRAM bandwidth bottleneck, 48% slower
- SDPA program config tuning: auto-config already near-optimal
- LoFi compute for attention: accuracy drops below 99%
- HEIGHT_SHARDED matmul: 544 tokens = 17 tile rows (prime, can't shard evenly)

### Profiling breakdown (single chip, 162ms total)

| Component | Time | % | Bottleneck |
|-----------|------|---|------------|
| VLM MLP (18 blocks, 3 chunks each) | 37.6ms | 23% | down_proj BW-limited (0.41ms/chunk) |
| Expert loop (18 blocks × 10 steps) | 57ms | 35% | KV concat 17ms + compute 40ms |
| SigLIP vision (27 blocks) | 30ms | 19% | 0.54ms/block + 0.43ms patch embed |
| VLM attention (18 blocks) | 16.6ms | 10% | QKV 0.52ms + SDPA+O-proj 0.4ms |
| Other (projector, lang embed, etc.) | 5ms | 3% | |

### C++ kernel optimization plan (to reach <100ms)

**Phase 1: Low Risk (~29ms savings → 133ms) | 1-2 weeks**
1. **Eliminate KV cache concat (-16ms):** Pre-allocate full cache, use `update_cache` in-place writes instead of 360 concat ops per inference
2. **VLM MLP last-chunk optimization (-7ms):** Stop padding 32 tokens to 256 (88% wasted compute); fuse gate+up in chunked path
3. **DRAM-sharded down_proj matmul (-4ms):** Use `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` for 82-90% DRAM BW utilization
4. **L1 data cache enablement (-2ms):** `set_l1_data_cache<true>()` for RoPE tables, norm weights

**Phase 2: Medium Effort (~3ms savings → 130ms) | 1-2 weeks**
5. **Fused GELU+Multiply kernel (-1.5ms):** Custom SFPU kernel combining GELU + binary multiply in single dispatch
6. **Fused RMSNorm+Linear (-1.8ms):** Inline norm in matmul reader kernel, eliminate ~200 intermediate memory writes

**Phase 3: High Effort (~5ms savings → 125ms) | 2-3 weeks**
7. **Intra-layer pipelining (-5ms):** Sub-device partitioning (40 cores attention + 70 cores MLP), overlapped execution

**Projected result: ~125ms.** Reaching <100ms additionally needs SigLIP kernel optimization or whole-block fusion.

See `models/experimental/pi0/KERNEL_OPTIMIZATION_PLAN.md` for full details with file paths and implementation approach.

A practical development workflow is to run everything inside a Docker container and bind the Tenstorrent device node into the container, for example:

~~bash
--device /dev/tenstorrent/0
~~

`tt-metal` is the main SDK repository for Tenstorrent NPU backend development and model bring-up. Relevant model implementations may already exist under:

- `tt-metal/models/`
- `tt-metal/models/experimental/`

There may already be a naive or incomplete Pi-0 implementation there. Reuse anything useful, but do not assume it is correct or optimized.

Your job is to:

- implement the model correctly
- validate it against the CPU reference layer by layer
- optimize it aggressively
- keep accuracy at or above **99%**
- keep iterating until the implementation and optimization are complete

## Fixed branch

Use the branch:

~~bash
changh95/pi0
~~

Do not create a date-based autoresearch branch for this task. The working branch is already decided.

## Setup

To set up the experiment, do the following:

1. **Check out the working branch**
   Make sure you are on:

   ~~~bash
   git checkout changh95/pi0
   ~~~

2. **Read the in-scope code**
   The repository is not large enough to justify guessing. Read the relevant files first for full context.

   At minimum, inspect:

   - top-level `README.md`
   - `tt-metal/models/`
   - `tt-metal/models/experimental/`
   - any Pi-0 related implementation, config, tokenizer, preprocessing, or test code
   - any existing performance or correctness test infrastructure
   - any Blackhole-specific examples that show preferred operator, memory, or dispatch patterns

3. **Create the Docker recipe first**
   Before serious bring-up work, create a `Dockerfile` so the environment is reproducible.

   The Docker image should be designed so that a container can run with Tenstorrent device access, for example by binding:

   ~~~bash
   /dev/tenstorrent/0
   ~~~

   The Docker recipe should include all required build and runtime dependencies already expected by the repo, but should not introduce unnecessary complexity.

4. **Verify device visibility inside the container**
   Confirm that the container can see and use the Tenstorrent device.

5. **Check for existing Pi-0 code**
   Search for any current implementation or partial implementation of Pi-0 in `tt-metal/models/` or `tt-metal/models/experimental/`.

6. **Initialize experiment logging**
   Create a `results.tsv` file with just the header row. Do not commit this file.

7. **Confirm baseline state**
   Make sure the environment is stable enough to begin bring-up.

## Device reset rule

If the device hangs or crashes during development, reset it with:

~~bash
tt-smi -r
~~

Use this as the standard recovery step before retrying, unless the failure is clearly unrelated to device state.

## Development objective

The goal is not merely to make Pi-0 run once.

The goal is to produce a real implementation that:

- runs on Blackhole p300c
- matches the CPU reference output with at least **99% accuracy**
- has a solid correctness test
- is optimized for high generation speed
- is stable and repeatable

## Correctness requirement

Correctness must be validated against a reference implementation, typically CPU.

You should build a test workflow that compares the Tenstorrent implementation to the reference **layer by layer**.

The acceptance rule is:

- each important stage should be checked against reference output
- end-to-end output should remain aligned with reference behavior
- the implementation is acceptable only if overall accuracy is **99% or higher**

This means "close enough" is acceptable only within the defined threshold. Performance gains do **not** justify dropping below 99%.

## What you CAN do

- Implement Pi-0 inside the `tt-metal` codebase
- Reuse patterns from existing model implementations
- Start from any experimental Pi-0 code if present
- Add or improve tests
- Optimize graph structure, op placement, memory movement, sharding, execution order, and kernel behavior
- Explore single-chip execution optimizations on p300c
- Refactor code when it improves maintainability or performance

## What you CANNOT do

- Do not ignore correctness in exchange for speed
- Do not accept results below 99% accuracy
- Do not keep complexity that does not justify itself
- Do not treat a one-off successful run as "done"

## The first phase

The first phase is bring-up and baseline establishment.

Do the following first:

1. Find any existing Pi-0 implementation or partial implementation.
2. Make it build and run if possible.
3. Compare its outputs against CPU reference.
4. Identify missing ops, mismatches, slow paths, and obvious bottlenecks.
5. Record the baseline result in `results.tsv`.

If no working Pi-0 implementation exists, then the baseline is the first minimally functional implementation that produces comparable outputs.

## Metrics to track

Each run should measure at least:

- accuracy percent versus reference
- generation speed, such as tokens/sec or another task-appropriate throughput metric
- latency if relevant
- peak memory usage
- number of chips used
- notes about correctness mismatches or optimization strategy

You may also track:

- compile time
- prefill speed
- decode speed
- per-layer mismatch summary
- op-level hotspots
- communication overhead across chips

## Output format

At the end of a run, produce a concise summary like this:

~~text
---
accuracy_percent:     99.34
tokens_per_second:    182.7
latency_ms:           145.2
peak_memory_mb:       18320.5
num_devices:          1
status:               keep
note:                 fused attention path with layer-by-layer match above threshold
~~

You may change the exact fields if the Pi-0 workflow calls for different metrics, but always include correctness and speed.

## Logging results

When an experiment is done, log it to `results.tsv` as **tab-separated values**, not commas.

Use this header:

~~text
commit	accuracy_percent	tokens_per_second	peak_memory_gb	status	description
~~

Columns:

1. `commit`  
   Git short hash, for example `a1b2c3d`

2. `accuracy_percent`  
   Measured accuracy versus CPU reference  
   Use `0.00` for crashes

3. `tokens_per_second`  
   Measured generation throughput  
   Use `0.0` for crashes

4. `peak_memory_gb`  
   Peak memory in GB  
   Use `0.0` for crashes

5. `status`  
   One of:
   - `keep`
   - `discard`
   - `crash`

6. `description`  
   Short explanation of what the experiment changed

Example:

~~text
commit	accuracy_percent	tokens_per_second	peak_memory_gb	status	description
a1b2c3d	99.12	42.5	12.4	keep	initial naive pi0 port on single p300c
b2c3d4e	99.18	57.9	12.8	keep	optimized matmul scheduling and memory layout
c3d4e5f	98.41	71.2	13.0	discard	faster decode but accuracy below threshold
d4e5f6g	0.00	0.0	0.0	crash	multi-chip sharding attempt failed after runtime assert
~~

Do **not** commit `results.tsv`.

## The experiment loop

Once setup is complete, the experiment loop is:

1. Look at the current git state on `changh95/pi0`
2. Pick one implementation or optimization idea
3. Modify the Pi-0 implementation or its tests
4. Commit the change
5. Run the experiment
6. Compare layer-by-layer outputs against the CPU reference
7. Measure end-to-end accuracy and generation speed
8. If the run crashes, inspect logs
9. If the device is hung, run:

   ~~~bash
   tt-smi -r
   ~~~

10. Record the result in `results.tsv`
11. If the change improves performance while keeping accuracy at or above 99%, keep it
12. If accuracy drops below 99%, or performance does not improve meaningfully, revert and move on

## Crash handling

If a run fails because of something trivial, such as:

- typo
- missing import
- wrong tensor shape
- small integration bug
- stale device state
- recoverable runtime error

then fix it and re-run.

If the device is unstable or wedged, reset it with:

~~bash
tt-smi -r
~~

If the idea itself is fundamentally bad, log it as `crash` or `discard`, revert, and continue.

## Optimization philosophy

The optimization target is simple:

- maximize generation speed
- preserve at least 99% accuracy
- prefer simpler solutions when the performance benefit is similar

Examples:

- A large speedup with no meaningful accuracy loss is a clear win.
- A tiny speedup that adds a lot of hacky complexity is probably not worth keeping.
- A refactor that removes complexity while preserving performance and correctness is a win.
- Any result below 99% accuracy is not acceptable, even if it is fast.

## Completion condition

The work is complete only when all of the following are true:

- Pi-0 is implemented on Tenstorrent Blackhole p300c
- the implementation is validated against CPU reference
- layer-by-layer comparison is in place
- end-to-end accuracy is at least 99%
- generation speed has been optimized as far as reasonably possible
- the workflow is reproducible through the Docker recipe

Until then, continue the cycle:

- implement
- validate
- optimize
- measure
- keep or revert
- repeat
