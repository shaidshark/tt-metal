# WIP: Enable Chaining for Causal Balanced SDPA

## Status: IMPLEMENTED - VERIFYING FOR HANG

## Context

Chaining (L1-L1 store-and-forward between cores) was disabled for balanced mode at `program_factory.cpp:831`. This forced all cores to read KV from DRAM independently, wasting bandwidth.

**Goal:** Enable chaining for balanced causal attention to improve performance.

## Key Insight: Zigzag Parity Synchronization

The zigzag mapping determines Q type by position parity:
- `pos_in_head % 2 == 0` → light Q (forward from start)
- `pos_in_head % 2 == 1` → heavy Q (backward from end)

**Critical constraint:** For chain cores at the same `q_iter_local`:
```
Core A: pos = q_chunk_start_A + q_iter_local
Core B: pos = q_chunk_start_A + q_chunk_count_A + q_iter_local
```

For same Q type (same parity): **`q_chunk_count % 2 == 0`** (EVEN count required)

When all chain cores have even q_chunk_count:
- At each `q_iter_local`, all cores have same Q type (all light or all heavy)
- All skip together OR all process together
- Chain remains synchronized naturally

## Implementation Done

### File: `ring_joint_sdpa_program_factory.cpp`

1. **Removed balanced mode exclusion** (line ~829):
```cpp
// Changed from:
if (segments.size() < 2 || args.is_balanced) {
// To:
if (segments.size() < 2) {
```

2. **Added even q_chunk_count check** (lines ~850-870):
```cpp
if (args.is_balanced) {
    bool all_even_q_chunks = true;
    for (std::size_t idx = chain_start_idx.value(); idx < segments.size(); ++idx) {
        const auto& seg = segments.at(idx);
        const auto& hw = core_work.at(seg.core_idx).head_work.at(seg.head_work_index);
        if (hw.q_chunk_count % 2 != 0) {
            all_even_q_chunks = false;
            break;
        }
    }
    if (!all_even_q_chunks) {
        log_debug(tt::LogOp, "Balanced mode: chain disabled - odd q_chunk_count");
        continue;
    }
}
```

---

## Next Steps

### Step 1: Verify the hang
```bash
pytest tests/nightly/blackhole/ccl/test_ring_joint_sdpa.py -k "mla" -v --timeout=60
```
- Confirm hang occurs (vs correctness failure or success)
- Note which test configuration triggers it

### Step 2: If hang confirmed, investigate hypotheses

#### Hypothesis 1: `q_iter_local` calculation broken with zigzag

**Location:** `ring_joint_reader.cpp:238`
```cpp
const uint32_t q_iter_local = global_q_chunk - global_q_start;
```

**Problem:** Subtracts LINEAR `global_q_start` from REMAPPED `global_q_chunk` - mixing index spaces!

**Example:**
```
Core 0, q_iter=1: linear=1, remapped=7 → q_iter_local = 7-0 = 7 (should be 1!)
Core 1, q_iter=0: linear=4, remapped=2 → q_iter_local = 2-4 = underflow!
```

**Impact:** `should_forward` condition `q_iter_local < next_core_q_chunks` uses garbage values.

**Fix:** Use `q_iter` instead:
```cpp
const bool should_forward = ... && (q_iter < next_core_q_chunks);
```

#### Hypothesis 2: Light Q skip breaks chain sync

When `ring_index < ring_id`, light Q chunks skip via `continue` before K loop.
- If ALL chain cores skip together → OK
- If some skip, some don't → deadlock

Our parity analysis says even q_chunk_count ensures sync, but verify.

#### Hypothesis 3: KV halving causes iteration mismatch

When `ring_index > ring_id`, `iter_num_kv_chunks /= 2`.
- All chain cores on same device should halve together
- Verify chain forwards correct number of K chunks

#### Hypothesis 4: First ring iteration special case

`ring_iter == 0` reads from local K/V, subsequent from gathered.
- Verify no special-case logic breaks chaining

#### Hypothesis 5: Semaphore protocol issue

Chain protocol: receiver inc sender_sem → sender waits → writes → sets receiver_sem → receiver waits
- Verify semaphores correct for balanced mode
- Verify protocol not broken by skip logic

---

## Investigation Protocol

For each hypothesis:
1. Add targeted debug logging or assertions
2. Run minimal reproducer
3. Confirm or eliminate hypothesis
4. If confirmed, implement fix and re-test

---

## Key Files

| File | Purpose |
|------|---------|
| `ring_joint_sdpa_program_factory.cpp` | Chain construction (modified) |
| `ring_joint_reader.cpp` | Chain forwarding/receiving logic |
| `ring_joint_sdpa.cpp` | Compute kernel skip logic |
| `q_chunk_remapping.hpp` | Zigzag index remapping |
| `sdpa-context.md` | Developer reference (updated) |

## Test Command
```bash
pytest tests/nightly/blackhole/ccl/test_ring_joint_sdpa.py -k "mla" -v
```
