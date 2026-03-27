# TTNN Division Operation (`ttnn.div`) Complete Analysis Report
## Tenstorrent Blackhole Hardware Validation

---

# Executive Summary

This report presents exhaustive accuracy testing of the `ttnn.div` operation on Tenstorrent Blackhole hardware. Testing covers both **BFloat16** and **Float32** data types with multiple filtering configurations to isolate hardware limitations.

### Test Coverage Overview

| Data Type | Configurations Tested | Total Operations |
|-----------|----------------------|------------------|
| BFloat16 | 2 (with/without subnormal filtering) × 4 sign variants | ~8.4 billion |
| Float32 | 3 (unfiltered, min_normal filtered, full filtered) | ~13.6 billion |
| **Total** | | **~22 billion operations** |

---

# Part I: BFloat16 Division Analysis

## 1.1 Test Configuration

```
Data Type:        BFloat16 (1 sign + 8 exponent + 7 mantissa bits)
Value Range:      Full BF16 bit patterns (normal range)
Test Values:      32,512 unique values per operand
Total Pairs:      1,057,030,144 per sign variant
Sign Variants:    4 (pos/pos, pos/neg, neg/pos, neg/neg)
```

---

## 1.2 BF16 Results: Without Subnormal Output Filtering

### Complete ULP Distribution by Sign Variant

| ULP Range | Pos ÷ Pos | | Pos ÷ Neg | | Neg ÷ Pos | | Neg ÷ Neg | |
|-----------|-----------|------|-----------|------|-----------|------|-----------|------|
| | Count | % | Count | % | Count | % | Count | % |
| **ULP = 0** | 640,407,903 | 60.59% | 522,434,178 | 49.42% | 522,434,178 | 49.42% | 640,407,920 | 60.59% |
| **ULP = 1** | 399,319,932 | 37.78% | 396,222,624 | 37.48% | 396,222,624 | 37.48% | 399,319,117 | 37.78% |
| **ULP = 2** | 1,487,246 | 0.14% | 0 | 0.00% | 0 | 0.00% | 1,486,743 | 0.14% |
| **ULP 3-10** | 4,187,303 | 0.40% | 0 | 0.00% | 0 | 0.00% | 4,185,127 | 0.40% |
| **ULP 11-100** | 6,735,488 | 0.64% | 0 | 0.00% | 0 | 0.00% | 6,738,208 | 0.64% |
| **ULP > 100** | 4,892,272 | 0.46% | 138,373,342 | 13.09% | 138,373,342 | 13.09% | 4,893,029 | 0.46% |

### Summary Metrics (Without Filtering)

| Metric | Pos ÷ Pos | Pos ÷ Neg | Neg ÷ Pos | Neg ÷ Neg |
|--------|-----------|-----------|-----------|-----------|
| **Total Pairs** | 1,057,030,144 | 1,057,030,144 | 1,057,030,144 | 1,057,030,144 |
| **ULP ≤ 1** | 98.36% | 86.91% | 86.91% | 98.36% |
| **Total Mismatches (ULP > 1)** | 17,302,309 (1.64%) | 138,373,342 (13.09%) | 138,373,342 (13.09%) | 17,303,107 (1.64%) |
| **Global Max ULP** | 16,511 | 49,279 | 49,279 | 16,511 |

### Visual Distribution (Without Filtering)

```
                    BF16 ULP DISTRIBUTION - WITHOUT FILTERING

SAME-SIGN (pos/pos, neg/neg):
  ULP=0   ████████████████████████████████████████████████████████████  60.59%
  ULP=1   █████████████████████████████████████                         37.78%
  ULP=2   ▏                                                              0.14%
  ULP>100 ▏                                                              0.46%

MIXED-SIGN (pos/neg, neg/pos):
  ULP=0   █████████████████████████████████████████████████              49.42%
  ULP=1   █████████████████████████████████████                          37.48%
  ULP=2                                                                   0.00%
  ULP>100 █████████████                                                  13.09%
```

---

## 1.3 BF16 Results: With Subnormal Output Filtering

When filtering outputs where `|result| ≤ 1.175494351e-38` (subnormal region):

### Complete ULP Distribution by Sign Variant (Filtered)

| ULP Range | Pos ÷ Pos | | Pos ÷ Neg | | Neg ÷ Pos | | Neg ÷ Neg | |
|-----------|-----------|------|-----------|------|-----------|------|-----------|------|
| | Count | % | Count | % | Count | % | Count | % |
| **ULP = 0** | 392,364,111 | 49.49% | 392,362,866 | 49.49% | 392,362,866 | 49.49% | 392,364,128 | 49.49% |
| **ULP = 1** | 396,189,823 | 49.98% | 396,215,694 | 49.98% | 396,215,694 | 49.98% | 396,189,008 | 49.98% |
| **ULP = 2** | 1,109 | 0.00% | 0 | 0.00% | 0 | 0.00% | 606 | 0.00% |
| **ULP 3-10** | 6,141 | 0.00% | 0 | 0.00% | 0 | 0.00% | 3,965 | 0.00% |
| **ULP 11-100** | 17,280 | 0.00% | 0 | 0.00% | 0 | 0.00% | 20,000 | 0.00% |
| **ULP > 100** | 4,161,504 | 0.53% | 4,161,408 | 0.52% | 4,161,408 | 0.52% | 4,162,261 | 0.53% |

### Summary Metrics (With Filtering)

| Metric | Pos ÷ Pos | Pos ÷ Neg | Neg ÷ Pos | Neg ÷ Neg |
|--------|-----------|-----------|-----------|-----------|
| **Valid Outputs** | 792,739,968 | 792,739,968 | 792,739,968 | 792,739,968 |
| **Filtered Out** | 264,290,176 (25.0%) | 264,290,176 (25.0%) | 264,290,176 (25.0%) | 264,290,176 (25.0%) |
| **ULP ≤ 1** | 99.47% | 99.48% | 99.48% | 99.47% |
| **Total Mismatches (ULP > 1)** | 4,186,034 (0.53%) | 4,161,408 (0.52%) | 4,161,408 (0.52%) | 4,186,832 (0.53%) |
| **Global Max ULP** | 16,511 | 49,279 | 49,279 | 16,511 |

### Visual Distribution (With Filtering)

```
                    BF16 ULP DISTRIBUTION - WITH SUBNORMAL FILTERING

ALL SIGN VARIANTS (nearly identical after filtering):
  ULP=0   █████████████████████████████████████████████████              49.49%
  ULP=1   ██████████████████████████████████████████████████             49.98%
  ULP=2   ▏                                                              ~0.00%
  ULP>100 ▏                                                              ~0.52%

  Note: Sign variant differences nearly eliminated after filtering
```

---

## 1.4 BF16 Comparative Analysis: Filtering Impact

### Before vs After Filtering Comparison

| Metric | Without Filtering | With Filtering | Improvement |
|--------|-------------------|----------------|-------------|
| **Same-Sign ULP ≤ 1** | 98.36% | 99.47% | +1.11% |
| **Mixed-Sign ULP ≤ 1** | 86.91% | 99.48% | +12.57% |
| **Same-Sign ULP > 100** | 0.46% | 0.53% | −0.07% |
| **Mixed-Sign ULP > 100** | 13.09% | 0.52% | **+12.57%** |
| **Sign Variant Disparity** | 11.45% | 0.01% | **Eliminated** |

### Key Observations - BF16

1. **Subnormal filtering eliminates sign variant differences**: Without filtering, mixed-sign operations have 8× higher error rate. With filtering, all variants perform identically.

2. **ULP distribution shift**: Filtering removes the 60%/38% split (ULP=0/ULP=1) and creates a 50%/50% distribution, indicating the filtered region contained mostly exact matches.

3. **Persistent high ULP errors**: ~0.52% of results still have ULP > 100 even after filtering, indicating some errors are not subnormal-related.

4. **Max ULP unchanged**: Filtering does not reduce the maximum ULP (16,511 for same-sign, 49,279 for mixed-sign), suggesting these extreme errors occur in the normal output range.

---

# Part II: Float32 Division Analysis

## 2.1 Test Configuration

```
Data Type:        Float32 (1 sign + 8 exponent + 23 mantissa bits)
Precision:        ~7.2 decimal digits
Normal Range:     [1.175494351e-38, 3.402823466e+38]
```

### Test Configurations

| Configuration | Description | Total Pairs |
|---------------|-------------|-------------|
| **Unfiltered** | Full FP32 normal range | 881,258,596 |
| **min_normal filtered** | Exclude outputs ≤ min_normal | 6,349,858,596 |
| **min_normal + max_subnormal filtered** | Additional subnormal boundary filtering | 6,349,858,596 |

---

## 2.2 FP32 Results: Unfiltered (Full Range)

### ULP Distribution

| ULP Range | Count | Percentage |
|-----------|-------|------------|
| **ULP = 0** | 598,585,272 | 67.92% |
| **ULP = 1** | 267,637,532 | 30.37% |
| **ULP = 2** | 5,706,908 | 0.65% |
| **ULP 3-10** | 1 | 0.00% |
| **ULP 11-100** | 1 | 0.00% |
| **ULP > 100** | 9,328,882 | 1.06% |
| **Total** | 881,258,596 | 100.00% |

### Summary

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FP32 DIVISION - UNFILTERED                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  Total Pairs:          881,258,596                                          │
│  Max ULP:              2,139,095,040                                        │
│  ULP ≤ 1:              98.29%                                               │
│  ULP > 100:            1.06% (9,328,882 cases)                              │
│  Status:               ❌ FAILED (Max ULP exceeds threshold)                │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2.3 FP32 Results: min_normal Filtered

Filtering condition: Exclude outputs where `|result| ≤ min_normal (1.175e-38)`

Range tested: `[-1e15, -1e-15] ∪ [1e-15, 1e15]`

### ULP Distribution

| ULP Range | Count | Percentage |
|-----------|-------|------------|
| **ULP = 0** | 4,281,021,618 | 67.42% |
| **ULP = 1** | 1,957,930,636 | 30.83% |
| **ULP = 2** | 44,505,248 | 0.70% |
| **ULP 3-10** | 2 | 0.00% |
| **ULP 11-100** | 13 | 0.00% |
| **ULP > 100** | 66,401,079 | 1.05% |
| **Total** | 6,349,858,596 | 100.00% |

### Summary

```
┌─────────────────────────────────────────────────────────────────────────────┐
│           FP32 DIVISION - min_normal OVERFLOW FILTERED                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  Total Pairs:          6,349,858,596                                        │
│  Range:                [-1e15, -1e-15] ∪ [1e-15, 1e15]                      │
│  Max ULP:              2,139,095,040                                        │
│  ULP ≤ 1:              98.26%                                               │
│  ULP ≤ 2:              98.96%                                               │
│  ULP > 100:            1.05% (66,401,079 cases)                             │
│  Status:               ⚠️ High ULP cases persist in overflow region         │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2.4 FP32 Results: min_normal + max_subnormal Filtered

Filtering condition: Exclude outputs in both subnormal and overflow regions

### ULP Distribution

| ULP Range | Count | Percentage |
|-----------|-------|------------|
| **ULP = 0** | 4,282,791,912 | 67.45% |
| **ULP = 1** | 1,956,457,511 | 30.81% |
| **ULP = 2** | 43,992,433 | 0.69% |
| **ULP 3-10** | 1 | 0.00% |
| **ULP 11-100** | 3 | 0.00% |
| **ULP > 100** | 66,616,736 | 1.05% |
| **Total** | 6,349,858,596 | 100.00% |

### Summary

```
┌─────────────────────────────────────────────────────────────────────────────┐
│      FP32 DIVISION - min_normal + max_subnormal OVERFLOW FILTERED          │
├─────────────────────────────────────────────────────────────────────────────┤
│  Total Pairs:          6,349,858,596                                        │
│  Max ULP:              2,139,095,040                                        │
│  ULP ≤ 1:              98.26%                                               │
│  ULP ≤ 2:              98.95%                                               │
│  ULP > 100:            1.05% (66,616,736 cases)                             │
│  Status:               ⚠️ Similar to min_normal filtering alone             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2.5 FP32 Comparative Analysis: Filtering Impact

### Comparison Across Filtering Configurations

| Metric | Unfiltered | min_normal Filtered | Full Filtered |
|--------|------------|---------------------|---------------|
| **Total Pairs** | 881,258,596 | 6,349,858,596 | 6,349,858,596 |
| **ULP = 0** | 67.92% | 67.42% | 67.45% |
| **ULP = 1** | 30.37% | 30.83% | 30.81% |
| **ULP = 2** | 0.65% | 0.70% | 0.69% |
| **ULP > 100** | 1.06% | 1.05% | 1.05% |
| **Max ULP** | 2,139,095,040 | 2,139,095,040 | 2,139,095,040 |

### Key Observations - FP32

1. **Consistent ULP distribution**: All three configurations show nearly identical ULP distribution percentages, indicating the error pattern is consistent across the tested range.

2. **Persistent ~1% catastrophic errors**: Approximately 1.05% of results have ULP > 100 regardless of filtering, suggesting these errors occur in the normal output range.

3. **Max ULP unchanged**: The maximum ULP (2,139,095,040 ≈ 2^31) remains constant, indicating complete output failures at certain input combinations.

4. **Filtering provides scale, not accuracy**: The filtered tests cover 7× more pairs but maintain the same accuracy profile.

---

# Part III: Cross-Data Type Comparison

## 3.1 BF16 vs FP32 Summary

| Metric | BF16 (Unfiltered) | BF16 (Filtered) | FP32 (Unfiltered) | FP32 (Filtered) |
|--------|-------------------|-----------------|-------------------|-----------------|
| **Mantissa Bits** | 7 | 7 | 23 | 23 |
| **ULP = 0** | 49-61% | ~49.5% | 67.92% | 67.45% |
| **ULP = 1** | 37-38% | ~50.0% | 30.37% | 30.81% |
| **ULP ≤ 1** | 86.9-98.4% | 99.47% | 98.29% | 98.26% |
| **ULP > 100** | 0.46-13.09% | 0.52% | 1.06% | 1.05% |
| **Max ULP (Same-sign)** | 16,511 | 16,511 | N/A | N/A |
| **Max ULP (Mixed-sign)** | 49,279 | 49,279 | N/A | N/A |
| **Max ULP (Overall)** | 49,279 | 49,279 | 2,139,095,040 | 2,139,095,040 |

## 3.2 Error Classification

| ULP Range | Classification | BF16 Impact | FP32 Impact |
|-----------|----------------|-------------|-------------|
| 0 | Exact match | 49-61% | 67-68% |
| 1 | Rounding error | 37-50% | 30-31% |
| 2 | Minor error | 0-0.14% | 0.65-0.70% |
| 3-100 | Significant error | 0-1.04% | ~0% |
| >100 | Catastrophic error | 0.46-13.09% | 1.05-1.06% |

---

# Part IV: Summary Tables

## 4.1 BFloat16 Quick Reference

### Without Subnormal Filtering

| Scenario | Max ULP | ULP ≤ 1 | ULP > 100 | Status |
|----------|---------|---------|-----------|--------|
| pos ÷ pos | 16,511 | 98.36% | 0.46% | ✅ |
| neg ÷ neg | 16,511 | 98.36% | 0.46% | ✅ |
| pos ÷ neg | 49,279 | 86.91% | 13.09% | ⚠️ |
| neg ÷ pos | 49,279 | 86.91% | 13.09% | ⚠️ |

### With Subnormal Filtering

| Scenario | Max ULP | ULP ≤ 1 | ULP > 100 | Status |
|----------|---------|---------|-----------|--------|
| pos ÷ pos | 16,511 | 99.47% | 0.53% | ✅ |
| neg ÷ neg | 16,511 | 99.47% | 0.53% | ✅ |
| pos ÷ neg | 49,279 | 99.48% | 0.52% | ✅ |
| neg ÷ pos | 49,279 | 99.48% | 0.52% | ✅ |

## 4.2 Float32 Quick Reference

| Configuration | Total Pairs | Max ULP | ULP ≤ 1 | ULP > 100 | Status |
|---------------|-------------|---------|---------|-----------|--------|
| Unfiltered | 881M | 2.1B | 98.29% | 1.06% | ⚠️ |
| min_normal filtered | 6.35B | 2.1B | 98.26% | 1.05% | ⚠️ |
| Full filtered | 6.35B | 2.1B | 98.26% | 1.05% | ⚠️ |

---

# Conclusion

## Final Accuracy Summary

| Data Type | Condition | Max ULP | ULP ≤ 1 | ULP > 100 |
|-----------|-----------|---------|---------|-----------|
| **BF16** | Same-sign, unfiltered | 16,511 | 98.36% | 0.46% |
| **BF16** | Mixed-sign, unfiltered | 49,279 | 86.91% | 13.09% |
| **BF16** | Same-sign, filtered | 16,511 | 99.47% | 0.53% |
| **BF16** | Mixed-sign, filtered | 49,279 | 99.48% | 0.52% |
| **FP32** | Unfiltered | 2,139,095,040 | 98.29% | 1.06% |
| **FP32** | Filtered | 2,139,095,040 | 98.26% | 1.05% |

## Key Findings

1. **BF16 Sign Variant Issue**: Mixed-sign BF16 division shows 8× higher error rate (13.09% vs 0.46% ULP > 100) without filtering. This disparity is eliminated with subnormal filtering.

2. **Subnormal Filtering Effectiveness**:
   - BF16: Improves mixed-sign accuracy from 86.91% to 99.48% (ULP ≤ 1)
   - FP32: Minimal impact (~0.03% difference)

3. **Persistent High-ULP Errors**: Both data types maintain ~0.5-1% of results with ULP > 100 even after filtering, indicating errors in the normal output range.

4. **Max ULP Values**:
   - BF16: 16,511 (same-sign), 49,279 (mixed-sign) - consistent across filtering
   - FP32: 2,139,095,040 (~2^31) - indicates complete output failures

5. **Overall Accuracy**: ~98-99% of operations achieve ULP ≤ 1 across both data types when properly filtered.

---
