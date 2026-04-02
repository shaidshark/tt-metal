// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel_addrmod.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// Comparison ops use int32 subtract (whose result is also in the int32 range) + sign check.
// In order to avoid overflow for inputs of opposite signs, the output is determined directly from a sign check.
template <bool APPROXIMATION_MODE, int ITERATIONS, SfpuType RELATIONAL_OP>
inline void calculate_binary_comp_int32(const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        // size of each tile in Dest is 64 rows
        constexpr uint dst_tile_size = 64;
        // operand A
        TT_SFPLOAD(p_sfpu::LREG0, INT32, ADDR_MOD_7, dst_index_in0 * dst_tile_size);
        // operand B
        TT_SFPLOAD(p_sfpu::LREG1, INT32, ADDR_MOD_7, dst_index_in1 * dst_tile_size);

        // Extract sign bits of A and B
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
        TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG3, 0);
        TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, 1);
        TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG3, p_sfpu::LREG3, 1);

        // LREG_3 -> 0 for inputs of same sign, 1 for inputs of different signs
        TTI_SFPXOR(0, p_sfpu::LREG2, p_sfpu::LREG3, 0);

        if constexpr (RELATIONAL_OP == SfpuType::lt) {
            // if (LREG_3 == 0) -> use int32 subtract + extract sign
            TTI_SFPSETCC(0, p_sfpu::LREG3, 0 /*unused*/, SFPSETCC_MOD1_LREG_EQ0);
            // (A - B) -> Use 6 or LO16 as imod to convert operand B to 2's complement
            TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, 6);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);
            // else -> load 0 for inputs of opposite signs
            TTI_SFPCOMPC(0 /*unused*/, 0 /*unused*/, 0 /*unused*/, 0 /*unused*/);
            TTI_SFPLOADI(p_sfpu::LREG1, SFPLOADI_MOD0_USHORT, 0x00);
            // Load 1 if input A is negative
            TTI_SFPSETCC(0, p_sfpu::LREG2, 0, SFPSETCC_MOD1_LREG_NE0);
            TTI_SFPLOADI(p_sfpu::LREG1, SFPLOADI_MOD0_USHORT, 0x01);
            TTI_SFPENCC(0, 0, 0, 0);

            // LREG_1 -> dest
            TT_SFPSTORE(p_sfpu::LREG1, INT32, ADDR_MOD_7, dst_index_out * dst_tile_size);

        } else if constexpr (RELATIONAL_OP == SfpuType::gt) {
            // if (LREG_3 == 0) -> use int32 subtract + extract sign
            TTI_SFPSETCC(0, p_sfpu::LREG3, 0, SFPSETCC_MOD1_LREG_EQ0);
            // (B - A) -> Use 6 or LO16 as imod to convert operand B to 2's complement
            TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 6);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, 1);
            // else -> load 0 for inputs of opposite signs
            TTI_SFPCOMPC(0 /*unused*/, 0 /*unused*/, 0 /*unused*/, 0 /*unused*/);
            TTI_SFPLOADI(p_sfpu::LREG0, SFPLOADI_MOD0_USHORT, 0x00);
            // Load 1 if input A is non-negative
            TTI_SFPSETCC(0, p_sfpu::LREG2, 0, SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPLOADI(p_sfpu::LREG0, SFPLOADI_MOD0_USHORT, 0x01);
            TTI_SFPENCC(0, 0, 0, 0);

            // LREG_0 -> dest
            TT_SFPSTORE(p_sfpu::LREG0, INT32, ADDR_MOD_7, dst_index_out * dst_tile_size);

        } else if constexpr (RELATIONAL_OP == SfpuType::ge) {
            // Implement GE by using LT logic and then inverting the result
            TTI_SFPSETCC(0, p_sfpu::LREG3, 0 /*unused*/, SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, 6);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);
            TTI_SFPCOMPC(0 /*unused*/, 0 /*unused*/, 0 /*unused*/, 0 /*unused*/);
            TTI_SFPLOADI(p_sfpu::LREG1, SFPLOADI_MOD0_USHORT, 0x00);
            TTI_SFPSETCC(0, p_sfpu::LREG2, 0, SFPSETCC_MOD1_LREG_NE0);
            TTI_SFPLOADI(p_sfpu::LREG1, SFPLOADI_MOD0_USHORT, 0x01);
            TTI_SFPENCC(0, 0, 0, 0);

            // XOR with 1 to invert the result
            TTI_SFPLOADI(p_sfpu::LREG7, SFPLOADI_MOD0_USHORT, 0x01);
            TTI_SFPXOR(0, p_sfpu::LREG7, p_sfpu::LREG1, 0);

            // LREG_1 -> dest
            TT_SFPSTORE(p_sfpu::LREG1, INT32, ADDR_MOD_7, dst_index_out * dst_tile_size);

        } else if constexpr (RELATIONAL_OP == SfpuType::le) {
            // Implements LE by using GT logic and then inverting the result
            TTI_SFPSETCC(0, p_sfpu::LREG3, 0, SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 6);
            TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, 1);
            TTI_SFPCOMPC(0 /*unused*/, 0 /*unused*/, 0 /*unused*/, 0 /*unused*/);
            TTI_SFPLOADI(p_sfpu::LREG0, SFPLOADI_MOD0_USHORT, 0x00);
            TTI_SFPSETCC(0, p_sfpu::LREG2, 0, SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPLOADI(p_sfpu::LREG0, SFPLOADI_MOD0_USHORT, 0x01);
            TTI_SFPENCC(0, 0, 0, 0);

            // XOR with 1 to invert the result
            TTI_SFPLOADI(p_sfpu::LREG7, SFPLOADI_MOD0_USHORT, 0x01);
            TTI_SFPXOR(0, p_sfpu::LREG7, p_sfpu::LREG0, 0);

            // LREG_0 -> dest
            TT_SFPSTORE(p_sfpu::LREG0, INT32, ADDR_MOD_7, dst_index_out * dst_tile_size);
        }

        sfpi::dst_reg++;
    }
}

// IEEE-754 float32 NaN: exponent all 1s and nonzero mantissa => |bits| > 0x7F800000.
sfpi_inline auto is_nan(sfpi::vInt abs_bits) { return abs_bits > 0x7F800000; }
// IEEE-754 float32 infinity: exponent all 1s, mantissa zero => |bits| == 0x7F800000.
sfpi_inline auto is_inf(sfpi::vInt abs_bits) { return abs_bits == 0x7F800000; }

template <SfpuType Op>
inline constexpr bool is_fp32_equal_compare_v = Op == SfpuType::eq || Op == SfpuType::ne;

template <SfpuType Op>
inline constexpr bool is_fp32_ordered_compare_v =
    Op == SfpuType::lt || Op == SfpuType::gt || Op == SfpuType::le || Op == SfpuType::ge;

template <SfpuType Op>
inline constexpr bool is_fp32_compare_v = is_fp32_equal_compare_v<Op> || is_fp32_ordered_compare_v<Op>;

template <SfpuType RELATIONAL_OP, std::enable_if_t<is_fp32_equal_compare_v<RELATIONAL_OP>, int> = 0>
sfpi_inline sfpi::vFloat binary_comp_fp32_equal_mask(sfpi::vFloat in0, sfpi::vFloat in1) {
    sfpi::vFloat TRUE;
    sfpi::vFloat FALSE;
    if constexpr (RELATIONAL_OP == SfpuType::eq) {
        TRUE = 1.0f;
        FALSE = 0.0f;
    } else {
        TRUE = 0.0f;
        FALSE = 1.0f;
    }
    sfpi::vFloat mask = FALSE;
    sfpi::vInt in0_bits = sfpi::reinterpret<sfpi::vInt>(in0);
    sfpi::vInt in1_bits = sfpi::reinterpret<sfpi::vInt>(in1);
    sfpi::vInt in0_abs = in0_bits & 0x7FFFFFFF;
    sfpi::vInt in1_abs = in1_bits & 0x7FFFFFFF;

    // Note: In Blackhole, (-0.0 != 0.0); (in0_abs == 0 && in1_abs == 0) fixes ±0.
    // Identical +inf/-inf bit patterns: eq true, ne false. Apply before NaN strip so ne is not
    // confused with unordered NaN (NaN lanes cleared below).
    v_if((in0 == in1) || (in0_abs == 0 && in1_abs == 0) || ((in0_bits == in1_bits) && is_inf(in0_abs))) { mask = TRUE; }
    v_endif;
    v_if(is_nan(in0_abs) || is_nan(in1_abs)) { mask = FALSE; }
    v_endif;
    return mask;
}

template <SfpuType RELATIONAL_OP, std::enable_if_t<is_fp32_ordered_compare_v<RELATIONAL_OP>, int> = 0>
sfpi_inline sfpi::vFloat binary_comp_fp32_ordered_mask(sfpi::vFloat in0, sfpi::vFloat in1) {
    sfpi::vInt in0_bits = sfpi::reinterpret<sfpi::vInt>(in0);
    sfpi::vInt in1_bits = sfpi::reinterpret<sfpi::vInt>(in1);
    sfpi::vInt in0_abs = in0_bits & 0x7FFFFFFF;
    sfpi::vInt in1_abs = in1_bits & 0x7FFFFFFF;
    sfpi::vFloat result = 0.0f;

    // +inf/+inf and -inf/-inf: IEEE tie rules (lt/gt false, le/ge true).

    if constexpr (RELATIONAL_OP == SfpuType::lt) {
        v_if(in0 < in1) { result = 1.0f; }
        v_endif;
        v_if((in0_bits == in1_bits) && is_inf(in0_abs)) { result = 0.0f; }
        v_endif;
    } else if constexpr (RELATIONAL_OP == SfpuType::gt) {
        v_if(in0 > in1) { result = 1.0f; }
        v_endif;
        v_if((in0_bits == in1_bits) && is_inf(in0_abs)) { result = 0.0f; }
        v_endif;
    } else if constexpr (RELATIONAL_OP == SfpuType::le) {
        v_if(in0 <= in1) { result = 1.0f; }
        v_endif;
        v_if((in0_bits == in1_bits) && is_inf(in0_abs)) { result = 1.0f; }
        v_endif;
    } else {
        v_if(in0 >= in1) { result = 1.0f; }
        v_endif;
        v_if((in0_bits == in1_bits) && is_inf(in0_abs)) { result = 1.0f; }
        v_endif;
    }

    // ±0.0 vs ±0.0: IEEE ties (all equal); HW may order -0 and +0.
    if constexpr (RELATIONAL_OP == SfpuType::lt || RELATIONAL_OP == SfpuType::gt) {
        v_if((in0_abs == 0) && (in1_abs == 0)) { result = 0.0f; }
        v_endif;
    } else {
        v_if((in0_abs == 0) && (in1_abs == 0)) { result = 1.0f; }
        v_endif;
    }

    v_if(is_nan(in0_abs) || is_nan(in1_abs)) { result = 0.0f; }
    v_endif;
    return result;
}

// Float32 binary comparisons.
// - lt/gt/le/ge: binary_comp_fp32_ordered_mask.
// - eq/ne: binary_comp_fp32_equal_mask.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType RELATIONAL_OP,
    std::enable_if_t<is_fp32_compare_v<RELATIONAL_OP>, int> = 0>
inline void calculate_binary_comp_fp32(const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    constexpr uint dst_tile_size_sfpi = 32;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result = 0.0f;

        if constexpr (RELATIONAL_OP == SfpuType::eq) {
            result = binary_comp_fp32_equal_mask<SfpuType::eq>(in0, in1);
        } else if constexpr (RELATIONAL_OP == SfpuType::ne) {
            result = binary_comp_fp32_equal_mask<SfpuType::ne>(in0, in1);
        } else if constexpr (RELATIONAL_OP == SfpuType::lt) {
            result = binary_comp_fp32_ordered_mask<SfpuType::lt>(in0, in1);
        } else if constexpr (RELATIONAL_OP == SfpuType::gt) {
            result = binary_comp_fp32_ordered_mask<SfpuType::gt>(in0, in1);
        } else if constexpr (RELATIONAL_OP == SfpuType::le) {
            result = binary_comp_fp32_ordered_mask<SfpuType::le>(in0, in1);
        } else if constexpr (RELATIONAL_OP == SfpuType::ge) {
            result = binary_comp_fp32_ordered_mask<SfpuType::ge>(in0, in1);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

}  //  namespace ckernel::sfpu
