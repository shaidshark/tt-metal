// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Experimental fused backward: computes dL_dx and packed param-grad partials in one kernel.
// Returns [dL_dx, dL_dw, dL_db], where dL_dw has shape [1,1,1,3] and dL_db [1,1,1,1].
std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> polynorm_bw_full_fused_partials(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& dL_dout_tensor,
    float w0,
    float w1,
    float w2,
    float epsilon = 1e-5F);

}  // namespace ttml::metal
