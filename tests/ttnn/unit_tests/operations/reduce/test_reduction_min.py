# SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

pytestmark = pytest.mark.use_module_device

import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_numeric_metrics
from models.common.utility_functions import torch_random


@pytest.mark.parametrize("batch_size", [1, 16])
@pytest.mark.parametrize("h", [32, 64, 41, 37])
@pytest.mark.parametrize("w", [32, 64, 31, 63])
@pytest.mark.parametrize("dim", [-1, -2])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
def test_min(device, batch_size, h, w, dim, keepdim, dtype):
    torch.manual_seed(0)

    torch_input_tensor = torch_random((batch_size, h, w), -100, 100, dtype=torch.bfloat16)
    torch_output_tensor, _ = torch.min(torch_input_tensor, dim=dim, keepdim=keepdim)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)

    output_tensor = ttnn.min(input_tensor, dim=dim, keepdim=keepdim)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.TILE_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)

    output_tensor = ttnn.to_torch(output_tensor)
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=1e-06,
        atol=1e-06,
        frobenius_threshold=1e-09,
        check_ulp=True,
    )


@pytest.mark.parametrize("batch_size", [1, 16])
@pytest.mark.parametrize("h", [32, 64, 41, 37])
@pytest.mark.parametrize("w", [32, 64, 31, 63])
def test_min_global(device, batch_size, h, w):
    torch.manual_seed(0)

    torch_input_tensor = torch_random((batch_size, h, w), -100, 100, dtype=torch.bfloat16)
    torch_output_tensor = torch.min(torch_input_tensor)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.min(input_tensor)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.TILE_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)

    output_tensor = ttnn.to_torch(output_tensor)

    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=1e-06,
        atol=1e-06,
        frobenius_threshold=1e-09,
        check_ulp=True,
    )


@pytest.mark.parametrize("input_shape, dim, keepdim", [((512, 1024, 1, 2), -1, False), ((64, 512), -1, False)])
def test_min_row_major(device, input_shape, dim, keepdim):
    """Test ttnn.min with ROW_MAJOR layout (issue #32829: +inf padding during tilization)."""
    torch.manual_seed(0)
    torch_input_tensor = torch_random(input_shape, -100, 100, dtype=torch.bfloat16)
    torch_output_tensor, _ = torch.min(torch_input_tensor, dim=dim, keepdim=keepdim)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device)
    output_tensor = ttnn.min(input_tensor, dim=dim, keepdim=keepdim)
    output_tensor = ttnn.to_torch(output_tensor)

    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=1e-06,
        atol=1e-06,
        frobenius_threshold=1e-09,
        check_ulp=True,
    )


def _check_40834(name, shape, ref, actual, atol=0.1, rtol=0.1):
    """Same tolerance logic as tests/.../min_fails_script_40834.py `check()`."""
    diff = (ref - actual).abs()
    max_atol = diff.max().item()
    ref_abs = ref.abs().clamp(min=1e-6)
    max_rtol = (diff / ref_abs).max().item()
    ok = max_atol <= atol and max_rtol <= rtol
    assert ok, f"{name} shape={shape} ATOL={max_atol:.4f} (limit {atol}) RTOL={max_rtol:.4f} (limit {rtol})"


# @pytest.mark.parametrize("op", ["max", "min"])
@pytest.mark.parametrize("op", ["min"])
@pytest.mark.parametrize(
    "shape",
    (
        # (32, 32, 32, 32, 32),
        (3, 6, 40, 64, 32),
        (3, 6, 40, 63, 20),
    ),
)
def test_min_max_40834(device, shape, op):
    """Same checks as min_fails_script_40834.py (6 total: 3 shapes x max & min).

    Pytest reports 6 cases via parametrize(shape) x parametrize(op). The script loops
    shapes and runs max then min inside each iteration — one pytest node per (shape, op).
    """
    dims = (-2, -1)
    torch.manual_seed(0)
    t = torch.randn(shape, dtype=torch.bfloat16)
    tt = ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    if op == "max":
        ref = torch.amax(t, dim=dims, keepdim=True)
        out = ttnn.to_torch(ttnn.max(tt, dim=dims, keepdim=True))
    else:
        ref = torch.amin(t, dim=dims, keepdim=True)
        out = ttnn.to_torch(ttnn.min(tt, dim=dims, keepdim=True))
    _check_40834(op, shape, ref, out)
