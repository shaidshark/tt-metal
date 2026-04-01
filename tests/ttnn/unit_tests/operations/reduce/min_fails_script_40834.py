import torch
import ttnn


def check(name, shape, ref, actual, atol=0.1, rtol=0.1):
    diff = (ref - actual).abs()
    max_atol = diff.max().item()
    ref_abs = ref.abs().clamp(min=1e-6)
    max_rtol = (diff / ref_abs).max().item()
    ok = max_atol <= atol and max_rtol <= rtol
    status = "PASS" if ok else "FAIL"
    print(f"  {name:4s} {str(shape):>30s}  {status}  ATOL={max_atol:.4f}  RTOL={max_rtol:.4f}")
    return ok


device = ttnn.open_device(device_id=0)
dims = (-2, -1)
all_pass = True

for shape in [(32, 32, 32, 32, 32), (3, 6, 40, 64, 32), (3, 6, 40, 63, 20)]:
    torch.manual_seed(0)
    t = torch.randn(shape, dtype=torch.bfloat16)
    tt = ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    max_ref = torch.amax(t, dim=dims, keepdim=True)
    max_out = ttnn.to_torch(ttnn.max(tt, dim=dims, keepdim=True))
    all_pass &= check("max", shape, max_ref, max_out)

    min_ref = torch.amin(t, dim=dims, keepdim=True)
    min_out = ttnn.to_torch(ttnn.min(tt, dim=dims, keepdim=True))
    all_pass &= check("min", shape, min_ref, min_out)

ttnn.close_device(device)
assert all_pass, "One or more checks failed"
