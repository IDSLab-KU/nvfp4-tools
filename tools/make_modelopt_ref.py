"""Produce NVFP4 reference outputs with NVIDIA ModelOpt (run in a venv that has it).

    <modelopt-venv>/bin/python tools/make_modelopt_ref.py tests/modelopt_nvfp4_ref.pt
"""
import sys

import torch
from modelopt.torch.quantization.qtensor import NVFP4QTensor

g = torch.Generator().manual_seed(0)
cases = {
    "gauss": torch.randn(64, 256, generator=g),
    "heavy_tail": torch.randn(64, 256, generator=g) * torch.exp(2 * torch.randn(64, 256, generator=g)),
    "outlier_rows": torch.randn(32, 512, generator=g) * torch.where(torch.rand(32, 1, generator=g) < 0.1, 100.0, 1.0),
    "zero_blocks": torch.cat([torch.zeros(8, 64), torch.randn(8, 64, generator=g)], 1),
    # exact E2M1 midpoints after scaling by amax/6 (ties)
    "ties": torch.tensor([[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0]]),
    "bf16_like": (torch.randn(16, 128, generator=g) * 0.02).bfloat16().float(),
}
out = {}
for k, x in cases.items():
    q, s, s2 = NVFP4QTensor.quantize(x, 16)
    deq = q.dequantize(dtype=torch.float32, scale=s, double_scale=s2, block_sizes={-1: 16})
    out[k] = {"x": x, "deq": deq.reshape(x.shape), "block_scale": s.float(), "global_scale": s2.float()}
torch.save(out, sys.argv[1])
print("saved", list(out))
