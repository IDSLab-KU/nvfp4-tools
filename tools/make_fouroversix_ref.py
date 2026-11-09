"""Reference NVFP4 Four-Over-Six (scale_rule=mse) outputs from mit-han-lab/fouroversix (PyTorch reference path).

Run in a venv that has fouroversix installed (SKIP_CUDA_BUILD=1 is enough):
    <venv>/bin/python tools/make_fouroversix_ref.py tests/fouroversix_ref.pt
"""
import sys

import torch
from fouroversix.quantize.pytorch.reference import nvfp4_fouroversix_block_scaled_quantization
from fouroversix.utils import RoundStyle, ScaleRule

E2M1_MAX, E4M3_MAX_FOS = 6.0, 256.0
g = torch.Generator().manual_seed(0)
cases = {
    "gauss": torch.randn(64, 256, generator=g),
    "heavy_tail": torch.randn(64, 256, generator=g) * torch.exp(2 * torch.randn(64, 256, generator=g)),
    "outlier_rows": torch.randn(32, 512, generator=g) * torch.where(torch.rand(32, 1, generator=g) < 0.1, 100.0, 1.0),
    "zero_blocks": torch.cat([torch.zeros(8, 64), torch.randn(8, 64, generator=g)], 1),
    "bf16_like": (torch.randn(16, 128, generator=g) * 0.02).bfloat16().float(),
}
out = {}
for k, x in cases.items():
    blocks = x.reshape(-1, 16).float()
    amax = x.abs().max().float()
    fq, scales = nvfp4_fouroversix_block_scaled_quantization(blocks, amax, scale_rule=ScaleRule.mse,
                                                             round_style=RoundStyle.nearest)
    deq = fq.float() * scales.float().reshape(-1, 1) * amax / (E2M1_MAX * E4M3_MAX_FOS)
    out[k] = {"x": x, "deq": deq.reshape(x.shape), "scales": scales.float().reshape(-1)}
torch.save(out, sys.argv[1])
print("saved", list(out))
