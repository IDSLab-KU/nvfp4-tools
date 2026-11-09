"""FP4 fake-quantization (NVFP4, MXFP4) in plain PyTorch.

NVFP4 (NVIDIA Blackwell):
  values  E2M1 (+-{0, 0.5, 1, 1.5, 2, 3, 4, 6})
  block   16 contiguous elements along the reduction (K) dimension
  scale   E4M3 per block, times one FP32 per-tensor scale
  global_scale = amax(tensor) / (6 * 448)
  block_scale  = e4m3(amax(block) / 6 / global_scale)
  x_hat        = e2m1_rne(x / (block_scale * global_scale)) * block_scale * global_scale
This follows NVIDIA ModelOpt's NVFP4QTensor (zero blocks get scale 1.0).

MXFP4 (OCP MX v1.0):
  block 32, scale E8M0 = 2^(floor(log2(amax)) - 2), elements saturate at +-6.

Everything returns the dequantized tensor in the input dtype ("fake quant"), so
it runs on any GPU. Rounding is round-to-nearest-even unless stochastic=True.
"""

from __future__ import annotations

import torch

E2M1_MAX = 6.0
E4M3_MAX = 448.0
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def cast_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E2M1 value, ties to even mantissa, saturate at 6."""
    a = x.abs()
    q = torch.zeros_like(a)
    q = torch.where(a > 0.25, 0.5, q)
    q = torch.where(a >= 0.75, 1.0, q)
    q = torch.where(a > 1.25, 1.5, q)
    q = torch.where(a >= 1.75, 2.0, q)
    q = torch.where(a > 2.5, 3.0, q)
    q = torch.where(a >= 3.5, 4.0, q)
    q = torch.where(a > 5.0, 6.0, q)
    return torch.copysign(q, x)


def cast_e2m1_stochastic(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stochastic rounding onto the E2M1 grid (unbiased inside [-6, 6])."""
    grid = E2M1_GRID.to(x.device, torch.float32)
    a = x.abs().float().clamp(max=E2M1_MAX)
    hi_idx = torch.searchsorted(grid, a, right=False).clamp(max=len(grid) - 1)
    lo_idx = (hi_idx - 1).clamp(min=0)
    lo, hi = grid[lo_idx], grid[hi_idx]
    span = (hi - lo).clamp(min=1e-12)
    p_hi = torch.where(hi == lo, torch.zeros_like(a), (a - lo) / span)
    u = torch.rand(a.shape, device=a.device, generator=generator)
    q = torch.where(u < p_hi, hi, lo)
    return torch.copysign(q, x.float())


def _blocks(x: torch.Tensor, block: int) -> tuple[torch.Tensor, int]:
    k = x.shape[-1]
    pad = (-k) % block
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x.reshape(*x.shape[:-1], -1, block), pad


def nvfp4_scales(x: torch.Tensor, global_amax: torch.Tensor | float | None = None, block: int = 16):
    """Return (blocks, e4m3 block scale as float, global_scale)."""
    xb, pad = _blocks(x.float(), block)
    if global_amax is None:
        global_amax = xb.abs().amax()
    global_amax = torch.as_tensor(global_amax, dtype=torch.float32, device=x.device)
    global_scale = global_amax / (E2M1_MAX * E4M3_MAX)
    global_scale = torch.where(global_scale == 0, torch.ones_like(global_scale), global_scale)
    block_amax = xb.abs().amax(-1, keepdim=True)
    s = block_amax / E2M1_MAX / global_scale
    s = torch.where(block_amax == 0, torch.ones_like(s), s)
    s = s.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).float()
    return xb, s, global_scale, pad


def nvfp4_fake(x: torch.Tensor, global_amax=None, block: int = 16, stochastic: bool = False,
               scale_override: torch.Tensor | None = None) -> torch.Tensor:
    """Fake-quantize x to NVFP4 along the last dim.

    scale_override: per-block E4M3 scales (as float) to use instead of amax/6,
    e.g. the "four over six" search.
    """
    shape, dtype = x.shape, x.dtype
    xb, s, gs, pad = nvfp4_scales(x, global_amax, block)
    if scale_override is not None:
        s = scale_override
    scale = s * gs
    y = xb / scale
    q = cast_e2m1_stochastic(y) if stochastic else cast_e2m1(y)
    out = (q * scale).reshape(*shape[:-1], -1)
    if pad:
        out = out[..., : shape[-1]]
    return out.to(dtype)


def _e2m1_round_fos(x: torch.Tensor) -> torch.Tensor:
    """E2M1 round-to-nearest-even as written in fouroversix (same as cast_e2m1 for |x| <= 6.5)."""
    a = x.abs()
    step1 = torch.round(2 * a) / 2
    step2 = torch.round(a)
    step3 = 2 * torch.round(a / 2)
    m1, m2 = a < 2, a < 4
    return x.sign() * (step1 * m1 + step2 * (~m1) * m2 + step3 * (~m1) * (~m2))


def nvfp4_fake_4over6(x: torch.Tensor, global_amax=None, block: int = 16) -> torch.Tensor:
    """Four Over Six (Cook et al.), scale_rule="mse", matching mit-han-lab/fouroversix bit for bit.

    The tensor scale uses 256 (not 448) as the E4M3 maximum, so a block scale can grow by 6/4 = 1.5
    and still fit in E4M3. Per block, quantize with max -> 6 and with max -> 4 (scale x 1.5) and keep
    the one with lower squared error. (An earlier version here used 448 and clipped the "4" scales of
    the largest blocks, which made it worse than plain RTN on Qwen3-30B.)
    """
    shape, dtype = x.shape, x.dtype
    xb, pad = _blocks(x.float(), block)
    amax = xb.abs().amax() if global_amax is None else torch.as_tensor(global_amax, dtype=torch.float32,
                                                                        device=x.device)
    if amax == 0:
        return torch.zeros_like(x)
    c = torch.tensor(E2M1_MAX * 256.0, dtype=torch.float32, device=x.device)
    encode = c / amax
    decode = 1 / (c / amax)
    hp6 = xb.abs().amax(-1) / torch.tensor(E2M1_MAX, dtype=torch.float32, device=x.device) * encode
    outs, errs = [], []
    for hp in (hp6, hp6 * 1.5):
        sc = hp.to(torch.float8_e4m3fn).float().unsqueeze(-1)
        scaled = torch.where(sc != 0, xb * (1 / (decode * sc)), 0)
        deq = _e2m1_round_fos(scaled) * sc * amax / c
        outs.append(deq)
        errs.append(((deq - xb) ** 2).sum(-1, keepdim=True))
    out = torch.where(errs[1] < errs[0], outs[1], outs[0]).reshape(*shape[:-1], -1)
    if pad:
        out = out[..., : shape[-1]]
    return out.to(dtype)


def mxfp4_fake(x: torch.Tensor, block: int = 32, stochastic: bool = False) -> torch.Tensor:
    shape, dtype = x.shape, x.dtype
    xb, pad = _blocks(x.float(), block)
    amax = xb.abs().amax(-1, keepdim=True)
    e = torch.floor(torch.log2(amax.clamp(min=2.0 ** -127))) - 2  # emax(E2M1) = 2
    scale = torch.exp2(e.clamp(-127, 127))
    y = xb / scale
    q = cast_e2m1_stochastic(y) if stochastic else cast_e2m1(y)
    out = (q * scale).reshape(*shape[:-1], -1)
    if pad:
        out = out[..., : shape[-1]]
    return out.to(dtype)


def fp8_fake(x: torch.Tensor, per: str = "tensor") -> torch.Tensor:
    """E4M3 with per-tensor (or per-row) amax scaling."""
    dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax() if per == "tensor" else xf.abs().amax(-1, keepdim=True)
    scale = (amax / E4M3_MAX).clamp(min=1e-12)
    return ((xf / scale).to(torch.float8_e4m3fn).float() * scale).to(dtype)


FORMATS = {
    "none": lambda x: x,
    "nvfp4": nvfp4_fake,
    "nvfp4_4o6": nvfp4_fake_4over6,
    "mxfp4": mxfp4_fake,
    "fp8": fp8_fake,
}


def fake_quant(x: torch.Tensor, fmt: str) -> torch.Tensor:
    return FORMATS[fmt](x)


def bits_per_value(fmt: str) -> float:
    return {"none": 16, "nvfp4": 4.5, "nvfp4_4o6": 4.5, "mxfp4": 4.25, "fp8": 8}[fmt]
