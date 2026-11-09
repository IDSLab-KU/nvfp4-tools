import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.fp4 import (cast_e2m1, cast_e2m1_stochastic, mxfp4_fake, nvfp4_fake,  # noqa: E402
                        nvfp4_fake_4over6, nvfp4_scales)

REF = Path(__file__).parent / "modelopt_nvfp4_ref.pt"
GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def test_e2m1_grid_and_ties():
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.26, -5.01, 0.0])
    want = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -0.5, -6.0, 0.0])
    assert torch.equal(cast_e2m1(x), want)
    y = cast_e2m1(torch.randn(10000) * 3)
    assert torch.isin(y.abs(), GRID).all()


def test_stochastic_rounding_unbiased():
    x = torch.full((200000,), 2.4)
    q = cast_e2m1_stochastic(x, torch.Generator().manual_seed(0))
    assert set(q.unique().tolist()) == {2.0, 3.0}
    assert abs(q.mean().item() - 2.4) < 0.01


def test_nvfp4_block_structure():
    x = torch.randn(8, 64)
    y = nvfp4_fake(x)
    _, s, gs, _ = nvfp4_scales(x)
    vals = (y.reshape(8, 4, 16) / (s * gs)).abs()
    assert torch.allclose(vals, cast_e2m1(vals), atol=1e-5)  # every value is grid * block scale
    rel = ((y - x) ** 2).mean() / (x ** 2).mean()
    assert rel < 0.02  # ~1% relative MSE for Gaussian data


def test_padding_and_dtype():
    x = torch.randn(3, 50, dtype=torch.bfloat16)
    y = nvfp4_fake(x)
    assert y.shape == x.shape and y.dtype == torch.bfloat16


def test_four_over_six_lower_total_error():
    # the tensor scale differs from RTN (256 vs 448), so compare total error, not per block
    x = torch.randn(256, 64) * torch.exp(torch.randn(256, 64))
    e6 = ((nvfp4_fake(x) - x) ** 2).sum()
    e46 = ((nvfp4_fake_4over6(x) - x) ** 2).sum()
    assert e46 < e6


def test_mxfp4_power_of_two_scales():
    x = torch.randn(4, 64)
    y = mxfp4_fake(x).reshape(4, 2, 32)
    amax = x.reshape(4, 2, 32).abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    assert torch.isin((y / scale).abs(), GRID).all()


@pytest.mark.skipif(not REF.exists(), reason="run tools/make_modelopt_ref.py first")
@pytest.mark.parametrize("case", ["gauss", "heavy_tail", "outlier_rows", "zero_blocks", "ties", "bf16_like"])
def test_bit_exact_vs_modelopt(case):
    r = torch.load(REF)[case]
    _, s, gs, _ = nvfp4_scales(r["x"])
    assert torch.equal(gs.reshape(()), r["global_scale"].reshape(())), (gs, r["global_scale"])
    assert torch.equal(s.reshape(-1), r["block_scale"].reshape(-1))
    y = nvfp4_fake(r["x"])
    assert torch.equal(y, r["deq"]), (y - r["deq"]).abs().max()


FOS_REF = Path(__file__).parent / "fouroversix_ref.pt"


@pytest.mark.skipif(not FOS_REF.exists(), reason="run tools/make_fouroversix_ref.py first")
@pytest.mark.parametrize("case", ["gauss", "heavy_tail", "outlier_rows", "zero_blocks", "bf16_like"])
def test_four_over_six_bit_exact_vs_official(case):
    r = torch.load(FOS_REF)[case]
    y = nvfp4_fake_4over6(r["x"])
    assert torch.equal(y, r["deq"]), (y - r["deq"]).abs().max()
