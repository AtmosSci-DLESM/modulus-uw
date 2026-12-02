from types import SimpleNamespace

import pytest
import torch as th

from physicsnemo.metrics.climate.healpix_loss import WeightedMSE, WeightedMSEPrecipPower

NAMES = ["t2m", "tp-6h", "msl"]
SCALING = {"tp-6h": {"mean": 1.0e-3, "std": 2.0e-3}}


def _loss(**kwargs):
    loss = WeightedMSEPrecipPower([1.0, 2.0, 0.5], scaling=SCALING, **kwargs)
    loss.setup(SimpleNamespace(output_variables=NAMES, device="cpu"))
    return loss


def test_only_the_precip_channel_is_reweighted():
    th.manual_seed(0)
    pred, target = th.randn(2, 1, 1, 3, 2, 2), th.randn(2, 1, 1, 3, 2, 2)
    plain = WeightedMSE([1.0, 2.0, 0.5])
    plain.setup(SimpleNamespace(output_variables=NAMES, device="cpu"))
    loss = _loss(exponent=0.5, ref_precip=1.0e-3, min_weight=0.25)
    got = loss(pred, target, average_channels=False)
    want = plain(pred, target, average_channels=False)
    assert th.allclose(got[[0, 2]], want[[0, 2]])
    # Physical target precip, clamped at 0, then the floored power-law weight.
    precip = (target[:, :, :, 1] * 2.0e-3 + 1.0e-3).clamp_min(0.0)
    weight = (precip / 1.0e-3).pow(0.5).clamp_min(0.25)
    expect = (weight * (target[:, :, :, 1] - pred[:, :, :, 1]) ** 2).mean() * 2.0
    assert th.allclose(got[1], expect)
    assert th.allclose(loss(pred, target), got.mean())


def test_dry_points_get_the_floor_and_heavy_rain_more():
    loss = _loss(exponent=0.44, ref_precip=1.9e-5, min_weight=0.15)
    target = th.zeros(1, 1, 1, 3, 1, 2)
    target[..., 1, 0, 0] = -0.5  # P = 0 (dry)
    target[..., 1, 0, 1] = 10.0  # P = 21 mm per 6 h
    pred = target.clone()
    pred[..., 1, :, :] += 1.0  # unit error at both points
    d = loss(pred, target, average_channels=False)
    heavy = (0.021 / 1.9e-5) ** 0.44
    assert d[1].item() == pytest.approx((0.15 + heavy) / 2 * 2.0)


def test_unknown_precip_channel_raises():
    loss = WeightedMSEPrecipPower([1.0] * 3, scaling={"tp6": SCALING["tp-6h"]}, precip_var="tp6")
    with pytest.raises(ValueError, match="not a model output"):
        loss.setup(SimpleNamespace(output_variables=NAMES, device="cpu"))
    with pytest.raises(ValueError, match="mean and std"):
        WeightedMSEPrecipPower([1.0, 1.0, 1.0], scaling={}, precip_var="tp-6h")
