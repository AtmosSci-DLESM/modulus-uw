"""Input-skip truncate with the parameter-free smoothed-interpolation upsample."""

import pytest
import torch

from physicsnemo.models.dlwp_healpix_layers.healpix_input_truncate_constraint import (
    InputSkipTruncateConstraint,
    SmoothedInterpolateFaces,
)

NSIDE = 8


def _constraint(**kwargs):
    defaults = dict(
        down_sampling_block={
            "_target_": "physicsnemo.models.dlwp_healpix_layers.healpix_blocks.DealiasedDownsample",
            "resample_filter": [1.0, 2.0, 1.0],
            "stride": 2,
        },
        up_sampling_block={
            "_target_": "physicsnemo.models.dlwp_healpix_layers.healpix_input_truncate_constraint.SmoothedInterpolateFaces",
            "scale_factor": 2,
            "mode": "nearest",
        },
        in_channels=["a", "b"],
        out_channels=["a", "b", "diag"],
        nside=NSIDE,
        hpx_padding_mode="isolatitude",
        compile_padding=False,
        enable_nhwc=False,
    )
    defaults.update(kwargs)
    return InputSkipTruncateConstraint(**defaults)


def test_no_parameters_and_constant_roundtrip():
    mod = _constraint()
    assert not any(p.requires_grad for p in mod.parameters())
    # A uniform skip survives the round trip, so y is unchanged; diagnostics are untouched.
    state = torch.full((1, 12, 1, 2, NSIDE, NSIDE), 2.5)
    pred = torch.cat(
        [state.repeat(1, 1, 2, 1, 1, 1), torch.full((1, 12, 2, 1, NSIDE, NSIDE), 7.0)], dim=3
    )
    out = mod(pred, state)
    assert torch.allclose(out, pred)


def test_skip_is_replaced_by_its_roundtrip():
    torch.manual_seed(0)
    mod = _constraint()
    state = torch.randn(2, 12, 1, 2, NSIDE, NSIDE)
    pred = torch.randn(2, 12, 2, 3, NSIDE, NSIDE)
    out = mod(pred, state)
    filtered = mod._roundtrip(state)
    # y := DownUp(x) + (y - x) on prognostics; the last input time feeds every output step.
    assert torch.allclose(out[:, :, :, :2], filtered + (pred[:, :, :, :2] - state), atol=1e-6)
    assert torch.equal(out[:, :, :, 2], pred[:, :, :, 2])
    # The round trip removes high-frequency content: it is not the identity.
    assert not torch.allclose(filtered, state, atol=1e-3)


def test_roundtrip_keeps_nonnegative_fields_nonnegative():
    torch.manual_seed(1)
    mod = _constraint()
    state = torch.rand(1, 12, 1, 2, NSIDE, NSIDE) ** 4
    assert mod._roundtrip(state).min() >= 0


def test_smoothed_interpolate_faces_shape_and_channels():
    up = SmoothedInterpolateFaces(in_channels=3, out_channels=3, nside=NSIDE // 2)
    assert up(torch.randn(12, 3, NSIDE // 2, NSIDE // 2)).shape == (12, 3, NSIDE, NSIDE)
    with pytest.raises(ValueError, match="must equal in_channels"):
        SmoothedInterpolateFaces(in_channels=3, out_channels=4)
