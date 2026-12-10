"""Tests of the harmonic-space input-skip truncation (needs CUDA: cuHPX transforms)."""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cuHPX transforms need CUDA")

NSIDE = 16
INPUTS = ["PRESsfc", "air_temperature_0", "eastward_wind_0", "northward_wind_0"]
OUTPUTS = INPUTS + ["PRATEsfc"]
SCALING = {
    "eastward_wind_0": {"mean": 9.0, "std": 15.0},
    "northward_wind_0": {"mean": 1.5, "std": 11.0},
}


def _constraint(**kw):
    from physicsnemo.models.dlwp_healpix_layers.healpix_harmonic_truncate_constraint import (
        HarmonicSkipTruncateConstraint,
    )

    return HarmonicSkipTruncateConstraint(INPUTS, OUTPUTS, scaling=SCALING, nside=NSIDE, **kw).cuda()


def _symmetry(op):
    """Pixel permutation of a HEALPix symmetry in the [face, H, W] layout: A longitude + 180 degrees,
    B latitude -> -latitude, C longitude -> -longitude."""
    import earth2grid
    from earth2grid.healpix import HEALPIX_PAD_XY
    from scipy.spatial import cKDTree

    grid = earth2grid.healpix.Grid(level=int(np.log2(NSIDE)), pixel_order=HEALPIX_PAD_XY)
    lat, lon = np.radians(np.asarray(grid.lat, dtype=np.float64)), np.radians(np.asarray(grid.lon, dtype=np.float64))

    def xyz(a, b):
        return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)

    target = {"A": (lat, lon + np.pi), "B": (-lat, lon), "C": (lat, -lon)}[op]
    miss, index = cKDTree(xyz(lat, lon)).query(xyz(*target))
    assert miss.max() < 1e-6
    return torch.from_numpy(index).cuda()


def _transform(x, op):
    """Symmetry on normalised ``[B, F, T, C, H, W]`` inputs: B flips the physical northward wind, C the
    eastward wind."""
    b, f, t, c, h, w = x.shape
    flat = x.permute(0, 2, 3, 1, 4, 5).reshape(b, t, c, -1)[..., _symmetry(op)]
    x = flat.view(b, t, c, f, h, w).permute(0, 3, 1, 2, 4, 5).clone()
    flipped = {"A": None, "B": "northward_wind_0", "C": "eastward_wind_0"}[op]
    if flipped is not None:
        i = INPUTS.index(flipped)
        x[:, :, :, i] = -x[:, :, :, i] - 2 * SCALING[flipped]["mean"] / SCALING[flipped]["std"]
    return x


def test_contract_and_selection():
    torch.manual_seed(0)
    con = _constraint(variables=["air_temperature_0", "eastward_wind_0", "northward_wind_0"])
    x = torch.randn(2, 12, 1, len(INPUTS), NSIDE, NSIDE, device="cuda")
    y = torch.randn(2, 12, 1, len(OUTPUTS), NSIDE, NSIDE, device="cuda")
    out = con(y, x)
    assert torch.equal(out[:, :, :, [0, 4]], y[:, :, :, [0, 4]])  # PRESsfc not selected, PRATEsfc a diagnostic
    low = con.lowpass(x[:, :, :, 1:4])
    assert torch.allclose(out[:, :, :, 1:4] - low, y[:, :, :, 1:4] - x[:, :, :, 1:4], atol=1e-5)
    assert torch.equal(con.lowpass(x[:, :, :, 1:4]), low)  # repeatable
    # The filter removes small scales and is (nearly) a projection.
    assert low.var() < 0.5 * x[:, :, :, 1:4].var()
    again = con.lowpass(low)
    assert (again - low).norm() < 2e-2 * low.norm()
    half = _constraint(variables=["air_temperature_0"], response=[0.5] * (3 * NSIDE // 2))
    assert torch.allclose(half.lowpass(x[:, :, :, 1:2]), 0.5 * low[:, :, :, 0:1], atol=1e-5)


def test_uniform_fields_are_kept():
    """A constant scalar is kept; so is a solid-body rotation (a degree-1 vector field) on top of the mean."""
    con = _constraint()
    import earth2grid
    from earth2grid.healpix import HEALPIX_PAD_XY

    grid = earth2grid.healpix.Grid(level=int(np.log2(NSIDE)), pixel_order=HEALPIX_PAD_XY)
    cos_lat = torch.cos(torch.deg2rad(torch.as_tensor(np.asarray(grid.lat), dtype=torch.float32))).view(12, NSIDE, NSIDE)
    x = torch.zeros(1, 12, 1, len(INPUTS), NSIDE, NSIDE, device="cuda")
    x[:, :, :, 0] = 0.7
    u_physical = 30.0 * cos_lat.cuda()
    x[0, :, 0, 2] = (u_physical - SCALING["eastward_wind_0"]["mean"]) / SCALING["eastward_wind_0"]["std"]
    x[0, :, 0, 3] = -SCALING["northward_wind_0"]["mean"] / SCALING["northward_wind_0"]["std"]
    low = con.lowpass(x)
    assert (low - x).abs().max() < 5e-3


@pytest.mark.parametrize("op", ["A", "B", "C"])
def test_commutes_with_grid_symmetries(op):
    torch.manual_seed(1)
    con = _constraint()
    x = torch.randn(2, 12, 1, len(INPUTS), NSIDE, NSIDE, device="cuda")
    low = con.lowpass(x)
    err = (con.lowpass(_transform(x, op)) - _transform(low, op)).abs().max()
    assert err < 1e-4 * low.abs().max(), float(err)
