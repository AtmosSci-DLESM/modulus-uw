"""Symmetry tests of the SpinDISCO encoder, decoder and ocean stem behind the HEALPixRecUNet interface
(CPU, float64, nside 8): 2D and level-aware 3D, in the dataloader's normalised variables."""

import numpy as np
import pytest
import torch

from physicsnemo.models.dlwp_healpix_layers.spindisco_adapters import (
    SpinDiscoMaskedStem,
    SpinDiscoUNetDecoder,
    SpinDiscoUNetEncoder,
)
from physicsnemo.models.dlwp_healpix_layers.spindisco_geometry import face_centres, symmetry_permutation

NSIDE = 8
INPUTS = ["PRESsfc", "surface_temperature", "air_temperature_0", "air_temperature_1", "eastward_wind_0",
          "eastward_wind_1", "northward_wind_0", "northward_wind_1", "decoder_input_0", "HGTsfc", "sin_lat",
          "sea_surface_temperature"]  # fmt: skip
OUTPUTS = INPUTS[:8] + ["TMP2m", "UGRD10m", "VGRD10m", "PRATEsfc"]
SCALING = {name: {"mean": 0.3 * i - 1.0, "std": 1.0 + 0.2 * i} for i, name in enumerate(dict.fromkeys(INPUTS + OUTPUTS))}
EAST = [n for n in SCALING if n.startswith("eastward") or n == "UGRD10m"]
NORTH = [n for n in SCALING if n.startswith("northward") or n == "VGRD10m"]


def _permute(x, perm):
    """``(T x)[p] = x[perm[p]]`` on ``[B * 12, C, H, W]``."""
    n, c, h, w = x.shape
    flat = x.view(n // 12, 12, c, h, w).permute(0, 2, 1, 3, 4).reshape(n // 12, c, -1)
    return flat[:, :, perm].view(n // 12, c, 12, h, w).permute(0, 2, 1, 3, 4).reshape(n, c, h, w)


def _transform(x, names, ops, lat, lon, tendency=()):
    """Höver et al. transforms on normalised channels: B flips the physical northward component and
    pseudo-scalars, C the physical eastward component and pseudo-scalars. ``tendency`` names carry no mean.
    The ``sin_lat`` channel comes out unchanged under B and with the opposite sign under C, which is the
    ``sin_lat`` of a planet rotating the other way."""
    for op in ops:
        x = _permute(x, torch.from_numpy(symmetry_permutation(lat, lon, op)))
        flipped = {"A": [], "B": NORTH + ["sin_lat"], "C": EAST + ["sin_lat"]}[op]
        x = x.clone()
        for i, name in enumerate(names):
            if name in flipped:
                shift = 0.0 if name in tendency or name == "sin_lat" else 2 * SCALING[name]["mean"] / SCALING[name]["std"]
                x[:, i] = -x[:, i] - shift
    return x


@pytest.mark.parametrize("n_atm", [0, 2])
def test_encoder_decoder_symmetries(n_atm):
    torch.manual_seed(0)
    kw = dict(scaling=SCALING, nside=[NSIDE, NSIDE // 2], n_atmosphere_levels=n_atm, table_dtype=torch.float64)
    enc = SpinDiscoUNetEncoder(len(INPUTS), INPUTS, n_channels=[4, 8], n_layers=[1, 1], **kw).double()
    dec = SpinDiscoUNetDecoder(len(OUTPUTS), OUTPUTS, n_channels=[8, 4], n_layers=[1], residual_variables=INPUTS[:8],
                               **kw).double()  # fmt: skip
    assert enc.n_levels == dec.n_levels == n_atm + 1
    with torch.no_grad():
        for p in list(enc.parameters()) + list(dec.parameters()):
            if p.abs().max() == 0:  # the vertical operator starts at zero; make it act
                p.normal_(std=0.3)
    lat, lon = face_centres(NSIDE)
    x = torch.randn(2 * 12, len(INPUTS), NSIDE, NSIDE, dtype=torch.float64)
    # sin_lat is a property of the planet, the same in every sample.
    sin_lat = torch.from_numpy(np.sin(lat)).view(12, NSIDE, NSIDE)
    x[:, INPUTS.index("sin_lat")] = sin_lat.repeat(2, 1, 1)
    north = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)

    def model(v, axis=None):
        enc.axis = dec.axis = axis
        with torch.no_grad():
            return dec(enc(v))

    y = model(x)
    assert y.shape == (24, len(OUTPUTS), NSIDE, NSIDE)
    for ops in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
        axis = north * (-1) ** ops.count("C")
        xt = _transform(x, INPUTS, ops, lat, lon)
        err = (model(xt, axis) - _transform(y, OUTPUTS, ops, lat, lon, tendency=INPUTS[:8])).abs().max()
        assert err < 1e-9 * y.abs().max(), (ops, float(err))
    # Control: a mirror that moves the wind components like scalars (no sign change) is not a symmetry.
    for op in ("B", "C"):
        perm = torch.from_numpy(symmetry_permutation(lat, lon, op))
        sin_sign = -1.0 if op == "C" else 1.0
        xt = _permute(x, perm)
        xt[:, INPUTS.index("sin_lat")] = sin_sign * sin_lat.repeat(2, 1, 1)
        err = (model(xt, north * sin_sign) - _permute(y, perm)).abs().max()
        assert err > 1e-3 * y.abs().max(), op


def test_masked_stem():
    """Land values do not reach the output, a constant ocean field is reproduced, and the stem commutes with
    the pixel symmetries when the mask is transformed along."""
    torch.manual_seed(0)
    lat, lon = face_centres(NSIDE)
    mask = (torch.rand(2, 12, NSIDE, NSIDE, dtype=torch.float64) > 0.4).double()
    stem = SpinDiscoMaskedStem(mask, table_dtype=torch.float64).double()
    with torch.no_grad():
        stem.weight.add_(0.3 * torch.randn_like(stem.weight))
        x = torch.randn(3, 12, 2, NSIDE, NSIDE, dtype=torch.float64)
        y = stem(x)
        land = x + 100.0 * (1 - mask.permute(1, 0, 2, 3))
        assert (stem(land) - y).abs().max() < 1e-10
        stem.weight.copy_(torch.tensor([[1.0, 0.0, 0.0]] * 2, dtype=torch.float64))
        ones = stem(torch.ones_like(x))
        assert ((ones - 1).abs() * (stem.norm > 0).view(12, NSIDE, NSIDE, 1, 2).permute(3, 0, 4, 1, 2)).max() < 1e-10
        stem.weight.add_(0.3 * torch.randn_like(stem.weight))
        y = stem(x)
        for op in ("A", "B", "C"):
            perm = torch.from_numpy(symmetry_permutation(lat, lon, op))

            def t(v):  # [N, 12, C, H, W] -> permuted pixels
                n, _, c, h, w = v.shape
                return _permute(v.reshape(n * 12, c, h, w), perm).view(n, 12, c, h, w)

            moved = SpinDiscoMaskedStem(t(mask.permute(1, 0, 2, 3)[None])[0].permute(1, 0, 2, 3), table_dtype=torch.float64)
            moved = moved.double()
            moved.weight.copy_(stem.weight)
            assert (moved(t(x)) - t(y)).abs().max() < 1e-10, op


def test_masked_stem_passes_unmasked_channels():
    """A channel with an all-ones mask is returned unchanged; the masked channels match a stem built on them alone."""
    torch.manual_seed(0)
    sea = (torch.rand(1, 12, NSIDE, NSIDE, dtype=torch.float64) > 0.4).double()
    mask = torch.cat([sea, torch.ones_like(sea), sea, torch.ones_like(sea)])  # channels 1 and 3 unmasked
    stem = SpinDiscoMaskedStem(mask, table_dtype=torch.float64).double()
    alone = SpinDiscoMaskedStem(mask[[0, 2]], table_dtype=torch.float64).double()
    assert stem.weight.shape == alone.weight.shape
    with torch.no_grad():
        stem.weight.add_(0.3 * torch.randn_like(stem.weight))
        alone.weight.copy_(stem.weight)
        x = torch.randn(3, 12, 4, NSIDE, NSIDE, dtype=torch.float64)
        y = stem(x)
    assert torch.equal(y[:, :, [1, 3]], x[:, :, [1, 3]])
    assert torch.equal(y[:, :, [0, 2]], alone(x[:, :, [0, 2]]))
