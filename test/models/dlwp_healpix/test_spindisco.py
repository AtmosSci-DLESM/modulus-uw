"""Symmetry tests of the SpinDISCO UNet on HEALPix (CPU, float64, small nside)."""

import math

import numpy as np
import pytest
import torch

from physicsnemo.models.dlwp_healpix_layers.spindisco_geometry import (
    conv_tables,
    face_centres,
    frame_rotation_angle,
    local_frame,
    rotate_points,
    rotation_matrix,
    symmetry_permutation,
    unit_vector,
)
from physicsnemo.models.dlwp_healpix_layers.spindisco_unet import (
    SpinDiscoUNet,
    VerticalMix,
)

NSIDE = 8
NORTH = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)


def _transform(z, spin, ops, lat, lon):
    """Höver et al. transforms on ``[P, B, 2, C]``: A permutes, B conjugates, C conjugates with ``(-1)^s``."""
    for op in ops:
        z = z[torch.from_numpy(symmetry_permutation(lat, lon, op))]
        if op in "BC":
            z = torch.stack([z[:, :, 0], -z[:, :, 1]], 2)
        if op == "C":
            z = z * torch.where(spin == 1, -1.0, 1.0)
    return z


@pytest.mark.parametrize("n_levels", [1, 2])
def test_spatial_generalization_symmetries(n_levels):
    """A (longitude + 180), B (equatorial mirror), C (east-west mirror with the rotation axis reversed) and their
    combinations hold to rounding, with and without level groups."""
    torch.manual_seed(0)
    net = SpinDiscoUNet(
        nside=NSIDE,
        cin=(3, 2),
        cout=(2, 2),
        n_levels=n_levels,
        width=(4, 8),
        depth=(1, 1, 1),
        table_dtype=torch.float64,
    ).double()
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, VerticalMix):  # starts at zero; make it act
                for w in module.w:
                    w.normal_(std=0.3)
    lat, lon = face_centres(NSIDE)
    spin_in = torch.tensor(([0] * 3 + [1] * 2) * n_levels)
    spin_out = torch.tensor(([0] * 2 + [1] * 2) * n_levels)
    x = torch.randn(lat.size, 2, 2, spin_in.numel(), dtype=torch.float64)
    with torch.no_grad():
        y = net(x)
        # The per-pixel gate path (any axis) agrees with the per-ring tables of the planet's own axis.
        assert (net(x, NORTH) - y).abs().max() < 1e-11 * y.abs().max()
        for ops in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
            axis = NORTH * (-1) ** ops.count("C")
            err = (
                (
                    net(_transform(x, spin_in, ops, lat, lon), axis)
                    - _transform(y, spin_out, ops, lat, lon)
                )
                .abs()
                .max()
            )
            assert err < 1e-10 * y.abs().max(), (ops, float(err))
        # Control: the east-west mirror without reversing the axis is not a symmetry of a rotating planet.
        err = (
            (
                net(_transform(x, spin_in, "C", lat, lon), NORTH)
                - _transform(y, spin_out, "C", lat, lon)
            )
            .abs()
            .max()
        )
        assert err > 1e-2 * y.abs().max()


def _fields(lat, lon):
    """A smooth scalar and a smooth tangent vector (as u + iv) evaluated exactly at any points."""
    p = unit_vector(lat, lon)
    a, b, c = (
        np.array([0.9, -0.4, 0.6]),
        np.array([-0.3, 0.8, 0.5]),
        np.array([0.2, 0.5, -0.7]),
    )
    scalar = np.sin(2 * p @ a) + (p @ b) ** 2
    grad = 2 * np.cos(2 * p @ a)[:, None] * a + np.cross(
        p, 2 * (p @ c)[:, None] * c
    )  # gradient + rotational part
    e1, e2 = local_frame(lat, lon)
    return scalar + 0j, (grad * e1).sum(-1) + 1j * (grad * e2).sum(-1)


def _apply(tables, values, self_value, s, n):
    """One radial function (k = 0) of the mode-n kernel on a spin-s field, with the moment correction applied at
    the output point."""
    m = abs(n)
    kern = tables["kern"]
    e = (
        kern[:, 0, 0] + 0j
        if m == 0
        else kern[:, 2 * m - 1, 0] + (1j if n > 0 else -1j) * kern[:, 2 * m, 0]
    )
    out = (e * (tables["cg"] + 1j * tables["sg"]) ** s * values[tables["nbr"]]).sum(-1)
    if m:
        m0 = tables["m0"][:, m - 1, 0]
        out = out - (m0 if n > 0 else m0.conj()) * self_value
    return out


def test_rotation_equivariance_improves_with_resolution():
    """For a rotation R, ``L(f o R^-1)(x) = e^{i t chi(x)} (L f)(R^-1 x)`` up to the quadrature error of the cap
    sum. Both sides use analytic fields, so no interpolation enters."""
    rot = rotation_matrix([0.3, -0.5, 0.8], 1.1)
    errors = {}
    for nside in (8, 16):
        lat, lon = face_centres(nside)
        theta_c = 4 * math.sqrt(4 * math.pi / lat.size)
        lat_b, lon_b = rotate_points(rot.T, lat, lon)
        chi = frame_rotation_angle(rot, lat, lon)
        on_grid = conv_tables(lat, lon, lat, lon, theta_c, fold_correction=False)
        off_grid = conv_tables(lat_b, lon_b, lat, lon, theta_c, fold_correction=False)
        for s, n in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
            field = _fields(lat, lon)[s]
            rotated = (
                np.exp(1j * s * chi) * _fields(lat_b, lon_b)[s]
            )  # the rotated field at the grid points
            lhs = _apply(on_grid, rotated, rotated, s, n)
            rhs = np.exp(1j * (s + n) * chi) * _apply(
                off_grid, field, _fields(lat_b, lon_b)[s], s, n
            )
            errors[nside, s, n] = np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)
    for s, n in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
        assert errors[16, s, n] < 0.02, (s, n, errors[16, s, n])
        assert errors[16, s, n] < errors[8, s, n], (s, n)


if __name__ == "__main__":
    test_spatial_generalization_symmetries(1)
    test_spatial_generalization_symmetries(2)
    test_rotation_equivariance_improves_with_resolution()
    print("ok")
