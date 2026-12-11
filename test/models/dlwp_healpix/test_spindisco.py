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
    ring_index,
    rotate_points,
    rotation_matrix,
    symmetry_permutation,
    unit_vector,
)
from physicsnemo.models.dlwp_healpix_layers.spindisco_kernels import (
    depthwise,
    depthwise_reference,
    level_linear,
)
from physicsnemo.models.dlwp_healpix_layers.spindisco_unet import (
    ConvTables,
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
        for s, n in ((0, 0), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1)):
            field = _fields(lat, lon)[s]
            rotated = (
                np.exp(1j * s * chi) * _fields(lat_b, lon_b)[s]
            )  # the rotated field at the grid points
            lhs = _apply(on_grid, rotated, rotated, s, n)
            rhs = np.exp(1j * (s + n) * chi) * _apply(
                off_grid, field, _fields(lat_b, lon_b)[s], s, n
            )
            errors[nside, s, n] = np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)
    for s, n in ((0, 0), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1)):
        assert errors[16, s, n] < 0.02, (s, n, errors[16, s, n])
        assert errors[16, s, n] < errors[8, s, n], (s, n)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernel needs CUDA")
@pytest.mark.parametrize(
    "nside_out,nside_in,cells", [(8, 8, 4.0), (4, 8, 3.0), (8, 4, 3.0)]
)
def test_fused_kernel_matches_reference(nside_out, nside_in, cells):
    """Forward values and both gradients of the Triton kernel against the float64 reference, within one
    resolution and for down- and up-sampling; the channel count is not a multiple of the kernel's tile.
    """
    torch.manual_seed(0)
    dev = torch.device("cuda")
    theta_c = cells * math.sqrt(4 * math.pi / (12 * min(nside_out, nside_in) ** 2))
    t32 = ConvTables(nside_out, nside_in, theta_c, 3).to(dev)
    t64 = ConvTables(nside_out, nside_in, theta_c, 3, dtype=torch.float64).to(dev)
    spin = torch.tensor(
        ([0] * 5 + [1] * 4 + [2] * 2) * 3, dtype=torch.int32, device=dev
    )
    ring = torch.from_numpy(ring_index(face_centres(nside_out)[0])[0]).to(dev)
    for targets in ((0, 1, 2), (1,)):
        tgt = torch.tensor(targets, dtype=torch.int32, device=dev)
        x = torch.randn(
            t32.n_in,
            2,
            2,
            spin.numel(),
            dtype=torch.float64,
            device=dev,
            requires_grad=True,
        )
        wz = torch.randn(
            int(ring.max()) + 1,
            len(targets),
            spin.numel(),
            3,
            2,
            dtype=torch.float64,
            device=dev,
        )
        wz.requires_grad_(True)
        y64 = depthwise_reference(x, wz, t64, ring, spin, tgt)
        probe = torch.randn_like(y64)
        gx64, gw64 = torch.autograd.grad((y64 * probe).sum(), (x, wz))
        x32, wz32 = (v.detach().float().requires_grad_(True) for v in (x, wz))
        y32 = depthwise(x32, wz32, t32, ring, spin, tgt)
        assert y32.grad_fn is not None and "Depthwise" in type(y32.grad_fn).__name__
        gx32, gw32 = torch.autograd.grad((y32 * probe.float()).sum(), (x32, wz32))
        for name, a, b in (
            ("y", y32, y64),
            ("grad x", gx32, gx64),
            ("grad w", gw32, gw64),
        ):
            err = float((a.double() - b).abs().max() / b.abs().max())
            assert err < 2e-5, (name, targets, err)
        # An input that needs no gradient (the stem) takes the branch without the scatter.
        y0 = depthwise(x32.detach(), wz32, t32, ring, spin, tgt)
        (gw0,) = torch.autograd.grad((y0 * probe.float()).sum(), wz32)
        assert float((gw0.double() - gw64).abs().max() / gw64.abs().max()) < 2e-5
        # A per-sample, per-channel input scale (the RMS norm) is applied inside the operator: values and the
        # gradients of x, the weights and the scale against the reference applied to the scaled input.
        scale = (torch.rand(2, spin.numel(), dtype=torch.float64, device=dev) + 0.5).requires_grad_(True)
        y64 = depthwise_reference(x * scale[None, :, None, :], wz, t64, ring, spin, tgt)
        ref = torch.autograd.grad((y64 * probe).sum(), (x, wz, scale))
        s32 = scale.detach().float().requires_grad_(True)
        y32 = depthwise(x32, wz32, t32, ring, spin, tgt, s32)
        got = torch.autograd.grad((y32 * probe.float()).sum(), (x32, wz32, s32))
        for name, a, b in zip(("grad x", "grad w", "grad scale"), got, ref):
            assert float((a.double() - b).abs().max() / b.abs().max()) < 2e-5, (name, targets)
        assert float((y32.double() - y64).abs().max() / y64.abs().max()) < 2e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernel needs CUDA")
def test_tables_stay_contiguous_under_channels_last():
    """A model moved to channels-last memory (train.py with ``model.enable_nhwc``) computes the same operator:
    the fused kernel reads the 4-D ``kern`` table as a contiguous array."""
    torch.manual_seed(0)
    dev = torch.device("cuda")
    tables = ConvTables(NSIDE, NSIDE, 4.0 * math.sqrt(4 * math.pi / (12 * NSIDE**2)), 3).to(dev)
    spin = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=dev)
    ring = torch.from_numpy(ring_index(face_centres(NSIDE)[0])[0]).to(dev)
    targets = torch.tensor((0,), dtype=torch.int32, device=dev)
    x = torch.randn(tables.n_in, 2, 2, 4, device=dev)
    wz = torch.randn(int(ring.max()) + 1, 1, 4, 3, 2, device=dev)
    y = depthwise(x, wz, tables, ring, spin, targets)
    tables.to(memory_format=torch.channels_last)
    assert tables.kern.is_contiguous()
    assert torch.equal(depthwise(x, wz, tables, ring, spin, targets), y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton level product needs CUDA")
def test_level_linear_matches_reference():
    """The per-level channel product (Triton path for several levels) against float64 on a strided channel slice,
    with gradients; its weight gradient is bitwise reproducible."""
    torch.manual_seed(0)
    dev = torch.device("cuda")
    n_lev, n_out, n_in = 4, 7, 5
    full = torch.randn(300, 3, 2, n_lev, n_in + 6, device=dev)
    x = full[..., 2 : 2 + n_in].requires_grad_(False)  # a channel slice: strided rows
    xr = x.detach().clone().requires_grad_(True)
    w = torch.randn(n_lev, n_out, n_in, device=dev, requires_grad=True)
    y = level_linear(xr, w)
    y64 = torch.einsum("pbslc,loc->pbslo", xr.double(), w.double())
    probe = torch.randn_like(y)
    gx, gw = torch.autograd.grad((y * probe).sum(), (xr, w))
    x64, w64 = xr.detach().double().requires_grad_(True), w.detach().double().requires_grad_(True)
    gx64, gw64 = torch.autograd.grad((torch.einsum("pbslc,loc->pbslo", x64, w64) * probe.double()).sum(), (x64, w64))
    for name, a, b in (("y", y, y64), ("grad x", gx, gx64), ("grad w", gw, gw64)):
        assert float((a.double() - b).abs().max() / b.abs().max()) < 1e-5, name
    y_slice = level_linear(x, w.detach())
    assert torch.equal(y_slice, level_linear(x.contiguous(), w.detach()))
    gw2 = torch.autograd.grad((level_linear(xr, w) * probe).sum(), w)[0]
    assert torch.equal(gw, gw2)


if __name__ == "__main__":
    test_spatial_generalization_symmetries(1)
    test_spatial_generalization_symmetries(2)
    test_rotation_equivariance_improves_with_resolution()
    print("ok")
