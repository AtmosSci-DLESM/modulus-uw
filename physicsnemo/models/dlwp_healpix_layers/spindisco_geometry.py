"""Geometry tables for spin-weighted DISCO convolutions on HEALPix grids.

A spin-s field stores, at each pixel, a complex number relative to the local frame (e1 = east, e2 = north), so wind
is the spin-1 field u + iv. The convolution from input spin s to output spin t uses the angular mode n = t - s:

    out_t(x) = sum_k w_k sum_{y in cap(x)} q R_{k,|n|}(theta_xy) e^{i n alpha_x} e^{i s gamma_xy} in_s(y)

``theta`` is the great-circle distance, ``alpha_x`` the bearing at x of the geodesic toward y (counter-clockwise
from east) and ``gamma = alpha_x - alpha_y`` the angle that carries a spin-1 value from y's frame into x's frame
(``alpha_y`` is the bearing at y of the same geodesic continued away from x). Because the kernel depends only on
distances and angles between pixels, the layer commutes with every map of the sphere that sends the pixel set onto
itself, and with any rotation up to the quadrature error of the sum over the cap.

Everything here is NumPy float64 and runs once at model construction.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special
from scipy.spatial import cKDTree

# Wavenumbers / pi of the radial functions: the distinct |(a, b)| of a Cartesian Fourier basis on the cap, ascending.
_WAVENUMBERS = np.array(
    sorted({round(math.hypot(a, b), 12) for a in range(13) for b in range(13)})
)


def unit_vector(lat, lon):
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def local_frame(lat, lon):
    """East and north unit vectors, ``[..., 3]`` each."""
    lat, lon = np.broadcast_arrays(lat, lon)
    e1 = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    e2 = np.stack(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1
    )
    return e1, e2


def _bearing(lat1, lon1, lat2, lon2):
    """Bearing at point 1 of the geodesic toward point 2, counter-clockwise from east."""
    dlon = lon2 - lon1
    b = np.arctan2(
        np.sin(dlon) * np.cos(lat2),
        np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon),
    )
    return 0.5 * np.pi - b


def pair_geometry(lat_x, lon_x, lat_y, lon_y):
    """``theta``, ``alpha_x`` and ``gamma`` for output points x and input points y (broadcast).

    Coincident points get ``alpha_x = 0`` (kernels with n != 0 vanish there) and ``gamma`` equal to the angle
    between the two frames, which is zero unless the same point carries two frames.
    """
    dlon = lon_y - lon_x
    s1, c1, s2, c2 = np.sin(lat_x), np.cos(lat_x), np.sin(lat_y), np.cos(lat_y)
    a = c2 * np.sin(dlon)
    b = c1 * s2 - s1 * c2 * np.cos(dlon)
    theta = np.arctan2(np.sqrt(a * a + b * b), s1 * s2 + c1 * c2 * np.cos(dlon))
    ax = _bearing(lat_x, lon_x, lat_y, lon_y)
    ay = _bearing(lat_y, lon_y, lat_x, lon_x) + np.pi
    same = theta < 1e-12
    return theta, np.where(same, 0.0, ax), np.where(same, 0.0, ax - ay)


def ring_centres(nside: int):
    """``(lat, lon)`` in radians of all HEALPix pixel centres, RING order.

    Southern rings mirror the northern ones, so latitude is antisymmetric to the last bit.
    """
    lat_r, lon_r = [], []
    for i in range(1, 2 * nside + 1):
        if i < nside:
            z = 1.0 - i * i / (3.0 * nside * nside)
            phi = (np.arange(1, 4 * i + 1) - 0.5) * (np.pi / (2 * i))
        else:
            z = 4.0 / 3.0 - 2.0 * i / (3.0 * nside)
            phi = (np.arange(1, 4 * nside + 1) - 0.5 * ((i - nside + 1) % 2)) * (
                np.pi / (2 * nside)
            )
        lat_r.append(np.full(len(phi), math.asin(z) if i != 2 * nside else 0.0))
        lon_r.append(phi)
    south = [(-a, b) for a, b in zip(lat_r[:-1], lon_r[:-1])][::-1]
    lat = np.concatenate(lat_r + [a for a, _ in south])
    lon = np.concatenate(lon_r + [b for _, b in south])
    return lat, np.mod(lon, 2 * np.pi)


def face_centres(nside: int):
    """``(lat, lon)`` in radians, ``[12 * nside**2]``, in the ``[face, height, width]`` layout of the DLWP-HEALPix
    tensors, snapped to the analytic ring centres so the mirror symmetries of the pixel set hold exactly.
    """
    import earth2grid
    from earth2grid.healpix import HEALPIX_PAD_XY

    grid = earth2grid.healpix.Grid(
        level=int(round(math.log2(nside))), pixel_order=HEALPIX_PAD_XY
    )
    lat, lon = np.radians(np.asarray(grid.lat, dtype=np.float64)), np.radians(
        np.asarray(grid.lon, dtype=np.float64)
    )
    ring_lat, ring_lon = ring_centres(nside)
    miss, idx = cKDTree(unit_vector(ring_lat, ring_lon)).query(unit_vector(lat, lon))
    if miss.max() > 1e-6 or len(np.unique(idx)) != lat.size:
        raise ValueError(
            f"face layout is not a permutation of the HEALPix nside={nside} centres"
        )
    return ring_lat[idx], ring_lon[idx]


def ring_index(lat: np.ndarray):
    """Index of each pixel's latitude ring (north to south) and the sine of each ring's latitude."""
    values, inverse = np.unique(-np.round(lat, 12), return_inverse=True)
    return inverse.astype(np.int64), np.sin(-values)


def symmetry_permutation(lat: np.ndarray, lon: np.ndarray, op: str) -> np.ndarray:
    """Pixel permutation ``perm`` with ``(T x)[p] = x[perm[p]]`` for the spatial generalization transforms of
    Höver et al. (2026): ``A`` longitude + 180 degrees, ``B`` latitude -> -latitude, ``C`` longitude -> -longitude.
    The spin and parity factors are applied by the caller."""
    target = {"A": (lat, lon + np.pi), "B": (-lat, lon), "C": (lat, -lon)}[op]
    miss, idx = cKDTree(unit_vector(lat, lon)).query(unit_vector(*target))
    if miss.max() > 1e-9:
        raise ValueError(
            f"transform {op} does not map the pixel set onto itself (max miss {miss.max():.2e})"
        )
    return idx.astype(np.int64)


def radial_basis(
    theta: np.ndarray, m: int, theta_c: float, n_radial: int
) -> np.ndarray:
    """``R_{k,m}(theta)``, ``[K, *theta.shape]``: Hann window times ``J_m(pi q_k r)``, ``r = theta / theta_c``.

    This is the angular-mode-m part of a Hann-windowed Cartesian Fourier basis on the cap. Each function behaves
    like ``r**m`` at the centre, vanishes at the cap edge, and is scaled so that
    ``2 pi int R**2 sin(theta) dtheta = 1 / cap area``: a unit-amplitude smooth field then gives an O(1) response.
    """
    q = (_WAVENUMBERS if m == 0 else _WAVENUMBERS[1:])[:n_radial]

    def raw(r):
        rc = np.clip(r, 0.0, 1.0)
        return (
            np.cos(0.5 * np.pi * rc) ** 2
            * special.jv(m, np.pi * q.reshape((-1,) + (1,) * np.ndim(r)) * rc)
            * (r <= 1.0)
        )

    x, w = np.polynomial.legendre.leggauss(400)
    th = 0.5 * theta_c * (x + 1.0)
    l2 = 2 * np.pi * (raw(th / theta_c) ** 2 * np.sin(th) * (0.5 * theta_c * w)).sum(-1)
    norm = np.sqrt(l2 * 2 * np.pi * (1.0 - math.cos(theta_c)))
    return raw(np.asarray(theta, dtype=np.float64) / theta_c) / norm.reshape(
        (-1,) + (1,) * np.ndim(theta)
    )


def _remove_low_moments(e, n, theta, alpha, window):
    """Mode-n kernel ``e [P, K, NNB]`` minus the window-weighted combination of low-order terms that zeroes its
    discrete moments ``sum e theta^p e^{i m alpha}`` for ``1 <= p <= n`` (``m = -p, -p + 2, ..., p``), except the
    one the continuous kernel responds to (``p = n, m = -n``).

    The continuous kernel ``R(theta) e^{i n alpha}`` annihilates every Taylor term of the input of degree below n
    and, at degree n, all but ``theta^n e^{-i n alpha}``. On the pixels the sums do not vanish: for n = 2 the
    gradient of a smooth field leaks into the spin-2 output with a factor that depends on the orientation of the
    grid, and the leak grows relative to the (second-derivative) signal as the grid is refined.
    """
    tests = [
        theta**p * np.exp(1j * m * alpha)
        for p in range(1, n + 1)
        for m in range(-p, p + 1, 2)
        if (p, m) != (n, -n)
    ]
    basis = [window * t.conj() for t in tests]
    gram = np.array([[(b * t).sum(-1) for b in basis] for t in tests])  # [J, J, P]
    moments = np.stack([(e * t[:, None]).sum(-1) for t in tests], -1)  # [P, K, J]
    coef = np.linalg.solve(np.moveaxis(gram, -1, 0)[:, None], moments[..., None])[..., 0]
    for j, b in enumerate(basis):
        e = e - coef[..., j, None] * b[:, None]
    return e


def conv_tables(
    lat_out,
    lon_out,
    lat_in,
    lon_in,
    theta_c: float,
    n_radial: int = 3,
    n_max: int = 2,
    fold_correction: bool = True,
    moment_correction: bool = True,
) -> dict:
    """Neighbourhood tables of a convolution from the input pixels to the output pixels.

    Returns
    -------
    ``nbr [P, NNB]`` int64
        Input pixels inside each output pixel's cap; padding slots repeat the first neighbour with zero weight.
    ``kern [P, 2 * n_max + 1, K, NNB]`` float64
        Planes ``Re E_0, Re E_1, Im E_1, Re E_2, Im E_2, ...`` of ``E_n = q R_{k,n} e^{i n alpha_x} - m0 cor``;
        the mode ``-n`` is the complex conjugate. ``q = 4 pi / n_in`` is the equal-area quadrature weight.
    ``cg, sg [P, NNB]`` float64
        Cosine and sine of the transport angle ``gamma``.

    ``m0 = sum q R e^{i n alpha_x}`` is the discrete kernel's response to a parallel-transported constant, which the
    continuous kernel annihilates for n != 0. Left in, it leaks the input value into derivative-like outputs by an
    amount that depends on the grid orientation. ``cor`` removes it: the pixel itself when both grids coincide,
    otherwise a normalised Hann weight over the cap. With ``fold_correction=False`` the planes are left uncorrected
    and ``m0 [P, n_max, K]`` (complex, modes 1..n_max) is returned as well, for callers that know the input value at
    the output point (rotation tests at off-grid points).

    ``moment_correction`` also removes the discrete first and second moments that the continuous kernel annihilates,
    for the modes with ``n >= 2`` (``_remove_low_moments``). Without it the rotation error of the scalar -> spin-2
    kernel grows with resolution (4, 6, 11 % at nside 8, 16, 32 for a cap of 4 cells; 0.8, 0.6, 0.5 % with it).
    """
    lat_out, lon_out = (
        np.asarray(lat_out, dtype=np.float64).ravel(),
        np.asarray(lon_out, dtype=np.float64).ravel(),
    )
    lat_in, lon_in = (
        np.asarray(lat_in, dtype=np.float64).ravel(),
        np.asarray(lon_in, dtype=np.float64).ravel(),
    )
    n_out, n_in = lat_out.size, lat_in.size
    chord = 2 * math.sin(theta_c / 2) * (1 + 1e-9)
    lists = cKDTree(unit_vector(lat_in, lon_in)).query_ball_point(
        unit_vector(lat_out, lon_out), chord
    )
    counts = np.array([len(item) for item in lists])
    if counts.min() == 0:
        raise ValueError("a cap holds no input pixel; increase the radius")
    nnb = int(counts.max())
    nbr = np.empty((n_out, nnb), dtype=np.int64)
    for p, item in enumerate(lists):
        nbr[p, : len(item)] = np.sort(item)
        nbr[p, len(item) :] = nbr[p, 0]
    theta, ax, gamma = pair_geometry(
        lat_out[:, None], lon_out[:, None], lat_in[nbr], lon_in[nbr]
    )
    valid = (np.arange(nnb)[None, :] < counts[:, None]) & (theta < theta_c)
    quad = 4 * np.pi / n_in
    same = (
        n_out == n_in
        and np.allclose(lat_out, lat_in, atol=1e-13)
        and np.allclose(lon_out, lon_in, atol=1e-13)
    )
    if same:
        cor = ((nbr == np.arange(n_out)[:, None]) & valid).astype(np.float64)
    else:
        cor = np.cos(0.5 * np.pi * np.clip(theta / theta_c, 0, 1)) ** 2 * valid
        cor = cor / cor.sum(1, keepdims=True)
    kern = np.zeros((n_out, 2 * n_max + 1, n_radial, nnb))
    m0 = np.zeros((n_out, n_max, n_radial), dtype=np.complex128)
    for n in range(n_max + 1):
        radial = (
            np.moveaxis(radial_basis(theta, n, theta_c, n_radial), 0, 1)
            * valid[:, None, :]
            * quad
        )  # [P, K, NNB]
        if n == 0:
            kern[:, 0] = radial
            continue
        e = radial * np.exp(1j * n * ax)[:, None, :]
        if moment_correction and n >= 2:
            hann = np.cos(0.5 * np.pi * np.clip(theta / theta_c, 0, 1)) ** 2 * valid * quad
            e = _remove_low_moments(e, n, theta, ax, hann)
        m0[:, n - 1] = e.sum(-1)
        if fold_correction:
            e = e - m0[:, n - 1, :, None] * cor[:, None, :]
        kern[:, 2 * n - 1], kern[:, 2 * n] = e.real, e.imag
    tables = {
        "nbr": nbr,
        "kern": kern,
        "cg": np.cos(gamma) * valid,
        "sg": np.sin(gamma) * valid,
    }
    if not fold_correction:
        tables["m0"] = m0
    return tables


def rotation_matrix(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def rotate_points(rot: np.ndarray, lat, lon):
    v = unit_vector(lat, lon) @ rot.T
    return np.arcsin(np.clip(v[..., 2], -1, 1)), np.arctan2(v[..., 1], v[..., 0])


def frame_rotation_angle(rot: np.ndarray, lat, lon):
    """``chi(x)``: counter-clockwise angle at x from e1(x) to ``R e1(R^-1 x)``.

    An actively rotated spin-s field is ``f_rot(x) = e^{i s chi(x)} f(R^-1 x)``.
    """
    lat_b, lon_b = rotate_points(rot.T, lat, lon)
    v = local_frame(lat_b, lon_b)[0] @ rot.T
    e1, e2 = local_frame(lat, lon)
    return np.arctan2((v * e2).sum(-1), (v * e1).sum(-1))
