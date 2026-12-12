"""SpinDISCO UNet on HEALPix: a rotation-equivariant encoder-decoder of spin-weighted DISCO convolutions.

Features are complex channels grouped by spin weight 0, 1, 2. The real part of a spin-0 channel is a scalar and its
imaginary part a pseudo-scalar (it changes sign under a mirror); a spin-1 channel is a vector ``u + iv`` in the local
east/north frame; spin 2 holds symmetric trace-free tensors such as deformation. Under a mirror M every channel maps
to ``(-1)^s conj(f(Mx))`` for the east-west mirror and ``conj(f(Mx))`` for the equatorial one.

Tensors are real ``[P, B, 2, C]``: pixel, batch, (real, imaginary), channel. Channels are ordered by level group
first and by spin inside a group, so a model with ``n_levels`` vertical slabs keeps every slab's weights separate
(``n_levels = 1`` is a plain 2D model). Mixing channels is a GEMM over the last axis.

Layers
  DepthwiseMix  every channel is convolved with its own radial profile toward each target spin (spindisco_kernels),
                then a real matrix mixes channels. It maps between any two HEALPix resolutions, so it is also the
                down- and up-sampler.
  PointMix      pointwise, spin-preserving linear map (skip connections, output head).
  SpinAct       GELU on scalars, modulus gates on everything else, and products of spin fields
                (s1 x s2 -> s1 + s2, s1 x conj(s2) -> s1 - s2), which give advection-like terms.
  Block         x + layerscale * PW(SpinAct(DepthwiseMix(norm(x))))
  VerticalMix   zero-initialised three-tap exchange between adjacent level groups (n_levels > 1).

Coriolis gating: every DepthwiseMix / PointMix weight is a polynomial in ``fhat = axis . x`` (the sine of latitude
for the planet's own axis), ``W = sum_j (i if j odd else 1) fhat^j W_j`` with real ``W_j``. ``fhat`` is a
pseudo-scalar, so odd powers carry a factor i. Without it a mirror-symmetric network could not tell the two senses
of rotation apart. For the planet's axis ``fhat`` is constant on a HEALPix ring and the gates are tabulated per ring;
any other axis (symmetry tests) uses one gate entry per pixel.

Exact symmetries: every map of the sphere that sends the HEALPix pixels onto themselves, i.e. rotations about the
polar axis by multiples of 90 degrees, the equatorial mirror, and the east-west mirror together with ``axis ->
-axis``. General rotations hold up to the quadrature error of the cap sums.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .spindisco_geometry import conv_tables, face_centres, ring_index, unit_vector
from .spindisco_kernels import depthwise, level_linear

SPINS = (0, 1, 2)


class ConvTables(nn.Module):
    """Neighbourhood tables of one (output grid, input grid, radius) triple, shared by the layers that use it."""

    def __init__(
        self,
        nside_out: int,
        nside_in: int,
        theta_c: float,
        n_radial: int,
        dtype=torch.float32,
    ):
        super().__init__()
        tables = conv_tables(
            *face_centres(nside_out), *face_centres(nside_in), theta_c, n_radial
        )
        self.n_radial, self.n_out, self.n_in = (
            n_radial,
            12 * nside_out**2,
            12 * nside_in**2,
        )
        # The fused kernel works on tiles whose sides are powers of two: pad the
        # neighbour axis with zero-weight slots that point at the first neighbour.
        nnb = tables["nbr"].shape[1]
        pad = max(16, 1 << (nnb - 1).bit_length()) - nnb
        tables["nbr"] = np.concatenate(
            [tables["nbr"], np.repeat(tables["nbr"][:, :1], pad, 1)], 1
        )
        for name in ("kern", "cg", "sg"):
            zeros = np.zeros(tables[name].shape[:-1] + (pad,))
            tables[name] = np.concatenate([tables[name], zeros], -1)
        self.register_buffer(
            "nbr", torch.from_numpy(tables["nbr"]).to(torch.int32), persistent=False
        )
        for name in ("kern", "cg", "sg"):
            self.register_buffer(
                name,
                torch.from_numpy(tables[name]).to(dtype).contiguous(),
                persistent=False,
            )

    def _apply(self, fn, recurse=True):
        # The fused kernels read the tables as contiguous arrays. A memory-format conversion of the model
        # (``model.to(memory_format=torch.channels_last)``, as train.py does with ``model.enable_nhwc``) would
        # reorder the 4-D ``kern`` in memory and silently change the operator, so restore the layout afterwards.
        super()._apply(fn, recurse)
        for name, buf in self._buffers.items():
            self._buffers[name] = buf.contiguous()
        return self


class Gate:
    """Gate values ``g [G, J, 2]`` (complex pairs), ``even [G, Je]`` (real, for channel mixing) and ``idx [P]``."""

    def __init__(self, fhat: torch.Tensor, idx: torch.Tensor, n_gates: int):
        powers = torch.stack([fhat**j for j in range(n_gates)], -1)
        # Even powers are the real part, odd powers the imaginary part. Built with fills on the device: a
        # tensor created from Python values is a host-to-device copy, which CUDA-graph capture forbids.
        re, im = powers.clone(), powers.clone()
        re[:, 1::2] = 0
        im[:, 0::2] = 0
        self.g = torch.stack([re, im], -1)
        self.even = powers[:, ::2].contiguous()
        self.idx = idx


def _gate_std(n_gates: int) -> torch.Tensor:
    return torch.tensor([1.0] + [0.2] * (n_gates - 1))


class DepthwiseMix(nn.Module):
    def __init__(
        self,
        tables: ConvTables,
        cin: Sequence[int],
        cout: Sequence[int],
        n_levels: int = 1,
        n_gates: int = 3,
        norm: bool = True,
        gain: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.tables = tables
        self.cin, self.cout, self.n_levels, self.eps = (
            tuple(cin),
            tuple(cout),
            n_levels,
            eps,
        )
        self.targets = tuple(t for t in SPINS if self.cout[t] > 0)
        c, k, n_t = sum(self.cin), tables.n_radial, len(self.targets)
        spin = [s for s in SPINS for _ in range(self.cin[s])] * n_levels
        self.register_buffer(
            "spin", torch.tensor(spin, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "target_spin",
            torch.tensor(self.targets, dtype=torch.int32),
            persistent=False,
        )
        gs = _gate_std(n_gates)
        self.dw = nn.Parameter(
            torch.randn(n_levels * c, n_t, n_gates, k)
            * gs[None, None, :, None]
            / math.sqrt(k)
        )
        n_even = (
            n_gates + 1
        ) // 2  # mixing uses the even (real) gates 1, fhat^2, ...; the odd ones live in dw
        self.mix = nn.ParameterList(
            nn.Parameter(
                gain
                * torch.randn(n_levels, self.cout[t], n_even, c)
                * gs[None, None, :n_even, None]
                / math.sqrt(c)
            )
            for t in self.targets
        )
        self.gamma = nn.Parameter(torch.ones(n_levels * c)) if norm else None

    def forward(self, x: torch.Tensor, gate: Gate) -> torch.Tensor:
        """``x [P_in, B, 2, L * sum(cin)]`` -> ``[P_out, B, 2, L * sum(cout)]``."""
        rms = None
        if self.gamma is not None:
            # RMS norm per sample and channel. HEALPix pixels have equal area, so the plain mean over pixels is the
            # area mean of |z|^2. The convolution applies the scale to its input, so no normalised copy is stored.
            ms = x.square().sum(2).mean(0)
            rms = self.gamma * torch.rsqrt(ms + self.eps)
        wz = torch.einsum("gjr,ctjk->gtckr", gate.g, self.dw)
        y = depthwise(x, wz, self.tables, gate.idx, self.spin, self.target_spin, rms)
        n_pix, n_batch = y.shape[1], y.shape[2]
        scale = gate.even[gate.idx].view(n_pix, 1, 1, 1, 1, -1)
        outs = []
        for i, mix in enumerate(self.mix):
            n_lev, n_out, n_even, c = mix.shape
            z = level_linear(y[i], mix.reshape(n_lev, n_out * n_even, c))
            outs.append(
                (z.view(n_pix, n_batch, 2, n_lev, n_out, n_even) * scale).sum(-1)
            )
        return torch.cat(outs, -1).flatten(3)


class PointMix(nn.Module):
    """Pointwise gated linear map within each spin."""

    def __init__(
        self,
        cin: Sequence[int],
        cout: Sequence[int],
        n_levels: int = 1,
        n_gates: int = 3,
        gain: float = 1.0,
    ):
        super().__init__()
        self.cin, self.cout, self.n_levels = tuple(cin), tuple(cout), n_levels
        self.spins = tuple(s for s in SPINS if self.cout[s] > 0)
        if any(self.cin[s] == 0 for s in self.spins):
            raise ValueError(
                f"an output spin has no input channels: cin={self.cin}, cout={self.cout}"
            )
        gs = _gate_std(n_gates)
        self.lin = nn.ParameterList(
            nn.Parameter(
                gain
                * torch.randn(n_levels, self.cout[s], n_gates, self.cin[s])
                * gs[None, None, :, None]
                / math.sqrt(self.cin[s])
            )
            for s in self.spins
        )

    def forward(
        self, x: torch.Tensor, gate: Gate, add: torch.Tensor | None = None
    ) -> torch.Tensor:
        n_pix, n_batch = x.shape[:2]
        xl = x.view(n_pix, n_batch, 2, self.n_levels, sum(self.cin))
        g = gate.g[gate.idx]
        gr, gi = (g[..., r].view(n_pix, 1, 1, 1, -1) for r in (0, 1))
        outs = []
        for s, lin in zip(self.spins, self.lin):
            off = sum(self.cin[:s])
            n_lev, n_out, n_gates, c = lin.shape
            z = level_linear(
                xl[..., off : off + c],
                lin.reshape(n_lev, n_out * n_gates, c),
            )
            z = z.view(n_pix, n_batch, 2, n_lev, n_out, n_gates)
            zr, zi = z[:, :, 0], z[:, :, 1]
            outs.append(
                torch.stack(
                    [(gr * zr - gi * zi).sum(-1), (gr * zi + gi * zr).sum(-1)], 2
                )
            )
        out = torch.cat(outs, -1).flatten(3)
        return out if add is None else out + add


class SpinAct(nn.Module):
    """Nonlinearity on hidden channels ``n = (n0, n1, n2)`` per level, plus ``p`` product channels per product type.

    spin 0: GELU(Re z + b) + i Im z sigmoid(a |Im z| + c)      (scalars free, pseudo-scalars odd)
    spin s: z sigmoid(a |z| + c)                               (direction kept)
    products, with a0 = z0[:p], a1 = z1[:p], b1 = z1[p:2p], a2 = z2[:p]:
        -> spin 0: a1 conj(b1)          (u . w  +  i u x w)
        -> spin 1: a0 a1, a2 conj(b1)   (scalar times vector; tensor contracted with a vector)
        -> spin 2: a1 b1, a0 a2
    """

    def __init__(self, n: Sequence[int], p: int = 0, n_levels: int = 1):
        super().__init__()
        self.n, self.p, self.n_levels = tuple(n), p, n_levels
        n0, n1, n2 = self.n
        if p and not (n0 >= p and n1 >= 2 * p and n2 >= p):
            raise ValueError(
                f"p={p} product channels need n0 >= p, n1 >= 2p, n2 >= p, got {self.n}"
            )
        self.out = (n0 + p, n1 + 2 * p, n2 + 2 * p) if p else self.n
        # 1-D, so that optimizers treat them as biases and gains rather than matrices.
        self.b0 = nn.Parameter(torch.zeros(n_levels * n0))
        self.a = nn.Parameter(torch.ones(n_levels * (n0 + n1 + n2)))
        self.c = nn.Parameter(torch.zeros(n_levels * (n0 + n1 + n2)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        n0, n1, n2 = self.n
        p = self.p
        n_pix, n_batch = h.shape[:2]
        h = h.view(n_pix, n_batch, 2, self.n_levels, n0 + n1 + n2)
        re, im = h[:, :, 0], h[:, :, 1]
        # sqrt(. + tiny) keeps the gradient finite where a vector vanishes.
        mod = torch.sqrt(re.square() + im.square() + 1e-20)
        mod = torch.cat([im[..., :n0].abs(), mod[..., n0:]], -1)
        a, c = self.a.view(self.n_levels, -1), self.c.view(self.n_levels, -1)
        gate = torch.sigmoid(a * mod + c)
        out_re = torch.cat(
            [F.gelu(re[..., :n0] + self.b0.view(self.n_levels, -1)), re[..., n0:] * gate[..., n0:]], -1
        )
        out_im = im * gate
        if not p:
            return torch.stack([out_re, out_im], 2).flatten(3)

        def mul(ar, ai, br, bi):
            return ar * br - ai * bi, ar * bi + ai * br

        a0 = (re[..., :p], im[..., :p])
        a1 = (re[..., n0 : n0 + p], im[..., n0 : n0 + p])
        b1 = (re[..., n0 + p : n0 + 2 * p], im[..., n0 + p : n0 + 2 * p])
        b1c = (b1[0], -b1[1])
        a2 = (re[..., n0 + n1 : n0 + n1 + p], im[..., n0 + n1 : n0 + n1 + p])
        s0, s1, s2 = slice(0, n0), slice(n0, n0 + n1), slice(n0 + n1, None)
        parts = [
            (out_re[..., s0], out_im[..., s0]),
            mul(*a1, *b1c),
            (out_re[..., s1], out_im[..., s1]),
            mul(*a0, *a1),
            mul(*a2, *b1c),
            (out_re[..., s2], out_im[..., s2]),
            mul(*a1, *b1),
            mul(*a0, *a2),
        ]
        return torch.stack(
            [
                torch.cat([q[0] for q in parts], -1),
                torch.cat([q[1] for q in parts], -1),
            ],
            2,
        ).flatten(3)


class Block(nn.Module):
    def __init__(
        self,
        tables: ConvTables,
        c: Sequence[int],
        n_levels: int = 1,
        expand: int = 2,
        n_gates: int = 3,
        prod_frac: float = 0.5,
        ls_init: float = 0.1,
    ):
        super().__init__()
        self.c, self.n_levels = tuple(c), n_levels
        hid = tuple(expand * ci for ci in self.c)
        p = int(prod_frac * min(hid[0], hid[1] // 2, hid[2]))
        self.conv = DepthwiseMix(tables, self.c, hid, n_levels, n_gates, norm=True)
        self.act = SpinAct(hid, p, n_levels)
        self.lin2 = nn.ParameterList(
            nn.Parameter(
                torch.randn(n_levels, self.c[s], self.act.out[s])
                / math.sqrt(self.act.out[s])
            )
            for s in SPINS
        )
        self.ls = nn.Parameter(torch.full((n_levels * sum(self.c),), ls_init))

    def _tail(self, h: torch.Tensor) -> torch.Tensor:
        h = self.act(h)
        hl = h.view(*h.shape[:3], self.n_levels, sum(self.act.out))
        outs, off = [], 0
        for s, lin in zip(SPINS, self.lin2):
            outs.append(level_linear(hl[..., off : off + self.act.out[s]], lin))
            off += self.act.out[s]
        return self.ls * torch.cat(outs, -1).flatten(3)

    def forward(self, x: torch.Tensor, gate: Gate) -> torch.Tensor:
        h = self.conv(x, gate)
        if not torch.is_grad_enabled():
            return x + self._tail(h)
        # The activation and the output map are recomputed from h in the backward pass: they are cheap next to the
        # convolution, and storing their intermediates took about 8 of the 14 activation-sized tensors a block kept.
        return x + checkpoint(self._tail, h, use_reentrant=False)


class VerticalMix(nn.Module):
    """Residual three-tap exchange between adjacent level groups, within each spin. Starts at zero, so a freshly
    built model treats every level group independently."""

    def __init__(self, c: Sequence[int], n_levels: int):
        super().__init__()
        self.c, self.n_levels = tuple(c), n_levels
        self.w = nn.ParameterList(
            nn.Parameter(torch.zeros(n_levels, ci, 3 * ci)) for ci in self.c
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = x.view(*x.shape[:3], self.n_levels, sum(self.c))
        taps = F.pad(xl, (0, 0, 1, 1))  # zero level above the top and below the bottom
        outs, off = [], 0
        for ci, w in zip(self.c, self.w):
            # One product per tap on a shifted view of the padded levels: no concatenated copy of the three taps.
            y = sum(
                level_linear(taps[..., i : i + self.n_levels, off : off + ci], w[..., i * ci : (i + 1) * ci])
                for i in range(3)
            )
            outs.append(y)
            off += ci
        return x + torch.cat(outs, -1).flatten(3)


class _Grids(nn.Module):
    """Per-resolution pixel tables for the Coriolis gates, and the options shared by both halves of the UNet."""

    def __init__(
        self,
        nside: int,
        n_levels: int,
        width: Sequence[int],
        ratio: Sequence[int],
        expand: int,
        n_gates: int,
        n_radial: int,
        prod_frac: float,
        cap_cells: float,
        resample_cells: float,
        ls_init: float,
        table_dtype,
    ):
        super().__init__()
        self.n_res, self.n_gates, self.n_levels = len(width), n_gates, n_levels
        self.nsides = [nside >> i for i in range(self.n_res)]
        self.cell = [math.sqrt(4 * math.pi / (12 * n * n)) for n in self.nsides]
        self.ch = [tuple(r * w for r in ratio) for w in width]
        self.cap_cells, self.resample_cells = cap_cells, resample_cells
        self.n_radial, self.table_dtype = n_radial, table_dtype
        self.kw = dict(n_levels=n_levels, n_gates=n_gates)
        self.block_kw = dict(expand=expand, prod_frac=prod_frac, ls_init=ls_init, **self.kw)
        for i, n in enumerate(self.nsides):
            lat, lon = face_centres(n)
            ring, sin_ring = ring_index(lat)
            self.register_buffer(f"ring{i}", torch.from_numpy(ring), persistent=False)
            self.register_buffer(f"sin_ring{i}", torch.from_numpy(sin_ring).to(table_dtype), persistent=False)
            self.register_buffer(f"xyz{i}", torch.from_numpy(unit_vector(lat, lon)).to(table_dtype), persistent=False)

    def tables(self, i_out: int, i_in: int) -> ConvTables:
        """Tables within resolution ``i_out == i_in`` or between two adjacent resolutions."""
        if i_out == i_in:
            radius = (self.cap_cells - 1e-3) * self.cell[i_out]
        else:
            radius = self.resample_cells * self.cell[max(i_out, i_in)]
        return ConvTables(self.nsides[i_out], self.nsides[i_in], radius, self.n_radial, self.table_dtype)

    def stage(self, tables: ConvTables, i: int, n_blocks: int) -> nn.ModuleList:
        return nn.ModuleList(Block(tables, self.ch[i], **self.block_kw) for _ in range(n_blocks))

    def vertical(self, i: int) -> nn.Module:
        return VerticalMix(self.ch[i], self.n_levels) if self.n_levels > 1 else nn.Identity()

    def gates(self, axis: torch.Tensor | None = None) -> list[Gate]:
        """One gate table per resolution: per ring for the planet's own axis, per pixel for any other ``axis``."""
        if axis is None:
            return [
                Gate(getattr(self, f"sin_ring{i}"), getattr(self, f"ring{i}"), self.n_gates) for i in range(self.n_res)
            ]
        gates = []
        for i in range(self.n_res):
            xyz = getattr(self, f"xyz{i}")
            gates.append(Gate(xyz @ axis.to(xyz.dtype), torch.arange(xyz.shape[0], device=xyz.device), self.n_gates))
        return gates


class SpinDiscoEncoder(_Grids):
    """Stem, encoder stages and down-sampling. ``forward`` returns the skip tensor of every resolution but the
    coarsest, then the coarsest features."""

    def __init__(self, nside: int, cin: Sequence[int], depth: Sequence[int], same=None, **options):
        super().__init__(nside, **options)
        if len(depth) != self.n_res:
            raise ValueError(f"depth needs {self.n_res} entries, got {len(depth)}")
        same = same or [self.tables(i, i) for i in range(self.n_res)]
        self.stem = DepthwiseMix(same[0], cin, self.ch[0], norm=False, **self.kw)
        self.enc = nn.ModuleList(self.stage(same[i], i, depth[i]) for i in range(self.n_res))
        self.enc_vertical = nn.ModuleList(self.vertical(i) for i in range(self.n_res))
        self.down = nn.ModuleList(
            DepthwiseMix(self.tables(i + 1, i), self.ch[i], self.ch[i + 1], **self.kw) for i in range(self.n_res - 1)
        )

    def forward(self, x: torch.Tensor, axis: torch.Tensor | None = None) -> list[torch.Tensor]:
        g = self.gates(axis)
        h = self.stem(x, g[0])
        out = []
        for i in range(self.n_res):
            for block in self.enc[i]:
                h = block(h, g[i])
            h = self.enc_vertical[i](h)
            out.append(h)
            if i < self.n_res - 1:
                h = self.down[i](h, g[i + 1])
        return out


class SpinDiscoDecoder(_Grids):
    """Up-sampling, decoder stages and the output head. ``depth`` lists the blocks from the second-coarsest
    resolution to the finest. The head adds a pointwise map of the network input ``x``."""

    def __init__(self, nside: int, cin: Sequence[int], cout: Sequence[int], depth: Sequence[int], head_gain: float = 0.1,
                 same=None, **options):  # fmt: skip
        super().__init__(nside, **options)
        if len(depth) != self.n_res - 1:
            raise ValueError(f"depth needs {self.n_res - 1} entries, got {len(depth)}")
        same = same or [self.tables(i, i) for i in range(self.n_res - 1)]
        rng = range(self.n_res - 1)
        self.up_pre = nn.ModuleList(PointMix(self.ch[i + 1], self.ch[i], **self.kw) for i in rng)
        self.up = nn.ModuleList(DepthwiseMix(self.tables(i, i + 1), self.ch[i], self.ch[i], **self.kw) for i in rng)
        self.skip = nn.ModuleList(PointMix(self.ch[i], self.ch[i], **self.kw) for i in rng)
        self.dec = nn.ModuleList(self.stage(same[i], i, depth[self.n_res - 2 - i]) for i in rng)
        self.dec_vertical = nn.ModuleList(self.vertical(i) for i in rng)
        self.head = PointMix(self.ch[0], cout, gain=head_gain, **self.kw)
        self.head_in = PointMix(cin, cout, gain=head_gain, **self.kw)

    def forward(self, features: Sequence[torch.Tensor], x: torch.Tensor, axis: torch.Tensor | None = None) -> torch.Tensor:
        g = self.gates(axis)
        h = features[-1]
        for i in range(self.n_res - 2, -1, -1):
            h = self.skip[i](features[i], g[i], add=self.up[i](self.up_pre[i](h, g[i + 1]), g[i]))
            for block in self.dec[i]:
                h = block(h, g[i])
            h = self.dec_vertical[i](h)
        return self.head(h, g[0], add=self.head_in(x, g[0]))


class SpinDiscoUNet(nn.Module):
    """``forward(x [P, B, 2, L * (cin0 + cin1)], axis=None)`` -> ``[P, B, 2, L * (cout0 + cout1)]``.

    ``P = 12 * nside**2`` pixels in the ``[face, height, width]`` layout; ``cin`` / ``cout`` count the spin-0 and
    spin-1 channels of one level group. ``width`` is the channel unit per resolution: a resolution has
    ``ratio[s] * width`` channels of spin s per level group. ``depth`` lists blocks per stage, encoder resolutions
    then decoder resolutions (``len = 2 * len(width) - 1``). Radii are in units of the pixel spacing
    ``sqrt(4 pi / P)``: ``cap_cells`` within a resolution, ``resample_cells`` (of the coarser grid) between two.
    """

    def __init__(
        self,
        nside: int = 64,
        cin: Sequence[int] = (10, 8),
        cout: Sequence[int] = (9, 8),
        n_levels: int = 1,
        width: Sequence[int] = (16, 32, 64),
        ratio: Sequence[int] = (2, 2, 1),
        depth: Sequence[int] = (1, 2, 4, 2, 1),
        expand: int = 2,
        n_gates: int = 3,
        n_radial: int = 3,
        prod_frac: float = 0.5,
        cap_cells: float = 4.0,
        resample_cells: float = 3.0,
        ls_init: float = 0.1,
        head_gain: float = 0.1,
        table_dtype=torch.float32,
    ):
        super().__init__()
        n_res = len(width)
        if len(depth) != 2 * n_res - 1:
            raise ValueError(f"depth needs {2 * n_res - 1} entries for {n_res} resolutions, got {len(depth)}")
        cin, cout = (cin[0], cin[1], 0), (cout[0], cout[1], 0)
        options = dict(n_levels=n_levels, width=width, ratio=ratio, expand=expand, n_gates=n_gates, n_radial=n_radial,
                       prod_frac=prod_frac, cap_cells=cap_cells, resample_cells=resample_cells, ls_init=ls_init,
                       table_dtype=table_dtype)  # fmt: skip
        self.encoder = SpinDiscoEncoder(nside, cin, depth[:n_res], **options)
        # Both halves use the same tables within a resolution.
        same = [stage[0].conv.tables for stage in self.encoder.enc[: n_res - 1]]
        self.decoder = SpinDiscoDecoder(nside, cin, cout, depth[n_res:], head_gain, same=same, **options)

    def forward(self, x: torch.Tensor, axis: torch.Tensor | None = None) -> torch.Tensor:
        return self.decoder(self.encoder(x, axis), x, axis)


def pack(
    scalars: torch.Tensor,
    pseudo: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    n_levels: int = 1,
) -> torch.Tensor:
    """``[B, L * n, P]`` real fields -> ``[P, B, 2, L * (ns + np + nv)]``: scalars are the real part of spin-0
    channels, pseudo-scalars (e.g. the Coriolis parameter) the imaginary part, and wind is ``u + iv``.
    """
    zeros_s, zeros_p = torch.zeros_like(scalars), torch.zeros_like(pseudo)
    n_batch, _, n_pix = scalars.shape

    def lev(t):
        return t.reshape(n_batch, n_levels, -1, n_pix)

    re = torch.cat([lev(scalars), lev(zeros_p), lev(u)], 2).flatten(1, 2)
    im = torch.cat([lev(zeros_s), lev(pseudo), lev(v)], 2).flatten(1, 2)
    return torch.stack([re, im], 1).permute(3, 0, 1, 2).contiguous()
