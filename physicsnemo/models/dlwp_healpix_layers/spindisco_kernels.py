"""Depthwise spin-weighted neighbourhood convolution on HEALPix.

For input channel c of spin s and every target spin t (angular mode n = t - s):

    y[t, x, c] = sum_j ( sum_k wz[g(x), t, c, k] E_n[x, k, j] ) e^{i s gamma[x, j]} x[nbr[x, j], c]

``E_n`` and ``gamma`` are the tables of ``spindisco_geometry.conv_tables`` and ``g(x)`` selects the row of the
gate-folded weights (a ring, or a pixel). Each channel keeps its own radial profile per target, so the output is
[targets x channels]; mixing channels is left to a GEMM in the caller.

Complex numbers are stored as (real, imaginary) pairs: ``x [P_in, B, 2, C]``, ``wz [G, NT, C, K, 2]``,
``y [NT, P_out, B, 2, C]``.

Two implementations: a plain PyTorch reference (any device and precision) and a fused Triton kernel (CUDA,
float32) that reads the neighbour rows of ``x`` straight from global memory and never stores a kernel or a gathered
copy. One program per output pixel:

    z[j, c]  = e^{i s(c) gamma_j} x[nbr_j, c]                        transport into the output pixel's frame
    F[m, c]  = sum_j EP[m, j] z[j, c]                                two real dots; m runs over the 5 K real planes
    y[t, c]  = sum_m V_t[m, c] F[m, c]                               V_t = the channel's weights placed on the two
                                                                     planes of its mode n = t - s(c)

``F`` serves every target spin, so ``x`` is read once. The backward pass is the adjoint in the same program
structure: the gradient of ``x`` is scattered to the neighbour rows and the gradient of ``wz`` to the weight table,
both with atomic adds (the order of the adds, hence the last bits of the gradients, varies between runs).
"""

from __future__ import annotations

from typing import Optional

import torch

# Elements of one gathered neighbourhood chunk in the reference path (bounds its transient memory).
_CHUNK_ELEMENTS = 1 << 25


def depthwise_reference(x, wz, tables, gate_idx, spin, targets):
    """Plain PyTorch, any precision and device; the fused kernel must match it."""
    n_in, n_batch, _, n_ch = x.shape
    nbr, kern = tables.nbr.long(), tables.kern
    n_out, nnb = nbr.shape
    xc = torch.complex(x[:, :, 0], x[:, :, 1])
    wc = torch.complex(wz[..., 0], wz[..., 1])
    out = xc.new_zeros(len(targets), n_out, n_batch, n_ch)
    step = max(1, _CHUNK_ELEMENTS // (nnb * n_batch * n_ch))
    spin, targets = spin.tolist(), targets.tolist()
    for p0 in range(0, n_out, step):
        sl = slice(p0, min(n_out, p0 + step))
        xg = xc[nbr[sl]]  # [p, NNB, B, C]
        transport = torch.complex(tables.cg[sl], tables.sg[sl])[:, :, None, None]
        w = wc[gate_idx[sl]]  # [p, NT, C, K]
        for s in sorted(set(spin)):
            cols = [i for i, v in enumerate(spin) if v == s]
            xs = xg[..., cols] * transport**s
            for ti, t in enumerate(targets):
                n = t - s
                m = abs(n)
                if 2 * m >= kern.shape[1]:
                    continue
                if m == 0:
                    e = torch.complex(kern[sl, 0], torch.zeros_like(kern[sl, 0]))
                else:
                    e = torch.complex(
                        kern[sl, 2 * m - 1],
                        kern[sl, 2 * m] if n > 0 else -kern[sl, 2 * m],
                    )
                ker = torch.einsum("pkj,pck->pcj", e, w[:, ti, cols])
                out[ti, sl][:, :, cols] = torch.einsum("pcj,pjbc->pbc", ker, xs)
    return torch.stack([out.real, out.imag], 3)


try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs use the reference path
    triton = None

if triton is not None:
    _PREC = "ieee"  # exact float32 products
    _BC = 16  # channels per tile
    # Neighbour slots per warp. With more, the tiles spill out of registers: 10x slower at
    # 128 neighbours (backward at any batch size, forward from batch 2).
    _SLOTS_PER_WARP = 16
    _STAGES = None  # overrides the pipelining depth (development knob)
    _WARPS = None  # overrides the warp count (development knob)
    _MAXNREG = None  # overrides the register cap per thread (development knob)

    def _options(kind, nnb, n_batch):
        """Launch options of one kernel (``kind`` = fwd, bwd_w or bwd_x) for ``nnb`` neighbour slots.

        No software pipelining: the only loop with loads is the batch loop, and its prefetch buffers cost more
        registers than they save in latency. A register cap raises the blocks per SM from 2 (the kernels otherwise
        take 210-255 registers and the backward spills); at batch 2 the tighter cap spills.
        """
        opt = dict(num_warps=max(1, nnb // _SLOTS_PER_WARP), num_stages=1, maxnreg=128 if n_batch == 1 else 168)
        opt.update(_TUNED.get((kind, nnb, n_batch == 1), {}))
        if _WARPS is not None:
            opt["num_warps"] = _WARPS
        if _STAGES is not None:
            opt["num_stages"] = _STAGES
        if _MAXNREG is not None:
            opt["maxnreg"] = _MAXNREG
        return opt

    # Measured exceptions to the defaults above, (kind, neighbour slots, batch == 1) -> options: the fastest
    # (warps, register cap) summed over every call shape of the 2D (16/32/64) and 3D (9 x 4/8/16) UNets on an A100.
    _TUNED = {
        ("bwd_w", 32, False): {"maxnreg": 128},
        ("bwd_w", 64, True): {"maxnreg": 168},
        ("bwd_w", 128, False): {"maxnreg": None},
        ("bwd_x", 32, False): {"num_warps": 4, "maxnreg": 96},
        ("bwd_x", 64, False): {"maxnreg": 96},
        ("bwd_x", 128, False): {"num_warps": 4},
        ("fwd", 32, False): {"maxnreg": 128},
        ("fwd", 64, True): {"num_warps": 2, "maxnreg": 168},
        ("fwd", 128, False): {"num_warps": 4, "maxnreg": None},
        ("fwd", 128, True): {"num_warps": 4, "maxnreg": None},
    }

    @triton.jit
    def _weights(WZ, wbase, c, cm, s, tt, K, KBP: tl.constexpr):
        """``V [KBP, BC]`` (real, imaginary) of target spin ``tt``, the plane masks and the weight offsets.

        Channel c uses mode n = tt - s(c): its real plane is row block 0 (n = 0) or 2|n| - 1, its imaginary plane
        row block 2|n|, entered with the sign of n (mode -n is the conjugate kernel).
        """
        kk = tl.arange(0, KBP)
        pl = kk // K
        k = kk - pl * K
        n = tt - s
        m = tl.abs(n)
        sgn = tl.where(n < 0, -1.0, 1.0).to(tl.float32)
        is_re = (pl[:, None] == tl.where(m == 0, 0, 2 * m - 1)[None, :]) & cm[None, :]
        is_im = (pl[:, None] == (2 * m)[None, :]) & (m > 0)[None, :] & cm[None, :]
        wo = ((wbase + c[None, :]) * K + k[:, None]) * 2
        live = is_re | is_im
        wr = tl.load(WZ + wo, mask=live, other=0.0)
        wi = tl.load(WZ + wo + 1, mask=live, other=0.0)
        vr = tl.where(is_re, wr, 0.0) - tl.where(is_im, sgn[None, :] * wi, 0.0)
        vi = tl.where(is_re, wi, 0.0) + tl.where(is_im, sgn[None, :] * wr, 0.0)
        return vr, vi, is_re, is_im, sgn, wo

    @triton.jit
    def _fwd(X, WZ, Y, NBR, KERN, CG, SG, GIDX, SPIN, TGT, P, B, C, K,NT: tl.constexpr, NNB: tl.constexpr, KBP: tl.constexpr, BC: tl.constexpr, PREC: tl.constexpr, IDX: tl.constexpr):  # fmt: skip
        p = tl.program_id(0).to(IDX)
        j = tl.arange(0, NNB)
        kk = tl.arange(0, KBP)
        ep = tl.load(
            KERN + (p * (5 * K) + kk[:, None]) * NNB + j[None, :],
            mask=(kk < 5 * K)[:, None],
            other=0.0,
        )
        cg = tl.load(CG + p * NNB + j)
        sg = tl.load(SG + p * NNB + j)
        c2 = cg * cg - sg * sg
        s2 = 2.0 * cg * sg
        idx = tl.load(NBR + p * NNB + j).to(IDX)
        # False on padding slots and outside the cap: those rows are neither read nor written.
        used = (cg * cg + sg * sg) > 0.5
        g = tl.load(GIDX + p).to(IDX)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            cm = c < C
            xm = used[:, None] & cm[None, :]
            s = tl.load(SPIN + c, mask=cm, other=0)
            phr = tl.where(
                s[None, :] == 0,
                1.0,
                tl.where(s[None, :] == 1, cg[:, None], c2[:, None]),
            )
            phi = tl.where(
                s[None, :] == 0,
                0.0,
                tl.where(s[None, :] == 1, sg[:, None], s2[:, None]),
            )
            for b in range(B):
                xo = (idx[:, None] * B + b) * 2 * C + c[None, :]
                xr = tl.load(X + xo, mask=xm, other=0.0)
                xi = tl.load(X + xo + C, mask=xm, other=0.0)
                fr = tl.dot(ep, phr * xr - phi * xi, input_precision=PREC)
                fi = tl.dot(ep, phr * xi + phi * xr, input_precision=PREC)
                for ti in tl.static_range(NT):
                    vr, vi, _a, _b, _c, _d = _weights(
                        WZ, (g * NT + ti) * C, c, cm, s, tl.load(TGT + ti), K, KBP
                    )
                    yo = ((ti * P + p) * B + b) * 2 * C + c
                    tl.store(Y + yo, tl.sum(fr * vr - fi * vi, axis=0), mask=cm)
                    tl.store(Y + yo + C, tl.sum(fi * vr + fr * vi, axis=0), mask=cm)

    @triton.jit
    def _bwd(X, WZ, GY, GX, GW, NBR, KERN, CG, SG, GIDX, SPIN, TGT, P, B, C, K, NT: tl.constexpr, NNB: tl.constexpr, KBP: tl.constexpr, BC: tl.constexpr, PREC: tl.constexpr, IDX: tl.constexpr, NEED_X: tl.constexpr, NEED_W: tl.constexpr):  # fmt: skip
        p = tl.program_id(0).to(IDX)
        j = tl.arange(0, NNB)
        kk = tl.arange(0, KBP)
        ep = tl.load(
            KERN + (p * (5 * K) + kk[:, None]) * NNB + j[None, :],
            mask=(kk < 5 * K)[:, None],
            other=0.0,
        )
        cg = tl.load(CG + p * NNB + j)
        sg = tl.load(SG + p * NNB + j)
        c2 = cg * cg - sg * sg
        s2 = 2.0 * cg * sg
        idx = tl.load(NBR + p * NNB + j).to(IDX)
        # False on padding slots and outside the cap: those rows are neither read nor written.
        used = (cg * cg + sg * sg) > 0.5
        g = tl.load(GIDX + p).to(IDX)
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            cm = c < C
            xm = used[:, None] & cm[None, :]
            s = tl.load(SPIN + c, mask=cm, other=0)
            phr = tl.where(
                s[None, :] == 0,
                1.0,
                tl.where(s[None, :] == 1, cg[:, None], c2[:, None]),
            )
            phi = tl.where(
                s[None, :] == 0,
                0.0,
                tl.where(s[None, :] == 1, sg[:, None], s2[:, None]),
            )
            pr = tl.where(
                s[:, None] == 0,
                1.0,
                tl.where(s[:, None] == 1, cg[None, :], c2[None, :]),
            )
            pi = tl.where(
                s[:, None] == 0,
                0.0,
                tl.where(s[:, None] == 1, sg[None, :], s2[None, :]),
            )
            for b in range(B):
                if NEED_W:
                    xo = (idx[:, None] * B + b) * 2 * C + c[None, :]
                    xr = tl.load(X + xo, mask=xm, other=0.0)
                    xi = tl.load(X + xo + C, mask=xm, other=0.0)
                    fr = tl.dot(ep, phr * xr - phi * xi, input_precision=PREC)
                    fi = tl.dot(ep, phr * xi + phi * xr, input_precision=PREC)
                dfr = tl.zeros([KBP, BC], tl.float32)
                dfi = tl.zeros([KBP, BC], tl.float32)
                for ti in tl.static_range(NT):
                    vr, vi, is_re, is_im, sgn, wo = _weights(
                        WZ, (g * NT + ti) * C, c, cm, s, tl.load(TGT + ti), K, KBP
                    )
                    yo = ((ti * P + p) * B + b) * 2 * C + c
                    gr = tl.load(GY + yo, mask=cm, other=0.0)[None, :]
                    gi = tl.load(GY + yo + C, mask=cm, other=0.0)[None, :]
                    dfr += gr * vr + gi * vi
                    dfi += gi * vr - gr * vi
                    if NEED_W:
                        dvr = gr * fr + gi * fi
                        dvi = gi * fr - gr * fi
                        live = is_re | is_im
                        dwr = tl.where(is_re, dvr, 0.0) + tl.where(
                            is_im, sgn[None, :] * dvi, 0.0
                        )
                        dwi = tl.where(is_re, dvi, 0.0) - tl.where(
                            is_im, sgn[None, :] * dvr, 0.0
                        )
                        tl.atomic_add(GW + wo, dwr, mask=live, sem="relaxed")
                        tl.atomic_add(GW + wo + 1, dwi, mask=live, sem="relaxed")
                if NEED_X:
                    # [BC, NNB] tiles: the product in this orientation is 2.5x faster than its transpose.
                    dzr = tl.dot(tl.trans(dfr), ep, input_precision=PREC)
                    dzi = tl.dot(tl.trans(dfi), ep, input_precision=PREC)
                    go = (idx[None, :] * B + b) * 2 * C + c[:, None]
                    gm = used[None, :] & cm[:, None]
                    tl.atomic_add(GX + go, pr * dzr + pi * dzi, mask=gm, sem="relaxed")
                    tl.atomic_add(
                        GX + go + C, pr * dzi - pi * dzr, mask=gm, sem="relaxed"
                    )

    def _launch(
        kernel,
        kind,
        tensors,
        tables,
        gate_idx,
        spin,
        targets,
        x_shape,
        **consts,
    ):
        n_out, nnb = tables.nbr.shape
        k = tables.kern.shape[2]
        # 32-bit offsets when every addressed element fits (fewer registers); the output is the largest tensor.
        big = targets.numel() * max(n_out, x_shape[0]) * x_shape[1] * 2 * x_shape[3] >= 2**31
        kernel[(n_out,)](
            *tensors, tables.nbr, tables.kern, tables.cg, tables.sg, gate_idx, spin, targets,
            n_out, x_shape[1], x_shape[3], k,
            NT=targets.numel(), NNB=nnb, KBP=max(16, 1 << (5 * k - 1).bit_length()), BC=_BC, PREC=_PREC,
            IDX=tl.int64 if big else tl.int32, **consts, **_options(kind, nnb, x_shape[1]),
        )  # fmt: skip

    class _Tables:
        def __init__(self, nbr, kern, cg, sg):
            self.nbr, self.kern, self.cg, self.sg = nbr, kern, cg, sg

    # The launches are custom operators, opaque to torch.compile: their outputs are allocated inside, so the
    # compiler neither traces the Triton source nor clones the buffers the kernels write into. The optional
    # per-sample input scale ``[B, C]`` is applied inside too, so the compiler never sees (and stores) the scaled
    # input: the backward pass rebuilds it from x.
    @torch.library.custom_op("spindisco::depthwise_fwd", mutates_args=())
    def _depthwise_fwd(x: torch.Tensor, wz: torch.Tensor, scale: Optional[torch.Tensor], nbr: torch.Tensor, kern: torch.Tensor, cg: torch.Tensor, sg: torch.Tensor, gate_idx: torch.Tensor, spin: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:  # fmt: skip
        xs = x if scale is None else x * scale[None, :, None, :]
        y = torch.empty(targets.shape[0], nbr.shape[0], *x.shape[1:], dtype=x.dtype, device=x.device)
        _launch(_fwd, "fwd", (xs, wz, y), _Tables(nbr, kern, cg, sg), gate_idx, spin, targets, x.shape)
        return y

    @_depthwise_fwd.register_fake
    def _(x, wz, scale, nbr, kern, cg, sg, gate_idx, spin, targets):
        return x.new_empty(targets.shape[0], nbr.shape[0], *x.shape[1:])

    @torch.library.custom_op("spindisco::depthwise_bwd", mutates_args=())
    def _depthwise_bwd(x: torch.Tensor, wz: torch.Tensor, scale: Optional[torch.Tensor], gy: torch.Tensor, nbr: torch.Tensor, kern: torch.Tensor, cg: torch.Tensor, sg: torch.Tensor, gate_idx: torch.Tensor, spin: torch.Tensor, targets: torch.Tensor, need_x: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
        """Gradients of (x, wz, scale); empty tensors for x and the scale when ``need_x`` is false or there is no
        scale."""
        xs = x if scale is None else x * scale[None, :, None, :]
        gxs = torch.zeros_like(x) if need_x else x.new_empty(0)
        gw = torch.zeros_like(wz)
        tensors = (xs, wz, gy.contiguous(), gxs if need_x else xs, gw)
        tables = _Tables(nbr, kern, cg, sg)
        # Two launches, weight gradient then input gradient: one program doing both needs more registers than a
        # thread has and spills. The input gradient needs neither the gather of x nor the forward products.
        for flags in ((False, True), (True, False)) if need_x else ((False, True),):
            _launch(_bwd, "bwd_x" if flags[0] else "bwd_w", tensors, tables, gate_idx, spin, targets, x.shape,
                    NEED_X=flags[0], NEED_W=flags[1])  # fmt: skip
        if scale is None or not need_x:
            return gxs, gw, x.new_empty(0)
        return gxs * scale[None, :, None, :], gw, (gxs * x).sum((0, 2))

    @_depthwise_bwd.register_fake
    def _(x, wz, scale, gy, nbr, kern, cg, sg, gate_idx, spin, targets, need_x):
        gs = scale.new_empty(scale.shape) if (scale is not None and need_x) else x.new_empty(0)
        return (x.new_empty(x.shape) if need_x else x.new_empty(0)), wz.new_empty(wz.shape), gs

    class _Depthwise(torch.autograd.Function):
        """``scale [B, C]`` (or None) multiplies the input per sample and channel; only x and the scale are kept for
        the backward pass."""

        @staticmethod
        def forward(ctx, x, wz, scale, tables, gate_idx, spin, targets):
            x, wz = x.contiguous(), wz.contiguous()
            tabs = (tables.nbr, tables.kern, tables.cg, tables.sg)
            y = _depthwise_fwd(x, wz, scale, *tabs, gate_idx, spin, targets)
            ctx.tabs, ctx.gate_idx, ctx.spin, ctx.targets = tabs, gate_idx, spin, targets
            ctx.save_for_backward(x, wz, scale)
            return y

        @staticmethod
        def backward(ctx, gy):
            x, wz, scale = ctx.saved_tensors
            need_x = ctx.needs_input_grad[0] or (scale is not None and ctx.needs_input_grad[2])
            gx, gw, gs = _depthwise_bwd(x, wz, scale, gy, *ctx.tabs, ctx.gate_idx, ctx.spin, ctx.targets, need_x)
            return (
                gx if ctx.needs_input_grad[0] else None,
                gw,
                gs if (scale is not None and ctx.needs_input_grad[2]) else None,
                None, None, None, None,
            )  # fmt: skip


if triton is not None:
    # Exact float32 products: TF32 here changes the weight gradients by up to tens of percent where they nearly
    # cancel over pixels, and 3xTF32 is no faster than the exact path at these shapes (the GEMMs are narrow).
    _LIN_PREC = "ieee"
    _LIN_BM, _LIN_WARPS = 128, 4  # rows per program and warps of the forward / input-gradient kernel

    @triton.jit
    def _lin(X, W, Y, N, CI, CO, sxn, sxl, swl, swo, swc, syn, syl, BM: tl.constexpr, BK: tl.constexpr, BO: tl.constexpr, PREC: tl.constexpr):  # fmt: skip
        """``Y[n, l, :CO] = W[l] X[n, l, :CI]``, ``W[l]`` addressed as [CO, CI] through the strides ``swo, swc``."""
        n = tl.program_id(0) * BM + tl.arange(0, BM)
        l = tl.program_id(1)
        o = tl.program_id(2) * BO + tl.arange(0, BO)
        nm, om = n < N, o < CO
        acc = tl.zeros([BM, BO], tl.float32)
        for k0 in range(0, CI, BK):
            k = k0 + tl.arange(0, BK)
            km = k < CI
            xt = tl.load(X + n[:, None] * sxn + l * sxl + k[None, :], mask=nm[:, None] & km[None, :], other=0.0)
            wt = tl.load(W + l * swl + o[None, :] * swo + k[:, None] * swc, mask=km[:, None] & om[None, :], other=0.0)
            acc += tl.dot(xt, wt, input_precision=PREC)
        tl.store(Y + n[:, None] * syn + l * syl + o[None, :], acc, mask=nm[:, None] & om[None, :])

    @triton.jit
    def _lin_wgrad(X, G, GW, N, CI, CO, sxn, sxl, sgn, sgl, CHUNK, BM: tl.constexpr, BK: tl.constexpr, BO: tl.constexpr, PREC: tl.constexpr):  # fmt: skip
        """Partial weight gradient of one chunk of rows: ``GW[chunk, l, o, k] = sum_n G[n, l, o] X[n, l, k]``."""
        chunk, l, t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        n_k = tl.cdiv(CI, BK)
        o = (t // n_k) * BO + tl.arange(0, BO)
        k = (t % n_k) * BK + tl.arange(0, BK)
        om, km = o < CO, k < CI
        acc = tl.zeros([BO, BK], tl.float32)
        for n0 in range(chunk * CHUNK, tl.minimum(chunk * CHUNK + CHUNK, N), BM):
            n = n0 + tl.arange(0, BM)
            nm = n < N
            xt = tl.load(X + n[:, None] * sxn + l * sxl + k[None, :], mask=nm[:, None] & km[None, :], other=0.0)
            gt = tl.load(G + n[:, None] * sgn + l * sgl + o[None, :], mask=nm[:, None] & om[None, :], other=0.0)
            acc += tl.dot(tl.trans(gt), xt, input_precision=PREC)
        go = ((chunk * tl.num_programs(1) + l) * CO + o[:, None]) * CI + k[None, :]
        tl.store(GW + go, acc, mask=om[:, None] & km[None, :])

    def _p2(v, lo, hi):
        return min(hi, max(lo, triton.next_power_of_2(v)))

    def _rows(t):
        """(rows, row stride, level stride) of a [P, B, 2, L, c] view whose (P, B, 2) axes are one uniform row axis."""
        n_pix, n_batch = t.shape[0], t.shape[1]
        r = t.stride(2)
        if t.stride(4) != 1 or t.stride(1) != 2 * r or t.stride(0) != n_batch * 2 * r:
            return None
        return n_pix * n_batch * 2, r, t.stride(3)

    def _lin_launch(x, w, n_out, n_in, swo, swc):
        """x [P, B, 2, L, n_in] with a uniform row axis -> contiguous [P, B, 2, L, n_out]."""
        n_rows, sxn, sxl = _rows(x)
        n_lev = x.shape[3]
        y = torch.empty(*x.shape[:4], n_out, device=x.device, dtype=x.dtype)
        bo = _p2(n_out, 16, 64)
        grid = (triton.cdiv(n_rows, _LIN_BM), n_lev, triton.cdiv(n_out, bo))
        _lin[grid](x, w, y, n_rows, n_in, n_out, sxn, sxl, w.stride(0), swo, swc, n_lev * n_out, n_out,
                   BM=_LIN_BM, BK=_p2(n_in, 16, 32), BO=bo, PREC=_LIN_PREC, num_warps=_LIN_WARPS)  # fmt: skip
        return y

    def _lin_wgrad_launch(x, w, gy):
        n_lev, n_out, n_in = w.shape
        n_rows, sxn, sxl = _rows(x)
        # Deterministic weight gradient: fixed chunks of rows, partial sums added by torch.
        chunk = max(1024, triton.cdiv(triton.cdiv(n_rows, 1024), max(1, 512 // n_lev)) * 1024)
        n_chunk = triton.cdiv(n_rows, chunk)
        bo, bk = _p2(n_out, 16, 64), _p2(n_in, 16, 32)
        part = torch.empty(n_chunk, n_lev, n_out, n_in, device=x.device, dtype=x.dtype)
        grid = (n_chunk, n_lev, triton.cdiv(n_out, bo) * triton.cdiv(n_in, bk))
        _lin_wgrad[grid](x, gy, part, n_rows, n_in, n_out, sxn, sxl, n_lev * n_out, n_out, chunk,
                         BM=128, BK=bk, BO=bo, PREC=_LIN_PREC, num_stages=2)  # fmt: skip
        return part.sum(0)

    @torch.library.custom_op("spindisco::level_linear_fwd", mutates_args=())
    def _level_linear_fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if _rows(x) is None:
            x = x.contiguous()
        return _lin_launch(x, w, w.shape[1], w.shape[2], w.stride(1), w.stride(2))

    @_level_linear_fwd.register_fake
    def _(x, w):
        return x.new_empty(*x.shape[:4], w.shape[1])

    @torch.library.custom_op("spindisco::level_linear_bwd", mutates_args=())
    def _level_linear_bwd(x: torch.Tensor, w: torch.Tensor, gy: torch.Tensor, need_x: bool) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        if _rows(x) is None:
            x = x.contiguous()
        gy = gy.contiguous()
        gx = _lin_launch(gy, w, w.shape[2], w.shape[1], w.stride(2), w.stride(1)) if need_x else x.new_empty(0)
        return gx, _lin_wgrad_launch(x, w, gy)

    @_level_linear_bwd.register_fake
    def _(x, w, gy, need_x):
        return (x.new_empty(*x.shape[:4], w.shape[2]) if need_x else x.new_empty(0)), w.new_empty(w.shape)

    class _LevelLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return _level_linear_fwd(x, w)

        @staticmethod
        def backward(ctx, gy):
            x, w = ctx.saved_tensors
            gx, gw = _level_linear_bwd(x, w, gy, ctx.needs_input_grad[0])
            return (gx if ctx.needs_input_grad[0] else None), gw


def level_linear(x, weight):
    """``x [P, B, 2, L, c]`` (a view such as one spin's slice of every level group) times ``weight [L, o, c]`` ->
    ``[P, B, 2, L, o]``, each level group with its own matrix. A 4-D ``x [P, B, 2, L * c]`` is read as
    ``[P, B, 2, L, c]``.

    With several level groups on CUDA, a Triton GEMM indexed by level reads the view in place (no copy of the
    slice); its weight gradient sums fixed chunks of rows, so it is deterministic. cuDNN's grouped 1x1 convolution
    spends most of its time slicing and copying the groups, above all in the backward pass (2.5x slower). With one
    level group, and off CUDA, a 1x1 convolution on the channels-last view: cuDNN's dense GEMM is the faster one there.
    """
    n_levels, n_out, n_in = weight.shape
    if x.dim() == 4:
        x = x.unflatten(3, (n_levels, n_in))
    n_pix, n_batch = x.shape[0], x.shape[1]
    if (
        n_levels > 1
        and triton is not None
        and x.is_cuda
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
    ):
        return _LevelLinear.apply(x, weight.contiguous())
    y = torch.nn.functional.conv2d(
        x.reshape(1, n_pix, n_batch * 2, n_levels * n_in).permute(0, 3, 1, 2),
        weight.reshape(n_levels * n_out, n_in, 1, 1),
        groups=n_levels,
    )
    return y.permute(0, 2, 3, 1).reshape(n_pix, n_batch, 2, n_levels, n_out)


def depthwise(x, wz, tables, gate_idx, spin, targets, scale=None):
    """``y [NT, P_out, B, 2, C]`` of the input ``x * scale`` (``scale [B, C]``, default 1). ``spin [C]`` and
    ``targets [NT]`` are int32 tensors, ``gate_idx [P_out]`` int64."""
    fused = (
        triton is not None
        and x.is_cuda
        and x.dtype == torch.float32
        and tables.kern.dtype == torch.float32
    )
    if (
        fused
        and tables.nbr.shape[1] >= 16
        and tables.nbr.shape[1] & (tables.nbr.shape[1] - 1) == 0
    ):
        return _Depthwise.apply(x, wz, scale, tables, gate_idx, spin, targets)
    if scale is not None:
        x = x * scale[None, :, None, :]
    return depthwise_reference(x, wz, tables, gate_idx, spin, targets)
