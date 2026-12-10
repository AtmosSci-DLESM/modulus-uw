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
    # Neighbour slots per warp. With more, the tiles spill out of registers (10x slower backward at 128
    # neighbours); with fewer, warps sit idle.
    _FWD_SLOTS_PER_WARP = 32
    _BWD_SLOTS_PER_WARP = 16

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
    def _fwd(X, WZ, Y, NBR, KERN, CG, SG, GIDX, SPIN, TGT, P, B, C, K,NT: tl.constexpr, NNB: tl.constexpr, KBP: tl.constexpr, BC: tl.constexpr, PREC: tl.constexpr):  # fmt: skip
        p = tl.program_id(0).to(tl.int64)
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
        idx = tl.load(NBR + p * NNB + j).to(tl.int64)
        # False on padding slots and outside the cap: those rows are neither read nor written.
        used = (cg * cg + sg * sg) > 0.5
        g = tl.load(GIDX + p)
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
    def _bwd(X, WZ, GY, GX, GW, NBR, KERN, CG, SG, GIDX, SPIN, TGT, P, B, C, K, NT: tl.constexpr, NNB: tl.constexpr, KBP: tl.constexpr, BC: tl.constexpr, PREC: tl.constexpr,NEED_X: tl.constexpr):  # fmt: skip
        p = tl.program_id(0).to(tl.int64)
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
        idx = tl.load(NBR + p * NNB + j).to(tl.int64)
        # False on padding slots and outside the cap: those rows are neither read nor written.
        used = (cg * cg + sg * sg) > 0.5
        g = tl.load(GIDX + p)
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
        slots_per_warp,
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
        kernel[(n_out,)](
            *tensors, tables.nbr, tables.kern, tables.cg, tables.sg, gate_idx, spin, targets,
            n_out, x_shape[1], x_shape[3], k,
            NT=targets.numel(), NNB=nnb, KBP=max(16, 1 << (5 * k - 1).bit_length()), BC=_BC, PREC=_PREC,
            num_warps=max(1, nnb // slots_per_warp), **consts,
        )  # fmt: skip

    class _Depthwise(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, wz, tables, gate_idx, spin, targets):
            x, wz = x.contiguous(), wz.contiguous()
            y = torch.empty(
                targets.numel(),
                tables.nbr.shape[0],
                *x.shape[1:],
                dtype=x.dtype,
                device=x.device,
            )
            _launch(
                _fwd,
                _FWD_SLOTS_PER_WARP,
                (x, wz, y),
                tables,
                gate_idx,
                spin,
                targets,
                x.shape,
            )
            ctx.tables, ctx.gate_idx, ctx.spin, ctx.targets = (
                tables,
                gate_idx,
                spin,
                targets,
            )
            ctx.save_for_backward(x, wz)
            return y

        @staticmethod
        def backward(ctx, gy):
            x, wz = ctx.saved_tensors
            need_x = ctx.needs_input_grad[0]
            gx = (
                torch.zeros_like(x) if need_x else x
            )  # unused by the kernel when the input needs no gradient
            gw = torch.zeros_like(wz)
            tensors = (x, wz, gy.contiguous(), gx, gw)
            _launch(
                _bwd,
                _BWD_SLOTS_PER_WARP,
                tensors,
                ctx.tables,
                ctx.gate_idx,
                ctx.spin,
                ctx.targets,
                x.shape,
                NEED_X=need_x,
            )
            return gx if need_x else None, gw, None, None, None, None


def depthwise(x, wz, tables, gate_idx, spin, targets):
    """``y [NT, P_out, B, 2, C]``. ``spin [C]`` and ``targets [NT]`` are int32 tensors, ``gate_idx [P_out]`` int64."""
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
        return _Depthwise.apply(x, wz, tables, gate_idx, spin, targets)
    return depthwise_reference(x, wz, tables, gate_idx, spin, targets)
