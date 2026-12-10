"""Depthwise spin-weighted neighbourhood convolution on HEALPix.

For input channel c of spin s and every target spin t (angular mode n = t - s):

    y[t, x, c] = sum_j ( sum_k wz[g(x), t, c, k] E_n[x, k, j] ) e^{i s gamma[x, j]} x[nbr[x, j], c]

``E_n`` and ``gamma`` are the tables of ``spindisco_geometry.conv_tables`` and ``g(x)`` selects the row of the
gate-folded weights (a ring, or a pixel). Each channel keeps its own radial profile per target, so the output is
[targets x channels]; mixing channels is left to a GEMM in the caller.

Complex numbers are stored as (real, imaginary) pairs: ``x [P_in, B, 2, C]``, ``wz [G, NT, C, K, 2]``,
``y [NT, P_out, B, 2, C]``.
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
    spin = spin.tolist()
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


def depthwise(x, wz, tables, gate_idx, spin, targets):
    return depthwise_reference(x, wz, tables, gate_idx, spin, targets)
