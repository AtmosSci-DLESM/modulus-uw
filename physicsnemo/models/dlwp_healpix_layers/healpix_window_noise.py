"""Training-time noise built from the error of the previous step of the same rollout window.

``SpectralInputNoise`` (online modes) tracks the model's error across many training windows (an EMA of per-degree variance,
a cap, a random level). These modules need no state across windows. At rollout step ``k >= 1`` of a training window, the
fed-back state ``x_k`` is compared with the truth of the previous step, ``e = x_k - truth_{k-1}`` (normalized units, detached),
and the noise is a re-arranged copy of that very error:

* ``WindowSpectralNoise`` (``alpha``, or ``alpha_range``): analyse ``e`` into spherical-harmonic coefficients ``e_lm`` for
  every channel, multiply every coefficient by one random unit phase ``exp(i theta_lm)`` that is the same for all channels
  of a sample (for ``m = 0`` a random sign, so the field stays real), drop degree 0, and synthesise ``alpha`` times the result.
  Per channel the power at every ``(l, m)`` equals ``alpha**2`` times the error's, so the zonal-mean (polar-cap) content is
  kept; one common rotation per ``(l, m)`` also keeps the cross-spectra between channels (relative phases) exactly. The
  pattern is decorrelated from the sample's own error. ``alpha = 1`` is the natural choice: the noise has the energy of
  the error the model really made, doubling the input error variance. ``alpha_range = (lo, hi)`` instead draws the level
  of each sample from ``U(lo, hi)`` at every noisy step, so training sees fed-back states from clean to heavily noised
  (``(0, 2)``: mean level 1, mean power 4/3 of the error's).
* ``WindowErrorSwap`` (``alpha``): the previous-step error of another sample of the batch, global mean removed.

Both add to the state and clamp channels with a physical lower bound (specific humidity), return the noisy state, run
under ``no_grad`` in fp32, and are active in training mode only (the model decides). By default
(``keep_clamped_mean=True``) the clamp is followed by one rescale per bounded channel that restores the clean state's
global mean (``clamp_keep_mean``): the noise has no degree 0, so this keeps the global mass, water and energy of the noisy
state equal to the clean state's, which the hard constraints close their budgets against. They hold no state, so a
CUDA-graph capture sees fresh noise at every replay.

Ensembles (``n_members > 1``): the trainer folds the members of a probabilistic model into the batch member-major (row
``m * B + b`` is member ``m`` of sample ``b``). The noise of sample ``b`` is then built once, from the ensemble-mean error
``mean_m(e_{m,b})``, and the same noise is added to every member. With independent noise per member, a fair (CRPS or
energy) score is minimised when the noise-averaged members reproduce the spread of the truth: the noise becomes a spread
source the model is paid to pass through, and the incentive to remove it (the restoring pull that window noise gives a
deterministic model) is lost. Shared noise moves all members off the truth alike and adds no spread, so keeping it is
penalised. It does not stop the model from learning a wider spread for noisier inputs, which a proper score rewards.
The ensemble-mean error has somewhat less power than one member's error, between a deterministic model's error and a
member's. Members must all be on the same rank: with ensemble sharding across ranks the mean would be rank-local.

Shared noise from the sample's own ensemble-mean error can still be gamed: it carries the sample's own members and truth,
so the noisy inputs of the members can straddle the truth, and a fair score with two members rewards passing that
through. ``source="other_sample"`` (``WindowSpectralNoise``) builds the noise of sample ``b`` from the (ensemble-mean)
error of sample ``b - 1`` of the same local batch at the same step instead. After the random phase rotation, the noise
of the model's own error keeps only its power per ``(l, m)`` anyway, and another sample's error at the same step has the
same statistics, but it carries nothing about sample ``b``'s members or truth: the members stay conditionally independent
given the noisy input, the score stays proper, and its minimiser is the restoring map ``E[y | x_noisy]`` a deterministic
model learns from window noise. Borrowed errors chain through the window (step ``k``'s error of sample ``b - 1`` already
holds noise borrowed from ``b - 2``), so the number of noisy steps must stay below the samples per rank or the chain
wraps back to ``b``; the model checks this when the training truth is bound.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Mapping, Sequence

import torch

from physicsnemo.models.dlwp_healpix_layers.healpix_input_noise import clamp_keep_mean, trim_sht_tables


logger = logging.getLogger(__name__)


def _lower_table(in_channels, scaling, lower_bounds):
    if not lower_bounds:
        return None
    lower = torch.full((len(in_channels),), float("-inf"))
    for name, bound in lower_bounds.items():
        i = list(in_channels).index(name)
        lower[i] = (float(bound) - float(scaling[name]["mean"])) / float(scaling[name]["std"])
    return lower.reshape(1, 1, 1, -1, 1, 1)


class _WindowNoiseBase(torch.nn.Module):
    SOURCES = ("own", "other_sample")

    def __init__(self, in_channels, scaling, alpha, lower_bounds, keep_clamped_mean=True, n_members=1, source="own"):
        super().__init__()
        if source not in self.SOURCES:
            raise ValueError(f"source must be one of {self.SOURCES}, got {source!r}")
        self.source = source
        if source != "own":
            logger.info(f"{type(self).__name__}: noise source={source}")
        self.keep_clamped_mean = bool(keep_clamped_mean)
        self.n_members = int(n_members)
        if self.n_members < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}")
        if self.n_members > 1:
            # Logged so a run can confirm the setting reached the module (unknown keys are swallowed by ``**_``).
            logger.info(f"{type(self).__name__}: noise from the ensemble-mean error, shared by n_members={self.n_members}")
        self.in_channels = [str(c) for c in in_channels]
        self.n_channels = len(self.in_channels)
        self.alpha = float(alpha)
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        unknown = sorted(set(lower_bounds or {}) - set(self.in_channels))
        if unknown:
            raise ValueError(f"lower_bounds names not in in_channels: {unknown}")
        self.register_buffer("_lower", _lower_table(self.in_channels, scaling, lower_bounds), persistent=False)

    def _noise(self, err: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, state: torch.Tensor, err: torch.Tensor) -> torch.Tensor:
        """``state`` and ``err`` are ``[B, F, T, C, H, W]``; returns the noisy state."""
        if os.environ.get("WIN_NOISE_DISABLE") == "1":
            return self._forward_eager(state, err)
        return self._forward_impl(state, err)

    @torch.compiler.disable
    def _forward_eager(self, state, err):
        return self._forward_impl(state, err)

    def _forward_impl(self, state: torch.Tensor, err: torch.Tensor) -> torch.Tensor:
        M = self.n_members
        if err.shape[0] % M != 0:
            raise ValueError(f"batch of {err.shape[0]} rows is not a multiple of n_members={M}")
        with torch.no_grad(), torch.amp.autocast(device_type=state.device.type, enabled=False):
            err = err.detach().float()
            if M > 1:  # member-major rows: one noise per sample from the ensemble-mean error, tiled over members
                err = err.view(M, err.shape[0] // M, *err.shape[1:]).mean(0)
            if self.source == "other_sample":  # sample b takes sample b - 1's error (see module doc)
                err = torch.roll(err, shifts=1, dims=0)
            noise = self._noise(err)
            if M > 1:
                noise = noise.repeat(M, *([1] * (noise.dim() - 1)))
        out = state + noise.to(state.dtype)
        if self._lower is not None:
            if self.keep_clamped_mean:
                return clamp_keep_mean(out, state, self._lower)
            out = torch.maximum(out, self._lower.to(device=out.device, dtype=out.dtype))
        return out


class WindowErrorSwap(_WindowNoiseBase):
    """Noise = ``alpha`` times the previous-step error of another sample of the batch (global mean removed)."""

    def __init__(
        self,
        in_channels,
        scaling,
        alpha: float = 1.0,
        lower_bounds: Mapping[str, float] | None = None,
        keep_clamped_mean: bool = True,
        n_members: int = 1,
        **_,
    ):
        super().__init__(in_channels, scaling, alpha, lower_bounds, keep_clamped_mean, n_members)

    def _noise(self, err):
        other = torch.roll(err, shifts=1, dims=0)
        other = other - other.mean(dim=(1, 4, 5), keepdim=True)  # HEALPix cells have equal area: pixel mean = degree 0
        return self.alpha * other


class WindowSpectralNoise(_WindowNoiseBase):
    """Noise = ``alpha`` times the previous-step error with one common random phase rotation per ``(l, m)`` (see module doc).

    ``alpha_range = (lo, hi)`` replaces the fixed ``alpha`` with a fresh ``U(lo, hi)`` draw per sample at every call.
    ``source="other_sample"`` builds sample ``b``'s noise from sample ``b - 1``'s error (module doc).
    """

    def __init__(
        self,
        in_channels: Sequence[str],
        scaling: Mapping[str, Mapping[str, float]],
        alpha: float = 1.0,
        nside: int = 64,
        lmax: int | None = None,
        lower_bounds: Mapping[str, float] | None = None,
        alpha_range: Sequence[float] | None = None,
        keep_clamped_mean: bool = True,
        n_members: int = 1,
        source: str = "own",
        **_,
    ):
        super().__init__(in_channels, scaling, alpha, lower_bounds, keep_clamped_mean, n_members, source)
        self.alpha_range = None
        if alpha_range is not None:
            lo, hi = (float(v) for v in alpha_range)
            if not 0.0 <= lo <= hi:
                raise ValueError(f"alpha_range must satisfy 0 <= lo <= hi, got {alpha_range}")
            self.alpha_range = (lo, hi)
        self.nside = int(nside)
        self.lmax = int(lmax) if lmax is not None else 3 * self.nside - 1
        L = self.lmax
        m = torch.arange(L)
        self.register_buffer("_m0", (m == 0)[None, :].expand(L, L).clone(), persistent=False)
        object.__setattr__(self, "_sht", None)
        object.__setattr__(self, "_isht", None)
        object.__setattr__(self, "_to_ring", None)
        object.__setattr__(self, "_from_ring", None)
        self._build_transforms(torch.device("cuda", torch.cuda.current_device()))

    def _build_transforms(self, device: torch.device) -> None:
        import earth2grid
        from cuhpx import SHTCUDA, iSHTCUDA
        from earth2grid.healpix import HEALPIX_PAD_XY, PixelOrder

        level = int(round(math.log2(self.nside)))
        ring = earth2grid.healpix.Grid(level=level, pixel_order=PixelOrder.RING)
        faces = earth2grid.healpix.Grid(level=level, pixel_order=HEALPIX_PAD_XY)
        sht = SHTCUDA(nside=self.nside, lmax=self.lmax, mmax=self.lmax, quad_weights="ring")
        isht = iSHTCUDA(nside=self.nside, lmax=self.lmax, mmax=self.lmax, quad_weights="ring")
        trim_sht_tables(sht, keep="pct_weights")
        trim_sht_tables(isht, keep="pct")
        object.__setattr__(self, "_sht", sht)
        object.__setattr__(self, "_isht", isht)
        object.__setattr__(self, "_to_ring", earth2grid.get_regridder(faces, ring).to(torch.float32).to(device))
        object.__setattr__(self, "_from_ring", earth2grid.get_regridder(ring, faces).to(torch.float32).to(device))

    def __deepcopy__(self, memo):
        import copy

        new = type(self).__new__(type(self))
        memo[id(self)] = new
        shared = ("_sht", "_isht", "_to_ring", "_from_ring")
        for key, value in self.__dict__.items():
            new.__dict__[key] = value if key in shared else copy.deepcopy(value, memo)
        return new

    def _rotation(self, device) -> torch.Tensor:
        """One random unit complex number per (l, m); a random sign for m = 0 (real coefficients)."""
        L = self.lmax
        theta = torch.rand(L, L, device=device) * (2.0 * math.pi)
        sign = (torch.rand(L, 1, device=device) < 0.5).float() * 2.0 - 1.0
        re = torch.where(self._m0, sign.expand(L, L), theta.cos())
        im = torch.where(self._m0, torch.zeros_like(theta), theta.sin())
        return torch.complex(re, im)

    def _level(self, device):
        """Noise level of one sample: the fixed ``alpha``, or a fresh ``U(alpha_range)`` draw (in-graph, like the rotation)."""
        if self.alpha_range is None:
            return self.alpha
        lo, hi = self.alpha_range
        return lo + (hi - lo) * torch.rand((), device=device)

    def _noise(self, err):
        B, F, T, C, H, W = err.shape
        e = err.reshape(B, F, C, H, W).permute(0, 2, 1, 3, 4)  # [B, C, F, H, W]
        variant = os.environ.get("WIN_NOISE_VARIANT", "sample")
        if variant == "all":  # all fields at once: one transform call, larger temporaries
            ring = self._to_ring(e.reshape(B * C, -1).contiguous()).contiguous()
            alm = self._sht(ring).reshape(B, C, self.lmax, self.lmax)
            # One rotation and one level per sample, shared by its channels.
            rot = torch.stack([self._level(err.device) * self._rotation(err.device) for _ in range(B)])
            alm = alm * rot[:, None]
            alm[:, :, 0, :] = 0
            field = self._from_ring(self._isht(alm.reshape(B * C, self.lmax, self.lmax)).float().contiguous())
            noise = field.reshape(B, C, F, H, W)
        else:
            nchunk = 2 if variant == "half" else 1
            out = []
            for b in range(B):  # one sample at a time keeps the transform temporaries small (the graph holds their peak)
                rot = self._level(err.device) * self._rotation(err.device)
                parts = []
                for c0 in range(0, C, -(-C // nchunk)):  # channel chunks (the rotation is shared across them)
                    ec = e[b, c0:c0 + -(-C // nchunk)]
                    ring = self._to_ring(ec.reshape(ec.shape[0], -1).contiguous()).contiguous()
                    alm = self._sht(ring)  # [c, L, L] complex
                    alm = alm * rot[None]
                    alm[:, 0, :] = 0  # degree 0 (the global mean) stays out, as in SpectralInputNoise
                    parts.append(self._from_ring(self._isht(alm).float().contiguous()).reshape(-1, F, H, W))
                out.append(torch.cat(parts) if len(parts) > 1 else parts[0])
            noise = torch.stack(out)  # [B, C, F, H, W]
        return noise.permute(0, 2, 1, 3, 4).reshape(B, F, T, C, H, W)
