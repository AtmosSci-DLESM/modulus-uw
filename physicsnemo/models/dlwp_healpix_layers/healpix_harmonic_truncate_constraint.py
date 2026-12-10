"""Input-skip truncation in spherical-harmonic space.

``y := F(x) + (y - x)`` on selected prognostics: the carried state ``x`` is replaced by a low-pass copy and the
model's tendency for this step is left unchanged.

``F`` multiplies the spherical-harmonic coefficients of degree ``l`` by ``response[l]`` and removes every degree
above ``len(response) - 1``. A multiplier that depends on ``l`` only is the general form of a linear operator on
scalar fields that commutes with rotations, so this filter treats every orientation alike; a resample on the
HEALPix faces (down then up) does not. A horizontal vector, given as its eastward and northward components, is
filtered as one field through the vector transform, with the same multiplier on its divergent and rotational
parts; filtering the two components as scalars would not commute with rotations.

The transforms use the HEALPix ring quadrature, which is not exact: with ``response = 1`` a field band-limited to
``l < 1.5 nside`` comes back with a relative error of order 1e-3.

cuHPX keeps one FFT plan and one work buffer per process and direction. The plan is rebuilt whenever a call uses
another ``mmax`` (or a larger batch) than the last one, and building a plan fails inside CUDA-graph capture. Every
transform here therefore runs at ``lmax = mmax = 3 nside - 1``, the size the other cuHPX users of a training step
(window noise, spectral losses) use, with the response zero above its last degree. The inverse transforms return a
view of the shared work buffer, so their results are copied before the next transform runs.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch


def _vector_pairs(names: Sequence[str], pairs: Sequence[Sequence[str]]) -> list[tuple[str, str]]:
    """``(eastward name, northward name)`` of every vector in ``names``. A pair entry is two names, or two
    prefixes ending in ``_`` that match ``<prefix><level>``."""
    found = []
    for east, north in pairs:
        if east.endswith("_"):
            levels = [n[len(east) :] for n in names if n.startswith(east) and n[len(east) :].isdigit()]
            found += [(east + level, north + level) for level in levels]
        elif east in names:
            found.append((east, north))
    for east, north in found:
        if north not in names:
            raise ValueError(f"vector component {east!r} is selected without {north!r}")
    return found


class HarmonicSkipTruncateConstraint(torch.nn.Module):
    """Low-pass the residual-add skip with a per-degree multiplier.

    Parameters
    ----------
    in_channels, out_channels:
        Names of the prognostic inputs and of the model outputs.
    scaling:
        ``{name: {mean, std}}`` of the dataloader; needed for vector components only, which are filtered in
        physical units because the two components are scaled separately.
    response:
        Multiplier for degrees ``0 .. len(response) - 1``; higher degrees are removed. Default: a sharp cut
        that keeps ``l <= 1.5 nside - 1``, the degrees a grid of half the resolution resolves.
    variables:
        Prognostics to filter; default all of ``in_channels``.
    vector_pairs:
        Eastward and northward names (or level prefixes) of the horizontal vectors among the variables.
    """

    def __init__(
        self,
        in_channels: Sequence[str],
        out_channels: Sequence[str],
        scaling=None,
        nside: int = 64,
        response: Sequence[float] | None = None,
        variables: Sequence[str] | None = None,
        vector_pairs: Sequence[Sequence[str]] = (("eastward_wind_", "northward_wind_"),),
    ):
        super().__init__()
        in_names, out_names = [str(v) for v in in_channels], [str(v) for v in out_channels]
        selected = [str(v) for v in (in_names if variables is None else variables)]
        for name in selected:
            if name not in in_names or name not in out_names:
                raise ValueError(f"truncate variable {name!r} must be both an input and an output")
        self.nside = int(nside)
        response = [1.0] * (3 * self.nside // 2) if response is None else [float(v) for v in response]
        self.lmax = 3 * self.nside - 1  # number of degrees of the transforms (see module docstring)
        if len(response) > self.lmax:
            raise ValueError(f"nside {self.nside} transforms hold {self.lmax} degrees, got {len(response)}")
        response = response + [0.0] * (self.lmax - len(response))
        pairs = _vector_pairs(selected, vector_pairs)
        in_pair = {name for pair in pairs for name in pair}
        scalars = [name for name in selected if name not in in_pair]
        components = [name for pair in pairs for name in pair]  # east, north, east, north, ...
        if components and scaling is None:
            raise ValueError("scaling is needed to filter vector components")

        def buf(name, values, dtype=torch.float32):
            self.register_buffer(name, torch.tensor(values, dtype=dtype), persistent=False)

        # Index tensors are buffers: CUDA-graph capture cannot allocate them inside forward.
        order = scalars + components
        buf("_pred_index", [out_names.index(n) for n in order], torch.long)
        buf("_orig_index", [in_names.index(n) for n in order], torch.long)
        buf("_std", [float(scaling[n]["std"]) for n in components])
        buf("_mean", [float(scaling[n]["mean"]) for n in components])
        buf("_response", response)
        self.n_scalars, self.n_vectors = len(scalars), len(pairs)
        # Built here, on the current CUDA device, and kept out of the module tree (plain attribute): the transforms
        # hold large tables that must not enter checkpoints, and building them lazily inside forward would make
        # torch.compile trace through the cuHPX / earth2grid setup code.
        object.__setattr__(self, "_transforms", self._build(torch.device("cuda", torch.cuda.current_device())))

    def __deepcopy__(self, memo):
        # The transforms hold large tables and no state: copies (EMA model) share them.
        import copy

        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            new.__dict__[key] = value if key == "_transforms" else copy.deepcopy(value, memo)
        return new

    def _build(self, device: torch.device) -> dict:
        import earth2grid
        from cuhpx import SHTCUDA, VectoriSHT, VectorSHT, iSHTCUDA
        from earth2grid.healpix import HEALPIX_PAD_XY, PixelOrder

        level = int(round(math.log2(self.nside)))
        ring = earth2grid.healpix.Grid(level=level, pixel_order=PixelOrder.RING)
        faces = earth2grid.healpix.Grid(level=level, pixel_order=HEALPIX_PAD_XY)
        kw = dict(nside=self.nside, lmax=self.lmax, mmax=self.lmax)
        transforms = {
            "to_ring": earth2grid.get_regridder(faces, ring).to(torch.float32).to(device),
            "from_ring": earth2grid.get_regridder(ring, faces).to(torch.float32).to(device),
        }
        if self.n_scalars:
            transforms["sht"] = SHTCUDA(quad_weights="ring", **kw)
            transforms["isht"] = iSHTCUDA(quad_weights="ring", **kw)
        if self.n_vectors:
            transforms["vsht"] = VectorSHT(quad_weights="ring", **kw).to(device)
            transforms["visht"] = VectoriSHT(**kw).to(device)
        return transforms

    @torch.compiler.disable
    def lowpass(self, state: torch.Tensor) -> torch.Tensor:
        """``[B, F, T, C, H, W]`` normalised fields in the order scalars, then (east, north) pairs.

        Kept out of torch.compile: the cuHPX calls break the traced graph, and the pieces between them were
        recompiled on every call.
        """
        t = self._transforms
        b, f, steps, c, h, w = state.shape
        with torch.autocast(device_type=state.device.type, enabled=False):
            x = state.float().permute(0, 2, 3, 1, 4, 5).reshape(b * steps, c, f * h * w)
            x = t["to_ring"](x)
            response = self._response.view(-1, 1)
            parts = []
            if self.n_scalars:
                # clone: the result is a view of cuHPX's work buffer, which the vector transform below reuses.
                coeffs = t["sht"](x[:, : self.n_scalars].reshape(-1, x.shape[-1]).contiguous())
                parts.append(t["isht"](coeffs * response).view(b * steps, self.n_scalars, -1).clone())
            if self.n_vectors:
                std, mean = self._std.view(1, -1, 1), self._mean.view(1, -1, 1)
                v = (x[:, self.n_scalars :] * std + mean).view(b * steps * self.n_vectors, 2, -1)
                v = t["visht"](t["vsht"](v) * response).view(b * steps, 2 * self.n_vectors, -1)
                parts.append((v - mean) / std)
            y = t["from_ring"](torch.cat(parts, dim=1))
            return y.view(b, steps, c, f, h, w).permute(0, 3, 1, 2, 4, 5).to(state.dtype)

    def forward(self, prediction: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
        x = input.index_select(3, self._orig_index)
        y = prediction.index_select(3, self._pred_index)
        return torch.index_copy(prediction, 3, self._pred_index, self.lowpass(x) + (y - x))
