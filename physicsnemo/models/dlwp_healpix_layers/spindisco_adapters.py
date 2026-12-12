"""SpinDISCO encoder, decoder and ocean stem for ``HEALPixRecUNet`` (2D and level-aware 3D).

``SpinDiscoUNetEncoder`` / ``SpinDiscoUNetDecoder`` wrap the two halves of ``spindisco_unet`` behind the call
interface of ``UNetEncoder`` / ``UNetDecoder``: normalised ``[B * 12, C, H, W]`` channels in, the same out. They
take the channel names from ``HEALPixRecUNet`` (``takes_channel_names``) and sort every channel into what it is
geometrically:

* scalars (temperature, moisture, pressure, fluxes, masks, insolation): real part of a spin-0 channel;
* pseudo-scalars (``sin_lat``): imaginary part of a spin-0 channel;
* horizontal vectors (``vector_pairs``: an eastward and a northward name, or two prefixes of level variables):
  one spin-1 channel ``u + iv``.

A rotation mixes the two components of a vector, and a mirror flips the sign of one of them, so the pair must
enter with one common scale and no offset. The dataloader scales u and v separately and removes the mean of u, so
the encoder rebuilds ``((u_n std_u + mean_u) + i (v_n std_v + mean_v)) / s`` with ``s`` the root mean square of the
two standard deviations, and the decoder converts back. Targets, losses and metrics therefore stay in the
dataloader's normalisation.

Vertical layout. With ``n_atmosphere_levels = 0`` all channels form one group (a 2D model). Otherwise the model
has one channel group per atmosphere level plus one for the surface slab, as in ``healpix_unet3d``:
``<prefix><l>`` variables belong to level ``l``; ``broadcast_variables`` and decoder inputs go to every group;
everything else goes to the slab. Every group has its own weights in every layer, and groups exchange information
only through the three-tap vertical operator after each stage. Outputs that are not level variables are summed
over all groups, except ``slab_output_variables``.

Nothing here is recurrent: the model is a function of the current state only (``presteps: 0``).

The network runs in float32 whatever the autocast mode: the convolution kernel is float32, and half-precision
rounding of the carried state is larger than the symmetry errors these layers are built to remove.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from .healpix_unet3d import (
    DECODER_INPUT_PREFIX,
    LEVEL_VARIABLE_PREFIXES,
    HybridLevelCoordinates,
    _level_of,
)
from .spindisco_kernels import depthwise, depthwise_reference
from .spindisco_unet import ConvTables, PointMix, SpinDiscoDecoder, SpinDiscoEncoder

VECTOR_PAIRS = (
    ("eastward_wind_", "northward_wind_"),
    ("UGRD10m", "VGRD10m"),
    ("eastward_surface_stress", "northward_surface_stress"),
)


def _vector_role(name: str, vector_pairs) -> tuple[str, int] | None:
    """``(pair key, component)`` when ``name`` is the eastward (0) or northward (1) part of a vector."""
    for east, north in vector_pairs:
        for component, stem in enumerate((east, north)):
            if name == stem:
                return east, component
            if stem.endswith("_") and name.startswith(stem) and name[len(stem) :].isdigit():
                return east + name[len(stem) :], component
    return None


def _group_of(name: str, n_atm: int, level_prefixes, broadcast) -> int | None:
    """Channel group of a variable: its level, ``n_atm`` for the slab, None for every group."""
    if n_atm == 0:
        return 0
    hit = _level_of(name, level_prefixes)
    if hit is not None:
        if hit[1] >= n_atm:
            raise ValueError(f"{name!r} is above the {n_atm} atmosphere levels")
        return hit[1]
    if name in broadcast or name.startswith(DECODER_INPUT_PREFIX):
        return None
    return n_atm


def _pair_scale(scaling, east: str, north: str) -> float:
    return math.sqrt(0.5 * (float(scaling[east]["std"]) ** 2 + float(scaling[north]["std"]) ** 2))


def _vectors(names: Sequence[str], vector_pairs) -> dict[str, list[int | None]]:
    """``{pair key: [index of the eastward name, index of the northward name]}``, both present."""
    pairs: dict[str, list[int | None]] = {}
    for i, name in enumerate(names):
        role = _vector_role(name, vector_pairs)
        if role is not None:
            pairs.setdefault(role[0], [None, None])[role[1]] = i
    for key, pair in pairs.items():
        if None in pair:
            raise ValueError(f"vector {key!r} needs both its eastward and its northward component")
    return pairs


def _faces_to_pixels(x: torch.Tensor) -> torch.Tensor:
    """``[B * 12, ..., H, W]`` -> ``[12 * H * W, B, ...]`` (pixel-major, the layout of the SpinDISCO layers)."""
    n, h, w = x.shape[0], x.shape[-2], x.shape[-1]
    lead = x.shape[1:-2]
    dims = tuple(range(2, 2 + len(lead)))
    x = x.reshape(n // 12, 12, *lead, h, w).permute(1, -2, -1, 0, *dims)
    return x.reshape(12 * h * w, n // 12, *lead)


def _pixels_to_faces(z: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """``[12 * H * W, B, C]`` -> ``[B * 12, C, H, W]``."""
    return z.reshape(12, h, w, z.shape[1], z.shape[2]).permute(3, 0, 4, 1, 2).reshape(-1, z.shape[2], h, w)


def _check_nside(nside: Sequence[int], n_res: int) -> int:
    nside = [int(n) for n in nside]
    if len(nside) != n_res or any(nside[i] != nside[0] >> i for i in range(n_res)):
        raise ValueError(f"nside must halve at each of the {n_res} resolutions, got {nside}")
    return nside[0]


class SpinDiscoUNetEncoder(nn.Module):
    """Channel sorting, stem, encoder stages and down-sampling.

    ``n_channels`` is the channel unit per resolution, finest first: a resolution has ``ratio[s] * n_channels``
    channels of spin ``s`` per group. ``n_layers`` lists the blocks per resolution. ``forward`` returns the
    features of every resolution followed by a pointwise map of the sorted input, which the decoder's head reads.
    """

    takes_channel_names = True

    def __init__(
        self,
        input_channels: int,
        input_channel_names: Sequence[str],
        scaling,
        nside: Sequence[int],
        n_channels: Sequence[int] = (16, 32, 64),
        n_layers: Sequence[int] = (1, 2, 4),
        n_atmosphere_levels: int = 0,
        vector_pairs: Sequence[Sequence[str]] = VECTOR_PAIRS,
        pseudo_scalars: Sequence[str] = ("sin_lat",),
        level_variable_prefixes: Sequence[str] = LEVEL_VARIABLE_PREFIXES,
        broadcast_variables: Sequence[str] = ("sin_lat",),
        coordinates=None,
        ratio: Sequence[int] = (2, 2, 1),
        expand: int = 2,
        n_gates: int = 3,
        n_radial: int = 3,
        prod_frac: float = 0.5,
        cap_cells: float = 4.0,
        resample_cells: float = 3.0,
        ls_init: float = 0.1,
        table_dtype=torch.float32,
        enable_nhwc: bool = False,  # the four options below belong to the Cartesian encoders and are unused
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        odd_fraction: float | None = None,
    ):
        super().__init__()
        names = [str(v) for v in input_channel_names]
        if len(names) != input_channels or len(set(names)) != len(names):
            raise ValueError(f"need {input_channels} distinct input channel names, got {names}")
        n_atm = int(n_atmosphere_levels)
        self.n_levels = n_atm + 1
        if coordinates is not None:
            self.coordinates = HybridLevelCoordinates(names=names, **{str(k): v for k, v in coordinates.items()})
            if self.coordinates.n_layers != n_atm:
                raise ValueError("coordinates ak/bk do not match n_atmosphere_levels")
        else:
            self.coordinates = None
        n_coordinates = 0 if coordinates is None else 2
        zero = len(names) + n_coordinates * n_atm  # index of the all-zero channel appended to the input

        # Per group: scalar, pseudo-scalar and vector entries. An entry is (re, im) with each part
        # (channel index, scale, offset); spin 0 holds the scalars then the pseudo-scalars.
        blank = (zero, 1.0, 0.0)
        scalars = [[] for _ in range(self.n_levels)]
        pseudo = [[] for _ in range(self.n_levels)]
        vectors = [[] for _ in range(self.n_levels)]
        paired = _vectors(names, vector_pairs)
        in_pair = {i for pair in paired.values() for i in pair}
        every = range(self.n_levels)
        for i, name in enumerate(names):
            if i in in_pair:
                continue
            group = _group_of(name, n_atm, level_variable_prefixes, broadcast_variables)
            for g in every if group is None else (group,):
                if name in pseudo_scalars:
                    pseudo[g].append((blank, (i, 1.0, 0.0)))
                else:
                    scalars[g].append(((i, 1.0, 0.0), blank))
        for east, north in paired.values():
            s = _pair_scale(scaling, names[east], names[north])
            parts = tuple(
                (i, float(scaling[names[i]]["std"]) / s, float(scaling[names[i]]["mean"]) / s) for i in (east, north)
            )
            group = _group_of(names[east], n_atm, level_variable_prefixes, broadcast_variables)
            if group != _group_of(names[north], n_atm, level_variable_prefixes, broadcast_variables):
                raise ValueError(f"components {names[east]!r} and {names[north]!r} are in different groups")
            for g in every if group is None else (group,):
                vectors[g].append(parts)
        for level in range(n_atm):
            scalars[level] += [((len(names) + c * n_atm + level, 1.0, 0.0), blank) for c in range(n_coordinates)]
        widths = [max(len(v[g]) for g in every) for v in (scalars, pseudo, vectors)]
        self.cin = (widths[0] + widths[1], widths[2], 0)
        entries = []
        for g in every:
            for kind, width in zip((scalars, pseudo, vectors), widths):
                entries += kind[g] + [(blank, blank)] * (width - len(kind[g]))
        for part, label in enumerate(("re", "im")):
            index, scale, offset = zip(*(entry[part] for entry in entries))
            self.register_buffer(f"{label}_index", torch.tensor(index), persistent=False)
            self.register_buffer(f"{label}_scale", torch.tensor(scale, dtype=table_dtype), persistent=False)
            self.register_buffer(f"{label}_offset", torch.tensor(offset, dtype=table_dtype), persistent=False)

        self.core = SpinDiscoEncoder(
            _check_nside(nside, len(n_channels)), self.cin, tuple(n_layers), n_levels=self.n_levels,
            width=tuple(n_channels), ratio=tuple(ratio), expand=expand, n_gates=n_gates, n_radial=n_radial,
            prod_frac=prod_frac, cap_cells=cap_cells, resample_cells=resample_cells, ls_init=ls_init,
            table_dtype=table_dtype,
        )  # fmt: skip
        # Pointwise map of the sorted input for the decoder's head. It has a fixed width, so the decoder needs
        # no knowledge of the input channels.
        self.skip_channels = (ratio[0] * n_channels[0], ratio[1] * n_channels[0], 0)
        self.input_skip = PointMix(self.cin, self.skip_channels, self.n_levels, n_gates)
        # Rotation axis of the planet for the Coriolis gates; None is the grid's own polar axis.
        self.axis = None

    def sort_channels(self, inputs: torch.Tensor) -> torch.Tensor:
        """Normalised ``[B * 12, C, H, W]`` -> spin channels ``[P, B, 2, L * (cin0 + cin1)]``."""
        x = inputs.to(self.re_scale.dtype)
        parts = [x]
        if self.coordinates is not None:
            parts.append(self.coordinates(x))
        parts.append(x.new_zeros(x.shape[0], 1, *x.shape[2:]))
        x = torch.cat(parts, dim=1)
        re = x.index_select(1, self.re_index) * self.re_scale.view(1, -1, 1, 1) + self.re_offset.view(1, -1, 1, 1)
        im = x.index_select(1, self.im_index) * self.im_scale.view(1, -1, 1, 1) + self.im_offset.view(1, -1, 1, 1)
        return _faces_to_pixels(torch.stack([re, im], dim=1)).contiguous()

    def forward(self, inputs, conditions_cln=None, spatial_noise=None, sin_lat_gate=None):
        if conditions_cln is not None or spatial_noise is not None:
            raise NotImplementedError("SpinDiscoUNetEncoder takes neither conditions nor spatial noise")
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            x = self.sort_channels(inputs)
            return [*self.core(x, self.axis), self.input_skip(x, self.core.gates(self.axis)[0])]

    def reset(self, *args, **kwargs):
        """Nothing to reset: the encoder has no recurrent state."""


class SpinDiscoUNetDecoder(nn.Module):
    """Up-sampling, decoder stages and output head.

    ``n_channels`` lists the same channel units as the encoder, coarsest first (the order of ``UNetDecoder``);
    ``n_layers`` the blocks from the second-coarsest resolution to the finest. Every group's head proposes every
    output; ``level_output_mask`` semantics decide which groups are summed into each output.
    ``residual_variables`` are the outputs that ``HEALPixRecUNet`` adds to the input (tendencies: scaled without
    the mean); the others are full fields.
    """

    takes_channel_names = True

    def __init__(
        self,
        output_channels: int,
        output_channel_names: Sequence[str],
        scaling,
        nside: Sequence[int],
        n_channels: Sequence[int] = (64, 32, 16),
        n_layers: Sequence[int] = (2, 1),
        n_atmosphere_levels: int = 0,
        residual_variables: Sequence[str] = (),
        vector_pairs: Sequence[Sequence[str]] = VECTOR_PAIRS,
        level_variable_prefixes: Sequence[str] = LEVEL_VARIABLE_PREFIXES,
        slab_output_variables: Sequence[str] = ("surface_temperature",),
        ratio: Sequence[int] = (2, 2, 1),
        expand: int = 2,
        n_gates: int = 3,
        n_radial: int = 3,
        prod_frac: float = 0.5,
        cap_cells: float = 4.0,
        resample_cells: float = 3.0,
        ls_init: float = 0.1,
        head_gain: float = 0.1,
        table_dtype=torch.float32,
        enable_nhwc: bool = False,  # the four options below belong to the Cartesian decoders and are unused
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        odd_fraction: float | None = None,
    ):
        super().__init__()
        names = [str(v) for v in output_channel_names]
        if len(names) != output_channels or len(set(names)) != len(names):
            raise ValueError(f"need {output_channels} distinct output channel names, got {names}")
        n_atm = int(n_atmosphere_levels)
        self.n_levels = n_atm + 1
        residual = {str(v) for v in residual_variables}
        paired = _vectors(names, vector_pairs)
        in_pair = {i for pair in paired.values() for i in pair}
        scalar_names = [n for i, n in enumerate(names) if i not in in_pair]
        self.cout = (len(scalar_names), len(paired))
        n_slots = sum(self.cout)
        # Output channel o reads part `part` (0 real, 1 imaginary) of head slot `slot`.
        index, scale, offset = [0] * len(names), [1.0] * len(names), [0.0] * len(names)
        slot_names = scalar_names + [names[east] for east, _ in paired.values()]
        for slot, name in enumerate(scalar_names):
            index[names.index(name)] = slot
        for k, pair in enumerate(paired.values()):
            s = _pair_scale(scaling, names[pair[0]], names[pair[1]])
            for part, i in enumerate(pair):
                std, mean = float(scaling[names[i]]["std"]), float(scaling[names[i]]["mean"])
                index[i] = part * n_slots + self.cout[0] + k
                scale[i] = s / std
                offset[i] = 0.0 if names[i] in residual else -mean / std
        mask = torch.zeros(self.n_levels, n_slots)
        for slot, name in enumerate(slot_names):
            if n_atm == 0:
                mask[0, slot] = 1
            elif _level_of(name, level_variable_prefixes) is not None:
                mask[_level_of(name, level_variable_prefixes)[1], slot] = 1
            elif name in slab_output_variables:
                mask[n_atm, slot] = 1
            else:
                mask[:, slot] = 1
        self.register_buffer("out_index", torch.tensor(index), persistent=False)
        self.register_buffer("out_scale", torch.tensor(scale, dtype=table_dtype), persistent=False)
        self.register_buffer("out_offset", torch.tensor(offset, dtype=table_dtype), persistent=False)
        self.register_buffer("level_mask", mask.to(table_dtype), persistent=False)

        skip_channels = (ratio[0] * n_channels[-1], ratio[1] * n_channels[-1], 0)  # the encoder's input skip
        self.core = SpinDiscoDecoder(
            _check_nside(nside, len(n_channels)), skip_channels, (*self.cout, 0), tuple(n_layers),
            head_gain, n_levels=self.n_levels, width=tuple(n_channels)[::-1], ratio=tuple(ratio), expand=expand,
            n_gates=n_gates, n_radial=n_radial, prod_frac=prod_frac, cap_cells=cap_cells,
            resample_cells=resample_cells, ls_init=ls_init, table_dtype=table_dtype,
        )  # fmt: skip
        self.side = int(nside[0])
        self.axis = None

    def forward(self, inputs, conditions_cln=None, sin_lat_gate=None):
        if conditions_cln is not None:
            raise NotImplementedError("SpinDiscoUNetDecoder takes no conditions")
        with torch.autocast(device_type=inputs[-1].device.type, enabled=False):
            z = self.core(inputs[:-1], inputs[-1], self.axis)  # [P, B, 2, L * slots]
            n_pix, n_batch = z.shape[:2]
            z = (z.view(n_pix, n_batch, 2, self.n_levels, -1) * self.level_mask).sum(3)
            out = z.flatten(2).index_select(2, self.out_index) * self.out_scale + self.out_offset
            return _pixels_to_faces(out, self.side, self.side)

    def reset(self, *args, **kwargs):
        """Nothing to reset: the decoder has no recurrent state."""


class SpinDiscoMaskedStem(nn.Module):
    """Mask-normalised isotropic convolution of coupled ocean fields, ``[B, F, C, H, W]`` -> same shape.

        y(x) = sum_y k_c(theta_xy) M(y) f(y) / sum_y R_0(theta_xy) M(y)

    ``k_c = sum_k w[c, k] R_k`` is a learned radial profile per channel and ``R_0`` the positive Hann window, so
    the denominator is the valid (ocean) weight inside the cap and the stem starts as the local mean over valid
    pixels (``w = (1, 0, ...)``). Where a cap holds no valid pixel the output is zero. The kernel depends on
    distance only: with the mask rotated along, the stem commutes with rotations and mirrors.

    Drop-in for ``coupled_partial_conv.stem``: ``channel_masks`` is ``[C, F, H, W]`` with 1 on valid pixels.
    A channel whose mask is 1 everywhere (a coupled field with no land, such as the stratosphere's lowest layer
    fed to the troposphere) passes through unchanged: it needs no filling, and a scalar smoothing would mix the
    components of a wind pair without transporting their local frame. The encoder's first layer reads it with
    its proper spin instead.
    """

    def __init__(self, channel_masks: torch.Tensor, cap_cells: float = 4.0, n_radial: int = 3, eps: float = 1.0e-6,
                 table_dtype=torch.float32, **padding_options):  # fmt: skip
        super().__init__()
        masked = (channel_masks.flatten(1) < 1).any(1)
        self.register_buffer("masked", masked.nonzero()[:, 0], persistent=False)
        self.all_masked = bool(masked.all())
        channel_masks = channel_masks[masked]
        n_ch, _, side, _ = channel_masks.shape
        cell = math.sqrt(4 * math.pi / (12 * side * side))
        self.tables = ConvTables(side, side, (cap_cells - 1e-3) * cell, n_radial, table_dtype)
        mask = _faces_to_pixels(channel_masks.to(table_dtype).permute(1, 0, 2, 3))  # [P, 1, C]
        self.register_buffer("spin", torch.zeros(n_ch, dtype=torch.int32), persistent=False)
        self.register_buffer("target", torch.zeros(1, dtype=torch.int32), persistent=False)
        self.register_buffer("gate_idx", torch.zeros(mask.shape[0], dtype=torch.long), persistent=False)
        window = torch.zeros(1, 1, n_ch, n_radial, 2, dtype=table_dtype)
        window[..., 0, 0] = 1.0
        weight = depthwise_reference(self._pair(mask), window, self.tables, self.gate_idx, self.spin, self.target)
        weight = weight[0, :, :, 0]  # [P, 1, C]
        norm = torch.where(weight > eps, 1.0 / weight.clamp(min=eps), torch.zeros_like(weight))
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("norm", norm, persistent=False)
        self.weight = nn.Parameter(window[0, 0, :, :, 0].clone())  # [C, K]

    @staticmethod
    def _pair(x: torch.Tensor) -> torch.Tensor:
        """``[P, B, C]`` real -> ``[P, B, 2, C]`` with a zero imaginary part."""
        return torch.stack([x, torch.zeros_like(x)], dim=2)

    def forward(self, coupled: torch.Tensor) -> torch.Tensor:
        if self.masked.numel() == 0:
            return coupled
        sub = coupled if self.all_masked else coupled.index_select(2, self.masked)
        n_batch, n_faces, n_ch, h, w = sub.shape
        with torch.autocast(device_type=coupled.device.type, enabled=False):
            x = _faces_to_pixels(sub.reshape(n_batch * n_faces, n_ch, h, w).to(self.mask.dtype)) * self.mask
            wz = torch.stack([self.weight, torch.zeros_like(self.weight)], dim=-1).view(1, 1, n_ch, -1, 2)
            y = depthwise(self._pair(x), wz, self.tables, self.gate_idx, self.spin, self.target)[0, :, :, 0]
            y = _pixels_to_faces(y * self.norm, h, w).view(n_batch, n_faces, n_ch, h, w)
        if self.all_masked:
            return y
        return coupled.index_copy(2, self.masked, y.to(coupled.dtype))
