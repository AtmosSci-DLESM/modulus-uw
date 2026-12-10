"""Level-aware (3D) encoder and decoder for ``HEALPixRecUNet``.

The atmosphere is a stack of ``n_atmosphere_levels`` model layers (index 0 = top)
plus one surface slab. Each level is one more entry in the batch dimension
(``[L * B * 12, C, H, W]``, level outermost), so every horizontal operation of
the 2D UNet (padding, steerable ConvNeXt blocks, down/up-sampling, ConvGRU) runs
unchanged and shares its weights across levels. Levels exchange information only
through the vertical operator of ``ReflectionSteerableLevelCoupledConvNeXtBlock``,
which reads the level above, the level itself and the level below. One operator
therefore moves information exactly one level, and the number of operators per
step is a hard limit on how far the surface slab reaches in one step.

Which variable a level reads or writes is decided from the channel names that
``HEALPixRecUNet`` passes to classes with ``takes_channel_names = True``:

* ``<prefix><l>`` with a prefix in ``level_variable_prefixes``: level ``l`` only.
* ``broadcast_variables`` and decoder inputs (insolation): every level.
* everything else (surface pressure, skin temperature, SST, sea ice, land
  fraction, orography): the slab only.
* outputs that are not level variables are read from every level, except
  ``slab_output_variables``, which are read from the slab only.

North-south reflection equivariance is structural, as in the 2D model: channels
are ``[even | odd]``, every per-level weight is same-parity, and every per-level
additive term acts on the even bank only.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch as th
import torch.nn as nn
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.checkpoint import checkpoint

from .healpix_decoder import UNetDecoder
from .healpix_encoder import UNetEncoder
from .reflection_ops import bank_sizes
from .reflection_steerable_blocks import ReflectionSteerableMulti_SymmetricConvNeXtBlock

GRAVITY = 9.80665
RDGAS = 287.05
RVGAS = 461.5

LEVEL_VARIABLE_PREFIXES = (
    "air_temperature_",
    "specific_total_water_",
    "eastward_wind_",
    "northward_wind_",
)
# HEALPixRecUNet names the decoder-input (insolation) channels like this.
DECODER_INPUT_PREFIX = "decoder_input_"


def _level_of(name: str, prefixes: Sequence[str]) -> tuple[str, int] | None:
    """``(prefix, level)`` when ``name`` is ``<prefix><level>``, else None."""
    for prefix in prefixes:
        tail = name[len(prefix) :]
        if name.startswith(prefix) and tail.isdigit():
            return prefix, int(tail)
    return None


def _with_keys(config, **extra) -> DictConfig:
    """Copy of a Hydra block config with extra constructor arguments."""
    base = OmegaConf.to_container(config, resolve=True) if isinstance(config, DictConfig) else dict(config)
    return OmegaConf.create({**base, **extra})


def level_input_layout(
    names: Sequence[str],
    n_even: int,
    n_atmosphere_levels: int,
    level_variable_prefixes: Sequence[str] = LEVEL_VARIABLE_PREFIXES,
    broadcast_variables: Sequence[str] = ("sin_lat",),
    n_coordinates: int = 0,
) -> tuple[th.Tensor, int]:
    """Gather index that turns the flat encoder input into per-level inputs.

    ``names`` are the flat input channels in the model's ``[even | odd]`` order
    (``names[:n_even]`` even). The flat input is extended by
    ``n_coordinates * n_atmosphere_levels`` coordinate channels (coordinate-major,
    all even) and then one all-zero channel. Returns ``(index, level_even)``:
    ``index[l]`` lists the extended-input channels of level ``l`` in the order
    ``[own even | broadcast even | own odd | broadcast odd]``; slots a level does
    not have point at the zero channel. Row ``n_atmosphere_levels`` is the slab.
    """
    n_atm = int(n_atmosphere_levels)
    n_in = len(names)
    zero = n_in + n_coordinates * n_atm
    # own[parity][level] and broadcast[parity]: channel indices, parity 0 = even.
    own = [[[] for _ in range(n_atm + 1)] for _ in range(2)]
    broadcast = [[], []]
    for i, name in enumerate(names):
        parity = int(i >= n_even)
        hit = _level_of(name, level_variable_prefixes)
        if hit is not None:
            if hit[1] >= n_atm:
                raise ValueError(f"{name!r} is above the {n_atm} atmosphere levels")
            own[parity][hit[1]].append(i)
        elif name in broadcast_variables or name.startswith(DECODER_INPUT_PREFIX):
            broadcast[parity].append(i)
        else:
            own[parity][n_atm].append(i)
    # Every atmosphere level must hold the same variables in the same slots,
    # because the horizontal blocks are shared across levels.
    kinds = [
        [[_level_of(names[i], level_variable_prefixes)[0] for i in own[parity][level]] for parity in range(2)]
        for level in range(n_atm)
    ]
    for level in range(n_atm):
        if kinds[level] != kinds[0]:
            raise ValueError(f"level {level} variables {kinds[level]} differ from level 0 {kinds[0]}")
        own[0][level] += [n_in + c * n_atm + level for c in range(n_coordinates)]
    rows = []
    for level in range(n_atm + 1):
        row = []
        for parity in range(2):
            width = max(len(o) for o in own[parity])
            row += own[parity][level] + [zero] * (width - len(own[parity][level])) + broadcast[parity]
        rows.append(row)
    level_even = max(len(o) for o in own[0]) + len(broadcast[0])
    return th.tensor(rows, dtype=th.long), level_even


def level_output_mask(
    names: Sequence[str],
    n_atmosphere_levels: int,
    level_variable_prefixes: Sequence[str] = LEVEL_VARIABLE_PREFIXES,
    slab_output_variables: Sequence[str] = ("surface_temperature",),
) -> th.Tensor:
    """``mask[l, o] = 1`` when level ``l`` contributes to output channel ``o``."""
    n_atm = int(n_atmosphere_levels)
    mask = th.zeros(n_atm + 1, len(names))
    for o, name in enumerate(names):
        hit = _level_of(name, level_variable_prefixes)
        if hit is not None:
            if hit[1] >= n_atm:
                raise ValueError(f"{name!r} is above the {n_atm} atmosphere levels")
            mask[hit[1], o] = 1
        elif name in slab_output_variables:
            mask[n_atm, o] = 1
        else:
            mask[:, o] = 1
    return mask


class LevelUntiedConv1x1(nn.Module):
    """Linear map with its own weights on every level, pointwise in the horizontal.

    Input ``[L * N, C_in, H, W]`` with the level outermost in the batch.

    ``taps=1``: level ``l`` reads level ``l`` (embedding, output head).
    ``taps=3``: level ``l`` reads levels ``l - 1``, ``l`` and ``l + 1``, each with
    its own matrix. The top level has no level above and the last level none
    below; those matrices are masked out rather than fed a padding value.

    Weights are same-parity (even -> even, odd -> odd) and the bias acts on the
    even bank only, both enforced by a mask in the forward so the constraint
    holds whatever the optimizer writes into the masked entries. ``out_mask``
    (``[L, C_out]``) additionally removes single outputs of single levels.

    The weight is one 4-D ``[L * C_out, taps * C_in, 1, 1]`` tensor and the bias
    is 1-D, so optimizers that split parameters by dimension treat the weight as
    a matrix (one row per output of each level) and the bias as a bias.

    ``residual`` adds the input to the result; ``sum_levels`` sums the result
    over levels and returns ``[N, C_out, H, W]``.
    """

    def __init__(
        self,
        n_levels: int,
        in_channels: int,
        out_channels: int,
        in_even: int,
        out_even: int,
        taps: int = 1,
        zero_init: bool = False,
        residual: bool = False,
        sum_levels: bool = False,
        out_mask: th.Tensor | None = None,
    ):
        super().__init__()
        if taps not in (1, 3):
            raise ValueError(f"taps must be 1 or 3, got {taps}")
        if residual and in_channels != out_channels:
            raise ValueError("residual needs in_channels == out_channels")
        self.n_levels = int(n_levels)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.taps = taps
        self.residual = residual
        self.sum_levels = sum_levels
        L, cin, cout = self.n_levels, self.in_channels, self.out_channels

        mask = th.zeros(L, cout, taps, cin)
        mask[:, :out_even, :, :in_even] = 1
        mask[:, out_even:, :, in_even:] = 1
        if taps == 3:
            mask[0, :, 0] = 0
            mask[-1, :, 2] = 0
        bias_mask = th.zeros(L, cout)
        bias_mask[:, :out_even] = 1
        if out_mask is not None:
            out_mask = th.as_tensor(out_mask, dtype=th.float32)
            mask = mask * out_mask[:, :, None, None]
            bias_mask = bias_mask * out_mask
        self.register_buffer("weight_mask", mask.reshape(L * cout, taps * cin, 1, 1), persistent=False)
        self.register_buffer("bias_mask", bias_mask.reshape(L * cout), persistent=False)

        self.weight = nn.Parameter(th.zeros(L * cout, taps * cin, 1, 1))
        self.bias = nn.Parameter(th.zeros(L * cout))
        if not zero_init:
            # Same initialisation as nn.Conv2d(taps * cin, cout, 1) on every level.
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            bound = 1 / math.sqrt(taps * cin)
            nn.init.uniform_(self.bias, -bound, bound)
            with th.no_grad():
                self.weight.mul_(self.weight_mask)
                self.bias.mul_(self.bias_mask)

    def forward(self, x: th.Tensor) -> th.Tensor:
        L = self.n_levels
        n, c, h, w = x.shape
        if n % L:
            raise ValueError(f"batch {n} is not a multiple of the {L} levels")
        weight = (self.weight * self.weight_mask).view(L, self.out_channels, self.taps * c)
        bias = (self.bias * self.bias_mask).view(L, 1, self.out_channels)
        # Channels last, one row per (sample, face, pixel) of a level: [L, M, C].
        xr = x.permute(0, 2, 3, 1).reshape(L, -1, c)
        if self.taps == 3:
            zero = xr.new_zeros(1, xr.shape[1], c)
            xin = th.cat([th.cat([zero, xr[:-1]]), xr, th.cat([xr[1:], zero])], dim=-1)
        else:
            xin = xr
        y = th.baddbmm(bias, xin, weight.transpose(1, 2))
        if self.sum_levels:
            return y.sum(0).view(n // L, h, w, self.out_channels).permute(0, 3, 1, 2)
        y = y.view(n, h, w, self.out_channels).permute(0, 3, 1, 2)
        return x + y if self.residual else y


class ReflectionSteerableLevelCoupledConvNeXtBlock(ReflectionSteerableMulti_SymmetricConvNeXtBlock):
    """Shared horizontal ConvNeXt stack plus the per-level terms of the 3D UNet.

    * Before every sub-block, a learned per-level offset is added to the even
      bank, so the shared horizontal convolutions know which level they act on.
    * After the last sub-block, one residual three-tap ``LevelUntiedConv1x1``
      exchanges information between vertically adjacent levels.

    Both start at zero, so a freshly built block equals the 2D block applied to
    each level separately.
    """

    def __init__(
        self,
        n_levels: int,
        in_channels: int = 3,
        out_channels: int = 1,
        n_layers: int = 1,
        odd_fraction: float = 0.25,
        in_even: int | None = None,
        out_even: int | None = None,
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            n_layers=n_layers,
            odd_fraction=odd_fraction,
            in_even=in_even,
            out_even=out_even,
            **kwargs,
        )
        self.n_levels = int(n_levels)
        if in_even is None:
            in_even = bank_sizes(in_channels, odd_fraction)[0]
        if out_even is None:
            out_even = bank_sizes(out_channels, odd_fraction)[0]
        self.offset_even = [in_even] + [out_even] * (n_layers - 1)
        # 1-D so that optimizers treat the offsets as biases.
        self.level_offsets = nn.ParameterList(nn.Parameter(th.zeros(self.n_levels * e)) for e in self.offset_even)
        self.vertical = LevelUntiedConv1x1(
            self.n_levels, out_channels, out_channels, out_even, out_even, taps=3, zero_init=True, residual=True
        )

    def _add_level_offset(self, x: th.Tensor, i: int) -> th.Tensor:
        n_even = self.offset_even[i]
        offset = self.level_offsets[i].view(self.n_levels, n_even)
        offset = nn.functional.pad(offset, (0, x.shape[1] - n_even))  # zero on the odd bank
        offset = offset.repeat_interleave(x.shape[0] // self.n_levels, dim=0)
        return x + offset.view(x.shape[0], x.shape[1], 1, 1).to(x.dtype)

    def forward(self, x, conditions_cln=None, sin_lat_gate=None):
        for i, block in enumerate(self.blocks):
            x = block(self._add_level_offset(x, i), conditions_cln=conditions_cln, sin_lat_gate=sin_lat_gate)
        return self.vertical(x)


class ReflectionSteerableLevelHead(nn.Module):
    """Output layer of the 3D decoder: per-level linear read-out, summed over levels.

    ``level_mask[l][o]`` says whether level ``l`` contributes to output ``o``, so
    a level variable comes from its own level and a column quantity (surface
    pressure, fluxes) is the sum of one read-out per level.
    """

    reflection_steerable = True

    def __init__(
        self,
        n_levels: int,
        level_mask,
        in_channels: int = 3,
        out_channels: int = 1,
        odd_fraction: float = 0.25,
        in_even: int | None = None,
        out_even: int | None = None,
        **kwargs,  # geometry arguments of the 2D output blocks; a pointwise read-out needs none
    ):
        super().__init__()
        if isinstance(level_mask, ListConfig):
            level_mask = OmegaConf.to_container(level_mask)
        level_mask = th.as_tensor(level_mask, dtype=th.float32)
        if tuple(level_mask.shape) != (n_levels, out_channels):
            raise ValueError(f"level_mask shape {tuple(level_mask.shape)} != {(n_levels, out_channels)}")
        if in_even is None:
            in_even = bank_sizes(in_channels, odd_fraction)[0]
        if out_even is None:
            out_even = bank_sizes(out_channels, odd_fraction)[0]
        self.proj = LevelUntiedConv1x1(
            n_levels, in_channels, out_channels, in_even, out_even, sum_levels=True, out_mask=level_mask
        )

    def forward(self, x, sin_lat_gate=None):
        return self.proj(x)


class HybridLevelCoordinates(nn.Module):
    """Exact vertical coordinates of every atmosphere layer, from the model state.

    Layer pressure follows surface pressure (``p = a + b * ps`` at the layer
    interfaces), so the same layer index is near 950 hPa over ocean and near
    580 hPa over high terrain. Geopotential height is the hydrostatic integral of
    virtual temperature from the surface up, which is how the temperature of the
    whole column below acts on a layer. Both are computed in the form of Simmons
    and Burridge (1981): with ``alpha = 1 - p_top / dp * ln(p_bottom / p_top)``,
    the layer sits at ``ln p = ln p_bottom - alpha`` and at
    ``phi = phi_bottom + alpha * R_d * T_v``.

    Returns ``[N, 2 * n_layers, H, W]``: log-pressure minus its value at
    ``reference_surface_pressure`` (so it is zero wherever layers are pure
    pressure layers), then standardised geopotential height. Only temperature,
    moisture, surface pressure and orography enter; no learned weights.
    """

    def __init__(
        self,
        names: Sequence[str],
        scaling,
        ak: Sequence[float],
        bk: Sequence[float],
        height_mean: Sequence[float],
        height_std: Sequence[float],
        surface_pressure: str = "PRESsfc",
        surface_height: str = "HGTsfc",
        temperature_prefix: str = "air_temperature_",
        water_prefix: str = "specific_total_water_",
        reference_surface_pressure: float = 1.0e5,
    ):
        super().__init__()
        n = len(ak) - 1
        if len(bk) != n + 1 or len(height_mean) != n or len(height_std) != n:
            raise ValueError("ak/bk need n_layers + 1 entries and height_mean/height_std n_layers")
        names = list(names)
        order = (
            [surface_pressure, surface_height]
            + [f"{temperature_prefix}{k}" for k in range(n)]
            + [f"{water_prefix}{k}" for k in range(n)]
        )
        for name in order:
            if name not in names:
                raise ValueError(f"coordinates need input channel {name!r}")
            if name not in scaling:
                raise ValueError(f"scaling is missing {name!r}")
        self.n_layers = n

        def buf(name, values):
            self.register_buffer(name, th.as_tensor(values, dtype=th.float32), persistent=False)

        self.register_buffer("index", th.tensor([names.index(v) for v in order]), persistent=False)
        buf("mean", [float(scaling[v]["mean"]) for v in order])
        buf("std", [float(scaling[v]["std"]) for v in order])
        buf("ak", list(ak))
        buf("bk", list(bk))
        buf("height_mean", list(height_mean))
        buf("height_std", list(height_std))
        # Interface pressures stop increasing downward when surface pressure falls below
        # max (a_k - a_k+1) / (b_k+1 - b_k) (about 300 hPa for the ERA5 8-layer grid, far below
        # any real surface). The coordinates use a floored surface pressure so that an unphysical
        # state early in training gives finite values instead of a zero or negative layer mass.
        da, db = -self.ak.diff(), self.bk.diff()
        crossing = (da / db)[db > 0]
        buf("ps_floor", 1.25 * crossing.clamp(min=0).max() if crossing.numel() else 0.0)
        reference = th.full((1, 1, 1, 1), float(reference_surface_pressure))
        buf("log_pressure_reference", self._log_pressure_and_alpha(reference)[0])

    def _log_pressure_and_alpha(self, ps: th.Tensor):
        """Layer log-pressure, alpha and interface log-pressure thickness, ``[N, n, H, W]``."""
        ps = ps.clamp(min=self.ps_floor)
        p_half = self.ak.view(1, -1, 1, 1) + self.bk.view(1, -1, 1, 1) * ps
        p_top, p_bottom = p_half[:, :-1], p_half[:, 1:]
        # log1p of the mass ratio, not a difference of logs: alpha multiplies it by p_top / dp
        # (about 7 in the lowest layers), which would amplify float32 round-off to centimetres.
        dlog = th.log1p((p_bottom - p_top) / p_top)
        alpha = 1.0 - p_top / (p_bottom - p_top) * dlog
        return th.log(p_bottom) - alpha, alpha, dlog

    def physical(self, x: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """Layer log-pressure (ln Pa) and geopotential height (m) from the normalised input."""
        n = self.n_layers
        with th.autocast(device_type=x.device.type, enabled=False):
            fields = x.index_select(1, self.index).float() * self.std.view(1, -1, 1, 1) + self.mean.view(1, -1, 1, 1)
            ps, hs = fields[:, 0:1], fields[:, 1:2]
            temperature, water = fields[:, 2 : 2 + n], fields[:, 2 + n :]
            log_pressure, alpha, dlog = self._log_pressure_and_alpha(ps)
            rtv = RDGAS * temperature * (1.0 + (RVGAS / RDGAS - 1.0) * water)
            thickness = rtv * dlog
            # Geopotential of each layer's lower interface: the layers below it, summed.
            below = thickness.flip(1).cumsum(1).flip(1) - thickness
            height = hs + (below + alpha * rtv) / GRAVITY
        return log_pressure, height

    def forward(self, x: th.Tensor) -> th.Tensor:
        log_pressure, height = self.physical(x)
        height = (height - self.height_mean.view(1, -1, 1, 1)) / self.height_std.view(1, -1, 1, 1)
        return th.cat([log_pressure - self.log_pressure_reference, height], dim=1).to(x.dtype)


def _tile_levels(value, n_levels: int):
    """Repeat per-sample side inputs (CLN conditions, sin_lat gates) for every level."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_tile_levels(v, n_levels) for v in value]
    return value.repeat(n_levels, *([1] * (value.ndim - 1)))


class UNetEncoder3D(UNetEncoder):
    """``UNetEncoder`` over ``n_atmosphere_levels + 1`` levels folded into the batch.

    Takes the same flat ``[B * 12, C, H, W]`` input as the 2D encoder, sorts its
    channels into levels by name (module docstring), adds the layer coordinates
    (``HybridLevelCoordinates``, optional) and embeds every level to
    ``n_channels[0]`` channels with its own weights. ``conv_block`` gets
    ``n_levels`` so ``ReflectionSteerableLevelCoupledConvNeXtBlock`` can be used.
    """

    takes_channel_names = True

    def __init__(
        self,
        conv_block: DictConfig,
        down_sampling_block: DictConfig,
        input_channels: int = 3,
        n_channels: Sequence = (16, 32, 64),
        enable_nhwc: bool = False,
        structural_input_even: int | None = None,
        odd_fraction: float = 0.25,
        spatial_noise_dim: int | None = None,
        input_channel_names: Sequence[str] | None = None,
        n_atmosphere_levels: int = 8,
        level_variable_prefixes: Sequence[str] = LEVEL_VARIABLE_PREFIXES,
        broadcast_variables: Sequence[str] = ("sin_lat",),
        coordinates: DictConfig | None = None,
        **kwargs,
    ):
        if structural_input_even is None or input_channel_names is None:
            raise ValueError("UNetEncoder3D needs reflection_equivariance_mode='structural' and named channels")
        if spatial_noise_dim is not None:
            raise NotImplementedError("UNetEncoder3D does not support spatial noise injection")
        if len(input_channel_names) != input_channels:
            raise ValueError(f"{len(input_channel_names)} channel names for {input_channels} input channels")
        n_levels = int(n_atmosphere_levels) + 1
        embed_even = bank_sizes(n_channels[0], odd_fraction)[0]
        super().__init__(
            conv_block=_with_keys(conv_block, n_levels=n_levels),
            down_sampling_block=down_sampling_block,
            input_channels=n_channels[0],
            n_channels=n_channels,
            enable_nhwc=enable_nhwc,
            structural_input_even=embed_even,
            odd_fraction=odd_fraction,
            **kwargs,
        )
        self.n_levels = n_levels
        self.enable_nhwc = enable_nhwc
        names = [str(v) for v in input_channel_names]
        if coordinates is not None:
            self.coordinates = HybridLevelCoordinates(names=names, **{str(k): v for k, v in coordinates.items()})
            if self.coordinates.n_layers != n_atmosphere_levels:
                raise ValueError("coordinates ak/bk do not match n_atmosphere_levels")
        else:
            self.coordinates = None
        index, level_even = level_input_layout(
            names,
            int(structural_input_even),
            n_atmosphere_levels,
            tuple(level_variable_prefixes),
            tuple(broadcast_variables),
            n_coordinates=0 if coordinates is None else 2,
        )
        self.register_buffer("level_index", index.flatten(), persistent=False)
        self.embedding = LevelUntiedConv1x1(n_levels, index.shape[1], n_channels[0], level_even, embed_even)

    def level_inputs(self, inputs: th.Tensor) -> th.Tensor:
        """``[N, C, H, W]`` flat input -> ``[L * N, C_level, H, W]`` per-level input."""
        n, _, h, w = inputs.shape
        parts = [inputs]
        if self.coordinates is not None:
            parts.append(self.coordinates(inputs))
        parts.append(inputs.new_zeros(n, 1, h, w))
        x = th.cat(parts, dim=1).index_select(1, self.level_index)
        x = x.view(n, self.n_levels, -1, h, w).transpose(0, 1).reshape(self.n_levels * n, -1, h, w)
        return x.contiguous(memory_format=th.channels_last) if self.enable_nhwc else x

    def forward(self, inputs, conditions_cln=None, sin_lat_gate=None, spatial_noise=None):
        if spatial_noise is not None:
            raise NotImplementedError("UNetEncoder3D does not support spatial noise injection")
        return super().forward(
            self.embedding(self.level_inputs(inputs)),
            conditions_cln=_tile_levels(conditions_cln, self.n_levels),
            sin_lat_gate=_tile_levels(sin_lat_gate, self.n_levels),
        )


class UNetDecoder3D(UNetDecoder):
    """``UNetDecoder`` over the levels of ``UNetEncoder3D``.

    The ConvGRU keeps one hidden state per voxel. ``output_layer`` must be
    ``ReflectionSteerableLevelHead``; it gets ``n_levels`` and the level mask
    built from the output channel names, and returns the flat
    ``[B * 12, output_channels, H, W]`` output of the 2D decoder.
    """

    takes_channel_names = True

    def __init__(
        self,
        conv_block: DictConfig,
        up_sampling_block: DictConfig,
        output_layer: DictConfig,
        output_channels: int = 1,
        structural_output_even: int | None = None,
        output_channel_names: Sequence[str] | None = None,
        n_atmosphere_levels: int = 8,
        level_variable_prefixes: Sequence[str] = LEVEL_VARIABLE_PREFIXES,
        slab_output_variables: Sequence[str] = ("surface_temperature",),
        **kwargs,
    ):
        if structural_output_even is None or output_channel_names is None:
            raise ValueError("UNetDecoder3D needs reflection_equivariance_mode='structural' and named channels")
        if len(output_channel_names) != output_channels:
            raise ValueError(f"{len(output_channel_names)} channel names for {output_channels} output channels")
        n_levels = int(n_atmosphere_levels) + 1
        mask = level_output_mask(
            [str(v) for v in output_channel_names],
            n_atmosphere_levels,
            tuple(level_variable_prefixes),
            tuple(slab_output_variables),
        )
        super().__init__(
            conv_block=_with_keys(conv_block, n_levels=n_levels),
            up_sampling_block=up_sampling_block,
            output_layer=_with_keys(output_layer, n_levels=n_levels, level_mask=mask.tolist()),
            output_channels=output_channels,
            structural_output_even=structural_output_even,
            **kwargs,
        )
        self.n_levels = n_levels

    def _level_with_state(self, layer, x, skip_connection, conditions_cln, sin_lat_gate, hidden):
        """One decoder level including its ConvGRU, as a pure function of the hidden state.

        Checkpointing recomputes this in the backward pass, and a compiled model keeps a
        checkpointed region compiled only when it has no side effects, so nothing here reads or
        writes module state: the caller passes the state in and stores the returned one.
        """
        x = self._forward_layer_pass(layer, x, skip_connection, conditions_cln, sin_lat_gate)
        if hidden.shape != x.shape:  # the placeholder a reset leaves
            hidden = th.zeros_like(x)
        hidden = layer["recurrent"].step(x, hidden)
        return x + hidden, hidden

    def forward(self, inputs, conditions_cln=None, sin_lat_gate=None):
        """As ``UNetDecoder.forward``, with the ConvGRU inside the checkpointed region of its level.

        With one hidden state per voxel the GRU's intermediates are a large share of what the
        backward pass keeps, so a checkpointed level recomputes them too.
        """
        conditions_cln = _tile_levels(conditions_cln, self.n_levels)
        sin_lat_gate = _tile_levels(sin_lat_gate, self.n_levels)
        x = inputs[-1]
        gate = None
        for n, layer in enumerate(self.decoder):
            skip_connection = inputs[-1 - n] if layer["upsamp"] is not None else None
            if sin_lat_gate is not None:
                gate = sin_lat_gate[n] if isinstance(sin_lat_gate, (list, tuple)) else sin_lat_gate
            gru = layer["recurrent"]
            if self.per_level_checkpointing[n] and gru is not None and th.is_grad_enabled():
                x, gru.h = checkpoint(
                    self._level_with_state,
                    layer,
                    x,
                    skip_connection,
                    conditions_cln,
                    gate,
                    gru.h,
                    use_reentrant=False,
                    preserve_rng_state=self.preserve_rng_state,
                )
                continue
            if self.per_level_checkpointing[n]:
                x = checkpoint(
                    self._forward_layer_pass,
                    layer,
                    x,
                    skip_connection,
                    conditions_cln,
                    gate,
                    use_reentrant=False,
                    preserve_rng_state=self.preserve_rng_state,
                )
            else:
                x = self._forward_layer_pass(layer, x, skip_connection, conditions_cln, gate)
            if gru is not None:
                x = gru(x, sin_lat_gate=gate)
        return self.output_layer(x, sin_lat_gate=gate)
