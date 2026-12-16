# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from dataclasses import dataclass
from typing import Sequence

import torch as th
from hydra.utils import instantiate
from omegaconf import DictConfig

from physicsnemo.models.dlwp_healpix_layers import (
    HEALPixFoldFaces,
    HEALPixUnfoldFaces,
    warn_deprecated_enable_healpixpad,
)
from physicsnemo.models.dlwp_healpix_layers.coupled_partial_conv import (
    build_coupled_partial_conv_stem,
)
from physicsnemo.models.dlwp_healpix_layers.reflection_ops import (
    apply_channel_order,
    resolve_reflection_equivariance_mode,
)
from physicsnemo.models.meta import ModelMetaData
from physicsnemo.models.module import Module

logger = logging.getLogger(__name__)


@dataclass
class MetaData(ModelMetaData):
    """Metadata for the DLWP HEALPix UNet Model"""

    name: str = "DLWP_HEALPixUNet"
    # Optimization
    jit: bool = False
    cuda_graphs: bool = True
    amp_cpu: bool = True
    amp_gpu: bool = True
    # Inference
    onnx: bool = False
    # Physics informed
    var_dim: int = 1
    func_torch: bool = False
    auto_grad: bool = False


class HEALPixUNet(Module):
    """Deep Learning Weather Prediction (DLWP) UNet on the HEALPix mesh."""

    def __init__(
        self,
        encoder: DictConfig,
        decoder: DictConfig,
        input_channels: int,
        output_channels: int,
        n_constants: int,
        decoder_input_channels: int,
        input_time_dim: int,
        output_time_dim: int,
        step_output_frames: int | None = None,
        presteps: int = 0,
        enable_nhwc: bool = False,
        couplings: list = [],
        residual_prediction: bool = False,
        fp32_residual_state: bool = False,
        couplings_time_first: bool = True,
        input_noise: DictConfig | None = None,
        window_noise: DictConfig | None = None,
        constraints: list[DictConfig] = None,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: Sequence[int] = (64, 32, 16),
        enforce_reflectional_equivariance: bool = False,
        reflection_equivariance_mode: str | None = None,
        odd_prognostic_variables: Sequence[str] = None,
        odd_diagnostic_variables: Sequence[str] = None,
        odd_constants: Sequence[str] = None,
        odd_coupled_variables: Sequence[str] = None,
        odd_fraction: float = 0.25,
        channels: Sequence[str] = None,
        output_channel_names: Sequence[str] = None,
        constants: Sequence[str] = None,
        scaling: dict[str, dict[str, float]] = None,
        enable_healpixpad: bool | None = None,
        coupled_partial_conv: dict | DictConfig | None = None,
    ):
        """
        Parameters
        ----------
        encoder: DictConfig
            dictionary of instantiable parameters for the U-net encoder
        decoder: DictConfig
            dictionary of instantiable parameters for the U-net decoder
        input_channels: int
            number of input channels expected in the input array schema. Note this should be the
            number of input variables in the data, NOT including data reshaping for the encoder part.
        output_channels: int
            number of output channels expected in the output array schema, or output variables
        n_constants: int
            number of optional constants expected in the input arrays. If this is zero, no constants
            should be provided as inputs to `forward`.
        decoder_input_channels: int
            number of optional prescribed variables expected in the decoder input array
            for both inputs and outputs. If this is zero, no decoder inputs should be provided as inputs to `forward`.
        input_time_dim: int
            number of time steps in the input array
        output_time_dim: int
            number of time steps in the output array
        step_output_frames: int, optional
            Frames one model step emits, independent of ``input_time_dim`` (the frames one step
            reads). Each step after the first reads the last ``input_time_dim`` frames of the
            previous input window followed by the previous step's output, so any pairing runs as a
            sliding window: ``input_time_dim=2, step_output_frames=1`` maps (t-1, t0) to t+1, then
            (t0, t+1) to t+2. ``output_time_dim`` must be a multiple of it. ``None`` (default) keeps
            block stepping: ``input_time_dim`` frames out per step, or one frame for a diagnostic
            model (``output_time_dim == 1 < input_time_dim``).
        presteps: int, optional
            number of model steps to initialize recurrent states. default: 0
        enable_nhwc: bool, optional
            If True, use channels-last (NHWC) memory format for folded face
            tensors and HEALPix conv/padding layers. Logical shape stays
            ``[N, C, H, W]``. default: False
        couplings: list, optional
            sequence of dictionaries that describe coupling mechanisms
        residual_prediction: bool, optional
            If the model should predict the residual between the input and the output. Default: False
        fp32_residual_state: bool, optional
            Form the residual sum and the diagnostics in at least fp32 instead of the autocast
            dtype, as in ``HEALPixRecUNet``: under bf16 autocast an in-place residual add rounds
            the carried state to bf16 every step, which drops small increments and makes long
            rollouts drift. The convolutions stay in the autocast dtype. Default: False.
        couplings_time_first: bool, optional
            Whether coupled data is in [T, B, C, F, H, W] rather than [B, F, T, C, H, W] format
        input_noise: DictConfig, optional
            Hydra instantiable noise layer (e.g. ``SpectralInputNoise``) that perturbs the prognostic
            state fed to each model step, in training mode only: the initial state once and every
            fed-back prediction with a fresh draw. Targets and returned predictions stay clean.
            Default None adds no noise.
        window_noise: DictConfig, optional
            Hydra instantiable layer (``WindowErrorSwap`` or ``WindowSpectralNoise``) that perturbs the
            state fed to steps >= 1 with the previous step's error against the truth of the same
            training window, which the trainer binds through ``bind_train_targets``. In training mode
            it replaces ``input_noise`` at those steps. Default None.
        constraints: list[DictConfig], optional
            List of hydra instantiable DictConfigs specifying constraints 
            (e.g., nonnegativity) to be applied to the model outputs
        hpx_padding_mode: str, optional
            Padding strategy: ``earth2grid``, ``karlbauer``, or ``isolatitude``.
            ``None`` (omitted) defaults to ``earth2grid`` unless deprecated ``enable_healpixpad``
            is set without an explicit ``hpx_padding_mode``.
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside : Sequence[int], optional
            Face height/width per UNet level (shallowest to deepest).
            Length must match the encoder ``n_channels`` list length.
            Default ``(64, 32, 16)``.
        enable_healpixpad: bool, optional
            Deprecated. When ``hpx_padding_mode`` is omitted, ``False`` maps to ``karlbauer``
            and ``True`` to ``earth2grid`` (legacy configs). Prefer ``hpx_padding_mode``.
        reflection_equivariance_mode: str, optional
            Hard Z2 equatorial reflection equivariance, with the same meaning as in
            ``HEALPixRecUNet``: ``off`` (default when omitted), ``structural``
            (ReflectionSteerable layers, one forward per step) or ``averaged``
            (twin-forward average of the outputs). ``enforce_reflectional_equivariance=True``
            selects ``averaged`` when the mode is omitted.
        enforce_reflectional_equivariance: bool, optional
            Legacy flag; ``True`` maps to ``averaged`` when the mode is omitted/``off``.
        odd_fraction: float, optional
            Fraction of latent channels typed odd under reflection (structural mode only).
        odd_coupled_variables: sequence of str, optional
            Coupled variable names that flip sign under equatorial reflection; wired
            into the partial-conv stem as odd channels (even kernel, zero bias).
        odd_diagnostic_variables: sequence of str, optional
            Output-only (diagnostic) channel names that flip sign under equatorial
            reflection. Diagnostics remain absolute predictions (no residual); only
            their parity typing for ``hpx_reflect`` changes. Requires
            ``output_channel_names``.
        output_channel_names: sequence of str, optional
            Names of decoder output channels in tensor order. Defaults to ``channels``
            when omitted. Required when ``odd_diagnostic_variables`` is non-empty.
        coupled_partial_conv: dict or DictConfig, optional
            Opt-in partial-convolution stem for coupled inputs. ``None`` (default)
            leaves coupled fields unchanged. Configure ``masks`` plus an optional
            Hydra-instantiable ``stem`` (default ``CoupledPartialConvStem``). See
            ``physicsnemo.models.dlwp_healpix_layers.coupled_partial_conv``.
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)

        if len(couplings) > 0:
            if n_constants == 0:
                raise NotImplementedError(
                    "support for coupled models with no constant fields is not available at this time."
                )
            if decoder_input_channels == 0:
                raise NotImplementedError(
                    "support for coupled models with no decoder inputs (TOA insolation) is not available at this time."
                )

        # add coupled fields to input channels for model initialization
        self.coupled_channels = self._compute_coupled_channels(couplings)
        self.couplings = couplings
        self.train_couplers = None
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.n_constants = n_constants
        self.decoder_input_channels = decoder_input_channels
        self.input_time_dim = input_time_dim
        self.output_time_dim = output_time_dim
        if step_output_frames is None:
            # Block stepping: each step emits as many frames as it reads (one for a diagnostic model).
            self.is_diagnostic = self.output_time_dim == 1 and self.input_time_dim > 1
            if not self.is_diagnostic and (self.output_time_dim % self.input_time_dim != 0):
                raise ValueError(
                    f"'output_time_dim' must be a multiple of 'input_time_dim' (got "
                    f"{self.output_time_dim} and {self.input_time_dim})"
                )
            self.step_output_frames = 1 if self.is_diagnostic else self.input_time_dim
        else:
            if step_output_frames < 1 or self.output_time_dim % step_output_frames != 0:
                raise ValueError(
                    f"'output_time_dim' must be a positive multiple of 'step_output_frames' (got "
                    f"{self.output_time_dim} and {step_output_frames})"
                )
            self.is_diagnostic = False
            self.step_output_frames = int(step_output_frames)
        if window_noise is not None and self.step_output_frames != self.input_time_dim:
            # Window noise compares the fed-back state with one truth frame per step.
            raise NotImplementedError("window_noise needs step_output_frames == input_time_dim")
        # Stored for callers that read it on either UNet class (input history length); the UNet itself
        # has no hidden state to warm up, so it does not use presteps.
        self.presteps = presteps
        self.channel_dim = 2  # Now 2 with [B, F, C*T, H, W]. Was 1 in old data format with [B, T*C, F, H, W]
        self.enable_nhwc = enable_nhwc
        self.residual_prediction = residual_prediction
        self.fp32_residual_state = fp32_residual_state
        self.couplings_time_first = couplings_time_first
        self.hpx_padding_mode = hpx_padding_mode
        self.compile_padding = compile_padding
        self.nside = nside
        self.enforce_reflectional_equivariance = enforce_reflectional_equivariance
        self.odd_prognostic_variables = odd_prognostic_variables
        self.odd_diagnostic_variables = odd_diagnostic_variables
        self.odd_constants = odd_constants
        self.odd_coupled_variables = odd_coupled_variables
        self.odd_fraction = odd_fraction
        self.channels = channels
        self.output_channel_names = output_channel_names
        self.constants = constants
        self.scaling = scaling

        self.reflection_equivariance_mode = resolve_reflection_equivariance_mode(
            reflection_equivariance_mode, enforce_reflectional_equivariance
        )
        # The twin-forward code below keys off the legacy flag.
        self.enforce_reflectional_equivariance = self.reflection_equivariance_mode == "averaged"

        if len(encoder["n_channels"]) != len(decoder["n_channels"]):
            raise ValueError(
                "encoder and decoder must have the same number of UNet levels; "
                f"got {len(encoder['n_channels'])} for encoder and {len(decoder['n_channels'])} for decoder"
            )
        if len(self.nside) != len(encoder["n_channels"]):
            raise ValueError(
                f"nside must have same length as n_channels; got {len(self.nside)} "
                f"for nside and {len(encoder['n_channels'])} for n_channels"
            )

        # Setting variables which are used for enforcing reflectional equivariance
        self.register_buffer("refl_face_order", th.tensor([8,9,10,11,4,5,6,7,0,1,2,3], dtype=th.long), persistent=False)

        if self.enforce_reflectional_equivariance:
            if self.channels is None:
                raise ValueError("channels must be provided when reflection equivariance is enabled")

            odd_prog = list(self.odd_prognostic_variables or [])
            odd_diag = list(self.odd_diagnostic_variables or [])
            out_names = list(
                self.output_channel_names if self.output_channel_names is not None else self.channels
            )
            if odd_diag:
                if self.output_channel_names is None:
                    raise ValueError(
                        "output_channel_names must be provided when odd_diagnostic_variables is non-empty"
                    )
                channel_set = set(self.channels)
                for v in odd_diag:
                    if v in channel_set:
                        raise ValueError(
                            f"Odd diagnostic variable {v!r} is also an input/prognostic channel; "
                            f"list it under odd_prognostic_variables instead"
                        )
                    if v not in out_names:
                        raise ValueError(
                            f"Odd diagnostic variable {v!r} not found in output_channel_names {out_names}"
                        )

            # Decoder outputs are step_output_frames * output_channels; expand odd indices over time.
            t_out = self.step_output_frames
            per = self.output_channels
            odd_out = []
            for t in range(t_out):
                for v in odd_prog + odd_diag:
                    if v not in out_names:
                        continue
                    local = out_names.index(v)
                    if local < per:
                        odd_out.append(t * per + local)
            odd_out_var_idx = th.tensor(odd_out, dtype=th.long) if odd_out else None
            self.register_buffer("odd_out_var_idx", odd_out_var_idx, persistent=False)

            odd_in_vars = []
            odd_in_var_idx = []
            if odd_prog:
                odd_in_vars += odd_prog
                odd_in_var_idx = [self.channels.index(v) for v in odd_prog]
            if self.odd_constants is not None:
                odd_in_vars += list(self.odd_constants)
                odd_const_idx = [
                    self.input_time_dim * (self.input_channels + self.decoder_input_channels) + self.constants.index(c)
                    for c in self.odd_constants
                ]
                odd_in_var_idx += odd_const_idx

            odd_in_var_idx = th.tensor(odd_in_var_idx, dtype=th.long) if len(odd_in_var_idx) > 0 else None
            self.register_buffer("odd_in_var_idx", odd_in_var_idx, persistent=False)

            from physicsnemo.models.dlwp_healpix_layers.reflection_ops import (
                is_nonzero_scalar_mean,
            )

            odd_mean_vars = list(odd_in_vars) + odd_diag
            if self.scaling is not None and odd_mean_vars:
                for var in odd_mean_vars:
                    if var in self.scaling and is_nonzero_scalar_mean(
                        self.scaling[var]["mean"]
                    ):
                        raise ValueError(
                            f"Reflectional equivariance can only be enforced if all odd variables have zero "
                            f"scalar mean (or a spatial clim mean with R(μ)=-μ). "
                            f"Odd variable {var} has mean {self.scaling[var]['mean']}"
                        )

            if len(odd_in_vars) == 0 and not odd_diag:
                logger.warning(
                    "Reflectional equivariance is enabled but no odd variables "
                    "were specified. The model will be reflectionally equivariant "
                    "only if all input variables are even scalars."
                )

        structural_kwargs_enc = {}
        structural_kwargs_dec = {}
        if self.reflection_equivariance_mode == "structural":
            # The structural channel layout (odd indices over time, constants and couplings, and
            # the even-first permutation) is the RecUNet's; both classes share one implementation.
            # It only reads attributes both models define.
            from physicsnemo.models.dlwp_healpix.HEALPixRecUNet import HEALPixRecUNet

            HEALPixRecUNet._setup_reflection_channel_indices(self)
            structural_kwargs_enc = dict(
                structural_input_even=int(self.structural_input_n_even), odd_fraction=self.odd_fraction
            )
            structural_kwargs_dec = dict(
                structural_output_even=int(self.structural_output_n_even), odd_fraction=self.odd_fraction
            )

        # Build the model layers
        self.fold = HEALPixFoldFaces(enable_nhwc=self.enable_nhwc)
        self.unfold = HEALPixUnfoldFaces(num_faces=12)
        self.encoder = instantiate(
            config=encoder,
            input_channels=self._compute_input_channels(),
            enable_nhwc=self.enable_nhwc,
            hpx_padding_mode=self.hpx_padding_mode,
            compile_padding=self.compile_padding,
            nside=self.nside,
            **structural_kwargs_enc,
        )
        self.decoder = instantiate(
            config=decoder,
            output_channels=self._compute_output_channels(),
            enable_nhwc=self.enable_nhwc,
            hpx_padding_mode=self.hpx_padding_mode,
            compile_padding=self.compile_padding,
            nside=self.nside,
            **structural_kwargs_dec,
        )

        self.coupled_partial_conv_stem = build_coupled_partial_conv_stem(
            coupled_partial_conv,
            couplings=self.couplings,
            hpx_padding_mode=self.hpx_padding_mode,
            nside=int(self.nside[0]) if self.nside is not None else None,
            compile_padding=self.compile_padding,
            enable_nhwc=self.enable_nhwc,
            odd_coupled_variables=self.odd_coupled_variables,
        )

        self._structural_needs_sin_lat_gate = False
        if self.reflection_equivariance_mode == "structural":
            from physicsnemo.models.dlwp_healpix_layers.reflection_ops import compute_sin_lat_faces

            # Only materialize sin_lat gates when some layer opts into cross-parity 1x1.
            self._structural_needs_sin_lat_gate = any(
                getattr(m, "needs_sin_lat", False)
                for m in list(self.encoder.modules()) + list(self.decoder.modules())
            )
            if self._structural_needs_sin_lat_gate:
                for ns in self.nside:
                    self.register_buffer(
                        f"sin_lat_nside_{ns}", compute_sin_lat_faces(int(ns)), persistent=False
                    )

        self.constraints = None
        self.set_constraints(constraints)

        self.input_noise = instantiate(input_noise) if input_noise is not None else None
        # Noise built from the previous step's error inside the same training window. It needs the
        # truth of the window, which the trainer binds with ``bind_train_targets`` (a static tensor,
        # so a captured graph sees every batch).
        self.window_noise = instantiate(window_noise) if window_noise is not None else None
        self._train_target = None

    def bind_train_targets(self, target: th.Tensor) -> None:
        """Training truth ``[B, F, T, C, H, W]`` (normalized), read by ``window_noise``; bind a static tensor for graph capture."""
        self._train_target = target

    def _fed_back_state(self, prev_out: th.Tensor, step: int, level) -> th.Tensor:
        """Prognostic input window ``prev_out`` fed to step ``step >= 1``, perturbed in training mode."""
        state = prev_out[:, :, :, : self.input_channels]
        if self.window_noise is not None and self.training and self._train_target is not None:
            truth = self._train_target[:, :, step - 1 : step, : self.input_channels]
            if state.shape[0] != truth.shape[0]:
                # Ensemble members are folded into the batch member-major (the trainer repeats each
                # input ``n_members`` times), while the bound truth keeps one copy per sample.
                truth = truth.repeat(state.shape[0] // truth.shape[0], 1, 1, 1, 1, 1)
            return self.window_noise(state, state - truth)
        return self._perturb_state(state, level)

    def _next_window(self, state: th.Tensor, prev_out: th.Tensor) -> th.Tensor:
        """Input window of the next step: the last ``input_time_dim`` frames of ``state`` then ``prev_out``.

        With ``step_output_frames >= input_time_dim`` this is the tail of the previous output alone,
        which for block stepping is the whole output, as a view.
        """
        prog = prev_out[:, :, :, : self.input_channels]
        if self.step_output_frames >= self.input_time_dim:
            return prog[:, :, prog.shape[2] - self.input_time_dim :]
        keep = state[:, :, self.step_output_frames :]
        return th.cat([keep.to(prog.dtype), prog], dim=2)

    def _perturb_state(self, state: th.Tensor, level=None) -> th.Tensor:
        """Apply ``input_noise`` to a prognostic state; identity when absent or not training."""
        if self.input_noise is None or not self.training:
            return state
        # ``level`` is only set for online noise; a noise layer without that argument is called as before.
        if level is None:
            return self.input_noise(state)
        return self.input_noise(state, level=level)

    def _sin_lat_gates_for_batch(self, batch_faces: int) -> list | None:
        """sin_lat folded tensors at each encoder nside, or ``None`` when no layer needs them."""
        if not self._structural_needs_sin_lat_gate:
            return None
        from physicsnemo.models.dlwp_healpix_layers.reflection_ops import expand_sin_lat_folded

        return [expand_sin_lat_folded(getattr(self, f"sin_lat_nside_{ns}"), batch_faces) for ns in self.nside]

    def reset(self, reset_mode: str = None):
        """No-op: the UNet carries no state between forwards. Lets callers treat it like ``HEALPixRecUNet``."""

    @property
    def integration_steps(self):
        """Number of integration steps"""
        # A property: the trainer changes ``output_time_dim`` for its training window.
        return max(self.output_time_dim // self.step_output_frames, 1)

    def _compute_input_channels(self) -> int:
        """Calculate total number of input channels in the model"""
        return (
            self.input_time_dim * (self.input_channels + self.decoder_input_channels)
            + self.n_constants
            + self.coupled_channels
        )

    def _compute_coupled_channels(self, couplings):

        c_channels = 0
        for c in couplings:
            c_channels += len(c["params"]["variables"]) * len(
                c["params"]["input_times"]
            )
        return c_channels

    def _compute_output_channels(self) -> int:
        """Compute the total number of output channels in the model"""
        return self.step_output_frames * self.output_channels

    def _di_slice(self, step: int) -> slice:
        """Decoder-input (insolation) frames read by ``step``: its ``input_time_dim`` input times.

        The decoder inputs hold the window's input times followed by its output times, one frame
        apart, so step ``k`` starts ``k * step_output_frames`` frames in.
        """
        start = step * self.step_output_frames
        return slice(start, start + self.input_time_dim)

    def _reshape_inputs(self, inputs: Sequence, step: int = 0) -> th.Tensor:
        """
        Returns a single tensor to pass into the model encoder/decoder. Squashes the time/channel dimension and
        concatenates in constants and decoder inputs.

        Parameters
        ----------
        inputs: Sequence
            list of expected input tensors (inputs, decoder_inputs, constants)
        step: int, optional
            step number in the sequence of integration_stepsi. default: 0

        Returns
        -------
        torch.Tensor: reshaped Tensor in expected shape for model encoder
        """

        if len(self.couplings) > 0:
            coupled = (
                inputs[3].permute(0, 2, 1, 3, 4)
                if self.couplings_time_first
                else inputs[3]
            )
            if self.coupled_partial_conv_stem is not None:
                coupled = self.coupled_partial_conv_stem(coupled)
            result = [
                inputs[0].flatten(
                    start_dim=self.channel_dim, end_dim=self.channel_dim + 1
                ),
                inputs[1][
                    :,
                    :,
                    self._di_slice(step),
                    ...,
                ].flatten(
                    start_dim=self.channel_dim, end_dim=self.channel_dim + 1
                ),  # DI
                inputs[2].expand(
                    *tuple([inputs[0].shape[0]] + len(inputs[2].shape) * [-1])
                ),  # constants
                coupled,
            ]
            res = th.cat(result, dim=self.channel_dim)

        else:
            if not (self.n_constants > 0 or self.decoder_input_channels > 0):
                res = inputs[0].flatten(
                    start_dim=self.channel_dim, end_dim=self.channel_dim + 1
                )
                return self.fold(res)
            if self.n_constants == 0:
                result = [
                    inputs[0].flatten(
                        start_dim=self.channel_dim, end_dim=self.channel_dim + 1
                    ),  # inputs
                    inputs[1][
                        :,
                        :,
                        self._di_slice(step),
                        ...,
                    ].flatten(
                        self.channel_dim, self.channel_dim + 1
                    ),  # DI
                ]
                res = th.cat(result, dim=self.channel_dim)

                # fold faces into batch dim
                res = self.fold(res)

                return res
            if self.decoder_input_channels == 0:
                result = [
                    inputs[0].flatten(
                        start_dim=self.channel_dim, end_dim=self.channel_dim + 1
                    ),  # inputs
                    inputs[1].expand(
                        *tuple([inputs[0].shape[0]] + len(inputs[1].shape) * [-1])
                    ),  # constants
                ]
                res = th.cat(result, dim=self.channel_dim)

                # fold faces into batch dim
                res = self.fold(res)

                return res

            result = [
                inputs[0].flatten(
                    start_dim=self.channel_dim, end_dim=self.channel_dim + 1
                ),  # inputs
                inputs[1][
                    :,
                    :,
                    self._di_slice(step),
                    ...,
                ].flatten(
                    self.channel_dim, self.channel_dim + 1
                ),  # DI
                inputs[2].expand(
                    *tuple([inputs[0].shape[0]] + len(inputs[2].shape) * [-1])
                ),  # constants
            ]
            res = th.cat(result, dim=self.channel_dim)

        # fold faces into batch dim
        res = self.fold(res)

        return res

    def _reshape_outputs(self, outputs: th.Tensor, time_dim: int | None = None) -> th.Tensor:
        """Returns a maultiple tensors to from the model decoder.
        Splits the time/channel dimensions.

        Parameters
        ----------
        inputs: Sequence
            list of expected input tensors (inputs, decoder_inputs, constants)
        time_dim: int, optional
            Frames folded into the channel axis; default ``step_output_frames``.

        Returns
        -------
        torch.Tensor: reshaped Tensor in expected shape for model outputs
        """

        # unfold:
        outputs = self.unfold(outputs)

        # extract shape and reshape
        shape = tuple(outputs.shape)
        res = th.reshape(
            outputs,
            shape=(
                shape[0],
                shape[1],
                self.step_output_frames if time_dim is None else time_dim,
                -1,
                *shape[3:],
            ),
        )

        if self.fp32_residual_state:
            # Both the decoder output and the residual input pass through here, so the residual add
            # runs in at least fp32. Promotion keeps an fp64 model in fp64.
            res = res.to(th.promote_types(res.dtype, th.float32))

        return res

    def set_constraints(self, constraints: list[DictConfig] = None):
        """
        Sets constraints (e.g., non-negative) to be applied to the model outputs.

        Parameters
        ----------
        constraints: list[DictConfig] or dict[str, DictConfig], optional
            Hydra configs for constraints, as a list in application order or a
            name-keyed mapping. Mapping keys are unused labels.
        """
        # Imported here so this edit stays inside set_constraints. A new
        # top-level import collides with other branches that add imports
        # at the same point in the module.
        from physicsnemo.models.dlwp_healpix_layers.healpix_constraints import (
            constraint_configs,
        )

        specs = constraint_configs(constraints)
        if specs is not None:
            self.constraints = [instantiate(spec) for spec in specs]

    def hpx_reflect(
        self,
        x,
        latent_tensor: bool = False,
        includes_constants: bool = False,
    ):
        '''
        Helper function to reflect a HPX tensor across its horizontal axis.
        Assumes x has shape [B*F,C,H,W]
        '''
        # Reflect each face individually
        x = th.rot90(th.flip(x, dims=[3]), dims=(-1,-2))

        # Unfold faces from batch dimension and reorder to swap N/S faces
        x = x.reshape(-1, 12, *x.shape[1:])
        x = th.index_select(x, dim=1, index=self.refl_face_order.to(x.device))

        # Refold faces into batch dimension
        x = x.reshape(x.shape[0]*x.shape[1], *x.shape[2:])

        # Flip sign of odd variables (e.g., v-velocity, f)
        if not latent_tensor:
            
            var_idx = self.odd_in_var_idx if includes_constants else self.odd_out_var_idx

            if var_idx is not None:
                v = th.index_select(x, dim=1, index=var_idx)
                v = -1 * v
                x.index_copy_(
                    1,
                    var_idx,
                    v.to(x.dtype)
                )

        return x

    def forward(self, inputs: Sequence, output_only_last=False, conditions_cln: Sequence=None, spatial_noise=None) -> th.Tensor:
        """
        Forward pass of the HEALPixUnet

        Parameters
        ----------
        inputs: Sequence
            Inputs to the model, of the form [prognostics|TISR|constants]
            [B, F, T, C, H, W] is the format for prognostics and TISR
            [F, C, H, W] is the format for constants
        output_only_last: bool, optional
            If only the last dimension of the outputs should be returned. default: False
        conditions_cln: Sequence, optional
            If the model is using conditional normalization, this is a sequence of tensors that will be used to condition the 
            normalization layers. The shape of the tensors should be [Cond*B, N], where N is the size of the conditions, Cond is the 
            number of conditions, and B is the batch size. It is expected that the inputs have a leading dimension of Cond*B (e.g., data
            for different ensmble members/conditions has been duplicated along this dimension). The sequence should have length equal to
            the model's `n_integration_steps` attribute.
        spatial_noise: Sequence, optional
            Per-step spatial noise for the encoder, one entry per integration step.
        Returns
        -------
        th.Tensor: Predicted outputs
        """
        outputs = []
        # One draw on the initial state; online noise draws its per-sample level once per window.
        level = None
        if self.input_noise is not None and self.training and getattr(self.input_noise, "online", None):
            level = self.input_noise.draw_level(inputs[0].shape[0], inputs[0].device)
        # Unperturbed input window of the current step; each step's noise is drawn on top of it.
        clean_state = inputs[0]
        inputs = [self._perturb_state(inputs[0], level)] + list(inputs[1:])
        for step in range(self.integration_steps):
            if step > 0:
                clean_state = self._next_window(clean_state, outputs[-1])
            if step == 0:
                if len(self.couplings) > 0:
                    input_tensor = self._reshape_inputs(
                        list(inputs[0:3]) + [inputs[3][step]], step
                    )
                else:
                    input_tensor = self._reshape_inputs(inputs, step)
            else:
                if len(self.couplings) > 0:
                    input_tensor = self._reshape_inputs(
                        [self._fed_back_state(clean_state, step, level)]
                        + list(inputs[1:3])
                        + [inputs[3][step]],
                        step
                    )
                else:
                    input_tensor = self._reshape_inputs(
                        [self._fed_back_state(clean_state, step, level)]
                        + list(inputs[1:]),
                        step
                    )

            # Forward through model, with or without conditions
            kwargs = {}
            if conditions_cln is not None:
                kwargs = {"conditions_cln": conditions_cln[step]}
            else:
                kwargs = {}

            # Per-step spatial noise feeds the encoder only.
            encoder_kwargs = dict(kwargs)
            if spatial_noise is not None:
                encoder_kwargs["spatial_noise"] = spatial_noise[step]

            input_for_residual = input_tensor
            if self.reflection_equivariance_mode == "structural":
                input_tensor = apply_channel_order(input_tensor, self.structural_in_order)
                enc_gates = self._sin_lat_gates_for_batch(input_tensor.shape[0])
                dec_gates = list(reversed(enc_gates)) if enc_gates is not None else None
                encodings = self.encoder(input_tensor, sin_lat_gate=enc_gates, **encoder_kwargs)
                decodings = self.decoder(encodings, sin_lat_gate=dec_gates, **kwargs)
                decodings = apply_channel_order(decodings, self.structural_out_inverse)
            else:
                encodings = self.encoder(input_tensor, **encoder_kwargs)
                decodings = self.decoder(encodings, **kwargs)

            # Forward through model again with reflected input
            if self.enforce_reflectional_equivariance:

                # Forward through model with reflected input
                input_tensor_refl = self.hpx_reflect(input_tensor, includes_constants=True)
                encodings_refl = self.encoder(input_tensor_refl, **kwargs)
                decodings_refl = self.decoder(encodings_refl, **kwargs)

                # Average of decodings
                decodings = 0.5 * (decodings + self.hpx_reflect(decodings_refl, includes_constants=False))

            # Residual prediction applies only to prognostics; diagnostics are
            # absolute (same split as HEALPixRecUNet).
            combined = self._reshape_outputs(decodings)
            prognostics = combined[:, :, :, : self.input_channels]
            if self.step_output_frames == self.input_time_dim:
                # Block stepping: output frame j adds input frame j.
                orig_input = self._reshape_outputs(
                    input_for_residual[:, : self.input_channels * self.input_time_dim]
                )
            else:
                # Every output frame adds the latest input frame (t0); broadcast over time.
                last = self.input_channels * (self.input_time_dim - 1)
                orig_input = self._reshape_outputs(
                    input_for_residual[:, last : last + self.input_channels], time_dim=1
                )
            if self.residual_prediction:
                # this is a view of combined which already holds [prognostics|diagnostics]
                prognostics += orig_input
            diagnostics = combined[:, :, :, self.input_channels :]
            # `out` is exactly cat([prognostics, diagnostics], dim=3),
            # so rebuilding it with th.cat only allocates and copies the whole output again.
            # out = th.cat([prognostics, diagnostics], dim=3)
            out = combined

            # Apply constraints
            if self.constraints is not None:
                for constraint in self.constraints:
                    out = constraint(out, orig_input)

            outputs.append(out)

        if output_only_last:
            res = outputs[-1]
        else:
            res = th.cat(outputs, dim=self.channel_dim)

        return res
