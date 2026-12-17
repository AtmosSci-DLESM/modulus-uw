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

from typing import Callable, Sequence, Tuple, Union

import math
import torch
import torch as th
from .healpix_layers import HEALPixLayer
from .healpix_paddings import warn_deprecated_enable_healpixpad
from .healpix_polar_cap import POLE_CORRECTION_MODE, PolarCapDownCorrection
from .normalization import ConditionalLayerNorm
from .reflection_ops import REFL_FACE_ORDER, hpx_spatial_reflect

from hydra.utils import instantiate
from omegaconf import DictConfig

from hydra.utils import get_class


class _ReflectionEquivariantDownStage(th.nn.Module):
    """Wrap one downsample stage with the discrete Z₂ Reynolds projector.

    ``Π(down)(x) = ½(down(x) + ρ down(ρ x))`` with spatial HEALPix ``ρ``
    (``hpx_spatial_reflect``). Makes stride-2 triangle BlurPool intertwine with
    equatorial reflection on even faces, where bare even-lattice subsampling does not.
    """

    def __init__(self, stage: th.nn.Module):
        super().__init__()
        self.stage = stage
        # Registered buffer avoids GPU allocation during forward (CUDA graph capture).
        self.register_buffer(
            "_refl_face_order",
            th.tensor(REFL_FACE_ORDER, dtype=th.long),
            persistent=False,
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        fo = self._refl_face_order
        y = self.stage(x)
        y_r = self.stage(hpx_spatial_reflect(x, face_order=fo))
        return 0.5 * (y + hpx_spatial_reflect(y_r, face_order=fo))

class _PolarCapDownStage(th.nn.Module):
    """One downsample stage followed by the polar-cap correction (`healpix_polar_cap`)."""

    def __init__(self, stage: th.nn.Module, fine_nside: int):
        super().__init__()
        self.stage = stage
        self.cap = PolarCapDownCorrection(fine_nside)

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.cap(x, self.stage(x))

#
# Helper: standard LayerNorm over channel dimension for (B, C, H, W)
#
class _LayerNormOverChannels(th.nn.Module):
    """Applies nn.LayerNorm over the channel dimension for (B, C, H, W) tensors."""

    def __init__(self, channel_depth: int, eps: float = 1e-5):
        super().__init__()
        self.norm = th.nn.LayerNorm(channel_depth, eps=eps)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)

#
# RECURRENT BLOCKS
#

def set_static_hidden_state(module: th.nn.Module, enabled: bool = True) -> None:
    """Switch every ConvGRU block in ``module`` to in-place hidden-state updates (see
    ``ConvGRUBlock.static_hidden_state``), e.g. before capturing CUDA graphs of a model whose
    state carries across forward calls."""
    if enabled and getattr(module, "enforce_reflectional_equivariance", False):
        # The averaged reflection mode sets and averages the blocks' hidden states itself.
        raise ValueError("static hidden state does not support the averaged reflection-equivariance mode")
    for m in module.modules():
        if hasattr(m, "static_hidden_state"):
            m.static_hidden_state = enabled


def _prepare_hidden(block: th.nn.Module, inputs: th.Tensor) -> None:
    """Give ``block.h`` the inputs' shape: a fresh zero state, except that a static state
    (see ``ConvGRUBlock.static_hidden_state``) is allocated once and then never replaced."""
    if inputs.shape == block.h.shape:
        return
    if block.static_hidden_state and block.h.numel() > 1:
        raise RuntimeError(
            f"static hidden state of shape {tuple(block.h.shape)} cannot take inputs of shape "
            f"{tuple(inputs.shape)}; reset the model's hidden state (static off) to resize it"
        )
    if hasattr(block, "_init_update_gates"):
        # ConvGRUBlock keeps its state in the ``_h0`` buffer that ``reset(mode="detach")`` reuses.
        block._init_update_gates(inputs)
    else:
        block.h = th.zeros_like(inputs)


def _store_hidden(block: th.nn.Module, h_next: th.Tensor) -> None:
    if not block.static_hidden_state:
        block.h = h_next
        return
    if th.is_grad_enabled():
        raise RuntimeError("static hidden state is for inference; disable grad (it updates the state in place)")
    block.h.copy_(h_next)


def _zero_hidden(block: th.nn.Module) -> None:
    if block.static_hidden_state:
        block.h.zero_()
    else:
        block.h = th.zeros_like(block.h)


class ConvGRUBlock(th.nn.Module):
    """Class that implements a Convolutional GRU
    Code modified from
    https://github.com/happyjin/ConvGRU-pytorch/blob/master/convGRU.py
    """

    # Inference only: update the hidden state in place, so a captured CUDA graph reads
    # and writes the same buffer on every replay and the state can carry across forward
    # calls (one per coupler window). Not differentiable through the state.
    static_hidden_state = False

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        kernel_size: int = 1,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry layer
        in_channels: int, optional
            The number of input channels
        kernel_size: int, optional
            Size of the convolutioonal kernel
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        self.channels = in_channels
        self.conv_gates = geometry_layer(
            layer=torch.nn.Conv2d,
            in_channels=in_channels + self.channels,
            out_channels=2 * self.channels,  # for update_gate,reset_gate respectively
            kernel_size=kernel_size,
            padding="same",
            enable_nhwc=enable_nhwc,
            hpx_padding_mode=hpx_padding_mode,
            compile_padding=compile_padding,
            nside=nside,
        )
        self.conv_can = geometry_layer(
            layer=torch.nn.Conv2d,
            in_channels=in_channels + self.channels,
            out_channels=self.channels,  # for candidate neural memory
            kernel_size=kernel_size,
            padding="same",
            enable_nhwc=enable_nhwc,
            hpx_padding_mode=hpx_padding_mode,
            compile_padding=compile_padding,
            nside=nside,
        )
        self.register_buffer(
                "_h0",
                th.zeros(1, 1, 1, 1),
                persistent=False,
        )
        self.h = self._h0

    def _init_update_gates(self, inputs):
        """ initializes the update gates"""

        # is_current_stream_capturing() returns a Python bool and breaks the Dynamo graph; the check is only
        # meaningful in eager mode (compiled graphs are captured by the trainer after warm-up).
        if not torch.compiler.is_compiling() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Hidden-state storage was not initialized before CUDA Graph capture"
            )

        self._h0 = torch.zeros_like(
            inputs,
            requires_grad=False,
        )

        self.h = self._h0

    def forward(self, inputs: Sequence) -> Sequence:
        """Forward pass of the ConvGRUBlock

        Parameters
        ----------
        inputs: Sequence
            Input to the forward pass

        Returns
        -------
        Sequence
            Result of the forward pass
        """
        _prepare_hidden(self, inputs)
        combined = th.cat([inputs, self.h], dim=1)
        combined_conv = self.conv_gates(combined)

        gamma, beta = th.split(combined_conv, self.channels, dim=1)
        reset_gate = th.sigmoid(gamma)
        update_gate = th.sigmoid(beta)

        combined = th.cat([inputs, reset_gate * self.h], dim=1)
        cc_cnm = self.conv_can(combined)
        cnm = th.tanh(cc_cnm)

        h_next = (1 - update_gate) * self.h + update_gate * cnm
        _store_hidden(self, h_next)

        return inputs + h_next

    RESET_MODES = ("detach", "zero", "zero_in_place")

    def reset(self, mode: str = "detach"):
        """Reset the hidden state to zeros.

        Parameters
        ----------
        mode: str, optional
            ``"detach"`` (default): point ``h`` back at the persistent zero buffer ``_h0``. Nothing is
            written, so it is safe for any number of resets within a backpropagated rollout and keeps a
            stable address for CUDA graphs. ``_h0`` must never be modified in place.
            ``"zero"``: replace ``h`` and ``_h0`` with a newly allocated zero tensor.
            ``"zero_in_place"``: zero the current ``h`` in place; inference only, since under autograd it
            links the next rollout to the previous (freed) graph.
        """
        # A static hidden state is the buffer a captured CUDA graph reads and writes, so it is
        # always zeroed in place; ``mode`` (which may replace the tensor) applies otherwise.
        if self.static_hidden_state:
            _zero_hidden(self)
            return
        if mode == "detach":
            self.h = self._h0
        elif mode == "zero":
            self.h = self._h0 = th.zeros_like(self.h)
        elif mode == "zero_in_place":
            self.h = self.h.zero_()
        else:
            raise ValueError(f"Invalid reset mode: {mode}; expected one of {self.RESET_MODES}")

#
# CONV BLOCKS
#

class BasicConvBlock(th.nn.Module):
    """Convolution block consisting of n subsequent convolutions and activations"""

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        n_layers: int = 1,
        latent_channels: int = None,
        activation: th.nn.Module = None,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry layer
        in_channels: int, optional
            The number of input channels
        out_channels: int, optional
            The number of output channels
        kernel_size: int, optional
            Size of the convolutioonal kernel
        dilation: int, optional
            Spacing between kernel points, passed to torch.nn.Conv2d
        n_layers:
            Number of convolutional layers
        latent_channels:
            Number of latent channels
        activation: torch.nn.Module, optional
            Activation function to use
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        if latent_channels is None:
            latent_channels = max(in_channels, out_channels)
        convblock = []
        for n in range(n_layers):
            convblock.append(
                geometry_layer(
                    layer=torch.nn.Conv2d,
                    in_channels=in_channels if n == 0 else latent_channels,
                    out_channels=out_channels if n == n_layers - 1 else latent_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    enable_nhwc=enable_nhwc,
                    hpx_padding_mode=hpx_padding_mode,
                    compile_padding=compile_padding,
                    nside=nside,
                )
            )
            if activation is not None:
                convblock.append(activation)
        self.convblock = th.nn.Sequential(*convblock)

    def forward(self, x):
        """Forward pass of the BasicConvBlock

        Parameters
        ----------
        x: torch.Tensor
            inputs to the forward pass

        Returns
        -------
        torch.Tensor
            result of the forward pass
        """
        return self.convblock(x)

class ConvNeXtBlock(th.nn.Module):
    """Class implementing a modified ConvNeXt network as described in https://arxiv.org/pdf/2201.03545.pdf
    and shown in figure 4
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        latent_channels: int = 1,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        n_layers: int = 1,  # not used, but required for hydra instantiation
        upscale_factor: int = 4,
        activation: th.nn.Module = None,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry layer
        in_channels: int, optional
            The number of input channels
        out_channels: int, optional
            The number of output channels
        kernel_size: int, optional
            Size of the convolutioonal kernels
        dilation: int, optional
            Spacing between kernel points, passed to torch.nn.Conv2d
        upscale_factor: int, optional
            Upscale factor to apply on the number of latent channels
        latent_channels: int, optional
            Number of latent channels
        activation: torch.nn.Module, optional
            Activation function to use between layers
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        # Instantiate 1x1 conv to increase/decrease channel depth if necessary
        if in_channels == out_channels:
            self.skip_module = lambda x: x  # Identity-function required in forward pass
        else:
            self.skip_module = geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        # Convolution block
        convblock = []
        # 3x3 convolution increasing channels
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=in_channels,
                out_channels=int(latent_channels * upscale_factor),
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        if activation is not None:
            convblock.append(activation)
        # 3x3 convolution maintaining increased channels
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels * upscale_factor),
                out_channels=int(latent_channels * upscale_factor),
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        if activation is not None:
            convblock.append(activation)
        # Linear postprocessing
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels * upscale_factor),
                out_channels=out_channels,
                kernel_size=1,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        self.convblock = th.nn.Sequential(*convblock)

    def forward(self, x):
        """Forward pass of the ConvNextBlock

        Parameters
        ----------
        x: torch.Tensor
            inputs to the forward pass

        Returns
        -------
        torch.Tensor
            result of the forward pass
        """
        return self.skip_module(x) + self.convblock(x)


class DoubleConvNeXtBlock(th.nn.Module):
    """Modification of ConvNeXtBlock block this time putting two sequentially
    in a single block with the number of channels in the middle being the
    number of latent channels
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        n_layers: int = 1,  # not used, but required for hydra instantiation
        upscale_factor: int = 4,
        latent_channels: int = 1,
        activation: th.nn.Module = None,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        conditional_layer_norm: Callable = None,
        conditional_layer_norm_once: bool = False,
        dropout: float = 0.0,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters:
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry layer
        in_channels: int, optional
            The number of input channels
        latent_channels: int, optional
            Number of latent channels
        out_channels: int, optional
            The number of output channels
        kernel_size: int, optional
            Size of the convolutioonal kernels
        dilation: int, optional
            Spacing between kernel points, passed to torch.nn.Conv2d
        upscale_factor: int, optional
            Upscale factor to apply on the number of latent channels
        activation: torch.nn.Module, optional
            Activation function to use between layers
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        self.cln_enabled = conditional_layer_norm is not None
        
        if in_channels == int(latent_channels):
            self.skip_module1 = (
                lambda x: x
            )  # Identity-function required in forward pass
        else:
            self.skip_module1 = geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=in_channels,
                out_channels=int(latent_channels),
                kernel_size=1,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        if out_channels == int(latent_channels):
            self.skip_module2 = (
                lambda x: x
            )  # Identity-function required in forward pass
        else:
            self.skip_module2 = geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels),
                out_channels=out_channels,
                kernel_size=1,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )

        # check if we're applying a layer norm at the beginning 
        # we've got two ConvNeXt equivalent blocks in the layer, so have two entry points
        # TODO: conditional layer norm once is doing two things, it's applying a norm on block entry
        # and switch from conditional to non-conditional layer norm. This is not ideal and should be fixed once we determine
        # what works best.
        if conditional_layer_norm_once:
            if conditional_layer_norm is not None:
                # Conditional norm at the beginning of the block
                self.entry_norm1 = conditional_layer_norm(channel_depth=in_channels)
                self.entry_norm2 = conditional_layer_norm(channel_depth=latent_channels)
            else:
                # Regular layer normalization at the beginning of the block
                self.entry_norm1 = _LayerNormOverChannels(channel_depth=in_channels)
                self.entry_norm2 = _LayerNormOverChannels(channel_depth=latent_channels)
        else:
            # No normalization at the beginning
            self.entry_norm1 = None
            self.entry_norm2 = None

        # 1st ConvNeXt block, the output of this one remains internal
        convblock1 = []
        # 3x3 convolution establishing latent channels channels
        convblock1.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=in_channels,
                out_channels=int(latent_channels),
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )

        # Apply batch norm and conditional layer norm if needed
        if conditional_layer_norm is not None and not conditional_layer_norm_once:
            cln = conditional_layer_norm(channel_depth=int(latent_channels))
            convblock1.append(cln)

        if activation is not None:
            convblock1.append(activation)
        if dropout > 0.0:
            convblock1.append(th.nn.Dropout2d(p=dropout))

        # 1x1 convolution establishing increased channels
        convblock1.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels),
                out_channels=int(latent_channels * upscale_factor),
                kernel_size=1,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )

        # Apply layer norm if needed
        if conditional_layer_norm_once:
            convblock1.append(_LayerNormOverChannels(channel_depth=int(latent_channels * upscale_factor)))
        elif conditional_layer_norm is not None:
            cln = conditional_layer_norm(channel_depth=int(latent_channels * upscale_factor))
            convblock1.append(cln)

        if activation is not None:
            convblock1.append(activation)
        if dropout > 0.0:
            convblock1.append(th.nn.Dropout2d(p=dropout))

        # 1x1 convolution returning to latent channels
        convblock1.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels * upscale_factor),
                out_channels=int(latent_channels),
                kernel_size=1,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        if activation is not None:
            convblock1.append(activation)
        if dropout > 0.0:
            convblock1.append(th.nn.Dropout2d(p=dropout))
        self.convblock1 = th.nn.ModuleList(convblock1)

        # 2nd ConNeXt block, takes the output of the first convnext block
        convblock2 = []
        # 3x3 convolution establishing latent channels channels
        convblock2.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels),
                out_channels=int(latent_channels),
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        # Apply batch norm and conditional layer norm if needed
        if conditional_layer_norm is not None and not conditional_layer_norm_once:
            cln = conditional_layer_norm(channel_depth=int(latent_channels))
            convblock2.append(cln)
    
        if activation is not None:
            convblock2.append(activation)
        if dropout > 0.0:
            convblock2.append(th.nn.Dropout2d(p=dropout))

        # 1x1 convolution establishing increased channels
        convblock2.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels),
                out_channels=int(latent_channels * upscale_factor),
                kernel_size=1,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        # Apply layer norm if needed
        if conditional_layer_norm_once:
            convblock2.append(_LayerNormOverChannels(channel_depth=int(latent_channels * upscale_factor)))
        elif conditional_layer_norm is not None:
            cln = conditional_layer_norm(channel_depth=int(latent_channels * upscale_factor))
            convblock2.append(cln)

        if activation is not None:
            convblock2.append(activation)
        if dropout > 0.0:
            convblock2.append(th.nn.Dropout2d(p=dropout))

        # 1x1 convolution reducing to output channels
        convblock2.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels * upscale_factor),
                out_channels=out_channels,
                kernel_size=1,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                nside=nside,
            )
        )
        if activation is not None:
            convblock2.append(activation)
        if dropout > 0.0:
            convblock2.append(th.nn.Dropout2d(p=dropout))
        self.convblock2 = th.nn.ModuleList(convblock2)

    def forward(self, x, conditions_cln=None):
        """Forward pass of the DoubleConvNextBlock

        Parameters
        ----------
        x: torch.Tensor
            inputs to the forward pass

        Returns
        -------
        torch.Tensor
            result of the forward pass
        conditions_cln: torch.Tensor, optional
            conditions for the conditional layer normalization
        """

        # TODO: performance of skip connectioni hasn't been compared
        # check  cln(x) vs. cln(x1_residual + x) in the future
        # save residual for the first block
        x1_residual = self.skip_module1(x)

        # entry norm for the first block
        if self.entry_norm1 is not None:
            if conditions_cln is not None:
                x = self.entry_norm1(x, conditions=conditions_cln)
            else:
                x = self.entry_norm1(x)

        # internal convnext result
        for layer in self.convblock1:
            if isinstance(layer, ConditionalLayerNorm):
                x = layer(x, conditions=conditions_cln)
            else:
                x = layer(x)
        x1 = x1_residual + x

        # save residual for the second block
        x2_residual = self.skip_module2(x1)

        # entry norm for the second block
        if self.entry_norm2 is not None:
            if conditions_cln is not None:
                x1 = self.entry_norm2(x1, conditions=conditions_cln)
            else:
                x1 = self.entry_norm2(x1)

        # return second convnext result
        for layer in self.convblock2:
            if isinstance(layer, ConditionalLayerNorm):
                x1 = layer(x1, conditions=conditions_cln)
            else:
                x1 = layer(x1)
        return x2_residual + x1

class Multi_SymmetricConvNeXtBlock(th.nn.Module):
    """
    Wrapper for SymmetricConvNeXtBlock that allows serial linking of blocks. 
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        latent_channels: int = 1,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        upscale_factor: int = 4,
        n_layers: int = 1,
        activation: th.nn.Module = None,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        dropout: float = 0.0,
        conditional_layer_norm: Callable = None,
        conditional_layer_norm_once: bool = False,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        n_layers: int, optional
            The number of SymmetricConvNeXt Blocks
        conditional_layer_norm: Callable, optional
            Callable for physicsnemo.models.dlwp_healpix_layers.normalization.ConditionalLayerNorm. 
            Callable can be passed in by setting _partial_ to True in hydra config. If None,
            conditional layer normalization is not applied.
        conditional_layer_norm_once: bool, optional
            Whether or not to apply conditional layer normalization only once. If True,
            the conditional layer normalization is applied only once, otherwise it is applied
            for each block.
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        # Create a ModuleList to store complete blocks
        self.blocks = th.nn.ModuleList()
        # flag for conditional layer normalization
        self.cln_enabled = conditional_layer_norm is not None

        for i in range(n_layers):
            curr_in = in_channels if i == 0 else out_channels
            self.blocks.append(
                SymmetricConvNeXtBlock(
                    geometry_layer=geometry_layer,
                    in_channels=curr_in,
                    latent_channels=latent_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    upscale_factor=upscale_factor,
                    activation=activation,
                    enable_nhwc=enable_nhwc,
                    hpx_padding_mode=hpx_padding_mode,
                    compile_padding=compile_padding,
                    nside=nside,
                    dropout=dropout,
                    conditional_layer_norm=conditional_layer_norm if conditional_layer_norm is not None else None,
                    conditional_layer_norm_once=conditional_layer_norm_once,
                ),
            )

    def forward(self, x, conditions_cln=None):
        emit_nvtx = not torch.compiler.is_compiling()
        if emit_nvtx:
            torch.cuda.nvtx.range_push("Multi_SymmetricConvNeXtBlock:forward")
        out = x
        for block in self.blocks:
            out = block(out, conditions_cln=conditions_cln)
        if emit_nvtx:
            torch.cuda.nvtx.range_pop() # Multi_SymmetricConvNeXtBlock:forward
        return out


class SymmetricConvNeXtBlock(th.nn.Module):
    """Another modification of ConvNeXtBlock block this time using 4 layers and adding
    a layer that instead of going from in_channels to latent*upscale channesl goes to
    latent channels first
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        latent_channels: int = 1,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        n_layers: int = 1,  # not used, but required for hydra instantiation
        upscale_factor: int = 4,
        activation: th.nn.Module = None,
        enable_nhwc: bool = False,
        use_block_skip_connection: bool = True,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        dropout: float = 0.0,
        conditional_layer_norm: th.nn.Module = None,
        conditional_layer_norm_once: bool = False,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry layer
        in_channels: int, optional
            The number of input channels
        latent_channels: int, optional
            Number of latent channels
        out_channels: int, optional
            The number of output channels
        kernel_size: int, optional
            Size of the convolutioonal kernels
        dilation: int, optional
            Spacing between kernel points, passed to torch.nn.Conv2d
        upscale_factor: int, optional
            Upscale factor to apply on the number of latent channels
        activation: torch.nn.Module, optional
            Activation function to use between layers
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        use_block_skip_connection: bool, optional
            Whether or not to use block-level skip connection
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        dropout: float, optional
            Dropout probability to apply after the first convolution
        conditional_layer_norm: th.nn.Module, optional
            conditional layer normalization. If None,
            no conditional layer normalization is applied.
        conditional_layer_norm_once: bool, optional
            Whether or not to apply conditional layer normalization only once. If True,
            the conditional layer normalization is applied only once, otherwise it is applied
            for each block.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """

        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        self.use_block_skip_connection = use_block_skip_connection
        self.activation = activation
        self.dropout = dropout > 0.0
        self.cln_enabled = conditional_layer_norm is not None
        
        if use_block_skip_connection:
            if in_channels == int(out_channels):
                self.skip_module = lambda x: x
            else:
                self.skip_module = geometry_layer(
                    layer=torch.nn.Conv2d,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    enable_nhwc=enable_nhwc,
                    hpx_padding_mode=hpx_padding_mode,
                    compile_padding=compile_padding,
                    nside=nside,
                )

        # check if we're applying a layer norm at the beginning
        # TODO: conditional layer norm once is doing two things, it's applying a norm on block entry
        # and switch from conditional to non-conditional layer norm. This is not ideal and should be fixed once we determine
        # what works best.
        if conditional_layer_norm_once:
            if conditional_layer_norm is not None:
                # Conditional norm at the beginning of the block
                self.entry_norm = conditional_layer_norm(channel_depth=in_channels)
            else:
                # Regular layer normalization at the beginning of the block
                self.entry_norm = _LayerNormOverChannels(channel_depth=in_channels)
        else:
            # No normalization at the beginning
            self.entry_norm = None

        # Collect conv->norm->activation->dropout operations in list for sequential execution
        convblock = []

        # 3x3: in → latent
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=in_channels,
                out_channels=int(latent_channels),
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        # Apply layer norm if needed
        if conditional_layer_norm is not None and not conditional_layer_norm_once:
            cln = conditional_layer_norm(channel_depth=int(latent_channels))
            convblock.append(cln)

        if activation is not None:
            convblock.append(activation)
        if dropout > 0.0:
            convblock.append(th.nn.Dropout2d(p=dropout))

        # 1x1: latent → latent * upscale
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels),
                out_channels=int(latent_channels * upscale_factor),
                kernel_size=1,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )

        # Apply layer norm if needed
        if conditional_layer_norm_once:
            convblock.append(_LayerNormOverChannels(channel_depth=int(latent_channels * upscale_factor)))
        elif conditional_layer_norm is not None:
                cln = conditional_layer_norm(channel_depth=int(latent_channels * upscale_factor))
                convblock.append(cln)

        if activation is not None:
            convblock.append(activation)
        if dropout > 0.0:
            convblock.append(th.nn.Dropout2d(p=dropout))

        
        # 1x1: upscale → latent
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels * upscale_factor),
                out_channels=int(latent_channels),
                kernel_size=1,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )

        # Apply layer norm if needed
        if conditional_layer_norm_once:
            convblock.append(_LayerNormOverChannels(channel_depth=int(latent_channels)))
        elif conditional_layer_norm is not None:
            cln = conditional_layer_norm(channel_depth=int(latent_channels))
            convblock.append(cln)

        if activation is not None:
            convblock.append(activation)
        if dropout > 0.0:
            convblock.append(th.nn.Dropout2d(p=dropout))

        # 3x3: latent → out (no norm on this one, following convnext)
        convblock.append(
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=int(latent_channels),
                out_channels=out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        if activation is not None:
            convblock.append(activation)
        if dropout > 0.0:
            convblock.append(th.nn.Dropout2d(p=dropout))

        self.convblock = th.nn.ModuleList(convblock)


    def forward(self, x, conditions_cln=None):
        """
        Forward pass of the SymmetricConvNextBlock, broken into steps for support of conditional layer normalization
        Parameters
        ----------
        x: torch.Tensor
            inputs to the forward pass
        conditions_cln: torch.Tensor, optional
            Condition for the conditional layer normalization, if applicable
        Returns
        -------
        torch.Tensor
            result of the forward pass
        """

        # TODO: performance of skip connectioni hasn't been compared
        # check  cln(x) vs. cln(x1_residual + x) in the future
        # Save residual
        emit_nvtx = not torch.compiler.is_compiling()
        if emit_nvtx:
            torch.cuda.nvtx.range_push("SymmetricConvNextBlock:forward")
        residual = self.skip_module(x) if self.use_block_skip_connection else 0

        if self.entry_norm is not None:
            if emit_nvtx:
                torch.cuda.nvtx.range_push("SymmetricConvNextBlock:forward:norm")
            if conditions_cln is not None:
                x = self.entry_norm(x, conditions=conditions_cln)
            else:
                x = self.entry_norm(x)
            if emit_nvtx:
                torch.cuda.nvtx.range_pop() # SymmetricConvNextBlock:forward:norm

        for layer in self.convblock:
            if emit_nvtx:
                torch.cuda.nvtx.range_push("SymmetricConvNextBlock:forward:conv_block")
            if isinstance(layer, ConditionalLayerNorm):
                x = layer(x, conditions=conditions_cln)
            else:
                x = layer(x)
            if emit_nvtx:
                torch.cuda.nvtx.range_pop() #SymmetricConvNextBlock:forward:conv_block

        x = x + residual
        if emit_nvtx:
            torch.cuda.nvtx.range_pop() # SymmetricConvNextBlock:forward
        return x

#
# DOWNSAMPLING BLOCKS
#

class MaxPool(th.nn.Module):
    """This class provides a wrapper for a HEALPix (or other) tensor data
    around the torch.nn.MaxPool2d class.
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        pooling: int = 2,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
        in_channels: int | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry of the tensor being bassed to MaxPool2d
        pooling: int, optional
            Pooling kernel size passed to geometry layer
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        in_channels: int, optional
            Not used. ``UNetEncoder`` passes ``in_channels`` to every down-sampling
            block (``DealiasedDownsample`` needs it), so it is accepted here too. It is
            last so positional calls keep their meaning.
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        self.maxpool = geometry_layer(
            layer=torch.nn.MaxPool2d,
            kernel_size=pooling,
            enable_nhwc=enable_nhwc,
            hpx_padding_mode=hpx_padding_mode,
            compile_padding=compile_padding,
            nside=nside,
        )

    def forward(self, x):
        """Forward pass of the MaxPool

        Parameters
        ----------
        x: torch.Tensor
            The values to MaxPool

        Returns
        -------
        torch.Tensor
            The MaxPooled values
        """
        return self.maxpool(x)


class AvgPool(th.nn.Module):
    """This class provides a wrapper for a HEALPix (or other) tensor data
    around the torch.nn.AvgPool2d class.
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        pooling: int = 2,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry of the tensor being bassed to MaxPool2d
        in_channels: int, optional
            Not used, but required for hydra instantiation
        pooling: int, optional
            Pooling kernel size passed to geometry layer
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        self.avgpool = geometry_layer(
            layer=torch.nn.AvgPool2d,
            kernel_size=pooling,
            enable_nhwc=enable_nhwc,
            hpx_padding_mode=hpx_padding_mode,
            compile_padding=compile_padding,
            nside=nside,
        )

    def forward(self, x):
        """Forward pass of the AvgPool layer

        Parameters
        ----------
        x: torch.Tensor
            The values to average

        Returns
        -------
        torch.Tensor
            The averaged values
        """
        return self.avgpool(x)


class DealiasedDownsample(th.nn.Module):
    """
    De-aliased downsampling via fixed depthwise blur stages.

    Builds a 2D kernel as the outer product of a 1D ``resample_filter``, normalized to sum
    to one, and applies it depthwise with stride ``stride``.

    Typical filters from Zhang et al.: rectangle-2 ``[1, 1]``, triangle-3 ``[1, 2, 1]``,
    binomial-5 ``[1, 4, 6, 4, 1]``.

    When ``reflection_equivariant=True``, each stride-2 stage is wrapped in the
    discrete Z₂ Reynolds projector so the layer intertwines with equatorial
    HEALPix reflection (bare stride-2 even-lattice sampling does not). Default
    ``False`` preserves the CRPS BlurPool operator.

    With ``hpx_padding_mode="isolatitude_pole_correction"`` the pad inside each stage uses the
    pole-corrected halo, and each stage's output is followed by
    :class:`~.healpix_polar_cap.PolarCapDownCorrection`, which rebuilds waves 0 and 1 of the
    coarse polar rings from the fine field. That mode needs ``nside`` and a 3-tap filter
    (its padding is one pixel wide).
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        resample_filter: Sequence[float] = (1.0, 2.0, 1.0),
        stride: int = 2,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
        reflection_equivariant: bool = False,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            Wrapper (default :class:`HEALPixLayer`) for HEALPix tensor geometry.
        in_channels: int, optional
            Number of input (and output) channels for depthwise blur.
        resample_filter: sequence of float, optional
            1D nonnegative weights; 2D kernel is their outer product, normalized.
        stride: int, optional
            Stride of the blur convolution (downsampling factor).
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        reflection_equivariant: bool, optional
            If True, apply ``Π(down)=½(down + ρ down ρ)`` per stride-2 stage so
            the downsample intertwines with equatorial reflection. Default False
            keeps the single-path CRPS operator.
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        filt = tuple(float(x) for x in resample_filter)
        m = len(filt)
        if m < 1:
            raise ValueError("resample_filter must be non-empty")
        if sum(filt) == 0:
            raise ValueError("resample_filter must not sum to zero")
        if stride < 1 or (math.log2(stride) % 1) != 0:
            raise ValueError("stride must be a positive power of 2")

        self.reflection_equivariant = bool(reflection_equivariant)
        self.pole_correction = hpx_padding_mode == POLE_CORRECTION_MODE
        if self.pole_correction and nside is None:
            raise ValueError(f'hpx_padding_mode="{POLE_CORRECTION_MODE}" requires nside')
        n_layers = int(math.log2(stride))
        pool_layers = []
        stage_nside = nside
        for _ in range(n_layers):
            stage = geometry_layer(
                layer=DealiasBlurConv2d,
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=m,
                stride=2,
                padding=0,
                groups=in_channels,
                bias=False,
                dilation=1,
                resample_filter=filt,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=stage_nside,
            )
            if self.reflection_equivariant:
                stage = _ReflectionEquivariantDownStage(stage)
            if self.pole_correction:
                stage = _PolarCapDownStage(stage, fine_nside=stage_nside)
            pool_layers.append(stage)
            # Isolatitude pad needs the native face size of this stage's input.
            if stage_nside is not None:
                stage_nside = int(stage_nside) // 2

        self.pool = th.nn.Sequential(*pool_layers)

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Apply de-aliased downsampling along spatial dimensions per HEALPix face."""
        return self.pool(x)

#
# UPSAMPLING BLOCKS
#

class TransposedConvUpsample(th.nn.Module):
    """This class provides a wrapper for a HEALPix (or other) tensor data
    around the torch.nn.ConvTranspose2d class.
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels: int = 3,
        out_channels: int = 1,
        upsampling: int = 2,
        activation: th.nn.Module = None,
        enable_nhwc: bool = False,
        hpx_padding_mode: str | None = None,
        compile_padding: bool = False,
        nside: int | None = None,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry of the tensor being bassed to MaxPool2d
        in_channels: int, optional
            The number of input channels
        out_channels: int, optional
            The number of output channels
        upsampling: int, optional
            Size used for upsampling
        activation: torch.nn.Module, optional
            Activation function used in upsampling
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int or None, optional
            Native face height/width; required when ``hpx_padding_mode`` is
            ``"isolatitude"``, otherwise ignored. Default ``None``.
        enable_healpixpad: bool, optional
            Deprecated; see ``hpx_padding_mode`` (legacy mapping when mode omitted).
        """
        super().__init__()
        hpx_padding_mode = warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        upsampler = []
        # Upsample transpose conv
        upsampler.append(
            geometry_layer(
                layer=torch.nn.ConvTranspose2d,
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=upsampling,
                stride=upsampling,
                padding=0,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            )
        )
        if activation is not None:
            upsampler.append(activation)
        self.upsampler = th.nn.Sequential(*upsampler)

    def forward(self, x):
        """Forward pass of the TransposedConvUpsample layer

        Parameters
        ----------
        x: torch.Tensor
            The values to upsample

        Returns
        -------
        torch.Tensor
            The upsampled values
        """
        return self.upsampler(x)


class SmoothedInterpolateConv(th.nn.Module):
    """
    Class for sequentially interpolating, applying a smoothing filter which
    preserves zonally uniform signals, then applying a simple Conv2d on
    HEALPix tensor data
    """

    def __init__(
        self,
        geometry_layer: th.nn.Module = HEALPixLayer,
        in_channels = 3,
        out_channels = 3,
        kernel_size = 3,
        dilation = 1,
        scale_factor = 2,
        mode = 'nearest',
        activation: th.nn.Module = None,
        enable_nhwc = False,
        hpx_padding_mode: str = 'earth2grid',
        compile_padding: bool = False,
        nside: int = 64,
        enable_healpixpad: bool | None = None,
    ):
        """
        Parameters
        ----------
        geometry_layer: torch.nn.Module, optional
            The wrapper for the geometry of the tensor being bassed to this module
        in_channels: int, optional
            The number of input channels
        out_channels: int, optional
            The number of output channels
        kernel_size: int, optional
            Size of the convolutional kernel
        dilation: int, optional
            Spacing between kernel points, passed to torch.nn.Conv2d
        scale_factor: int, optional
            Multiplier for spatial size, passed to torch.nn.functional.interpolate
        mode: str, optional
            Algorithm used for upsampling, passed to torch.nn.functional.interpolate
        activation: torch.nn.Module, optional
            Activation function used in upsampling
        enable_nhwc: bool, optional
            Enable nhwc format, passed to wrapper
        hpx_padding_mode: str, optional
            HEALPix padding strategy passed to ``HEALPixLayer`` (e.g. ``earth2grid``,
            ``karlbauer``, or ``isolatitude``).
        compile_padding: bool, optional
            If True, apply torch compile to the padding module.
        nside: int, optional
            HEALPix face resolution.
        enable_healpixpad: bool, optional
            Deprecated; ignored. Use ``hpx_padding_mode`` instead.
        """
        super().__init__()
        warn_deprecated_enable_healpixpad(enable_healpixpad, hpx_padding_mode)
        if dilation > 1:
            raise Exception(
                f"dilation > 1 is not currently supported for hpx resize \
                convolutions, received dilation = {dilation}"
            )

        # We pad first before upsampling to prevent edge artifacts at seams
        # between HPX faces. This means that our final upsampled signal will
        # have extra padding which we need to trim before passing to conv. We
        # only require padding=1 before upsampling, so only need to trim 1 row/
        # column from each side of result.
        trim_size = 1 

        block = []
        block += [
            geometry_layer(
                layer=SmoothedInterpolate,
                in_channels=in_channels,
                scale_factor=scale_factor,
                mode=mode,
                trim_size=trim_size,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside,
            ),
            geometry_layer(
                layer=torch.nn.Conv2d,
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                enable_nhwc=enable_nhwc,
                hpx_padding_mode=hpx_padding_mode,
                compile_padding=compile_padding,
                nside=nside*scale_factor,
            )
        ]

        if activation is not None:
            block.append(activation)
        self.block = th.nn.Sequential(*block)

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Forward pass of the ResizeConv layer

        Parameters
        ----------
        x: torch.Tensor
            inputs to the forward pass

        Returns
        -------
        torch.Tensor
            result of the forward pass
        """
        x = self.block(x)
        return x


#
# Helper classes
#

class Interpolate(th.nn.Module):
    """Helper class that handles interpolation
    This is done as a class so that scale and mode can be stored
    """

    def __init__(
        self,
        scale_factor: Union[int, Tuple],
        mode: str = "nearest",
        **kwargs,
    ):
        """
        Parameters:
        ----------
        scale_factor: Union[int , Tuple]
            Multiplier for spatial size, passed to torch.nn.functional.interpolate
        mode: str, optional
            Interpolation mode used for upsampling, passed to torch.nn.functional.interpolate
        **kwargs:
            Ignored extras (e.g. ``in_channels``/``out_channels`` passed by UNetDecoder).
        """
        super().__init__()
        self.interp = th.nn.functional.interpolate
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, inputs):
        """Forward pass of the Interpolate layer

        Parameters
        ----------
        x: torch.Tensor
            inputs to interpolate

        Returns
        -------
        torch.Tensor
            the interpolated values
        """
        return self.interp(inputs, scale_factor=self.scale_factor, mode=self.mode)


class DealiasBlurConv2d(th.nn.Module):
    """Depthwise blur with fixed kernel using functional conv2d."""

    @staticmethod
    def _normalized_depthwise_blur_weights(
        resample_filter: Sequence[float], in_channels: int
    ) -> th.Tensor:
        f = th.as_tensor(list(resample_filter), dtype=th.float32)
        if f.ndim != 1:
            raise ValueError("resample_filter must be 1D")
        m = int(f.numel())
        f2d = f[:, None] * f[None, :]
        f2d = f2d / f2d.sum()
        return f2d.unsqueeze(0).unsqueeze(0).expand(in_channels, 1, m, m).clone()

    def __init__(
        self,
        in_channels: int,
        stride: int = 1,
        resample_filter: Sequence[float] = (1.0, 2.0, 1.0),
        **kwargs,
    ):
        super().__init__()
        filt = tuple(float(x) for x in resample_filter)
        if len(filt) < 1:
            raise ValueError("resample_filter must be non-empty")
        if sum(filt) == 0:
            raise ValueError("resample_filter must not sum to zero")

        self.in_channels = in_channels
        self.stride = stride
        self.register_buffer(
            "weight",
            self._normalized_depthwise_blur_weights(filt, in_channels),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        return th.nn.functional.conv2d(
            x,
            self.weight.to(device=x.device, dtype=x.dtype),
            bias=None,
            stride=self.stride,
            padding=0, # Padding is handled by HEALPixLayer if necessary
            groups=self.in_channels,
        )


class SmoothedInterpolate(th.nn.Module):
    """
    Helper class for interpolating a HEALPix signal then applying a four point
    smoother which preserves zonal uniformity if the upsampling mode is nearest
    neighbor or bilinear.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        scale_factor: int = 2,
        mode: str = 'nearest',
        trim_size: int = 0,
    ):
        """
        Parameters
        ----------
        in_channels: int, optional
            The number of input channels
        scale_factor: int, optional
            Multiplier for spatial size, passed to torch.nn.functional.interpolate
        mode: str, optional
            Algorithm used for upsampling, passed to torch.nn.functional.interpolate
        trim_size: int, optional
            Amount of padding to trim from final tensor, which is assumed to be
            square
        """
        super().__init__()

        self.in_channels = in_channels
        self.scale_factor = scale_factor
        self.mode = mode
        self.trim_size = trim_size
        self.interp = th.nn.functional.interpolate

        # Four point smoother specific to HPX grid. This smooths out the specific
        # type of aliasing that nearest neighbor and bilinear upsampling introduce
        # into zonally uniform signals
        self.smoother_kernel = torch.tensor(
            [[0.,1.,0.],
             [1.,0.,1.],
             [0.,1.,0.]]
        )
        # Normalize the kernel to sum to 1
        self.smoother_kernel = self.smoother_kernel / self.smoother_kernel.sum()
        self.smoother_kernel = self.smoother_kernel.unsqueeze(0).unsqueeze(0)  # shape (1,1,3,3)
        self.smoother_kernel = self.smoother_kernel.repeat((in_channels,1,1,1))

    def forward(self, x: th.Tensor) -> th.Tensor:
        self.smoother_kernel = self.smoother_kernel.to(device=x.device, dtype=x.dtype)

        # Interpolate, smooth, trim in order
        x = self.interp(x, scale_factor=self.scale_factor, mode=self.mode)

        x = torch.nn.functional.conv2d(
            x,
            self.smoother_kernel,
            padding=0,
            groups=self.in_channels
        )

        if self.trim_size > 0:
            x = x[..., self.trim_size:-self.trim_size, self.trim_size:-self.trim_size]

        return x
