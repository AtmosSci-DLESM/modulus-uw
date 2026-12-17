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
# ruff: noqa: E402
import os
import sys

script_path = os.path.abspath(__file__)
sys.path.append(os.path.join(os.path.dirname(script_path), ".."))

import common
import numpy as np
import pytest
import torch
from pytest_utils import import_or_fail


class MulX(torch.nn.Module):
    """Helper class that just multiplies the values of an input tensor"""

    def __init__(self, multiplier: int = 1):
        super(MulX, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        return x * self.multiplier


@import_or_fail("hydra")
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_HEALPixFoldFaces_initialization(device, pytestconfig):

    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixFoldFaces,
    )

    fold_func = HEALPixFoldFaces()
    assert isinstance(fold_func, HEALPixFoldFaces)


@import_or_fail("hydra")
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_HEALPixFoldFaces_forward(device, pytestconfig):

    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixFoldFaces,
    )

    fold_func = HEALPixFoldFaces()

    tensor_size = torch.randint(low=2, high=4, size=(5,)).tolist()
    output_size = (tensor_size[0] * tensor_size[1], *tensor_size[2:])
    invar = torch.ones(*tensor_size, device=device)

    outvar = fold_func(invar)
    assert outvar.shape == output_size

    fold_func = HEALPixFoldFaces(enable_nhwc=True)
    assert fold_func(invar).shape == outvar.shape
    assert fold_func(invar).stride() != outvar.stride()


@import_or_fail("hydra")
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_HEALPixUnfoldFaces_initialization(device, pytestconfig):
    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixUnfoldFaces,
    )

    unfold_func = HEALPixUnfoldFaces()
    assert isinstance(unfold_func, HEALPixUnfoldFaces)


@import_or_fail("hydra")
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_HEALPixUnfoldFaces_forward(device, pytestconfig):

    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixUnfoldFaces,
    )

    num_faces = 12
    unfold_func = HEALPixUnfoldFaces()

    tensor_size = torch.randint(low=1, high=4, size=(4,)).tolist()
    output_size = (tensor_size[0], num_faces, *tensor_size[1:])

    # first dim is B * num_faces
    tensor_size[0] *= num_faces
    invar = torch.ones(*tensor_size, device=device)

    outvar = unfold_func(invar)
    assert outvar.shape == output_size


HEALPixPadding_testdata = [
    ("cuda:0", 2),
    ("cuda:0", 3),
    ("cuda:0", 4),
    ("cpu", 2),
    ("cpu", 3),
    ("cpu", 4),
]


def _healpix_layer_forward_cases():
    """Param combos for test_HEALPixLayer_forward; earth2grid needs CUDA only."""
    cases = []
    for padding_mode in ("karlbauer", "isolatitude", "earth2grid"):
        for device in ("cuda:0", "cpu"):
            for multiplier in (2, 3, 4):
                if padding_mode == "earth2grid":
                    if device != "cuda:0" or not torch.cuda.is_available():
                        continue
                cases.append((padding_mode, device, multiplier))
    return cases


@import_or_fail("hydra")
@pytest.mark.parametrize("device,padding", HEALPixPadding_testdata)
def test_HEALPixPadding_initialization(device, padding, pytestconfig):

    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixPadding,
    )

    pad_func = HEALPixPadding(padding)
    assert isinstance(pad_func, HEALPixPadding)


@import_or_fail("hydra")
@pytest.mark.parametrize("device,padding", HEALPixPadding_testdata)
def test_HEALPixPadding_forward(device, padding, pytestconfig):

    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixPadding,
    )

    num_faces = 12  # standard for healpix
    batch_size = 2
    pad_func = HEALPixPadding(padding)

    # test invalid padding size
    with pytest.raises(
        ValueError, match=("invalid value for 'padding', expected int > 0 but got 0")
    ):
        pad_func = HEALPixPadding(0)

    hw_size = torch.randint(low=4, high=24, size=(1,)).tolist()
    c_size = torch.randint(low=3, high=7, size=(1,)).tolist()
    hw_size = np.asarray(hw_size + hw_size)

    # dims are B * F, C, H, W
    # F = 12, and H == W
    # HEALPixPadding expects a folded tensor so fold dims here
    tensor_size = (batch_size * num_faces, *c_size, *hw_size)
    invar = torch.rand(tensor_size, device=device)

    # Healpix adds the padding size to each side
    hw_padded_size = hw_size + (2 * padding)
    out_size = (batch_size * num_faces, *c_size, *hw_padded_size)

    outvar = pad_func(invar)
    assert outvar.shape == out_size


@import_or_fail("hydra")
def test_HEALPixLayer_isolatitude_requires_nside(pytestconfig):
    """Isolatitude padding needs nside to build gather indices."""
    from physicsnemo.models.dlwp_healpix_layers import HEALPixLayer

    with pytest.raises(ValueError, match="isolatitude"):
        HEALPixLayer(
            layer=torch.nn.Conv2d,
            hpx_padding_mode="isolatitude",
            in_channels=2,
            out_channels=2,
            kernel_size=3,
        )


@import_or_fail("hydra")
@pytest.mark.parametrize("padding_mode", ["karlbauer", "isolatitude", "earth2grid"])
@pytest.mark.parametrize("multiplier", [2, 3, 4])
def test_HEALPixLayer_initialization(padding_mode, multiplier, pytestconfig):
    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixLayer,
    )

    # MulX has no kernel_size, so HEALPixLayer assumes 3 and adds a 1-cell halo;
    # isolatitude padding needs nside for that halo (the other modes ignore it).
    layer = HEALPixLayer(
        layer=MulX,
        hpx_padding_mode=padding_mode,
        nside=16,
        multiplier=multiplier,
    )
    assert isinstance(layer, HEALPixLayer)


@import_or_fail("hydra")
@pytest.mark.parametrize(
    "padding_mode,device,multiplier",
    _healpix_layer_forward_cases(),
)
def test_HEALPixLayer_forward(padding_mode, device, multiplier, pytestconfig):

    from physicsnemo.models.dlwp_healpix_layers import (
        HEALPixLayer,
    )

    kernel_size = 3
    dilation = 2
    in_channels = 4
    out_channels = 8

    tensor_size = torch.randint(low=16, high=64, size=(1,)).tolist()
    tensor_size = [24, in_channels, *tensor_size, *tensor_size]
    invar = torch.rand(tensor_size, device=device)

    # A wrapped layer without kernel_size is treated as kernel 3: HEALPixLayer pads
    # a 1-cell halo from the neighbouring faces before calling it. Layers such as
    # SmoothedInterpolate rely on that halo, so MulX sees an (H+2, W+2) face and
    # its interior is the plain product.
    layer = HEALPixLayer(
        layer=MulX,
        hpx_padding_mode=padding_mode,
        nside=tensor_size[-1],
        multiplier=multiplier,
    )
    outvar = layer(invar)

    assert outvar.shape[-2:] == (tensor_size[-2] + 2, tensor_size[-1] + 2)
    assert common.compare_output(outvar[..., 1:-1, 1:-1], invar * multiplier)

    if padding_mode == "earth2grid" and (
        device != "cuda:0" or not torch.cuda.is_available()
    ):
        pytest.skip("earth2grid hpx_padding_mode requires a CUDA device")

    conv_kwargs = dict(
        layer=torch.nn.Conv2d,
        hpx_padding_mode=padding_mode,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        device=device,
        dilation=dilation,
        enable_nhwc=False,
    )
    if padding_mode == "isolatitude":
        conv_kwargs["nside"] = tensor_size[-1]

    layer = HEALPixLayer(**conv_kwargs)

    # size of the padding added by HEALPixLayer
    expected_shape = [24, out_channels, tensor_size[-1], tensor_size[-1]]
    expected_shape = torch.Size(expected_shape)

    assert expected_shape == layer(invar).shape

    del layer, outvar, invar
    torch.cuda.empty_cache()
