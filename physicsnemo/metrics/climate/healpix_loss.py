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

from typing import Sequence

import numpy as np
import torch as th
import xarray as xr

import earth2grid
from cuhpx import SHTCUDA, iSHTCUDA
from earth2grid.healpix import HEALPIX_PAD_XY, PixelOrder
from physicsnemo.models.dlwp_healpix_layers.healpix_paddings import make_hpx_padding_layer

"""
Custom dlwp compatible loss classes that allow for more sophisticated training optimization.

Each custom loss should inherit all methods of th.nn._Loss base class or subclasses thereof. 
Additionally, custom loss classes should define a setup function which receives the trainer object. 
The setup function should be used to move tensors to appropriate gpus and finalize configuration
of the loss calculation using information about the model (trainer.model) and trainer. Custom
losses should also redefine the forward function to contain a flag indicating whether or not to 
average output channels. This is used in the varible wise logging of validation loss by the trainer. 

"""


class BaseMSE(th.nn.MSELoss):
    """
    Base MSE class offers impementaion for basic MSE loss compatable with dlwp custom loss training
    """

    def __init__(
        self,
    ):
        """Constructer for BaseMSE"""
        super().__init__()
        self.device = None

    def setup(self, trainer):
        """
        Nothing to implement here
        """
        pass

    def forward(self, prediction, target, average_channels=True):
        """
        Forward pass of the base MSE class
        Tensors are expected to be in the shape [N, B, F, C, H, W]

        Parameters
        ----------
        prediction: torch.Tensor
            The prediction tensor
        target: torch.Tensor
            The target tensor
        average_channels: bool, optional
            whether the mean of the channels should be taken
        """
        if not (prediction.ndim == 6 and target.ndim == 6):
            raise AssertionError("Expected predictions to have 6 dimensions")

        d = ((target - prediction) ** 2).mean(dim=(0, 1, 2, 4, 5))
        if average_channels:
            return th.mean(d)
        else:
            return d


class WeightedMSE(th.nn.MSELoss):

    """
    Loss object that allows for user defined weighting of variables when calculating MSE
    """

    def __init__(
        self,
        weights: Sequence = [],
    ):
        """
        Parameters
        ----------
        weights: Sequence
            list of floats that determine weighting of variable loss, assumed to be
            in order consistent with order of model output channels
        """
        super().__init__()
        self.loss_weights = th.tensor(weights)
        self.device = None

    def setup(self, trainer):
        """
        pushes weights to cuda device
        """

        if len(trainer.output_variables) != len(self.loss_weights):
            raise ValueError("Length of outputs and loss_weights is not the same!")

        self.loss_weights = self.loss_weights.to(device=trainer.device)

    def forward(self, prediction, target, average_channels=True):
        """
        Forward pass of the WeightedMSE pass
        Tensors are expected to be in the shape [N, B, F, C, H, W]

        Parameters
        ----------
        prediction: torch.Tensor
            The prediction tensor
        target: torch.Tensor
            The target tensor
        average_channels: bool, optional
            whether the mean of the channels should be taken
        """
        if not (prediction.ndim == 6 and target.ndim == 6):
            raise AssertionError("Expected predictions to have 6 dimensions")

        d = ((target - prediction) ** 2).mean(dim=(0, 1, 2, 4, 5)) * self.loss_weights
        if average_channels:
            return th.mean(d)
        else:
            return d


class WeightedMSEPrecipPower(WeightedMSE):
    """``WeightedMSE`` with the precipitation channel's squared error weighted by rain rate.

    Each point of the precipitation channel is weighted by
    ``max(min_weight, (P / ref_precip) ** exponent)``, where ``P`` is the target
    precipitation in physical units (``max(0, t * std + mean)``). Heavy rain then
    counts more than drizzle, while the error itself stays in linear space.

    This is the log-space weight ``exp(b * t_log)`` of a log1p-normalized
    precipitation target written for a linearly normalized one: with
    ``t_log = (log1p(P / eps) - mu) / sigma`` it grows like ``P ** (b / sigma)``,
    so ``exponent = b / sigma``. Exponentiating a linearly normalized target
    instead would overflow for heavy rain.

    The weight depends only on the target, so no gradient flows through it.
    Under ``AdaptiveLossWeights`` the channel's mean weight is divided out with
    the rest of its loss scale, so the channel keeps its relative weight and
    only the split between wet and dry points changes.
    """

    def __init__(
        self,
        weights: Sequence = [],
        scaling=None,
        precip_var: str = "tp-6h",
        exponent: float = 0.44,
        ref_precip: float = 1.9e-5,
        min_weight: float = 0.15,
    ):
        """
        Parameters
        ----------
        weights: Sequence
            Per-channel loss weights, in model output order (as ``WeightedMSE``)
        scaling: Mapping
            Normalization statistics by variable name; ``scaling[precip_var]``
            needs ``mean`` and ``std`` to recover physical precipitation
        precip_var: str
            Name of the precipitation output channel
        exponent: float
            Power of the rain-rate weight
        ref_precip: float
            Precipitation (physical units) at which the weight is 1
        min_weight: float
            Lower bound on the weight, reached at dry and trace points
        """
        super().__init__(weights)
        if scaling is None or precip_var not in scaling:
            raise ValueError(f"scaling must give mean and std for {precip_var!r}")
        self.precip_var = str(precip_var)
        self.p_mean = float(scaling[precip_var]["mean"])
        self.p_std = float(scaling[precip_var]["std"])
        self.exponent = float(exponent)
        self.ref_precip = float(ref_precip)
        self.min_weight = float(min_weight)
        self.precip_idx = None

    def setup(self, trainer):
        super().setup(trainer)
        names = list(trainer.output_variables)
        if self.precip_var not in names:
            raise ValueError(
                f"precip_var {self.precip_var!r} is not a model output: {names}"
            )
        self.precip_idx = names.index(self.precip_var)

    def forward(self, prediction, target, average_channels=True):
        """
        Weighted MSE per channel. Tensors are expected to be in the shape [N, B, F, C, H, W]

        Parameters
        ----------
        prediction: torch.Tensor
            The prediction tensor
        target: torch.Tensor
            The target tensor
        average_channels: bool, optional
            whether the mean of the channels should be taken
        """
        if not (prediction.ndim == 6 and target.ndim == 6):
            raise AssertionError("Expected predictions to have 6 dimensions")
        i = self.precip_idx
        se = (target - prediction) ** 2
        precip = (target[:, :, :, i] * self.p_std + self.p_mean).clamp_min(0.0)
        weight = (precip / self.ref_precip).pow(self.exponent).clamp_min(self.min_weight)
        d = se.mean(dim=(0, 1, 2, 4, 5))
        d_precip = (se[:, :, :, i] * weight).mean()
        d = th.cat([d[:i], d_precip.reshape(1), d[i + 1 :]]) * self.loss_weights
        if average_channels:
            return th.mean(d)
        else:
            return d


class ConditionalWeightLoss( th.nn.MSELoss ):
    """
    Conditional loss for precipitation diagnostic model.
    (Total 6hr precipitation is the only output field.)
    """

    def __init__(
        self,
        weight=(0.01,1.0),
        b=None,
        w=1,
        ):
        """
        Parameters
        -----------
        weight: tuple of floats
            weight[0] is used when the target precipitation value is zero
            weight[1] is used for all non-zero precipitation
        b: float
            Exponential scaling factor used to define weighting curve for non-zero precip. weights
        w: float
            Final scaling factor applied to loss.
        """

        super().__init__()
        self.weight_zero = weight[0]
        self.weight_nonzero = weight[1]
        self.b = b
        self.device = None
        self.w = w

    def setup(self, trainer):
        self.b = th.tensor(self.b, device=trainer.device)
        self.w = th.tensor(self.w, device=trainer.device)

    def forward(self, prediction, target):
        """
        Computes the MSE of model prediction and applies weights for zero and non-zero precipitation cases.

        Parameters
        -----------
        prediction: torch.tensor
            The prediction tensor
        target: torch.Tensor
            The target tensor
        """
        weights_for_zero = th.ones_like(target) * self.weight_zero
        weights_for_nonzero = (th.ones_like(target) * self.weight_nonzero) * th.exp(self.b*target)
        weights = th.where(target > 0, weights_for_nonzero, weights_for_zero)
        loss = (th.mean(weights * (prediction - target) ** 2))*self.w
        return loss

class OceanMSE(th.nn.MSELoss):
    """
    Ocean MSE class offers impementaion for MSE loss weighted by a land-sea-mask field.
    """

    def __init__(
        self,
        lsm_file: str,
        open_dict: dict = {"engine": "zarr"},
        selection_dict: dict = {"channel_c": "lsm"},
    ):
        """
        Parameters
        ----------
        lsm_file: str
            land-sea-mask file
        open_dict: dict, optional
            dictionary that store land-sea-mask file information
        selection_dict: dict, optional
            dictionary that store channel selection information
        """
        super().__init__()
        self.device = None
        self.lsm_file = lsm_file
        self.lsm_ds = None
        self.open_dict = open_dict
        self.selection_dict = selection_dict
        self.lsm_tensor = None
        self.lsm_sum_calculated = False
        self.lsm_sum = None
        self.lsm_var_sum = None

    def setup(self, trainer):
        """
        reshape lsm and put on device
        """
        self.lsm_ds = xr.open_dataset(self.lsm_file, **self.open_dict).constants.sel(
            self.selection_dict
        )
        # 1-lsm gives the percentage of pixel that has ocean
        self.lsm_tensor = 1 - th.tensor(
            np.expand_dims(self.lsm_ds.values, (0, 2, 3))
        ).to(trainer.device)

    def forward(self, prediction, target, average_channels=True):

        if not self.lsm_sum_calculated:
            self.lsm_sum = th.broadcast_to(self.lsm_tensor, target.shape).sum()
            self.lsm_var_sum = th.broadcast_to(self.lsm_tensor, target.shape).sum(
                dim=(0, 1, 2, 4, 5)
            )
            self.lsm_sum_calculated = True
        # average weighted
        ocean_err = ((target - prediction) ** 2) * self.lsm_tensor
        ocean_mean_err = ocean_err.sum(dim=(0, 1, 2, 4, 5))
        if average_channels:
            return th.sum(ocean_mean_err) / self.lsm_sum
        else:
            return ocean_mean_err / self.lsm_var_sum


class WeightedOceanMSE(th.nn.MSELoss):
    """
    Ocean MSE class offers impementaion for MSE loss with:
    1) weighted by a land-sea-mask field.
    2) weighted by channel (e.g. sic more than sst)
    """

    def __init__(
        self,
        lsm_file: str,
        open_dict: dict = {"engine": "zarr"},
        selection_dict: dict = {"channel_c": "lsm"},
        weights: Sequence = [],
    ):
        """ """
        super().__init__()
        self.device = None
        self.lsm_file = lsm_file
        self.lsm_ds = None
        self.open_dict = open_dict
        self.selection_dict = selection_dict
        self.lsm_tensor = None
        self.lsm_sum_calculated = False
        self.lsm_sum = None
        self.lsm_var_sum = None
        self.loss_weights = th.tensor(weights)

    def setup(self, trainer):
        """
        reshape lsm and put on device
        pushes weights to cuda device
        """
        ### 1. OCEAN PREP ###
        self.lsm_ds = xr.open_dataset(self.lsm_file, **self.open_dict).constants.sel(
            self.selection_dict
        )
        # 1-lsm gives the percentage of pixel that has ocean
        self.lsm_tensor = 1 - th.tensor(
            np.expand_dims(self.lsm_ds.values, (0, 2, 3))
        ).to(trainer.device)

        ### 2. WEIGHTS PREP ###

        if not len(trainer.output_variables) == len(self.loss_weights):
            raise ValueError("Length of outputs and loss_weights is not the same!")

        self.loss_weights = self.loss_weights.to(device=trainer.device)

    def forward(self, prediction, target, average_channels=True):

        if not self.lsm_sum_calculated:
            self.lsm_sum = th.broadcast_to(self.lsm_tensor, target.shape).sum()
            self.lsm_var_sum = th.broadcast_to(self.lsm_tensor, target.shape).sum(
                dim=(0, 1, 2, 4, 5)
            )
            self.lsm_sum_calculated = True
        # average weighted
        ocean_err = ((target - prediction) ** 2) * self.lsm_tensor
        ocean_mean_err = ocean_err.sum(dim=(0, 1, 2, 4, 5))
        ocean_mean_err = ocean_mean_err * self.loss_weights

        if average_channels:
            return th.sum(ocean_mean_err) / self.lsm_sum
        else:
            return ocean_mean_err / self.lsm_var_sum

class WeightedCRPSLoss(th.nn.MSELoss):

    """
    Probabilistic loss function that allows for user defined weighting of variables when calculating CRPS.

    With ``n_members=1`` the pairwise spread term is undefined and the loss
    collapses to weighted MAE (absolute error), analogous to CRPS→MAE.
    """

    def __init__(
        self,
        weights: Sequence = [],
        n_members: int = 2,
        alpha: float = 0.95,
        mean_penalty: float = 0.0,
        lsm_file: str = None,
        open_dict: dict = {"engine": "zarr"},
        selection_dict: dict = {"channel_c": "land_sea_mask"},
        multiscale: float = 0.0,
        masked_processing: bool = False,
    ):
        """
        Parameters
        ----------
        weights: Sequence
            list of floats that determine weighting of variable loss, assumed to be
            in order consistent with order of model output channels
        n_members: int
            number of ensemble members in the model output. ``1`` selects the
            MAE collapse (skill term only; no ensemble-spread term).
        alpha: float
            hyperparamter for approximating fair CRPS loss. between 0 and 1, 1 corresponds to a fair CRPS loss.
        mean_penalty: float
            weight for the penalty constraining the global mean of the ensemble to be close to the target mean
            if 0, no penalty is applied
        lsm_file: str
            land-sea-mask file
        open_dict: dict, optional
            dictionary that store land-sea-mask file information
        selection_dict: dict, optional
            dictionary that store channel selection information
        multiscale: float, optional
            weight for the multiscale CRPS loss. Default is 0, no multiscale loss is applied.
        masked_processing: bool, optional
            whether masked pixels should be excluded from the processing. Default is False, no masked processing is applied.
        """
        super().__init__()
        self.loss_weights = th.tensor(weights)
        if n_members < 1:
            raise ValueError("n_members must be at least 1")
        self.n_members = n_members
        self.device = None
        self.mean_penalty = mean_penalty
        self.multiscale = multiscale
        self.scales = [4, 16, 32]
        self.masked_processing = masked_processing

        if lsm_file is not None:
            self.lsm_ds = xr.open_dataset(lsm_file, **open_dict).constants.sel(selection_dict)
            self.lsm_tensor = 1 - th.tensor(np.expand_dims(self.lsm_ds.values, (0, 2, 3)))
        else:
            self.lsm_tensor = th.ones(1, 1, 1, 1, 1, 1) # Spoof the tensor dimensions for broadcasting

        # Almost-fair pairwise coeffs are unused for n=1 (MAE).
        # See https://arxiv.org/html/2412.15832v1 for n>=2.
        if n_members == 1:
            self.coeff_eps = 1.0
            self.averaging_coeff = 1.0
            self.diag_mask = th.zeros(1, 1)
        else:
            self.coeff_eps = 1 - ((1 - alpha) / n_members)
            self.averaging_coeff = 1 / (2 * n_members * (n_members - 1))
            self.diag_mask = th.ones(self.n_members, self.n_members) - th.eye(
                self.n_members
            )

        # For n>2, will use pairwise distance to copmute [NxN] distance matrix
        # Diagonal elements of (prediciton - target) matrix are zeroed out to avoid double counting
        self.pdist = th.nn.PairwiseDistance(p=1)

    def setup(self, trainer):
        """
        pushes constants to cuda device
        """

        if len(trainer.output_variables) != len(self.loss_weights):
            raise ValueError("Length of outputs and loss_weights is not the same!")

        self.loss_weights = self.loss_weights.to(device=trainer.device)
        self.averaging_coeff = th.tensor(self.averaging_coeff, device=trainer.device)
        self.coeff_eps = th.tensor(self.coeff_eps, device=trainer.device)
        self.pdist = self.pdist.to(device=trainer.device)
        self.diag_mask = self.diag_mask.to(device=trainer.device)   
        self.lsm_tensor = self.lsm_tensor.to(device=trainer.device)

    def _1member_mae(self, prediction, target, lsm_tensor):
        """n=1 skill-only path: weighted absolute error [B, F, T, C, H, W]."""
        mae = th.abs(prediction.squeeze(0) - target)
        mae *= lsm_tensor
        return mae

    def _2member_crps(self, prediction, target, lsm_tensor):
        diff_target = th.abs(prediction - target.unsqueeze(0)).sum(dim=0) # [B, F, T, C, H, W]
        diff_ensemble = th.abs(prediction[0] - prediction[1]) # [B, F, T, C, H, W]
        # n=2 collapsed path; 2 * averaging_coeff matches the pairwise (i≠j) reduction
        crps = 2 * self.averaging_coeff * (diff_target - self.coeff_eps * diff_ensemble)  # [B, F, T, C, H, W]
        crps *= lsm_tensor
        return crps

    def _pool(self, tensor, scale):
        shape = tensor.shape
        h, w = shape[-2:]
        pooled = th.nn.functional.avg_pool2d(tensor.reshape(shape[0], -1, h, w), scale, scale)
        return pooled.reshape(*shape[:-2], h//scale, w//scale)

    def _masked_pool(self, tensor, scale, mask):
        """
        Pools a tensor while excluding masked pixels
        
        Parameters
        ----------
        tensor: torch.Tensor
            The tensor to pool
        scale: int
            The scale factor for the pooling
        mask: torch.Tensor
            The mask to apply to the tensor, masked should only contain 1s and 0s

        Returns
        -------
        torch.Tensor
            The pooled tensor
        torch.Tensor
            The pooled mask
        """
        # Apply the mask to the tensor
        masked_values = tensor * mask

        # Compute the non-masked values for the pooled tensor
        pooled_values = self._pool(masked_values, scale)

        # pool the mask to use as a weight for the pooled tensor
        pooled_mask = self._pool(mask, scale)

        pooled_tensor = pooled_values / (pooled_mask + 1e-8) # Avoid division by zero
        return pooled_tensor, pooled_mask

    def forward(self, prediction, target, average_channels=True):
        """
        Forward pass of the WeightedCRPSLoss 
        Computes the CRPS loss for the model prediction and target.

        Parameters
        ----------
        prediction: torch.Tensor
            The prediction tensor shape [Cond*B, F, T, C, H, W] where Cond is the number of ensemble members
        target: torch.Tensor
            The target tensor shape [B, F, T, C, H, W]
        average_channels: bool, optional
            whether the mean of the channels should be taken
        """
        
        # Unfold ensemble dimension from batch dimension to have shape [Cond, B, F, T, C, H, W]
        b, f, t, c, h, w = target.shape
        prediction = prediction.view(self.n_members, b, f, t, c, h, w)

        # checks for dimensions 
        if not prediction.shape[1:] == target.shape:
            raise ValueError(f"Shape of prediction should match shape of target along non-ensemble dimensions, got {prediction.shape} and {target.shape}")
    
        if not prediction.shape[0] == self.n_members:
            raise ValueError(f"Shape of prediction should have ensemble dimension of size {self.n_members}, got {prediction.shape[0]}")

        n = self.n_members
        
        # Manual Cast
        prediction = prediction.to(th.float32)
        target = target.to(th.float32)
        
        # Apply channel weights across channel dims
        prediction = prediction * self.loss_weights[None, None, None, None, :, None, None]
        target = target * self.loss_weights[None, None, None, :, None, None]

        if n == 1:
            # Skill-only MAE collapse (no pairwise spread)
            mae = self._1member_mae(prediction, target, self.lsm_tensor)

            if average_channels:
                loss = mae.mean()
            else:
                loss = mae.mean(dim=(0, 1, 2, 4, 5))

            if self.mean_penalty > 0:
                if self.masked_processing and self.lsm_tensor.numel() > 1:
                    valid_pixels = self.lsm_tensor.numel()
                else:
                    valid_pixels = f * h * w

                prediction_count = n * b * t * valid_pixels
                target_count = b * t * valid_pixels
                ens_global_means = (prediction * self.lsm_tensor).sum(
                    dim=(0, 1, 2, 3, 5, 6)
                ) / prediction_count
                target_global_means = (target * self.lsm_tensor).sum(
                    dim=(0, 1, 2, 4, 5)
                ) / target_count

                bias_penalty = self.mean_penalty * th.abs(
                    ens_global_means - target_global_means
                )
                if average_channels:
                    loss += bias_penalty.mean()
                else:
                    loss += bias_penalty

            if self.multiscale > 0.0:
                mae_scales = 0
                for scale in self.scales:
                    if self.masked_processing and self.lsm_tensor.numel() > 1:
                        masked_pred, masked_lsm = self._masked_pool(
                            prediction, scale, self.lsm_tensor
                        )
                        masked_tar, _ = self._masked_pool(
                            target, scale, self.lsm_tensor
                        )
                        mae_scale = self._1member_mae(
                            masked_pred, masked_tar, masked_lsm
                        )
                    else:
                        pred = self._pool(prediction, scale)
                        tar = self._pool(target, scale)
                        lsm = self._pool(self.lsm_tensor, scale)
                        mae_scale = self._1member_mae(pred, tar, lsm)

                    if average_channels:
                        mae_scale = mae_scale.mean()
                    else:
                        mae_scale = mae_scale.mean(dim=(0, 1, 2, 4, 5))
                    mae_scales += mae_scale

                mae_scales = mae_scales / len(self.scales)
                loss += self.multiscale * mae_scales

            return loss

        if n == 2:
            # Use faster explicit implementation
            crps = self._2member_crps(prediction, target, self.lsm_tensor)

            if average_channels:
                loss = crps.mean()
            else:
                loss = crps.mean(dim=(0, 1, 2, 4, 5))

            if self.mean_penalty > 0:
                # the fraction of valid pixels in land sea mask
                if self.masked_processing and self.lsm_tensor.numel() > 1:
                    valid_pixels = self.lsm_tensor.numel()
                else:
                    valid_pixels = f * h * w
                
                prediction_count = n * b * t * valid_pixels
                target_count = b * t * valid_pixels
                ens_global_means = (prediction * self.lsm_tensor).sum(dim=(0, 1, 2, 3, 5, 6)) / prediction_count
                target_global_means = (target * self.lsm_tensor).sum(dim=(0, 1, 2, 4, 5)) / target_count

                bias_penalty = self.mean_penalty * th.abs(ens_global_means - target_global_means)
                if average_channels:
                    loss += bias_penalty.mean()
                else:
                    loss += bias_penalty

            # spatial multiscale loss
            if self.multiscale > 0.:
                crps_scales = 0
                for scale in self.scales:
                    if self.masked_processing and self.lsm_tensor.numel() > 1:
                        masked_pred, masked_lsm = self._masked_pool(prediction, scale, self.lsm_tensor)
                        masked_tar, _ = self._masked_pool(target, scale, self.lsm_tensor)
                        crps_scale = self._2member_crps(masked_pred, masked_tar, masked_lsm)
                    else:
                        pred, tar, lsm = self._pool(prediction, scale), self._pool(target, scale), self._pool(self.lsm_tensor, scale)
                        crps_scale = self._2member_crps(pred, tar, lsm)

                    if average_channels:
                        crps_scale = crps_scale.mean()
                    else:
                        crps_scale = crps_scale.mean(dim=(0, 1, 2, 4, 5))
                    crps_scales += crps_scale

                crps_scales = crps_scales / len(self.scales)
                loss += self.multiscale * crps_scales
                
            return loss
        else:
            # Do mean penalty
            bias_penalty = 0
            if self.mean_penalty > 0:
                # the fraction of valid pixels in land sea mask
                if self.masked_processing and self.lsm_tensor.numel() > 1:
                    valid_pixels = self.lsm_tensor.numel()
                else:
                    valid_pixels = f * h * w
                
                prediction_count = n * b * t * valid_pixels
                target_count = b * t * valid_pixels
                ens_global_means = (prediction * self.lsm_tensor).sum(dim=(0, 1, 2, 3, 5, 6)) / prediction_count
                target_global_means = (target * self.lsm_tensor).sum(dim=(0, 1, 2, 4, 5)) / target_count

                bias_penalty = self.mean_penalty * th.abs(ens_global_means - target_global_means)
                if average_channels:
                    bias_penalty = bias_penalty.mean()

            # zero out land and determine number of valid pixels
            if self.masked_processing and self.lsm_tensor.numel() > 1:
                prediction = prediction * self.lsm_tensor
                target = target * self.lsm_tensor
                valid_pixels = b * t * self.lsm_tensor.sum()
            else:
                valid_pixels = b * f * t * h * w

            # Use pairwise distance method
            if not average_channels:
                # Move channels to first dimension and exclude that dimension from the reductions           
                prediction = prediction.permute(4, 0, 1, 2, 3, 5, 6) # [C, Cond, B, F, T, H, W]
                target = target.permute(3, 0, 1, 2, 4, 5) # [C, B, F, T, H, W]

                prediction = prediction.reshape(c, n, -1) # [C, Cond, ...]
                target = target.unsqueeze(1).reshape(c, 1, -1) # [C, 1, ...] (second dim will broadcast across ensemble)

                diff = self.pdist(prediction, target) # [C, Cond]
                dist_matrix = self.pdist(prediction.unsqueeze(1), prediction.unsqueeze(2))  # [C, Cond, Cond]
                
                diff_terms = self.diag_mask[None, ...] * (diff.unsqueeze(1) + diff.unsqueeze(2)) # [C, Cond, Cond], diagonal elements zeroed out
                crps = self.averaging_coeff * (diff_terms - self.coeff_eps * dist_matrix).sum(dim=(1,2))/valid_pixels
            else:
                prediction = prediction.reshape(n, -1)
                target = target.unsqueeze(0).reshape(1, -1) # [1, ...] (first dim will broadcast across ensemble)
                diff = self.pdist(prediction, target) # [Cond]
                dist_matrix = self.pdist(prediction.unsqueeze(1), prediction.unsqueeze(0))  # [Cond, Cond] 

                diff_terms = self.diag_mask * (diff.unsqueeze(0) + diff.unsqueeze(1)) # [Cond, Cond], diagonal elements zeroed out
                crps = self.averaging_coeff * (diff_terms - self.coeff_eps * dist_matrix).sum()/valid_pixels

            return crps + bias_penalty


class WeightedCRPSLossSpectral(th.nn.MSELoss):

    """
    Probabilistic loss function that allows for user defined weighting of variables when calculating CRPS.
    """

    def __init__(
        self,
        weights: Sequence = [],
        n_members: int = 2,
        alpha: float = 0.95,
        lambda_spec: float = 0.1,
        nside: int = 64,
        lmax: int = 3*64 - 1,
        mmax: int = 3*64 - 1,
        multiscale: float = 0.0,
        lsm_file: str = None,
        open_dict: dict = {"engine": "zarr"},
        selection_dict: dict = {"channel_c": "land_sea_mask"},
    ):
        """
        Parameters
        ----------
        weights: Sequence
            list of floats that determine weighting of variable loss, assumed to be
            in order consistent with order of model output channels
        n_members: int
            number of ensemble members in the model output
        alpha: float
            hyperparamter for approximating fair CRPS loss. between 0 and 1, 1 corresponds to a fair CRPS loss.
        lambda_spec: float
            weight for the spectral loss. Default is 0, no spectral loss is applied.
        nside: int
            nside for the HEALPix grid. Default is 64.
        lmax: int
            lmax for the SHT. Default is 3*nside - 1.
        mmax: int
            mmax for the SHT. Default is 3*nside - 1.
        multiscale: float, optional
            weight for the multiscale loss. Default is 0, no multiscale loss is applied.
        lsm_file: str
            path to the lsm file. Default is None, no lsm is applied.
        open_dict: dict
            dictionary of keyword arguments for xarray.open_dataset. Default is {"engine": "zarr"}.
        selection_dict: dict
            dictionary of keyword arguments for xarray.open_dataset. Default is {"channel_c": "land_sea_mask"}.
        """
        super().__init__()
        self.loss_weights = th.tensor(weights)
        self.n_members = n_members
        self.device = None
        self.lambda_spec = lambda_spec
        self.multiscale = multiscale

        # Parameters for "almost fair CRPS" loss. See https://arxiv.org/html/2412.15832v1
        self.coeff_eps = 1 - ((1-alpha) / (n_members))
        self.averaging_coeff = 1 / (2* n_members * (n_members - 1))

        # SHT utils: transform, grid reordering, output indexing
        self.lmax = lmax
        self.mmax = mmax
        self.nside = nside
        self.sht = SHTCUDA(nside=nside, lmax=lmax, mmax=mmax, quad_weights='ring')
        src_grid = earth2grid.healpix.Grid(level=int(np.log2(nside)), pixel_order=HEALPIX_PAD_XY)
        tar_grid = earth2grid.healpix.Grid(level=int(np.log2(nside)), pixel_order=PixelOrder.RING)
        self.reorder_to_ring = earth2grid.get_regridder(src_grid, tar_grid).to(th.float32)
        if self.multiscale > 0:
            self.scales = [200, 400, 800, 1600] # in units of km
            self.isht = iSHTCUDA(nside=nside, lmax=lmax, mmax=mmax, quad_weights='ring')
            self.reorder_from_ring = earth2grid.get_regridder(tar_grid, src_grid).to(th.float32)

        self.lsm_file = lsm_file
        if lsm_file is not None:
            self.lsm_ds = xr.open_dataset(lsm_file, **open_dict).constants.sel(selection_dict)
            self.lsm_tensor = 1 - th.tensor(np.expand_dims(self.lsm_ds.values, (0, 2, 3)))
        else:
            self.lsm_tensor = th.ones(1, 1, 1, 1, 1, 1) # Spoof the tensor dimensions for broadcasting

        # For n>2, will use pairwise distance to copmute [NxN] distance matrix
        # Diagonal elements of (prediciton - target) matrix are zeroed out to avoid double counting
        self.pdist = th.nn.PairwiseDistance(p=1)
        self.diag_mask = th.ones(self.n_members, self.n_members) - th.eye(self.n_members) # Mask to zero out diagonal elements


    def setup(self, trainer):
        """
        pushes constants to cuda device
        """

        if len(trainer.output_variables) != len(self.loss_weights):
            raise ValueError("Length of outputs and loss_weights is not the same!")

        self.loss_weights = self.loss_weights.to(device=trainer.device)
        self.averaging_coeff = th.tensor(self.averaging_coeff, device=trainer.device)
        self.coeff_eps = th.tensor(self.coeff_eps, device=trainer.device)
        self.reorder_to_ring = self.reorder_to_ring.to(device=trainer.device)
        self.sht = self.sht.to(device=trainer.device)
        self.pdist = self.pdist.to(device=trainer.device)
        self.diag_mask = self.diag_mask.to(device=trainer.device)

        if self.multiscale > 0:
            self.isht = self.isht.to(device=trainer.device)
            self.reorder_from_ring = self.reorder_from_ring.to(device=trainer.device)
        if self.lsm_file is not None:
            self.lsm_tensor = self.lsm_tensor.to(device=trainer.device)

    def _apply_sht(self, x, face_dim, return_abs=True):
        """Apply SHT to a tensor
        Reshape to [..., F*H*W], reorder to ring, apply SHT
        If return_abs is True, return the absolute value of the SHT (real**2 + imag**2)

        Parameters
        ----------
        x: torch.Tensor
            The tensor to apply SHT to
        face_dim: int
            The dimension of the tensor corrsponding to HEALPix faces
        return_abs: bool, optional
            Whether to return the absolute value of the SHT (real**2 + imag**2)
        """
        x = th.movedim(x, face_dim, -3)
        if x.shape[-3:] != (12, self.nside, self.nside):
            raise ValueError(f"Shape of input tensor should be [..., F, ..., H, W] with F in position {face_dim}, got {x.shape}")
        
        x = x.reshape(*x.shape[:-3], -1)
        x = self.reorder_to_ring(x.contiguous()) # contiguous needed for channels first format in validation loop
        x = self.sht(x)
        if return_abs:
            x = x.real ** 2 + x.imag ** 2
        return x

    def _apply_isht(self, x, face_dim):
        """Apply inverse SHT to a tensor shape [..., l, m]
        Inverse transform, reorder from ring, Reshape to [..., F, H, W], move face dim appropriately
        """

        x = self.isht(x) # [..., l, m] -> [..., F*H*W]
        x = self.reorder_from_ring(x)
        x = x.reshape(*x.shape[:-1], 12, self.nside, self.nside) # [..., F*H*W] -> [..., F, H, W]
        x = th.movedim(x, -3, face_dim) # [..., F, H, W] -> [..., F, ..., H, W]
        return x

    def _l_filter(self, scale, device="cuda"):
        """Return a spherical gaussian filter of scale `scale` (in units of km)
        """
        scale_radians  = scale / 6371.0
        ell = th.arange(self.lmax, device=device, dtype=th.float32)
        return th.exp(-0.5* ell * (ell + 1) * (scale_radians ** 2))

    def forward(self, prediction, target, average_channels=True):
        """
        Forward pass of the WeightedCRPSLoss 
        Computes the CRPS loss for the model prediction and target.

        Parameters
        ----------
        prediction: torch.Tensor
            The prediction tensor shape [Cond*B, F, T, C, H, W] where Cond is the number of ensemble members
        target: torch.Tensor
            The target tensor shape [B, F, T, C, H, W]
        average_channels: bool, optional
            whether the mean of the channels should be taken
        """
        
        # Unfold ensemble dimension from batch dimension to have shape [Cond, B, F, T, C, H, W]
        b, f, t, c, h, w = target.shape
        prediction = prediction.view(self.n_members, b, f, t, c, h, w)

        # checks for dimensions 
        if not prediction.shape[1:] == target.shape:
            raise ValueError(f"Shape of prediction should match shape of target along non-ensemble dimensions, got {prediction.shape} and {target.shape}")
    
        if not prediction.shape[0] == self.n_members:
            raise ValueError(f"Shape of prediction should have ensemble dimension of size {self.n_members}, got {prediction.shape[0]}")

        n = self.n_members

        # Manual cast
        prediction = prediction.to(th.float32)
        target = target.to(th.float32)

        # Apply channel weights across channel dims
        prediction = prediction * self.loss_weights[None, None, None, None, :, None, None]
        target = target * self.loss_weights[None, None, None, :, None, None]

        if n == 2:
            # Use faster explicit implementation
            diff_target = th.abs(prediction - target.unsqueeze(0)).sum(dim=0) # [B, F, T, C, H, W]
            diff_ensemble = th.abs(prediction[0] - prediction[1]) # [B, F, T, C, H, W]
            # n=2 collapsed path; 2 * averaging_coeff matches the pairwise (i≠j) reduction
            crps = 2 * self.averaging_coeff * (diff_target - self.coeff_eps * diff_ensemble)  # [B, F, T, C, H, W]

            if average_channels:
                loss = crps.mean()
            else:
                loss = crps.mean(dim=(0, 1, 2, 4, 5))

            if self.lambda_spec > 0:

                with th.cuda.amp.autocast(enabled=False):
                    # # Reorder predictions: [N, B, F, T, C, H, W] -> [N, B, T, C, F*H*W]
                    # pred_ring = self.reorder_to_ring(prediction.permute(0, 1, 3, 4, 2, 5, 6).reshape(n, b, t, c, f*h*w))

                    # # Reorder targets: [B, F, T, C, H, W] -> [B, T, C, F*H*W]
                    # tar_ring = self.reorder_to_ring(target.permute(0, 2, 3, 1, 4, 5).reshape(b, t, c, f*h*w))

                    # # Compute SHT of predictions and targets
                    # sht_pred = self.sht(pred_ring) # [N, B, T, C, l, m]
                    # sht_tar = self.sht(tar_ring) # [B, T, C, l, m]
                    # sht_pred = sht_pred.real ** 2 + sht_pred.imag ** 2
                    # sht_tar = sht_tar.real ** 2 + sht_tar.imag ** 2

                    sht_pred = self._apply_sht(prediction, face_dim=2, return_abs=True)
                    sht_tar = self._apply_sht(target, face_dim=1, return_abs=True)

                    diff_sht_target = th.abs(sht_pred - sht_tar.unsqueeze(0)).sum(dim=(0, 4, 5)) # [B, T, C]
                    diff_sht_ensemble = th.abs(sht_pred[0] - sht_pred[1]).sum(dim=(-1,-2)) # [B, T, C] 
                    crps_sht = 2 * self.averaging_coeff * (diff_sht_target - self.coeff_eps * diff_sht_ensemble)  # [B, T, C]

                    # Compute spectral afCRPS
                    if average_channels:
                        spec_loss = crps_sht.mean()
                    else:
                        spec_loss = crps_sht.mean(dim=(0, 1))

                loss += self.lambda_spec * spec_loss
            
            if self.multiscale > 0:
                for scale in self.scales:
                    l_filter = self._l_filter(scale, device=prediction.device)
                    with th.cuda.amp.autocast(enabled=False):
                        sht_pred= self._apply_sht(prediction, face_dim=2, return_abs=False)
                        sht_tar = self._apply_sht(target, face_dim=1, return_abs=False)

                        l_filter_pred = l_filter[None, None, None, None, :, None] # [1, 1, 1, 1, lmax, 1]
                        l_filter_tar = l_filter[None, None, None, :, None] # [1, 1, 1, lmax, 1]

                        pred_smooth = self._apply_isht(l_filter_pred * sht_pred, face_dim=2)
                        tar_smooth = self._apply_isht(l_filter_tar * sht_tar, face_dim=1)

                        diff_target = th.abs(pred_smooth - tar_smooth.unsqueeze(0)).sum(dim=0) # [B, F, T, C, H, W]
                        diff_ensemble = th.abs(pred_smooth[0] - pred_smooth[1]) # [B, F, T, C, H, W]
                        crps = 2 * self.averaging_coeff * (diff_target - self.coeff_eps * diff_ensemble)  # [B, F, T, C, H, W]

                        crps *= self.lsm_tensor

                        if average_channels:
                            loss += self.multiscale * crps.mean()
                        else:
                            loss += self.multiscale * crps.mean(dim=(0, 1, 2, 4, 5))
                        
            return loss
        
        else:
            # Use pairwise distance method
            if not average_channels:
                # Move channels to first dimension and exclude that dimension from the reductions           
                prediction = prediction.permute(4, 0, 1, 2, 3, 5, 6) # [C, Cond, B, F, T, H, W]
                target = target.permute(3, 0, 1, 2, 4, 5) # [C, B, F, T, H, W]

                pred = prediction.reshape(c, n, -1) # [C, Cond, ...]
                tar = target.unsqueeze(1).reshape(c, 1, -1) # [C, 1, ...] (second dim will broadcast across ensemble)

                diff = self.pdist(pred, tar) # [C, Cond]
                dist_matrix = self.pdist(pred.unsqueeze(1), pred.unsqueeze(2))  # [C, Cond, Cond]
                
                diff_terms = self.diag_mask[None, ...] * (diff.unsqueeze(1) + diff.unsqueeze(2)) # [C, Cond, Cond], diagonal elements zeroed out
                loss = self.averaging_coeff * (diff_terms - self.coeff_eps * dist_matrix).sum(dim=(1,2))/(b*f*t*h*w)

                if self.lambda_spec > 0:
                    with th.cuda.amp.autocast(enabled=False):
                        # # Reorder predictions: [C, Cond, B, F, T, H, W] -> [C, Cond, B, T, F*H*W]
                        # pred_ring = self.reorder_to_ring(prediction.permute(0, 1, 2, 4, 3, 5, 6).reshape(c, n, b, t, f*h*w))

                        # # Reorder targets: [C, B, F, T, H, W] -> [C, B, T, F*H*W]
                        # tar_ring = self.reorder_to_ring(target.permute(0, 1, 3, 2, 4, 5).reshape(c, b, t, f*h*w))

                        # # Compute SHT of predictions and targets
                        # sht_pred = self.sht(pred_ring).reshape(c, n, -1) # [C, Cond, B, T, l, m] -> [C, Cond, ...]
                        # sht_tar = self.sht(tar_ring).unsqueeze(1).reshape(c, 1, -1) # [C, B, T, l, m] -> [C, 1, ...] (second dim will broadcast across ensemble)
                        # sht_pred = sht_pred.real ** 2 + sht_pred.imag ** 2
                        # sht_tar = sht_tar.real ** 2 + sht_tar.imag ** 2

                        sht_pred = self._apply_sht(prediction, face_dim=3, return_abs=True).reshape(c, n, -1)
                        sht_tar = self._apply_sht(target, face_dim=2, return_abs=True).unsqueeze(1).reshape(c, 1, -1)

                        diff = self.pdist(sht_pred, sht_tar) # [C, Cond]
                        dist_matrix = self.pdist(sht_pred.unsqueeze(1), sht_pred.unsqueeze(2))  # [C, Cond, Cond]
                        
                        diff_terms = self.diag_mask[None, ...] * (diff.unsqueeze(1) + diff.unsqueeze(2)) # [C, Cond, Cond], diagonal elements zeroed out
                        loss += self.lambda_spec * self.averaging_coeff * (diff_terms - self.coeff_eps * dist_matrix).sum(dim=(1,2))/(b*t*self.lmax*self.mmax)

            else:
                pred = prediction.reshape(n, -1)
                tar = target.unsqueeze(0).reshape(1, -1) # [1, ...] (first dim will broadcast across ensemble)
                diff = self.pdist(pred, tar) # [Cond]
                dist_matrix = self.pdist(pred.unsqueeze(1), pred.unsqueeze(0))  # [Cond, Cond] 

                diff_terms = self.diag_mask * (diff.unsqueeze(0) + diff.unsqueeze(1)) # [Cond, Cond], diagonal elements zeroed out
                loss = self.averaging_coeff * (diff_terms - self.coeff_eps * dist_matrix).sum()/(b*f*c*t*h*w)

                if self.lambda_spec > 0:
                    with th.cuda.amp.autocast(enabled=False):
                        # # Reorder predictions: [Cond, B, F, T, C, H, W] -> [Cond, B, T, C, F*H*W]
                        # pred_ring = self.reorder_to_ring(prediction.permute(0, 1, 3, 4, 2, 5, 6).reshape(n, b, t, c, f*h*w))

                        # # Reorder targets: [B, F, T, C, H, W] -> [B, T, C, F*H*W]
                        # tar_ring = self.reorder_to_ring(target.permute(0, 2, 3, 1, 4, 5).reshape(b, t, c, f*h*w))

                        # # Compute SHT of predictions and targets
                        # sht_pred = self.sht(pred_ring).reshape(n, -1) # [Cond, B, T, C, l, m] -> [Cond, ...]
                        # sht_tar = self.sht(tar_ring).unsqueeze(0).reshape(1, -1) # [B, T, C, l, m] -> [1, ...] (first dim will broadcast across ensemble)
                        # sht_pred = sht_pred.real ** 2 + sht_pred.imag ** 2
                        # sht_tar = sht_tar.real ** 2 + sht_tar.imag ** 2
                        sht_pred = self._apply_sht(prediction, face_dim=2, return_abs=True).reshape(n, -1)
                        sht_tar = self._apply_sht(target, face_dim=1, return_abs=True).unsqueeze(0).reshape(1, -1)

                        diff = self.pdist(sht_pred, sht_tar) # [Cond]
                        dist_matrix = self.pdist(sht_pred.unsqueeze(1), sht_pred.unsqueeze(0))  # [Cond, Cond] 
                        
                        diff_terms = self.diag_mask * (diff.unsqueeze(0) + diff.unsqueeze(1)) # [Cond, Cond], diagonal elements zeroed out
                        loss += self.lambda_spec * self.averaging_coeff * (diff_terms - self.coeff_eps * dist_matrix).sum()/(b*t*self.lmax*self.mmax)

            return loss
        

class SpreadSkillRatioLoss(th.nn.MSELoss):
    """
    Ensemble spread-skill ratio loss with optional channel weighting.
    Spread is the ensemble standard deviation and skill is RMSE of the
    ensemble mean against the target.
    """

    def __init__(
        self,
        weights: Sequence = [],
        eps: float = 1e-6,
        return_components: bool = False,
    ):
        super().__init__()
        self.loss_weights = th.tensor(weights)
        self.eps = eps
        self.return_components = return_components
        self.device = None

    def setup(self, trainer):
        """
        Pushes channel weights to model device.
        """
        if len(trainer.output_variables) != len(self.loss_weights):
            raise ValueError("Length of outputs and loss_weights is not the same!")
        self.loss_weights = self.loss_weights.to(device=trainer.device)

    def forward(self, prediction, target, average_channels=True):
        """
        Forward pass of the SpreadSkillRatioLoss.

        Parameters
        ----------
        prediction: torch.Tensor
            Prediction tensor with shape [Cond*B, F, T, C, H, W], where Cond is ensemble size.
        target: torch.Tensor
            Target tensor with shape [B, F, T, C, H, W].
        average_channels: bool, optional
            Whether to return mean across channels (scalar) or per-channel values.
        """
        b, f, t, c, h, w = target.shape
        if prediction.shape[0] % b != 0:
            raise ValueError(
                f"Leading prediction dimension must be divisible by batch size. "
                f"Got prediction.shape[0]={prediction.shape[0]} and batch={b}"
            )
        n_members = prediction.shape[0] // b
        if n_members < 2:
            raise ValueError(
                f"Inferred ensemble size must be at least 2 for spread-skill ratio loss, got {n_members}"
            )
        prediction = prediction.view(n_members, b, f, t, c, h, w)

        if prediction.shape[1:] != target.shape:
            raise ValueError(
                f"Shape of prediction should match shape of target along non-ensemble dimensions, "
                f"got {prediction.shape} and {target.shape}"
            )

        prediction = prediction.to(th.float32)
        target = target.to(th.float32)

        # Apply channel weights before computing spread and skill.
        prediction = prediction * self.loss_weights[None, None, None, None, :, None, None]
        target = target * self.loss_weights[None, None, None, :, None, None]

        spread_field = prediction.std(dim=0)
        spread = spread_field.mean(dim=(0, 1, 2, 4, 5))

        ens_mean = prediction.mean(dim=0)
        rmse_field = (ens_mean - target) ** 2
        skill = th.sqrt(rmse_field.mean(dim=(0, 1, 2, 4, 5)))

        ratio = spread / (skill + self.eps)

        if average_channels:
            ratio_out = ratio.mean()
            spread_out = spread.mean()
            skill_out = skill.mean()
        else:
            ratio_out = ratio
            spread_out = spread
            skill_out = skill

        if self.return_components:
            return ratio_out, spread_out, skill_out
        return ratio_out


class _WeightedPatchL2(th.autograd.Function):
    """
    Per-location weighted patch L2 on an NCHW residual: ``||r ⊙ √w||₂`` at
    each output pixel, implemented as ``sqrt(conv2d(r², w))`` so overlapping
    neighborhoods are never materialized (unlike ``nn.Unfold``).

    Backward is the analytic gradient of that norm, with a finite zero
    subgradient when a patch residual is identically zero — the same contract
    as ``torch.linalg.vector_norm`` at the origin.
    """

    @staticmethod
    def forward(ctx, residual: th.Tensor, kernel: th.Tensor) -> th.Tensor:
        residual = residual.contiguous()
        kernel = kernel.to(dtype=residual.dtype)
        _, c, _, _ = residual.shape
        k_h, k_w = kernel.shape[-2], kernel.shape[-1]
        weight = kernel.expand(c, 1, k_h, k_w)
        sq = th.nn.functional.conv2d(residual.square(), weight, groups=c)
        norm = sq.clamp(min=0).sqrt()
        ctx.save_for_backward(residual, norm, kernel)
        ctx.c = c
        return norm

    @staticmethod
    def backward(ctx, grad_norm: th.Tensor):
        residual, norm, kernel = ctx.saved_tensors
        c = ctx.c
        k_h, k_w = kernel.shape[-2], kernel.shape[-1]
        # AMP / GradScaler can leave the saved kernel in fp32 while scale is bf16.
        dtype = grad_norm.dtype
        kernel = kernel.to(dtype=dtype)
        residual = residual.to(dtype=dtype)
        norm = norm.to(dtype=dtype)
        weight = kernel.expand(c, 1, k_h, k_w)
        # Graph-safe zero subgradient: no data-dependent masked writes.
        tiny = th.finfo(dtype).tiny
        scale = th.where(
            norm > 0, grad_norm.to(dtype=dtype) / norm.clamp_min(tiny), th.zeros_like(norm)
        )
        grad_residual = (
            th.nn.functional.conv_transpose2d(scale, weight, groups=c) * residual
        )
        return grad_residual, None


class PatchedEnergyScoreLoss(th.nn.MSELoss):

    """
    Patched multivariate energy score loss on HEALPix grids.
    Uses N×N local spatial neighborhoods as vectors for the energy score,
    with almost-fair ensemble weighting, optional land–sea masking, and
    channel-wise weights. Patch-vector norms always use weights that sum to
    one: uniform ``1/D`` when ``patch_weight_sigma`` is omitted (so a flat
    residual ``ε`` scores ``ε``, matching pixel MAE scale), or a Gaussian in
    distance from the patch center when ``patch_weight_sigma`` is set.
    Patch L2 is ``sqrt(conv2d(r², w))`` so overlapping neighborhoods are
    never materialized.

    With ``n_members=1`` the pairwise spread term is undefined and the loss
    collapses to patched MAE: the spatially weighted Euclidean norm of each
    patch vector versus the target, analogous to CRPS→MAE.

    Weighted norms use a custom backward with the same finite zero
    subgradient as ``torch.linalg.vector_norm`` when members match.
    """

    def __init__(
        self,
        weights: Sequence = [],
        n_members: int = 2,
        alpha: float = 0.95,
        lsm_file: str = None,
        open_dict: dict = {"engine": "zarr"},
        selection_dict: dict = {"channel_c": "land_sea_mask"},
        patch_size: int = 3,
        hpx_padding_mode: str = "earth2grid",
        enable_nhwc: bool = True,
        nside: int | None = None,
        patch_weight_sigma: float = None,
        cast_to_fp32: bool = True,
    ):
        """
        Parameters
        ----------
        weights: Sequence
            list of floats that determine weighting of variable loss, assumed to be
            in order consistent with order of model output channels
        n_members: int
            number of ensemble members in the model output. ``1`` selects the
            patched-MAE collapse (skill term only; no ensemble-spread term).
        lsm_file: str
            path to the lsm file. Default is None, no lsm is applied.
        open_dict: dict
            dictionary of keyword arguments for xarray.open_dataset. Default is {"engine": "zarr"}.
        selection_dict: dict
            dictionary of keyword arguments for xarray.open_dataset. Default is {"channel_c": "land_sea_mask"}.
        patch_size: int
            size of the patch. Default is 3.
        hpx_padding_mode: str
            HPX padding scheme to use. Options are "earth2grid", "karlbauer", and "isolatitude".
            Default is "earth2grid". More info about padding schemes can be found in
            physicsnemo.models.dlwp_healpix_layers.healpix_paddings.
        enable_nhwc: bool
            whether to enable nhwc for the hpx padding. Default is True.
        nside: int or None, optional
            Native HEALPix face height/width; default ``None``.
        patch_weight_sigma : float, optional
            If provided, patch-vector norms are weighted by a Gaussian in
            distance from the patch center (weights sum to 1, center gets highest weight).
            Patch_weight_sigma is the standard deviation of the Gaussian.
            Patch_weight_sigma = 1 for standard normal distribution.
            If None (default), use uniform weights ``1/D`` (also sum to 1) so the
            patch norm matches ordinary MAE scale for spatially flat residuals.
        cast_to_fp32: bool, optional
            If True (default), cast prediction/target to float32 before scoring.
            Set False to keep the incoming dtype for native AMP.
        """
        super().__init__()
        if n_members < 1:
            raise ValueError("n_members must be at least 1")
        self.n_members = n_members
        self.loss_weights = th.tensor(weights)
        self.device = None

        if patch_size < 1 or patch_size % 2 != 1:
            raise ValueError("patch_size must be a positive odd integer")
        self.patch_size = patch_size
        self.patch_radius = (patch_size - 1) // 2
        self.hpx_padding_mode = hpx_padding_mode
        self.enable_nhwc = enable_nhwc
        self.nside = nside
        self.cast_to_fp32 = cast_to_fp32

        # Patch-position weights (row-major, sum=1): Gaussian if sigma set, else uniform 1/D.
        D = patch_size ** 2
        if patch_weight_sigma is not None and patch_weight_sigma > 0:
            c = float(self.patch_radius)
            ri = th.arange(patch_size, dtype=th.float32).unsqueeze(1).expand(-1, patch_size).reshape(-1)
            ci = th.arange(patch_size, dtype=th.float32).unsqueeze(0).expand(patch_size, -1).reshape(-1)
            d_sq = (ri - c) ** 2 + (ci - c) ** 2
            w = th.exp(-d_sq / (2.0 * patch_weight_sigma ** 2))
            self.patch_weights = (w / w.sum()).reshape(1, -1)
        else:
            self.patch_weights = th.full((1, D), 1.0 / float(D), dtype=th.float32)
        self._patch_kernel = self.patch_weights.reshape(1, 1, patch_size, patch_size)

        # Almost-fair pairwise coeffs are unused for n=1 (patched MAE).
        if n_members == 1:
            self.coeff_eps = 1.0
            self.averaging_coeff = 1.0
            self.diag_mask = th.zeros(1, 1)
        else:
            self.coeff_eps = 1 - ((1 - alpha) / n_members)
            self.averaging_coeff = 1 / (2 * n_members * (n_members - 1))
            self.diag_mask = th.ones(self.n_members, self.n_members) - th.eye(
                self.n_members
            )

        if lsm_file is not None:
            self.lsm_ds = xr.open_dataset(lsm_file, **open_dict).constants.sel(selection_dict)
            self.lsm_tensor = 1 - th.tensor(np.expand_dims(self.lsm_ds.values, (0, 2, 3)))
        else:
            self.lsm_tensor = th.ones(1, 1, 1, 1, 1, 1)
        # HEALPix padding module (expects [..., F, H, W])
        if self.patch_radius > 0:
            self.hpx_pad = make_hpx_padding_layer(
                padding=self.patch_radius,
                hpx_padding_mode=self.hpx_padding_mode,
                enable_nhwc=self.enable_nhwc,
                nside=self.nside,
            )
        else:
            self.hpx_pad = None

    def setup(self, trainer):
        if len(trainer.output_variables) != len(self.loss_weights):
            raise ValueError(f"Length of outputs {len(trainer.output_variables)} and loss_weights {len(self.loss_weights)} is not the same!")

        self.loss_weights = self.loss_weights.to(device=trainer.device)
        self.averaging_coeff = th.tensor(self.averaging_coeff, device=trainer.device)
        self.coeff_eps = th.tensor(self.coeff_eps, device=trainer.device)
        self.diag_mask = self.diag_mask.to(device=trainer.device)
        self.lsm_tensor = self.lsm_tensor.to(device=trainer.device)
        if self.hpx_pad is not None:
            self.hpx_pad = self.hpx_pad.to(device=trainer.device)
        self._patch_kernel = self._patch_kernel.to(device=trainer.device)
        self.patch_weights = self.patch_weights.to(device=trainer.device)

    def _pad_faces(self, x: th.Tensor) -> th.Tensor:
        """HEALPix-pad NCHW faces; contiguous so later views are NCHW-safe."""
        if self.hpx_pad is not None:
            x = self.hpx_pad(x)
        return x.contiguous()

    def _patch_l2(self, residual: th.Tensor) -> th.Tensor:
        """Weighted patch L2 of an NCHW residual; spatial size is unpadded H×W."""
        return _WeightedPatchL2.apply(residual, self._patch_kernel)

    def _energy_score_field(
        self,
        prediction: th.Tensor,
        target: th.Tensor,
        n: int,
        b: int,
        f: int,
        t: int,
        c: int,
        h: int,
        w: int,
    ) -> th.Tensor:
        """Per-channel energy score field [B, F, T, C, H, W] for one channel slice."""
        if self.hpx_padding_mode == "isolatitude" and self.nside != h:
            raise ValueError(
                f"hpx_padding_mode=isolatitude requires nside={self.nside} to match h={h}. "
                f"Got hpx_padding_mode={self.hpx_padding_mode}, nside={self.nside}, h={h}."
            )

        pred_nchw = prediction.permute(0, 1, 3, 2, 4, 5, 6).reshape(n * b * t * f, c, h, w)
        pred_pad = self._pad_faces(pred_nchw)
        with th.no_grad():
            tar_nchw = target.permute(0, 2, 1, 3, 4, 5).reshape(b * t * f, c, h, w)
            tar_pad = self._pad_faces(tar_nchw)

        btf = b * t * f
        hp, wp = pred_pad.shape[-2], pred_pad.shape[-1]
        p = pred_pad.view(n, btf, c, hp, wp)
        skill = self._patch_l2(
            (p - tar_pad.unsqueeze(0)).reshape(n * btf, c, hp, wp)
        ).view(n, b, t, f, c, h, w).permute(0, 1, 3, 2, 4, 5, 6)

        # n=1: patched MAE — skill term only (no pairwise spread)
        if n == 1:
            return skill.squeeze(0)

        if n == 2:
            spread = self._patch_l2(p[0] - p[1]).view(b, t, f, c, h, w).permute(
                0, 2, 1, 3, 4, 5
            )
            return 2 * self.averaging_coeff * (skill.sum(dim=0) - self.coeff_eps * spread)

        r_ij = (p.unsqueeze(1) - p.unsqueeze(0)).reshape(n * n * btf, c, hp, wp)
        dist = self._patch_l2(r_ij).view(n, n, b, t, f, c, h, w).permute(
            0, 1, 2, 4, 3, 5, 6, 7
        )
        mask = self.diag_mask[:, :, None, None, None, None, None, None]
        diff_terms = mask * (skill.unsqueeze(0) + skill.unsqueeze(1))
        dist_terms = mask * dist
        return self.averaging_coeff * (diff_terms - self.coeff_eps * dist_terms).sum(
            dim=(0, 1)
        )

    def forward(self, prediction, target, average_channels: bool = True):
        """
        Forward pass of the patched energy score loss.

        prediction: [Cond*B, F, T, C, H, W]
        target: [B, F, T, C, H, W]
        """
        b, f, t, c, h, w = target.shape
        if prediction.shape[0] % b != 0:
            raise ValueError(
                f"Leading prediction dimension must be divisible by batch size, "
                f"got prediction.shape[0]={prediction.shape[0]} and batch={b}"
            )
        n = prediction.shape[0] // b
        prediction = prediction.view(n, b, f, t, c, h, w)

        if prediction.shape[1:] != target.shape:
            raise ValueError(
                f"Shape of prediction should match shape of target along non-ensemble dimensions, "
                f"got {prediction.shape} and {target.shape}"
            )

        if n != self.n_members:
            raise ValueError(
                f"Shape of prediction should have ensemble dimension of size {self.n_members}, "
                f"got {n}"
            )

        n = self.n_members

        if self.cast_to_fp32:
            prediction = prediction.to(th.float32)
            target = target.to(th.float32)

        es = self._energy_score_field(prediction, target, n, b, f, t, c, h, w)

        es = es * self.lsm_tensor

        # Apply channel weights (per-variable scaling)
        es = es * self.loss_weights[None, None, None, :, None, None]

        if average_channels:
            loss = es.mean()
        else:
            loss = es.mean(dim=(0, 1, 2, 4, 5))

        return loss


class GlobalEnergyScoreLoss(th.nn.MSELoss):
    """
    Global multivariate energy score on HEALPix grids.

    For each channel, the full spatial field (F, H, W) is treated as one vector
    and the almost-fair ensemble energy score is computed with Euclidean (L2)
    norms. Optional land-sea masking weights the norm via sqrt(lsm) scaling before
    flattening so that ||v||_2^2 = sum(lsm * v^2) over valid pixels.
    ``cast_to_fp32`` (default True) casts inputs to float32; set False for native AMP.
    """

    def __init__(
        self,
        weights: Sequence = [],
        n_members: int = 2,
        alpha: float = 0.95,
        lsm_file: str = None,
        open_dict: dict = {"engine": "zarr"},
        selection_dict: dict = {"channel_c": "land_sea_mask"},
        channel_chunk_size: int | None = None,
        cast_to_fp32: bool = True,
    ):
        super().__init__()
        if n_members < 2:
            raise ValueError("n_members must be at least 2 for energy score to be defined")
        self.n_members = n_members
        self.loss_weights = th.tensor(weights)
        self.device = None
        self.alpha = alpha
        self.channel_chunk_size = channel_chunk_size
        self.cast_to_fp32 = cast_to_fp32

        self.coeff_eps = 1 - ((1 - alpha) / n_members)
        self.averaging_coeff = 1 / (2 * n_members * (n_members - 1))

        if lsm_file is not None:
            self.lsm_ds = xr.open_dataset(lsm_file, **open_dict).constants.sel(selection_dict)
            self.lsm_tensor = 1 - th.tensor(np.expand_dims(self.lsm_ds.values, (0, 2, 3)))
            self._use_lsm = True
        else:
            self.lsm_tensor = th.ones(1, 1, 1, 1, 1, 1)
            self._use_lsm = False

        self.diag_mask = th.ones(self.n_members, self.n_members) - th.eye(self.n_members)

    def setup(self, trainer):
        if len(trainer.output_variables) != len(self.loss_weights):
            raise ValueError(
                f"Length of outputs {len(trainer.output_variables)} and "
                f"loss_weights {len(self.loss_weights)} is not the same!"
            )

        self.loss_weights = self.loss_weights.to(device=trainer.device)
        self.averaging_coeff = th.tensor(self.averaging_coeff, device=trainer.device)
        self.coeff_eps = th.tensor(self.coeff_eps, device=trainer.device)
        self.diag_mask = self.diag_mask.to(device=trainer.device)
        self.lsm_tensor = self.lsm_tensor.to(device=trainer.device)

    def _lsm_sqrt_broadcast(self, f: int, h: int, w: int) -> th.Tensor:
        """Return sqrt(lsm) shaped [1, 1, 1, F, H, W] for field masking."""
        if not self._use_lsm:
            return None
        lsm_sqrt = self.lsm_tensor.sqrt()
        if lsm_sqrt.numel() == 1:
            return None
        return lsm_sqrt.reshape(1, 1, 1, f, h, w)

    def _energy_score_channels(
        self,
        prediction: th.Tensor,
        target: th.Tensor,
        n: int,
        b: int,
        f: int,
        t: int,
        c: int,
        h: int,
        w: int,
    ) -> th.Tensor:
        """Per-(B,T,channel) energy score for a channel slice; returns [B, T, c]."""
        pred = prediction.permute(0, 1, 3, 4, 2, 5, 6)  # [N, B, T, c, F, H, W]
        tar = target.permute(0, 2, 3, 1, 4, 5)  # [B, T, c, F, H, W]

        lsm_sqrt = self._lsm_sqrt_broadcast(f, h, w)
        if lsm_sqrt is not None:
            pred = pred * lsm_sqrt
            tar = tar * lsm_sqrt.squeeze(0)

        pred_flat = pred.reshape(n, b * t * c, f * h * w)
        with th.no_grad():
            tar_flat = tar.reshape(b * t * c, f * h * w)

        diff_to_target = th.linalg.vector_norm(
            pred_flat - tar_flat.unsqueeze(0), dim=-1
        )  # [N, B*T*c]

        if n == 2:
            diff_target = diff_to_target.sum(dim=0)
            diff_ensemble = th.linalg.vector_norm(pred_flat[0] - pred_flat[1], dim=-1)
            # n=2 collapsed path; 2 * averaging_coeff matches the pairwise (i≠j) reduction
            es = 2 * self.averaging_coeff * (diff_target - self.coeff_eps * diff_ensemble)
        else:
            diff_i = diff_to_target.view(n, b, t, c)
            diff_i_i = diff_i.unsqueeze(0)
            diff_j_i = diff_i.unsqueeze(1)

            pred_i = pred_flat.unsqueeze(1)
            pred_j = pred_flat.unsqueeze(0)
            dist_ensemble = th.linalg.vector_norm(pred_i - pred_j, dim=-1).view(
                n, n, b, t, c
            )

            mask = self.diag_mask[:, :, None, None, None]
            diff_terms = mask * (diff_i_i + diff_j_i)
            dist_terms = mask * dist_ensemble
            es = self.averaging_coeff * (diff_terms - self.coeff_eps * dist_terms).sum(
                dim=(0, 1)
            )

        return es.reshape(b, t, c)

    def forward(self, prediction, target, average_channels: bool = True):
        """
        Forward pass of the global energy score loss.

        prediction: [Cond*B, F, T, C, H, W]
        target: [B, F, T, C, H, W]
        """
        b, f, t, c, h, w = target.shape
        if prediction.shape[0] % b != 0:
            raise ValueError(
                f"Leading prediction dimension must be divisible by batch size, "
                f"got prediction.shape[0]={prediction.shape[0]} and batch={b}"
            )
        n = prediction.shape[0] // b
        prediction = prediction.view(n, b, f, t, c, h, w)

        if prediction.shape[1:] != target.shape:
            raise ValueError(
                f"Shape of prediction should match shape of target along non-ensemble "
                f"dimensions, got {prediction.shape} and {target.shape}"
            )

        if n != self.n_members:
            raise ValueError(
                f"Shape of prediction should have ensemble dimension of size "
                f"{self.n_members}, got {n}"
            )

        if self.cast_to_fp32:
            prediction = prediction.to(th.float32)
            target = target.to(th.float32)

        chunk = self.channel_chunk_size
        if chunk is None or chunk >= c:
            es = self._energy_score_channels(prediction, target, n, b, f, t, c, h, w)
        else:
            es = th.empty(b, t, c, device=prediction.device, dtype=prediction.dtype)
            for c0 in range(0, c, chunk):
                c_end = min(c0 + chunk, c)
                es[:, :, c0:c_end] = self._energy_score_channels(
                    prediction[:, :, :, :, c0:c_end],
                    target[:, :, :, c0:c_end],
                    n,
                    b,
                    f,
                    t,
                    c_end - c0,
                    h,
                    w,
                )

        es *= self.loss_weights[None, None, :]

        if average_channels:
            return es.mean()
        return es.mean(dim=(0, 1))


class WeightedCompositeLoss(th.nn.Module):
    """
    Linear combination of DLWP-compatible loss callables with scalar weights.

    Each child loss must implement ``setup(trainer)`` and
    ``forward(prediction, target, average_channels=...)``. When
    ``average_channels=False``, children are expected to return per-channel
    tensors of the same shape so the weighted sum remains per-channel.
    """

    def __init__(
        self,
        weights: Sequence[float],
        losses: Sequence[th.nn.Module],
    ):
        super().__init__()
        if len(weights) != len(losses):
            raise ValueError(
                f"weights and losses must have the same length, got "
                f"{len(weights)} and {len(losses)}"
            )
        if len(weights) == 0:
            raise ValueError("WeightedCompositeLoss requires at least one loss")
        self.weights = list(weights)
        self.losses = th.nn.ModuleList(losses)
        self.needs_input = any(
            getattr(loss, "needs_input", False) for loss in self.losses
        )

    def setup(self, trainer) -> None:
        for loss in self.losses:
            if hasattr(loss, "setup"):
                loss.setup(trainer)

    def forward(
        self,
        prediction: th.Tensor,
        target: th.Tensor,
        average_channels: bool = True,
        input: th.Tensor | None = None,
        **kwargs,
    ) -> th.Tensor:
        total = None
        for weight, loss in zip(self.weights, self.losses):
            call_kwargs = dict(kwargs)
            if getattr(loss, "needs_input", False):
                call_kwargs["input"] = input
            elif "input" in call_kwargs:
                call_kwargs.pop("input")
            part = loss(
                prediction,
                target,
                average_channels=average_channels,
                **call_kwargs,
            )
            weighted = weight * part
            total = weighted if total is None else total + weighted
        return total
