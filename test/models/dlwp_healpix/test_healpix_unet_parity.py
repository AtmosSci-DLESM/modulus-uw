"""HEALPixUNet carries the HEALPixRecUNet features a non-recurrent model can use.

A RecUNet without recurrent blocks and with ``presteps=0`` is a plain UNet, so the two
classes must give identical outputs from the same weights.
"""

import copy

import torch as th
from omegaconf import OmegaConf

from physicsnemo.models.dlwp_healpix import HEALPixRecUNet, HEALPixUNet

from test_reflection_recunet import (
    _legacy_encoder_decoder,
    _make_batch,
    _reflect_batch,
    _reflect_bftchw,
    _structural_encoder_decoder,
)

CHANNELS = ["t", "u", "v"]
CONSTANTS = ["sin_lat", "lsm"]
SCALING = {k: {"mean": 0.0, "std": 1.0} for k in CHANNELS + CONSTANTS}
COND_DIM = 4


def _structural_cln_configs():
    encoder, decoder = _structural_encoder_decoder()
    cln = {
        "_target_": "physicsnemo.models.dlwp_healpix_layers.normalization.ConditionalLayerNorm",
        "_partial_": True,
        "init_cln_to_zero": False,
        "scale_center": 1.0,
        "mlp_hidden_dims": [],
        "condition_shape": COND_DIM,
        "activation": {"_target_": "torch.nn.GELU"},
    }
    for cfg in (encoder, decoder):
        cfg.conv_block.conditional_layer_norm = cln
    decoder.recurrent_block = None
    return encoder, decoder


def _common(encoder, decoder, output_time_dim):
    return dict(
        encoder=encoder,
        decoder=decoder,
        input_channels=3,
        output_channels=3,
        n_constants=2,
        decoder_input_channels=1,
        input_time_dim=1,
        output_time_dim=output_time_dim,
        presteps=0,
        residual_prediction=True,
        hpx_padding_mode="isolatitude",
        compile_padding=False,
        nside=[8, 4],
        reflection_equivariance_mode="structural",
        odd_prognostic_variables=["v"],
        odd_constants=["sin_lat"],
        odd_fraction=0.25,
        channels=CHANNELS,
        constants=CONSTANTS,
        scaling=SCALING,
        constraints={
            "nonneg_t": {
                "_target_": "physicsnemo.models.dlwp_healpix_layers.healpix_constraints.NonnegativeConstraint",
                "variables": ["t"],
                "in_channels": CHANNELS,
                "out_channels": CHANNELS,
                "scaling": SCALING,
            }
        },
    )


def _batch(steps, batch=2):
    th.manual_seed(1)
    prog, _, constants = _make_batch(batch=batch)
    di = th.randn(batch, 12, steps + 2, 1, 8, 8)
    return [prog, di, constants]


def test_structural_unet_matches_recunet_without_gru():
    steps = 4
    th.manual_seed(0)
    enc, dec = _structural_cln_configs()
    rec = HEALPixRecUNet(**_common(enc, dec, steps), delta_time="6h", reset_cycle="24h")
    unet = HEALPixUNet(**_common(copy.deepcopy(enc), copy.deepcopy(dec), steps))
    unet.load_state_dict(rec.state_dict())
    rec.eval(), unet.eval()
    batch = _batch(steps)
    conds = [th.randn(2, COND_DIM) for _ in range(steps)]
    with th.no_grad():
        y_rec = rec(batch, conditions_cln=conds)
        y_unet = unet(batch, conditions_cln=conds)
    assert y_unet.shape == (2, 12, steps, 3, 8, 8)
    th.testing.assert_close(y_unet, y_rec, rtol=0, atol=0)
    unet.reset()  # no-op, callable like the RecUNet's
    assert unet.presteps == 0


def test_structural_unet_is_reflection_equivariant():
    th.manual_seed(0)
    enc, dec = _structural_cln_configs()
    common = _common(enc, dec, 1)
    common["constraints"] = None
    model = HEALPixUNet(**common).eval()
    batch = _make_batch()
    cond = [th.randn(1, COND_DIM)]
    with th.no_grad():
        y = model(batch, conditions_cln=cond)
        y_r = model(_reflect_batch(batch), conditions_cln=cond)
    th.testing.assert_close(y_r, _reflect_bftchw(y[:, :, 0], [2]).unsqueeze(2), rtol=1e-3, atol=1e-4)


class _AddWindowError(th.nn.Module):
    """Stand-in for a window-noise layer: feeds back state + 1000 * error."""

    def forward(self, state, err):
        return state + 1000.0 * err


def test_window_noise_acts_in_train_mode_only_and_tiles_members():
    steps, members = 3, 2
    th.manual_seed(0)
    enc, dec = _structural_cln_configs()
    common = _common(enc, dec, steps)
    common["constraints"] = None
    model = HEALPixUNet(**common)
    noisy = HEALPixUNet(**copy.deepcopy(common), window_noise={"_target_": f"{__name__}._AddWindowError"})
    noisy.load_state_dict(model.state_dict())
    batch = _batch(steps, batch=members)  # member-major fold of one sample
    conds = [th.randn(members, COND_DIM) for _ in range(steps)]
    noisy.bind_train_targets(th.randn(1, 12, steps, 3, 8, 8))
    with th.no_grad():
        model.eval(), noisy.eval()
        th.testing.assert_close(noisy(batch, conditions_cln=conds), model(batch, conditions_cln=conds))
        model.train(), noisy.train()
        y, y_noisy = model(batch, conditions_cln=conds), noisy(batch, conditions_cln=conds)
    th.testing.assert_close(y_noisy[:, :, 0], y[:, :, 0])  # step 0 is fed the clean initial state
    assert not th.allclose(y_noisy[:, :, 1], y[:, :, 1])


def test_fp32_residual_state_under_bf16_autocast():
    th.manual_seed(0)
    enc, dec = _structural_cln_configs()
    common = _common(enc, dec, 2)
    common["constraints"] = None
    model = HEALPixUNet(**common, fp32_residual_state=True).eval()
    with th.no_grad(), th.autocast("cpu", dtype=th.bfloat16):
        y = model(_batch(2), conditions_cln=[th.randn(2, COND_DIM)] * 2)
    assert y.dtype == th.float32


def test_old_unet_config_unchanged():
    """An old-style UNet config (no new kwargs) still builds and runs eagerly as before."""
    th.manual_seed(0)
    encoder, decoder = _legacy_encoder_decoder()
    decoder = OmegaConf.to_container(decoder)
    decoder["recurrent_block"] = None
    model = HEALPixUNet(
        encoder=encoder,
        decoder=OmegaConf.create(decoder),
        input_channels=3,
        output_channels=3,
        n_constants=2,
        decoder_input_channels=1,
        input_time_dim=1,
        output_time_dim=2,
        nside=[8, 4],
        hpx_padding_mode="isolatitude",
    ).eval()
    assert model.reflection_equivariance_mode == "off"
    assert model.input_noise is None and model.window_noise is None
    batch = _batch(2, batch=1)
    with th.no_grad():
        y1 = model(batch)
        model.train()
        y2 = model(batch)  # no noise configured: train mode gives the same output
    th.testing.assert_close(y1, y2)
    assert y1.shape == (1, 12, 2, 3, 8, 8)
