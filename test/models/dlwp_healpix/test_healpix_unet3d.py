"""Tests for the level-aware (3D) HEALPix UNet encoder / decoder."""

import os
import sys

import pytest
import torch as th
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(__file__))
from test_reflection_recunet import _structural_encoder_decoder  # noqa: E402

from physicsnemo.models.dlwp_healpix import HEALPixRecUNet  # noqa: E402
from physicsnemo.models.dlwp_healpix_layers import healpix_unet3d as u3d  # noqa: E402
from physicsnemo.models.dlwp_healpix_layers.healpix_blocks import set_static_hidden_state  # noqa: E402
from physicsnemo.models.dlwp_healpix_layers.reflection_ops import hpx_spatial_reflect  # noqa: E402
from physicsnemo.models.dlwp_healpix_layers.reflection_steerable_blocks import (  # noqa: E402
    ReflectionSteerableMulti_SymmetricConvNeXtBlock,
)

_PKG = "physicsnemo.models.dlwp_healpix_layers.healpix_unet3d."
_N_ATM, _NSIDE = 8, (16, 8, 4)
_L = _N_ATM + 1
_LEVEL_VARS = [f"{p}{k}" for p in u3d.LEVEL_VARIABLE_PREFIXES for k in range(_N_ATM)]
_PROG = ["PRESsfc", "surface_temperature"] + _LEVEL_VARS
_OUT = _PROG + ["TMP2m", "VGRD10m"]
_CONST = ["land_fraction", "HGTsfc", "sin_lat"]
_COUPLED = ["sea_surface_temperature", "sea_ice_fraction"]
# Deliberately not in level order: the layout must not depend on the odd-variable order.
_ODD_PROG = [f"northward_wind_{k}" for k in (3, 0, 7, 1, 2, 6, 5, 4)]
_AK = [1.00018, 5119.895, 13881.331, 19343.512, 20087.086, 15596.695, 8880.453, 3057.266, 0.0]
_BK = [0.0, 0.0, 0.0053778, 0.0597284, 0.2034912, 0.4383912, 0.6806430, 0.8739293, 1.0]


def _scaling():
    scaling = {k: {"mean": 0.0, "std": 1.0} for k in _OUT + _CONST + _COUPLED}
    scaling["PRESsfc"] = {"mean": 98000.0, "std": 5000.0}
    scaling["HGTsfc"] = {"mean": 300.0, "std": 500.0}
    for k in range(_N_ATM):
        scaling[f"air_temperature_{k}"] = {"mean": 250.0, "std": 20.0}
        scaling[f"specific_total_water_{k}"] = {"mean": 0.003, "std": 0.003}
    return scaling


def _coordinates():
    return {
        "ak": _AK,
        "bk": _BK,
        "scaling": _scaling(),
        "height_mean": [28000.0, 16000.0, 12000.0, 9000.0, 6000.0, 3500.0, 1700.0, 500.0],
        "height_std": [1000.0] * _N_ATM,
    }


def _model(coupled=True, coordinates=True, steps=1, checkpointing=False, seed=0, **overrides):
    """Small 3D model: 8 layers + slab, three UNet levels (six vertical operators per step)."""
    encoder, decoder = (OmegaConf.to_container(c) for c in _structural_encoder_decoder((8, 8, 8), _NSIDE))
    encoder["_target_"], decoder["_target_"] = _PKG + "UNetEncoder3D", _PKG + "UNetDecoder3D"
    for config in (encoder, decoder):
        config["conv_block"]["_target_"] = _PKG + "ReflectionSteerableLevelCoupledConvNeXtBlock"
        config["n_atmosphere_levels"] = _N_ATM
    decoder["output_layer"] = {"_target_": _PKG + "ReflectionSteerableLevelHead", "_recursive_": False}
    if coordinates:
        encoder["coordinates"] = _coordinates()
    if checkpointing:
        # Every level, so each decoder ConvGRU is recomputed from an explicitly passed state.
        encoder["per_level_checkpointing"] = [True, True, True]
        decoder["per_level_checkpointing"] = [True, True, True]
    couplings = [{"params": {"variables": _COUPLED, "input_times": ["0h"]}}] if coupled else []
    kwargs = dict(
        encoder=OmegaConf.create(encoder),
        decoder=OmegaConf.create(decoder),
        input_channels=len(_PROG),
        output_channels=len(_OUT),
        n_constants=len(_CONST),
        decoder_input_channels=1,
        input_time_dim=1,
        output_time_dim=steps,
        delta_time="6h",
        reset_cycle="24h",
        presteps=0,
        couplings=couplings,
        couplings_time_first=True,
        hpx_padding_mode="isolatitude",
        compile_padding=False,
        nside=list(_NSIDE),
        reflection_equivariance_mode="structural",
        odd_prognostic_variables=_ODD_PROG,
        odd_diagnostic_variables=["VGRD10m"],
        odd_constants=["sin_lat"],
        channels=_PROG,
        output_channel_names=_OUT,
        constants=_CONST,
        scaling=_scaling(),
    )
    kwargs.update(overrides)
    th.manual_seed(seed)
    return HEALPixRecUNet(**kwargs).eval()


def _randomise_level_terms(model, seed=3):
    """Give the per-level terms (zero-initialised or not) random values, masked entries included."""
    g = th.Generator().manual_seed(seed)
    with th.no_grad():
        for module in model.modules():
            if isinstance(module, u3d.LevelUntiedConv1x1):
                module.weight.copy_(0.3 * th.randn(module.weight.shape, generator=g))
                module.bias.copy_(0.3 * th.randn(module.bias.shape, generator=g))
            if isinstance(module, u3d.ReflectionSteerableLevelCoupledConvNeXtBlock):
                for offset in module.level_offsets:
                    offset.copy_(0.3 * th.randn(offset.shape, generator=g))
    return model


def _inputs(steps=1, coupled=True, seed=1, device="cpu"):
    g = th.Generator().manual_seed(seed)
    ns = _NSIDE[0]
    inputs = [
        th.randn(1, 12, 1, len(_PROG), ns, ns, generator=g),
        th.randn(1, 12, steps, 1, ns, ns, generator=g),
        th.randn(12, len(_CONST), ns, ns, generator=g),
    ]
    if coupled:
        inputs.append(th.randn(steps, 1, len(_COUPLED), 12, ns, ns, generator=g))
    return [x.to(device) for x in inputs]


def _level_slice(names, level):
    return [i for i, name in enumerate(names) if name in {f"{p}{level}" for p in u3d.LEVEL_VARIABLE_PREFIXES}]


class _MinusOne(th.nn.Module):
    """Stands in for the coordinate fields so that gathered coordinate slots are recognisable."""

    def forward(self, x):
        return th.full((x.shape[0], 2 * _N_ATM, *x.shape[2:]), -1.0)


def test_level_layout_sorts_every_channel_to_its_level():
    model = _model()
    names = model._encoder_input_names()
    n_even = int(model.structural_input_n_even)
    assert sorted(names) == sorted(_PROG + ["decoder_input_0"] + _CONST + _COUPLED)
    index, level_even = u3d.level_input_layout(names, n_even, _N_ATM, n_coordinates=2)
    extended = names + [f"coord{c}_{k}" for c in range(2) for k in range(_N_ATM)] + [None]
    rows = [[extended[i] for i in row] for row in index.tolist()]
    slab = {"PRESsfc", "surface_temperature", "land_fraction", "HGTsfc", *_COUPLED}
    shared = {"decoder_input_0", "sin_lat"}
    for level, row in enumerate(rows):
        own = {f"{p}{level}" for p in u3d.LEVEL_VARIABLE_PREFIXES} | {f"coord0_{level}", f"coord1_{level}"}
        assert {v for v in row if v is not None} == (own if level < _N_ATM else slab) | shared
        # Even slots hold even variables only; the odd bank holds the meridional wind and sin_lat.
        odd = {v for v in row[level_even:] if v is not None}
        assert odd == ({f"northward_wind_{level}"} if level < _N_ATM else set()) | {"sin_lat"}
    # The same slot holds the same kind of variable on every atmosphere level.
    kinds = [[None if v is None else v.rstrip("0123456789") for v in row] for row in rows[:_N_ATM]]
    assert all(k == kinds[0] for k in kinds)

    # The encoder gathers exactly those channels.
    x = th.arange(1, len(names) + 1, dtype=th.float32).view(1, -1, 1, 1).expand(12, -1, 4, 4)
    encoder = model.encoder
    encoder.coordinates = _MinusOne()
    level_inputs = encoder.level_inputs(x).view(_L, 12, -1, 4, 4)
    for level, row in enumerate(index.tolist()):
        expect = [0.0 if i == len(extended) - 1 else (-1.0 if i >= len(names) else i + 1.0) for i in row]
        assert level_inputs[level, 3, :, 2, 1].tolist() == expect


@pytest.mark.parametrize("taps", [1, 3])
def test_level_untied_conv_matches_a_per_level_loop(taps):
    th.manual_seed(0)
    L, cin, cout, in_even, out_even = 5, 6, 4, 4, 3
    out_mask = (th.rand(L, cout) > 0.3).float()
    layer = u3d.LevelUntiedConv1x1(L, cin, cout, in_even, out_even, taps=taps, out_mask=out_mask)
    with th.no_grad():  # values in the masked entries must not matter
        layer.weight.copy_(th.randn_like(layer.weight))
        layer.bias.copy_(th.randn_like(layer.bias))
    x = th.randn(L * 3, cin, 4, 4)
    xl = x.view(L, 3, cin, 4, 4)
    weight = layer.weight.detach().view(L, cout, taps, cin).clone()
    bias = layer.bias.detach().view(L, cout).clone()
    weight[:, :out_even, :, in_even:] = 0  # even outputs read even inputs only
    weight[:, out_even:, :, :in_even] = 0
    bias[:, out_even:] = 0
    expect = th.zeros(L, 3, cout, 4, 4)
    for level in range(L):
        for tap in range(taps):
            source = level + tap - (taps // 2)
            if 0 <= source < L:
                expect[level] += th.einsum("oc,nchw->nohw", weight[level, :, tap], xl[source])
        expect[level] += bias[level].view(1, -1, 1, 1)
        expect[level] *= out_mask[level].view(1, -1, 1, 1)
    assert th.allclose(layer(x), expect.view(L * 3, cout, 4, 4), atol=1e-5)

    layer.sum_levels = True
    assert th.allclose(layer(x), expect.sum(0), atol=1e-5)


def test_fresh_level_coupled_block_equals_the_2d_block():
    kwargs = dict(in_channels=8, latent_channels=8, out_channels=8, n_layers=2, upscale_factor=2, nside=8)
    th.manual_seed(0)
    block = u3d.ReflectionSteerableLevelCoupledConvNeXtBlock(n_levels=_L, **kwargs).eval()
    plain = ReflectionSteerableMulti_SymmetricConvNeXtBlock(**kwargs).eval()
    missing = plain.load_state_dict(block.state_dict(), strict=False)
    assert not missing.missing_keys
    x = th.randn(_L * 12, 8, 8, 8)
    assert th.equal(block(x), plain(x))


def _one_step(model, inputs):
    model.reset()
    with th.no_grad():
        return model(inputs)[0, :, 0]  # [F, C, H, W]


@pytest.mark.parametrize("field", ["sea_surface_temperature", "sea_ice_fraction", "surface_temperature"])
def test_surface_fields_reach_six_levels_and_no_further(field):
    model = _randomise_level_terms(_model())
    inputs = _inputs()
    base = _one_step(model, inputs)
    changed = [x.clone() for x in inputs]
    if field in _COUPLED:
        changed[3][:, :, _COUPLED.index(field)] += 1.0
    else:
        changed[0][:, :, :, _PROG.index(field)] += 1.0
    out = _one_step(model, changed)
    # Three UNet levels = six vertical operators: the slab (level 8) reaches level 2.
    for level in range(_N_ATM):
        same = th.equal(out[:, _level_slice(_OUT, level)], base[:, _level_slice(_OUT, level)])
        assert same == (level < _L - 1 - 6), f"level {level}"


def test_surface_pressure_and_orography_reach_all_levels_through_the_coordinates_only():
    inputs = _inputs()
    for coordinates in (True, False):
        model = _randomise_level_terms(_model(coordinates=coordinates))
        base = _one_step(model, inputs)
        for where, index in ((0, _PROG.index("PRESsfc")), (2, _CONST.index("HGTsfc"))):
            changed = [x.clone() for x in inputs]
            if where == 0:
                changed[0][:, :, :, index] += 1.0
            else:
                changed[2][:, index] += 1.0
            out = _one_step(model, changed)
            top = _level_slice(_OUT, 0)
            assert th.equal(out[:, top], base[:, top]) == (not coordinates)


def test_coordinates_are_hydrostatic():
    names = _PROG + _CONST
    scaling = {k: {"mean": 0.0, "std": 1.0} for k in names}  # inputs below are physical values
    coordinates = u3d.HybridLevelCoordinates(
        names, scaling, _AK, _BK, height_mean=[0.0] * _N_ATM, height_std=[1.0] * _N_ATM
    ).double()
    g = th.Generator().manual_seed(0)
    x = th.zeros(4, len(names), 3, 3, dtype=th.float64)
    ps = 60000.0 + 45000.0 * th.rand(4, 1, 3, 3, generator=g, dtype=th.float64)
    hs = 3000.0 * th.rand(4, 1, 3, 3, generator=g, dtype=th.float64)
    temperature = 200.0 + 100.0 * th.rand(4, _N_ATM, 3, 3, generator=g, dtype=th.float64)
    water = 0.02 * th.rand(4, _N_ATM, 3, 3, generator=g, dtype=th.float64)
    x[:, [names.index("PRESsfc")]], x[:, [names.index("HGTsfc")]] = ps, hs
    x[:, [names.index(f"air_temperature_{k}") for k in range(_N_ATM)]] = temperature
    x[:, [names.index(f"specific_total_water_{k}") for k in range(_N_ATM)]] = water
    # physical() works in float32; redo its integral in float64 with the module's buffers.
    fields = x.index_select(1, coordinates.index)
    log_pressure, alpha, dlog = coordinates._log_pressure_and_alpha(ps)
    rtv = u3d.RDGAS * temperature * (1.0 + (u3d.RVGAS / u3d.RDGAS - 1.0) * water)
    thickness = rtv * dlog
    height = hs + (thickness.flip(1).cumsum(1).flip(1) - thickness + alpha * rtv) / u3d.GRAVITY
    assert fields.shape[1] == 2 + 2 * _N_ATM

    p_half = coordinates.ak.view(1, -1, 1, 1) + coordinates.bk.view(1, -1, 1, 1) * ps
    dp = p_half.diff(dim=1)
    # Each layer sits between its interfaces, and heights fall with the layer index.
    assert (log_pressure < p_half[:, 1:].log()).all() and (log_pressure > p_half[:, :-1].log()).all()
    assert (height.diff(dim=1) < 0).all() and (height[:, -1:] > hs).all()
    # Simmons-Burridge energy identity: the mass integral of geopotential above the surface equals
    # the mass integral of R T_v minus the top-interface term, for any temperature profile.
    lhs = (dp * (height - hs) * u3d.GRAVITY).sum(1)
    top = p_half[:, 0] * thickness.sum(1)
    assert th.allclose(lhs, (dp * rtv).sum(1) - top, rtol=1e-10)
    # The module (float32) returns the same fields.
    log_pressure32, height32 = coordinates.float().physical(x.float())
    assert th.allclose(log_pressure32.double(), log_pressure, atol=1e-4)
    assert th.allclose(height32.double(), height, rtol=0, atol=0.02)  # metres
    # Pure pressure layers (b = 0 at both interfaces) have a fixed log-pressure.
    out = coordinates(x.float())
    assert out.shape == (4, 2 * _N_ATM, 3, 3) and th.equal(out[:, 0], th.zeros(4, 3, 3))
    # A surface pressure below the floor still gives finite coordinates.
    x[:, names.index("PRESsfc")] = -5.0e4
    assert th.isfinite(coordinates(x.float())).all()


def _reflect(x, odd):
    """Reflect folded fields ``[..., F, C, H, W]`` north-south, flipping the sign of odd channels."""
    lead = x.shape[:-4]
    y = x.reshape(-1, 12, *x.shape[-3:]).flatten(0, 1)
    y = hpx_spatial_reflect(y).clone()
    y[:, odd] *= -1
    return y.reshape(*lead, 12, *x.shape[-3:])


def _odd(names):
    return [i for i, name in enumerate(names) if name.startswith("northward_wind_") or name in ("VGRD10m", "sin_lat")]


@pytest.mark.parametrize("coordinates", [True, False])
def test_reflection_equivariance_with_trained_level_terms(coordinates):
    steps = 2
    model = _randomise_level_terms(_model(steps=steps, coordinates=coordinates)).double()
    prog, insolation, constants, coupled = (x.double() for x in _inputs(steps=steps))
    model.reset()
    with th.no_grad():
        out = model([prog, insolation, constants, coupled])
    reflected = [
        _reflect(prog.transpose(1, 2), _odd(_PROG)).transpose(1, 2),
        _reflect(insolation.transpose(1, 2), []).transpose(1, 2),
        _reflect(constants, _odd(_CONST)),
        _reflect(coupled.transpose(2, 3), []).transpose(2, 3),
    ]
    model.reset()
    with th.no_grad():
        out_reflected = model(reflected)
    expect = _reflect(out.transpose(1, 2), _odd(_OUT)).transpose(1, 2)
    assert out.abs().mean() > 0.1
    assert th.allclose(out_reflected, expect, atol=1e-9)
    # The test would notice a broken symmetry: an odd-bank bias in one vertical operator breaks it.
    vertical = model.encoder.encoder[0][0].vertical
    vertical.bias_mask.fill_(1.0)
    model.reset()
    with th.no_grad():
        broken = model(reflected)
    assert not th.allclose(broken, expect, atol=1e-6)


_STEPS = 4


def _multi_step(model, prog, insolation, constants):
    """One forward over all steps; it primes the GRU at its first step (24 h reset cycle)."""
    model.output_time_dim, model.reset_cycle = _STEPS, 24
    model.reset()
    return model([prog, insolation, constants])


def _carried(model, prog, insolation, constants):
    """One step per forward, GRU state carried between calls (reset_cycle=inf, primed once)."""
    model.output_time_dim, model.reset_cycle = 1, float("inf")
    model.reset()
    outs, state = [], prog
    for k in range(_STEPS):
        outs.append(model([state, insolation[:, :, k : k + 1], constants]))
        state = outs[-1][:, :, -1:, : len(_PROG)]
    return th.cat(outs, dim=2)


def test_carried_single_steps_equal_one_multi_step_forward():
    model = _randomise_level_terms(_model(coupled=False))
    inputs = _inputs(steps=_STEPS, coupled=False)
    with th.no_grad():
        multi = _multi_step(model, *inputs)
        carried = _carried(model, *inputs)
    assert multi.shape == (1, 12, _STEPS, len(_OUT), _NSIDE[0], _NSIDE[0])
    assert th.equal(multi, carried)


def test_static_hidden_state_keeps_eager_results():
    model = _randomise_level_terms(_model(coupled=False))
    inputs = _inputs(steps=_STEPS, coupled=False)
    with th.no_grad():
        multi = _multi_step(model, *inputs)
        set_static_hidden_state(model)
        carried = _carried(model, *inputs)
    assert th.equal(multi, carried)
    # One hidden state per voxel: levels x faces at every decoder level.
    assert [layer["recurrent"].h.shape[0] for layer in model.decoder.decoder] == [_L * 12] * 3


def test_per_level_checkpointing_gives_the_same_values_and_gradients():
    inputs = _inputs(steps=3)
    results = []
    for checkpointing in (False, True):
        model = _randomise_level_terms(_model(steps=3, checkpointing=checkpointing)).train()
        model.reset()
        out = model(inputs)
        out.square().mean().backward()
        grads = th.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        results.append((out.detach(), grads))
    assert th.allclose(results[0][0], results[1][0], atol=1e-6)
    assert th.allclose(results[0][1], results[1][1], atol=1e-6)
    assert results[0][1].abs().max() > 0
    # The recompute in the backward pass leaves the carried state as the forward pass set it.
    assert all(layer["recurrent"].h.shape[0] == _L * 12 for layer in model.decoder.decoder)


def test_level_terms_train_and_split_into_matrices_and_biases():
    model = _model(steps=2).train()
    inputs = _inputs(steps=2)
    model.reset()
    model(inputs).square().mean().backward()
    level_params = {
        name: p
        for name, p in model.named_parameters()
        if any(key in name for key in ("vertical", "level_offsets", "embedding", "output_layer"))
    }
    assert len(level_params) == 2 * 6 + 10 + 2 + 2  # six vertical operators, ten sub-blocks, embedding, head
    for name, p in level_params.items():
        # Optimizers that split by dimension (Muon / NorMuon) need matrices as 4-D and biases as 1-D.
        assert p.ndim in (1, 4), name
        # Zero-initialised terms still receive a gradient. The first decoder block's vertical
        # operator and offsets feed only the GRU and later blocks, like every other term.
        assert p.grad is not None and p.grad.abs().max() > 0, name


def test_unsupported_configurations_raise():
    with pytest.raises(Exception, match="structural"):  # Hydra wraps the encoder's ValueError
        _model(reflection_equivariance_mode="off", odd_prognostic_variables=None, odd_diagnostic_variables=None, odd_constants=None)
    encoder = _model().encoder
    with pytest.raises(NotImplementedError, match="spatial noise"):
        encoder(th.zeros(12, 40, 16, 16), spatial_noise=[th.zeros(1)])
    with pytest.raises(ValueError, match="differ from level 0"):
        names = [n for n in _model()._encoder_input_names() if n != "eastward_wind_5"]
        u3d.level_input_layout(names, len(names) - 9, _N_ATM)


@pytest.mark.skipif(not th.cuda.is_available(), reason="needs CUDA")
def test_prime_and_carry_cuda_graphs_replay_the_carried_steps():
    # Coupled inference with a carried state: one graph primes the GRU (first window),
    # another continues from the state the previous replay left (later windows).
    model = _randomise_level_terms(_model(coupled=False)).cuda()
    prog, insolation, constants = _inputs(steps=_STEPS, coupled=False, device="cuda")
    with th.no_grad():
        eager = _carried(model, prog, insolation, constants)
        set_static_hidden_state(model)
        static = [prog.clone(), insolation[:, :, :1].clone(), constants.clone()]
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):  # warm-up allocates the hidden-state buffers
            model.reset()
            model(static)
            model(static)
        th.cuda.current_stream().wait_stream(stream)
        model.reset()
        prime, carry = th.cuda.CUDAGraph(), th.cuda.CUDAGraph()
        with th.cuda.graph(prime):
            out_prime = model(static)
        with th.cuda.graph(carry, pool=prime.pool()):
            out_carry = model(static)
        outs, state = [], prog
        for k in range(_STEPS):
            static[0].copy_(state)
            static[1].copy_(insolation[:, :, k : k + 1])
            (prime if k == 0 else carry).replay()
            outs.append((out_prime if k == 0 else out_carry).clone())
            state = outs[-1][:, :, -1:, : len(_PROG)]
        replayed = th.cat(outs, dim=2)
    th.testing.assert_close(replayed, eager, rtol=1e-5, atol=1e-6)
