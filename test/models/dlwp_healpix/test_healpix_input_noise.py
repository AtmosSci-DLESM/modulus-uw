import importlib.util
import math

import pytest
import torch

from physicsnemo.models.dlwp_healpix import HEALPixRecUNet
from physicsnemo.models.dlwp_healpix_layers.healpix_window_noise import WindowErrorSwap, WindowSpectralNoise
from physicsnemo.models.dlwp_healpix_layers.healpix_input_noise import (
    SpectralInputNoise,
    degree_variance,
    load_noise_spectrum,
    save_noise_spectrum,
    spectral_ramp,
)

pytest.importorskip("omegaconf")
pytest.importorskip("xarray")

has_sht = (
    torch.cuda.is_available()
    and importlib.util.find_spec("cuhpx") is not None
    and importlib.util.find_spec("earth2grid") is not None
)
requires_sht = pytest.mark.skipif(not has_sht, reason="needs CUDA, cuhpx and earth2grid")

NSIDE = 64
LMAX = 3 * NSIDE - 1
CHANNELS = ["a", "b", "c", "q"]
SCALING = {
    "a": {"mean": 0.0, "std": 1.0},
    "b": {"mean": 0.0, "std": 2.0},
    "c": {"mean": 0.0, "std": 2.0},
    "q": {"mean": 0.5, "std": 1.0},
}


def _spectrum() -> torch.Tensor:
    """Rows: a has noise in 32..120, b none, c is 4x a, q equals a."""
    ell = torch.arange(LMAX).double()
    band = (ell >= 32) & (ell <= 120)
    a = torch.zeros(LMAX, dtype=torch.float64)
    a[band] = 1e-3 * 64.0 / ell[band]
    return torch.stack([a, torch.zeros_like(a), 4.0 * a, a])


def _expected_degree_variance(row: int, std: float, ell_start=32, ell_full=64):
    window = spectral_ramp(torch.arange(LMAX), ell_start, ell_full)
    window[0] = 0.0
    return _spectrum()[row] * window.square() / std**2


@pytest.fixture
def spectrum_path(tmp_path):
    path = str(tmp_path / "spectrum.nc")
    save_noise_spectrum(path, CHANNELS, _spectrum(), {"note": "synthetic test spectrum"})
    return path


def _make(spectrum_path, **kwargs):
    kwargs.setdefault("variance_scale_range", (1.0, 1.0))
    return SpectralInputNoise(spectrum_path, CHANNELS, SCALING, **kwargs)


def _noise(module, batch, seed=0):
    """Draw noise on a zero state; returns ``[B, C, 12, H, W]``."""
    state = torch.zeros(batch, 12, 1, len(CHANNELS), NSIDE, NSIDE, device="cuda")
    torch.manual_seed(seed)
    return module(state)[:, :, 0].permute(0, 2, 1, 3, 4)


def _analyse(field):
    """Degree variance of ``[N, 12, H, W]`` face fields, averaged over N."""
    import earth2grid
    from cuhpx import SHTCUDA
    from earth2grid.healpix import HEALPIX_PAD_XY, PixelOrder

    sht = SHTCUDA(nside=NSIDE, lmax=LMAX, mmax=LMAX, quad_weights="ring")
    to_ring = (
        earth2grid.get_regridder(
            earth2grid.healpix.Grid(level=6, pixel_order=HEALPIX_PAD_XY),
            earth2grid.healpix.Grid(level=6, pixel_order=PixelOrder.RING),
        )
        .to(torch.float32)
        .to(field.device)
    )
    flat = field.reshape(field.shape[0], -1).contiguous()
    return degree_variance(sht(to_ring(flat))).mean(0).double().cpu()


def test_spectral_ramp_shape():
    ell = torch.arange(100)
    w = spectral_ramp(ell, 32, 64)
    assert torch.all(w[:33] == 0)
    assert torch.all(w[64:] == 1)
    assert torch.all(w[1:] >= w[:-1])
    assert w[48].item() == pytest.approx(0.5, abs=1e-6)
    with pytest.raises(ValueError):
        spectral_ramp(ell, 64, 64)


def test_spectrum_file_round_trip(tmp_path):
    path = str(tmp_path / "s.nc")
    save_noise_spectrum(path, CHANNELS, _spectrum())
    channels, values = load_noise_spectrum(path)
    assert channels == CHANNELS
    assert torch.equal(values, _spectrum())
    with pytest.raises(ValueError):
        save_noise_spectrum(path, CHANNELS[:2], _spectrum())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"variance_scale_range": (2.0, 1.0)},
        {"variance_scale_range": (-1.0, 1.0)},
        {"variance_scale_range": (1.0,)},
        {"amplitude": -1.0},
        {"ell_start": 64, "ell_full": 64},
        {"ell_full": LMAX + 1},
        {"nside": 48},
        {"lower_bounds": {"nope": 0.0}},
    ],
)
def test_invalid_configuration_raises(spectrum_path, kwargs):
    with pytest.raises(ValueError):
        SpectralInputNoise(spectrum_path, CHANNELS, SCALING, **kwargs)


def test_missing_spectrum_file_is_unavailable_and_training_use_raises(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        module = SpectralInputNoise(str(tmp_path / "absent.nc"), CHANNELS, SCALING)
    assert not module.available
    assert "unavailable" in caplog.text
    # No state-dict entries: checkpoints load with or without the layer.
    assert len(module.state_dict()) == 0
    with pytest.raises(RuntimeError, match="spectrum file not found"):
        module(torch.zeros(1, 12, 1, len(CHANNELS), NSIDE, NSIDE))


def test_channel_missing_from_spectrum_file_raises(spectrum_path):
    with pytest.raises(ValueError, match="no entry"):
        SpectralInputNoise(spectrum_path, CHANNELS + ["extra"], SCALING)


@requires_sht
def test_state_dict_is_empty(spectrum_path):
    assert len(_make(spectrum_path).state_dict()) == 0


@requires_sht
def test_pixel_variance_and_degree_spectrum_match_target(spectrum_path):
    module = _make(spectrum_path)
    noise = _noise(module, batch=64)
    for row, name in ((0, "a"), (2, "c")):
        target = _expected_degree_variance(row, SCALING[name]["std"])
        field = noise[:, row]
        assert field.var().item() == pytest.approx(target.sum().item(), rel=0.05)
        measured = _analyse(field)
        # Per-degree match averaged over bands of ten degrees.
        for lo in range(30, 121, 10):
            band = slice(lo, lo + 10)
            if target[band].sum() > 0:
                assert measured[band].sum().item() == pytest.approx(
                    target[band].sum().item(), rel=0.10
                )
        # Nothing at or below ell_start: the draw has no large-scale content.
        assert measured[:32].sum().item() < 1e-3 * measured.sum().item()
    # The module reports the expected RMS it will produce at scale 1.
    assert module.expected_rms["a"] == pytest.approx(
        math.sqrt(_expected_degree_variance(0, 1.0).sum().item()), rel=1e-6
    )


@requires_sht
def test_zero_spectrum_channel_gets_no_noise_and_means_are_unchanged(spectrum_path):
    noise = _noise(_make(spectrum_path), batch=16)
    assert torch.all(noise[:, 1] == 0)
    # No degree-0 term, so the spatial mean of every sample stays at zero.
    means = noise.reshape(16, len(CHANNELS), -1).mean(-1)
    assert means.abs().max().item() < 1e-3 * noise.std().item()


@requires_sht
def test_channels_and_samples_are_independent_and_draws_are_seeded(spectrum_path):
    module = _make(spectrum_path)
    noise = _noise(module, batch=32, seed=3)
    flat = noise.reshape(32, len(CHANNELS), -1)
    # a and c share a spectrum shape; their noise must still be uncorrelated.
    a, c = flat[:, 0], flat[:, 2]
    corr = (a * c).sum() / (a.norm() * c.norm())
    assert abs(corr.item()) < 0.02
    corr_samples = (flat[0, 0] * flat[1, 0]).sum() / (flat[0, 0].norm() * flat[1, 0].norm())
    assert abs(corr_samples.item()) < 0.02
    assert torch.equal(noise, _noise(module, batch=32, seed=3))
    assert not torch.equal(noise, _noise(module, batch=32, seed=4))


@requires_sht
@pytest.mark.parametrize("scale_range", [(1.0, 1.0), (0.0, 2.0), (0.0, 5.0), (3.0, 3.0)])
def test_variance_scale_range(spectrum_path, scale_range):
    lo, hi = scale_range
    module = _make(spectrum_path, variance_scale_range=scale_range)
    batch = 128
    noise = _noise(module, batch=batch)
    target = _expected_degree_variance(0, 1.0).sum().item()
    per_sample = noise[:, 0].reshape(batch, -1).var(dim=1) / target
    # Every sample sits inside [lo, hi] up to sampling noise of the pixel variance.
    assert per_sample.min().item() >= lo * 0.9 - 1e-6
    assert per_sample.max().item() <= hi * 1.1 + 1e-6
    if lo == hi:
        assert per_sample.mean().item() == pytest.approx(lo, rel=0.05)
    else:
        mean = 0.5 * (lo + hi)
        spread = (hi - lo) / math.sqrt(12 * batch)
        assert per_sample.mean().item() == pytest.approx(mean, abs=4 * spread + 0.03)
        assert per_sample.max().item() - per_sample.min().item() > 0.6 * (hi - lo)


@requires_sht
def test_amplitude_scales_standard_deviation(spectrum_path):
    base = _noise(_make(spectrum_path), batch=16, seed=1)
    doubled = _noise(_make(spectrum_path, amplitude=2.0), batch=16, seed=1)
    assert torch.allclose(doubled, 2.0 * base, rtol=1e-5, atol=1e-7)


@requires_sht
def test_lower_bounds_clamp_after_noise(spectrum_path):
    kwargs = {"variance_scale_range": (5.0, 5.0)}
    # The plain clamp; the mean-keeping rescale (the default) is tested on its own below.
    clamped = _make(spectrum_path, lower_bounds={"q": 0.0}, keep_clamped_mean=False, **kwargs)
    unclamped = _make(spectrum_path, **kwargs)
    floor = (0.0 - SCALING["q"]["mean"]) / SCALING["q"]["std"]
    state = torch.zeros(8, 12, 1, len(CHANNELS), NSIDE, NSIDE, device="cuda")
    state[:, :, :, 3] = floor  # q sits at its physical zero, so half the noise crosses it
    torch.manual_seed(0)
    out = clamped(state)
    torch.manual_seed(0)
    ref = unclamped(state)
    q = out[:, :, :, 3]
    assert q.min().item() >= floor - 1e-6
    assert (q == floor).float().mean().item() > 0.3
    assert ref[:, :, :, 3].min().item() < floor - 0.5
    # Unbounded channels, and the pixels of q the noise left above the bound, are untouched.
    assert torch.equal(out[:, :, :, :3], ref[:, :, :, :3])
    above = ref[:, :, :, 3] > floor
    assert torch.equal(q[above], ref[:, :, :, 3][above])


@requires_sht
def test_state_dtype_and_broadcast_over_time(spectrum_path):
    module = _make(spectrum_path)
    state = torch.zeros(2, 12, 3, len(CHANNELS), NSIDE, NSIDE, device="cuda", dtype=torch.bfloat16)
    out = module(state)
    assert out.dtype == torch.bfloat16
    assert out.shape == state.shape
    # One field per member and channel, shared across the time axis.
    assert torch.equal(out[:, :, 0], out[:, :, 1])
    assert torch.equal(out[:, :, 0], out[:, :, 2])
    with pytest.raises(ValueError, match="expected state"):
        module(state[:, :6])
    with pytest.raises(ValueError, match="expected state"):
        module(state[:, :, :, :2])


@requires_sht
@pytest.mark.parametrize("compiled", [False, True])
def test_works_under_bf16_autocast_and_matches_fp32_statistics(spectrum_path, compiled):
    # Training runs under autocast (and torch.compile); the transform must stay in fp32.
    module = _make(spectrum_path)
    apply = torch.compile(module, backend="eager") if compiled else module
    state = torch.zeros(16, 12, 1, len(CHANNELS), NSIDE, NSIDE, device="cuda")
    torch.manual_seed(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = apply(state)
    assert out.dtype == torch.float32
    target = _expected_degree_variance(0, SCALING["a"]["std"]).sum().item()
    assert out[:, :, 0, 0].var().item() == pytest.approx(target, rel=0.1)


@requires_sht
def test_window_open_at_every_degree_adds_noise_from_degree_one(tmp_path):
    # ell_start=0, ell_full=1: full strength at every degree >= 1, nothing at degree 0.
    ell = torch.arange(LMAX).double()
    spectrum = torch.zeros(3, LMAX, dtype=torch.float64)
    spectrum[0, (ell >= 1) & (ell <= 120)] = 1e-3 * 64.0 / ell[(ell >= 1) & (ell <= 120)]
    spectrum[1, (ell >= 20) & (ell <= 120)] = 2e-3  # nothing missing below degree 20
    names = ["a", "b", "c"]  # c has no missing variance anywhere
    path = str(tmp_path / "low.nc")
    save_noise_spectrum(path, names, spectrum)
    scaling = {n: {"mean": 0.0, "std": 1.0} for n in names}
    module = SpectralInputNoise(
        path, names, scaling, ell_start=0, ell_full=1, variance_scale_range=(1.0, 1.0)
    )
    batch = 64
    torch.manual_seed(0)
    out = module(torch.zeros(batch, 12, 1, 3, NSIDE, NSIDE, device="cuda"))
    noise = out[:, :, 0].permute(0, 2, 1, 3, 4)  # [B, C, 12, H, W]

    for ch in (0, 1):
        target = spectrum[ch]
        measured = _analyse(noise[:, ch])
        assert noise[:, ch].var().item() == pytest.approx(target.sum().item(), rel=0.05)
        for lo, hi in ((1, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 121)):
            if target[lo:hi].sum() > 0:
                assert measured[lo:hi].sum().item() == pytest.approx(target[lo:hi].sum().item(), rel=0.10)
            else:
                assert measured[lo:hi].sum().item() < 1e-3 * target.sum().item()
        # Degree 0 stays empty: the spatial mean (pinned by the budget constraints) is unchanged.
        assert measured[0].item() < 1e-6 * target.sum().item()
    means = noise.reshape(batch, 3, -1).mean(-1)
    assert means.abs().max().item() < 1e-3 * noise[:, 0].std().item()
    # A channel with zero missing variance gets exactly zero noise at every degree.
    assert torch.all(noise[:, 2] == 0)


@requires_sht
def test_window_open_at_every_degree_adds_noise_from_degree_one(tmp_path):
    # ell_start=0, ell_full=1: full strength at every degree >= 1, nothing at degree 0.
    ell = torch.arange(LMAX).double()
    spectrum = torch.zeros(3, LMAX, dtype=torch.float64)
    spectrum[0, (ell >= 1) & (ell <= 120)] = 1e-3 * 64.0 / ell[(ell >= 1) & (ell <= 120)]
    spectrum[1, (ell >= 20) & (ell <= 120)] = 2e-3  # nothing missing below degree 20
    names = ["a", "b", "c"]  # c has no missing variance anywhere
    path = str(tmp_path / "low.nc")
    save_noise_spectrum(path, names, spectrum)
    scaling = {n: {"mean": 0.0, "std": 1.0} for n in names}
    module = SpectralInputNoise(
        path, names, scaling, ell_start=0, ell_full=1, variance_scale_range=(1.0, 1.0)
    )
    batch = 64
    torch.manual_seed(0)
    out = module(torch.zeros(batch, 12, 1, 3, NSIDE, NSIDE, device="cuda"))
    noise = out[:, :, 0].permute(0, 2, 1, 3, 4)  # [B, C, 12, H, W]

    for ch in (0, 1):
        target = spectrum[ch]
        measured = _analyse(noise[:, ch])
        assert noise[:, ch].var().item() == pytest.approx(target.sum().item(), rel=0.05)
        for lo, hi in ((1, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 121)):
            if target[lo:hi].sum() > 0:
                assert measured[lo:hi].sum().item() == pytest.approx(target[lo:hi].sum().item(), rel=0.10)
            else:
                assert measured[lo:hi].sum().item() < 1e-3 * target.sum().item()
        # Degree 0 stays empty: the spatial mean (pinned by the budget constraints) is unchanged.
        assert measured[0].item() < 1e-6 * target.sum().item()
    means = noise.reshape(batch, 3, -1).mean(-1)
    assert means.abs().max().item() < 1e-3 * noise[:, 0].std().item()
    # A channel with zero missing variance gets exactly zero noise at every degree.
    assert torch.all(noise[:, 2] == 0)


@requires_sht
def test_noise_gradient_passes_through_state(spectrum_path):
    module = _make(spectrum_path)
    state = torch.zeros(1, 12, 1, len(CHANNELS), NSIDE, NSIDE, device="cuda", requires_grad=True)
    module(state).sum().backward()
    assert torch.equal(state.grad, torch.ones_like(state))


# ---------------------------------------------------------------------------
# RecUNet wiring
# ---------------------------------------------------------------------------

_ACT = {"_target_": "physicsnemo.models.layers.activations.CappedGELU", "cap_value": 10}


def _recunet(**kwargs):
    from omegaconf import DictConfig

    conv = {
        "_target_": "physicsnemo.models.dlwp_healpix_layers.ConvNeXtBlock",
        "in_channels": 3,
        "out_channels": 1,
        "activation": _ACT,
        "kernel_size": 3,
        "dilation": 1,
        "upscale_factor": 4,
        "_recursive_": True,
    }
    rec = {
        "_target_": "physicsnemo.models.dlwp_healpix_layers.ConvGRUBlock",
        "in_channels": 3,
        "kernel_size": 1,
        "_recursive_": False,
    }
    encoder = {
        "_target_": "physicsnemo.models.dlwp_healpix_layers.UNetEncoder",
        "conv_block": conv,
        "down_sampling_block": {
            "_target_": "physicsnemo.models.dlwp_healpix_layers.AvgPool",
            "pooling": 2,
        },
        "recurrent_block": rec,
        "_recursive_": False,
        "n_channels": [136, 68, 34],
        "dilations": [1, 2, 4],
    }
    decoder = DictConfig(
        {
            "_target_": "physicsnemo.models.dlwp_healpix_layers.UNetDecoder",
            "conv_block": conv,
            "up_sampling_block": {
                "_target_": "physicsnemo.models.dlwp_healpix_layers.TransposedConvUpsample",
                "in_channels": 3,
                "out_channels": 1,
                "activation": _ACT,
                "upsampling": 2,
            },
            "recurrent_block": rec,
            "output_layer": {
                "_target_": "physicsnemo.models.dlwp_healpix_layers.BasicConvBlock",
                "in_channels": 3,
                "out_channels": 2,
                "kernel_size": 1,
                "dilation": 1,
                "n_layers": 1,
            },
            "_recursive_": False,
            "n_channels": [34, 68, 136],
            "dilations": [4, 2, 1],
        }
    )
    return HEALPixRecUNet(
        encoder=DictConfig(encoder),
        decoder=decoder,
        input_channels=2,
        output_channels=2,
        n_constants=2,
        decoder_input_channels=1,
        input_time_dim=1,
        output_time_dim=4,
        presteps=1,
        enable_healpixpad=True,
        delta_time="6h",
        **kwargs,
    )


class _AddConstant(torch.nn.Module):
    """Deterministic stand-in for the noise layer that records every call."""

    def __init__(self, value):
        super().__init__()
        self.value = value
        self.calls = []

    def forward(self, state):
        self.calls.append(state.clone())
        return state + self.value


def _inputs(batch=2, size=16):
    torch.manual_seed(0)
    x = torch.randn(batch, 12, 2, 2, size, size)  # presteps + 1 time slices
    insolation = torch.randn(batch, 12, 8, 1, size, size)
    constants = torch.randn(12, 2, size, size)
    return [x, insolation, constants]


def _zero_decoder(model):
    # Zero decoder weights make every step the identity on the prognostics, so each
    # output is exactly the perturbed state that step received.
    with torch.no_grad():
        for p in model.decoder.parameters():
            p.zero_()
    return model


def test_recunet_default_has_no_noise_and_is_unchanged_in_train_mode():
    model = _zero_decoder(_recunet())
    assert model.input_noise is None
    inputs = _inputs()
    model.train()
    out = model(inputs)
    assert torch.equal(out[:, :, 0], inputs[0][:, :, 1])


def test_recunet_perturbs_initial_state_once_and_every_fed_back_state():
    c = 0.25
    model = _zero_decoder(_recunet())
    fake = _AddConstant(c)
    model.input_noise = fake
    inputs = _inputs()
    x = inputs[0]
    model.train()
    out = model(inputs)
    steps = out.shape[2]
    assert steps == 4
    # initial state perturbed once (warm-up and current share it), then three fed-back states
    assert len(fake.calls) == 4
    assert torch.equal(fake.calls[0], x)  # the whole initial-state tensor, once
    for k in range(steps):
        expected = x[:, :, 1] + c * (k + 1)
        assert torch.allclose(out[:, :, k, :2], expected, atol=1e-6)
    # fed-back calls received the previous (already perturbed) prediction
    for k in range(1, 4):
        assert torch.allclose(fake.calls[k][:, :, 0], x[:, :, 1] + c * k, atol=1e-6)
    # The caller's tensor is not modified in place.
    assert torch.equal(x, _inputs()[0])


def test_recunet_eval_mode_is_noise_free_and_matches_model_without_noise():
    model = _zero_decoder(_recunet())
    fake = _AddConstant(1.0)
    model.input_noise = fake
    model.eval()
    inputs = _inputs()
    with torch.no_grad():
        noisy = model(inputs)
        reference = _zero_decoder(_recunet()).eval()(inputs)
    assert fake.calls == []
    assert torch.equal(noisy, reference)


def test_recunet_residual_and_constraints_see_the_perturbed_input():
    seen = []

    class Recorder(torch.nn.Module):
        def forward(self, prediction, input):
            seen.append(input.clone())
            return prediction

    c = 0.5
    model = _zero_decoder(_recunet())
    model.input_noise = _AddConstant(c)
    model.constraints = [Recorder()]
    inputs = _inputs()
    model.train()
    model(inputs)
    assert len(seen) == 4
    assert torch.allclose(seen[0][:, :, 0], inputs[0][:, :, 1] + c, atol=1e-6)


@requires_sht
def test_recunet_builds_noise_from_config_and_adds_no_state(spectrum_path):
    names = ["x0", "x1"]
    path = spectrum_path.replace("spectrum.nc", "two.nc")
    save_noise_spectrum(path, names, _spectrum()[:2, :47])
    cfg = {
        "_target_": "physicsnemo.models.dlwp_healpix_layers.healpix_input_noise.SpectralInputNoise",
        "spectrum_path": path,
        "in_channels": names,
        "scaling": {n: {"mean": 0.0, "std": 1.0} for n in names},
        "nside": 16,
        "lmax": 47,
        "ell_start": 4,
        "ell_full": 8,
        "variance_scale_range": [0.0, 2.0],
    }
    model = _recunet(input_noise=cfg)
    assert isinstance(model.input_noise, SpectralInputNoise)
    assert model.input_noise.scale_hi == 2.0
    assert len(model.state_dict()) == len(_recunet().state_dict())


def _band_limited_error(module, batch, ell_max=100, seed=0):
    """``[B, 12, 1, C, H, W]`` error field with power only at 1 <= l <= ell_max, where the transform round trip is exact."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    L = module.lmax
    ell = torch.arange(L, device="cuda")[:, None].expand(L, L)
    m = torch.arange(L, device="cuda")[None, :].expand(L, L)
    mask = ((m <= ell) & (ell >= 1) & (ell <= ell_max)).float()
    n = batch * len(CHANNELS)
    re = torch.randn(n, L, L, device="cuda", generator=gen) * mask
    im = torch.randn(n, L, L, device="cuda", generator=gen) * mask * (m > 0).float()
    field = module._from_ring(module._isht(torch.complex(re, im)).float().contiguous())
    return field.reshape(batch, len(CHANNELS), 12, NSIDE, NSIDE).permute(0, 2, 1, 3, 4).unsqueeze(2)


def _window_power_ratio(module, err, seed=0):
    """Noise power over error power per sample and channel, ``[B, C]`` (alpha**2 per sample)."""
    torch.manual_seed(seed)
    noise = module(torch.zeros_like(err), err)
    return noise.square().mean(dim=(1, 2, 4, 5)) / err.square().mean(dim=(1, 2, 4, 5))


@requires_sht
@pytest.mark.parametrize("alpha_range", [None, (1.0, 1.0), (0.0, 2.0)])
def test_window_noise_level(alpha_range):
    module = WindowSpectralNoise(CHANNELS, SCALING, alpha=1.0, nside=NSIDE, alpha_range=alpha_range).to("cuda")
    batch = 8 if alpha_range in (None, (1.0, 1.0)) else 256
    ratio = _window_power_ratio(module, _band_limited_error(module, batch))
    # One level per sample, shared by all its channels.
    assert torch.allclose(ratio, ratio[:, :1].expand_as(ratio), rtol=2e-3)
    level = ratio[:, 0].sqrt().cpu()
    if alpha_range in (None, (1.0, 1.0)):
        assert level.numpy() == pytest.approx(1.0, rel=2e-3)
    else:  # U(0, 2): every level inside the range, spread over it, mean 1, mean power 4/3
        assert level.min().item() >= 0.0 and level.max().item() <= 2.0 * (1 + 2e-3)
        assert level.min().item() < 0.2 and level.max().item() > 1.8
        assert level.mean().item() == pytest.approx(1.0, abs=0.15)
        assert level.square().mean().item() == pytest.approx(4.0 / 3.0, abs=0.25)


@pytest.mark.parametrize("bad", [(1.0, 0.5), (-0.1, 1.0), (0.0, 1.0, 2.0)])
def test_window_noise_alpha_range_rejects_bad_ranges(bad):
    with pytest.raises(ValueError):
        WindowSpectralNoise(CHANNELS, SCALING, nside=NSIDE, alpha_range=bad)


def _dry_state_and_error(batch=4, side=8, seed=0):
    """q sits a little above its physical zero, so much of a unit-variance noise crosses it."""
    gen = torch.Generator().manual_seed(seed)
    floor = (0.0 - SCALING["q"]["mean"]) / SCALING["q"]["std"]
    state = torch.randn(batch, 12, 1, len(CHANNELS), side, side, generator=gen)
    state[:, :, :, 3] = floor + 0.2 * torch.rand(batch, 12, 1, side, side, generator=gen)
    return state, torch.randn(state.shape, generator=gen), floor


@pytest.mark.parametrize("keep", [True, False])
def test_window_noise_clamp_keeps_bounded_channel_mean(keep):
    state, err, floor = _dry_state_and_error()
    module = WindowErrorSwap(CHANNELS, SCALING, lower_bounds={"q": 0.0}, keep_clamped_mean=keep)
    plain = WindowErrorSwap(CHANNELS, SCALING, lower_bounds={"q": 0.0}, keep_clamped_mean=False)
    out, ref = module(state, err), plain(state, err)
    q, q0 = out[:, :, :, 3], state[:, :, :, 3]
    assert q.min().item() >= floor - 1e-6
    assert torch.equal(out[:, :, :, :3], ref[:, :, :, :3])  # unbounded channels: noise only
    mean, mean0 = q.mean(dim=(1, 3, 4)), q0.mean(dim=(1, 3, 4))  # per sample and time
    if keep:
        assert torch.allclose(mean, mean0, atol=1e-5)
    else:  # the plain clamp adds water: the case the rescale exists for
        assert (mean > mean0 + 0.05).all()
    assert module(state.bfloat16(), err.bfloat16()).dtype == torch.bfloat16


def test_clamp_keep_mean_gradient_is_finite_and_identity_off_bound():
    state, err, _ = _dry_state_and_error()
    state.requires_grad_(True)
    WindowErrorSwap(CHANNELS, SCALING, lower_bounds={"q": 0.0})(state, err).sum().backward()
    assert torch.isfinite(state.grad).all()
    assert torch.equal(state.grad[:, :, :, :3], torch.ones_like(state.grad[:, :, :, :3]))


@requires_sht
def test_spectral_input_noise_keeps_bounded_channel_mean_by_default(spectrum_path):
    floor = (0.0 - SCALING["q"]["mean"]) / SCALING["q"]["std"]
    state = torch.zeros(8, 12, 1, len(CHANNELS), NSIDE, NSIDE, device="cuda")
    state[:, :, :, 3] = floor + 0.05
    out = _make(spectrum_path, lower_bounds={"q": 0.0}, variance_scale_range=(5.0, 5.0))(state)
    q = out[:, :, :, 3]
    assert q.min().item() >= floor - 1e-6
    assert torch.allclose(q.mean(dim=(1, 3, 4)), state[:, :, :, 3].mean(dim=(1, 3, 4)), atol=1e-5)


def test_fed_back_state_tiles_truth_over_folded_ensemble_members():
    """With n members folded into the batch (member-major), each member's error is against its own sample's truth."""
    from types import SimpleNamespace

    seen = {}

    def record(state, err):
        seen["err"] = err
        return state

    b, n, c = 2, 2, 3
    truth = torch.randn(b, 12, 2, c, 4, 4)
    stub = SimpleNamespace(window_noise=record, training=True, _train_target=truth, input_channels=c)
    prev = truth[:, :, :1].repeat(n, 1, 1, 1, 1, 1) + 1.0  # every member is off its truth by exactly 1
    HEALPixRecUNet._fed_back_state(stub, prev, step=1, level=None)
    assert seen["err"].shape == prev.shape
    assert torch.allclose(seen["err"], torch.ones_like(prev))


@pytest.mark.parametrize("kind", ["swap", "spectral"])
def test_window_noise_shared_by_ensemble_members(kind):
    """Member-major rows m * B + b get sample b's noise, built from the ensemble-mean error."""
    if kind == "spectral" and not has_sht:
        pytest.skip("needs CUDA, cuhpx and earth2grid")
    M, B = 2, 3
    if kind == "swap":
        make, device, side = (lambda n: WindowErrorSwap(CHANNELS, SCALING, n_members=n)), "cpu", 8
    else:
        make, device, side = (lambda n: WindowSpectralNoise(CHANNELS, SCALING, nside=NSIDE, n_members=n).to("cuda")), "cuda", NSIDE
    gen = torch.Generator().manual_seed(0)
    err = torch.randn(M * B, 12, 1, len(CHANNELS), side, side, generator=gen).to(device)
    zeros = torch.zeros_like(err)
    torch.manual_seed(1)
    noise = make(M)(zeros, err).view(M, B, *err.shape[1:])
    assert torch.equal(noise[0], noise[1])  # every member of a sample gets the same noise
    for b in range(1, B):  # samples still differ
        assert not torch.allclose(noise[0, 0], noise[0, b])
    torch.manual_seed(1)
    ref = make(1)(zeros[:B], err.view(M, B, *err.shape[1:]).mean(0))
    assert torch.allclose(noise[0], ref, atol=1e-6)
    with pytest.raises(ValueError):
        make(M)(zeros[:B], err[:B])  # 3 rows cannot hold 2 members per sample


@requires_sht
def test_window_noise_other_sample_source():
    """source='other_sample': sample b's shared noise is the own-source noise of sample b - 1's ensemble-mean error."""
    M, B = 2, 3
    make = lambda n, src: WindowSpectralNoise(CHANNELS, SCALING, nside=NSIDE, n_members=n, source=src).to("cuda")
    gen = torch.Generator().manual_seed(0)
    err = torch.randn(M * B, 12, 1, len(CHANNELS), NSIDE, NSIDE, generator=gen).to("cuda")
    zeros = torch.zeros_like(err)
    torch.manual_seed(1)
    noise = make(M, "other_sample")(zeros, err).view(M, B, *err.shape[1:])
    assert torch.equal(noise[0], noise[1])  # members still share their sample's noise
    torch.manual_seed(1)
    mean_err = err.view(M, B, *err.shape[1:]).mean(0)
    ref = make(1, "own")(zeros[:B], torch.roll(mean_err, shifts=1, dims=0))
    assert torch.allclose(noise[0], ref, atol=1e-6)
    torch.manual_seed(1)
    own = make(M, "own")(zeros, err).view(M, B, *err.shape[1:])
    assert not torch.allclose(own[0], noise[0])
    with pytest.raises(ValueError):
        make(M, "neighbour")


def test_other_sample_guard_on_bind():
    """Noisy steps (T - 1) must stay below the samples per rank, or borrowed noise wraps back to the sample itself."""

    class Src:
        source = "other_sample"

    stub = type("Stub", (), {"window_noise": Src(), "_train_target": None})()
    HEALPixRecUNet.bind_train_targets(stub, torch.zeros(4, 12, 4, 2, 2, 2))  # 3 noisy steps < 4 samples
    with pytest.raises(ValueError):
        HEALPixRecUNet.bind_train_targets(stub, torch.zeros(3, 12, 4, 2, 2, 2))
    stub.window_noise.source = "own"
    HEALPixRecUNet.bind_train_targets(stub, torch.zeros(1, 12, 4, 2, 2, 2))
