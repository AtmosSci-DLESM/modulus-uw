"""HEALPixUNet with ``step_output_frames``: any number of input frames in, any number out per step."""

import copy

import pytest
import torch as th

from physicsnemo.models.dlwp_healpix import HEALPixRecUNet, HEALPixUNet

from test_healpix_unet_parity import COND_DIM, _common, _structural_cln_configs
from test_reflection_recunet import _reflect_bftchw

PAIRS = [(1, 1), (2, 1), (2, 2), (1, 2)]  # (input_time_dim, step_output_frames)
OUT = 4


def _model(t_in, s, out=OUT, constraints=True, **kw):
    enc, dec = _structural_cln_configs()
    common = _common(enc, dec, out)
    common["input_time_dim"] = t_in
    if not constraints:
        common["constraints"] = None
    return HEALPixUNet(**common, step_output_frames=s, **kw).eval()


def _batch(t_in, out=OUT, batch=2):
    th.manual_seed(1)
    prog = th.randn(batch, 12, t_in, 3, 8, 8)
    di = th.randn(batch, 12, t_in + out, 1, 8, 8)  # input times, then output times
    constants = th.randn(12, 2, 8, 8)
    return [prog, di, constants]


@pytest.mark.parametrize("t_in,s", PAIRS)
def test_window_equals_chained_single_steps(t_in, s):
    th.manual_seed(0)
    model = _model(t_in, s)
    assert model.integration_steps == OUT // s
    prog, di, const = _batch(t_in)
    conds = [th.randn(2, COND_DIM) for _ in range(model.integration_steps)]
    with th.no_grad():
        y = model([prog, di, const], conditions_cln=conds)
        assert y.shape == (2, 12, OUT, 3, 8, 8)
        # One step at a time: each reads the last t_in frames (inputs, then predictions) and the
        # insolation of its own input times.
        model.output_time_dim = s
        window, chained = prog, []
        for k in range(OUT // s):
            y_k = model([window, di[:, :, k * s :], const], conditions_cln=[conds[k]])
            chained.append(y_k)
            window = th.cat([window, y_k], dim=2)[:, :, -t_in:]
    th.testing.assert_close(y, th.cat(chained, dim=2), rtol=0, atol=0)


@pytest.mark.parametrize("t_in,s", PAIRS)
def test_residual_adds_aligned_or_latest_input_frame(t_in, s):
    th.manual_seed(0)
    model = _model(t_in, s, constraints=False)
    out_layer = model.decoder.output_layer
    for p in out_layer.parameters():
        p.data.zero_()  # decoder output 0: the prediction is the residual alone
    prog, di, const = _batch(t_in)
    with th.no_grad():
        y = model([prog, di, const], conditions_cln=[th.randn(2, COND_DIM)] * model.integration_steps)
    expected = prog if s == t_in else prog[:, :, -1:].expand(-1, -1, s, -1, -1, -1)
    # Zero increments: the state never moves, so every step repeats the first step's frames.
    th.testing.assert_close(y[:, :, :s], expected)


@pytest.mark.parametrize("t_in,s", [(2, 1), (1, 2)])
def test_structural_reflection_equivariance(t_in, s):
    th.manual_seed(0)
    model = _model(t_in, s, constraints=False)
    prog, di, const = _batch(t_in, batch=1)
    reflect = lambda x, odd: th.stack([_reflect_bftchw(x[:, :, t], odd) for t in range(x.shape[2])], dim=2)
    from physicsnemo.models.dlwp_healpix_layers.reflection_ops import hpx_spatial_reflect

    const_r = hpx_spatial_reflect(const).clone()
    const_r[:, 0] *= -1  # sin_lat is odd
    conds = [th.randn(1, COND_DIM)] * model.integration_steps
    with th.no_grad():
        y = model([prog, di, const], conditions_cln=conds)
        y_r = model([reflect(prog, [2]), reflect(di, []), const_r], conditions_cln=conds)
    th.testing.assert_close(y_r, reflect(y, [2]), rtol=1e-3, atol=1e-4)


def test_block_two_frames_matches_recunet():
    """Default block stepping with two frames is unchanged: it still matches a RecUNet without GRUs."""
    th.manual_seed(0)
    enc, dec = _structural_cln_configs()
    common = _common(enc, dec, OUT)
    common["input_time_dim"] = 2
    rec = HEALPixRecUNet(**common, delta_time="6h", reset_cycle="24h").eval()
    for s in (None, 2):
        unet = HEALPixUNet(**copy.deepcopy(common), step_output_frames=s).eval()
        unet.load_state_dict(rec.state_dict())
        batch = _batch(2)
        conds = [th.randn(2, COND_DIM) for _ in range(2)]
        with th.no_grad():
            th.testing.assert_close(unet(batch, conditions_cln=conds), rec(batch, conditions_cln=conds), rtol=0, atol=0)


def test_bad_step_output_frames():
    with pytest.raises(ValueError):
        _model(2, 3)  # 4 output frames are not a multiple of 3
    with pytest.raises(NotImplementedError):
        _model(2, 1, window_noise={"_target_": "torch.nn.Identity"})
