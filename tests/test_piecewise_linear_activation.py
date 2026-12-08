from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import pytest

from measured_activation import (
    MeasuredPiecewiseLinearReLU6Activation,
    PiecewiseLinearActivation,
    configure_measured_activation_corner_mode,
)
from measured_activation_fused import triton


ALL_CURVES = (Path(__file__).resolve().parents[1] / "hardware_data" /
              "relu_current_0p2uA_all.csv")
RAW_TT_COLUMN = (
    "/IPRB_OUT/PLUS (modelFiles=cln22ull_1d8_elk_v1d3_2p1_"
    "shrink0d855_embedded_usage_config.scs:top_tt,Vbn_value=0,"
    "VDD_VALUE=1,temperature=25) Y")

def _write_curve(tmp_path):
    curve_path = tmp_path / "curve.csv"
    curve_path.write_text(
        "Vin,Vout_TT,Vout_SS\n"
        "-0.3,0.0,-0.01\n"
        "0.0,0.03,0.02\n"
        "0.3,0.21,0.18\n")
    return curve_path


def _write_nonuniform_curve(tmp_path):
    curve_path = tmp_path / "nonuniform_curve.csv"
    curve_path.write_text(
        "Vin,Vout_TT,Vout_SS\n"
        "-0.3,0.0,-0.01\n"
        "-0.07,0.02,0.01\n"
        "0.3,0.21,0.18\n")
    return curve_path


def _write_mc_curve(directory):
    directory.mkdir()
    curve_path = directory / "tt_25_1.csv"
    curve_path.write_text(
        '"/Vout (VDD=1.2,temperature=25,mcparamset=1) X",'
        '"/Vout (VDD=1.2,temperature=25,mcparamset=1) Y"\n'
        "-0.6,0.6\n"
        "0.0,0.63\n"
        "0.6,1.1\n")
    return curve_path


def test_piecewise_linear_matches_scaled_table_and_midpoints(tmp_path):
    activation = PiecewiseLinearActivation(
        _write_curve(tmp_path), v_dd=0.1, corner="TT")
    x = torch.tensor([-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2])

    expected = torch.tensor([0.0, 0.0, 0.005, 0.01, 0.04, 0.07, 0.07])
    assert torch.allclose(activation(x), expected, atol=1e-7, rtol=1e-6)
    assert activation.uniform_grid


def test_fixed_output_reference_is_scoped_to_0906_relu_bank(tmp_path):
    new_curve = _write_mc_curve(tmp_path / "0906_RELU_Voltage")
    other_curve = _write_mc_curve(tmp_path / "another_absolute_vout_bank")

    new_activation = PiecewiseLinearActivation(
        new_curve, v_dd=0.5, corner="MC1")
    other_activation = PiecewiseLinearActivation(
        other_curve, v_dd=0.5, corner="MC1")

    assert torch.allclose(
        new_activation.curves["MC1"], torch.tensor([0.0, 0.03, 0.5]))
    assert torch.allclose(
        other_activation.curves["MC1"], torch.tensor([0.6, 0.63, 1.1]))


def test_0906_directory_loads_curves_from_every_file(tmp_path):
    curve_dir = tmp_path / "0906_RELU_Voltage"
    first_curve = _write_mc_curve(curve_dir)
    second_curve = curve_dir / "ff_-20_0.csv"
    second_curve.write_text(first_curve.read_text().replace('VDD=1.2,', 'VDD=1.176,'))

    activation = PiecewiseLinearActivation(
        curve_dir, v_dd=0.5, corner="TT_25_1_MC1")

    assert activation.corner_names == ("FF_-20_0_MC1", "TT_25_1_MC1")
    assert torch.allclose(
        activation.curves["FF_-20_0_MC1"], torch.tensor([0.012, 0.042, 0.512]))


def test_0906_supply_offsets_and_explicit_legacy_mode(tmp_path):
    curve_dir = tmp_path / "0906_RELU_Voltage"
    template = _write_mc_curve(curve_dir).read_text()
    x = torch.tensor([-0.5, 0.0, 0.5])
    for voltage, supply, offset in ((0, 1.176, 0.588), (1, 1.2, 0.600),
                                    (2, 1.224, 0.612)):
        path = curve_dir / f"tt_25_{voltage}.csv"
        path.write_text(template.replace('VDD=1.2,', f'VDD={supply},'))
        default = PiecewiseLinearActivation(path, v_dd=0.5, corner="MC1")
        adapted = PiecewiseLinearActivation(
            path, v_dd=0.5, corner="MC1", adapt_relu_offset=True)
        legacy = PiecewiseLinearActivation(
            path, v_dd=0.5, corner="MC1", adapt_relu_offset=False)
        expected = torch.tensor([0.6 - offset, 0.63 - offset, 1.1 - offset])
        assert torch.allclose(adapted.curves["MC1"], expected, atol=1e-7)
        assert torch.equal(default(x), adapted(x))
        assert torch.allclose(legacy.curves["MC1"], torch.tensor([0., 0.03, 0.5]))
        assert torch.allclose(adapted(x), expected * (0.5 / 0.6), atol=1e-7)

    other = _write_mc_curve(tmp_path / "other_bank")
    enabled = PiecewiseLinearActivation(other, v_dd=0.5, corner="MC1", adapt_relu_offset=True)
    disabled = PiecewiseLinearActivation(other, v_dd=0.5, corner="MC1", adapt_relu_offset=False)
    assert torch.equal(enabled(x), disabled(x))


def test_piecewise_linear_gradient_is_local_segment_slope(tmp_path):
    activation = PiecewiseLinearActivation(
        _write_curve(tmp_path), v_dd=0.1, corner="TT")
    x = torch.tensor([-0.2, -0.05, 0.05, 0.2], requires_grad=True)

    activation(x).sum().backward()

    assert torch.allclose(
        x.grad, torch.tensor([0.0, 0.1, 0.6, 0.0]),
        atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('fused', [False, True])
def test_corner_rail_cached_during_inference_supports_later_backward(tmp_path, device, fused):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from voltage_rails import _rail_tensor, rail_context
    _rail_tensor.cache_clear()
    try:
        activation = PiecewiseLinearActivation(
            _write_curve(tmp_path), v_dd=.1, corner='TT',
            fuse_measured_activation=fused).to(device)
        with torch.inference_mode(), rail_context(.588):
            activation(torch.tensor([.05], device=device))
        cached = _rail_tensor(.588, activation.v_dd.device, torch.float32)
        assert not torch.is_inference(cached)
        x = torch.tensor([.05], device=device, requires_grad=True)
        with rail_context(.588):
            activation(x).sum().backward()
        torch.testing.assert_close(x.grad, x.new_tensor([.6]))
    finally:
        _rail_tensor.cache_clear()


@pytest.mark.skipif(
    not torch.cuda.is_available() or triton is None,
    reason="CUDA and Triton are required for fused activation")
def test_fused_piecewise_linear_matches_torch_forward_and_backward(
        tmp_path, monkeypatch):
    activation = PiecewiseLinearActivation(
        _write_curve(tmp_path), v_dd=0.1, corner="TT",
        fuse_measured_activation=True).cuda()
    activation.set_coordinate_pullback_scale(0.37)
    fused_input = torch.linspace(
        -0.2, 0.2, 1003, device="cuda", requires_grad=True)
    fused = activation(fused_input)
    fused.square().sum().backward()
    fused_gradient = fused_input.grad.clone()
    assert activation._last_interpolation_backend == "triton"

    monkeypatch.setattr(
        "measured_activation.fused_piecewise_linear",
        lambda *args, **kwargs: None)
    torch_input = fused_input.detach().clone().requires_grad_()
    expected = activation(torch_input)
    expected.square().sum().backward()

    assert torch.equal(fused, expected)
    assert torch.equal(fused_gradient, torch_input.grad)


@pytest.mark.skipif(
    not torch.cuda.is_available() or triton is None,
    reason="CUDA and Triton are required for fused activation")
def test_fused_piecewise_linear_matches_torch_nan_gradient(tmp_path):
    activation = PiecewiseLinearActivation(
        _write_curve(tmp_path), v_dd=0.1, corner="TT",
        fuse_measured_activation=True).cuda()
    fused_input = torch.tensor([float("nan")], device="cuda",
                               requires_grad=True)
    fused = activation(fused_input)
    fused.sum().backward()
    assert activation._last_interpolation_backend == "triton"

    activation.fuse_measured_activation = False
    torch_input = fused_input.detach().clone().requires_grad_()
    expected = activation(torch_input)
    expected.sum().backward()

    assert torch.isnan(fused).all() and torch.isnan(expected).all()
    assert torch.equal(fused_input.grad, torch_input.grad)
    assert torch.equal(fused_input.grad, torch.zeros_like(fused_input))


@pytest.mark.skipif(
    not torch.cuda.is_available() or triton is None,
    reason="CUDA and Triton are required for fused activation")
@pytest.mark.parametrize("uniform", (False, True))
@pytest.mark.parametrize("sharing", ("per_model", "per_layer", "per_spin"))
@pytest.mark.parametrize("pullback", (None, 0.37))
def test_fused_piecewise_linear_matches_all_training_modes(
        tmp_path, uniform, sharing, pullback):
    curve_path = (
        _write_curve(tmp_path) if uniform else
        _write_nonuniform_curve(tmp_path))
    activation = PiecewiseLinearActivation(
        curve_path, v_dd=0.1, corner="TT", curve_sharing=sharing,
        curve_seed=23, fuse_measured_activation=True).cuda()
    activation.set_coordinate_pullback_scale(pullback)
    source = torch.linspace(-0.2, 0.2, 120, device="cuda").reshape(
        2, 3, 4, 5)
    upstream = torch.linspace(-0.7, 0.9, source.numel(), device="cuda").reshape_as(
        source)

    fused_input = source.clone().requires_grad_()
    fused = activation(fused_input)
    fused.backward(upstream)
    fused_gradient = fused_input.grad.clone()
    assert activation._last_interpolation_backend == "triton"

    activation.fuse_measured_activation = False
    torch_input = source.clone().requires_grad_()
    expected = activation(torch_input)
    expected.backward(upstream)

    assert torch.equal(fused, expected)
    assert torch.equal(fused_gradient, torch_input.grad)


def test_piecewise_linear_fusion_option_disables_fused_backend(tmp_path):
    activation = PiecewiseLinearActivation(
        _write_curve(tmp_path), v_dd=0.1, corner="TT",
        fuse_measured_activation=False)
    activation(torch.tensor([0.01]))
    assert activation._last_interpolation_backend == "torch"


def test_endpoint_normalization_scales_entire_curve(tmp_path):
    curve_path = _write_curve(tmp_path)
    original = PiecewiseLinearActivation(
        curve_path, v_dd=0.1, corner="TT",
        normalize_positive_endpoint=False)
    normalized = PiecewiseLinearActivation(
        curve_path, v_dd=0.1, corner="TT",
        normalize_positive_endpoint=True)
    x = torch.tensor([0.0, 0.1, 0.2])
    expected_factor = 0.3 / 0.21

    assert torch.allclose(
        normalized(x), original(x) * expected_factor,
        atol=1e-7, rtol=1e-6)
    assert torch.allclose(normalized(torch.tensor(0.1)), torch.tensor(0.1))


def test_coordinate_pullback_matches_phi_beta_x_over_beta(tmp_path):
    curve_path = _write_curve(tmp_path)
    reference = PiecewiseLinearActivation(curve_path, v_dd=0.1, corner="TT")
    pullback = PiecewiseLinearActivation(curve_path, v_dd=0.1, corner="TT")
    beta_c = torch.tensor(0.4)
    x = torch.tensor([-0.15, 0.05, 0.2], requires_grad=True)

    expected = reference(beta_c * x) / beta_c
    pullback.set_coordinate_pullback_scale(beta_c)
    actual = pullback(x)
    actual.sum().backward()

    assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6)
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_curves_are_fixed_and_checkpoint_neutral(tmp_path):
    activation = PiecewiseLinearActivation(
        _write_curve(tmp_path), v_dd=0.1, corner="TT")

    assert list(activation.parameters()) == []
    assert activation.state_dict() == {}
    assert activation.corner_names == ("TT", "SS")
    activation.select_corner("SS")
    assert activation.active_corner == "SS"


def test_raw_all_corner_table_and_tt_alias():
    activation = PiecewiseLinearActivation(ALL_CURVES, v_dd=0.1, corner="TT")

    assert len(activation.corner_names) == 45
    assert activation.active_corner == "TT_VDD1_T25"
    assert activation.corner_columns[activation.active_corner] == RAW_TT_COLUMN
    activation.select_corner(RAW_TT_COLUMN)
    assert activation.active_corner == "TT_VDD1_T25"


def test_random_corner_is_shared_once_per_top_level_training_forward():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = PiecewiseLinearActivation(ALL_CURVES, 0.1, "TT")
            self.second = PiecewiseLinearActivation(ALL_CURVES, 0.1, "TT")

        def forward(self, x):
            first = self.first(x)
            assert self.first.active_corner == self.second.active_corner
            return self.second(first)

    model = Toy()
    assert configure_measured_activation_corner_mode(
        model, "random_per_forward", sharing="per_model") == 2
    model.train()
    with patch(
            "torch.randint",
            side_effect=(torch.tensor([3]), torch.tensor([4]),
                         torch.tensor([5]))) as randint:
        model(torch.tensor([0.0]))
        assert model.first.active_corner == model.second.active_corner
        assert model._last_measured_activation_corner == model.first.active_corner

        model.eval()
        model(torch.tensor([0.0]))
        eval_corner = model.first.corner_names[4]
        assert model.first.active_corner == eval_corner
        assert model.second.active_corner == eval_corner
        assert model._last_measured_activation_corner == eval_corner

        model(torch.tensor([0.0]))
        next_eval_corner = model.first.corner_names[5]
        assert model.first.active_corner == next_eval_corner
        assert model.second.active_corner == next_eval_corner
        assert next_eval_corner != eval_corner
    assert randint.call_count == 3


def test_random_per_forward_defaults_to_one_curve_per_layer():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = PiecewiseLinearActivation(ALL_CURVES, 0.1, "TT")
            self.second = PiecewiseLinearActivation(ALL_CURVES, 0.1, "TT")

        def forward(self, x):
            return self.second(self.first(x))

    model = Toy().train()
    configure_measured_activation_corner_mode(model, "random_per_forward")
    with patch("torch.randint", return_value=torch.tensor([1, 2])):
        model(torch.tensor([0.0]))

    assert model.first.active_corner == model.first.corner_names[1]
    assert model.second.active_corner == model.second.corner_names[2]
    assert model._last_measured_activation_corner == (
        model.first.corner_names[1], model.second.corner_names[2])


def test_random_per_forward_supports_per_spin_training():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = PiecewiseLinearActivation(
                ALL_CURVES, 0.1, "TT")

        def forward(self, x):
            return self.activation(x)

    model = Toy().train()
    configure_measured_activation_corner_mode(
        model, "random_per_forward", sharing="per_spin")
    samples = iter((
        torch.zeros((1, 3, 4, 4), dtype=torch.long),
        torch.ones((1, 3, 4, 4), dtype=torch.long),
        torch.full((1, 3, 4, 4), 2, dtype=torch.long),
    ))
    with patch("torch.randint", side_effect=lambda *args, **kwargs: next(samples)):
        model(torch.zeros(2, 3, 4, 4))

        assert model.activation.curve_sharing == "per_spin"
        assert model.activation._sampled_curve_indices.shape == (1, 3, 4, 4)

        model.eval()
        model(torch.zeros(2, 3, 4, 4))
        eval_indices = model.activation._sampled_curve_indices.clone()
        assert model.activation.curve_sharing == "per_spin"
        model(torch.zeros(2, 3, 4, 4))
        assert not torch.equal(
            model.activation._sampled_curve_indices, eval_indices)


def test_piecewise_linear_relu6_uses_same_scaling_modes(tmp_path):
    curve_path = _write_curve(tmp_path)
    original = MeasuredPiecewiseLinearReLU6Activation(
        curve_path, corner="TT", normalize_positive_endpoint=False)
    normalized = MeasuredPiecewiseLinearReLU6Activation(
        curve_path, corner="TT", normalize_positive_endpoint=True)

    assert torch.allclose(original(torch.tensor(6.0)), torch.tensor(4.2))
    assert torch.allclose(normalized(torch.tensor(6.0)), torch.tensor(6.0))
    assert torch.allclose(normalized(torch.tensor(9.0)), torch.tensor(6.0))
