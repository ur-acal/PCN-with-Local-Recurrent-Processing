import tempfile
import copy
import math

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from baseline.cifar_resnet import (
    AvgPoolChannelPad,
    CIFARResNet,
    ChannelZeroPad,
    WideBasicBlock,
    WideResNetCIFAR,
    wrn_28_2_cifar_avgpool,
    wrn_28_2_cifar_avgpool_shortcut,
    wrn_28_2_cifar_nobn_avgpool,
    wrn_28_2_cifar_nobn_avgpool_shortcut,
    wrn_28_2_cifar_nobn_no_bias_avgpool,
    wrn_28_2_cifar_nobn_no_bias_avgpool_shortcut,
)
from baseline.evaluate_physical_feedforward_cifar import (
    classify_checkpoint_state_dict,
    prepare_flattened_checkpoint_for_evaluation,
)
from feedforward_validation import FeedForwardCNNValidator
from measured_activation import (
    MEASURED_ACTIVATION_TYPES,
    configure_feedforward_activation_pullback,
    configure_feedforward_measured_activation,
    configure_measured_activation_corner_mode,
    feedforward_measured_activation_factory,
)
from measured_pooling import (
    MeasuredAvgPool2d,
    configure_feedforward_measured_pooling,
)


@pytest.mark.parametrize('corner_rails', [False, True])
@pytest.mark.parametrize('level', [0, 1, 2])
def test_pooling_buffer_absolute_voltage_reference_and_gradient(level, corner_rails):
    """Independent NumPy reference, including both physical and model clamps."""
    import numpy as np
    from measured_pooling import BufferedAvgPool2d
    corner = f'FS_V{level}_T0'
    pool = BufferedAvgPool2d(2, corner=corner, v_dd=.6, seed=1).double().eval()
    inputs = torch.tensor([-.9, -.6, -.3, 0., .3, .6, .9], dtype=torch.float64)
    x = inputs[:, None, None, None].expand(-1, 100, 2, 2).clone().requires_grad_()
    selected = torch.tensor(pool._ft_corner_curve_indices[corner]).reshape(100, 1, 1)
    pool._curve_assignments[(None, (100, 1, 1))] = selected
    from voltage_rails import rail_context
    rail = (1.176, 1.2, 1.224)[level]/2 if corner_rails else .6
    with rail_context(rail if corner_rails else None):
        result = pool(x)
    S = pool.buffer_supplies[selected.flatten()].numpy()
    expected = np.column_stack([
        np.clip(np.interp(np.clip(inputs.numpy()+s/2, 0, s),
            pool.buffer_grid[i].numpy(), pool.buffer_values[i].numpy()), 0, s)-s/2
        for i, s in zip(selected.flatten(), S)])
    expected = np.clip(expected, -rail, rail)
    np.testing.assert_allclose(result.detach().numpy()[:, :, 0, 0], expected, atol=1e-12)
    result.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0].abs().max() == 0 and x.grad[-1].abs().max() == 0
    # At signed zero, averaging contributes 1/4 of the measured segment slope.
    i = int(selected.flatten()[0]); grid = pool.buffer_grid[i].numpy()
    values = pool.buffer_values[i].numpy(); query = S[0]/2
    left = np.searchsorted(grid, query, side='right')-1
    slope = (values[left+1]-values[left])/(grid[left+1]-grid[left])
    assert float(x.grad[3, 0, 0, 0]) == pytest.approx(slope/4)


def test_pooling_buffer_assignment_lifetime_sites_and_batch_sharing():
    from measured_pooling import BufferedAvgPool2d
    pool = BufferedAvgPool2d(2, corner='TT_V1_T1', seed=12).eval()
    state = torch.random.get_rng_state()
    x = torch.zeros(2, 8, 8, 8)
    first = pool(x, pool_id=3)
    assert torch.equal(first[0], first[1])
    assert torch.equal(first[:1], pool(x[:1], pool_id=3))
    assignment = pool._curve_assignments[(3, (8, 4, 4))].clone()
    pool(x, pool_id=4)
    assert not torch.equal(assignment, pool._curve_assignments[(4, (8, 4, 4))])
    assert assignment.unique().numel() < assignment.numel()  # replacement
    pool.reset_measured_pooling()
    pool(x, pool_id=3)
    assert not torch.equal(assignment, pool._curve_assignments[(3, (8, 4, 4))])
    assert torch.equal(state, torch.random.get_rng_state())
    pool.train()
    pool(x, pool_id=3); before = pool._curve_assignments[(3, (8, 4, 4))].clone()
    pool(x, pool_id=3)
    assert not torch.equal(before, pool._curve_assignments[(3, (8, 4, 4))])


def test_pooling_buffer_mixed_supply_and_coordinate_pullback():
    from measured_pooling import BufferedAvgPool2d
    pool = BufferedAvgPool2d(1, input_scale=.1, seed=3).eval()
    indices = torch.tensor([pool._ft_corner_curve_indices[f'TT_V{v}_T1'][0] for v in range(3)])
    pool._curve_assignments[(None, (3, 1, 1))] = indices.reshape(3, 1, 1)
    result = pool(torch.zeros(2, 3, 1, 1))
    reference = BufferedAvgPool2d(1, seed=3).eval()
    reference._curve_assignments[(None, (3, 1, 1))] = indices.reshape(3, 1, 1)
    torch.testing.assert_close(result, reference(torch.zeros(2, 3, 1, 1))/.1)
    assert pool.buffer_supplies[indices].unique().numel() == 3
    with pytest.raises(ValueError, match='Unknown pooling buffer corner'):
        BufferedAvgPool2d(corner='BOGUS')


def test_pooling_buffer_ft_coupling_and_validation_reset():
    from ft_corner_sampling import configure_ft_corner_coupled_sampling
    from measured_pooling import BufferedAvgPool2d
    model = nn.Sequential(BufferedAvgPool2d(2, seed=9))
    assert configure_ft_corner_coupled_sampling(model) == ('pooling-buffer',)
    model(torch.zeros(2, 8, 8, 8))
    corner = model._last_ft_corner_coupled_corner
    pool = model[0]
    assert set(next(iter(pool._curve_assignments.values())).flatten().tolist()).issubset(
        pool._ft_corner_curve_indices[corner])
    model.eval(); pool.reset_measured_pooling()
    result = model(torch.zeros(2, 8, 8, 8))
    assert model._last_ft_corner_coupled_corner is None
    assignments = next(iter(pool._curve_assignments.values())).clone()
    assert torch.equal(result, model(torch.zeros(2, 8, 8, 8)))
    assert torch.equal(assignments, next(iter(pool._curve_assignments.values())))


def test_pooling_buffer_metadata_defaults_and_explicit_override(monkeypatch):
    import argparse
    from measured_pooling import add_pooling_args, resolve_pooling_args
    monkeypatch.delenv('MEASURED_POOLING_MODE', raising=False)
    monkeypatch.delenv('POOLING_BUFFER_SOURCE', raising=False)
    p = argparse.ArgumentParser(); add_pooling_args(p)
    assert resolve_pooling_args(p.parse_args([])).measured_pooling_mode == 'resistive'
    checkpoint = {'measured_pooling': {'mode': 'buffer', 'buffer_source': 'saved_bank'}}
    args = resolve_pooling_args(p.parse_args([]), checkpoint=checkpoint)
    assert (args.measured_pooling_mode, args.pooling_buffer_source) == ('buffer', 'saved_bank')
    args = resolve_pooling_args(p.parse_args(['--measured_pooling_mode', 'resistive']), checkpoint)
    assert args.measured_pooling_mode == 'resistive'


@pytest.mark.parametrize('table', [
    'hardware_data/mc_45_corners/coupler_low_volt_cascode',
    'hardware_data/res_vs_vin_10k_150k.csv',
])
def test_pooling_buffer_all_bank_evaluation_preserves_strict_wta(table):
    from types import SimpleNamespace
    from measured_pooling import buffer_pooling_options
    from wta import resolve_evaluation_corner
    args = SimpleNamespace(v_dd=.6, nonlinear_R_table=table)
    assert buffer_pooling_options(args, evaluation=True)['buffer_corner'] is None
    with pytest.raises(ValueError, match='requires one corner'):
        resolve_evaluation_corner(args)


def test_pooling_buffer_evaluation_corner_and_selection_protocol():
    from types import SimpleNamespace
    from measured_pooling import buffer_pooling_options
    args = SimpleNamespace(v_dd=.6, ablation_case_name='FS_V0_T0',
        nonlinear_R_table='fs_-20_0.csv')
    assert buffer_pooling_options(args, evaluation=True)['buffer_corner'] == 'FS_V0_T0'
    args.nonlinear_R_table = 'fs_25_2.csv'
    with pytest.raises(ValueError, match='corner mismatch'):
        buffer_pooling_options(args, evaluation=True)
    args.voltage_rail_mode = 'corner'
    assert buffer_pooling_options(args, evaluation=True)['buffer_corner'] == 'FS_V0_T0'
    # FT-protocol q selection must not pin pools to an inference corner.
    args.nonlinear_R_table = 'fs_-20_0.csv'
    args.selection_training_hardware = True
    assert buffer_pooling_options(args, evaluation=True)['buffer_corner'] is None


@pytest.mark.parametrize('selection,tc,corner', [
    (True, False, None), (False, True, None), (False, False, 'FS_V0_T0'),
])
def test_buffer_evaluator_all_bank_selection_and_corner_paths(
        tmp_path, monkeypatch, selection, tc, corner):
    import sys
    from baseline import evaluate_physical_feedforward_cifar as evaluator
    from measured_pooling import BufferedAvgPool2d
    checkpoint = tmp_path / 'source.pth'
    def build(*unused):
        return CIFARResNet(depth=8, base_width=2, num_classes=100)
    torch.save({'net': build().state_dict()}, checkpoint)
    argv = ['eval', '--model_name', 'resnet44_cifar', '--checkpoint', str(checkpoint),
        '--img_type', 'rgb', '--physical_level', '2', '--use_expanded_weights', 'false',
        '--tc_feedforward', str(tc).lower(), '--nonlinear_R_train_mode', 'exact_curve',
        '--enable_nonlinear_R', 'false', '--enable_measured_activation', 'false',
        '--enable_measured_pooling', 'true', '--measured_pooling_mode', 'buffer',
        '--enable_spin_variation', 'false', '--enable_summing_current_noise', 'false',
        '--enable_coupler_noise', 'false', '--enable_dtc_nonideality', 'false',
        '--enob', 'none', '--batch_size', '2', '--max_eval_batches', '1',
        '--w_bits', '5', '--weight_quant_factor_bits', '-1',
        '--selection_training_hardware', str(selection).lower(),
        '--evaluation_split', 'train' if selection else 'test',
        '--tc_method', 'euler', '--tc_num_steps', '1',
        '--result_path', str(tmp_path / 'result')]
    if corner:
        argv += ['--nonlinear_R_table', 'hardware_data/mc_45_corners/coupler_low_volt_cascode/fs_-20_0.csv']
    monkeypatch.setattr(sys, 'argv', argv)
    args = evaluator.parse_args()
    monkeypatch.setattr(evaluator, 'build_model', build)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    inputs = torch.rand(2, 3, 8, 8)
    loader = DataLoader(TensorDataset(inputs, torch.tensor([0, 1])), batch_size=2)
    monkeypatch.setattr(evaluator, 'get_test_data', lambda **kw: loader)
    monkeypatch.setattr(evaluator, 'get_bn_calibration_data', lambda **kw: loader)
    configured = []
    original = evaluator.configure_feedforward_measured_pooling
    def configure(model, **kwargs):
        result = original(model, **kwargs)
        configured.extend(m for m in model.modules() if isinstance(m, BufferedAvgPool2d))
        return result
    monkeypatch.setattr(evaluator, 'configure_feedforward_measured_pooling', configure)
    accuracy = evaluator.evaluate_once(args)
    assert 0 <= accuracy <= 100
    assert configured and all(pool.corner == corner for pool in configured)


@pytest.mark.parametrize('family', ['toggle', 'tc'])
@pytest.mark.parametrize('layout', ['shortcut', 'post_add'])
def test_feedforward_pooling_buffer_scope_and_forward_backward(family, layout):
    from measured_pooling import BufferedAvgPool2d
    model = _TinyWideResNet().eval()
    model.layer1 = nn.Sequential(WideBasicBlock(4, 8, 0., stride=2,
        avgpool_downsample_shortcut=True, avgpool_main_downsample=layout == 'post_add'))
    options = dict(physical_level=2, qat=True, R=50e3, C=500e-15,
                   v_dd=.6, one_over_q=6, weight_quant_factor_bits=None)
    if family == 'tc':
        options.update(tc_options=dict(tc_method='euler', tc_num_steps=1))
    convert_wide_resnet_to_physical(model, **options)
    configure_feedforward_measured_pooling(model, enable_nonideality=True,
        mode='buffer', buffer_corner='FS_V2_T1', v_dd=.6, seed=1)
    pools = [m for m in model.modules() if isinstance(m, BufferedAvgPool2d)]
    assert len(pools) == 2  # final GAP plus the layout's actual downsampling pool
    model.train()
    outputs = model(torch.rand(2, 4, 8, 8))
    outputs.square().mean().backward()
    assert outputs.shape == (2, 3)
    assert model.fc.weight.grad is not None and torch.isfinite(model.fc.weight.grad).all()
    for p in pools:
        assert p._curve_assignments
from physical_feedforward import (
    AveragedPhysicalBasicBlock,
    AveragedPhysicalCIFARBasicBlock,
    AveragedFeedForwardPhysicalWrapper,
    PulseFeedForwardPhysicalWrapper,
    PulsePhysicalBasicBlock,
    PulsePhysicalCIFARBasicBlock,
    convert_wide_resnet_to_physical,
    iter_physical_wrappers,
    scale_batchnorm_to_physical_domain,
)
from trainer_timm import TrainerCiFarTimmStyle
from trainer import TrainerCiFar
from ode_pc import QuantizationImpl


def test_feedforward_checkpoint_format_detection_keeps_physical_paths_distinct():
    assert classify_checkpoint_state_dict(
        {"conv1.weight": torch.empty(1)}) == "digital"
    assert classify_checkpoint_state_dict(
        {"conv1.ode_block.conv1.weight": torch.empty(1)}) == "physical_flat"
    assert classify_checkpoint_state_dict({
        "conv1.ode_block.conv1.parametrizations.weight.original":
            torch.empty(1),
    }) == "physical_full_param"


def test_post_activation_digital_checkpoint_loads_before_physical_conversion():
    torch.manual_seed(101)
    source = CIFARResNet(
        depth=8, base_width=2, num_classes=3, in_chans=4).eval()
    checkpoint = copy.deepcopy(source.state_dict())

    restored = CIFARResNet(
        depth=8, base_width=2, num_classes=3, in_chans=4).eval()
    restored.load_state_dict(checkpoint, strict=True)
    converted = convert_wide_resnet_to_physical(
        restored, physical=True, physical_level=2, quantize_weights=True,
        R=50e3, C=500e-15, v_dd=10.0, one_over_q=10.0,
        w_bits=8, weight_quant_factor_bits=None,
        enable_spin_variation=False,
        enable_summing_current_noise=False,
        enable_coupler_noise=False,
        enable_dtc_nonideality=False, enob=None).eval()

    assert isinstance(
        converted.layer1[0].block, AveragedPhysicalCIFARBasicBlock)
    assert not any(key == "conv1.weight" for key in converted.state_dict())


def test_post_activation_level2_level3_high_precision_sanity():
    """An 8-bit ideal physical conversion retains the digital prediction."""
    torch.manual_seed(103)
    digital = CIFARResNet(
        depth=8, base_width=2, num_classes=3, in_chans=4).eval()
    x = torch.randn(2, 4, 8, 8) * 0.02
    expected = digital(x)
    expected_class = expected.argmax(1)
    outputs = {}

    for level, block_cls in (
            (2, AveragedPhysicalCIFARBasicBlock),
            (3, PulsePhysicalCIFARBasicBlock)):
        physical = convert_wide_resnet_to_physical(
            copy.deepcopy(digital), physical=True, physical_level=level,
            quantize_weights=True,
            R=50e3, C=500e-15, v_dd=10.0, one_over_q=10.0,
            w_bits=8, weight_quant_factor_bits=None,
            enable_spin_variation=False,
            enable_summing_current_noise=False,
            enable_coupler_noise=False,
            enable_dtc_nonideality=False, enob=None).eval()
        assert isinstance(physical.layer1[0].block, block_cls)
        outputs[level] = physical(x)
        torch.testing.assert_close(
            outputs[level], expected, atol=2e-3, rtol=2e-2)
        assert torch.equal(outputs[level].argmax(1), expected_class)

    torch.testing.assert_close(outputs[2], outputs[3], atol=2e-6, rtol=2e-5)


def test_existing_physical_checkpoint_formats_still_load_strictly():
    def model():
        return WideResNetCIFAR(
            depth=10, widen_factor=1, base_width=2,
            num_classes=3, in_chans=4)

    options = dict(
        physical=True, physical_level=2, R=50e3, C=500e-15,
        v_dd=0.5, one_over_q=5.0, w_bits=5,
        weight_quant_factor_bits=1, enob=None)
    for qat, quantize_weights, expected_format in (
            (False, True, "physical_flat"),
            (True, False, "physical_full_param")):
        source = convert_wide_resnet_to_physical(
            model(), qat=qat, quantize_weights=quantize_weights,
            **options)
        state = copy.deepcopy(source.state_dict())
        assert classify_checkpoint_state_dict(state) == expected_format

        restored = convert_wide_resnet_to_physical(
            model(), qat=qat, quantize_weights=False, **options)
        restored.load_state_dict(state, strict=True)


def test_flattened_level2_checkpoint_keeps_normalized_weights_and_outputs():
    def model():
        torch.manual_seed(107)
        return WideResNetCIFAR(
            depth=10, widen_factor=1, base_width=2,
            num_classes=3, in_chans=4).eval()

    options = dict(
        physical=True, physical_level=2, R=50e3, C=500e-15,
        v_dd=0.5, one_over_q=5.0, w_bits=5,
        weight_quant_factor_bits=None, enob=None,
        enable_spin_variation=False,
        enable_summing_current_noise=False,
        enable_coupler_noise=False,
        enable_dtc_nonideality=False)
    source = convert_wide_resnet_to_physical(
        model(), qat=False, quantize_weights=True, **options).eval()
    restored = convert_wide_resnet_to_physical(
        model(), qat=False, quantize_weights=False, **options).eval()
    restored.load_state_dict(copy.deepcopy(source.state_dict()), strict=True)

    prepare_flattened_checkpoint_for_evaluation(
        restored, physical_level=2, tc_feedforward=False)

    for source_wrapper, restored_wrapper in zip(
            iter_physical_wrappers(source),
            iter_physical_wrappers(restored)):
        assert restored_wrapper.block._uses_quantized_weight_scale
        for name in ("conv1", "conv2"):
            source_module = getattr(source_wrapper.block, name)
            restored_module = getattr(restored_wrapper.block, name)
            if source_module is None:
                continue
            assert torch.equal(restored_module.weight, source_module.weight)
            assert restored_module.weight.abs().max() <= 1
            assert torch.equal(
                restored_wrapper.block.clean_params[name],
                restored_module.weight)

    x = torch.randn(2, 4, 8, 8) * 0.02
    with torch.no_grad():
        assert torch.equal(restored(x), source(x))


def test_level3_clean_pulse_weights_follow_model_dtype_and_device():
    block = PulsePhysicalBasicBlock(
        torch.nn.Conv2d(2, 3, 1, bias=False),
        R=50e3, C=500e-15, v_dd=10.0, w_bits=8)
    block.to(dtype=torch.float64)
    assert block.clean_params["conv1"].dtype == block.conv1.weight.dtype
    assert block.clean_params["conv1"].device == block.conv1.weight.device


def test_derived_stage_matches_quantized_convolution():
    torch.manual_seed(2)
    x = torch.randn(2, 4, 8, 8) * 0.01
    for physical_level in (2, 3):
        conv = torch.nn.Conv2d(
            4, 6, 3, stride=2, padding=1, bias=False)
        block_cls = (AveragedPhysicalBasicBlock
                     if physical_level == 2 else PulsePhysicalBasicBlock)
        wrapper_cls = (AveragedFeedForwardPhysicalWrapper
                       if physical_level == 2 else PulseFeedForwardPhysicalWrapper)
        block = block_cls(
            conv,
            R=50e3, C=500e-15, v_dd=10.0, w_bits=5,
            weight_quant_factor_bits=1).eval()
        wrapper = wrapper_cls(block, qat=True).eval()
        actual = wrapper(x)
        original = conv.parametrizations.weight.original
        levels = (original * block.scale1 * 15).round().clamp(-15, 15)
        expected = F.conv2d(
            x, levels / (15 * block.scale1), None, stride=2, padding=1)
        torch.testing.assert_close(actual, expected, atol=5e-8, rtol=1e-6)


def test_feedforward_qat_weight_is_quantized_once_per_block_call():
    block = AveragedPhysicalBasicBlock(
        torch.nn.Conv2d(4, 6, 3, padding=1, bias=False),
        R=50e3, C=500e-15, v_dd=1.0, w_bits=5,
        weight_quant_factor_bits=None, enable_coupler_noise=True,
        coupler_noise_seed=3)
    wrapper = AveragedFeedForwardPhysicalWrapper(block, qat=True)
    calls = 0
    original_forward = QuantizationImpl.forward

    def counted_forward(ctx, *args):
        nonlocal calls
        calls += 1
        return original_forward(ctx, *args)

    QuantizationImpl.forward = staticmethod(counted_forward)
    try:
        x = torch.randn(2, 4, 8, 8, requires_grad=True)
        wrapper(x).sum().backward()
        assert calls == 1
        assert block.conv1.parametrizations.weight.original.grad is not None
    finally:
        QuantizationImpl.forward = staticmethod(original_forward)


def test_unitless_fixed_timing_recipe_matches_plain_convolution():
    torch.manual_seed(7)
    x = torch.randn(2, 4, 8, 8)
    conv = torch.nn.Conv2d(4, 6, 3, padding=1, bias=False)
    reference = F.conv2d(x, conv.weight, padding=1)
    # A one-convolution stem is feedforward y, so z_over_y_time does not
    # multiply its duration.
    gain = 5e-9 / (50e3 * 500e-15)
    conv.weight.data.div_(gain)
    block = AveragedPhysicalBasicBlock(
        conv, physical=False,
        R=50e3, C=500e-15, toggle_timing_mode="fixed",
        toggle_y_time=5e-9, z_over_y_time=3.0).eval()
    torch.testing.assert_close(block(x), reference, atol=2e-6, rtol=2e-5)


def test_fixed_timing_ratio_applies_to_second_feedforward_convolution():
    torch.manual_seed(17)
    x = torch.randn(2, 4, 8, 8)
    conv1 = torch.nn.Conv2d(4, 5, 3, padding=1, bias=False)
    conv2 = torch.nn.Conv2d(5, 6, 3, padding=1, bias=False)
    reference = conv2(conv1(x))
    y_gain = 5e-9 / (50e3 * 500e-15)
    z_gain = 3.0 * y_gain
    conv1.weight.data.div_(y_gain)
    conv2.weight.data.div_(z_gain)
    block = AveragedPhysicalBasicBlock(
        conv1, conv2, physical=False,
        R=50e3, C=500e-15, toggle_timing_mode="fixed",
        toggle_y_time=5e-9, z_over_y_time=3.0).eval()
    torch.testing.assert_close(block(x), reference, atol=3e-5, rtol=3e-5)


def test_biased_unitless_level2_level3_match_fixed_and_derived_timing():
    torch.manual_seed(23)
    R, C = 50e3, 500e-15
    v_dd, one_over_q = 100.0, 10.0
    q = v_dd / one_over_q
    toggle_y_time = 5e-9
    x = torch.randn(1, 2, 3, 3) * 0.02
    base = torch.nn.Conv2d(2, 3, 1, bias=True)
    with torch.no_grad():
        base.weight.mul_(0.1)
        base.bias.mul_(0.1)
    reference = base(x)

    for timing_mode in ("derived", "fixed"):
        gain = (1.0 if timing_mode == "derived" else
                toggle_y_time / (R * C))

        def scaled_conv():
            conv = copy.deepcopy(base)
            if timing_mode == "fixed":
                with torch.no_grad():
                    conv.weight.div_(gain)
                    conv.bias.div_(gain)
            return conv

        unitless = AveragedPhysicalBasicBlock(
            scaled_conv(), physical=False, R=R, C=C,
            v_dd=v_dd, one_over_q=one_over_q,
            toggle_timing_mode=timing_mode,
            toggle_y_time=toggle_y_time, w_bits=9).eval()
        level2 = AveragedFeedForwardPhysicalWrapper(
            AveragedPhysicalBasicBlock(
                scaled_conv(), physical=True, R=R, C=C,
                v_dd=v_dd, one_over_q=one_over_q,
                toggle_timing_mode=timing_mode,
                toggle_y_time=toggle_y_time, w_bits=9),
            qat=True).eval()
        level3 = PulseFeedForwardPhysicalWrapper(
            PulsePhysicalBasicBlock(
                scaled_conv(), physical=True, R=R, C=C,
                v_dd=v_dd, one_over_q=one_over_q,
                toggle_timing_mode=timing_mode,
                toggle_y_time=toggle_y_time, w_bits=9),
            qat=True).eval()

        unitless_out = unitless(x)
        level2_out = level2(q * x) / q
        level3_out = level3(q * x) / q
        torch.testing.assert_close(
            unitless_out, reference, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(
            level2_out, reference, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(
            level3_out, reference, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(
            level3_out, level2_out, atol=1e-7, rtol=1e-6)


def test_toy_wrn_with_batchnorm_and_conv_bias_matches_level2_level3():
    """A q-scaled WRN must preserve both BatchNorm and convolution bias."""
    torch.manual_seed(73)
    base = WideResNetCIFAR(
        depth=10, widen_factor=1, num_classes=3, in_chans=4,
        avgpool_downsample_shortcut=True,
        intermediate_activation="relu6").eval()
    with torch.no_grad():
        for module in base.modules():
            if isinstance(module, torch.nn.Conv2d):
                module.weight.mul_(0.2)
                if module.bias is None:
                    module.bias = torch.nn.Parameter(
                        torch.empty(module.out_channels))
                module.bias.uniform_(-0.01, 0.01)
            elif isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.03, 0.03)
                module.running_var.uniform_(0.7, 1.3)
                module.weight.uniform_(0.15, 0.25)
                module.bias.uniform_(-0.03, 0.03)
        base.fc.weight.mul_(0.2)
        base.fc.bias.mul_(0.2)

    R, C = 50e3, 500e-15
    toggle_y_time = 5e-9
    fixed_scale = toggle_y_time / (R * C)
    v_dd, one_over_q = 100.0, 1000.0
    inputs = torch.randn(1, 4, 8, 8) * 0.02
    reference = base(inputs)

    def converted(level, timing_mode):
        model = copy.deepcopy(base)
        convert_wide_resnet_to_physical(
            model, physical_level=2 if level == 0 else level,
            physical=level != 0, qat=level != 0,
            R=R, C=C, v_dd=v_dd, one_over_q=one_over_q,
            w_bits=9, weight_quant_factor_bits=None,
            toggle_timing_mode=timing_mode,
            toggle_y_time=toggle_y_time, z_over_y_time=1.0)
        if timing_mode == "fixed":
            with torch.no_grad():
                for block in model.modules():
                    if not isinstance(block, AveragedPhysicalBasicBlock):
                        continue
                    for conv in (block.conv1, block.conv2):
                        if conv is None:
                            continue
                        conv.weight.div_(fixed_scale)
                        conv.bias.div_(fixed_scale)
        return model.eval()

    for timing_mode in ("derived", "fixed"):
        unitless = converted(0, timing_mode)(inputs)
        level2 = converted(2, timing_mode)(inputs)
        level3 = converted(3, timing_mode)(inputs)
        torch.testing.assert_close(
            unitless, reference, atol=1e-8, rtol=1e-6)
        torch.testing.assert_close(
            level2, reference, atol=2e-5, rtol=2e-3)
        torch.testing.assert_close(
            level3, reference, atol=2e-5, rtol=2e-3)
        torch.testing.assert_close(
            level3, level2, atol=1e-8, rtol=1e-5)


def test_optimizer_composes_stage_bn_and_bias_scaling():
    model = WideResNetCIFAR(
        depth=10, widen_factor=1, num_classes=3, in_chans=4,
        avgpool_downsample_shortcut=True)
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d) and module.bias is None:
            module.bias = torch.nn.Parameter(torch.zeros(module.out_channels))
    convert_wide_resnet_to_physical(
        model, physical_level=2, physical=True, qat=False,
        R=50e3, C=500e-15, v_dd=1.0, one_over_q=10.0)

    trainer = TrainerCiFarTimmStyle.__new__(TrainerCiFarTimmStyle)
    trainer.model = model
    trainer.scale_train_recipe = True
    trainer.ff_train_scale = 0.6
    trainer.fb_train_scale = 0.2
    trainer.bias_lr_multiplier = 0.5
    trainer.bias_weight_decay = 0.0
    trainer.timm_opt = "sgd"
    trainer.momentum = 0.9
    trainer.opt_eps = None
    trainer.opt_betas = None

    base_lr, base_weight_decay = 0.01, 0.001
    optimizer = trainer._get_optimizer(
        "sgd", base_lr, base_weight_decay)
    assert isinstance(optimizer, torch.optim.SGD)

    settings = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            settings[id(parameter)] = (group["lr"], group["weight_decay"])

    stem = model.conv1.ode_block
    first_block = model.layer1[0].ode_block
    q_sq = model._physical_state_scale ** 2
    def assert_setting(parameter, expected_lr, expected_weight_decay):
        actual_lr, actual_weight_decay = settings[id(parameter)]
        assert math.isclose(actual_lr, expected_lr)
        assert math.isclose(actual_weight_decay, expected_weight_decay)

    assert_setting(
        stem.conv1.weight,
        base_lr / 0.2 ** 2, base_weight_decay * 0.2 ** 2)
    assert_setting(
        stem.conv1.bias, base_lr * 0.5 / 0.2 ** 2, 0.0)
    assert_setting(
        first_block.conv2.weight,
        base_lr / 0.6 ** 2, base_weight_decay * 0.6 ** 2)
    assert_setting(
        first_block.conv2.bias, base_lr * 0.5 / 0.6 ** 2, 0.0)
    assert_setting(first_block.norm1.weight, base_lr * q_sq, 0.0)
    assert_setting(first_block.norm1.bias, base_lr * 0.5 * q_sq, 0.0)


def test_bias_recipe_preserves_selected_timm_optimizer():
    model = torch.nn.Linear(4, 2, bias=True)
    trainer = TrainerCiFarTimmStyle.__new__(TrainerCiFarTimmStyle)
    trainer.model = model
    trainer.scale_train_recipe = False
    trainer.ff_train_scale = 1.0
    trainer.fb_train_scale = 1.0
    trainer.bias_lr_multiplier = 0.5
    trainer.bias_weight_decay = 0.0
    trainer.timm_opt = "adamw"
    trainer.momentum = 0.9
    trainer.opt_eps = None
    trainer.opt_betas = None

    optimizer = trainer._get_optimizer("adamw", 1e-3, 1e-2)
    assert isinstance(optimizer, torch.optim.AdamW)


def test_composed_groups_preserve_pcn_scale_recipe_settings():
    class PCNLikeStages(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.FFconv = torch.nn.Conv2d(2, 2, 1, bias=True)
            self.FBconv = torch.nn.Conv2d(2, 2, 1, bias=True)

    class PCNLikeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = PCNLikeStages()
            self.head = torch.nn.Linear(2, 2)

    trainer = TrainerCiFarTimmStyle.__new__(TrainerCiFarTimmStyle)
    trainer.model = PCNLikeModel()
    trainer.scale_train_recipe = True
    trainer.ff_train_scale = 0.6
    trainer.fb_train_scale = 0.2
    trainer.bias_lr_multiplier = 1.0
    trainer.bias_weight_decay = None

    original_groups = TrainerCiFar._optimizer_parameters(
        trainer, 0.01, 0.001, filter_bias_and_bn=True)
    composed_groups = trainer._composed_optimizer_parameters(0.01, 0.001)

    def settings(groups):
        return {
            id(parameter): (group["lr"], group["weight_decay"])
            for group in groups for parameter in group["params"]
        }

    assert settings(composed_groups) == settings(original_groups)
    assert composed_groups[0]["group_name"].startswith("other")


def test_bn_q_domain_sgd_step_matches_unitless_parameter_update():
    torch.manual_seed(91)
    q = 0.1
    unitless = torch.nn.BatchNorm2d(3).eval()
    physical = copy.deepcopy(unitless).eval()
    scale_batchnorm_to_physical_domain(physical, q)
    physical._physical_state_scale = q

    trainer = TrainerCiFarTimmStyle.__new__(TrainerCiFarTimmStyle)
    trainer.model = physical
    trainer.scale_train_recipe = False
    trainer.ff_train_scale = 1.0
    trainer.fb_train_scale = 1.0
    trainer.bias_lr_multiplier = 1.0
    trainer.bias_weight_decay = None
    trainer.timm_opt = "sgd"
    trainer.momentum = 0.9
    trainer.opt_eps = None
    trainer.opt_betas = None

    lr = 0.01
    physical_optimizer = trainer._get_optimizer("sgd", lr, 0.0)
    unitless_optimizer = torch.optim.SGD(
        unitless.parameters(), lr=lr, momentum=0.9, nesterov=True)
    inputs = torch.randn(2, 3, 4, 4)
    targets = torch.randn(2, 3, 4, 4)

    unitless_loss = F.mse_loss(unitless(inputs), targets)
    physical_loss = F.mse_loss(physical(q * inputs) / q, targets)
    unitless_loss.backward()
    physical_loss.backward()
    unitless_optimizer.step()
    physical_optimizer.step()

    torch.testing.assert_close(
        physical.weight / q, unitless.weight, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(
        physical.bias / q, unitless.bias, atol=1e-7, rtol=1e-6)


class _TinyWideResNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.layer1 = torch.nn.Sequential(
            WideBasicBlock(4, 8, 0.0, stride=2))
        self.bn = torch.nn.BatchNorm2d(8)
        self.relu = torch.nn.ReLU()
        self.global_pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Linear(8, 3)

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.relu(self.bn(x))
        return self.fc(self.global_pool(x).flatten(1))


def test_feedforward_validator_unroll_is_numerically_equivalent():
    torch.manual_seed(3)
    inputs = torch.randn(4, 4, 8, 8) * 0.01
    targets = torch.zeros(4, dtype=torch.long)
    model = _TinyWideResNet().eval()
    convert_wide_resnet_to_physical(
        model, physical_level=3, qat=True, R=50e3, C=500e-15,
        v_dd=10.0, w_bits=5, weight_quant_factor_bits=1)
    dense_output = model(inputs)
    loader = DataLoader(
        TensorDataset(inputs, targets), batch_size=2, shuffle=False)
    with tempfile.TemporaryDirectory() as cache_dir:
        FeedForwardCNNValidator(
            model, cache_dir, "cpu", loader, cache_dir)
        expanded_output = model(inputs)
    torch.testing.assert_close(
        expanded_output, dense_output, atol=2e-6, rtol=2e-5)


def test_gaussian_pulse_feedforward_offload_preserves_output():
    def build(cache_dir, offload):
        torch.manual_seed(31)
        model = _TinyWideResNet().eval()
        convert_wide_resnet_to_physical(
            model, physical_level=3, qat=True, R=50e3, C=500e-15,
            v_dd=0.5, one_over_q=1.0, w_bits=5,
            weight_quant_factor_bits=1)
        package = None
        for wrapper in iter_physical_wrappers(model):
            if package is None:
                package = wrapper.configure_nonlinear_R_inference(
                    'hardware_data/mc_45_corners/CU_4500_r_vs_vin.csv',
                    quantity='resistance', curve_sharing='per_coupler',
                    curve_sampling='multivariate_gaussian', curve_seed=19)
            else:
                wrapper.install_nonlinear_R_inference_package(package)
        inputs = torch.randn(2, 4, 8, 8) * .01
        loader = DataLoader(
            TensorDataset(inputs, torch.zeros(2, dtype=torch.long)),
            batch_size=2)
        validator = FeedForwardCNNValidator(
            model, cache_dir, 'cpu', loader, cache_dir,
            expanded_gaussian_curve_cpu_offload=offload)
        return model, inputs, validator

    with tempfile.TemporaryDirectory() as baseline_dir, \
            tempfile.TemporaryDirectory() as offload_dir:
        baseline, inputs, _ = build(baseline_dir, False)
        expected = baseline(inputs)
        offloaded, _, validator = build(offload_dir, True)
        try:
            matrices = [
                module for module in offloaded.modules()
                if module.__class__.__name__ == 'MVMConv']
            assert matrices
            assert all(not module.training for module in matrices)
            assert all(module._gaussian_curve_cpu is not None
                       for module in matrices)
            assert all(
                module.nonlinear_R_curve_gaussian_R_normalized is None
                for module in matrices)
            torch.testing.assert_close(
                offloaded(inputs), expected, rtol=0, atol=0)
        finally:
            validator.close_curve_stager()


def test_model_boundary_q_scaling_preserves_bn_free_network_function():
    torch.manual_seed(11)
    inputs = torch.randn(2, 4, 8, 8) * 1e-3
    base = _TinyWideResNet().eval()
    base.layer1[0].bn1 = torch.nn.Identity()
    base.layer1[0].bn2 = torch.nn.Identity()
    base.bn = torch.nn.Identity()
    unit_q = copy.deepcopy(base)
    ten_q = copy.deepcopy(base)
    convert_wide_resnet_to_physical(
        unit_q, physical_level=2, qat=True, R=50e3, C=500e-15,
        v_dd=10.0, one_over_q=10.0, w_bits=5,
        weight_quant_factor_bits=1)
    convert_wide_resnet_to_physical(
        ten_q, physical_level=2, qat=True, R=50e3, C=500e-15,
        v_dd=10.0, one_over_q=1.0, w_bits=5,
        weight_quant_factor_bits=1)
    torch.testing.assert_close(
        ten_q(inputs), unit_q(inputs), atol=2e-6, rtol=2e-5)


def test_physical_block_clamps_its_input_before_activation():
    model = _TinyWideResNet().eval()
    convert_wide_resnet_to_physical(
        model, physical_level=2, qat=False, R=50e3, C=500e-15,
        v_dd=0.1, one_over_q=1.0)
    seen = []
    model.conv1.ode_block.norm1.register_forward_pre_hook(
        lambda _module, args: seen.append(args[0].detach().clone()))
    model(torch.full((1, 4, 8, 8), 100.0))
    assert seen and seen[0].abs().max().item() <= 0.100001


def test_feedforward_measured_activation_keeps_final_relu_ideal():
    model = _TinyWideResNet().eval()
    convert_wide_resnet_to_physical(
        model, physical_level=2, physical=False, qat=False,
        R=50e3, C=500e-15, v_dd=0.5, one_over_q=5.0)
    factory = feedforward_measured_activation_factory(
        "hardware_data/relu_current_0p2uA_all.csv", 0.5, corner="TT")
    configure_feedforward_measured_activation(model, factory)
    assert not any(isinstance(module, MEASURED_ACTIVATION_TYPES)
                   for module in model.relu.modules())
    residual_block = model.layer1[0].ode_block
    assert isinstance(residual_block.act1, MEASURED_ACTIVATION_TYPES)
    assert isinstance(residual_block.act2, MEASURED_ACTIVATION_TYPES)


def test_feedforward_measured_pooling_accepts_gaussian_package():
    model = _TinyWideResNet().eval()
    convert_wide_resnet_to_physical(
        model, physical_level=2, physical=False, qat=False,
        R=50e3, C=500e-15, v_dd=0.5, one_over_q=5.0)
    gaussian = {
        "v_grid": torch.tensor([-0.1, 0.1]),
        "mean": torch.tensor([2.0, 2.0]),
        "factor": torch.zeros(2, 2),
        "value_scale": 1.0,
        "quantity": "conductance",
    }
    configure_feedforward_measured_pooling(
        model, enable_nonideality=True, curve_gaussian=gaussian,
        nominal_R=0.5, seed=1)
    assert isinstance(model.global_pool, MeasuredAvgPool2d)
    assert model.global_pool.curve_gaussian
    shortcut = model.layer1[0].ode_block.shortcut
    assert isinstance(shortcut.pool, MeasuredAvgPool2d)
    assert shortcut.pool.curve_gaussian


def test_hardware_wrn_variants_preserve_activation_bn_and_downsampling():
    variants = (
        (wrn_28_2_cifar_avgpool, True, True, False),
        (wrn_28_2_cifar_avgpool_shortcut, True, False, False),
        (wrn_28_2_cifar_nobn_avgpool, False, True, True),
        (wrn_28_2_cifar_nobn_avgpool_shortcut, False, False, True),
        (wrn_28_2_cifar_nobn_no_bias_avgpool, False, True, False),
        (wrn_28_2_cifar_nobn_no_bias_avgpool_shortcut,
         False, False, False),
    )
    for factory, uses_bn, pools_after_add, uses_conv_bias in variants:
        model = factory(num_classes=100, in_chans=4)
        transition = model.layer2[0]
        assert isinstance(transition.relu1, torch.nn.ReLU6)
        assert isinstance(transition.relu2, torch.nn.ReLU6)
        assert type(model.relu) is torch.nn.ReLU
        assert isinstance(transition.shortcut, (
            ChannelZeroPad if pools_after_add else AvgPoolChannelPad))
        assert isinstance(transition.main_downsample, torch.nn.Identity)
        assert isinstance(transition.post_add_pool, (
            torch.nn.AvgPool2d if pools_after_add else torch.nn.Identity))
        assert isinstance(transition.bn1, (
            torch.nn.BatchNorm2d if uses_bn else torch.nn.Identity))
        convs = [module for module in model.modules()
                 if isinstance(module, torch.nn.Conv2d)]
        assert all((conv.bias is not None) is uses_conv_bias for conv in convs)


def test_post_add_avgpool_survives_physical_conversion_and_is_measured():
    torch.manual_seed(29)
    model = WideResNetCIFAR(
        depth=16, widen_factor=1, num_classes=3, in_chans=4,
        avgpool_downsample_shortcut=True,
        avgpool_main_downsample=True,
        intermediate_activation="relu6").eval()
    dense = copy.deepcopy(model)
    inputs = torch.randn(2, 4, 16, 16) * 1e-3
    convert_wide_resnet_to_physical(
        model, physical_level=2, physical=False, qat=False,
        R=50e3, C=500e-15, v_dd=10.0, one_over_q=1.0)
    torch.testing.assert_close(
        model(inputs), dense(inputs), atol=2e-6, rtol=2e-5)

    gaussian = {
        "v_grid": torch.tensor([-0.1, 0.1]),
        "mean": torch.tensor([2.0, 2.0]),
        "factor": torch.zeros(2, 2),
        "value_scale": 1.0,
        "quantity": "conductance",
    }
    configure_feedforward_measured_pooling(
        model, enable_nonideality=True, curve_gaussian=gaussian,
        nominal_R=0.5, seed=1)
    transition = model.layer2[0].ode_block
    assert isinstance(transition.post_add_pool, MeasuredAvgPool2d)
    assert isinstance(transition.main_downsample, torch.nn.Identity)
    assert isinstance(transition.shortcut, ChannelZeroPad)


def test_wrn_feature_forward_supports_shared_feature_kd_contract():
    model = WideResNetCIFAR(
        depth=16, widen_factor=1, num_classes=3, in_chans=4).eval()
    features, logits = model(torch.randn(2, 4, 16, 16), is_feat=True)
    assert len(features) == 1
    assert features[0].ndim == 4
    assert logits.shape == (2, 3)


def test_feedforward_random_per_forward_activation_and_direct_pullback(
        monkeypatch):
    model = _TinyWideResNet().eval()
    convert_wide_resnet_to_physical(
        model, physical_level=2, physical=False, qat=False,
        R=50e3, C=500e-15, v_dd=0.5, one_over_q=5.0)
    factory = feedforward_measured_activation_factory(
        "hardware_data/relu_current_0p2uA_all.csv", 0.5,
        corner="TT")
    configure_feedforward_measured_activation(model, factory)
    count = configure_feedforward_activation_pullback(
        model, mode="direct", q=0.1)
    assert count > 1
    configure_measured_activation_corner_mode(
        model, mode="random_per_forward", sharing="per_model")

    activations = [
        module for module in model.modules()
        if isinstance(module, MEASURED_ACTIVATION_TYPES)
    ]
    monkeypatch.setattr(
        torch, "randint", lambda *args, **kwargs: torch.tensor([1]))
    model.train()
    model(torch.randn(2, 4, 8, 8))
    selected = activations[0].corner_names[1]
    assert model._last_measured_activation_corner == selected
    assert all(module.active_corner == selected for module in activations)
    assert all(module._coordinate_pullback_scale is not None
               for module in activations)

    model.eval()
    model(torch.randn(2, 4, 8, 8))
    assert model._last_measured_activation_corner == selected
    assert all(module.active_corner == selected for module in activations)
