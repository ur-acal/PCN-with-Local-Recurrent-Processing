"""Coordinate-only regression: old /q head versus raw physical head.

Small CPU batches exercise real toggle QAT, measured activation/pooling, SRRL,
dropout, optimizer momentum/decay, and checkpoint reconstruction.
"""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from distillation.srrl import SRRLLoss
from inference_utils import load_and_prepare_model
from measured_activation import (MEASURED_ACTIVATION_TYPES,
                                 PiecewiseLinearActivation,
                                 configure_measured_activation_corner_mode)
from measured_pooling import configure_measured_pooling
from ode_pc import (make_ode_block, wrap_ode_block, ToggleODEXInitFFFB,
                    ToggleQATWrapper1State, ToggleWrapper1State,
                    TogglePulseODEXInitFFFB, TogglePulseQATWrapper1State)
from pc_conv import PCConv, PCConvReLU5, PCConvReLU6
from pc_model import PCNetNoBatchNorm, logits_for_loss
from train_ode_cifar import configure_unitless_measured_activation

ROOT = Path(__file__).resolve().parents[1]


def test_corner_relu_preserves_legacy_type_and_derivative_scale_interface():
    from pc_conv import ReLUX
    from voltage_rails import RailReLUX, rail_context
    activation = RailReLUX(.6)
    assert isinstance(activation, ReLUX)
    assert activation.scale == 10.
    with rail_context(.588):
        assert 6/activation.scale == pytest.approx(.588)
        torch.testing.assert_close(activation(torch.tensor([1.])), torch.tensor([.588]))


@pytest.mark.parametrize('mode', ['fixed', 'corner'])
@pytest.mark.parametrize('training', [False, True])
def test_no_network_corner_always_uses_reference_rail(mode, training):
    from voltage_rails import configure_model, RailHardtanh, effective_rail, current_rail
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = RailHardtanh(.1)
        def forward(self, x):
            assert effective_rail(.1) == .1
            return self.projection(x)
    model = configure_model(Probe(), dict(mode=mode, supplies='1.176:1.200:1.224'))
    model.train(training)
    torch.testing.assert_close(model(torch.tensor([-.7, .7])), torch.tensor([-.1, .1]))
    assert current_rail() is None


@pytest.mark.parametrize('mode,corner,expected', [
    ('fixed', 'FS_V2_T1', .5), ('corner', None, .5),
    ('corner', 'FS_V0_T0', .588), ('corner', 'FS_V2_T1', .612),
])
def test_mismatch_diagnostic_direct_layers_use_model_rail(monkeypatch, mode, corner, expected):
    from ode_mismatch_analyzer import ODEMismatchAnalyzer
    from voltage_rails import current_rail, effective_rail
    model, _ = physical(base_model(), qat=False,
        voltage_rail_mode=mode, network_corner=corner)
    model.eval()
    seen = []
    for block in model.PcConvs:
        original = block.project_state
        def detect(x, original=original, block=block):
            seen.append(effective_rail(block.v_dd))
            return original(x)
        monkeypatch.setattr(block, 'project_state', detect)
    inputs = torch.rand(2, 3, 4, 4)
    model(inputs)
    assert seen and set(seen) == {expected}
    analyzer = ODEMismatchAnalyzer(model, [], device='cpu', sanity_check_layerwise=False)
    seen.clear()
    analyzer.get_input_to_layer(inputs, 1)
    assert seen and set(seen) == {expected}
    assert current_rail() is None
    # Exercise the explicit layerwise entry without the unrelated manual
    # Euler approximation: each observed layer still executes its real forward.
    monkeypatch.setattr(analyzer, '_manual_block_forward', lambda block, x: block(x))
    seen.clear()
    analyzer.layerwise_forward(inputs)
    assert seen and set(seen) == {expected}
    assert current_rail() is None
    def trajectory_probe(block, x):
        block(x)
        assert effective_rail(.5) == expected
        raise RuntimeError('stop after trajectory rail probe')
    monkeypatch.setattr(analyzer, '_solver_trajectory', trajectory_probe)
    for method in (analyzer.analyze_block, analyzer.analyze_block_realistic):
        seen.clear()
        with pytest.raises(RuntimeError, match='stop after trajectory rail probe'):
            method(1, images=inputs)
        assert seen and set(seen) == {expected}
        assert current_rail() is None


@pytest.mark.parametrize('pulse', [False, True])
@pytest.mark.parametrize('qat', [False, True])
@pytest.mark.parametrize('corner,rail', [('FS_V0_T0', .588), ('TT_V1_T1', .6), ('FS_V2_T1', .612)])
def test_corner_rails_reach_physical_pcn_without_changing_reference(pulse, qat, corner, rail):
    from voltage_rails import effective_rail, current_rail
    model, wrappers = physical(base_model(), measured=True, pulse=pulse, qat=qat,
        voltage_rail_mode='corner', network_corner=corner)
    reference = [(w.v_dd, w.q, w.inp_scale) for w in wrappers]
    observed = []
    for block in model.PcConvs:
        original = block.project_state
        def detect(x, original=original):
            assert effective_rail(.5) == rail
            result = original(x)
            assert result.detach().abs().max() <= rail + 1e-7
            observed.append(rail)
            return result
        block.project_state = detect
    inputs = torch.rand(2, 3, 4, 4, requires_grad=True)
    output = model(inputs)
    if qat:
        output.square().mean().backward()
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert observed and current_rail() is None
    assert [(w.v_dd, w.q, w.inp_scale) for w in wrappers] == reference
    assert model._last_voltage_rail == rail


def test_corner_transition_validation_fallback_and_exception_cleanup():
    from voltage_rails import configure_model, RailHardtanh, current_rail
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = RailHardtanh(.1)
        def forward(self, x, fail=False):
            if fail:
                raise RuntimeError('probe failure')
            return self.projection(x)
    model = configure_model(Probe(), dict(mode='corner', supplies='1.176:1.200:1.224'))
    model._ft_corner_coupled_sampler = SimpleNamespace(active_corner='FS_V0_T0')
    x = torch.tensor([1.])
    assert model(x).item() == pytest.approx(.588)
    model._ft_corner_coupled_sampler.active_corner = 'FS_V2_T1'
    assert model(x).item() == pytest.approx(.612)
    model.eval()
    assert model(x).item() == pytest.approx(.1)
    model.train()
    assert model(x).item() == pytest.approx(.612)
    with pytest.raises(RuntimeError, match='probe failure'):
        model(x, fail=True)
    assert current_rail() is None
    model._ft_corner_coupled_sampler.active_corner = 'invalid'
    with pytest.raises(ValueError, match='Invalid active network corner'):
        model(x)
    assert current_rail() is None
    def fail_before_entry(*unused):
        raise RuntimeError('earlier hook failed')
    handle = model.register_forward_pre_hook(fail_before_entry, prepend=True)
    with pytest.raises(RuntimeError, match='earlier hook failed'):
        model(x)
    handle.remove()
    assert current_rail() is None


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('fused', [False, True])
def test_measured_activation_rail_changes_only_output_clamp(device, fused):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from voltage_rails import rail_context
    activation = PiecewiseLinearActivation(
        str(ROOT/'hardware_data/mc_45_corners/1022_RELU_Voltage/tt_25_1.csv'),
        .6, corner='MC42', fuse_measured_activation=fused).to(device)
    with torch.no_grad():
        for values in activation.curves.buffers():
            values.fill_(2.)
        activation.curve_bank.fill_(2.)
    original_scale = activation.voltage_scale.clone()
    for rail in (.588, .6, .612):
        x = torch.zeros(2, 2, 2, 2, device=device, requires_grad=True)
        with rail_context(rail):
            output = activation(x)
        torch.testing.assert_close(output, torch.full_like(output, rail))
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        torch.testing.assert_close(activation.voltage_scale, original_scale, rtol=0, atol=0)
        assert activation.v_dd.item() == pytest.approx(.6)


@pytest.mark.parametrize('pulse', [False, True])
def test_buffer_pooling_reaches_intermediate_and_gap_with_backward(pulse):
    from measured_pooling import BufferedAvgPool2d
    model = base_model(bias=False, measured_activation_scope='all')
    model.max_pool = [True, False]
    model, wrappers = physical(model, measured=True, pulse=pulse)
    configure_measured_pooling(model, wrappers, enable_nonideality=True,
        mode='buffer', buffer_corner='FS_V0_T0', v_dd=.5, seed=2)
    assert isinstance(model.max_pool2d, BufferedAvgPool2d)
    assert isinstance(model.global_avg_pool2d, BufferedAvgPool2d)
    assert model.global_avg_pool2d.input_scale == 1.
    outputs = model(torch.rand(2, 3, 4, 4))
    outputs.square().mean().backward()
    assert outputs.shape == (2, 3)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for n, p in model.named_parameters() if 'weight' in n)
    assert not any('buffer_grid' in name for name in model.state_dict())


def test_buffer_pooling_checkpoint_metadata_reload(tmp_path):
    from measured_pooling import pooling_metadata, resolve_pooling_args
    from voltage_rails import configure_model, metadata as rail_metadata
    model = base_model(bias=False)
    model, wrappers = physical(model, qat=False)
    configure_measured_pooling(model, wrappers, enable_nonideality=True,
                              mode='buffer', buffer_corner='FS_V2_T1', seed=2)
    configure_model(model, dict(mode='corner', supplies='1.176:1.200:1.224'), corner='FS_V2_T1')
    checkpoint = dict(net=base_model(bias=False).state_dict(),
        init_args=model.init_args, net_type='PCNetNoBatchNorm',
        measured_pooling=pooling_metadata(model), voltage_rails=rail_metadata(model))
    path = tmp_path/'checkpoint.pth'; torch.save(checkpoint, path)
    loaded = load_and_prepare_model(str(path), 'cpu', pc_conv_layer=PCConvReLU6,
                                    fuse_bn=False, noise_to_bn=False, noise_to_linear=False)
    assert loaded._measured_pooling_config == pooling_metadata(model)
    assert rail_metadata(loaded) == rail_metadata(model)
    assert loaded._voltage_rail_corner is None  # never persist a stale runtime corner
    args = resolve_pooling_args(SimpleNamespace(), checkpoint=torch.load(path, weights_only=False))
    assert args.measured_pooling_mode == 'buffer'
    assert args.voltage_rail_mode == 'corner'
    loaded, _ = physical(loaded, qat=False, voltage_rail_mode='fixed', network_corner='FS_V2_T1')
    assert rail_metadata(loaded)['mode'] == 'fixed'  # explicit override beats saved mode


@pytest.mark.parametrize('two_state', [False, True])
def test_buffer_pooling_tc_pcn_forward_backward(two_state):
    from ode_pc import ODEXInitFFFB, S2NoisyIYAsXZAs0, QATWrapper1State, QATWrapper2State
    from measured_pooling import BufferedAvgPool2d
    model = base_model(bias=False)
    model.max_pool = [True, False]
    make_ode_block(model, ode_block=S2NoisyIYAsXZAs0 if two_state else ODEXInitFFFB,
                   method='euler', t_end=.3, n_steps=3, tol=1e-4)
    model, wrappers = wrap_ode_block(model,
        ode_wrapper=QATWrapper2State if two_state else QATWrapper1State,
        R=1e4, R_max=150e3, C=49e-15, v_dd=.1, one_over_q=1, w_bits=5,
        thermal_noise=False, tc_nonidealities=True)
    configure_measured_pooling(model, wrappers, enable_nonideality=True,
        mode='buffer', buffer_corner='FS_V0_T0', seed=2)
    outputs = model(torch.rand(2, 3, 4, 4))
    outputs.square().mean().backward()
    assert torch.isfinite(outputs).all()
    assert isinstance(model.max_pool2d, BufferedAvgPool2d)
    assert isinstance(model.global_avg_pool2d, BufferedAvgPool2d)
    assert model.linear.weight.grad is not None and torch.isfinite(model.linear.weight.grad).all()


def base_model(bias=True, measured_activation_scope="pc_only",
               pc_conv_layer=PCConvReLU6):
    torch.manual_seed(71)
    model = PCNetNoBatchNorm(
        inp_channels=[3, 4], out_channels=[4, 4], max_pool=[False, False],
        num_classes=3, pc_conv_layer=pc_conv_layer, kernel_size=1, padding=0,
        first_bn=False, avg_pooling=True, dropout=0.25,
        tie_weights=False, tie_bp=False, bypass=False, linear_bias=bias,
        measured_activation_scope=measured_activation_scope)
    model.device = torch.device("cpu")
    return model.cpu()


def physical(model, legacy=False, measured=False, pulse=False, qat=True,
             one_over_q=5, relu6_bound_mode="scaled", **rail_kwargs):
    make_ode_block(model, ode_block=TogglePulseODEXInitFFFB if pulse else ToggleODEXInitFFFB,
                   method="euler", t_end=1.75, n_steps=5, tol=1e-4,
                   toggle_timing_mode="fixed", toggle_y_time=10e-9,
                   z_over_y_time=1, toggle_timing_R=50e3, toggle_timing_C=500e-15,
                   odexinit_scaling_mode="direct")
    model, wrappers = wrap_ode_block(
        model, ode_wrapper=(TogglePulseQATWrapper1State if pulse else
                            ToggleQATWrapper1State if qat else ToggleWrapper1State),
        R=50e3, C=500e-15, v_dd=.5, one_over_q=one_over_q, w_bits=5,
        relu6_bound_mode=relu6_bound_mode,
        weight_quant_factor_bits=1, thermal_noise=False,
        enable_measured_activation=measured,
        activation_curve_path=str(ROOT / "hardware_data/mc_45_corners/0906_RELU_Voltage/tt_25_1.csv"),
        activation_corner="MC18", activation_interpolation="piecewise_linear",
        activation_normalize_positive_endpoint=False,
        fuse_measured_activation=False, **rail_kwargs)
    if legacy:
        # Reconstruct the pre-change coordinate convention exactly. QAT resets
        # out_scale=q each forward when physical_head_output is absent/false.
        wrappers[-1].physical_head_output = False
        wrappers[-1].out_scale = wrappers[-1].q
        model.states_are_physical = False
        model.linear.physical_bias_scale = 1.0
    configure_measured_pooling(
        model, wrappers, enable_nonideality=measured,
        curve_path=str(ROOT / "hardware_data/mc_45_corners/coupler_full_range/tt_25_1.csv") if measured else None,
        nominal_R=50e3, seed=19, training_curve_mode="exact_curve")
    return model, wrappers


def test_ideal_relu6_can_use_positive_voltage_rail():
    scaled, _ = physical(
        base_model(), qat=False, one_over_q=128,
        relu6_bound_mode="scaled")
    rail, _ = physical(
        base_model(), qat=False, one_over_q=128,
        relu6_bound_mode="rail")
    value = torch.tensor(1.0)
    torch.testing.assert_close(
        scaled.PcConvs[0].act_fn(value), torch.tensor(6 * 0.5 / 128))
    torch.testing.assert_close(
        rail.PcConvs[0].act_fn(value), torch.tensor(0.5))


@pytest.mark.parametrize("srrl", [False, True])
@pytest.mark.parametrize("measured", [False, True])
def test_physical_losses_gradients_and_optimizer_match(srrl, measured):
    torch.set_num_threads(1)
    old, _ = physical(base_model(), legacy=True, measured=measured)
    new, wrappers = physical(base_model(), measured=measured)
    aux_old = SRRLLoss(4, 4)
    aux_new = copy.deepcopy(aux_old)
    teacher_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3))
    for p in teacher_head.parameters():
        p.requires_grad_(False)
    params_old = list(old.parameters()) + (list(aux_old.parameters()) if srrl else [])
    params_new = list(new.parameters()) + (list(aux_new.parameters()) if srrl else [])
    opt_old = torch.optim.SGD(params_old, lr=.001, momentum=.9, weight_decay=.001)
    opt_new = torch.optim.SGD(params_new, lr=.001, momentum=.9, weight_decay=.001)
    for batch in range(8):
        torch.manual_seed(100 + batch)
        x = torch.rand(2, 3, 4, 4)
        labels = torch.tensor([0, 2])
        teacher_features = torch.rand(2, 4, 4, 4)
        teacher_logits = teacher_head(teacher_features)
        results = []
        for model, aux, optim in ((old, aux_old, opt_old), (new, aux_new, opt_new)):
            model.train()
            optim.zero_grad()
            torch.manual_seed(200 + batch)  # same dropout mask
            features, raw = model(x, is_feat=True)
            loss_logits = logits_for_loss(raw, model)
            loss = F.cross_entropy(loss_logits, labels)
            if srrl:
                loss = loss + .3 * aux(features[-1], teacher_features, teacher_logits, teacher_head)
            loss.backward()
            results.append((features[-1].detach(), loss_logits.detach(), loss.detach(), raw.detach()))
        for a, b in zip(results[0][:3], results[1][:3]):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(results[1][3], results[0][3] * new.state_q, rtol=2e-5, atol=2e-6)
        for a, b in zip(params_old, params_new):
            assert (a.grad is None) == (b.grad is None)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=3e-4, atol=3e-6)
        opt_old.step()
        opt_new.step()
        for a, b in zip(params_old, params_new):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
        assert wrappers[-1].out_scale == 1.0  # QAT callback must not undo it
        assert new.global_avg_pool2d.input_scale == 1.0
    # Validation has eval() set, but losses still require conversion.
    old.eval(); new.eval()
    with torch.no_grad():
        old_out, new_out = old(x), new(x)
        torch.testing.assert_close(logits_for_loss(new_out, new), old_out, rtol=3e-5, atol=3e-6)
        assert torch.equal(new_out.argmax(1), old_out.argmax(1))


@pytest.mark.parametrize("pulse,qat", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("bias", [False, True])
def test_wrapper_variants_and_bias(pulse, qat, bias):
    old, _ = physical(base_model(bias), legacy=True, pulse=pulse, qat=qat)
    new, wrappers = physical(base_model(bias), pulse=pulse, qat=qat)
    old.eval(); new.eval()
    with torch.no_grad():
        for _ in range(4):
            x = torch.rand(1, 3, 4, 4)
            torch.testing.assert_close(new(x) / new.state_q, old(x), atol=2e-6, rtol=2e-5)
            assert wrappers[-1].out_scale == 1


def test_legacy_checkpoint_and_new_metadata(tmp_path):
    fresh = PCNetNoBatchNorm(
        inp_channels=[3], out_channels=[4], max_pool=[False])
    assert fresh.measured_activation_scope == "all"
    model = base_model()
    args = copy.deepcopy(model.init_args)
    args["model_args"].pop("final_head_type")
    args["model_args"].pop("measured_activation_scope")
    for version, init_args in (("old", args), ("new", model.init_args)):
        path = tmp_path / (version + ".pth")
        torch.save(dict(net=model.state_dict(), init_args=init_args,
                        net_type="PCNetNoBatchNorm"), path)
        loaded = load_and_prepare_model(str(path), "cpu", model_struct=PCNetNoBatchNorm,
                                        pc_conv_layer=PCConvReLU6, fuse_bn=False, noise_level=0)
        assert loaded.final_head_type == "old_ideal"
        assert loaded.measured_activation_scope == "pc_only"
        assert not loaded.states_are_physical
        model.eval(); loaded.eval()
        x = torch.rand(2, 3, 4, 4)
        torch.testing.assert_close(loaded(x), model(x), atol=0, rtol=0)
        assert logits_for_loss(loaded(x), loaded) is not None
        for k, v in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[k], v, atol=0, rtol=0)

    loaded = load_and_prepare_model(
        str(tmp_path / "old.pth"), "cpu", model_struct=PCNetNoBatchNorm,
        pc_conv_layer=PCConvReLU6, fuse_bn=False, noise_level=0,
        measured_activation_scope="all")
    assert loaded.measured_activation_scope == "all"

    all_model = base_model(measured_activation_scope="all")
    all_path = tmp_path / "all.pth"
    torch.save(dict(net=all_model.state_dict(), init_args=all_model.init_args,
                    net_type="PCNetNoBatchNorm"), all_path)
    loaded = load_and_prepare_model(
        str(all_path), "cpu", model_struct=PCNetNoBatchNorm,
        pc_conv_layer=PCConvReLU6, fuse_bn=False, noise_level=0)
    assert loaded.measured_activation_scope == "all"


@pytest.mark.parametrize("pulse", [False, True])
def test_all_scope_measures_pc_and_terminal_sites_and_random_assignment(pulse):
    model, _ = physical(
        base_model(measured_activation_scope="all"), measured=True,
        pulse=pulse)
    sites = [block.act_fn for block in model.PcConvs]
    sites += [getattr(model, name)
              for name in model.non_pc_activation_site_names()]

    assert len(sites) == model.num_layers + 1
    assert all(isinstance(site, MEASURED_ACTIVATION_TYPES) for site in sites)
    assert configure_measured_activation_corner_mode(
        model, "random_per_forward", sharing="per_layer") == len(sites)

    # Keep this test focused on activation assignment; measured pooling has an
    # independent curve draw that is covered by its own tests.
    model.global_avg_pool2d = nn.AdaptiveAvgPool2d(1)
    model.eval()
    terminal_calls = []
    hook = model.final_activation.register_forward_hook(
        lambda module, inputs, output: terminal_calls.append(output))
    with mock.patch("torch.randint", return_value=torch.arange(len(sites))):
        output = model(torch.rand(1, 3, 4, 4))
    hook.remove()
    assert output.shape == (1, 3)
    assert len(terminal_calls) == 1
    assert tuple(site.active_corner for site in sites) == tuple(
        sites[0].corner_names[index] for index in range(len(sites)))
    logits_for_loss(output, model).sum().backward()
    assert model.linear.weight.grad is not None
    assert model.PcConvs[0].FFconv.parametrizations.weight.original.grad is not None


@pytest.mark.parametrize("pc_conv_layer", [PCConv, PCConvReLU5, PCConvReLU6],
                         ids=["relu", "relux", "relu6"])
def test_all_scope_replaces_each_supported_pc_activation_form(pc_conv_layer):
    model, _ = physical(
        base_model(measured_activation_scope="all",
                   pc_conv_layer=pc_conv_layer),
        measured=True)
    sites = [block.act_fn for block in model.PcConvs]
    sites += [getattr(model, name)
              for name in model.non_pc_activation_site_names()]

    assert len(sites) == model.num_layers + 1
    assert all(isinstance(site, MEASURED_ACTIVATION_TYPES) for site in sites)


def test_all_scope_physical_head_matches_unitless_pullback_reference():
    reference, reference_wrappers = physical(
        base_model(measured_activation_scope="all"), legacy=True,
        measured=True)
    current, _ = physical(
        base_model(measured_activation_scope="all"), measured=True)
    q = reference_wrappers[-1].q
    for name in reference.non_pc_activation_site_names():
        getattr(reference, name).set_coordinate_pullback_scale(q)

    reference.eval(); current.eval()
    x = torch.rand(2, 3, 4, 4)
    with torch.no_grad():
        reference_features, reference_logits = reference(x, is_feat=True)
        current_features, current_raw_logits = current(x, is_feat=True)

    torch.testing.assert_close(
        current_features[-1], reference_features[-1], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(
        logits_for_loss(current_raw_logits, current), reference_logits,
        rtol=2e-5, atol=2e-6)
    assert torch.equal(current_raw_logits.argmax(1), reference_logits.argmax(1))


def test_scope_has_no_effect_when_measured_activation_is_disabled():
    pc_only, _ = physical(base_model(measured_activation_scope="pc_only"))
    all_sites, _ = physical(base_model(measured_activation_scope="all"))
    pc_only.eval(); all_sites.eval()
    x = torch.rand(2, 3, 4, 4)

    with torch.no_grad():
        torch.testing.assert_close(pc_only(x), all_sites(x), atol=0, rtol=0)
    assert isinstance(all_sites.final_activation, nn.ReLU)


@pytest.mark.parametrize("pc_conv_layer", [PCConv, PCConvReLU5, PCConvReLU6],
                         ids=["relu", "relux", "relu6"])
def test_all_scope_adds_exact_pullback_to_terminal_pretrain_activation(
        pc_conv_layer):
    model = PCNetNoBatchNorm(
        inp_channels=[2], out_channels=[2], max_pool=[False],
        num_classes=3, pc_conv_layer=pc_conv_layer, kernel_size=1,
        padding=0, first_bn=False, tie_weights=False, tie_bp=False,
        bypass=False, measured_activation_scope="all")
    make_ode_block(
        model, ode_block=ToggleODEXInitFFFB, method="euler",
        t_end=1.75, n_steps=2, tol=1e-4,
        unitless_measured_pullback_mode="direct",
        unitless_pullback_q=0.1)
    configure_unitless_measured_activation(
        model, ROOT / "hardware_data" / "relu_0p3mV.csv", "TT",
        num_parameters=10, normalize_positive_endpoint=False,
        physical_v_dd=0.5, pullback_scale=0.1,
        interpolation="piecewise_linear", fuse_measured_activation=False)

    assert isinstance(model.PcConvs[0].act_fn, PiecewiseLinearActivation)
    assert isinstance(model.final_activation, PiecewiseLinearActivation)
    assert torch.equal(
        model.final_activation._coordinate_pullback_scale,
        model.final_activation.v_dd.new_tensor(0.1))

    x = torch.linspace(-2, 6, 17)
    actual = model.final_activation(x)
    model.final_activation.set_coordinate_pullback_scale(None)
    expected = model.final_activation(0.1 * x) / 0.1
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_pc_only_keeps_ideal_terminal_activation_in_pretraining():
    model = PCNetNoBatchNorm(
        inp_channels=[2], out_channels=[2], max_pool=[False],
        num_classes=3, pc_conv_layer=PCConvReLU6, kernel_size=1,
        padding=0, first_bn=False, tie_weights=False, tie_bp=False,
        bypass=False, measured_activation_scope="pc_only")
    make_ode_block(
        model, ode_block=ToggleODEXInitFFFB, method="euler",
        t_end=1.75, n_steps=2, tol=1e-4)
    configure_unitless_measured_activation(
        model, ROOT / "hardware_data" / "relu_0p3mV.csv", "TT",
        num_parameters=10, normalize_positive_endpoint=False,
        physical_v_dd=0.5, pullback_scale=0.1,
        interpolation="piecewise_linear", fuse_measured_activation=False)

    assert isinstance(model.PcConvs[0].act_fn, PiecewiseLinearActivation)
    assert isinstance(model.final_activation, nn.ReLU)


@pytest.mark.parametrize("head", ["analog", "digital"])
def test_nonideal_head_is_constructed(head):
    from final_linear import AnalogLinear, DigitalLinear
    model = PCNetNoBatchNorm(inp_channels=[3], out_channels=[4], max_pool=[False], final_head_type=head)
    assert isinstance(model.linear, AnalogLinear if head == 'analog' else DigitalLinear)


def test_physical_recovery_preserves_bias_optimizer_and_rng(tmp_path):
    from training_recovery import HISTORY, latest_path, save_latest, restore_latest

    def trainer(legacy):
        model, _ = physical(base_model(), legacy=legacy, measured=True)
        return SimpleNamespace(model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=.001, momentum=.9, weight_decay=.001),
            device="cpu", save_path=str(tmp_path), model_name="physical_head")

    def step(t):
        t.model.train(); t.optimizer.zero_grad()
        x = torch.rand(2, 3, 4, 4)
        feat, raw = t.model(x, is_feat=True)
        loss = F.cross_entropy(logits_for_loss(raw, t.model), torch.tensor([0, 2]))
        # A feature loss checks the is_feat return alongside CE during recovery.
        loss = loss + feat[-1].square().mean()
        loss.backward(); t.optimizer.step()
        return loss.detach()

    reference = trainer(True)
    step(reference)
    history = dict.fromkeys(HISTORY, None)
    history["val_acc"] = .2
    save_latest(reference, 1, history)
    saved = torch.load(latest_path(reference), weights_only=False)
    # A genuinely old checkpoint has no head-selection metadata.
    saved["init_args"]["model_args"].pop("final_head_type")
    saved["init_args"]["model_args"].pop("measured_activation_scope")
    torch.save(saved, latest_path(reference))
    expected_loss = step(reference)
    resumed = trainer(False)
    resumed.recovery_checkpoint = latest_path(reference)
    assert restore_latest(resumed)[0] == 1
    assert resumed.model.states_are_physical
    actual_loss = step(resumed)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=2e-5, atol=2e-6)
    for (name, a), (_, b) in zip(reference.model.named_parameters(), resumed.model.named_parameters()):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6, msg=name)
        ma = reference.optimizer.state[a].get("momentum_buffer")
        mb = resumed.optimizer.state[b].get("momentum_buffer")
        if ma is not None:
            torch.testing.assert_close(ma, mb, rtol=3e-4, atol=3e-6)
