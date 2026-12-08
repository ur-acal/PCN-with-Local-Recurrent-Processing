"""Equation, event, numerical and model-independent WTA regression tests."""
import argparse
import copy
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from wta import (AnalogHeadWTA, BUFFER_PATH, NoFeedbackWTA, WTAConfig,
                 add_wta_args, make_wta, wta_cli_args, canonical_corner,
                 resolve_evaluation_corner, load_wta_histograms,
                 sample_wta_histogram, load_wta_buffer_bank)


@pytest.mark.parametrize('mode', ['ideal', 'nonideal'])
@pytest.mark.parametrize('level,supply', [(0, 1.176), (1, 1.2), (2, 1.224)])
def test_wta_uses_network_rail_without_stretching_its_buffer(mode, level, supply):
    from final_linear import AnalogLinear
    from voltage_rails import configure_model
    head = AnalogLinear(3, 3).eval()
    head.configure(physical=True, q=.1, v_dd=.6)
    model = configure_model(nn.Sequential(head).eval(),
        dict(mode='corner', supplies='1.176:1.200:1.224'), corner=f'FS_V{level}_T0')
    parser = argparse.ArgumentParser(); add_wta_args(parser)
    args = parser.parse_args(['--enable_wta', 'true', '--wta_mode', mode])
    args.ablation_case_name = f'FS_V{level}_T0'
    decoder = make_wta(model, args).decoder
    assert decoder.supply == supply
    assert decoder.config.assertion_fraction*decoder.supply == pytest.approx(.7*supply)
    assert decoder.buffer_file == (BUFFER_PATH if mode == 'ideal' else load_wta_buffer_bank(args.ablation_case_name)[3])
    result = decoder(torch.tensor([[-supply/2, supply/2, 0.]]))
    assert result.state.min() >= 0 and result.state.max() <= supply


def test_wta_rejects_restricted_fixed_bound_and_unsupported_corner_supply():
    from final_linear import AnalogLinear
    from voltage_rails import configure_model
    head = AnalogLinear(3, 3).eval()
    head.configure(physical=True, q=.1, v_dd=.1)
    model = nn.Sequential(head).eval()
    parser = argparse.ArgumentParser(); add_wta_args(parser)
    args = parser.parse_args(['--enable_wta', 'true'])
    with pytest.raises(ValueError, match='fixed v_dd=0.6'):
        make_wta(model, args)
    configure_model(model, dict(mode='corner', supplies='0.72:0.80:0.88'), corner='TT_V1_T1')
    args.ablation_case_name = 'TT_V1_T1'
    with pytest.raises(ValueError, match='does not support'):
        make_wta(model, args)


def test_defaults_cli_and_opt_in():
    parser = argparse.ArgumentParser()
    add_wta_args(parser)
    args = parser.parse_args([])
    assert args.wta_assertion_fraction == .7
    assert args.wta_max_time == 5e-9 and args.wta_method == 'dopri5'
    assert args.wta_mode == 'ideal' and not hasattr(args, 'evaluation_corner')
    with patch('wta.NoFeedbackWTA', side_effect=AssertionError('must not initialize')):
        assert make_wta(nn.Identity(), args) is None
    assert wta_cli_args(args) == []
    args = parser.parse_args(['--enable_wta', 'true', '--wta_assertion_fraction', '.9',
                             '--wta_method', 'euler', '--wta_step_size', '1e-13'])
    forwarded = parser.parse_args(wta_cli_args(args))
    assert vars(args) == vars(forwarded)
    with pytest.raises(SystemExit):
        parser.parse_args(['--evaluation_corner', 'FS_V0_T0'])


@pytest.mark.parametrize('entrypoint', ['pcn_driver', 'pcn_eval', 'feedforward_driver',
                                      'feedforward_eval'])
def test_evaluation_corner_is_removed_from_production_parsers(entrypoint, capsys):
    from scripts.run_toggle_nonideality_ablation import parse_args as pcn_driver
    from ode_inference import parse_args as pcn_eval
    from scripts.run_feedforward_mc45_ablation import parse_args as feedforward_driver
    from baseline.evaluate_physical_feedforward_cifar import parse_args as feedforward_eval
    parser, required = {
        'pcn_driver': (pcn_driver, []),
        'pcn_eval': (pcn_eval, ['--model_dir', 'unused', '--model_name', 'unused']),
        'feedforward_driver': (feedforward_driver, ['--model_name', 'unused', '--checkpoint', 'unused']),
        'feedforward_eval': (feedforward_eval, ['--model_name', 'unused', '--checkpoint', 'unused']),
    }[entrypoint]
    with patch.object(sys, 'argv', ['eval', *required, '--evaluation_corner', 'FS_V0_T0']):
        with pytest.raises(SystemExit) as error:
            parser()
    assert error.value.code == 2
    assert 'unrecognized arguments: --evaluation_corner' in capsys.readouterr().err


@pytest.mark.parametrize('wta_mode,thermal,expanded,tc,expected', [
    ('ideal',False,False,False,9), ('nonideal',False,False,False,9),
    ('nonideal',True,True,False,9), (None,False,False,False,1),
    (None,True,True,False,5), (None,False,False,True,9),
])
def test_pcn_wta_respects_requested_trials_without_changing_legacy_counts(
        wta_mode,thermal,expanded,tc,expected):
    import ast
    from pathlib import Path
    import ode_inference
    argv=['eval','--model_dir','unused','--model_name','unused',
          '--noisy_trials','9','--thermal_noise',str(thermal).lower(),
          '--test_expanded',str(expanded).lower()]
    if wta_mode:
        argv+=['--enable_wta','true','--wta_mode',wta_mode]
    with patch.object(sys,'argv',argv):
        args=ode_inference.parse_args()
    args.tc_nonidealities=tc
    # Execute the production trial-selection statements, not a copied formula.
    tree=ast.parse(Path(ode_inference.__file__).read_text())
    loop=next(node for node in ast.walk(tree) if isinstance(node,ast.For)
              and isinstance(node.target,ast.Name) and node.target.id=='noise_level')
    statements=[]
    for node in loop.body:
        if isinstance(node,ast.For):
            break
        statements.append(node)
    context=dict(args=args,noisy_trials=args.noisy_trials,noise_level=0.,pulse_validation=False)
    exec(compile(ast.Module(body=statements,type_ignores=[]),'actual_trial_selection','exec'),context)
    assert context['trials']==expected


@pytest.mark.parametrize('kwargs', [dict(assertion_fraction=0), dict(assertion_fraction=1),
    dict(max_time=-1), dict(rtol=float('nan')), dict(method='rk2'),
    dict(method='euler'), dict(max_steps=0), dict(step_size=0)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WTAConfig(**kwargs)


@pytest.mark.parametrize('classes', [1, 10, 100])
def test_equations_and_shared_capacitance(classes):
    wta = NoFeedbackWTA()
    state = torch.linspace(.1, .4, classes+1, dtype=torch.float64)[None]
    inputs = torch.linspace(.3, .7, classes, dtype=torch.float64)[None]
    current = 1.1e-12*5.83333*torch.exp((inputs-state[:, :1])/(1.6*25.6926e-3))
    expected_c = (current.sum(1)-2e-6)/(classes/3*1.7e-15)
    expected_x = (1.1*current-.98e-6*(1+2.696537*state[:, 1:])/
                  (1+2.696537*.467928))/2.6e-15
    actual = wta.derivative(state, inputs)
    torch.testing.assert_close(actual[:, 0], expected_c)
    torch.testing.assert_close(actual[:, 1:], expected_x)
    # The prohibited lambda_ref=0 simplification gives different derivatives.
    simplified = (1.1*current-.98e-6*(1+2.696537*state[:, 1:]))/2.6e-15
    assert not torch.allclose(actual[:, 1:], simplified)


def test_actual_buffer_interpolation_and_medoid():
    data = np.genfromtxt(BUFFER_PATH, delimiter=',', names=True)
    curves = np.stack([data[f'Vout_{i}'] for i in range(1, 101)])
    manifest_path = BUFFER_PATH.parent/'downsampling_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        entry = next(row for row in manifest['files'] if row['name'] == BUFFER_PATH.name)
        native_grid = manifest['source_grids'][entry['source_grid_id']]
        # Preserve the original uniformly sampled full-curve medoid criterion;
        # an unweighted mean on adaptive knots would change its definition.
        curves = np.stack([np.interp(native_grid, data['Vin'], curve) for curve in curves])
    costs = np.array([np.abs(curves-y).mean(1).sum() for y in curves])
    assert costs.argmin()+1 == 54
    wta = NoFeedbackWTA()
    torch.testing.assert_close(wta.buffer(wta.buffer_input), wta.buffer_output)
    x = torch.tensor([.2, .6199, .9], dtype=torch.float64)
    expected = np.interp(x, data['Vin'], data['Vout_54'])
    np.testing.assert_allclose(wta.buffer(x), expected, rtol=1e-12)


class ConstantRateWTA(NoFeedbackWTA):
    def derivative(self, state, inputs):
        # inputs are absolute volts here; use them as arbitrary test rates V/ns.
        return torch.cat((-torch.ones_like(inputs[:, :1]), inputs), 1)*1e9


@pytest.mark.parametrize('method', ['euler', 'dopri5'])
def test_first_event_not_step_end_tie_and_projection(method):
    config = WTAConfig(method=method, step_size=1e-9, max_step=1e-9, max_time=2e-9)
    wta = ConstantRateWTA(config)
    result = wta(torch.tensor([[.5, .3]], dtype=torch.float64))
    crossing = np.interp(.7*1.2, wta.buffer_output, wta.buffer_input)
    assert result.predicted.tolist() == [0]
    assert result.candidate_count.tolist() == [1]
    assert result.readout_time.item() == pytest.approx(crossing/1.1*1e-9, abs=1e-17)
    assert result.state[0, 0] == 0  # negative common-node drift projected
    assert (result.state >= 0).all() and (result.state <= 1.2).all()


def test_deadline_ties_and_private_rng():
    config = WTAConfig(method='euler', step_size=1e-9, max_step=1e-9, max_time=2e-9, seed=17)
    wta = ConstantRateWTA(config)
    inputs = torch.tensor([[.5, .5], [-.6, -.6]], dtype=torch.float64)
    rng = torch.random.get_rng_state().clone()
    result = wta(inputs)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert result.candidate_count.tolist() == [2, 0]
    assert result.timed_out.tolist() == [False, True]
    assert result.readout_time[1] == config.max_time
    repeat = ConstantRateWTA(config)(inputs)
    assert torch.equal(result.predicted, repeat.predicted)
    assert (result.predicted >= 0).all() and (result.predicted < 2).all()


def test_assertion_fraction_changes_output_readout_not_ode():
    x = torch.tensor([[.5, .3]], dtype=torch.float64)
    times = []
    for fraction in (.6, .7, .9):
        cfg = WTAConfig(method='euler', step_size=1e-9, max_step=1e-9,
                        assertion_fraction=fraction)
        wta = ConstantRateWTA(cfg)
        result = wta(x)
        expected = np.interp(fraction*1.2, wta.buffer_output, wta.buffer_input)/1.1*1e-9
        assert result.readout_time.item() == pytest.approx(expected, abs=1e-17)
        times.append(result.readout_time.item())
    assert times[0] < times[1] < times[2]


def test_euler_exact_step_count_deadline():
    cfg = WTAConfig(method='euler', step_size=1e-11, max_time=1e-9, max_steps=100)
    result = ConstantRateWTA(cfg)(torch.full((1, 2), -.6, dtype=torch.float64))
    assert result.steps == 100 and result.timed_out.item()
    assert result.readout_time.item() == cfg.max_time


@pytest.mark.parametrize('bad', [torch.tensor([[float('nan')]]), torch.tensor([[.7]]),
                                torch.ones(3), torch.ones(2, 3, dtype=torch.long)])
def test_invalid_voltage_inputs(bad):
    with pytest.raises(ValueError):
        NoFeedbackWTA()(bad)


def test_actual_ode_tolerance_batch_and_class_permutation():
    x = torch.tensor([[.1, -.1, -.2], [.6, -.6, -.6]], dtype=torch.float64)
    normal = NoFeedbackWTA()(x)
    precise = NoFeedbackWTA(WTAConfig(rtol=1e-9, atol=1e-12, max_step=1e-11))(x)
    assert normal.predicted.tolist() == precise.predicted.tolist() == [0, 0]
    torch.testing.assert_close(normal.readout_time, precise.readout_time, rtol=2e-4, atol=2e-14)
    perm = torch.tensor([2, 0, 1])
    permuted = NoFeedbackWTA()(x[:, perm])
    assert perm[permuted.predicted].tolist() == [0, 0]
    for row in range(len(x)):
        one = NoFeedbackWTA()(x[row:row+1])
        torch.testing.assert_close(one.readout_time, normal.readout_time[row:row+1], rtol=2e-4, atol=2e-14)


def test_independent_scipy_reference():
    from scipy.integrate import solve_ivp
    wta = NoFeedbackWTA(WTAConfig(rtol=1e-9, atol=1e-12, max_step=1e-11))
    signed = torch.tensor([[.1, -.1, -.2]], dtype=torch.float64)
    absolute = signed.numpy()[0]+.6
    threshold = np.interp(.84, wta.buffer_output, wta.buffer_input)

    def rhs(t, state):
        current = 1.1e-12*5.83333*np.exp((absolute-state[0])/(1.6*25.6926e-3))
        drift = np.r_[(current.sum()-2e-6)/1.7e-15,
                      (1.1*current-.98e-6*(1+2.696537*state[1:])/
                       (1+2.696537*.467928))/2.6e-15]*1e-9
        drift[(state <= 0) & (drift < 0)] = 0
        drift[(state >= 1.2) & (drift > 0)] = 0
        return drift

    def event(t, state): return state[1]-threshold
    event.terminal = True
    event.direction = 1
    reference = solve_ivp(rhs, (0, 10), np.zeros(4), events=event,
                          method='DOP853', rtol=1e-11, atol=1e-13, max_step=.005)
    result = wta(signed)
    assert reference.success and len(reference.t_events[0]) == 1
    assert result.readout_time.item()/1e-9 == pytest.approx(reference.t_events[0][0], abs=2e-6)
    np.testing.assert_allclose(result.state[0], reference.y[:, -1], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('mode',['ideal','nonideal'])
def test_euler_refinement_matches_dopri5(mode):
    # Avoid the extreme high-input transient for this fixed-step comparison.
    x = torch.tensor([[.1 if mode=='ideal' else .15, -.1, -.2]], dtype=torch.float64)
    hardware=dict(corner='FS_V2_T1',classes=3)
    reference = NoFeedbackWTA(WTAConfig(mode=mode,rtol=1e-9, atol=1e-12),**hardware)(x)
    errors = []
    for step in (2e-12, 1e-12):
        result = NoFeedbackWTA(WTAConfig(mode=mode,method='euler', step_size=step),**hardware)(x)
        assert result.predicted.tolist() == [0]
        errors.append(abs(float(result.readout_time-reference.readout_time)))
    assert errors[1] < errors[0]
    assert errors[1] < 2e-12


def test_class_counts_and_step_limit():
    for count in (10, 100):
        x = torch.full((1, count), -.3)
        x[0, count-1] = .3
        result = NoFeedbackWTA()(x)
        assert result.predicted.item() == count-1
        assert result.state.shape == (1, count+1)
    with pytest.raises(RuntimeError, match='max_steps'):
        NoFeedbackWTA(WTAConfig(max_steps=1))(torch.zeros(1, 10))


def test_cuda_matches_cpu():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    x = torch.tensor([[.1, -.1, -.2]], dtype=torch.float64)
    cpu = NoFeedbackWTA()(x)
    gpu = NoFeedbackWTA().cuda()(x.cuda())
    assert torch.equal(cpu.predicted, gpu.predicted.cpu())
    torch.testing.assert_close(cpu.readout_time, gpu.readout_time.cpu(), rtol=2e-5, atol=1e-14)


def test_feedforward_evaluator_disabled_and_enabled(capsys):
    from final_linear import AnalogLinear
    from baseline.evaluate_physical_feedforward_cifar import evaluate
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = AnalogLinear(3, 3)
            self.fc.configure(physical=True, q=.1, v_dd=.6)
            self.fc.forward = lambda x: x
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            return self.fc(x)
    model = Model().eval()
    loader = [(torch.tensor([[.1, -.1, -.2]]), torch.tensor([0]))]
    rng = torch.random.get_rng_state().clone()
    assert evaluate(model, loader, 'cpu') == 100
    assert model.calls == 1 and torch.equal(rng, torch.random.get_rng_state())
    assert evaluate(model, loader, 'cpu', wta=AnalogHeadWTA(model)) == 100
    assert model.calls == 2
    assert 'WTA_RESULT' in capsys.readouterr().out


def test_pcn_test_once_opt_in(capsys):
    from inference_utils import test_once
    from final_linear import AnalogLinear
    head = AnalogLinear(3, 3)
    head.configure(physical=True, q=.1, v_dd=.6)
    head.forward = lambda x: x
    model = nn.Sequential(head).eval()
    loader = [(torch.tensor([[.1, -.1, -.2]]), torch.tensor([0]))]
    test_once(model, loader, wta=AnalogHeadWTA(model))
    assert 'WTA_RESULT' in capsys.readouterr().out


def test_toggle_driver_forwards_wta_to_actual_evaluator_parser():
    from scripts.run_toggle_nonideality_ablation import parse_args, build_command
    import ode_inference
    with patch.object(sys, 'argv', ['runner', '--model_name', 'TIMMQAT_C100_CiFAIR',
        '--enable_wta', 'true', '--wta_assertion_fraction', '.8',
        '--wta_max_time', '7e-9', '--wta_method', 'euler', '--wta_step_size', '1e-13']):
        args = parse_args()
    command = build_command(args, 'all_known')
    with patch.object(sys, 'argv', ['ode_inference.py', *command[command.index('ode_inference.py')+1:]]):
        actual = ode_inference.parse_args()
    assert actual.enable_wta and actual.wta_assertion_fraction == .8
    assert actual.wta_max_time == 7e-9 and actual.wta_method == 'euler'
    assert actual.wta_step_size == 1e-13


@pytest.mark.parametrize('mode',['ideal','nonideal'])
@pytest.mark.parametrize('family', ['coupler_monte', 'coupler_full_range',
                                  'coupler_low_volt_cascode', 'CU_4500_r_vs_vin.csv'])
def test_feedforward_mc45_forwards_wta_to_actual_evaluator_parser(tmp_path,mode,family):
    from scripts.run_feedforward_mc45_ablation import parse_args, run_corner
    from baseline.evaluate_physical_feedforward_cifar import parse_args as evaluator_args
    from data_utils import MC45CornerData
    from unittest.mock import MagicMock
    with patch.object(sys, 'argv', ['runner', '--model_name', 'wrn_flexible_cifar_avgpool_shortcut',
        '--checkpoint', 'existing_last_ckpt.pth', '--output_dir', str(tmp_path),
        '--n_trials', '1', '--enable_wta', 'true', '--wta_assertion_fraction', '.8',
        '--wta_mode',mode]):
        args = parse_args()
    catalog = MC45CornerData(BUFFER_PATH.parents[2],
                            coupler_nonlinear_variation_source=family)
    for corner in catalog.corners:
        process = MagicMock()
        process.stdout = ['trial 0: accuracy=10.0%\n']
        process.wait.return_value = 0
        with patch('scripts.run_feedforward_mc45_ablation.subprocess.Popen', return_value=process) as popen:
            run_corner(args, corner, [None])
        command = popen.call_args.args[0]
        assert '--evaluation_corner' not in command
        with patch.object(sys, 'argv', ['eval', *command[command.index('baseline/evaluate_physical_feedforward_cifar.py')+1:]]):
            actual = evaluator_args()
        assert actual.enable_wta and actual.wta_assertion_fraction == .8
        assert actual.wta_method == 'dopri5' and actual.wta_max_time == 5e-9
        assert actual.wta_mode == mode and not hasattr(actual, 'evaluation_corner')
        assert resolve_evaluation_corner(actual) == corner['id']


def test_adapter_generic_name_single_forward_no_model_changes():
    from final_linear import AnalogLinear, DigitalLinear
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.arbitrary_name = AnalogLinear(3, 3)
            self.arbitrary_name.configure(physical=True, q=.1, v_dd=.6)
            # Capture actual head output even when the model restores logits.
            self.arbitrary_name.forward = lambda x: x
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            return self.arbitrary_name(x)/.1
    model = Model().eval()
    before = copy.deepcopy(model.state_dict())
    adapter = AnalogHeadWTA(model)
    x = torch.tensor([[.1, -.1, -.2]])
    output, result = adapter.forward(model, x)
    assert model.calls == 1 and not model.arbitrary_name._forward_hooks
    torch.testing.assert_close(output, x/.1)
    for key, value in before.items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    assert result.predicted.item() == 0
    adapter.record(result, torch.tensor([0]), output)
    assert adapter.summary()['wta_accuracy_percent'] == 100
    with pytest.raises(ValueError, match='evaluation-only'):
        adapter.forward(model.train(), x)
    with pytest.raises(ValueError, match='exactly one'):
        AnalogHeadWTA(nn.Sequential(DigitalLinear(3, 3)))
    with pytest.raises(ValueError, match='physical'):
        AnalogHeadWTA(nn.Sequential(AnalogLinear(3, 3)))


def test_histogram_workbook_units_counts_and_no_pooled_process():
    groups = load_wta_histograms()
    assert len(groups) == 7*5
    assert all(process != 'ALL' for _,process in groups)
    bins = groups['nUT_V','TT']
    assert bins.shape == (65,3) and bins[:,2].sum() == 900
    assert .03 < bins[0,0] < .06  # SI volts, not displayed millivolts
    assert groups['Cc_F','TT'][:,1].max() < 1e-12  # SI F, not fF
    assert not any(name == 'Vsw_V' for name,_ in groups)


def test_histogram_sampling_reconstructs_counts_not_density_or_midpoints():
    # Deliberately unequal widths, probabilities 1:3, plus a zero-count bin.
    bins = torch.tensor([[0.,1.,1.],[2.,12.,3.],[20.,21.,0.]], dtype=torch.float64)
    global_rng = torch.random.get_rng_state().clone()
    with patch('wta.load_wta_histograms', return_value={('g','TT'):bins}):
        x = sample_wta_histogram('g','TT',40000,torch.Generator().manual_seed(15))
    assert torch.equal(global_rng,torch.random.get_rng_state())
    first,second = x < 1, x >= 2
    assert float(first.double().mean()) == pytest.approx(.25,abs=.01)
    assert (first | second).all() and x.max() < 12
    assert float(x[first].mean()) == pytest.approx(.5,abs=.02)
    assert float(x[second].mean()) == pytest.approx(7,abs=.08)
    assert x.unique().numel() > 39000  # not bin centers


@pytest.mark.parametrize('process',['TT','FF','SS','FS','SF'])
@pytest.mark.parametrize('v',[0,1,2])
@pytest.mark.parametrize('t',[0,1,2])
def test_all_45_wta_corner_banks(process,v,t):
    corner=f'{process}_V{v}_T{t}'
    x,y,supply,path=load_wta_buffer_bank(corner)
    assert y.shape == (150,100) and x[-1] == supply
    assert supply == (1.176,1.2,1.224)[v]
    assert path.name == f'{process.lower()}_{(-20,25,85)[t]}_{v}.csv'


def test_shared_corner_resolution_and_rejecting_mismatch():
    args=argparse.Namespace(ablation_case_name='FS_V0_T0',
        nonlinear_R_table='/bank/fs_-20_0.csv',
        activation_curve_path='/override/tt_25_1.csv')
    assert resolve_evaluation_corner(args)=='FS_V0_T0'
    args.ablation_case_name='all_known'
    assert resolve_evaluation_corner(args)=='FS_V0_T0'
    args.ablation_case_name='FS_V2_T1'
    with pytest.raises(ValueError,match='mismatch'):
        resolve_evaluation_corner(args)
    args.voltage_rail_mode = 'corner'
    assert resolve_evaluation_corner(args) == 'FS_V2_T1'
    args.voltage_rail_mode = 'fixed'
    args.nonlinear_R_table='/bank/singleton.csv'
    assert resolve_evaluation_corner(args)=='FS_V2_T1'
    with pytest.raises(ValueError,match='no TT fallback'):
        resolve_evaluation_corner(argparse.Namespace())
    for invalid in ('ALL','TT','TT_V3_T0','FS_V0_T3','None'):
        with pytest.raises(ValueError): canonical_corner(invalid)


def test_shared_bank_corner_uses_existing_indices_and_rejects_ambiguous_selection():
    from data_utils import MC45CornerData
    path = BUFFER_PATH.parents[2]/'CU_4500_r_vs_vin.csv'
    corners = MC45CornerData.coupler_file_corners(path)
    for (process, voltage, temperature), entry in corners.items():
        expected = f'{process.upper()}_V{voltage}_T{temperature}'
        for indices in (entry['curve_indices'], ','.join(map(str, entry['curve_indices']))):
            args = argparse.Namespace(nonlinear_R_table=path,
                                      nonlinear_R_curve_bank_indices=indices)
            assert resolve_evaluation_corner(args) == expected
        args.nonlinear_R_curve_bank_indices = [entry['curve_indices'][0]]
        assert resolve_evaluation_corner(args) == expected
    mixed = [entry['curve_indices'][0] for entry in corners.values()]
    for indices in (mixed, [], None, [-1]):
        args = argparse.Namespace(nonlinear_R_table=path,
                                  nonlinear_R_curve_bank_indices=indices)
        with pytest.raises(ValueError, match='no TT fallback'):
            resolve_evaluation_corner(args)


def test_optional_custom_bank_fallback_does_not_weaken_required_wta_corner():
    path = BUFFER_PATH.parents[2]/'coupler_low_volt_cascode_tt_representative_singleton.csv'
    args = argparse.Namespace(nonlinear_R_table=path, nonlinear_R_curve_bank_indices=[0])
    assert resolve_evaluation_corner(args, required=False) is None
    with pytest.raises(ValueError, match='Cannot parse alternative CU column'):
        resolve_evaluation_corner(args)
    args.ablation_case_name = 'FS_V0_T0'
    args.nonlinear_R_table = '/bank/ff_85_2.csv'
    with pytest.raises(ValueError, match='mismatch'):
        resolve_evaluation_corner(args, required=False)


@pytest.mark.parametrize('count',[10,100])
def test_nonideal_equations_and_per_channel_buffer_reference(count):
    d=NoFeedbackWTA(WTAConfig(mode='nonideal',seed=19),corner='FS_V0_T0',classes=count)
    state=torch.linspace(.1,.4,count+1,dtype=torch.float64)[None].repeat(2,1)
    inputs=torch.linspace(.3,.7,count,dtype=torch.float64)[None].repeat(2,1)
    currents=d.I0*d.geometry*np.exp((inputs.numpy()-state[:,:1].numpy())/d.hw_nUT.numpy())
    expected_c=(currents.sum(1,keepdims=True)-d.Ic)/d.hw_Cc.numpy()
    expected_x=(d.hw_g.numpy()*currents-d.Im*(1+d.hw_lambda4.numpy()*state[:,1:].numpy())/
                (1+d.hw_lambda_ref.numpy()*d.hw_VREF.numpy()))/d.hw_Cx.numpy()
    np.testing.assert_allclose(d.derivative(state,inputs),np.concatenate((expected_c,expected_x),1),rtol=1e-12)
    torch.testing.assert_close(d.hw_Cc,d.hw_Cc100*(count/100),rtol=0,atol=0)
    for attr in ('nUT','g','lambda4','Cx'):
        assert getattr(d,'hw_'+attr).shape == (count,)
    for attr in ('lambda_ref','VREF','Cc100'):
        assert getattr(d,'hw_'+attr).shape == (1,)
    x,bank,_,_=load_wta_buffer_bank('FS_V0_T0')
    probe=torch.linspace(0,d.supply,count,dtype=torch.float64)[None].repeat(3,1)
    expected=np.stack([np.interp(probe[0],x,bank[:,int(index)])
                       for index in d.buffer_indices])
    # Every column uses its own assigned buffer, shared across batch items.
    np.testing.assert_allclose(d.buffer(probe)[0],expected.diagonal(),rtol=1e-12,atol=1e-14)
    if count == 100:
        assert d.buffer_indices.unique().numel() < count  # replacement, not permutation


def test_nonideal_hardware_lifecycle_rng_and_deadline_pairing():
    rng=torch.random.get_rng_state().clone()
    config=WTAConfig(mode='nonideal',seed=40)
    a=NoFeedbackWTA(config,corner='FS_V0_T0',classes=10)
    b=NoFeedbackWTA(WTAConfig(mode='nonideal',seed=40,max_time=10e-9),corner='FS_V0_T0',classes=10)
    c=NoFeedbackWTA(WTAConfig(mode='nonideal',seed=41),corner='FS_V0_T0',classes=10)
    assert a.hardware==b.hardware and a.hardware!=c.hardware
    assert a.generator.initial_seed()!=a.hardware_seed
    snapshots={k:v.clone() for k,v in a.named_buffers()}
    x=torch.full((2,10),-.3); x[:,0]=.2
    one,two=a(x),a(x)
    assert torch.equal(one.predicted,two.predicted)
    for k,v in a.named_buffers(): torch.testing.assert_close(v,snapshots[k],rtol=0,atol=0)
    assert torch.equal(rng,torch.random.get_rng_state())
    assert (one.state>=0).all() and (one.state<=1.176).all()
    with pytest.raises(ValueError,match='class count'):
        a(torch.zeros(1,11))


def test_process_histograms_reused_across_vt_but_not_buffer_banks():
    config=WTAConfig(mode='nonideal',seed=5)
    a=NoFeedbackWTA(config,corner='FS_V0_T0',classes=10)
    b=NoFeedbackWTA(config,corner='FS_V2_T1',classes=10)
    assert a.hardware==b.hardware  # same FS histogram and private seed
    assert a.buffer_file!=b.buffer_file and a.supply!=b.supply
    assert not torch.equal(a.buffer_output,b.buffer_output)


def test_supply_dependent_input_conversion_and_projection():
    class CaptureInput(ConstantRateWTA):
        def derivative(self,state,inputs):
            self.seen=inputs.clone()
            return super().derivative(state,inputs)
    d=CaptureInput(WTAConfig(mode='nonideal',method='euler',step_size=1e-11,max_time=1e-11),
                   corner='FS_V0_T0',classes=3)
    r=d(torch.tensor([[-.6,0,.6]],dtype=torch.float64))
    torch.testing.assert_close(d.seen,torch.tensor([[0,.588,1.176]],dtype=torch.float64),rtol=0,atol=1e-15)
    assert (r.state>=0).all() and (r.state<=1.176).all()


@pytest.mark.parametrize('mode',['ideal','nonideal'])
@pytest.mark.parametrize('corner',['FS_V0_T0','FS_V2_T1'])
def test_nonideal_adapter_leaves_global_rng_and_model_logits_unchanged(mode,corner):
    from final_linear import AnalogLinear
    head=AnalogLinear(3,3).eval()
    head.configure(physical=True,q=.1,v_dd=.6)
    head.forward=lambda x:x
    model=nn.Sequential(head).eval()
    parser=argparse.ArgumentParser(); add_wta_args(parser)
    args=parser.parse_args(['--enable_wta','true','--wta_mode',mode])
    _, voltage, temperature = corner.split('_')
    args.nonlinear_R_table=f'/bank/fs_{(-20,25,85)[int(temperature[1:])]}_{voltage[1:]}.csv'
    before=copy.deepcopy(model.state_dict())
    rng=torch.random.get_rng_state().clone()
    adapter=make_wta(model,args,trial=2)
    x=torch.tensor([[.1,-.1,-.2]])
    raw,result=adapter.forward(model,x)
    assert torch.equal(raw,x) and torch.equal(rng,torch.random.get_rng_state())
    assert adapter.decoder.config.seed==2
    for k,v in before.items(): assert torch.equal(v,model.state_dict()[k])
    info=adapter.summary()
    assert info['mode']==mode and info['wta_wall_seconds']>0
    if mode=='nonideal':
        assert info['corner']==corner and info['histogram_process']=='FS'
        assert info['supply_voltage']==(1.176,1.2,1.224)[int(voltage[1:])]
        assert len(info['hardware']['buffer_columns'])==3
        reference=AnalogHeadWTA(model,WTAConfig(mode='nonideal',seed=2),corner=corner)
        _,expected=reference.forward(model,x)
        assert info['hardware']==reference.summary()['hardware']
        for field in ('predicted','readout_time','timed_out','candidate_count','state'):
            assert torch.equal(getattr(result,field),getattr(expected,field))


@pytest.mark.parametrize('family', ['coupler_monte', 'coupler_low_volt_cascode',
                                  'CU_4500_r_vs_vin.csv'])
def test_nonideal_mc45_driver_shared_corner_forwarding(family):
    from scripts.run_toggle_nonideality_ablation import parse_args,build_corner_command
    from data_utils import MC45CornerData
    import ode_inference
    with patch.object(sys,'argv',['runner','--enable_wta','true','--wta_mode','nonideal']):
        args=parse_args()
    catalog=MC45CornerData(BUFFER_PATH.parents[2],
                          coupler_nonlinear_variation_source=family)
    for index,corner in enumerate(catalog.corners):
        command,_=build_corner_command(args,corner,index)
        assert '--evaluation_corner' not in command
        with patch.object(sys,'argv',['eval',*command[command.index('ode_inference.py')+1:]]):
            actual=ode_inference.parse_args()
        assert actual.wta_mode=='nonideal' and not hasattr(actual,'evaluation_corner')
        assert actual.ablation_case_name==corner['id']==resolve_evaluation_corner(actual)


@pytest.mark.parametrize('kind',['pcn','feedforward'])
def test_existing_corner_ids_select_wta_runs_without_a_second_selector(tmp_path,kind):
    from scripts import run_toggle_nonideality_ablation as pcn
    from scripts import run_feedforward_mc45_ablation as feedforward
    driver=pcn if kind=='pcn' else feedforward
    required=(['--full_45_corner_test','true'] if kind=='pcn' else
              ['--model_name','unused','--checkpoint','unused'])
    requested=['fs_v0_t0','FS_V2_T1']
    argv=['runner',*required,'--output_dir',str(tmp_path),'--n_trials','1',
          '--enable_wta','true','--wta_mode','nonideal','--corner_ids',*requested]
    observed=[]
    def record(args,corner,*unused):
        assert args.enable_wta and args.wta_mode=='nonideal'
        assert not hasattr(args,'evaluation_corner')
        observed.append(corner['id'])
        return []
    writer='write_corner_outputs' if kind=='pcn' else 'write_outputs'
    with patch.object(sys,'argv',argv),patch.object(driver,'run_corner',side_effect=record), \
         patch.object(driver,writer):
        driver.main()
    assert observed==[name.upper() for name in requested]


@pytest.mark.parametrize('count',[10,100])
@pytest.mark.parametrize('corner',['FS_V0_T0','FS_V2_T1'])
def test_nonideal_cuda_matches_cpu(count,corner):
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    kwargs=dict(corner=corner,classes=count)
    config=WTAConfig(mode='nonideal',seed=9)
    x=torch.full((3,count),-.2,dtype=torch.float64); x[:,0]=.2
    cpu=NoFeedbackWTA(config,**kwargs)(x)
    gpu=NoFeedbackWTA(config,**kwargs).cuda()(x.cuda())
    assert torch.equal(cpu.predicted,gpu.predicted.cpu())
    assert torch.equal(cpu.timed_out,gpu.timed_out.cpu())
    torch.testing.assert_close(cpu.readout_time,gpu.readout_time.cpu(),rtol=2e-5,atol=1e-14)


@pytest.mark.parametrize('seed',[0,10])
def test_nonideal_independent_scipy_reference(seed):
    from scipy.integrate import solve_ivp
    d=NoFeedbackWTA(WTAConfig(mode='nonideal',seed=seed,rtol=1e-9,atol=1e-12,max_step=1e-11),
                      corner='FS_V2_T1',classes=3)
    signed=torch.tensor([[.15,-.1,-.2]],dtype=torch.float64)
    inputs=np.clip(signed.numpy()[0]+d.supply/2,0,d.supply)
    def rhs(t,state):
        current=d.I0*d.geometry*np.exp((inputs-state[0])/d.hw_nUT.numpy())
        common=(current.sum()-d.Ic)/float(d.hw_Cc[0])
        branch=(d.hw_g.numpy()*current-d.Im*(1+d.hw_lambda4.numpy()*state[1:])/
                (1+float(d.hw_lambda_ref[0]*d.hw_VREF[0])))/d.hw_Cx.numpy()
        result=np.r_[common,branch]*1e-9
        result[(state<=0)&(result<0)]=0
        result[(state>=d.supply)&(result>0)]=0
        return result
    events=[]
    for k in range(3):
        threshold=np.interp(.7*d.supply,d.buffer_output[:,k],d.buffer_input)
        def event(t,state,k=k,threshold=threshold): return state[k+1]-threshold
        event.terminal=True; event.direction=1
        events.append(event)
    reference=solve_ivp(rhs,(0,5),np.zeros(4),events=events,method='DOP853',
                        rtol=1e-11,atol=1e-13,max_step=.002)
    result=d(signed)
    assert reference.success
    crossings=[(float(ts[0]),k) for k,ts in enumerate(reference.t_events) if len(ts)]
    if crossings:
        assert not result.timed_out.item()
        assert result.predicted.item()==min(crossings)[1]
        assert result.readout_time.item()/1e-9==pytest.approx(min(crossings)[0],rel=3e-4,abs=2e-6)
    else:
        assert result.timed_out.item() and result.readout_time.item()==d.config.max_time
        np.testing.assert_allclose(result.state[0],reference.y[:,-1],atol=2e-6,rtol=3e-4)
