from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from inference_utils import replace_transpose_conv
from ode_pc import TogglePulseODEXInitFFFB, ToggleWrapper1State
from pc_conv import PCConvReLU6
from validation import MVMConv, Validator


class ToyPulseModel(nn.Module):
    def __init__(self, nonlinear=False, gaussian=False):
        super().__init__()
        torch.manual_seed(23)
        pc = PCConvReLU6(inp_chan=2, out_chan=2, bypass=False, layer_idx=0)
        # Represent an already quantized best checkpoint, as in the launcher.
        with torch.no_grad():
            for conv in (pc.FFconv, pc.FBconv):
                conv.weight.copy_(torch.randint(-15, 16, conv.weight.shape) / 15.)
                conv.weight.flatten()[0] = 1.
        replace_transpose_conv(pc)
        block = TogglePulseODEXInitFFFB(
            pc_conv=pc, noise_level=0., t_end=1.75, toggle_n_cycles=5,
            method="dopri5",
            odexinit_scaling_mode='direct', toggle_timing_mode='fixed',
            toggle_y_time=1e-8, z_over_y_time=1,
            toggle_timing_R=5e4, toggle_timing_C=5e-13)
        source = Path(__file__).resolve().parents[1] / (
            'hardware_data/mc_45_corners/CU_4500_r_vs_vin.csv'
            if gaussian else
            'hardware_data/mc_45_corners/coupler_full_range/fs_25_2.csv')
        self.wrappers = [ToggleWrapper1State(
            ode_block=block, R=5e4, R_max=None, C=5e-13, v_dd=.5, one_over_q=5,
            w_bits=5, enob=None, weight_quant_factor_bits=1,
            nonlinear_R=nonlinear, nonlinear_R_table=str(source),
            nonlinear_R_mc_quantity=('resistance' if gaussian else 'conductance'),
            nonlinear_R_curve_sharing='per_coupler',
            nonlinear_R_curve_sampling=(
                'multivariate_gaussian' if gaussian else
                'empirical_with_replacement'),
            nonlinear_R_curve_seed=4096)]
        self.PcConvs = nn.ModuleList([block])

    def forward(self, x):
        return self.PcConvs[0](x)


def expand(model, directory, offload=False):
    x = torch.full((2, 2, 3, 3), .05)
    validator = Validator(
        model, str(directory), 'cpu',
        [(x, torch.zeros(2, dtype=torch.long))], str(directory),
        wrapper=model.wrappers,
        expanded_gaussian_curve_cpu_offload=offload)
    return x, validator


@pytest.mark.parametrize('noisy', [False, True])
def test_pulse_trajectory_observes_real_forward_without_changing_noise(tmp_path, noisy):
    outputs, rng_states = [], []
    for recording in (False, True):
        model = ToyPulseModel().eval()
        block = model.PcConvs[0]
        if noisy:
            block.enable_spin_variation = True
            block.enable_summing_current_noise = True
            block.enable_coupler_noise = True
            block.enable_dtc_nonideality = True
            block.spin_variation_seed = 9
            block.summing_noise_seed = 11
            block.coupler_noise_seed = 13
            block.dtc_timing_seed = 15
            block.summing_current_p = block.coupler_noise_p = 6e-13
        x, validator = expand(model, tmp_path / str(recording))
        torch.manual_seed(123)
        if recording:
            block._record_pulse_traj = True
            validator.record_full_traj = True
            res, out = validator.capture_validate_data(model.wrappers, x)
            y, z = res['layer_0']['traj']
            steps = res['layer_0']['steps']
            expected = 1 + 5 * 30 + 4
            assert y.shape == z.shape == (expected, 2, 18)
            assert len(steps) == expected and steps[0] == 0
            assert (steps[1:] >= steps[:-1]).all()
            torch.testing.assert_close(torch.from_numpy(y[-1]),
                                       out.detach().reshape(2, -1) * model.wrappers[0].out_scale)
            torch.testing.assert_close(torch.from_numpy(z[-1]),
                block._last_toggle_z.reshape(2, -1))
            assert {'inp', 'init_res', 'out', 'traj', 'steps', 'FF_mat', 'FB_mat'} <= res['layer_0'].keys()
            # At cycle boundaries z resets while y is held unchanged.
            assert (z[31] == 0).all()
            assert (y[31] == y[30]).all()
            if noisy:
                spin = block._spin_factor_y.clone()
                fixed_dtc = {key: val.clone() for key, val in block._dtc_fixed_variation['y'].items()}
                res2, out2 = validator.capture_validate_data(model.wrappers, x)
                assert 'init_res' in res2['layer_0']
                assert torch.equal(block._spin_factor_y, spin)
                for key, val in fixed_dtc.items():
                    assert torch.equal(block._dtc_fixed_variation['y'][key], val)
                assert not torch.equal(out, out2)
        else:
            out = model(x)
        outputs.append(out.detach())
        rng_states.append(torch.random.get_rng_state())
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert torch.equal(rng_states[0], rng_states[1])


def test_tt_corner_pulse_validation_forwarding(tmp_path):
    import sys
    from data_utils import MC45CornerData
    from scripts.run_toggle_nonideality_ablation import parse_args, build_corner_command
    from ode_inference import parse_args as inference_args
    root = Path(__file__).resolve().parents[1]
    argv = ['runner', '--hw_validate', 'true', '--valid_samples', '10',
            '--n_trials', '100', '--activation_curve_sharing', 'per_spin',
            '--mc_relu_monte_carlo_source', '1022_RELU_Voltage',
            '--mc_coupler_nonlinear_variation_source', 'coupler_low_volt_cascode',
            '--full_45_corner_enable_measured_pooling', 'true',
            '--output_dir', str(tmp_path)]
    with patch.object(sys, 'argv', argv):
        args = parse_args()
    catalog = MC45CornerData(str(root / 'hardware_data/mc_45_corners'),
        relu_monte_carlo_source='1022_RELU_Voltage',
        coupler_nonlinear_variation_source='coupler_low_volt_cascode',
        coupler_nonlinear_variation_quantity='conductance', coupler_nominal_R=67e3)
    corner = next(c for c in catalog.corners if c['id'] == 'TT_V1_T1')
    command, _ = build_corner_command(args, corner, catalog.corners.index(corner))
    with patch.object(sys, 'argv', command[2:]):
        resolved = inference_args()
    assert resolved.hw_validate and resolved.rec_full_traj and resolved.test_expanded
    assert resolved.valid_samples == 10 and resolved.noisy_trials == 100
    assert resolved.enable_measured_pooling and resolved.enable_measured_activation
    assert resolved.nonlinear_R and resolved.enable_spin_variation
    assert resolved.enable_dtc_nonideality and resolved.enable_summing_current_noise
    assert resolved.enable_coupler_noise
    assert resolved.hw_val_path == str(tmp_path / 'TT_V1_T1')
    assert 'tt_25_1' in resolved.nonlinear_R_table.lower()
    assert 'tt_25_1' in resolved.activation_curve_path.lower()


def test_pulse_validation_trials_share_inputs_and_save_one_dictionary(tmp_path):
    import sys
    import pickle
    import ode_inference as inference
    name = 'TIMMQAT_C100_1Layers_1.75TEnd_CiFAIR'
    checkpoint = tmp_path / name / f'{name}_best_ckpt.pth'
    checkpoint.parent.mkdir()
    # The model loader is mocked below, but metadata resolution reads the
    # source checkpoint independently, as it does in production.
    torch.save({'measured_pooling': {'mode': 'resistive'}}, checkpoint)
    argv = ['inference', '--model_dir', str(tmp_path), '--model_name', name,
            '--ode_block', 'TogglePulseODEXInitFFFB', '--ode_wrapper', 'ToggleQATTester1State',
            '--pc_conv', 'PCConvReLU6', '--hw_validate', 'true', '--rec_full_traj', 'true',
            '--test_expanded', 'true', '--ablation_single_case', 'true',
            '--noisy_trials', '3', '--valid_samples', '2', '--test_bs', '2',
            '--hw_val_path', str(tmp_path / 'records'), '--expanded_w_dir', str(tmp_path / 'expanded'),
            '--hardware_seed', '11', '--spin_variation_seed', '13',
            '--summing_noise_seed', '15', '--coupler_noise_seed', '17',
            '--dtc_timing_seed', '19', '--d_start', '0', '--d_end', '1',
            '--n_sweep_right', '1']
    with patch.object(sys, 'argv', argv):
        args = inference.parse_args()
    inputs = torch.rand(2, 2, 3, 3)
    targets = torch.zeros(2, dtype=torch.long)
    models = []

    def load_model(**kwargs):
        model = ToyPulseModel().eval()
        model.forward = lambda x: model.PcConvs[0](x).mean((2, 3))
        model.add_noise = lambda **unused: model.PcConvs[0].add_noise()
        block = model.PcConvs[0]
        block.enable_spin_variation = block.enable_summing_current_noise = True
        block.spin_variation_seed = kwargs['ode_params']['spin_variation_seed']
        block.summing_noise_seed = kwargs['ode_params']['summing_noise_seed']
        block.summing_current_p = 6e-13
        kwargs['wrappers']['wrappers'] = model.wrappers
        models.append(model)
        return model

    with patch.object(inference, 'parse_args', return_value=args), \
         patch.object(inference, 'get_test_data', return_value=[(inputs, targets)]), \
         patch.object(inference, 'resolve_preprocessing', return_value=(None, False)), \
         patch('input_preprocessing.resolve_student_normalization', return_value=True), \
         patch.object(inference, 'load_and_prepare_model', side_effect=load_model), \
         patch('torch.cuda.is_available', return_value=False):
        inference.run_ode_inference()
    files = list((tmp_path / 'records').rglob('*.pkl'))
    assert len(files) == 1
    with files[0].open('rb') as handle:
        records = pickle.load(handle)
    assert list(records) == [0, 1, 2]
    assert len(models) == 3
    for trial in records.values():
        torch.testing.assert_close(torch.from_numpy(trial['layer_0']['inp']),
                                   inputs.reshape(2, -1) * models[0].wrappers[0].inp_scale)
        assert trial['layer_0']['traj'][0].shape[1] == 2
    assert not (records[0]['layer_0']['traj'][0] == records[1]['layer_0']['traj'][0]).all()


def test_both_pulse_matrices_expand_and_preserve_ideal_output(tmp_path):
    model = ToyPulseModel().eval()
    x = torch.full((2, 2, 3, 3), .05)
    with torch.no_grad():
        before = model(x)
        expand(model, tmp_path)
        block = model.PcConvs[0]
        assert isinstance(block.FFconv, MVMConv)
        assert isinstance(block.FBconv, MVMConv)
        assert not hasattr(block, '_pulse_unrolling')
        torch.testing.assert_close(model(x), before, atol=1e-6, rtol=1e-5)


def test_incomplete_cache_recovers_and_complete_cache_reuses(tmp_path):
    expand(ToyPulseModel(), tmp_path)
    cache, = tmp_path.glob('cache_*/expanded_weights_0.pth')
    data = torch.load(cache, weights_only=False)
    assert set(data) == {'FFconv', 'FBconv'}
    del data['FFconv']  # Historical buggy cache.
    torch.save(data, cache)
    model = ToyPulseModel()
    expand(model, tmp_path)
    assert set(torch.load(cache, weights_only=False)) == {'FFconv', 'FBconv'}
    with patch('validation.conv2d_to_matrix_fixed_padding', side_effect=AssertionError('must reuse cache')):
        expand(ToyPulseModel(), tmp_path)


def test_both_sides_receive_per_coupler_curves(tmp_path):
    model = ToyPulseModel(nonlinear=True)
    x, _ = expand(model, tmp_path)
    for conv in (model.PcConvs[0].FFconv, model.PcConvs[0].FBconv):
        assert isinstance(conv, MVMConv)
        assert conv.csv_enabled
        assert conv.nonlinear_R_curve_sharing == 'per_coupler'
        assert conv.nonlinear_R_curve_assignment.numel() == conv.mat.values().numel()
        assert conv.nonlinear_R_curve_assignment.unique().numel() > 1
    assert torch.isfinite(model(x)).all()


def test_gaussian_pulse_pcn_offload_preserves_output(tmp_path):
    baseline = ToyPulseModel(nonlinear=True, gaussian=True).eval()
    baseline_x, _ = expand(baseline, tmp_path / 'baseline')
    expected = baseline(baseline_x)

    offloaded = ToyPulseModel(nonlinear=True, gaussian=True).eval()
    x, validator = expand(offloaded, tmp_path / 'offloaded', offload=True)
    try:
        for conv in (offloaded.PcConvs[0].FFconv,
                     offloaded.PcConvs[0].FBconv):
            assert not conv.training
            assert conv.nonlinear_R_curve_gaussian_R_normalized is None
            assert conv._gaussian_curve_cpu is not None
        torch.testing.assert_close(
            offloaded(x), expected, rtol=0, atol=0)
    finally:
        validator.close_curve_stager()
