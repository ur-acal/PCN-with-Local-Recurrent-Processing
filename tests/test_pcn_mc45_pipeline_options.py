"""Exercise the real PCN evaluation function without launching inference."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_diagnostic_pooling_override_reaches_shared_evaluator_helper(monkeypatch):
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pytest
    import measured_pooling as pooling
    import ode_inference as entry
    model = object()
    factory = Mock(return_value=model)
    monkeypatch.setattr(pooling, 'configure_measured_pooling', factory)
    old_entry = Mock(side_effect=AssertionError('obsolete diagnostic hook called'))
    monkeypatch.setattr(entry, 'configure_measured_pooling', old_entry)
    # Execute the actual process-local diagnostic patch, not a copied wrapper.
    source = ROOT / 'diagnostic_scripts/profile_tc_eval_cost.py'
    tree = ast.parse(source.read_text())
    block = next(node for node in tree.body if isinstance(node, ast.If)
                 and ast.unparse(node.test) == 'a.toggle_pooling_curve_path')
    context = dict(a=SimpleNamespace(toggle_pooling_curve_path='override.csv'),
                   entry=entry, Path=Path)
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(source), 'exec'), context)
    args = SimpleNamespace(enable_measured_pooling=True, measured_pooling_mode='resistive',
        tc_nonidealities=False, nonlinear_R_table='original.csv',
        nonlinear_R_curve_sampling='empirical_with_replacement', R=67e3,
        resistance_floor_ohms=None, nonlinear_R_mc_quantity='conductance',
        nonlinear_R_train_mode='none', nonlinear_R_corner_range='all')
    assert pooling.configure_pcn_pooling_from_args(model, [], args) is model
    assert factory.call_args.kwargs['curve_path'] == str(Path('override.csv').resolve())
    assert factory.call_args.kwargs['curve_gaussian'] is None
    old_entry.assert_not_called()
    with pytest.raises(ValueError, match='requires resistive measured pooling'):
        pooling.configure_measured_pooling(model, [], mode='buffer')


def resolve_eval(tmp_path, **overrides):
    launcher = ROOT / 'launch_scripts/run_kdcrd_then_ft.sbatch'
    lines = launcher.read_text().splitlines()
    stop = next(i for i, line in enumerate(lines) if line.startswith('# PHASE 1: TRAIN'))
    env = dict(os.environ, IS_SLURM='0', TOGGLE_MODE='odexinit', TASK='cifar100',
        IMG_TYPE='CiFAIR', LOGDIR=str(tmp_path/'logs'),
        OUTPUT_SAVE_PATH=str(tmp_path/'checkpoints'),
        PRETRAIN_SAVE_PATH=str(tmp_path/'checkpoints'),
        FT_OUTPUT_SAVE_PATH=str(tmp_path/'checkpoints'),
        COMB_LIST='example\t1\t4 24\t24 24\t0 0',
        NONLINEAR_R_TABLE='coupler_monte_v2_tt_25_1_mc34_singleton.csv')
    for key in ('POST_FT_EVAL_CORNER_IDS', 'POST_FT_EVAL_N_TRIALS',
                'MC_COUPLER_NONLINEAR_VARIATION_SOURCE', 'EXPANDED_WEIGHT_DIR'):
        env.pop(key, None)
    invocation = overrides.pop('_invocation',
        'eval_one_combo_model example TIMMQAT5bNoneaNT0p0mulTIMMPCNetNoBatchNorm_test post_ft "${INF_ODE_BLOCK}"')
    env.update(overrides)
    script = f'''
source <(head -n {stop} "{launcher}")
trap - TERM INT
python() {{ printf 'EVAL_ARG:%s\\n' "$@"; }}
{invocation}
'''
    result = subprocess.run(['bash', '-c', script], cwd=ROOT, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return [line[len('EVAL_ARG:'):] for line in result.stdout.splitlines()
            if line.startswith('EVAL_ARG:')]


def test_legacy_two_corner_defaults_unchanged(tmp_path):
    args = resolve_eval(tmp_path)
    i = args.index('--corner_ids')
    assert args[i+1:i+3] == ['FS_V0_T0', 'FS_V2_T1']
    assert args[args.index('--n_trials')+1] == '5'
    assert args[args.index('--mc_coupler_nonlinear_variation_source')+1].endswith('_singleton.csv')
    assert args[args.index('--expanded_w_dir')+1] == 'expanded_weights'


def test_buffer_pooling_forwarded_to_ft_and_post_ft_not_pretraining(tmp_path):
    overrides = dict(MEASURED_POOLING_MODE='buffer', POOLING_BUFFER_SOURCE='my_buffer_bank')
    for invocation in (
            'finetune_one_combo_model example TIMMPCNetNoBatchNorm_test "${FT_ODE_BLOCK}"',
            'eval_one_combo_model example TIMMQAT5bNoneaNT0p0mulTIMMPCNetNoBatchNorm_test post_ft "${INF_ODE_BLOCK}"'):
        args = resolve_eval(tmp_path, _invocation=invocation, **overrides)
        assert args[args.index('--measured_pooling_mode')+1] == 'buffer'
        assert args[args.index('--pooling_buffer_source')+1] == 'my_buffer_bank'
    args = resolve_eval(tmp_path, _invocation='run_one_combo "${COMBS[0]}" "${TRAIN_ODE_BLOCK}"', **overrides)
    assert '--measured_pooling_mode' not in args


def test_buffer_pooling_mc45_forwarding_and_corner_resolution(monkeypatch):
    import sys
    from scripts import run_toggle_nonideality_ablation as driver
    from ode_inference import parse_args
    from data_utils import MC45CornerData
    from measured_pooling import buffer_pooling_options
    monkeypatch.setattr(sys, 'argv', ['driver', '--measured_pooling_mode', 'buffer',
        '--pooling_buffer_source', 'my_bank', '--activation_curve_sharing', 'per_spin'])
    args = driver.parse_args()
    catalog = MC45CornerData(ROOT/'hardware_data/mc_45_corners',
        relu_monte_carlo_source='1022_RELU_Voltage',
        coupler_nonlinear_variation_source='coupler_low_volt_cascode')
    for i, corner in enumerate(catalog.corners):
        command, _ = driver.build_corner_command(args, corner, i)
        monkeypatch.setattr(sys, 'argv', command[command.index('ode_inference.py'):])
        actual = parse_args()
        assert actual.measured_pooling_mode == 'buffer'
        assert actual.pooling_buffer_source == 'my_bank'
        assert buffer_pooling_options(actual, evaluation=True)['buffer_corner'] == corner['id']


def test_scheduler_exports_buffer_settings(monkeypatch):
    env = dict(os.environ, TC_DRY_RUN='true', TOGGLE_MODE='odexinit', TASK='cifar100',
        IMG_TYPE='CiFAIR', SEARCH_ARCH='two_stage_fixed', PCN_CHAN_0_LIST='9',
        PCN_NUM_LAYERS_LIST='7:7', TWO_STAGE_POOL_POSITION='before_expansion',
        NUM_COMB_PER_NUM_LAYER='1', MEASURED_POOLING_MODE='buffer',
        POOLING_BUFFER_SOURCE='my_bank')
    result = subprocess.run(['bash', '-c', 'source launch_scripts/slurm_search_config.sh'],
        cwd=ROOT, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout+result.stderr
    assert 'MEASURED_POOLING_MODE=buffer' in result.stdout
    assert 'POOLING_BUFFER_SOURCE=my_bank' in result.stdout


def test_toggle_scheduler_exports_custom_pretrain_epochs_without_submitting():
    env = dict(os.environ, TC_DRY_RUN='true', TOGGLE_MODE='odexinit',
               TASK='cifar100', IMG_TYPE='CiFAIR', SEARCH_ARCH='two_stage_fixed',
               PCN_CHAN_0_LIST='36', PCN_NUM_LAYERS_LIST='8:10',
               TWO_STAGE_POOL_POSITION='before_expansion', NUM_COMB_PER_NUM_LAYER='1',
               PRETRAIN_NUM_EPOCHS='60')
    result = subprocess.run(['bash', '-c', 'source launch_scripts/slurm_search_config.sh'],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for item in ('ODE_BLOCK=ToggleODEXInitFFFB', 'PRETRAIN_NUM_EPOCHS=60'):
        assert item in result.stdout, result.stdout


def test_legacy_ft_receives_only_legacy_toggle_arguments(tmp_path):
    args = resolve_eval(tmp_path, TOGGLE_MODE='odexinit',
        _invocation='finetune_one_combo_model example TIMMPCNetNoBatchNorm_test "${FT_ODE_BLOCK}"')
    assert args[args.index('--ode_wrapper')+1] == 'ToggleQATWrapper1State'
    assert args[args.index('--ode_block')+1] == 'ToggleODEXInitFFFB'


def test_pretrain_epochs_default_override_and_ft_independence(tmp_path, monkeypatch):
    monkeypatch.delenv('PRETRAIN_NUM_EPOCHS', raising=False)
    for epochs in ('300', '60'):
        settings = dict(_invocation='run_one_combo "${COMBS[0]}" "${TRAIN_ODE_BLOCK}"')
        if epochs == '60':
            settings['PRETRAIN_NUM_EPOCHS'] = epochs
        args = resolve_eval(tmp_path, **settings)
        assert args[args.index('--num_epochs')+1] == epochs
    args = resolve_eval(tmp_path, PRETRAIN_NUM_EPOCHS='60', FT_NUM_EPOCHS='20',
        _invocation='finetune_one_combo_model example TIMMPCNetNoBatchNorm_test "${FT_ODE_BLOCK}"')
    assert args[args.index('--num_epochs')+1] == '20'


def test_full_mc45_can_use_full_bank_after_singleton_ft(tmp_path):
    args = resolve_eval(tmp_path, POST_FT_EVAL_CORNER_IDS='all',
        POST_FT_EVAL_N_TRIALS='10',
        MC_COUPLER_NONLINEAR_VARIATION_SOURCE='coupler_monte_v2',
        EXPANDED_WEIGHT_DIR=str(tmp_path/'expanded'))
    assert '--corner_ids' not in args
    assert args[args.index('--n_trials')+1] == '10'
    assert args[args.index('--mc_coupler_nonlinear_variation_source')+1] == 'coupler_monte_v2'
    assert args[args.index('--expanded_w_dir')+1] == str(tmp_path/'expanded')
