"""Exercise the real PCN evaluation function without launching inference."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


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
