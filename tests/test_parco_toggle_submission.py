"""Exercise the sourced BlueHive launch without a Slurm connection."""
from collections import Counter
from pathlib import Path
import shutil
import subprocess


def test_campaign_uses_the_module_configured_shell(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / 'launch_scripts', tmp_path / 'launch_scripts')
    bank = tmp_path / 'hardware_data/mc_45_corners'
    bank.mkdir(parents=True)
    (bank / 'coupler_low_volt_cascode_tt_representative_singleton.csv').write_text('fixture')
    teachers = tmp_path / 'checkpoint'
    teachers.mkdir()
    for task in ('cifar10', 'cifar100'):
        for suffix in ('CiFAIR_OldNoTimm_MatchDistill', 'rgb_OldNoTimm_MatchDistill_NoNorm'):
            (teachers / f'efficientnet_v2_l_{task}_{suffix}.pth').write_text('fixture')

    # A fresh Bash process would reach this stub and lose the shell-local sbatch.
    fallback = tmp_path / 'sbatch'
    fallback.write_text('#!/bin/sh\nexit 99\n')
    fallback.chmod(0o755)
    calls = tmp_path / 'calls'
    calls.touch()
    shell = r'''
module() {
    [[ $* == 'swap slurm slurm/24.05.0.b1' ]] || return 1
    sbatch() {
        local worker=${!#} dependency=none arg
        for arg in "$@"; do
            case "$arg" in --dependency=*) dependency=${arg#--dependency=} ;; esac
        done
        printf '%s %s %s %s\n' "${worker##*/}" "$EXP_PREFIX" "$dependency" "$SBATCH_TIMELIMIT" >> calls
        wc -l < calls
    }
}
sleep() { :; }
module swap slurm slurm/24.05.0.b1 && ( source ./launch_scripts/submit_parco_toggle.sh )
'''
    subprocess.run(['bash', '-c', shell], cwd=tmp_path, check=True, timeout=30,
                   env={'PATH': f'{tmp_path}:/usr/bin:/bin', 'HOME': str(tmp_path)})
    jobs = [line.split() for line in calls.read_text().splitlines()]
    workers = Counter(job[0] for job in jobs)
    assert workers == {
        'run_kdcrd_then_ft.sbatch': 10, 'feedforward_pretrain_then_ft.sbatch': 10,
        'run_mc45_toggle_ablation.sh': 24, 'run_feedforward_mc45_ablation.sh': 24,
    }
    for worker in workers:
        directives = (tmp_path / 'launch_scripts' / worker).read_text().splitlines()
        assert any(line.startswith('#SBATCH -o ') and
                   line.endswith('/logs/slurm_jobs/slurm_%j.out') for line in directives)

    training_ids = {}
    shard_counts = Counter()
    for job_id, (worker, experiment, dependency, time_limit) in enumerate(jobs, start=1):
        if worker.endswith('.sbatch'):
            assert time_limit == '10-00:00:00'
            group, stage = experiment.rsplit('_', 1)
            expected = 'none' if stage == 'pt' else f"afterok:{training_ids[group + '_pt']}"
            assert dependency == expected
            assert experiment not in training_ids
            training_ids[experiment] = job_id
        else:
            assert time_limit == ('24:00:00' if '_rgb_' in experiment else '12:00:00')
            assert dependency == f'afterok:{training_ids[experiment]}'
            shard_counts[experiment] += 1
    branches = {name for name in training_ids if not name.endswith('_pt')}
    assert len(training_ids) == 20 and len(branches) == 12
    assert shard_counts == {branch: 4 for branch in branches}
