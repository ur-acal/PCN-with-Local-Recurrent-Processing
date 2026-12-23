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
        local worker=${!#}
        printf '%s %s\n' "${worker##*/}" "${SBATCH_DEPENDENCY:-none}" >> calls
        wc -l < calls
    }
}
sleep() { :; }
module swap slurm slurm/24.05.0.b1 && ( source ./launch_scripts/submit_parco_toggle.sh )
'''
    subprocess.run(['bash', '-c', shell], cwd=tmp_path, check=True, timeout=30,
                   env={'PATH': f'{tmp_path}:/usr/bin:/bin', 'HOME': str(tmp_path)})
    jobs = [line.split() for line in calls.read_text().splitlines()]
    assert Counter(worker for worker, _ in jobs) == {
        'run_kdcrd_then_ft.sbatch': 10, 'feedforward_pretrain_then_ft.sbatch': 10,
        'run_mc45_toggle_ablation.sh': 24, 'run_feedforward_mc45_ablation.sh': 24,
    }
    assert sum(parent == 'none' for _, parent in jobs) == 8
    for job_id, (_, parent) in enumerate(jobs, start=1):
        if parent != 'none':
            kind, parent_id = parent.split(':')
            assert kind == 'afterok' and 0 < int(parent_id) < job_id
