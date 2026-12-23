import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class TwoStateSubmissionTests(unittest.TestCase):
    def test_login_shell_submits_eight_matched_train_eval_pairs(self):
        scripts = Path(__file__).resolve().parents[1] / 'launch_scripts'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'launch_scripts').mkdir()
            for name in ('submit_fp_s2_mismatch.sh', 'launch_pcn_pipeline.sh', 'run_pcn_pipeline.sh'):
                shutil.copy(scripts / name, root / 'launch_scripts' / name)
            (root / 'calls').touch()
            fallback = root / 'sbatch'
            fallback.write_text('#!/bin/sh\nexit 99\n')
            fallback.chmod(0o755)
            # Only the login shell and its subshells can see this sbatch function.
            shell = r'''
module() {
  [[ "$*" == "swap slurm slurm/24.05.0.b1" ]] || return 1
  sbatch() {
    local count
    count=$(wc -l < calls)
    printf '%s|%s|%s|%s|%s|%s\n' "$STAGE" "$DATASET_NAME" "$ARCHITECTURE" \
      "$PIPELINE_JOB_DIR" "$ODE_BLOCK/$OFFSET_EPS/$AVG_POOLING/$METHOD/$T_END/$WARMUP_EPOCH" "$*" >> calls
    printf '%s;bluehive\n' "$((1000 + count))"
  }
}
module swap slurm slurm/24.05.0.b1 && ( source ./launch_scripts/submit_fp_s2_mismatch.sh )
'''
            env = {'PATH': f'{root}:/usr/bin:/bin', 'HOME': directory, 'RUN_ID': 'test',
                   'SBATCH_DEPENDENCY': 'afterok:999', 'SBATCH_TIMELIMIT': '01:00:00'}

            def launch():
                return subprocess.run(['bash', '-c', shell], cwd=root, env=env, text=True,
                                      capture_output=True, timeout=15)

            result = launch()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            log = (root / 'logs/scheduler_slurm/fp_s2_mismatch_test/submit.log').read_text()
            manifest = (root / 'logs/pcn_pipeline/fp_s2_mismatch_test/submissions.tsv').read_text().splitlines()
            rows = (root / 'calls').read_text().splitlines()
            self.assertEqual(len(rows), 16)
            self.assertEqual(len(manifest), 16)
            parents, evaluated = {}, set()
            for jid, (row, record) in enumerate(zip(rows, manifest), start=1000):
                stage, dataset, size, job_dir, recipe, flags = row.split('|')
                args = flags.split()
                self.assertEqual(recipe, 'S2NoisyIYAsXZAs0/0/true/dopri5/1.75/20')
                self.assertEqual(record.split('\t'), [f'{jid};bluehive', 'PCNetNoBatchNorm',
                                                     dataset, size.removeprefix('WRN_'), job_dir])
                self.assertIn('--parsable', args)
                self.assertIn(f'--output={root}/logs/slurm_jobs/slurm_%j.out', args)
                self.assertEqual(args[-1], str(root / 'launch_scripts/run_pcn_pipeline.sh'))
                name = next(arg.removeprefix('--job-name=') for arg in args if arg.startswith('--job-name='))
                self.assertIn(f'{name}: {jid}', log.splitlines())
                deps = [arg for arg in args if arg.startswith('--dependency=')]
                if stage == 'train':
                    self.assertEqual(deps, [])
                    self.assertIn('--time=10-00:00:00', args)
                    parents[dataset, size] = (jid, job_dir)
                else:
                    self.assertEqual(stage, 'test')
                    parent_id, parent_dir = parents[dataset, size]
                    self.assertEqual(deps, [f'--dependency=afterok:{parent_id}'])
                    self.assertEqual(job_dir, parent_dir)
                    self.assertIn('--time=24:00:00', args)
                    evaluated.add((dataset, size))
            self.assertEqual(evaluated, {(dataset, f'WRN_{size}') for dataset in ('cifar10', 'cifar100')
                                         for size in ('16_2', '16_4', '28_2', '28_4')})
            self.assertNotEqual(launch().returncode, 0)
            self.assertEqual((root / 'calls').read_text().splitlines(), rows)
