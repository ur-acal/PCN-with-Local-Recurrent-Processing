import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'launch_scripts/slurm_eval_mul_extended.sh'


class MultiplicativeExtensionLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'data').mkdir()
        self.env = {**os.environ, 'REPO_ROOT': str(self.root), 'DATA_DIR': str(self.root / 'data'),
                    'RUN_TAG': 'test_extension'}
        for dataset in ('cifar10', 'cifar100'):
            for size in ('16_2', '16_4', '28_2', '28_4'):
                for method, steps, suffix in [('dopri5', 15, 'dopri5'), ('euler', 5, 'euler5')]:
                    path = (self.root / 'logs/pcn_pipeline' / ('avgpool_20261021_173827_' + suffix) /
                            'PCNetNoBatchNorm' / dataset / size /
                            f'ODEXInitFFFB_{method}_n{steps}_t1.75_avgtrue_reusetrue/checkpoints/model' /
                            f'TIMMPCNetNoBatchNorm_{dataset}_{size}_{method}_best_ckpt.pth')
                    self.touch(path)
                for family in ('baselines', 'baselines_wd1e3_finaldrop025'):
                    name = f'wrn_{size}_cifar'
                    self.touch(self.root / 'checkpoint' / family / dataset / 'custom_noresize' / name /
                               f'custom_noresize_{dataset}_{name}_best_ckpt.pth')
                for row in ([7, 14] if dataset == 'cifar10' else [4, 7, 14]):
                    name = f'wrn_{size}_cifar_control_r{row}'
                    campaign = 'wrn_pool_controls_slurm' if row == 14 else 'wrn_controls_slurm'
                    self.touch(self.root / 'logs' / campaign / f'row{row}' / dataset / size /
                               f'custom_noresize_{dataset}_{name}_best_ckpt.pth')
        bin_dir = self.root / 'bin'
        bin_dir.mkdir()
        fake = bin_dir / 'sbatch'
        fake.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from pathlib import Path
if sys.argv[1:] == ['--version']:
    print('slurm fake-submit-only')
else:
    path = Path(os.environ['REPO_ROOT']) / 'sbatch.jsonl'
    keys = ['EVAL_MODEL','EVAL_CHECKPOINT','EVAL_OUTPUT','MUL_LEVELS','NOISY_TRIALS',
            'METHOD','N_STEPS','MODEL_INDEX','PC_CONV','BN_EVAL_MODE','OUTPUT_ROOT']
    record = {'args':sys.argv[1:], 'env':{k:os.environ.get(k) for k in keys}}
    with path.open('a') as stream: stream.write(json.dumps(record)+'\\n')
    print(1000 + len(path.read_text().splitlines()))
''')
        fake.chmod(0o755)
        self.env['PATH'] = str(bin_dir) + os.pathsep + os.environ['PATH']

    def touch(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fake checkpoint; no model execution')

    def invoke(self, action):
        return subprocess.run(['bash', '-c', 'source "$1" "$2"; rc=$?; echo CALLER_ALIVE; exit "$rc"',
                               'test', str(SCRIPT), action], env=self.env, text=True, capture_output=True)

    def test_inventory_is_exact_deduplicated_selection(self):
        result = self.invoke('check')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = [r.split('\t') for r in (self.root / 'logs/test_extension/checkpoints.tsv').read_text().splitlines()]
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({tuple(r[:3]) for r in rows}), 48)
        self.assertEqual(sum(r[0].startswith('pcn-') for r in rows), 16)
        self.assertEqual(sum(r[0] == 'R4' for r in rows), 4)
        self.assertTrue(all(r[1] == 'cifar100' for r in rows if r[0] == 'R4'))
        self.assertEqual(sum(r[0] == 'W2' for r in rows), 4)
        self.assertTrue(all(r[1] == 'cifar10' for r in rows if r[0] == 'W2'))
        self.assertFalse((self.root / 'sbatch.jsonl').exists())

    def test_missing_checkpoint_does_not_submit_or_exit_sourcing_shell(self):
        next((self.root / 'checkpoint/baselines').rglob('*best_ckpt.pth')).unlink()
        result = self.invoke('submit')
        self.assertEqual(result.returncode, 3)
        self.assertIn('CALLER_ALIVE', result.stdout)
        self.assertFalse((self.root / 'sbatch.jsonl').exists())

    def test_dry_run_and_custom_levels_submit_nothing(self):
        self.env['MUL_LEVELS'] = '0.4,0.6,0.8,1.0'
        result = self.invoke('dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count('WOULD SUBMIT '), 48)
        self.assertIn('levels=0.4,0.6,0.8,1.0', result.stdout)
        self.assertFalse((self.root / 'sbatch.jsonl').exists())

    def test_submission_forwards_solver_grid_identity_and_rejects_duplicates(self):
        result = self.invoke('submit')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        submitted = [json.loads(r) for r in (self.root / 'sbatch.jsonl').read_text().splitlines()]
        self.assertEqual(len(submitted), 48)
        pcn = [r for r in submitted if r['args'][-1].endswith('run_rgb_ode_mismatch_eval.sh')]
        self.assertEqual(len(pcn), 16)
        for record in pcn:
            env = record['env']
            expected = ('euler', '5') if '_euler' in env['EVAL_MODEL'] else ('dopri5', '15')
            self.assertEqual((env['METHOD'], env['N_STEPS']), expected)
            self.assertEqual(env['PC_CONV'], 'PCConvNoisy')
            self.assertEqual(env['BN_EVAL_MODE'], 'legacy')
        self.assertTrue(all(r['env']['MUL_LEVELS'].endswith('1.00') for r in submitted))
        self.assertTrue(all('logs/slurm_jobs/slurm_%j.out' in ' '.join(r['args']) for r in submitted))
        second = self.invoke('submit')
        self.assertEqual(second.returncode, 3)
        self.assertEqual(len((self.root / 'sbatch.jsonl').read_text().splitlines()), 48)


if __name__ == '__main__':
    unittest.main()
