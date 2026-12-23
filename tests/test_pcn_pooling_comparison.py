import pickle
from pathlib import Path
import tempfile
import unittest

import torch

from baseline import compare_pcn_pooling as comparison


class PoolingComparisonTests(unittest.TestCase):
    def test_nested_checkpoint_pooling_and_hash_are_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'best.pth'
            torch.save(dict(net_type='PCNetNoBatchNorm', epoch=300, acc=.9,
                            init_args=dict(model_args=dict(avg_pooling=True), kwargs=dict(bias=False)),
                            net=dict(weight=torch.ones(2))), path)
            state = comparison.load_checkpoint(path, 'PCNetNoBatchNorm', True, comparison.sha256(path))
            self.assertTrue(comparison.checkpoint_args(state)['avg_pooling'])
            self.assertFalse(comparison.checkpoint_args(state)['bias'])
            with self.assertRaisesRegex(ValueError, 'Wrong pooling'):
                comparison.load_checkpoint(path, 'PCNetNoBatchNorm', False)
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                comparison.load_checkpoint(path, 'PCNetNoBatchNorm', True, 'wrong')

    def test_grid_trial_counts_and_finite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.pkl'
            raw = {level: [90.] * (1 if level == 0 else 10)
                   for level in comparison.GRIDS['max_additive']}

            def save():
                path.write_bytes(pickle.dumps({1.75: {'noise_acc_spec': {'Johnson': raw}}}))

            save()
            self.assertEqual(len(comparison.trials(path, 'max_additive')), 11)
            raw[.1] = [90.]
            save()
            with self.assertRaisesRegex(ValueError, 'trial count'):
                comparison.trials(path, 'max_additive')
            raw[.1] = [float('nan')] * 10
            save()
            with self.assertRaisesRegex(ValueError, 'Invalid accuracy'):
                comparison.trials(path, 'max_additive')

    def test_accuracy_drop_uses_each_models_own_clean_reference(self):
        clean = ('cifar10', 'WRN_16_2', 'max_additive', 0., 'P0')
        noisy = ('cifar10', 'WRN_16_2', 'max_additive', .1, 'P0')

        def value(mean):
            return dict(mean=mean, std=0., trials=10, source='test')

        old = {clean: value(90.), noisy: value(60.)}
        new = {clean: value(92.), noisy: value(65.)}
        rows = comparison.comparison_rows(old, new)
        self.assertEqual(rows[1]['avg_minus_max'], 5.)
        self.assertEqual(rows[1]['drop_improvement'], 3.)
        self.assertEqual(rows[1]['max_accuracy_drop'], 30.)
        self.assertEqual(rows[1]['avg_accuracy_drop'], 27.)

    def test_one_point_boundary_is_not_a_tie(self):
        rows = [dict(avg_minus_max=g) for g in (1., -1., .5, -.5, 0.)]
        self.assertEqual(comparison.counts(rows), (2, 1, 3, 1))


if __name__ == '__main__':
    unittest.main()
