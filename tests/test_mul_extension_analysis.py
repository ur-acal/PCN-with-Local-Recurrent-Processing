import itertools
import math
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baseline import analyze_mul_extension as analysis


class ExtensionAnalysisTests(unittest.TestCase):
    def fixture(self):
        pcn = {}
        wrn = {}
        for mode, dataset, size, level in itertools.product(analysis.MODES, analysis.DATASETS,
                                                          analysis.SIZES, analysis.LEVELS):
            for solver, score in [('adaptive', 80.), ('euler5', 81.)]:
                pcn[mode, dataset, size, solver, level] = (score,) * 10
        for family, dataset, size, level in itertools.product(('W0', 'W2', 'R4', 'R7', 'R14'),
                                                            analysis.DATASETS, analysis.SIZES, analysis.LEVELS):
            wrn[family, dataset, size, 'recal', level] = (70. if family != 'W0' else 82.,) * 10
        selections = {'cifar10': ('W2', 'R14', 'R7'), 'cifar100': ('R7', 'R14', 'R4')}
        labels = {f: f for f in ('W0', 'W2', 'R4', 'R7', 'R14')}
        return pcn, wrn, selections, labels

    def test_compare_keeps_bn_and_wrn_sets_separate(self):
        pcn, wrn, selected, labels = self.fixture()
        pcn['bn_recal', 'cifar10', '16_2', 'adaptive', .45] = (90.,) * 10
        rows = analysis.compare(pcn, wrn, selected, labels)
        self.assertEqual(len(rows), 1152)
        lookup = {(r['mode'], r['dataset'], r['architecture'], r['level'], r['wrn_set'], r['pcn_selection']): r
                  for r in rows}
        self.assertEqual(lookup['no_bn', 'cifar10', 'WRN_16_2', .45, 'top3', 'best']['pcn_accuracy'], 81.)
        self.assertEqual(lookup['bn_recal', 'cifar10', 'WRN_16_2', .45, 'top3', 'best']['pcn_accuracy'], 90.)
        self.assertEqual(lookup['no_bn', 'cifar10', 'WRN_16_2', .45, 'selected', 'best']['gap'], -1.)
        self.assertEqual(lookup['no_bn', 'cifar10', 'WRN_16_2', .45, 'top3', 'best']['gap'], 11.)

    def test_envelope_is_maximum_of_means_not_trials(self):
        pcn, wrn, selected, labels = self.fixture()
        pcn['no_bn', 'cifar10', '16_2', 'adaptive', .45] = (0., 100.) * 5
        pcn['no_bn', 'cifar10', '16_2', 'euler5', .45] = (60.,) * 10
        rows = analysis.compare(pcn, wrn, selected, labels)
        r = next(r for r in rows if (r['mode'], r['dataset'], r['architecture'], r['level'],
                                    r['wrn_set'], r['pcn_selection']) ==
                 ('no_bn', 'cifar10', 'WRN_16_2', .45, 'top3', 'best'))
        self.assertEqual(r['pcn_accuracy'], 60.)
        self.assertEqual(r['selected_solver'], 'euler5')

    def test_missing_duplicate_trial_inventory_is_rejected(self):
        rows = [dict(level=l, trial=t) for l, t in itertools.product(analysis.LEVELS, range(10))]
        analysis.require_inventory(rows, 'level', trial=True)
        for broken in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                analysis.require_inventory(broken, 'level', trial=True)

    def test_pickle_and_aggregate_validation(self):
        raw = {l: [50.] * 10 for l in analysis.LEVELS}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.pkl'
            for invalid in (False, True):
                if invalid:
                    raw[.45][0] = math.nan
                path.write_bytes(pickle.dumps({1.75: {'noise_acc_spec': {'Johnson': raw}}}))
                if invalid:
                    with self.assertRaises(ValueError):
                        analysis.read_pickle(path)
                else:
                    self.assertEqual(len(analysis.read_pickle(path)), 12)
        row = dict(num_trials='10', mean='50', std='0')
        analysis.check_aggregate(row, (50.,) * 10, 'mean', 'std')
        row['mean'] = '49'
        with self.assertRaises(ValueError):
            analysis.check_aggregate(row, (50.,) * 10, 'mean', 'std')

    def test_report_documents_frozen_selection_and_plot_paths(self):
        pcn, wrn, selected, labels = self.fixture()
        rows = analysis.compare(pcn, wrn, selected, labels)
        report = analysis.report(rows, selected, labels, ['plots/example.pdf'])
        self.assertIn('not selected using this extension', report)
        self.assertIn('plots/example.pdf', report)
        self.assertIn('oracle envelope, not one fixed PCN', report)
        self.assertIn('## Meaningful losses', report)

    def test_plot_policies_and_labels_without_best_curve(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        pcn, wrn, selected, labels = self.fixture()
        labels = {f: f + '_recal' for f in labels}
        for (family, dataset, size, policy, level), values in list(wrn.items()):
            wrn[family, dataset, size, 'frozen', level] = (20.,) * 10
        captured = []

        def save(fig, path, *args, **kwargs):
            curves = [line for line in fig.axes[0].lines if not line.get_label().startswith('_')]
            captured.append((str(path), curves))
            self.assertFalse(any('_best' in line.get_label() for line in curves))
            if '_frozen_bn/' in str(path):
                self.assertTrue(all(line.get_label().endswith('_frozen') for line in curves[2:]))
                self.assertTrue(all(list(line.get_ydata()) == [20.] * 12 for line in curves[2:]))
            else:
                self.assertTrue(all(line.get_label().endswith('_recal') for line in curves[2:]))
            if 'std_avgMain/' in str(path) or 'std_avgMain_frozen_bn/' in str(path):
                self.assertEqual([line.get_label().split('_')[0] for line in curves[2:]], ['W0', 'R7'])

        with tempfile.TemporaryDirectory() as tmp, patch.object(analysis, 'DATASETS', ('cifar10',)), \
                patch.object(analysis, 'SIZES', ('16_2',)), patch.object(Figure, 'savefig', save):
            plots = analysis.plot_all(Path(tmp), pcn, wrn, selected, labels)
        self.assertEqual(len(plots), 8)
        self.assertEqual(sum('_frozen_bn/' in path for path, _ in captured), 3)
        self.assertEqual(sum('/bn_recal_vs_' in path for path, _ in captured), 3)


if __name__ == '__main__':
    unittest.main()
