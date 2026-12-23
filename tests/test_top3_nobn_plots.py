import csv
import itertools
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baseline import plot_pcn_vs_top3_nobn_wrn as plots
from baseline.generate_robustness_reports import Results


class TopThreeNoBNTests(unittest.TestCase):
    def fixture(self):
        data = Results()
        for name, bn in [('a', False), ('b', False), ('c', False), ('local', False), ('normalized', True)]:
            data.register(name, name, bn=bn, policy='none' if not bn else 'recal')
        for d, s, t in itertools.product(plots.DATASETS, plots.SIZES, plots.TYPES):
            for level in plots.GRIDS[t]:
                for name, score in [('a', 70), ('b', 60), ('c', 50), ('local', 80), ('normalized', 99)]:
                    if name == 'local' and d == 'cifar10':
                        continue
                    data.put(name, d, 'WRN_' + s, t, level, score, None, 'fixture')
        return data

    def test_candidates_and_top_three_are_bn_free_and_dataset_local(self):
        data = self.fixture()
        self.assertEqual(plots.eligible(data, 'cifar10'), ['a', 'b', 'c'])
        self.assertEqual(plots.eligible(data, 'cifar100'), ['a', 'b', 'c', 'local'])
        self.assertEqual([i for _, i in plots.select_top3(data, 'cifar10', 'multiplicative')], ['a', 'b', 'c'])
        self.assertEqual([i for _, i in plots.select_top3(data, 'cifar100', 'multiplicative')], ['local', 'a', 'b'])
        self.assertTrue(all(not data.meta[i]['bn'] for _, i in plots.select_top3(data, 'cifar100', 'max_additive')))

    def test_rank_uses_severe_range_not_clean_or_endpoint_only(self):
        data = self.fixture()
        for s in plots.SIZES:
            data.values['cifar10', 'WRN_' + s, 'multiplicative', 0., 'c'] = (100., None, 'fixture')
            data.values['cifar10', 'WRN_' + s, 'multiplicative', .4, 'c'] = (90., None, 'fixture')
        ranked = plots.select_top3(data, 'cifar10', 'multiplicative')
        self.assertEqual([i for _, i in ranked], ['a', 'c', 'b'])
        self.assertAlmostEqual(ranked[1][0], (50 + 50 + 90) / 3)

    def test_raw_pcn_loading_and_comparison_inventory(self):
        data = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for d, s, t in itertools.product(plots.DATASETS, plots.SIZES, plots.TYPES):
                path = root / f'{d}_{s}_{t}.pkl'
                values = {l: [75.] * (1 if l == 0 else 10) for l in plots.GRIDS[t]}
                path.write_bytes(pickle.dumps({1.75: {'noise_acc_spec': {'Johnson': values}}}))
                rows.extend(dict(dataset=d, architecture='WRN_' + s, condition=t, level=l, variant='P0',
                                 avg_source=str(path), avg_accuracy=75, avg_std=0) for l in values)
            path = root / 'input.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            pcn, sources = plots.load_pcn(path)
            self.assertEqual(len(pcn), 160)
            self.assertEqual(len(sources), 17)
            selections = {(d, t): plots.select_top3(data, d, t) for d, t in itertools.product(plots.DATASETS, plots.TYPES)}
            result = plots.build_rows(data, pcn, selections)
            self.assertEqual(len(result), 160)
            self.assertEqual({r['gap'] for r in result if r['dataset'] == 'cifar10'}, {5.})
            self.assertEqual({r['gap'] for r in result if r['dataset'] == 'cifar100'}, {-5.})
            with path.open('a') as stream:
                stream.write(','.join(str(rows[0][k]) for k in rows[0]) + '\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                plots.load_pcn(path)

    def test_each_plot_has_one_pcn_and_three_bn_free_wrn_curves(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        data = self.fixture()
        selections = {(d, t): plots.select_top3(data, d, t) for d, t in itertools.product(plots.DATASETS, plots.TYPES)}
        pcn = {(d, 'WRN_' + s, t, l): dict(accuracy=75.)
               for d, s, t in itertools.product(plots.DATASETS, plots.SIZES, plots.TYPES) for l in plots.GRIDS[t]}
        checked = []

        def save(fig, path, *args, **kwargs):
            names = [line.get_label() for line in fig.axes[0].lines if not line.get_label().startswith('_')]
            self.assertEqual(len(names), 4)
            self.assertEqual(names[0], plots.PCN_LABEL)
            self.assertNotIn('normalized', names)
            checked.append(path)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plots, 'DATASETS', ('cifar10',)), \
                patch.object(plots, 'SIZES', ('16_2',)), patch.object(Figure, 'savefig', save):
            result = plots.plot_all(Path(tmp), data, pcn, selections)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(checked), 2)


if __name__ == '__main__':
    unittest.main()
