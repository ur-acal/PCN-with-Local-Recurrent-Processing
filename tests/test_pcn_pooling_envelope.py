import itertools
import unittest

from baseline import compare_pcn_pooling_envelope as envelope
from baseline.generate_robustness_reports import Results


class PoolingEnvelopeTests(unittest.TestCase):
    def fixture(self):
        data = Results()
        for variant in ('wrn1', 'wrn2', 'wrn3', 'W0-R'):
            data.register(variant, variant, base=variant, policy='recal')
        data.register('W0-F', 'baseline', base='W0', policy='frozen')
        for variant in envelope.POLICIES:
            data.register(variant, variant, family='pcn')
        rows = []
        for d, s, t in itertools.product(envelope.DATASETS, envelope.SIZES, envelope.SEVERE):
            arch = 'WRN_' + s
            for level in envelope.GRIDS[t]:
                for variant, score in [('wrn1', 70), ('wrn2', 65), ('wrn3', 60), ('W0-R', 50), ('W0-F', 50)]:
                    # A locally better WRN must still be selected per point.
                    if variant == 'wrn2' and level == .01:
                        score = 85
                    data.put(variant, d, arch, t, level, score, None, 'fixture')
                for variant, maximum, average in [('P0', 80, 90), ('PB-F', 85, 81), ('PB-R', 82, 88)]:
                    data.put(variant, d, arch, t, level, maximum, None, 'fixture')
                    rows.append(dict(dataset=d, architecture=arch, condition=t, level=level,
                                     variant=variant, max_accuracy=maximum, avg_accuracy=average,
                                     max_source='max fixture', avg_source='avg fixture'))
        data.require_complete(list(envelope.SEVERE))
        return rows, data

    def test_pointwise_maximum_never_mixes_bn_modes_or_changes_wrn_selection(self):
        rows, data = self.fixture()
        before = {(d, t): data.top(t, dataset=d)
                  for d, t in itertools.product(envelope.DATASETS, envelope.SEVERE)}
        result, selections = envelope.build_comparisons(rows, data)
        self.assertEqual(len(result), 480)
        self.assertEqual(selections, before)
        expected = {'P0': (90, 'AvgPool'), 'PB-F': (85, 'MaxPool'), 'PB-R': (88, 'AvgPool')}
        for row in result:
            self.assertEqual((row['pcn_accuracy'], row['selected_pool']), expected[row['variant']])
            self.assertEqual(row['wrn_accuracy'], 85 if row['level'] == .01 else 70)
        self.assertEqual(data.values['cifar10', 'WRN_16_2', 'max_additive', .1, 'P0'][0], 80)

    def test_incomplete_duplicate_and_nonfinite_input_are_rejected(self):
        rows, data = self.fixture()
        for invalid in (rows[:-1], rows + [rows[0]], [{**rows[0], 'avg_accuracy': float('nan')}, *rows[1:]]):
            with self.assertRaises(ValueError):
                envelope.build_comparisons(invalid, data)

    def test_report_and_one_point_counts(self):
        rows, data = self.fixture()
        result, selections = envelope.build_comparisons(rows, data)
        report = envelope.build_report(result, data, selections)
        self.assertIn('No-BN, frozen boundary-BN and recalibrated boundary-BN remain separate', report)
        self.assertIn('maximum of the two trial means', report)
        self.assertIn('Zero-mismatch accuracy', report)
        stats = envelope.statistics_row([dict(gap=g) for g in (1., -1., .5, -.5, 0.)])
        self.assertEqual(stats[:5], [5, 2, 1, 3, 1])


if __name__ == '__main__':
    unittest.main()
