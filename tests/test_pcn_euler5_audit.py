import itertools
import unittest

from baseline import audit_pcn_euler5_avgpool as audit
from baseline.generate_robustness_reports import Results


class EulerAuditTests(unittest.TestCase):
    def fixture(self):
        reference = Results()
        for name in ('A', 'B', 'C', 'W0-R'):
            reference.register(name, name, base=name, policy='recal')
        reference.register('W0-F', 'baseline', base='W0', policy='frozen')
        for name in audit.POLICIES:
            reference.register(name, name, family='pcn')
        values = {}
        for dataset, size, mismatch in itertools.product(audit.DATASETS, audit.SIZES, audit.SEVERE):
            arch = 'WRN_' + size
            for level in audit.GRIDS[mismatch]:
                for name, score in [('A', 70), ('B', 65), ('C', 60), ('W0-R', 50), ('W0-F', 50)]:
                    reference.put(name, dataset, arch, mismatch, level, score, None, 'fixture')
                for name, score in [('P0', 69.5), ('PB-F', 60), ('PB-R', 90)]:
                    reference.put(name, dataset, arch, mismatch, level, 80, None, 'fixture')
                    values[dataset, arch, mismatch, level, name] = dict(
                        mean=score, std=1., trials=10, source='fixture')
        reference.require_complete(list(audit.SEVERE))
        return values, reference

    def test_direct_substitution_not_pooling_envelope(self):
        values, reference = self.fixture()
        rows, _ = audit.build_comparisons(values, reference)
        self.assertEqual(len(rows), 480)
        primary = audit.select(rows, 'P0', 'multiplicative')
        self.assertEqual(len(primary), 48)
        self.assertTrue(all(r['euler_accuracy'] == 69.5 and r['old_accuracy'] == 80 for r in primary))
        self.assertTrue(all(r['gap'] == -.5 for r in primary))
        self.assertIn('0 losses >=1 point; 48 ties', audit.result_text(primary))

    def test_missing_result_is_rejected(self):
        values, reference = self.fixture()
        del values[next(iter(values))]
        with self.assertRaisesRegex(ValueError, 'Missing Euler result'):
            audit.build_comparisons(values, reference)

    def test_bn_modes_and_report_assessments(self):
        values, reference = self.fixture()
        key = ('cifar100', 'WRN_16_2', 'multiplicative', .4, 'P0')
        values[key]['mean'] = 67.
        rows, selections = audit.build_comparisons(values, reference)
        self.assertIn('1 losses >=1 point', audit.result_text(audit.select(rows, 'P0', 'multiplicative')))
        bn = audit.bn_comparison(rows, 'PB-F', 'max_additive')
        self.assertEqual(len(bn), 24)
        self.assertTrue(all(r['gap'] == 30 and r['old_gap'] == 0 for r in bn))
        report = audit.build_report(rows, reference, selections)
        self.assertIn('Must qualify', report)
        self.assertIn('Clean accuracy versus baseline WRN', report)
        self.assertIn('No matching Euler/AvgPool With-X models', report)


if __name__ == '__main__':
    unittest.main()
