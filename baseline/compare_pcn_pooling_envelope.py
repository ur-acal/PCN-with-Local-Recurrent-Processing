"""Compare the per-point best MaxPool/AvgPool PCN with unchanged WRN controls.

Consumes recorded trial means only. Never selects individual noisy trials,
mixes BN modes, includes Euler, or changes historical reports or raw results.
"""
import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

from baseline.compare_pcn_pooling import (
    DATASETS, EVIDENCE, GRIDS, MODERATE, POLICIES, ROOT, SEVERE, SIZES,
    read_json, require, sha256, table,
)
from baseline.generate_robustness_reports import load


def load_wrn_snapshot(reference_csv):
    # Reuse the report generator's family/BN metadata and completeness policy,
    # but compare the exact published CSV values, not newly loaded values.
    data = load(SimpleNamespace(
        exclude_avgpool_wrn=False, datasets=DATASETS, sizes=SIZES,
        wide_csv=EVIDENCE / 'all_pcn_wrn_max_mul.csv',
        controls_source=[ROOT / 'logs/wrn_controls_analysis_minimal.tar.gz',
                         ROOT / 'logs/wrn_pool_controls_slurm'],
        baseline_paired_root=[ROOT / 'logs/wrn_baseline_unfused_missing_trials'],
        pcn_bn_root=[ROOT / 'logs/pcn_boundary_bn_mismatch_slurm'], extra_registry=None, extra_data=[]))
    values = {}
    with Path(reference_csv).open() as stream:
        for r in csv.DictReader(stream):
            key = r['dataset'], r['architecture'], r['mismatch_type'], float(r['level']), r['variant']
            require(key not in values, f'Duplicate reference cell: {key}')
            require(key[-1] in data.meta, f'Unknown reference identity: {key[-1]}')
            value = float(r['accuracy'])
            require(math.isfinite(value) and 0 <= value <= 100, f'Invalid reference accuracy: {key}')
            values[key] = (value, None, r['source'])
    data.values = values
    data.require_complete(list(SEVERE))
    return data


def build_comparisons(pool_rows, data):
    selections = {(d, t): data.top(t, dataset=d) for d, t in itertools.product(DATASETS, SEVERE)}
    require(all(len(top) == 3 for top in selections.values()), 'Missing complete WRN comparators')
    expected = {(d, 'WRN_' + s, t, level, variant)
                for d, s, t, variant in itertools.product(DATASETS, SIZES, SEVERE, POLICIES)
                for level in GRIDS[t]}
    seen, output = set(), []
    for r in pool_rows:
        d, a, t, level, variant = r['dataset'], r['architecture'], r['condition'], float(r['level']), r['variant']
        key = d, a, t, level, variant
        require(key in expected and key not in seen, f'Unexpected/duplicate pooling cell: {key}')
        seen.add(key)
        maximum, average = float(r['max_accuracy']), float(r['avg_accuracy'])
        require(all(math.isfinite(v) and 0 <= v <= 100 for v in (maximum, average)),
                f'Invalid pooling accuracy: {key}')
        require(abs(data.values[key][0] - maximum) <= .0050001, f'MaxPool reference changed: {key}')
        selected_pool = 'AvgPool' if average > maximum else 'MaxPool'
        pcn = max(maximum, average)
        top = [i for _, i in selections[d, t]]
        wrn, wrn_id = max((data.values[d, a, t, level, i][0], i) for i in top)
        oracle, oracle_id = max((data.values[d, a, t, level, i][0], i)
                                for i in data.ids(d, a, t, 'wrn'))
        output.append(dict(dataset=d, architecture=a, condition=t, level=level, variant=variant,
                           maxpool_accuracy=maximum, avgpool_accuracy=average,
                           pcn_accuracy=pcn, selected_pool=selected_pool,
                           wrn_accuracy=wrn, wrn_variant=wrn_id, wrn_label=data.label(wrn_id),
                           gap=pcn-wrn, oracle_accuracy=oracle, oracle_variant=oracle_id,
                           oracle_gap=pcn-oracle, max_source=r['max_source'], avg_source=r['avg_source']))
    require(seen == expected, 'Incomplete pooling comparison coverage')
    return sorted(output, key=lambda r: (r['dataset'], r['architecture'], r['condition'], r['level'], r['variant'])), selections


def statistics_row(rows, gap_key='gap'):
    gaps = [r[gap_key] for r in rows]
    require(bool(gaps), 'Empty comparison subset')
    return [len(gaps), sum(g > 0 for g in gaps), sum(g >= 1 for g in gaps),
            sum(abs(g) < 1 for g in gaps), sum(g <= -1 for g in gaps),
            f'{statistics.mean(gaps):+.2f}']


def build_report(rows, data, selections):
    lines = ['# PCN Pooling Envelope versus Fixed Top-Three WRNs', '',
             'The only comparison change is PCN accuracy: at each dataset, architecture, mismatch type '
             'and level, take the larger recorded mean accuracy of MaxPool and AvgPool. '
             'No-BN, frozen boundary-BN and recalibrated boundary-BN remain separate. '
             'Both PCN candidates use no-X ODEXInitFFFB, Dopri5, T=1.75 and tolerance 1e-4; Euler is excluded.', '',
             'WRN selection is unchanged: per dataset and mismatch type, rank complete recalibrated-BN '
             'variants by average accuracy across all four architectures and the three severe levels; '
             'hold the top three fixed, then take their best accuracy at each comparison point. '
             'Standard, AvgPool and MaxPool WRNs remain eligible.', '',
             'Moderate-to-severe: max-additive 0.04-0.10 and multiplicative 0.15-0.40. '
             'Severe: max-additive 0.08/0.09/0.10 and multiplicative 0.30/0.35/0.40. '
             'A nominal win is a positive gap. Under the one-point rule, abs(gap)<1 is a tie; '
             'gap>=1 is a win and gap<=-1 is a loss. Nominal wins and ties therefore overlap.', '',
             '## Main comparison', '']
    summary = []
    for variant, t in itertools.product(POLICIES, SEVERE):
        for scope in ('Moderate-to-severe', 'Severe'):
            subset = [r for r in rows if r['variant'] == variant and r['condition'] == t and
                      (r['level'] >= MODERATE[t] if scope == 'Moderate-to-severe' else r['level'] in SEVERE[t])]
            summary.append([POLICIES[variant], t, scope, *statistics_row(subset)])
    lines += [table(['PCN BN mode', 'Mismatch', 'Range', 'Points', 'Nominal wins', 'Wins >=1',
                     'Ties <1', 'Losses >=1', 'Mean PCN-WRN gap'], summary),
              '## Fixed WRN selections', '']
    lines.append(table(['Dataset', 'Mismatch', 'Rank 1', 'Rank 2', 'Rank 3'],
                       [[d, t, *[data.label(i) for _, i in selections[d, t]]]
                        for d, t in itertools.product(DATASETS, SEVERE)]))
    lines += ['## Severe comparison with unrestricted WRN oracle', '',
              'The oracle uses every complete eligible WRN evaluation variant, not just the fixed top three.', '']
    summary = []
    for variant in ('P0', 'PB-R'):
        subset = [r for r in rows if r['variant'] == variant and r['level'] in SEVERE[r['condition']]]
        summary.append([POLICIES[variant], *statistics_row(subset, 'oracle_gap')])
    lines += [table(['PCN BN mode', 'Points', 'Nominal wins', 'Wins >=1', 'Ties <1', 'Losses >=1', 'Mean gap'], summary),
              '## Effect of BN within PCN', '',
              'Each mode uses its own MaxPool/AvgPool envelope. These comparisons do not select across BN modes.', '']
    keyed = {(r['dataset'], r['architecture'], r['condition'], r['level'], r['variant']): r for r in rows}
    bn_summary, bn_losses = [], []
    for t in SEVERE:
        for comparator, name in [('P0', 'No BN'), ('PB-F', 'Frozen boundary BN')]:
            subset = []
            for r in rows:
                if r['variant'] != 'PB-R' or r['condition'] != t or r['level'] not in SEVERE[t]:
                    continue
                other = keyed[r['dataset'], r['architecture'], t, r['level'], comparator]
                gap = r['pcn_accuracy'] - other['pcn_accuracy']
                subset.append(dict(gap=gap))
                if comparator == 'P0' and gap <= -1:
                    bn_losses.append([r['dataset'], r['architecture'], t, r['level'],
                                      f"{other['pcn_accuracy']:.3f}", f"{r['pcn_accuracy']:.3f}", f'{gap:+.3f}'])
            bn_summary.append([t, 'Recalibrated BN versus ' + name, *statistics_row(subset)])
    lines += [table(['Mismatch', 'Comparison', 'Points', 'Nominal wins', 'Wins >=1', 'Ties <1', 'Losses >=1', 'Mean gap'], bn_summary)]
    if bn_losses:
        lines += ['Recalibrated-BN losses of at least one point versus no-BN PCN:', '',
                  table(['Dataset', 'Architecture', 'Mismatch', 'Level', 'No BN', 'Recal BN', 'Recal-NoBN'], bn_losses)]
    lines += ['## Zero-mismatch accuracy', '',
              'At zero, use the same per-point pooling maximum. This is a family envelope, not one fixed '
              'checkpoint across noise levels. Compare no-BN/frozen-BN PCNs with the original unfused '
              'frozen-BN WRN, and recalibrated-BN PCN with the original recalibrated-BN WRN.', '']
    clean = []
    for variant, reference in [('P0', 'W0-F'), ('PB-F', 'W0-F'), ('PB-R', 'W0-R')]:
        subset = [r for r in rows if r['variant'] == variant and r['condition'] == 'max_additive' and r['level'] == 0]
        pcn = [r['pcn_accuracy'] for r in subset]
        wrn = [data.values[r['dataset'], r['architecture'], 'max_additive', 0., reference][0] for r in subset]
        clean.append([POLICIES[variant], data.label(reference), f'{statistics.mean(pcn):.3f}',
                      f'{statistics.mean(wrn):.3f}', f'{statistics.mean(a-b for a,b in zip(pcn,wrn)):+.3f}'])
    lines += [table(['PCN BN mode', 'Baseline WRN', 'Mean PCN clean', 'Mean WRN clean', 'Mean gap'], clean),
              '## Interpretation and audit', '',
              'The tables assess the existing robustness argument under the agreed envelope rule. '
              'The broad PCN-versus-WRN result and the separate BN-within-PCN observation must be checked '
              'independently: an advantage over WRN does not imply that adding BN always improves PCN.', '',
              'Both family envelopes are retrospective and can switch configurations across levels. '
              'This does not establish that one fixed PCN wins every point. PCN accuracy is the maximum '
              'of the two trial means, never the mean of per-trial maxima. Ten mismatch draws are not ten '
              'training replications. No uncertainty band is constructed for the selection envelope.', '',
              '[All 480 per-level comparisons](pcn_pooling_envelope_vs_top3_wrn.csv); '
              '[selection and source manifest](pcn_pooling_envelope_manifest.json); '
              '[individual pooling comparison](pcn_avgpool_vs_maxpool_dopri5.md). '
              'Reproduce with `python -m baseline.compare_pcn_pooling_envelope`. '
              'Historical values, plots, handoff prose and Claim 1/2 files are not overwritten.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pooling-csv', type=Path, default=EVIDENCE / 'pcn_avgpool_vs_maxpool_dopri5.csv')
    parser.add_argument('--reference-csv', type=Path, default=EVIDENCE / 'robustness_report_values.csv')
    parser.add_argument('--reference-manifest', type=Path, default=EVIDENCE / 'robustness_report_manifest.json')
    parser.add_argument('--output-dir', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    data = load_wrn_snapshot(args.reference_csv)
    with args.pooling_csv.open() as stream:
        rows, selections = build_comparisons(list(csv.DictReader(stream)), data)
    previous = read_json(args.reference_manifest)['pcn-md']
    require(previous['options']['wrn_ranking'] == 'dataset-severe-mean', 'Published WRN selection rule differs')
    for (d, t), ranked in selections.items():
        require([i for _, i in ranked] == [i for _, i in previous['wrn_top3'][d + '/' + t]],
                f'WRN selections changed: {d}/{t}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'pcn_pooling_envelope_vs_top3_wrn.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(selection='max of MaxPool/AvgPool means, independently within each PCN BN mode',
                    wrn_selection_unchanged=True, wrn_top3={d + '/' + t: ranked for (d,t),ranked in selections.items()},
                    sources={str(p): sha256(p) for p in (args.pooling_csv, args.reference_csv, args.reference_manifest)},
                    eligible_wrns=sorted(i for i in data.meta if data.meta[i]['family'] == 'wrn' and data.eligible(i)))
    (args.output_dir / 'pcn_pooling_envelope_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output_dir / 'pcn_pooling_envelope_vs_top3_wrn.md').write_text(build_report(rows, data, selections))
    print(f'{len(rows)} per-level comparisons; published WRN selections unchanged. Output: {args.output_dir}')


if __name__ == '__main__':
    main()
