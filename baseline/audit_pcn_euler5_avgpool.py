"""Audit the concise robustness argument after substituting Euler-5 AvgPool PCNs.

Uses recorded evaluations only; no pooling/solver envelope and no changes to the
primary MaxPool/Dopri5 benchmark, handoff, plots, or Claim 1/2 observations.
"""
import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

from baseline.compare_pcn_pooling import (
    DATASETS, EVIDENCE, GRIDS, MODERATE, POLICIES, ROOT, SEVERE, SIZES,
    read_json, require, sha256, table, validate_campaign,
)
from baseline.compare_pcn_pooling_envelope import load_wrn_snapshot, statistics_row


def build_comparisons(values, reference):
    selections = {(d, t): reference.top(t, dataset=d) for d, t in itertools.product(DATASETS, SEVERE)}
    require(all(len(top) == 3 for top in selections.values()), 'Missing WRN comparators')
    rows = []
    for d, size, t, variant in itertools.product(DATASETS, SIZES, SEVERE, POLICIES):
        arch = 'WRN_' + size
        for level in sorted(GRIDS[t]):
            key = d, arch, t, level, variant
            require(key in values, f'Missing Euler result: {key}')
            result = values[key]
            top = [i for _, i in selections[d, t]]
            wrn, wrn_id = max((reference.values[d, arch, t, level, i][0], i) for i in top)
            oracle, oracle_id = max((reference.values[d, arch, t, level, i][0], i)
                                    for i in reference.ids(d, arch, t, 'wrn'))
            old = reference.values[key][0]
            rows.append(dict(dataset=d, architecture=arch, condition=t, level=level, variant=variant,
                             old_accuracy=old, euler_accuracy=result['mean'], euler_std=result['std'],
                             euler_trials=result['trials'], wrn_accuracy=wrn, wrn_variant=wrn_id,
                             wrn_label=reference.label(wrn_id), old_gap=old-wrn, gap=result['mean']-wrn,
                             oracle_accuracy=oracle, oracle_variant=oracle_id, old_oracle_gap=old-oracle,
                             oracle_gap=result['mean']-oracle, source=result['source']))
    return rows, selections


def select(rows, variant, condition=None, severe=False):
    return [r for r in rows if r['variant'] == variant and (condition is None or r['condition'] == condition)
            and (r['level'] in SEVERE[r['condition']] if severe else r['level'] >= MODERATE[r['condition']])]


def bn_comparison(rows, comparator, condition):
    keyed = {(r['dataset'], r['architecture'], r['condition'], r['level'], r['variant']): r for r in rows}
    result = []
    for row in select(rows, 'PB-R', condition, severe=True):
        other = keyed[row['dataset'], row['architecture'], condition, row['level'], comparator]
        result.append(dict(dataset=row['dataset'], architecture=row['architecture'], condition=condition,
                           level=row['level'], comparator=comparator, old_gap=row['old_accuracy']-other['old_accuracy'],
                           gap=row['euler_accuracy']-other['euler_accuracy']))
    return result


def result_text(rows, key='gap'):
    n, wins, _, ties, losses, _ = statistics_row(rows, key)
    return f'{wins}/{n} nominal wins; {losses} losses >=1 point; {ties} ties'


def build_report(rows, reference, selections):
    primary = select(rows, 'P0', 'multiplicative')
    boundary = select(rows, 'PB-R')
    bn_add = bn_comparison(rows, 'P0', 'max_additive')
    bn_mul = bn_comparison(rows, 'P0', 'multiplicative')
    recal = [r for t in SEVERE for r in bn_comparison(rows, 'PB-F', t)]
    oracle = select(rows, 'PB-R', severe=True)
    audit = [
        ['No-BN PCN wins or ties every moderate-to-severe multiplicative comparison',
         result_text(primary, 'old_gap'), result_text(primary),
         'Must qualify' if any(r['gap'] <= -1 for r in primary) else 'Holds; update counts'],
        ['Recalibrated-BN PCN wins or ties every moderate-to-severe comparison against selected WRNs',
         result_text(boundary, 'old_gap'), result_text(boundary),
         'Must qualify' if any(r['gap'] <= -1 for r in boundary) else 'Holds; update nominal win count'],
        ['BN recalibration improves PCN robustness over frozen BN at severe levels',
         result_text(recal, 'old_gap'), result_text(recal),
         'Holds at all severe points' if all(r['gap'] > 0 for r in recal) else 'Inspect exceptions'],
        ['Boundary-BN PCN wins every severe max-additive comparison against no-BN PCN',
         result_text(bn_add, 'old_gap'), result_text(bn_add),
         'Must qualify' if any(r['gap'] <= 0 for r in bn_add) else 'Holds'],
        ['Boundary-BN PCN wins or ties every severe multiplicative comparison against no-BN PCN',
         result_text(bn_mul, 'old_gap'), result_text(bn_mul),
         'Must qualify' if any(r['gap'] <= -1 for r in bn_mul) else 'Holds; update counts'],
        ['Recalibrated-BN PCN wins every severe comparison against the unrestricted WRN oracle',
         result_text(oracle, 'old_oracle_gap'), result_text(oracle, 'oracle_gap'),
         'Holds; update margins' if all(r['oracle_gap'] > 0 for r in oracle) else 'Must qualify'],
        ['With-X versus no-X side note', 'Historical MaxPool/Dopri5 comparison',
         'No matching Euler/AvgPool With-X models in this campaign', 'Not transferable; retain historical scope'],
        ['WRN family selection, WRN BN-free controls and WRN BN recalibration evidence',
         'Existing WRN evaluations', 'Identical WRN values and selections', 'Unchanged'],
    ]
    lines = ['# Five-Step Euler AvgPool PCN: Concise-Argument Audit', '',
             'Counterfactual substitution only: use each trained Euler-5/AvgPool PCN directly, '
             'not a best-of-pooling or best-of-solver envelope. No-BN, frozen boundary-BN and '
             'recalibrated boundary-BN remain separate. The primary MaxPool/Dopri5 study is unchanged.', '',
             'The PCNs retain no-X ODEXInitFFFB, T=1.75, LR .01, WD .001, batch 128, final dropout .25, '
             '300 epochs and five warmup epochs. Method=euler, n_steps=5 and evaluation ts_scale=1 '
             'are validated from the campaign records. This substitution changes pooling and solver jointly; '
             'it is not an isolated estimate of the solver effect.', '',
             'WRNs are unchanged: per dataset and mismatch type, choose three complete recalibrated-BN '
             'variants by mean accuracy across four architectures and three severe levels, then use '
             'the highest of those three at each point. No AvgPool/MaxPool WRN filter is applied.', '',
             'Moderate-to-severe: max-additive 0.04-0.10 and multiplicative 0.15-0.40. '
             'Severe: max-additive 0.08/0.09/0.10 and multiplicative 0.30/0.35/0.40. '
             'A nominal win means a positive gap; a difference smaller than one point is a tie. '
             'Nominal wins and ties overlap; gap>=1 and gap<=-1 are the disjoint one-point wins/losses.', '',
             '## Statement audit', '',
             table(['Statement', 'MaxPool/Dopri5 evidence', 'Euler-5/AvgPool evidence', 'Assessment'], audit),
             '## PCN versus fixed top-three WRNs', '']
    summary = []
    for variant, t in itertools.product(POLICIES, SEVERE):
        for severe in (False, True):
            subset = select(rows, variant, t, severe)
            summary.append([POLICIES[variant], t, 'Severe' if severe else 'Moderate-to-severe',
                            *statistics_row(subset)])
    lines += [table(['PCN BN mode', 'Mismatch', 'Range', 'Points', 'Nominal wins', 'Wins >=1',
                     'Ties <1', 'Losses >=1', 'Mean PCN-WRN gap'], summary),
              '## Key PCN-versus-WRN exceptions', '',
              'All one-point losses for no-BN/recalibrated-BN PCNs, plus any remaining nominal '
              'losses for the recalibrated-BN PCN, at moderate-to-severe levels:', '']
    bad = [r for r in rows if r['level'] >= MODERATE[r['condition']] and
           ((r['variant'] == 'P0' and r['gap'] <= -1) or (r['variant'] == 'PB-R' and r['gap'] < 0))]
    lines.append(table(['Mode', 'Dataset', 'Size', 'Mismatch', 'Level', 'Euler PCN', 'Best selected WRN', 'Gap'],
                       [[POLICIES[r['variant']], r['dataset'], r['architecture'], r['condition'], r['level'],
                         f"{r['euler_accuracy']:.3f}", f"{r['wrn_accuracy']:.3f}", f"{r['gap']:+.3f}"] for r in bad]))
    lines += ['## BN comparison within Euler PCNs', '']
    summary = []
    for comparator, t in itertools.product(('P0', 'PB-F'), SEVERE):
        subset = bn_comparison(rows, comparator, t)
        summary.append(['Recalibrated BN versus ' + POLICIES[comparator], t, *statistics_row(subset)])
    lines.append(table(['Comparison', 'Severe mismatch', 'Points', 'Nominal wins', 'Wins >=1',
                        'Ties <1', 'Losses >=1', 'Mean gap'], summary))
    bad_bn = [r for t in SEVERE for r in bn_comparison(rows, 'P0', t) if r['gap'] <= -1]
    lines.append(table(['Dataset', 'Architecture', 'Mismatch', 'Level', 'BN recal - no BN'],
                       [[r['dataset'], r['architecture'], r['condition'], r['level'], f"{r['gap']:+.3f}"] for r in bad_bn]))
    lines += ['## Clean accuracy versus baseline WRN', '']
    clean = []
    for variant, wrn in [('P0', 'W0-F'), ('PB-F', 'W0-F'), ('PB-R', 'W0-R')]:
        subset = [r for r in rows if r['variant'] == variant and r['level'] == 0 and r['condition'] == 'max_additive']
        baseline = [reference.values[r['dataset'], r['architecture'], r['condition'], 0., wrn][0] for r in subset]
        old = [r['old_accuracy']-b for r,b in zip(subset,baseline)]
        new = [r['euler_accuracy']-b for r,b in zip(subset,baseline)]
        clean.append([POLICIES[variant], reference.label(wrn), f'{statistics.mean(old):+.3f}',
                      f'{statistics.mean(new):+.3f}', f'{max(map(abs,new)):.3f}'])
    lines += [table(['PCN BN mode', 'Baseline WRN', 'Old mean gap', 'Euler mean gap', 'Largest absolute Euler gap'], clean),
              'Clean performance remains broadly comparable descriptively; the no-BN mean gap must '
              'be replaced by the Euler value above, not copied from the old -0.33-point statement.', '',
              '## Severe unrestricted-WRN oracle comparison', '']
    lines.append(table(['PCN BN mode', 'Points', 'Nominal wins', 'Wins >=1', 'Ties <1', 'Losses >=1', 'Mean gap'],
                       [[POLICIES[v], *statistics_row(select(rows, v, severe=True), 'oracle_gap')]
                        for v in ('P0', 'PB-R')]))
    lines += ['## Fixed WRN selections', '', table(['Dataset', 'Mismatch', 'Rank 1', 'Rank 2', 'Rank 3'],
               [[d,t,*[reference.label(i) for _,i in selections[d,t]]] for d,t in itertools.product(DATASETS,SEVERE)]),
              '## Scope and provenance', '',
              'These separately trained models are not paired training-seed replications. Ten mismatch draws '
              'do not quantify training variability. No Claim 1/2 activation result is transferred to Euler. '
              'Historical main claims, plots and MaxPool benchmark data are not overwritten.', '',
              '[All 480 comparisons](pcn_euler5_avgpool_claim_audit.csv); '
              '[checkpoint and selection provenance](pcn_euler5_avgpool_claim_audit_manifest.json). '
              'Reproduce with `python -m baseline.audit_pcn_euler5_avgpool`.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--euler-root', type=Path, default=ROOT / 'logs/pcn_pipeline/avgpool_20261021_173827_euler5')
    parser.add_argument('--reference-csv', type=Path, default=EVIDENCE / 'robustness_report_values.csv')
    parser.add_argument('--reference-manifest', type=Path, default=EVIDENCE / 'robustness_report_manifest.json')
    parser.add_argument('--output-dir', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    values, audit = validate_campaign(args.euler_root, 'euler')
    reference = load_wrn_snapshot(args.reference_csv)
    rows, selections = build_comparisons(values, reference)
    previous = read_json(args.reference_manifest)['pcn-md']
    require(previous['options']['wrn_ranking'] == 'dataset-severe-mean', 'WRN ranking policy changed')
    for (d,t), ranked in selections.items():
        require([i for _,i in ranked] == [i for _,i in previous['wrn_top3'][d+'/'+t]], 'WRN selections changed')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = 'pcn_euler5_avgpool_claim_audit'
    with (args.output_dir / (stem+'.csv')).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(pcn_selection='Euler-5 AvgPool only; BN modes separate; no envelope',
                    validated_checkpoints=audit, wrn_selection_unchanged=True,
                    wrn_top3={d+'/'+t: ranked for (d,t),ranked in selections.items()},
                    sources={str(p): sha256(p) for p in (args.reference_csv, args.reference_manifest)},
                    result_sources={str(p): sha256(p) for p in sorted({Path(r['source']) for r in rows})})
    (args.output_dir / (stem+'_manifest.json')).write_text(json.dumps(manifest, indent=2, default=str)+'\n')
    (args.output_dir / (stem+'.md')).write_text(build_report(rows, reference, selections))
    print(f'Validated 16 Euler checkpoints; {len(rows)} comparisons; WRNs unchanged. Output: {args.output_dir}')


if __name__ == '__main__':
    main()
