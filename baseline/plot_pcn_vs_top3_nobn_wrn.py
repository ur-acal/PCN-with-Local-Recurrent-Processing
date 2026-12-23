"""AvgPool/adaptive no-BN PCN versus dataset-specific top-three BN-free WRNs.

Uses existing max-additive 0-0.10 and multiplicative 0-0.40 evaluations only.
Eligibility requires all four architectures/full grids within each dataset.
"""
import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

from baseline.compare_pcn_pooling import DATASETS, EVIDENCE, GRIDS, MODERATE, ROOT, SEVERE, SIZES, require, sha256, table, trials
from baseline.compare_pcn_pooling_envelope import statistics_row
from baseline.generate_robustness_reports import load


TYPES = ('max_additive', 'multiplicative')
PCN_LABEL = 'PCN_noBN_avg_adaptive'


def eligible(data, dataset):
    return sorted(i for i, m in data.meta.items()
                  if m['family'] == 'wrn' and not m['bn'] and m['policy'] == 'none'
                  and all(all((dataset, 'WRN_' + s, t, l, i) in data.values for l in GRIDS[t])
                          for s, t in itertools.product(SIZES, TYPES)))


def select_top3(data, dataset, mismatch):
    ranked = [(statistics.mean(data.values[dataset, 'WRN_' + s, mismatch, l, i][0]
                               for s, l in itertools.product(SIZES, SEVERE[mismatch])), i)
              for i in eligible(data, dataset)]
    ranked.sort(key=lambda r: (-r[0], r[1]))
    require(len(ranked) >= 3, f'Need three BN-free WRNs: {dataset}')
    return ranked[:3]


def load_pcn(path):
    result, sources, cache = {}, {Path(path)}, {}
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(d, 'WRN_' + s, t, l) for d, s, t in itertools.product(DATASETS, SIZES, TYPES)
                for l in GRIDS[t]}
    for r in rows:
        if r['variant'] != 'P0' or r['condition'] not in TYPES:
            continue
        key = r['dataset'], r['architecture'], r['condition'], round(float(r['level']), 8)
        require(key in expected and key not in result, f'Unexpected/duplicate PCN point: {key}')
        raw_path = Path(r['avg_source'])
        if raw_path not in cache:
            cache[raw_path] = trials(raw_path, r['condition'])
            sources.add(raw_path)
        values = cache[raw_path][key[3]]
        mean, std = statistics.mean(values), statistics.pstdev(values)
        require(math.isclose(mean, float(r['avg_accuracy']), abs_tol=1e-8) and
                math.isclose(std, float(r['avg_std']), abs_tol=1e-8), f'PCN CSV/raw disagreement: {key}')
        result[key] = dict(accuracy=mean, std=std, source=str(raw_path))
    require(set(result) == expected, 'Missing AvgPool/adaptive PCN data')
    return result, sources


def build_rows(data, pcn, selections):
    rows = []
    for d, s, t in itertools.product(DATASETS, SIZES, TYPES):
        arch = 'WRN_' + s
        for level in GRIDS[t]:
            point = pcn[d, arch, t, level]
            ranked = selections[d, t]
            best, winner = max((data.values[d, arch, t, level, i][0], i) for _, i in ranked)
            r = dict(dataset=d, architecture=arch, mismatch_type=t, level=level,
                     pcn_accuracy=point['accuracy'], pcn_std=point['std'], pcn_source=point['source'],
                     best_wrn=winner, best_wrn_label=data.label(winner), best_wrn_accuracy=best,
                     gap=round(point['accuracy'] - best, 10))
            for n, (_, i) in enumerate(ranked, 1):
                mean, std, source = data.values[d, arch, t, level, i]
                r.update({f'wrn{n}_id': i, f'wrn{n}_label': data.label(i), f'wrn{n}_accuracy': mean,
                          f'wrn{n}_std': std, f'wrn{n}_source': source})
            rows.append(r)
    return rows


def plot_all(output, data, pcn, selections):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    candidates = sorted({i for d in DATASETS for i in eligible(data, d)})
    markers = ('o', 's', 'D', 'v', 'P', 'X', '>', '<', 'p', 'h', '*')
    styles = {i: (plt.cm.Reds(.45 + .4 * n / max(1, len(candidates) - 1)), markers[n % len(markers)])
              for n, i in enumerate(candidates)}
    paths = []
    for d, s, t in itertools.product(DATASETS, SIZES, TYPES):
        arch = 'WRN_' + s
        levels = GRIDS[t]
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.plot(levels, [pcn[d, arch, t, l]['accuracy'] for l in levels], color='#1565c0',
                marker='^', linewidth=1.8, markersize=5, label=PCN_LABEL)
        for _, i in selections[d, t]:
            color, marker = styles[i]
            ax.plot(levels, [data.values[d, arch, t, l, i][0] for l in levels], color=color,
                    marker=marker, linewidth=1.8, markersize=4, label=data.label(i))
        ax.axhline(10 if d == 'cifar10' else 1, color='#777777', linewidth=.8, linestyle='-.')
        ax.set(xlabel=('Max-additive' if t == 'max_additive' else 'Multiplicative') + ' mismatch level',
               ylabel='Test accuracy (%)', ylim=(0, 100),
               title=f'{d.upper()} / WRN-{s.replace("_", "-")} / AvgPool adaptive no-BN PCN vs top-three BN-free WRNs')
        ax.set_xticks(levels)
        ax.grid(alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, .12, 1, 1))
        path = output / 'plots/pcn_avg_adaptive_vs_top3_nobn_wrns' / f'{d}_{arch}_{t}.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))
    return paths


def report(data, rows, selections, plots):
    lines = ['# AvgPool Adaptive No-BN PCN Versus Top-Three BN-Free WRNs', '',
             'Each PDF contains exactly four model curves: AvgPool/adaptive no-X PCNetNoBatchNorm and '
             'three genuinely BN-free WRNs. No BN-frozen or BN-recalibrated WRN is substituted. '
             'The gray reference line is chance accuracy; uncertainty bands and PCN best-of-two curves are off.', '',
             'For each dataset, candidates must have all four architectures and full grids for both mismatch '
             'types. Rank candidates separately for each mismatch type by mean accuracy across four '
             'architectures and three severe levels (max-additive 0.08/0.09/0.10; multiplicative '
             '0.30/0.35/0.40). Keep the resulting top three fixed across architectures and levels. '
             'This is retrospective selection favoring the strongest observed BN-free WRN controls.', '',
             '## Selected BN-Free WRNs', '',
             table(['Dataset', 'Mismatch', 'Candidate count', 'Rank 1', 'Rank 2', 'Rank 3'],
                   [[d, t, len(eligible(data, d)), *[data.label(i) for _, i in selections[d, t]]]
                    for d, t in itertools.product(DATASETS, TYPES)]),
             '## PCN Versus Best Member of the Fixed Three', '',
             'Nominal wins include positive gaps below one point. The disjoint categories are gap>=1 wins, '
             'abs(gap)<1 ties and gap<=-1 losses. Moderate-to-severe means max-additive 0.04-0.10 and '
             'multiplicative 0.15-0.40. These counts use trial means, not individual-trial selection.', '']
    counts = []
    for t in TYPES:
        for scope in ('All nonzero', 'Moderate-to-severe', 'Severe'):
            subset = [r for r in rows if r['mismatch_type'] == t and
                      (r['level'] > 0 if scope == 'All nonzero' else
                       r['level'] >= MODERATE[t] if scope == 'Moderate-to-severe' else r['level'] in SEVERE[t])]
            counts.append([t, scope, *statistics_row(subset)])
    lines += [table(['Mismatch', 'Range', 'Points', 'Nominal wins', 'Wins >=1', 'Ties <1', 'Losses >=1', 'Mean gap'], counts),
              '## Eligible Configurations', '',
              table(['Dataset', 'BN-free variant', 'Conv bias', 'Recipe'],
                    [[d, data.label(i), 'On' if data.meta[i]['bias'] else 'Off', data.meta[i]['recipe']]
                     for d in DATASETS for i in eligible(data, d)]),
              '## Plots', '', *[f'- [{p}]({p})' for p in plots], '',
              'Sources and pointwise values are recorded in [comparison CSV](pcn_avg_adaptive_vs_top3_nobn_wrn.csv) '
              'and [manifest](pcn_avg_adaptive_vs_top3_nobn_wrn_manifest.json). PCN means/STDs are checked '
              'against their raw result pickles. Historical WRN summary precision is retained where raw '
              'trial statistics are not present in the source. Ten mismatch draws are not independent '
              'training replications. No training/evaluation, extended-level data, or main-claim edits are involved.', '',
              'Reproduce: `python -m baseline.plot_pcn_vs_top3_nobn_wrn`.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    wide = EVIDENCE / 'all_pcn_wrn_max_mul.csv'
    controls = [ROOT / 'logs/wrn_controls_analysis_minimal.tar.gz', ROOT / 'logs/wrn_pool_controls_slurm']
    # Do not use the generic eight-pair completeness filter: dataset-local four-
    # architecture coverage is the requested criterion for this comparison.
    data = load(SimpleNamespace(exclude_avgpool_wrn=False, datasets=DATASETS, sizes=SIZES,
                wide_csv=wide, controls_source=controls,
                baseline_paired_root=[ROOT / 'logs/wrn_baseline_unfused_missing_trials'],
                pcn_bn_root=[ROOT / 'logs/pcn_boundary_bn_mismatch_slurm'], extra_registry=None, extra_data=[]))
    data.meta['H5']['label'] = 'std_noBN-nobias_wd5e-4_lr1e-1_fd0'
    selections = {(d, t): select_top3(data, d, t) for d, t in itertools.product(DATASETS, TYPES)}
    pcn, sources = load_pcn(EVIDENCE / 'pcn_avgpool_vs_maxpool_dopri5.csv')
    rows = build_rows(data, pcn, selections)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plots = plot_all(args.output_dir, data, pcn, selections)
    stem = args.output_dir / 'pcn_avg_adaptive_vs_top3_nobn_wrn'
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources.add(wide)
    sources.update((ROOT / 'logs/wrn_nobn_no_bias_cifar100').rglob('baseline_config.json'))
    for path in controls:
        if path.is_file():
            sources.add(path)
        else:
            sources.update(p for p in path.glob('row*/**/full_aggregate.csv') if p.is_file())
    manifest = dict(generator=__file__, generator_sha256=sha256(__file__),
                    pcn='PCNetNoBatchNorm / no-X ODEXInitFFFB / AvgPool / adaptive Dopri5',
                    wrn_bn_policy='No BN modules; no recalibration or folding',
                    ranking='dataset-specific mean over four architectures and three severe levels',
                    eligibility='four architectures/full grids for both mismatch types, per dataset',
                    candidates={d: eligible(data, d) for d in DATASETS},
                    top3={d + '/' + t: ranked for (d, t), ranked in selections.items()},
                    labels={i: data.label(i) for d in DATASETS for i in eligible(data, d)},
                    sources={str(p): sha256(p) for p in sorted(sources)}, plots=plots)
    (args.output_dir / 'pcn_avg_adaptive_vs_top3_nobn_wrn_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    stem.with_suffix('.md').write_text(report(data, rows, selections, plots))
    print(f'Generated {len(plots)} PDFs and {len(rows)} pointwise comparisons. Report: {stem.with_suffix(".md")}')
    for (d, t), ranked in selections.items():
        print(d, t, 'candidates', len(eligible(data, d)), [(round(score, 3), data.label(i)) for score, i in ranked])


if __name__ == '__main__':
    main()
