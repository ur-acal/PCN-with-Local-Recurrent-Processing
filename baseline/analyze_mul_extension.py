"""Validate and report the recorded 0.45-1.00 multiplicative extension.

Never reranks WRNs on extension results, runs inference, or edits main reports.
No-BN and recalibrated Boundary-BN PCNs are separate; frozen BN is validated.
"""
import argparse
import csv
import itertools
import json
import math
import pickle
import statistics
from pathlib import Path

from baseline.compare_pcn_pooling import DATASETS, EVIDENCE, ROOT, SIZES, require, sha256, table
from baseline.compare_pcn_pooling_envelope import load_wrn_snapshot, statistics_row


LEVELS = tuple(i / 100 for i in range(45, 101, 5))
SOLVERS = {'adaptive': 'AvgPool adaptive', 'euler5': 'AvgPool Euler-5', 'best': 'AvgPool best of two'}
MODES = {'no_bn': 'No-BN PCN', 'bn_recal': 'Boundary-BN PCN recalibrated'}
SELECTED = ('W0', 'R7', 'R14')


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def require_inventory(rows, level_key, trial=False):
    keys = [(round(float(r[level_key]), 8), int(r['trial'])) if trial
            else round(float(r[level_key]), 8) for r in rows]
    expected = {(l, t) for l in LEVELS for t in range(10)} if trial else set(LEVELS)
    require(len(keys) == len(expected) and set(keys) == expected, 'Incomplete/duplicate level or trial inventory')


def accuracy(value):
    value = float(value)
    require(math.isfinite(value) and 0 <= value <= 100, f'Invalid accuracy: {value}')
    return value


def read_pickle(path):
    with Path(path).open('rb') as stream:
        payload = pickle.load(stream)
    require(len(payload) == 1 and float(next(iter(payload))) == 1.75, f'Wrong integration time: {path}')
    raw = next(iter(payload.values()))['noise_acc_spec']['Johnson']
    result = {round(float(k), 8): tuple(accuracy(v) for v in values) for k, values in raw.items()}
    require(len(raw) == len(result) and set(result) == set(LEVELS), f'Wrong pickle grid: {path}')
    require(all(len(v) == 10 for v in result.values()), f'Wrong trial count: {path}')
    return result


def check_aggregate(row, values, mean_key, std_key):
    require(int(row['num_trials']) == 10, 'Wrong aggregate trial count')
    require(math.isclose(accuracy(row[mean_key]), statistics.mean(values), abs_tol=1e-8), 'Aggregate mean differs from trials')
    require(math.isclose(float(row[std_key]), statistics.pstdev(values), abs_tol=1e-8), 'Aggregate STD differs from trials')


def load_campaign(main, boundary):
    pcn, wrn, sources, inventory = {}, {}, set(), []
    expected_main = {(f, d, s) for d, s in itertools.product(DATASETS, SIZES)
                     for f in (('pcn-adaptive', 'pcn-euler5', 'W0', 'W2', 'R7', 'R14') if d == 'cifar10'
                               else ('pcn-adaptive', 'pcn-euler5', 'W0', 'R4', 'R7', 'R14'))}
    with (main / 'models.tsv').open() as stream:
        rows = list(csv.reader(stream, delimiter='\t'))
    require(len(rows) == 48 and {tuple(r[:3]) for r in rows} == expected_main, 'Wrong main model inventory')
    sources.add(main / 'models.tsv')
    for family, dataset, size, index, checkpoint, model in rows:
        output = main / 'results' / family / dataset / ('WRN_' + size)
        inventory.append(dict(family=family, dataset=dataset, size=size, checkpoint=checkpoint, model=model))
        if family.startswith('pcn-'):
            solver = family.removeprefix('pcn-')
            require('PCNetNoBatchNorm_' in model and '_avgP_' in model, 'Wrong no-BN PCN identity')
            require(('_eulerSolver_' in model) == (solver == 'euler5'), 'Wrong PCN solver identity')
            path = output / 'multiplicative/result.pkl'
            raw = read_pickle(path)
            sources.add(path)
            for level, values in raw.items():
                pcn['no_bn', dataset, size, solver, level] = values
            continue
        expected_name = f'wrn_{size}_cifar' + (f'_control_r{family[1:]}' if family.startswith('R') else '')
        require(model == expected_name, 'Wrong WRN identity')
        trial_path, agg_path = output / 'full_per_trial.csv', output / 'full_aggregate.csv'
        trials, aggregate = read_csv(trial_path), read_csv(agg_path)
        require_inventory(trials, 'mismatch_level', trial=True)
        require_inventory(aggregate, 'mismatch_level')
        sources.update((trial_path, agg_path, output / 'full_clean_sanity.csv', output / 'full_summary.json'))
        for r in trials:
            require(r['model_name'] == model and r['dataset'] == dataset and r['architecture'] == 'WRN_' + size,
                    'Wrong WRN trial identity')
            require(Path(r['checkpoint']).name == Path(checkpoint).name and r['mismatch_type'] == 'multiplicative',
                    'Wrong WRN checkpoint or mismatch')
            require(r['mismatch_parameter_policy'] == 'existing' and float(r['ff_gain']) == 1,
                    'Wrong WRN mismatch policy')
            require(int(r['calibration_sample_count']) == 5120 and int(r['calibration_subset_seed']) == 20240618
                    and int(r['calibration_batch_size']) == 128, 'Wrong WRN BN calibration')
            level, trial = round(float(r['mismatch_level']), 8), int(r['trial'])
            require(int(r['mismatch_seed']) == 123 + 1000 * round(level * 1e6) + trial, 'Wrong WRN mismatch seed')
        for row in aggregate:
            level = round(float(row['mismatch_level']), 8)
            trial_rows = sorted((r for r in trials if round(float(r['mismatch_level']), 8) == level),
                                key=lambda r: int(r['trial']))
            for policy, col, mean_col, std_col in (
                ('frozen', 'frozen_bn_accuracy', 'paired_wrn_frozen_bn_mean_accuracy', 'paired_wrn_frozen_bn_std_accuracy'),
                ('recal', 'recalibrated_bn_accuracy', 'wrn_recalibrated_bn_mean_accuracy', 'wrn_recalibrated_bn_std_accuracy')):
                values = tuple(accuracy(r[col]) for r in trial_rows)
                check_aggregate(row, values, mean_col, std_col)
                wrn[family, dataset, size, policy, level] = values
        require(len(read_csv(output / 'full_clean_sanity.csv')) == 1, 'Missing clean sanity result')
        json.loads((output / 'full_summary.json').read_text())
    with (boundary / 'models.tsv').open() as stream:
        rows = list(csv.reader(stream, delimiter='\t'))
    require(len(rows) == 16 and {(r[0], r[1], r[3]) for r in rows} ==
            set(itertools.product(DATASETS, SIZES, ('dopri5', 'euler'))), 'Wrong Boundary-BN model inventory')
    sources.add(boundary / 'models.tsv')
    for dataset, size, index, method, steps, checkpoint, model in rows:
        solver = 'adaptive' if method == 'dopri5' else 'euler5'
        output = boundary / 'results' / method / dataset / ('WRN_' + size) / 'multiplicative'
        marker = json.loads((output / 'paired_complete.json').read_text())
        require(marker['status'] == 'complete' and marker['model_name'] == model and marker['checkpoint'] == checkpoint,
                'Wrong Boundary-BN completion record')
        expected_args = dict(method=method, n_steps=int(steps), task=dataset, model_index=int(index),
                             ts_scale=1, tol=.0001, ode_block='ODEXInitFFFB', seed=123, noisy_trials=10,
                             test_bs=128, thermal_noise=False, noise_to_bn=False, noise_to_conv_bias=False,
                             calibration_num_samples=5120, calibration_batch_size=128,
                             calibration_subset_seed=20240618, mismatch_type='mul')
        require(all(marker['args'][k] == v for k, v in expected_args.items()), 'Wrong Boundary-BN protocol')
        require('PCNetBoundaryBN_' in model and '_avgP_' in model, 'Wrong Boundary-BN model identity')
        trials = json.loads((output / 'trials.json').read_text())
        aggregate = read_csv(output / 'full_aggregate.csv')
        require_inventory(trials, 'level', trial=True)
        require_inventory(aggregate, 'level')
        require(all(r['noise_to_bn'] is False and r['num_calibration_samples'] == 5120 for r in trials),
                'BN mismatch enabled or calibration incomplete')
        for policy, mode in (('frozen', 'bn_frozen'), ('recalibrated', 'bn_recal')):
            path = output / policy / 'result.pkl'
            raw = read_pickle(path)
            sources.add(path)
            for row in aggregate:
                level = round(float(row['level']), 8)
                check_aggregate(row, raw[level], policy + '_mean_accuracy', policy + '_std_accuracy')
                pcn[mode, dataset, size, solver, level] = raw[level]
            require(all(float(r[policy + '_accuracy']) == raw[round(float(r['level']), 8)][int(r['trial'])]
                        for r in trials), 'Boundary-BN JSON and pickle trial disagreement')
        sources.update(output / n for n in ('paired_complete.json', 'trials.json', 'full_aggregate.csv'))
        inventory.append(dict(family='boundary-' + solver, dataset=dataset, size=size, model=model,
                              checkpoint=checkpoint, checkpoint_sha256=marker['checkpoint_sha256']))
    return pcn, wrn, sources, inventory


def compare(pcn, wrn, selections, labels):
    rows = []
    for mode, dataset, size, level in itertools.product(MODES, DATASETS, SIZES, LEVELS):
        means = {solver: statistics.mean(pcn[mode, dataset, size, solver, level])
                 for solver in ('adaptive', 'euler5')}
        winner = max(means, key=means.get)
        for group, families in (('top3', selections[dataset]), ('selected', SELECTED)):
            best_mean, family = max((statistics.mean(wrn[f, dataset, size, 'recal', level]), f) for f in families)
            for solver in SOLVERS:
                chosen = winner if solver == 'best' else solver
                values = pcn[mode, dataset, size, chosen, level]
                rows.append(dict(mode=mode, dataset=dataset, architecture='WRN_' + size, level=level,
                                 wrn_set=group, pcn_selection=solver, selected_solver=chosen,
                                 pcn_accuracy=statistics.mean(values), pcn_std=statistics.pstdev(values),
                                 wrn_accuracy=best_mean, best_wrn=family, best_wrn_label=labels[family],
                                 gap=round(statistics.mean(values) - best_mean, 10)))
    return rows


def plot_specifications():
    specs = []
    for group in ('top3', 'selected'):
        # Retain the earlier recalibrated-WRN views with the same folder names.
        specs.append(('no_bn', 'recal', group, 'no_bn_vs_' + group))
        specs.append(('no_bn', 'frozen', group, 'no_bn_vs_' + group + '_frozen_bn'))
        specs.append(('bn_recal', 'recal', group, 'bn_recal_vs_' + group))
    specs += [('no_bn', 'frozen', 'std_avgMain', 'no_bn_vs_std_avgMain_frozen_bn'),
              ('bn_recal', 'recal', 'std_avgMain', 'bn_recal_vs_std_avgMain')]
    return specs


def plot_all(output, pcn, wrn, selections, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    plots = []
    for (mode, policy, group, folder), dataset, size in itertools.product(plot_specifications(), DATASETS, SIZES):
        fig, ax = plt.subplots(figsize=(11, 7))
        methods = {s: [statistics.mean(pcn[mode, dataset, size, s, l]) for l in LEVELS]
                   for s in ('adaptive', 'euler5')}
        prefix = 'PCN_noBN' if mode == 'no_bn' else 'PCN_BoundaryBN_recal'
        for solver, color, style, marker in (
            ('adaptive', '#1565c0', '-', '^'), ('euler5', '#42a5f5', '--', 'x')):
            ax.plot(LEVELS, methods[solver], label=prefix + '_avg_' + solver,
                    color=color, linestyle=style, marker=marker, linewidth=1.8, markersize=5)
        families = (selections[dataset] if group == 'top3' else
                    ('W0', 'R7') if group == 'std_avgMain' else SELECTED)
        styles = {'W0': ('#b71c1c', 'o'), 'W2': ('#d32f2f', 's'), 'R7': ('#ef5350', 'D'),
                  'R14': ('#ad1457', 'v'), 'R4': ('#ef9a9a', 'P')}
        for family in families:
            ys = [statistics.mean(wrn[family, dataset, size, policy, l]) for l in LEVELS]
            color, marker = styles[family]
            label = labels[family].removesuffix('_recal') + '_' + policy
            ax.plot(LEVELS, ys, label=label, color=color, marker=marker,
                    linewidth=1.8, markersize=4)
        ax.axhline(10 if dataset == 'cifar10' else 1, color='#777777', linestyle='-.', linewidth=.8)
        ax.set(xlabel='Multiplicative mismatch level', ylabel='Test accuracy (%)', ylim=(0, 100),
               xlim=(.44, 1.01), title=f'{dataset.upper()} / WRN-{size.replace("_", "-")} / {MODES[mode]} / {group} WRNs ({policy} BN)')
        ax.set_xticks(LEVELS)
        ax.grid(alpha=.2)
        handles, legends = ax.get_legend_handles_labels()
        fig.legend(handles, legends, loc='lower center', ncol=2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, .15, 1, 1))
        path = output / 'plots/mul_to1' / folder / f'{dataset}_WRN_{size}_multiplicative.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        plots.append(str(path.relative_to(output)))
    return plots


def report(rows, selections, labels, plots):
    lines = ['# PCN Versus WRN Under Multiplicative Mismatch 0.45-1.00', '',
             'No-BN and recalibrated Boundary-BN PCNs are reported separately. Tables compare AvgPool/adaptive, '
             'AvgPool/Euler-5 and their per-point maximum against the best recalibrated-BN WRN mean within '
             'each fixed set, using ten trials and the full test set. Plots show only the two individual PCNs '
             '(no best-of-two curve), with explicit frozen/recalibrated WRN policies.', '',
             'Top-three sets are frozen from the earlier dataset-specific ranking across four architectures and '
             'levels 0.30/0.35/0.40, not selected using this extension. Architecture-selected WRNs are original '
             'baseline, AvgPool-main/padded-shortcut and MaxPool-main/padded-shortcut; these also differ in '
             'shortcut structure and baseline WD/dropout, so this is not a pooling-only ablation.', '',
             '## Main comparisons', '']
    summary = []
    for mode, group, solver in itertools.product(MODES, ('top3', 'selected'), SOLVERS):
        subset = [r for r in rows if (r['mode'], r['wrn_set'], r['pcn_selection']) == (mode, group, solver)]
        summary.append([MODES[mode], group, SOLVERS[solver], *statistics_row(subset)])
    lines += [table(['PCN BN mode', 'WRN set', 'PCN selection', 'Points', 'Nominal wins', 'Wins >=1',
                     'Ties <1', 'Losses >=1', 'Mean gap (points)'], summary),
              'A nominal win is any positive gap. Nominal wins overlap ties; the disjoint categories are '
              'gap>=1 wins, abs(gap)<1 ties, and gap<=-1 losses. Means weight the 96 dataset/size/level points equally.', '',
              '## Interpretation', '']
    for mode in MODES:
        subset = [r for r in rows if (r['mode'], r['wrn_set'], r['pcn_selection']) == (mode, 'top3', 'best')]
        n, nominal, _, ties, losses, mean_gap = statistics_row(subset)
        lines += [f"**{MODES[mode]}, best of two:** {nominal}/{n} nominal wins, {n-losses}/{n} wins or ties, "
                  f"{losses} losses reaching one point, and a {mean_gap}-point mean gap against the fixed top three.", '']
    lines += ['The earlier universal win/tie observations at levels up to 0.40 cannot be extended to '
              '0.45-1.00. The PCN best-of-two envelope does not remove these high-mismatch exceptions.', '',
              '## Best-of-two trend against the fixed top three', '']
    bands = []
    for mode in MODES:
        for lo, hi in ((.45, .60), (.65, .80), (.85, 1.)):
            subset = [r for r in rows if (r['mode'], r['wrn_set'], r['pcn_selection']) == (mode, 'top3', 'best')
                      and lo <= r['level'] <= hi]
            bands.append([MODES[mode], f'{lo:.2f}-{hi:.2f}', *statistics_row(subset)])
    lines += [table(['PCN BN mode', 'Levels', 'Points', 'Nominal wins', 'Wins >=1', 'Ties <1',
                     'Losses >=1', 'Mean gap'], bands), '## Fixed WRN sets', '']
    lines.append(table(['Dataset', 'WRN set', 'Variants'],
                       [[d, g, '; '.join(labels[f] for f in (selections[d] if g == 'top3' else SELECTED))]
                        for d, g in itertools.product(DATASETS, ('top3', 'selected'))]))
    lines += ['## Wins or ties at each level', '']
    level_rows = []
    for mode, group, solver in itertools.product(MODES, ('top3', 'selected'), SOLVERS):
        counts = [str(sum(r['gap'] > -1 for r in rows if
                         (r['mode'], r['wrn_set'], r['pcn_selection'], r['level']) == (mode, group, solver, level))) + '/8'
                  for level in LEVELS]
        level_rows.append([MODES[mode], group, SOLVERS[solver], *counts])
    lines.append(table(['PCN BN mode', 'WRN set', 'PCN selection', *[f'{l:.2f}' for l in LEVELS]], level_rows))
    lines += ['## Meaningful losses', '']
    losses = [r for r in rows if r['gap'] <= -1]
    lines.append(table(['PCN BN mode', 'WRN set', 'PCN selection', 'Dataset', 'Size', 'Level', 'PCN', 'Best WRN', 'Gap'],
                       [[MODES[r['mode']], r['wrn_set'], SOLVERS[r['pcn_selection']], r['dataset'], r['architecture'],
                         f"{r['level']:.2f}", f"{r['pcn_accuracy']:.3f}", f"{r['wrn_accuracy']:.3f}", f"{r['gap']:+.3f}"]
                        for r in losses]) if losses else 'None: no loss reaches one percentage point.\n')
    lines += ['## Per-point accuracies', '']
    for mode, dataset, size in itertools.product(MODES, DATASETS, SIZES):
        lines += [f'### {MODES[mode]} / {dataset} / WRN-{size.replace("_", "-")}', '']
        cells = {(r['wrn_set'], r['pcn_selection'], r['level']): r for r in rows
                 if (r['mode'], r['dataset'], r['architecture']) == (mode, dataset, 'WRN_' + size)}
        lines.append(table(['Level', 'PCN adaptive', 'PCN Euler-5', 'PCN best of two', 'Best top-three WRN', 'Best selected WRN'],
                           [[f'{l:.2f}', *[f"{cells['top3', s, l]['pcn_accuracy']:.3f}" for s in SOLVERS],
                             f"{cells['top3', 'best', l]['wrn_accuracy']:.3f}",
                             f"{cells['selected', 'best', l]['wrn_accuracy']:.3f}"] for l in LEVELS]))
    lines += ['## Plot index', '', *[f'- [{p}]({p})' for p in plots], '',
              'All plots are PDF; blue denotes PCN and red shades denote WRNs, with equal line widths. '
              'Adaptive is solid and Euler-5 dashed. The best-of-two envelope remains in tables only. Bands are off. '
              'The gray line is chance accuracy; near-chance wins are not evidence of useful classification.', '',
              'Folders ending in `_frozen_bn` compare no-BN PCNs with frozen-BN WRNs. '
              '`bn_recal_vs_*` recalibrates BN for both PCNs and WRNs. The original `no_bn_vs_top3` and '
              '`no_bn_vs_selected` retain recalibrated WRNs. `std_avgMain` means original baseline '
              '`std_BN_wd5e-4_lr1e-1_fd0` (W0) plus `avgMain_BN_wd1e-3_lr1e-1_fd0p25` (R7). '
              'Top-three identities remain the same, including when plotted with frozen BN; no reranking is performed.', '',
              '## Provenance and scope', '',
              'All 64 model outputs were checked for complete 12-level/10-trial coverage; WRN frozen/recalibrated '
              'and Boundary-BN frozen/recalibrated trial means and population STDs were cross-checked against '
              'their aggregates. BN affine parameters receive no mismatch; calibration uses 5120 training images. '
              'Frozen BN appears in the additional plots; numerical comparison tables retain recalibrated WRNs. '
              'No inference or training was run.', '',
              'Best of two means the larger of two trial means, not per-trial/per-image selection. It is an '
              'oracle envelope, not one fixed PCN or an ensemble. Trials do not measure training-seed variability. '
              'The no-BN pickle is not self-identifying: its checkpoint identity is recorded in the submitted '
              'inventory/log, while Boundary-BN records additionally contain checkpoint hashes. Main paper '
              'claims and historical plots are unchanged.', '',
              '[Pointwise comparison CSV](mul_to1_pcn_vs_wrn_comparison.csv); '
              '[source hashes and inventory](mul_to1_pcn_vs_wrn_manifest.json). '
              'Reproduce: `python -m baseline.analyze_mul_extension`.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-root', type=Path, default=ROOT / 'logs/mul_to1_20261102_163946')
    parser.add_argument('--bn-root', type=Path, default=ROOT / 'logs/boundary_bn_mul_to1_20261102_164557')
    parser.add_argument('--output-dir', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    reference_csv = EVIDENCE / 'robustness_report_values.csv'
    reference_manifest = EVIDENCE / 'robustness_report_manifest.json'
    data = load_wrn_snapshot(reference_csv)
    previous = json.loads(reference_manifest.read_text())['pcn-md']
    require(previous['options']['wrn_ranking'] == 'dataset-severe-mean', 'Wrong historical ranking')
    selections = {}
    for dataset in DATASETS:
        ranked = data.top('multiplicative', dataset=dataset)
        require([i for _, i in ranked] == [i for _, i in previous['wrn_top3'][dataset + '/multiplicative']],
                'Historical WRN selections changed')
        selections[dataset] = tuple(i.removesuffix('-R') for _, i in ranked)
    labels = {f: data.label(f + '-R') for f in ('W0', 'W2', 'R4', 'R7', 'R14')}
    pcn, wrn, sources, inventory = load_campaign(args.main_root, args.bn_root)
    training_manifest = EVIDENCE / 'pcn_avgpool_vs_maxpool_manifest.json'
    training = json.loads(training_manifest.read_text())
    for item in inventory:
        if item['family'].startswith('boundary-'):
            group = 'adaptive' if item['family'] == 'boundary-adaptive' else 'euler'
            old = [r for r in training[group] if r['model'] == 'PCNetBoundaryBN'
                   and r['dataset'] == item['dataset'] and r['architecture'] == 'WRN_' + item['size']]
            require(len(old) == 1 and old[0]['checkpoint_sha256'] == item['checkpoint_sha256'],
                    'Boundary-BN checkpoint differs from the validated training campaign')
    rows = compare(pcn, wrn, selections, labels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plots = plot_all(args.output_dir, pcn, wrn, selections, labels)
    stem = args.output_dir / 'mul_to1_pcn_vs_wrn_comparison'
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources.update((reference_csv, reference_manifest, training_manifest))
    archive = ROOT / 'logs/mul_to1_analysis.tar.gz'
    if archive.exists():
        sources.add(archive)
    manifest = dict(generator=__file__, generator_sha256=sha256(__file__), levels=LEVELS, trials=10,
                    top3=selections, selected=SELECTED, wrn_labels=labels, model_inventory=inventory,
                    sources={str(p): sha256(p) for p in sorted(sources)}, plots=plots,
                    plot_specs=[dict(pcn_mode=m, wrn_policy=p, wrn_set=g, folder=f)
                                for m, p, g, f in plot_specifications()],
                    plotted_pcn_solvers=['adaptive', 'euler5'], std_avgMain_families=['W0', 'R7'],
                    comparison_rows=len(rows), validated_models=len(inventory))
    (args.output_dir / 'mul_to1_pcn_vs_wrn_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    stem.with_suffix('.md').write_text(report(rows, selections, labels, plots))
    print(f'Validated {len(inventory)} model outputs; {len(rows)} comparison points; {len(plots)} PDFs. Report: {stem.with_suffix(".md")}')
    for mode, group, solver in itertools.product(MODES, ('top3', 'selected'), SOLVERS):
        subset = [r for r in rows if (r['mode'], r['wrn_set'], r['pcn_selection']) == (mode, group, solver)]
        print(mode, group, solver, statistics_row(subset))


if __name__ == '__main__':
    main()
