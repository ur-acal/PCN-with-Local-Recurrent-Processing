"""Plot recorded AvgPool PCNs against W0/R7/R14 over configurable ranges.

No inference or reranking. Original reports and plots are left untouched.
"""
import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

from baseline.analyze_mul_extension import load_campaign, SELECTED
from baseline.compare_pcn_pooling import DATASETS, EVIDENCE, ROOT, SIZES, require, sha256


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def plot_combined(output, tasks, grids, styles, prefix=''):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    indexed = {(folder, dataset, condition, size): series
               for folder, dataset, size, condition, series in tasks}
    names = [label for label, _ in tasks[0][-1]]
    handles = [Line2D([], [], color=color, linestyle=style, marker=marker,
                      linewidth=1.3, markersize=3.5, label=name)
               for name, (color, style, marker) in zip(names, styles)]
    paths = []
    for folder in dict.fromkeys(t[0] for t in tasks):
        names = [label for label, _ in next(t[-1] for t in tasks if t[0] == folder)]
        handles = [Line2D([], [], color=color, linestyle=style, marker=marker,
                          linewidth=1.3, markersize=3.5, label=name)
                   for name, (color, style, marker) in zip(names, styles)]
        fig = plt.figure(figsize=(17.6, 6.16))
        outer = fig.add_gridspec(2, 2, left=.045, right=.99, bottom=.20, top=.89,
                                hspace=.35, wspace=.055)
        second_row_shift = .025
        previous_row_gap = (outer[0, 0].get_position(fig).y0
                            - outer[1, 0].get_position(fig).y1 - second_row_shift)
        second_row_shift -= .30 * previous_row_gap
        row_axes, row_labels = [], []
        for row, condition in enumerate(('max_additive', 'multiplicative')):
            shared = None
            axes = []
            for column, dataset in enumerate(DATASETS):
                inner = outer[row, column].subgridspec(1, 4, wspace=0)
                for index, size in enumerate(SIZES):
                    ax = fig.add_subplot(inner[0, index], sharey=shared)
                    axes.append(ax)
                    if row == 1:
                        position = ax.get_position()
                        ax.set_position([position.x0, position.y0 + second_row_shift,
                                         position.width, position.height])
                    if shared is None:
                        shared = ax
                    for (_, ys), (color, style, marker) in zip(indexed[folder, dataset, condition, size], styles):
                        ax.plot(grids[condition], ys, color=color, linestyle=style, marker=marker,
                                linewidth=1.3, markersize=3.5, markevery=1)
                    limit = grids[condition][-1]
                    ax.set(ylim=(0, 100), xlim=(-.10 * limit, 1.10 * limit),
                           facecolor='#f2f2f2')
                    if row == 0:
                        ax.set_title(f'WRN-{size.replace("_", "-")}', fontsize=13, pad=5)
                    ax.set_xticks(grids[condition])
                    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
                    ax.tick_params(axis='both', labelsize=10)
                    ax.tick_params(axis='x', pad=1)
                    ax.set_axisbelow(True)
                    ax.grid(which='major', color='#d9d9d9', linewidth=.5)
                    if index:
                        ax.tick_params(axis='y', left=False, labelleft=False)
                        ax.spines['left'].set_visible(False)
                    else:
                        ax.tick_params(axis='y', left=True, labelleft=True)
                        if column == 0:
                            ax.set_ylabel('Test accuracy (%)', labelpad=0, fontsize=13, fontweight='bold')
            if row == 0:
                label = fig.text(.5175, .55, 'Max-abs-additive mismatch level', ha='center', va='center', fontsize=13, fontweight='bold')
            else:
                label = fig.text(.5175, .135 + second_row_shift, 'Multiplicative mismatch level', ha='center', va='center', fontsize=13, fontweight='bold')
            row_axes.append(axes)
            row_labels.append(label)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tick_bottoms = [min(t.get_window_extent(renderer).y0 for ax in axes
                            for t in ax.get_xticklabels() if t.get_visible()) for axes in row_axes]
        top_gap = tick_bottoms[0] - row_labels[0].get_window_extent(renderer).y1
        top_gap = max(1.30 * top_gap, 4 * fig.dpi / 72)
        top_label_height = row_labels[0].get_window_extent(renderer).height
        row_labels[0].set_y((tick_bottoms[0] - top_gap - top_label_height / 2) / fig.bbox.height)
        bottom_label_box = row_labels[1].get_window_extent(renderer)
        bottom_label_y = (tick_bottoms[1] - top_gap - bottom_label_box.height / 2) / fig.bbox.height
        row_labels[1].set_y(bottom_label_y)
        for column, title in enumerate(('CIFAR-10', 'CIFAR-100')):
            bounds = outer[0, column].get_position(fig)
            fig.text((bounds.x0 + bounds.x1) / 2, .965, title, ha='center', va='top',
                     fontsize=13, fontweight='bold')
        legend = row_axes[0][0].legend(handles=handles, loc='lower left',
                                      ncol=1, fontsize=10, frameon=True, fancybox=False, facecolor='white',
                                      edgecolor='black', framealpha=1,
                                      handlelength=2, handletextpad=.5)
        legend.get_frame().set_linewidth(.6)
        fig.canvas.draw()
        gaps = [bottom - label.get_window_extent(renderer).y1
                for bottom, label in zip(tick_bottoms, row_labels)]
        require(abs(gaps[0] - gaps[1]) < .1, f'Row axis-label spacing differs: {gaps}')
        path = output / folder / 'panels/combined_cifar10_cifar100_max_mul.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))
    (output / (prefix + 'combined_panels_index.md')).write_text(
        '# Two-row combined comparisons\n\n'
        'Columns: CIFAR-10 and CIFAR-100. Rows: max-additive and multiplicative. '
        'Each cell contains the four corresponding WRN-equivalent architectures. '
        'Each row has one centered mismatch-axis label in percent. '
        'One single-column legend inside the upper-left subplot applies to every panel.\n\n'
        + '\n'.join('- [' + p + '](' + p + ')' for p in paths)
        + '\n\nReproduce: `python -m baseline.plot_pcn_paper_ranges --combined-only'
        + (' --euler-only' if prefix else '') + '`\n')
    print(f'{len(paths)} two-row combined PDFs. Output: {output}')


def plot_panels(output, tasks, grids, styles, prefix=''):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    indexed = {(folder, dataset, condition, size): series
               for folder, dataset, size, condition, series in tasks}
    paths = []
    for folder, dataset, condition in dict.fromkeys(
            (folder, dataset, condition) for folder, dataset, _, condition, _ in tasks):
        fig, axes = plt.subplots(1, len(SIZES), sharey=True, figsize=(12, 2.8),
                                 gridspec_kw={'wspace': 0})
        levels = grids[condition]
        padding = .025 * levels[-1]
        for index, (ax, size) in enumerate(zip(axes, SIZES)):
            for (label, ys), (color, style, marker) in zip(indexed[folder, dataset, condition, size], styles):
                ax.plot(levels, ys, color=color, linestyle=style, marker=marker,
                        linewidth=1.3, markersize=3.5, markevery=1)
            ax.set(ylim=(0, 100), xlim=(-2 * padding, levels[-1] + 4 * padding),
                   title=f'({chr(97 + index)}) WRN-{size.replace("_", "-")}')
            ax.set_facecolor('#f2f2f2')
            ax.set_axisbelow(True)
            ax.grid(which='major', color='#d9d9d9', linewidth=.5)
            ax.set_xticks(levels)
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.tick_params(axis='x', labelrotation=0, pad=1)
            if index:
                ax.tick_params(axis='y', which='both', left=False, labelleft=False)
                ax.spines['left'].set_visible(False)
        axes[0].set_ylabel('Test accuracy (%)', labelpad=0)
        fig.subplots_adjust(left=.055, right=.99, bottom=.20, top=.86, wspace=0)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tick_bottom = min(label.get_window_extent(renderer).y0
                          for ax in axes for label in ax.get_xticklabels() if label.get_visible())
        xlabel = fig.supxlabel(condition.replace('_', ' ').capitalize() + ' mismatch level',
                               fontsize=9, va='top',
                               x=(axes[0].get_position().x0 + axes[-1].get_position().x1) / 2,
                               y=(tick_bottom - 2 * fig.dpi / 72) / fig.bbox.height)
        fig.canvas.draw()
        ytick_right = min(label.get_window_extent(renderer).x0
                         for label in axes[0].get_yticklabels() if label.get_visible())
        ygap = (ytick_right - axes[0].yaxis.label.get_window_extent(renderer).x1) * 72 / fig.dpi
        xgap = (tick_bottom - xlabel.get_window_extent(renderer).y1) * 72 / fig.dpi
        require(abs(xgap - 2) < .1 and abs(ygap) < .1,
                f'Unexpected axis-label spacing: x={xgap}, y={ygap}')
        path = output / folder / 'panels' / f'{dataset}_{condition}_panels.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))
    names = [label for label, _ in tasks[0][-1]]
    handles = [Line2D([], [], color=color, linestyle=style, marker=marker,
                      linewidth=1.3, markersize=3.5, label=name)
               for name, (color, style, marker) in zip(names, styles)]
    fig = plt.figure(figsize=(8, .4))
    fig.legend(handles=handles, loc='center', ncol=len(names), frameon=False)
    path = output / (prefix + 'legend.pdf')
    fig.savefig(path, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)
    paths.append(prefix + 'legend.pdf')
    (output / (prefix + 'panels_index.md')).write_text(
        '# Four-architecture comparison panels\n\n'
        'Each figure shows 16-2, 16-4, 28-2 and 28-4 from left to right, sharing one y-axis. '
        'Panels touch with no horizontal gap and use a light-gray plotting background. '
        'Dataset and BN policies are specified by the filename and subfolder. '
        'The legend is shared across all figures.\n\n'
        + '\n'.join('- [' + p + '](' + p + ')' for p in paths)
        + '\n\nReproduce: `python -m baseline.plot_pcn_paper_ranges --panels-only'
        + (' --euler-only' if prefix else '') + '`\n')
    (output / (prefix + 'panels_manifest.json')).write_text(json.dumps(dict(
        grids=grids, architecture_order=SIZES, plots=paths,
        source_values=prefix + 'plot_values.csv', generator_sha256=sha256(Path(__file__))), indent=2) + '\n')
    print(f'{len(paths) - 1} panel PDFs and one standalone legend. Output: {output}')


def collect(max_additive, max_multiplicative):
    adaptive = EVIDENCE / 'pcn_avgpool_vs_maxpool_dopri5.csv'
    euler = EVIDENCE / 'pcn_euler5_avgpool_claim_audit.csv'
    reference = EVIDENCE / 'robustness_report_values.csv'
    values = {}
    for path, solver, column in ((adaptive, 'adaptive', 'avg_accuracy'),
                                 (euler, 'euler5', 'euler_accuracy')):
        for row in read_csv(path):
            key = (row['dataset'], row['architecture'], row['condition'],
                   round(float(row['level']), 8), row['variant'], solver)
            require(key not in values, f'Duplicate PCN value: {key}')
            values[key] = float(row[column])
    for row in read_csv(reference):
        if row['variant'] not in {f + '-' + p for f in SELECTED for p in ('F', 'R')}:
            continue
        key = (row['dataset'], row['architecture'], row['mismatch_type'],
               round(float(row['level']), 8), row['variant'], 'wrn')
        require(key not in values, f'Duplicate WRN value: {key}')
        values[key] = float(row['accuracy'])
    pcn, wrn, sources, _ = load_campaign(
        ROOT / 'logs/mul_to1_20261102_163946',
        ROOT / 'logs/boundary_bn_mul_to1_20261102_164557')
    for (mode, dataset, size, solver, level), trials in pcn.items():
        variant = {'no_bn': 'P0', 'bn_frozen': 'PB-F', 'bn_recal': 'PB-R'}[mode]
        values[dataset, 'WRN_' + size, 'multiplicative', level, variant, solver] = statistics.mean(trials)
    for (family, dataset, size, policy, level), trials in wrn.items():
        if family in SELECTED:
            variant = family + ('-F' if policy == 'frozen' else '-R')
            values[dataset, 'WRN_' + size, 'multiplicative', level, variant, 'wrn'] = statistics.mean(trials)
    grids = {'max_additive': tuple(i / 100 for i in range(0, 11) if i / 100 <= max_additive),
             'multiplicative': tuple(i / 100 for i in range(0, 101, 10) if i / 100 <= max_multiplicative)}
    require(grids['max_additive'][-1] == max_additive and grids['multiplicative'][-1] == max_multiplicative,
            'Limits must be present on the recorded grids')
    return values, grids, sources | {adaptive, euler, reference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-additive', type=float, default=.08)
    parser.add_argument('--max-multiplicative', type=float,
                        help='Default: 0.80 for combined figures, 0.70 otherwise')
    parser.add_argument('--output-dir', type=Path, default=EVIDENCE / 'plots/pcn_avg_paper_ranges')
    parser.add_argument('--panels-only', action='store_true',
                        help='Generate four-architecture panels and a separate legend; leave individual PDFs unchanged')
    parser.add_argument('--combined-only', action='store_true',
                        help='Generate two-row, two-dataset combined figures with an integrated legend')
    parser.add_argument('--euler-only', action='store_true',
                        help='New folders: Euler-only Boundary-BN/recal WRNs and no-BN/frozen WRNs')
    parser.add_argument('--group', help='Regenerate only this comparison folder, leaving others unchanged')
    args = parser.parse_args()
    if args.max_multiplicative is None:
        args.max_multiplicative = .80 if args.combined_only else .70
    values, grids, sources = collect(args.max_additive, args.max_multiplicative)
    if args.combined_only:
        grids = {condition: tuple(level for level in levels
                                 if round(level * 100) % step == 0)
                 for condition, levels, step in (
                     ('max_additive', grids['max_additive'], 2),
                     ('multiplicative', grids['multiplicative'], 20))}
    specs = [('no_bn_vs_frozen_bn', 'P0', 'F'),
             ('no_bn_vs_recal_bn', 'P0', 'R'),
             ('boundary_bn_recal_vs_recal_bn', 'PB-R', 'R')]
    prefix = 'euler_only_' if args.euler_only else ''
    if args.euler_only:
        specs = [(folder + '_euler_only', pcn, policy) for folder, pcn, policy in specs
                 if folder != 'no_bn_vs_recal_bn']
    if args.group:
        specs = [spec for spec in specs if spec[0] == args.group]
        require(bool(specs), f'Unknown comparison folder: {args.group}')
        prefix = args.group + '_'
    labels = {'W0': 'std_BN_wd5e-4_lr1e-1_fd0',
              'R7': 'avgMain_BN_wd1e-3_lr1e-1_fd0p25',
              'R14': 'maxMain_BN_wd1e-3_lr1e-1_fd0p25'}
    legend_labels = {'W0': 'WRN', 'R7': 'WRN-AvgPool', 'R14': 'WRN-MaxPool'}
    rows, tasks = [], []
    # Resolve every required cell before writing any output.
    for (folder, pcn, policy), dataset, size, condition in itertools.product(specs, DATASETS, SIZES, grids):
        curves = [(pcn, 'adaptive', 'PCN-TC'), (pcn, 'euler5', 'PCN-Euler')]
        if args.euler_only:
            curves = [curves[1]]
        curves += [(f + '-' + policy, 'wrn', legend_labels[f]) for f in SELECTED]
        if folder in ('no_bn_vs_frozen_bn_euler_only', 'boundary_bn_recal_vs_recal_bn_euler_only'):
            curves = [(variant, solver, 'D-PCN' if solver == 'euler5' else label)
                      for variant, solver, label in curves if not variant.startswith('R14-')]
        series = []
        for variant, solver, label in curves:
            ys = []
            for level in grids[condition]:
                key = dataset, 'WRN_' + size, condition, level, variant, solver
                require(key in values, f'Missing recorded value: {key}')
                ys.append(values[key])
                rows.append(dict(plot_group=folder, dataset=dataset, architecture='WRN_' + size,
                                 mismatch_type=condition, level=level, variant=variant,
                                 solver=solver, label=label, accuracy=values[key]))
            series.append((label, ys))
        tasks.append((folder, dataset, size, condition, series))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.labelsize': 9, 'axes.titlesize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 8, 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'axes.linewidth': .6})
    styles = [('#1565c0', '-', 'o'), ('#42a5f5', '--', 'o'),
              ('#b71c1c', '-', 's'), ('#ef5350', '--', 'D'), ('#ad1457', ':', 'v')]
    if args.euler_only:
        styles = [('#1565c0', '-', 'o'), *styles[2:]]
    if args.combined_only:
        plot_combined(args.output_dir, tasks, grids, styles, prefix)
        return
    if args.panels_only:
        plot_panels(args.output_dir, tasks, grids, styles, prefix)
        return
    paths = []
    for folder, dataset, size, condition, series in tasks:
        fig, ax = plt.subplots(figsize=(6, 4))
        for (label, ys), (color, style, marker) in zip(series, styles):
            ax.plot(grids[condition], ys, label=label, color=color, linestyle=style,
                    marker=marker, linewidth=1.3, markersize=3.5, markevery=1)
        padding = .025 * grids[condition][-1]
        ax.set(xlabel=condition.replace('_', ' ').capitalize() + ' mismatch level',
               ylabel='Test accuracy (%)', ylim=(0, 100),
               xlim=(-padding, grids[condition][-1] + padding),
               title=f'{dataset.upper()} / WRN-{size.replace("_", "-")}')
        ax.set_axisbelow(True)
        ax.set_xticks(grids[condition])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis='x', labelrotation=0, pad=1)
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 0
        ax.grid(which='major', color='#dddddd', linewidth=.5)
        ax.legend(loc='best', frameon=True, facecolor='white',
                  edgecolor='none', framealpha=.9)
        fig.tight_layout()
        path = args.output_dir / folder / f'{dataset}_WRN_{size}_{condition}.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        paths.append(str(path.relative_to(args.output_dir)))
    with (args.output_dir / (prefix + 'plot_values.csv')).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / (prefix + 'manifest.json')).write_text(json.dumps(dict(
        grids=grids, wrns=labels, plots=paths, sources={str(p): sha256(p) for p in sorted(sources)},
        generator_sha256=sha256(Path(__file__))), indent=2) + '\n')
    (args.output_dir / (prefix + 'README.md')).write_text(
        '# AvgPool PCNs versus standard, AvgPool-main and MaxPool-main WRNs\n\n'
        +
        ('Euler-5 only, shown as a solid blue line. ' if args.euler_only else
         'Individual adaptive and Euler-5 curves only; no best-of-two curve. ')
        +
        'PCN-TC denotes adaptive integration; PCN-Euler denotes five-step Euler. '
        'Curves show mean accuracy; uncertainty bands remain disabled. '
        'Multiplicative levels are spaced by 0.1 and max-additive levels by 0.01; every point has a marker. '
        'BN policies are identified by the subfolder; full WRN recipes remain in manifest.json. '
        'Max-additive and multiplicative limits are ' + str(args.max_additive) + ' and ' + str(args.max_multiplicative) + '.\n\n'
        + '\n'.join('- [' + p + '](' + p + ')' for p in paths)
        + '\n\nReproduce: `python -m baseline.plot_pcn_paper_ranges'
        + (' --euler-only' if args.euler_only else '') + '`\n')
    print(f'{len(paths)} PDFs; {len(rows)} plotted values. Output: {args.output_dir}')


if __name__ == '__main__':
    main()
