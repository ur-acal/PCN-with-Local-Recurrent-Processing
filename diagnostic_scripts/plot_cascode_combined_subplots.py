"""Redraw cascode comparison data as real Matplotlib subplot figures."""
import json
import argparse
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator

from plot_cascode_analog_comparison import ROOT, sources, CORNERS, align_fp_axes
from scripts import plot_mc45_summary_figures as style

OUTPUT = ROOT / "results/cascode_analog_true_subplots_20261118"


def equal_label_gaps(fig, axes, gap_points=6, y_gap_points=None):
    """Set actual text-to-text gaps, accounting for tick-label glyph extents."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    y_gap_points = gap_points if y_gap_points is None else y_gap_points
    for _ in range(2):
        renderer = fig.canvas.get_renderer()
        for ax in axes:
            for direction in ("x", "y"):
                target = (gap_points if direction == "x" else y_gap_points)*fig.dpi/72
                axis = ax.xaxis if direction == "x" else ax.yaxis
                if not axis.label.get_visible() or not axis.label.get_text():
                    continue
                ticks = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text()]
                if not ticks:
                    continue
                boxes = [t.get_window_extent(renderer) for t in ticks]
                label = axis.label.get_window_extent(renderer)
                measured = (min(b.y0 for b in boxes)-label.y1 if direction == "x"
                            else min(b.x0 for b in boxes)-label.x1)
                axis.labelpad += (target-measured)*72/fig.dpi
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    measured_gaps = []
    for ax in axes:
        for direction, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            if not axis.label.get_visible() or not axis.label.get_text():
                continue
            boxes = [t.get_window_extent(renderer) for t in axis.get_ticklabels()
                     if t.get_visible() and t.get_text()]
            if not boxes:
                continue
            label = axis.label.get_window_extent(renderer)
            gap = (min(b.y0 for b in boxes)-label.y1 if direction == "x"
                   else min(b.x0 for b in boxes)-label.x1)*72/fig.dpi
            expected = gap_points if direction == "x" else y_gap_points
            assert abs(gap-expected) < .1, (direction, gap)
            measured_gaps.append(gap)
    return measured_gaps


def draw_pvt(axes, results, trials, limits, model, show_ylabel, process_order=None,
              font_delta=0):
    for process, ax in zip(process_order or style.PROCESS_ORDER, axes):
        for temperature, label, offset, color in zip(
                style.TEMPERATURE_ORDER, style.TEMPERATURE_LABELS,
                (-.18, 0, .18), style.TEMPERATURE_COLORS):
            corners = [f"{process}_{v}_{temperature}" for v in style.VOLTAGE_ORDER]
            positions = np.arange(3)+offset
            for x, corner in zip(positions, corners):
                values = [v for _, v in trials[corner]]
                ax.scatter(np.full(len(values), x), values, s=15, color=color,
                           alpha=.82, edgecolors="none", zorder=3)
            ax.errorbar(positions, [results[c]["mean"] for c in corners],
                        yerr=[results[c]["std"] for c in corners], fmt="_",
                        markersize=11, markeredgewidth=2, color=color,
                        elinewidth=1.6, capsize=4, capthick=1.6,
                        label=label if process == "TT" else None, zorder=4)
        ax.set_xticks(range(3), style.VOLTAGE_LABELS)
        ax.set(xlabel=process, xlim=(-.45, 2.45), ylim=limits)
        align_fp_axes(ax)
        ax.tick_params(axis="both", labelsize=13+font_delta)
        ax.xaxis.label.set_fontsize(13+font_delta)
        if ax != axes[0]:
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
    if show_ylabel:
        axes[0].set_ylabel("Accuracy (%)", fontsize=13+font_delta, fontweight="bold")


def errorbar_grid(data, recal=False, output_path=None, row_content_gap_points=None,
                  figure_size=(25, 11.8), process_order=None,
                  preserve_process_geometry=False, font_delta=0):
    process_order = tuple(process_order or style.PROCESS_ORDER)
    if len(set(process_order)) != len(process_order) or not set(process_order) <= set(style.PROCESS_ORDER):
        raise ValueError("Process selection must contain distinct supported corners")
    left, right, bottom, top = .055, .99, .07, .93
    available_width = right-left
    old_column_gap = available_width*.09/(2+.09)
    column_gap = old_column_gap/2
    gap_inches = column_gap*figure_size[0]
    reference_panel_width = (available_width*figure_size[0]-gap_inches)/10
    if preserve_process_geometry:
        # Remove panels, not their scale: keep physical margins, model gap,
        # process-panel dimensions and all text/marker sizes unchanged.
        left_margin = left*figure_size[0]
        right_margin = (1-right)*figure_size[0]
        width = left_margin+right_margin+gap_inches+2*len(process_order)*reference_panel_width
        figure_size = (width, figure_size[1])
        left, right = left_margin/width, 1-right_margin/width
        available_width = right-left
        column_gap = gap_inches/width
    fig = plt.figure(figsize=figure_size)
    wspace = 2*column_gap/(available_width-column_gap)
    row_gap = gap_inches/fig.get_figheight()
    hspace = 2*row_gap/(top-bottom-row_gap)
    outer = fig.add_gridspec(2, 2, left=left, right=right, bottom=bottom, top=top,
                            hspace=hspace, wspace=wspace)
    all_axes, dataset_ranges, panel_axes = [], {}, {}
    for row, classes in enumerate((10, 100)):
        entries = [data[("CiFAIR", classes, model, "full", recal if model == "WRN" else False)]
                   for model in ("PCN", "WRN")]
        # Include both observed trials and error-bar ends when choosing limits.
        bounds = []
        for _, results, trials in entries:
            values = [v for group in trials.values() for _, v in group]
            lows = [r["mean"]-r["std"] for r in results.values()]
            highs = [r["mean"]+r["std"] for r in results.values()]
            lo, hi = min(min(values), min(lows)), max(max(values), max(highs))
            margin = max(.5, .05*(hi-lo))
            bounds.append((lo-margin, hi+margin))
        # Use identical absolute limits for the PCN/WRN pair. Start from the
        # wider model range and extend only if necessary to include the other.
        limits = (max(0, min(lo for lo, _ in bounds)),
                  min(100, max(hi for _, hi in bounds)))
        dataset_ranges[classes] = limits
        for column, (model, entry) in enumerate(zip(("PCN", "WRN"), entries)):
            inner = outer[row, column].subgridspec(1, len(process_order), wspace=0)
            axes = [fig.add_subplot(inner[0, i]) for i in range(len(process_order))]
            panel_axes[row, column] = axes
            all_axes.extend(axes)
            draw_pvt(axes, entry[1], entry[2], limits,
                     "PCN" if model == "PCN" else "WRN",
                     column == 0, process_order=process_order, font_delta=font_delta)
            if column == 0:
                axes[0].set_ylabel(f"CiFAIR-{classes}\nAccuracy (%)",
                                   fontsize=13+font_delta, fontweight="bold")
    upper_left = panel_axes[0, 0][0]
    legend = upper_left.legend(loc="lower left", bbox_to_anchor=(.055, .055),
                               bbox_transform=upper_left.transAxes, borderaxespad=0,
                               fontsize=13+font_delta, frameon=True, fancybox=False,
                               facecolor="white", edgecolor="black", framealpha=1,
                               handlelength=2, handletextpad=.5, borderpad=.5)
    legend.get_frame().set_linewidth(.6)
    gaps = equal_label_gaps(fig, all_axes)
    visible_row_gap = None
    if row_content_gap_points is not None:
        renderer = fig.canvas.get_renderer()
        upper_axes = panel_axes[0, 0] + panel_axes[0, 1]
        lower_axes = panel_axes[1, 0] + panel_axes[1, 1]
        label_bottom = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in upper_axes)
        lower_top = max(ax.get_window_extent(renderer).y1 for ax in lower_axes)
        gap_delta = (row_content_gap_points*fig.dpi/72 - (label_bottom-lower_top))/fig.bbox.height
        # Keep the total height and outer edges fixed; enlarge the inter-row
        # gap symmetrically, changing both row heights by the same amount.
        for ax in upper_axes:
            box = ax.get_position()
            ax.set_position([box.x0, box.y0+gap_delta/2, box.width, box.height-gap_delta/2])
        for ax in lower_axes:
            box = ax.get_position()
            ax.set_position([box.x0, box.y0, box.width, box.height-gap_delta/2])
        gaps = equal_label_gaps(fig, all_axes)
        renderer = fig.canvas.get_renderer()
        visible_row_gap = (min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in upper_axes)
                           - max(ax.get_window_extent(renderer).y1 for ax in lower_axes))*72/fig.dpi
        assert abs(visible_row_gap-row_content_gap_points)<.1
    headers = []
    for column, model in enumerate(("PCN", "WRN")):
        left, right = panel_axes[0, column][0], panel_axes[0, column][-1]
        box = left.get_position()
        title = fig.text((box.x0+right.get_position().x1)/2,
                         box.y1+6/72/fig.get_figheight(), model,
                         ha="center", va="bottom", fontsize=13+font_delta, fontweight="bold")
        headers.append((title, left))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for title, ax in headers:
        actual = title.get_window_extent(renderer).y0-ax.get_window_extent(renderer).y1
        title.set_y(title.get_position()[1]+(6*fig.dpi/72-actual)/fig.bbox.height)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    header_gaps = [(title.get_window_extent(renderer).y0-ax.get_window_extent(renderer).y1)*72/fig.dpi
                   for title, ax in headers]
    assert all(abs(g-6)<.1 for g in header_gaps)
    actual_column_gap = (outer[0, 1].get_position(fig).x0-
                         outer[0, 0].get_position(fig).x1)*fig.get_figwidth()
    actual_row_gap = (panel_axes[0, 0][0].get_position().y0-
                      panel_axes[1, 0][0].get_position().y1)*fig.get_figheight()
    assert abs(actual_column_gap-gap_inches)<1e-10
    if row_content_gap_points is None:
        assert abs(actual_row_gap-gap_inches)<1e-10
    assert all(t.get_fontsize()==13+font_delta for t in legend.get_texts())
    for row in range(2):
        assert panel_axes[row, 0][0].get_ylim()==panel_axes[row, 1][0].get_ylim()
    process_sizes = [(ax.get_position().width*figure_size[0],
                      ax.get_position().height*figure_size[1]) for ax in all_axes]
    if preserve_process_geometry:
        assert all(abs(width-reference_panel_width)<1e-10 for width, _ in process_sizes)
    variant = "bnrecal" if recal else "no_bnrecal"
    path = (Path(output_path) if output_path is not None else
            OUTPUT / f"CiFAIR10_100_PCN_WRN_errorbars_2x2_{variant}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path, dict(dataset_y_limits=dataset_ranges,
                      layout="A: [PCN-10, WRN-10]; [PCN-100, WRN-100]",
                      bn_recal=recal, legend_count=1,
                      process_order=list(process_order),
                      process_panel_sizes_inches=process_sizes,
                      legend_fontsize=13+font_delta, figure_width_inches=figure_size[0],
                      figure_height_inches=figure_size[1],
                      old_column_gap_inches=2*gap_inches,
                      column_gap_inches=actual_column_gap, row_gap_inches=actual_row_gap,
                      visible_row_gap_points=visible_row_gap,
                      header_plot_gaps_points=header_gaps, label_tick_gaps_points=gaps)


def draw_percentiles(ax, data, pt, classes, recal, relative, x_max=100,
                     show_legend=True, legend_fontsize=10, legend_loc="best",
                     relative_tick_step=10, legend_columns=2, font_size=13):
    ref = pt[("CiFAIR", classes, "WRN")]["accuracy"]
    scale = 100/ref if relative else 1
    ranks = np.arange(1, 46)*100/45
    grid = np.linspace(ranks[0], 100, 2001)
    markers = np.linspace(ranks[0], 100, 10)
    series = [("PCN adapted", "PCN", "full", "#1565c0", "-"),
              ("WRN* adapted", "WRN", "full", "#b71c1c", "-"),
              ("PCN raw", "PCN", "single", "#42a5f5", "--"),
              ("WRN* raw", "WRN", "single", "#ef5350", "--")]
    for label, model, bank, color, line in series:
        _, results, _ = data[("CiFAIR", classes, model, bank, recal if model == "WRN" else False)]
        values = np.array(sorted((r["mean"] for r in results.values()), reverse=True))*scale
        fit = PchipInterpolator(ranks, values, extrapolate=False)
        assert np.allclose(fit(ranks), values)
        ideal = pt[("CiFAIR", classes, model)]["accuracy"]*scale
        ax.plot(grid, fit(grid), color=color, linestyle=line, linewidth=1.3, label=label)
        ax.plot([0, ranks[0]], [ideal, values[0]], color="black", linestyle=":",
                linewidth=1.3, zorder=1.5)
        ax.scatter(markers, fit(markers), color=color, s=23, edgecolors="white",
                   linewidths=.35, zorder=4, clip_on=False)
        ax.scatter([0], [ideal], facecolors="white", edgecolors=color, s=26,
                   linewidths=1.1, zorder=5, clip_on=False)
    upper = max(70, np.ceil(max(pt[("CiFAIR", classes, m)]["accuracy"]
                              for m in ("PCN", "WRN"))/10)*10)
    ax.set(xlim=(0, x_max), ylim=(0, 102 if relative else upper))
    ax.set_title(f"CiFAIR-{classes}", fontsize=font_size, fontweight="bold", pad=5)
    ax.set_xlabel("Corner percentile (%)", fontsize=font_size, fontweight="bold")
    ax.set_ylabel("Relative Accuracy" if relative else "Accuracy (%)",
                  fontsize=font_size, fontweight="bold")
    ax.set_xticks(np.arange(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    if relative:
        ax.set_yticks(np.arange(0, 101, relative_tick_step))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    align_fp_axes(ax)
    ax.tick_params(axis="both", labelsize=font_size)
    ax.xaxis.label.set_fontsize(font_size)
    ax.yaxis.label.set_fontsize(font_size)
    if show_legend:
        legend = ax.legend(loc=legend_loc, ncols=legend_columns, fontsize=legend_fontsize, frameon=True,
                           fancybox=False, facecolor="white", edgecolor="black",
                           framealpha=1, handlelength=2, handletextpad=.5)
        legend.get_frame().set_linewidth(.6)


def percentile_grid(data, pt, layout, recal, relative, single_legend=False,
                     right_padding=0, output_path=None, figure_size=None,
                     relative_tick_step=10, legend_columns=2, font_delta=0,
                     panel_gap_scale=1, y_label_gap_scale=1, trim_padding=.1,
                     right_tick_gap_scale=None, shared_y=False, touching_panels=False,
                     axis_label_fontsize=None):
    horizontal = layout == "horizontal"
    fig, axes = plt.subplots(1 if horizontal else 2, 2 if horizontal else 1,
                             figsize=figure_size or ((17, 5.8) if horizontal else (8.7, 11.6)),
                             layout="constrained", sharey=shared_y)
    axes = np.asarray(axes).ravel()
    for index, (ax, classes) in enumerate(zip(axes, (10, 100))):
        draw_percentiles(ax, data, pt, classes, recal, relative,
                         x_max=100+right_padding,
                         show_legend=not single_legend or index == 0,
                         legend_fontsize=(13 if single_legend else 10)+font_delta,
                         legend_loc="lower left" if single_legend else "best",
                         relative_tick_step=relative_tick_step, legend_columns=legend_columns,
                         font_size=13+font_delta)
        if axis_label_fontsize is not None:
            ax.xaxis.label.set_fontsize(axis_label_fontsize)
            ax.yaxis.label.set_fontsize(axis_label_fontsize)
    if horizontal:
        axes[1].set_ylabel("")
        if shared_y:
            axes[1].tick_params(axis="y", left=False, labelleft=False)
    gaps = equal_label_gaps(fig, axes, y_gap_points=6*y_label_gap_scale)
    gap_before = gap_after = None
    if horizontal and panel_gap_scale != 1:
        # Measure whitespace between the full decorated panels, not just the
        # axis frames: y-tick labels must not spill into the adjacent graph.
        renderer = fig.canvas.get_renderer()
        gap_before = (axes[1].get_tightbbox(renderer).x0-
                      axes[0].get_tightbbox(renderer).x1)/fig.bbox.width
        for _ in range(5):
            renderer = fig.canvas.get_renderer()
            current = (axes[1].get_tightbbox(renderer).x0-
                       axes[0].get_tightbbox(renderer).x1)/fig.bbox.width
            extra = (current-gap_before*panel_gap_scale)/2
            first, second = (ax.get_position() for ax in axes)
            axes[0].set_position([first.x0, first.y0, first.width+extra, first.height])
            axes[1].set_position([second.x0-extra, second.y0, second.width+extra, second.height])
            gaps = equal_label_gaps(fig, axes, y_gap_points=6*y_label_gap_scale)
        renderer = fig.canvas.get_renderer()
        gap_after = (axes[1].get_tightbbox(renderer).x0-
                     axes[0].get_tightbbox(renderer).x1)/fig.bbox.width
        assert abs(gap_after-gap_before*panel_gap_scale)<1e-6
    tick_gap_before = tick_gap_after = None
    if horizontal and touching_panels:
        first, second = (ax.get_position() for ax in axes)
        width = (second.x1-first.x0)/2
        axes[0].set_position([first.x0, first.y0, width, first.height])
        axes[1].set_position([first.x0+width, second.y0, width, second.height])
        # Keep the two different percentile tick labels legible at the seam.
        axes[0].get_xticklabels()[-1].set_ha("right")
        axes[1].get_xticklabels()[0].set_ha("left")
        gaps = equal_label_gaps(fig, axes, y_gap_points=6*y_label_gap_scale)
        assert abs(axes[0].get_position().x1-axes[1].get_position().x0)<1e-12
    if horizontal and right_tick_gap_scale is not None:
        if shared_y:
            raise ValueError("Right tick clearance applies only to separate y-axes")
        def tick_clearance():
            renderer = fig.canvas.get_renderer()
            tick_left = min(t.get_window_extent(renderer).x0
                            for t in axes[1].get_yticklabels() if t.get_visible())
            return (tick_left-axes[0].get_window_extent(renderer).x1)/fig.bbox.width
        tick_gap_before = tick_clearance()
        for _ in range(3):
            extra = (tick_clearance()-tick_gap_before*right_tick_gap_scale)/2
            first, second = (ax.get_position() for ax in axes)
            axes[0].set_position([first.x0, first.y0, first.width+extra, first.height])
            axes[1].set_position([second.x0-extra, second.y0, second.width+extra, second.height])
            gaps = equal_label_gaps(fig, axes, y_gap_points=6*y_label_gap_scale)
        tick_gap_after = tick_clearance()
        assert abs(tick_gap_after-tick_gap_before*right_tick_gap_scale)<1e-6
    if single_legend:
        assert sum(ax.get_legend() is not None for ax in axes) == 1
        assert all(t.get_fontsize() == 13+font_delta for t in axes[0].get_legend().get_texts())
    for ax in axes:
        assert ax.get_xlim() == (0, 100+right_padding)
        assert max(ax.get_xticks()) == 100
    variant = "bnrecal" if recal else "no_bnrecal"
    mode = "relative" if relative else "absolute"
    path = (Path(output_path) if output_path is not None else
            OUTPUT / f"CiFAIR10_100_percentiles_{layout}_{variant}_{mode}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=trim_padding)
    plt.close(fig)
    return path, dict(layout=layout, bn_recal=recal, accuracy=mode,
                      legend_count=1 if single_legend else 2,
                      legend_fontsize=(13 if single_legend else 10)+font_delta,
                      axis_fontsize=13+font_delta,
                      axis_label_fontsize=axis_label_fontsize or 13+font_delta,
                      panel_gap_before=gap_before, panel_gap_after=gap_after,
                      right_tick_gap_before=tick_gap_before, right_tick_gap_after=tick_gap_after,
                      shared_y=shared_y,
                      touching_panels=touching_panels,
                      axis_frame_gap=axes[1].get_position().x0-axes[0].get_position().x1 if horizontal else None,
                      y_label_gap_points=6*y_label_gap_scale, trim_padding_inches=trim_padding,
                      figure_size_inches=list(fig.get_size_inches()),
                      relative_tick_step=relative_tick_step,
                      x_limits=[0, 100+right_padding], max_labeled_percentile=100,
                      label_tick_gaps_points=gaps)


def main(errorbars_only=False, relative_pair_only=False):
    global OUTPUT
    if errorbars_only:
        OUTPUT = ROOT / "results/cascode_errorbars_2x2_20261118"
    elif relative_pair_only:
        OUTPUT = ROOT / "results/cascode_relative_percentile_pair_20261118"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    data, pt = sources()
    if relative_pair_only:
        files = [percentile_grid(data, pt, layout, False, True,
                                 single_legend=True, right_padding=100/45)
                 for layout in ("horizontal", "vertical")]
    else:
        files = [errorbar_grid(data, recal=False), errorbar_grid(data, recal=True)]
        for layout in (() if errorbars_only else ("horizontal", "vertical")):
            for recal in (False, True):
                for relative in (False, True):
                    files.append(percentile_grid(data, pt, layout, recal, relative))
    with tarfile.open(OUTPUT.with_suffix(".tar.gz"), "w:gz") as stream:
        for path, _ in files:
            stream.add(path, arcname=path.name)
    metadata = {path.name: details for path, details in files}
    metadata["method"] = "Redrawn from individual trial CSVs using Matplotlib subplots, not merged PDFs"
    if not relative_pair_only:
        metadata["errorbar_limits"] = "Layout A: dataset rows, PCN/WRN columns; identical absolute limits within each row"
    OUTPUT.with_suffix(".sources.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Generated {len(files)} vector PDFs in {OUTPUT}")
    print(OUTPUT.with_suffix(".tar.gz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--errorbars-only", action="store_true")
    group.add_argument("--relative-pair-only", action="store_true")
    args = parser.parse_args()
    main(args.errorbars_only, args.relative_pair_only)
