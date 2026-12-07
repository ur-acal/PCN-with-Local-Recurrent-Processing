"""Reproduce analog-head cascode/1022 PCN96 versus WRN27 comparison figures.

Only reads completed trial CSVs/logs; writes figures and provenance below the
requested output directory. Existing plotting styles and percentile fitting are
reused, without changing training/evaluation code or historical plot defaults.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import plot_mc45_summary_figures as style
from diagnostic_scripts.plot_mc45_descending_percentiles import (
    load_corner_means,
)

CORNERS = [f"{p}_V{v}_T{t}" for p in style.PROCESS_ORDER
           for v in range(3) for t in range(3)]
COLORS = {"PCN": "#3569A8", "WRN": "#a50f15"}


def unique(pattern):
    paths = sorted(ROOT.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one source for {pattern}: {paths}")
    return paths[0]


def read_trials(path, count):
    groups = {corner: [] for corner in CORNERS}
    seen = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            corner, index = row["corner"], int(row["trial_index"])
            value = float(row["accuracy"])
            key = (corner, index)
            if corner not in groups or key in seen or not np.isfinite(value):
                raise ValueError(f"Invalid/duplicate trial {key}: {path}")
            if not 0 <= value <= 100:
                raise ValueError(f"Invalid accuracy: {path}")
            seen.add(key)
            groups[corner].append((index, value))
    results = {}
    for corner, rows in groups.items():
        rows.sort()
        if [index for index, _ in rows] != list(range(count)):
            raise ValueError(f"Incomplete trials: {path}, {corner}")
        values = np.array([value for _, value in rows])
        results[corner] = {"mean": float(values.mean()),
                           "std": float(values.std(ddof=0))}
    return results, groups


def pt_from_log(job, expected_tag):
    name = f"logs/slurm_jobs/slurm_{job}.out"
    path = ROOT / name
    if path.is_file():
        text, source = path.read_text(), str(path)
    else:
        archive = ROOT / "results/toggle_cascode_cu_1022_relu.tar.gz"
        with tarfile.open(archive) as stream:
            text = stream.extractfile(name).read().decode()
        source = f"{archive}::{name}"
    blocks = re.findall(r"----- Train finished,.*?(?=----- Train finished,|\Z)",
                        text, flags=re.S)
    for block in blocks:
        match = re.search(r"----- Final (?:acc|top1): ([0-9.]+)[^\n]*"
                          r"Final epoch: 300", block)
        checkpoint = re.search(r"----- Model path: (\S+)", block)
        if match and checkpoint and expected_tag in checkpoint.group(1):
            return {"accuracy": 100 * float(match.group(1)), "log": source,
                    "checkpoint": checkpoint.group(1), "epoch": 300}
    raise ValueError(f"Missing matching final PT result: {name}, {expected_tag}")


def sources():
    data, pretrained = {}, {}
    jobs = {("CiFAIR", 10, "PCN"): 2268236,
            ("CiFAIR", 100, "PCN"): 2268237,
            ("CiFAIR", 10, "WRN"): 2268235,
            ("CiFAIR", 100, "WRN"): 2268234,
            ("CIFAR", 10, "PCN"): 2342478,
            ("CIFAR", 100, "PCN"): 2342477,
            ("CIFAR", 10, "WRN"): 2342473,
            ("CIFAR", 100, "WRN"): 2342474}
    for dataset in ("CiFAIR", "CIFAR"):
        for classes in (10, 100):
            for model, arch in (("PCN", "pcn96"), ("WRN", "wrn27")):
                tag = (f"C{classes}_rgb_{arch}_cas1022_analog_MC45_20261110"
                       if dataset == "CIFAR" else
                       f"C{classes}_{arch}_cas1022_analog_MC45_20261101")
                key = (dataset, classes, model)
                pretrained[key] = pt_from_log(jobs[key], tag)
                for recal in ((False, True) if model == "WRN" else (False,)):
                    if model == "PCN":
                        path = unique(f"logs/{tag}_PCNet*/evals/*/post_ft/*/corner_trials.csv")
                    else:
                        suffix = "_bnrecal" if recal else ""
                        path = unique(f"results/{tag}_mc45{suffix}/corner_trials.csv")
                    data[(*key, "full", recal)] = (path, *read_trials(path, 10))
                    if dataset == "CiFAIR":
                        suffix = "_bnrecal" if recal else ""
                        path = unique(f"results/C{classes}_{arch}_s66_r42_noFastSpin_"
                                      f"20261114_031811_mc45{suffix}/corner_trials.csv")
                        data[(*key, "single", recal)] = (path, *read_trials(path, 1))
    return data, pretrained


def save_pair(fig, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf",):
        fig.savefig(folder / f"{stem}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def align_fp_axes(ax):
    """Typography/grid shared by the robustness FP and percentile figures."""
    ax.set_facecolor("#f2f2f2")
    ax.tick_params(axis="both", labelsize=10)
    ax.tick_params(axis="x", pad=1)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.6)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_fontsize(13)
        label.set_fontweight("bold")
    ax.yaxis.labelpad = 0
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d9d9", linewidth=.5, alpha=1)


def paired_violin(pcn, wrn, folder, title, fp_style=False, stem="paired_violin"):
    fig, ax = plt.subplots(figsize=(7.0, 5.2), layout="constrained")
    arrays = []
    palette = {"PCN": "#1565c0", "WRN": "#b71c1c"} if fp_style else COLORS
    for position, model, results in ((1, "PCN", pcn), (2, "WRN", wrn)):
        values = np.array([results[c]["mean"] for c in CORNERS])
        arrays.append(values)
        body = ax.violinplot([values], positions=[position], widths=.72,
                             showmeans=False, showmedians=False,
                             showextrema=False)["bodies"][0]
        body.set_facecolor(palette[model])
        body.set_edgecolor(palette[model])
        body.set_alpha(.25)
        offsets = style.deterministic_fixed_bin_offsets(
            body, position, values, style.DEFAULT_DOT_BINS)
        ordinary = np.array(CORNERS) != "TT_V1_T1"
        ax.scatter(position + offsets[ordinary], values[ordinary], s=25,
                   color=palette[model], alpha=.72, edgecolors="white",
                   linewidths=.35, zorder=3)
        idx = CORNERS.index("TT_V1_T1")
        ax.scatter(position + offsets[idx], values[idx], s=105, marker="*",
                   color=style.HIGHLIGHT_COLOR, edgecolors=style.HIGHLIGHT_EDGE_COLOR,
                   linewidths=.7, zorder=6)
        mean, std = values.mean(), values.std(ddof=0)
        ax.hlines(mean, position - .38, position + .38,
                  color=style.SUMMARY_COLOR, linestyle=(0, (5, 3)), linewidth=1)
        ax.vlines(position, mean - std, mean + std,
                  color=style.SUMMARY_COLOR, linewidth=1)
        ax.hlines([mean - std, mean + std], position - .035, position + .035,
                  color=style.SUMMARY_COLOR, linewidth=1)
        ax.annotate(f"Mean {mean:.2f}%", (position + .38, mean),
                    xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9)
    values = np.concatenate(arrays)
    margin = max(.6, .08 * np.ptp(values))
    ax.set(xlim=(.5, 2.5), ylim=(max(0, values.min()-margin),
                                min(100, values.max()+margin)),
           ylabel="Corner mean accuracy (%)", title=title)
    ax.set_xticks([1, 2], ["PCN96", "WRN*"])
    ax.grid(axis="y", alpha=.22)
    handles = [Line2D([], [], linestyle="", marker="*", markersize=11,
                              color=style.HIGHLIGHT_COLOR,
                              markeredgecolor=style.HIGHLIGHT_EDGE_COLOR,
                              label="TT_V1_T1 corner")]
    if fp_style:
        handles = [Line2D([], [], color=palette[m], linewidth=1.3, label=label)
                   for m, label in (("PCN", "PCN96"), ("WRN", "WRN*"))] + handles
        align_fp_axes(ax)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=5)
    legend = ax.legend(handles=handles, loc="lower left", fontsize=10 if fp_style else 9,
                       frameon=True, fancybox=False, facecolor="white",
                       edgecolor="black", framealpha=1, handlelength=2,
                       handletextpad=.5)
    legend.get_frame().set_linewidth(.6)
    save_pair(fig, folder, stem)


def pvt_errorbars(results, trials, folder, stem, title, limits,
                  fp_style=False, text_only=False, model_label=None):
    """Same five-panel PVT layout; omit unrequested baseline reference lines."""
    fig, axes = style._create_pvt_axes("horizontal", height_scale=1.2)
    for process, ax in zip(style.PROCESS_ORDER, axes):
        for temperature, label, offset, color in zip(
                style.TEMPERATURE_ORDER, style.TEMPERATURE_LABELS,
                (-.18, 0, .18), style.TEMPERATURE_COLORS):
            corners = [f"{process}_{v}_{temperature}" for v in style.VOLTAGE_ORDER]
            positions = np.arange(3) + offset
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
        ax.xaxis.labelpad = 12
        ax.grid(axis="y", alpha=.22)
        if fp_style:
            align_fp_axes(ax)
    axes[0].set_ylabel("Accuracy (%)")
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    if fp_style:
        align_fp_axes(axes[0])
    legend = fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                        ncols=3, frameon=fp_style, bbox_to_anchor=(.5, .97),
                        fontsize=10 if fp_style else None,
                        title=model_label if fp_style else None,
                        fancybox=False, facecolor="white", edgecolor="black",
                        framealpha=1)
    if fp_style:
        legend.get_frame().set_linewidth(.6)
        legend.get_title().set_fontsize(10)
    fig.suptitle(title, y=1.025, fontsize=13 if fp_style else 12,
                 fontweight="bold" if fp_style else "normal")
    fig.subplots_adjust(top=.86, bottom=.19, left=.055, right=.99, wspace=0)
    folder.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf",):
        fig.savefig(folder / f"{stem}.{fmt}", dpi=220, bbox_inches="tight")
    if text_only:
        plt.close(fig)
        return
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(
        plt.rcParams["savefig.pad_inches"])
    for legend in list(fig.legends):
        legend.remove()
    from matplotlib.text import Text
    for text in fig.findobj(match=Text):
        text.set_visible(False)
    for fmt in ("pdf",):
        fig.savefig(folder / f"{stem}_no_text.{fmt}", dpi=220, bbox_inches=bbox)
    plt.close(fig)


def add_connector_break(ax, start, end, color):
    """One slanted wavy omission mark with a centered ellipsis."""
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.patches import Circle, Polygon

    first, last = ax.transData.transform([start, end])
    tangent = last - first
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    # Tilt the crossing strokes slightly rather than using a perpendicular cut.
    cross = .94 * normal + .342 * tangent
    center = np.array([7., 7.])
    area = DrawingArea(14, 14, 0, 0)
    corners = [center + a*tangent + b*normal
               for a, b in ((-2.8, -4.7), (2.8, -4.7),
                            (2.8, 4.7), (-2.8, 4.7))]
    area.add_artist(Polygon(corners, facecolor=ax.get_facecolor(), edgecolor="none"))
    for limits in ((-4.3, -1.45), (1.45, 4.3)):
        s = np.linspace(*limits, 40)
        points = (center[:, None] + cross[:, None]*s
                  + tangent[:, None]*(.55*np.sin(np.pi*s/3.5)))
        area.add_artist(Line2D(points[0], points[1], color=color,
                               linewidth=.9, solid_capstyle="round"))
    for offset in (-.85, 0, .85):
        area.add_artist(Circle(center + cross*offset, radius=.22,
                               facecolor=color, edgecolor="none"))
    middle = .5 * (np.array(start) + np.array(end))
    artist = AnnotationBbox(area, middle, xycoords="data", frameon=False,
                           pad=0, box_alignment=(.5, .5), annotation_clip=False)
    artist.set_zorder(3.5)  # Keep the baseline/percentile dots above the cuts.
    ax.add_artist(artist)


def plot_styled_percentiles(series, folder, ideals, reference, title, marker_count,
                            connector_break=False, neutral_connector=False):
    """Percentile curves and baseline dots using the FP paper's axis styling."""
    folder.mkdir(parents=True, exist_ok=True)
    scale = 1.0 if reference is None else 100.0 / reference
    ranks = np.arange(1, 46) * 100.0 / 45
    grid = np.linspace(ranks[0], 100, 2001)
    ranked, metadata, marker_rows, connectors = [], [], [], []
    marker_x = np.linspace(ranks[0], 100, marker_count)
    settings = {"font.family": "DejaVu Sans", "font.size": 10,
                "axes.linewidth": .6, "pdf.fonttype": 42,
                "axes.spines.top": True, "axes.spines.right": True}
    with plt.rc_context(settings):
        fig, ax = plt.subplots(figsize=(8.2, 5.1), layout="constrained")
        for spec in series:
            means, trials = load_corner_means(spec["directory"])
            ordered = sorted(means.items(), key=lambda pair: (-pair[1], pair[0]))
            values = np.array([v for _, v in ordered]) * scale
            fit = PchipInterpolator(ranks, values, extrapolate=False)
            assert np.all(np.diff(fit(grid)) <= 1e-9)
            assert np.allclose(fit(ranks), values, atol=1e-10)
            ideal = ideals[spec["model"]] * scale
            if ideal < values[0]:
                raise ValueError(f"Ideal below highest corner: {spec['label']}")
            # Preserve the separate 0% PT anchor and all 45 fitted observations.
            x = grid if neutral_connector else np.concatenate(([0], grid))
            y = fit(grid) if neutral_connector else np.concatenate(([ideal], fit(grid)))
            ax.plot(x, y, label=spec["label"], color=spec["color"],
                    linestyle=spec["linestyle"], linewidth=1.3)
            if neutral_connector:
                ax.plot([0, ranks[0]], [ideal, values[0]], color="#000000",
                        linestyle=":", linewidth=1.3, zorder=1.5)
            connectors.append(((0, ideal), (ranks[0], values[0]), spec["color"]))
            ax.scatter(marker_x, fit(marker_x), color=spec["color"], s=23,
                       edgecolors="white", linewidths=.35, zorder=4,
                       clip_on=False)
            ax.scatter([0], [ideal], facecolors="white", edgecolors=spec["color"],
                       s=26, linewidths=1.1, zorder=5, clip_on=False)
            marker_rows.append([spec["label"], "ideal", 0, ideal])
            marker_rows.extend([spec["label"], "percentile", float(x), float(y)]
                               for x, y in zip(marker_x, fit(marker_x)))
            ranked.extend([spec["label"], i+1, f"{ranks[i]:.8f}", c,
                           f"{v*scale:.4f}"] for i, (c, v) in enumerate(ordered))
            metadata.append(dict(label=spec["label"], source=str(spec["directory"]),
                                 corners=45, trials_per_corner=trials,
                                 ideal_accuracy_percent=ideal/scale,
                                 mean_accuracy_percent=float(values.mean()/scale),
                                 plotted_ideal=ideal, plotted_mean=float(values.mean()),
                                 color=spec["color"], linestyle=spec["linestyle"],
                                 marker="o"))
        upper = max(70, np.ceil(max(ideals.values())/10)*10)
        ax.set(xlim=(0, 100), ylim=(0, upper if reference is None else 102),
               facecolor="#f2f2f2")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=5)
        ax.set_xlabel("Corner percentile (%)", fontsize=13, fontweight="bold", labelpad=2)
        ax.set_ylabel("Accuracy (%)" if reference is None else "Relative Accuracy",
                      fontsize=13, fontweight="bold", labelpad=0)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        if reference is not None:
            ax.set_yticks(np.arange(0, 101, 10))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(axis="both", labelsize=10)
        ax.tick_params(axis="x", pad=1)
        ax.set_axisbelow(True)
        ax.grid(which="major", color="#d9d9d9", linewidth=.5)
        legend = ax.legend(loc="best", ncols=2, fontsize=10, frameon=True,
                           fancybox=False, facecolor="white", edgecolor="black",
                           framealpha=1, handlelength=2, handletextpad=.5)
        legend.get_frame().set_linewidth(.6)
        ax.text(.5, -.18, "Corners ranked highest to lowest; 0% marks pretrained accuracy.",
                transform=ax.transAxes, ha="center", fontsize=8)
        stem = f"descending_corner_percentiles_{marker_count}_dots"
        if connector_break:
            fig.canvas.draw()
            # Fix the resolved layout before adding fixed-point overlay glyphs.
            fig.set_layout_engine("none")
            for start, end, color in connectors:
                add_connector_break(ax, start, end, color)
            stem += "_wavy_break"
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
    column = "accuracy_percent" if reference is None else "relative_accuracy_percent"
    with (folder / "ranked_corner_means.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "rank", "percentile", "corner", column])
        writer.writerows(ranked)
    with (folder / f"{stem}_markers.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "point_type", "percentile", column])
        writer.writerows(marker_rows)
    (folder / "plot_sources.json").write_text(json.dumps(dict(
        dataset=title, percentile_definition="rank / 45 * 100; rank 1 is highest",
        interpolation="monotonic PCHIP through all 45 means; separate PT anchor",
        style_reference="ScAN-PCN-mismatch_analysis/baseline/plot_pcn_paper_ranges.py",
        baseline_connector_omission_symbol=connector_break,
        baseline_connector_style=(dict(color="#000000", linestyle=":", linewidth=1.3)
                                  if neutral_connector else "curve style"),
        percentile_marker_counts=[10, 15], additional_ideal_marker=True,
        relative_accuracy_reference_percent=reference, series=metadata), indent=2) + "\n")
    # Retire only this package's superseded marker-free figure.
    (folder / "descending_corner_percentiles.pdf").unlink(missing_ok=True)


def generate(output, percentiles_only=False):
    data, pretrained = sources()
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    manifest, relative = [], []
    for (dataset, classes, model, bank, recal), (path, results, trials) in data.items():
        means = np.array([results[c]["mean"] for c in CORNERS])
        manifest.append(dict(dataset=f"{dataset}-{classes}", model=model,
                             training=bank, bn_recal=recal, source=str(path),
                             trials_per_corner=len(trials[CORNERS[0]]),
                             mean=float(means.mean()), min=float(means.min()),
                             max=float(means.max()), corner_sd=float(means.std()),
                             fast_noise_and_spin=(bank == "full")))
    datasets_to_plot = () if percentiles_only else ("CiFAIR", "CIFAR")
    for dataset in datasets_to_plot:
        for classes in (10, 100):
            for bank in (("full", "single") if dataset == "CiFAIR" else ("full",)):
                pcn = data[(dataset, classes, "PCN", bank, False)]
                folder = output / f"{dataset}{classes}" / bank
                for recal in (False, True):
                    wrn = data[(dataset, classes, "WRN", bank, recal)]
                    variant = "bnrecal" if recal else "no_bnrecal"
                    description = "full-bank FT" if bank == "full" else "single-curve FT; fast noise/spin off"
                    title = f"{dataset}-{classes}: {description}"
                    title += "\nWRN with BN recalibration" if recal else "\nWRN without BN recalibration"
                    paired_violin(pcn[1], wrn[1], folder / variant, title)
                for model in ("PCN", "WRN"):
                    for recal in ((False, True) if model == "WRN" else (False,)):
                        _, results, trials = data[(dataset, classes, model, bank, recal)]
                        all_values = [v for rows in trials.values() for _, v in rows]
                        spread = max(all_values) - min(all_values)
                        margin = max(.5, .05 * spread)
                        limits = (max(0, min(all_values)-margin), min(100, max(all_values)+margin))
                        stem = f"{model}_pvt_errorbars" + ("_bnrecal" if recal else "")
                        title = f"{dataset}-{classes}: {model}{' + BN recal' if recal else ''}, {bank}-bank FT"
                        pvt_errorbars(results, trials, folder / "errorbars", stem, title, limits)
    for classes in (10, 100):
        dataset = "CiFAIR"
        ideals = {m: pretrained[(dataset, classes, m)]["accuracy"] for m in ("PCN", "WRN")}
        for recal in (False, True):
            variant = "bnrecal" if recal else "no_bnrecal"
            specs = [
                ("PCN adapted", "PCN", "full", "#1565c0", "-"),
                ("WRN* adapted", "WRN", "full", "#b71c1c", "-"),
                ("PCN raw", "PCN", "single", "#42a5f5", "--"),
                ("WRN* raw", "WRN", "single", "#ef5350", "--"),
            ]
            series = []
            for label, model, bank, color, linestyle in specs:
                path, results, _ = data[(dataset, classes, model, bank, recal if model == "WRN" else False)]
                series.append(dict(label=label, model=model, color=color,
                                   linestyle=linestyle, directory=path.parent))
                relative.append(dict(dataset=f"CiFAIR-{classes}", bn_recal=recal,
                                     curve=label, mean_accuracy=float(np.mean([r["mean"] for r in results.values()])),
                                     wrn_pretrained_accuracy=ideals["WRN"],
                                     mean_relative_accuracy=float(np.mean([r["mean"] for r in results.values()])) / ideals["WRN"] * 100))
            for mode in ("absolute", "relative"):
                for marker_count in (10, 15):
                    plot_styled_percentiles(
                        series, output / f"CiFAIR{classes}" / "percentiles" / variant / mode,
                        ideals=ideals, reference=ideals["WRN"] if mode == "relative" else None,
                        title=f"CiFAIR-{classes}", marker_count=marker_count)
    with (output / "relative_accuracy_means.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(relative[0]))
        writer.writeheader()
        writer.writerows(relative)
    meta = dict(
        setting="Analog heads; cascode couplers; 1022 ReLU",
        caveat="Singleton FT and MC45 both disable spin variation, summing-current noise and coupler noise; full-bank runs enable them. DTC remains on in MC45.",
        raw_label="Single-curve hardware fine-tuning, NOT an untouched pretrained model",
        errorbars="Mean +/- population SD of trials within each corner; one-trial bars have zero SD, not measured uncertainty",
        violin="45 corner means; central bar is mean +/- population SD across corners",
        relative_definition="100 * corner accuracy / corresponding analog WRN final pretrained accuracy",
        pretrained={f"{d}{c}_{m}": v for (d, c, m), v in pretrained.items()},
        series=manifest)
    (output / "sources.json").write_text(json.dumps(meta, indent=2) + "\n")
    lines = ["# Analog-head cascode / 1022 comparison plots", "", meta["caveat"], "",
             "Raw = singleton fine-tuned, not untrained. All accuracies are percentages.", ""]
    for path in sorted(output.rglob("*.pdf")):
        rel = path.relative_to(output)
        lines.append(f"- [{rel}]({rel})")
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Generated {len(list(output.rglob('*.pdf')))} PDFs under {output}")
    print(json.dumps(relative, indent=2))


def presentation_bundle(output):
    """Flat, PDF-only full-bank comparison plus two relative percentile plots."""
    data, pretrained = sources()
    output.mkdir(parents=True, exist_ok=True)
    pdfs = []
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        for dataset in ("CIFAR", "CiFAIR"):
            for classes in (10, 100):
                pcn = data[(dataset, classes, "PCN", "full", False)]
                wrn = data[(dataset, classes, "WRN", "full", False)]
                prefix = f"{dataset}{classes}"
                stem = f"{prefix}_PCN96_WRN_violin"
                paired_violin(pcn[1], wrn[1], output, f"{dataset}-{classes}",
                              fp_style=True, stem=stem)
                pdfs.append(output / f"{stem}.pdf")
                for model, entry in (("PCN96", pcn), ("WRN*", wrn)):
                    values = [v for rows in entry[2].values() for _, v in rows]
                    margin = max(.5, .05 * (max(values)-min(values)))
                    limits = (max(0, min(values)-margin), min(100, max(values)+margin))
                    stem = f"{prefix}_{model.replace('*', '')}_errorbars"
                    pvt_errorbars(entry[1], entry[2], output, stem,
                                  f"{dataset}-{classes}: {model}", limits,
                                  fp_style=True, text_only=True, model_label=model)
                    pdfs.append(output / f"{stem}.pdf")
        for classes in (10, 100):
            ideals = {m: pretrained[("CiFAIR", classes, m)]["accuracy"] for m in ("PCN", "WRN")}
            specs = [("PCN adapted", "PCN", "full", "#1565c0", "-"),
                     ("WRN* adapted", "WRN", "full", "#b71c1c", "-"),
                     ("PCN raw", "PCN", "single", "#42a5f5", "--"),
                     ("WRN* raw", "WRN", "single", "#ef5350", "--")]
            series = [dict(label=label, model=model, color=color, linestyle=line,
                           directory=data[("CiFAIR", classes, model, bank, False)][0].parent)
                      for label, model, bank, color, line in specs]
            with tempfile.TemporaryDirectory(prefix="presentation-percentile-") as temp:
                folder = Path(temp)
                plot_styled_percentiles(series, folder, ideals, ideals["WRN"],
                                        f"CiFAIR-{classes}", 10, neutral_connector=True)
                destination = output / f"CiFAIR{classes}_relative_percentile_10dots.pdf"
                shutil.copyfile(folder / "descending_corner_percentiles_10_dots.pdf", destination)
                pdfs.append(destination)
    archive = output.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as stream:
        for pdf in pdfs:
            stream.add(pdf, arcname=pdf.name)
    print(f"{len(pdfs)} PDFs, all without BN recalibration: {output}")
    print(f"Flat PDF-only archive: {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/cascode_analog_pcn96_wrn27_plots_20261117")
    parser.add_argument("--percentiles-only", action="store_true",
                        help="Restyle percentiles without regenerating violin/error-bar figures")
    parser.add_argument("--presentation-folder", type=Path,
                        help="Write 14 text-aligned no-BN-recal PDFs in one flat folder")
    args = parser.parse_args()
    if args.presentation_folder:
        presentation_bundle(args.presentation_folder.resolve())
    else:
        generate(args.output_dir.resolve(), percentiles_only=args.percentiles_only)
