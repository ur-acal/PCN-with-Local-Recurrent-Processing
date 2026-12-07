#!/usr/bin/env python3
"""Plot structural FB/FF layouts from a trusted hardware-validation pickle.

One PDF per contiguous spatial/channel stage (pattern). Expansion layers belong
to their destination stage, not a separate pattern. Supports the exported dense
3x3, stride-one, same-padded PC convolutions on square feature maps, side >= 3.
No model forward, checkpoint mutation, or numerical weight filtering is used.
"""

import argparse
import math
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np
from scipy.sparse import csr_matrix


def structural_matrix(record):
    """Every stored CSR slot is a coupler, including zero-valued weights."""
    rows, cols = map(int, record["shape"])
    ptr = np.asarray(record["row_ptr"])
    idx = np.asarray(record["col_idx"])
    if (len(ptr) != rows + 1 or ptr[0] != 0 or ptr[-1] != len(idx)
            or len(idx) != len(record["val"]) or np.any(np.diff(ptr) < 0)
            or np.any(idx < 0) or np.any(idx >= cols)):
        raise ValueError("Invalid CSR export")
    return csr_matrix((np.ones(len(idx), dtype=np.uint8), idx, ptr),
                      shape=(rows, cols))


def inspect_layer(key, record):
    ff = structural_matrix(record["FF_mat"])
    fb = structural_matrix(record["FB_mat"])
    m, n = ff.shape
    if fb.shape != (n, m):
        raise ValueError(f"{key}: incompatible FF/FB shapes")
    # Same-padded 3x3 row degrees are 4*Cin, 6*Cin and 9*Cin.
    degrees = np.diff(ff.indptr)
    cin = int(np.gcd.reduce(degrees))
    if cin <= 0 or n % cin:
        raise ValueError(f"{key}: cannot infer convolution geometry")
    side = math.isqrt(n // cin)
    if side < 3 or side * side * cin != n or m % (side * side):
        raise ValueError(f"{key}: unsupported geometry; expected square 3x3 convolution")
    cout = m // (side * side)
    spatial_degree = np.full((side, side), 9, dtype=np.int64)
    spatial_degree[[0, -1], :] = 6
    spatial_degree[:, [0, -1]] = 6
    spatial_degree[np.ix_([0, side - 1], [0, side - 1])] = 4
    expected = np.tile(spatial_degree.ravel() * cin, cout)
    if not np.array_equal(degrees, expected):
        raise ValueError(f"{key}: topology is not supported dense same-padded 3x3")
    return dict(key=key, cin=cin, cout=cout, side=side, ff=ff, fb=fb)


def group_patterns(trial):
    layers = sorted((k for k in trial if k.startswith("layer_")),
                    key=lambda k: int(k.split("_")[-1]))
    if not layers:
        raise ValueError("No layer records found")
    groups = []
    for key in layers:
        layer = inspect_layer(key, trial[key])
        signature = (layer["cout"], layer["side"])
        if not groups or groups[-1][0] != signature:
            groups.append((signature, []))
        groups[-1][1].append(layer)
    return groups


def structural_extents(matrix):
    """Row left/right and column top endpoints, independent of stored values."""
    matrix = matrix.copy()
    matrix.sort_indices()
    left = np.full(matrix.shape[0], -1, dtype=int)
    right = left.copy()
    occupied = np.flatnonzero(np.diff(matrix.indptr))
    left[occupied] = matrix.indices[matrix.indptr[occupied]]
    right[occupied] = matrix.indices[matrix.indptr[occupied + 1] - 1]
    columns = matrix.tocsc()
    columns.sort_indices()
    top = np.full(matrix.shape[1], -1, dtype=int)
    occupied = np.flatnonzero(np.diff(columns.indptr))
    top[occupied] = columns.indices[columns.indptr[occupied]]
    return left, right, top


def draw_connections(fig, matrices, matrix_axes, vector_axes):
    """Draw every bus wire in figure coordinates, including the axes gaps."""
    ybox = vector_axes["y"].get_position()
    for side, matrix in matrices.items():
        box = matrix_axes[side].get_position()
        bottom = vector_axes[side].get_position()
        m, n = matrix.shape
        left, right, top = structural_extents(matrix)
        horizontal, vertical = [], []
        ends = left if side == "fb" else right
        for row in np.flatnonzero(ends >= 0):
            yy = box.y1 - (row + .5) / m * box.height
            xx = box.x0 + (ends[row] + .5) / n * box.width
            horizontal.append([(xx, yy),
                             (ybox.x0 if side == "fb" else ybox.x1, yy)])
        for col in np.flatnonzero(top >= 0):
            xx = box.x0 + (col + .5) / n * box.width
            yy = box.y1 - (top[col] + .5) / m * box.height
            vertical.append([(xx, yy), (xx, bottom.y1)])
        # FB receives y (horizontal) and produces z (vertical).
        # FF receives phi(z) (vertical) and produces y (horizontal).
        for segments, is_input in ((horizontal, side == "fb"),
                                   (vertical, side == "ff")):
            fig.add_artist(LineCollection(segments, transform=fig.transFigure,
                                         colors="#2166ac" if is_input else "#b2182b",
                                         linewidths=.12, alpha=.65, zorder=2))


def draw_couplers(ax, matrix):
    """Inset each structural slot by 0.18 cells on all sides: no touching."""
    coo = matrix.tocoo()
    centers = np.column_stack((coo.col, coo.row))
    offsets = np.array([[-.32, -.32], [.32, -.32],
                        [.32, .32], [-.32, .32]])
    ax.add_collection(PolyCollection(centers[:, None, :] + offsets[None, :, :],
                                     facecolors="black", edgecolors="none"))
    rows, cols = matrix.shape
    ax.set_xlim(-.5, cols - .5)
    ax.set_ylim(rows - .5, -.5)
    ax.set_aspect("auto")


def draw_page(pdf, number, members):
    # Prefer an equal-channel layer; expansion belongs to this pattern but its
    # rectangular input/output geometry should not define the representative.
    representative = next((x for x in members if x["cin"] == x["cout"]), members[0])
    ff, fb = representative["ff"], representative["fb"]
    m, n = ff.shape
    # Preserve the 64-spin pattern's size, enlarge denser patterns individually.
    scale = max(1., math.sqrt(max(m, n) / 64.))
    fig = plt.figure(figsize=(13 * scale, 8 * scale))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, .075, 1],
                           height_ratios=[1, .055], left=.07, right=.94,
                           bottom=.18, top=.78, wspace=.16, hspace=.18)
    matrices = {"fb": fb.T.tocsr(), "ff": ff}
    matrix_axes, vector_axes = {}, {}
    for col, side, title in ((0, "fb", "FBᵀ"), (2, "ff", "FF")):
        matrix = matrices[side]
        ax = fig.add_subplot(grid[0, col])
        matrix_axes[side] = ax
        draw_couplers(ax, matrix)
        ax.set_title(f"{title}: {m:,} × {n:,}\n{matrix.nnz:,} structural couplers",
                     fontsize=12 * scale)
        if col == 0:
            ax.set_ylabel("Flattened y index (channel, row, column)", fontsize=10 * scale)
        ax.tick_params(labelsize=8 * scale)
    for row, col, side, shape, title in (
            (0, 1, "y", (m, 1), f"y\nM={m:,}"),
            (1, 0, "fb", (1, n), f"z: N={n:,}"),
            (1, 2, "ff", (1, n), f"measured-ReLU(z): N={n:,}")):
        ax = fig.add_subplot(grid[row, col])
        vector_axes[side] = ax
        # Set physical dimensions explicitly: each vector element is square,
        # while preserving alignment with every matrix row/column.
        height, width = shape
        box = ax.get_position()
        fw, fh = fig.get_size_inches()
        if side == "y":
            square_width = box.height * fh / height / fw
            ax.set_position([box.x0 + (box.width - square_width) / 2,
                             box.y0, square_width, box.height])
        else:
            square_height = box.width * fw / width / fh
            ax.set_position([box.x0, box.y0, box.width, square_height])
        ax.set_facecolor("white")
        ax.set_xlim(-.5, width - .5)
        ax.set_ylim(height - .5, -.5)
        centers = np.column_stack((np.zeros(height), np.arange(height))) if side == "y" else np.column_stack((np.arange(width), np.zeros(width)))
        corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        ax.add_collection(PolyCollection(centers[:, None, :] + corners[None, :, :],
                                         facecolors="#e3e3e3", edgecolors="black",
                                         linewidths=.10))
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title(title, fontsize=12 * scale)
        else:
            ax.set_xlabel(title, fontsize=10 * scale)
    draw_connections(fig, matrices, matrix_axes, vector_axes)
    names = ", ".join(f"L{int(x['key'].split('_')[-1]) + 1}" for x in members)
    rep = int(representative["key"].split("_")[-1]) + 1
    fig.suptitle(f"Pattern {number}: C{representative['cout']}, "
                 f"{representative['side']}×{representative['side']}\n"
                 f"Layers: {names} | Representative: L{rep} "
                 f"({representative['cin']}→{representative['cout']})", fontsize=14 * scale)
    fig.text(.5, .095, "Anti-clockwise: y → FB → z → measured ReLU → φ(z) → FF → y",
             ha="center", fontsize=11 * scale)
    fig.text(.5, .045, "Black = structural 1 (including zero-weight couplers); white = absent. "
             "Gray vectors show every square cell.\n"
             "Blue = matrix input; red = matrix output. FB is transposed for display. "
             "Couplers are separate inset vector squares; neuron ordering is unchanged.",
             ha="center", fontsize=9 * scale)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickle", type=Path, help="Trusted hardware-validation .pkl")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True,
                        help="PDF basename; writes <stem>_pattern_1.pdf, etc.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    if args.output.resolve() == args.pickle.resolve():
        parser.error("Output cannot overwrite input")
    # Full pickle loading can require substantially more RAM than its file size.
    with args.pickle.open("rb") as handle:
        data = pickle.load(handle)
    groups = group_patterns(data[args.trial])
    print(f"Trials: {len(data)} | Patterns: {len(groups)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for number, (_, members) in enumerate(groups, 1):
        output = args.output.with_name(f"{args.output.stem}_pattern_{number}.pdf")
        print(f"Pattern {number}: " + ", ".join(x["key"] for x in members))
        with PdfPages(output) as pdf:
            draw_page(pdf, number, members)
        print(output)


if __name__ == "__main__":
    main()
