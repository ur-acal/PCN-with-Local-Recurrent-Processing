#!/usr/bin/env python3
"""Export native-row coupler banks or adaptively reduced WTA buffer banks.

Numeric CSV fields are copied verbatim, never reformatted or interpolated.
Both endpoints and the existing zero-voltage row are retained. Optionally retain
additional leading rows to preserve sharp boundary behavior. A manifest
records row indices and source/output hashes; source files are read-only.
WTA mode preserves Vin/Vout columns and uses a separate adaptive grid per file
to retain sharp transitions across all 100 curves. Coupler defaults are unchanged.
"""
import argparse
import csv
import hashlib
import heapq
import io
import json
import math
from pathlib import Path
import re
import tempfile


def select_rows(voltages, points=150, keep_first_rows=1):
    if points < 3 or points > len(voltages):
        raise ValueError("Point count must be between 3 and the original row count")
    if not 1 <= keep_first_rows <= points:
        raise ValueError("Leading row count must be between 1 and the point count")
    if not all(math.isfinite(x) for x in voltages) or any(
            a >= b for a, b in zip(voltages, voltages[1:])):
        raise ValueError("Source voltage grid must be finite and strictly increasing")
    zero = min(range(len(voltages)), key=lambda i: abs(voltages[i]))
    if abs(voltages[zero]) > 1e-12:
        raise ValueError("Source grid must contain an existing zero-voltage sample")
    selected = [round(i * (len(voltages)-1) / (points-1)) for i in range(points)]
    if zero not in selected:
        nearest = min(range(1, points-1), key=lambda i: abs(voltages[selected[i]]))
        selected[nearest] = zero
    required = set(range(keep_first_rows)) | {0, zero, len(voltages)-1}
    if len(required) > points:
        raise ValueError("Point count cannot accommodate leading rows, zero and endpoints")
    for row in sorted(required.difference(selected)):
        nearest = min((i for i, value in enumerate(selected) if value not in required),
                      key=lambda i: abs(selected[i]-row))
        selected[nearest] = row
    selected.sort()
    assert len(set(selected)) == points
    assert selected[0] == 0 and selected[-1] == len(voltages)-1 and zero in selected
    return selected


def export_bank(source, output, points=150, keep_first_rows=1):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    files = sorted(source.glob('*.csv'))
    if not files:
        raise ValueError(f"No source CSVs in {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=str(source), points_per_curve=points, curves_per_file=100,
        selection='rounded uniform row indices, replacing the nearest interior selection with the existing zero row',
        numeric_fields='verbatim source strings; no interpolation, scaling, averaging or rounding',
        original_grid=None, selected_row_indices_zero_based=None, files=[])
    if keep_first_rows != 1:
        manifest['selection'] += (
            f'; retain the first {keep_first_rows} native rows by replacing the nearest non-required selections')
        manifest['keep_first_rows'] = keep_first_rows
    with tempfile.TemporaryDirectory(prefix='.coupler_downsample_', dir=output.parent) as temporary:
        staged = Path(temporary)/'bank'
        staged.mkdir()
        for path in files:
            raw = path.read_bytes()
            reader = csv.reader(io.StringIO(raw.decode('utf-8')))
            header = next(reader)
            if header[0].strip().lower() != 'vin' or len(header) != 101:
                raise ValueError(f"Expected Vin plus 100 conductance columns: {path}")
            ids = [int(re.fullmatch(r'Gm(?:_full)?_([0-9]+)', name).group(1))
                   for name in header[1:]]
            if set(ids) != set(range(1,101)):
                raise ValueError(f"Expected curve IDs 1..100: {path}")
            rows = [row for row in reader if row]
            if any(len(row) != 101 for row in rows):
                raise ValueError(f"Invalid data row width: {path}")
            grid = [float(row[0]) for row in rows]
            indices = select_rows(grid, points, keep_first_rows=keep_first_rows)
            if manifest['original_grid'] is None:
                manifest['original_grid'] = grid
                manifest['selected_row_indices_zero_based'] = indices
            elif grid != manifest['original_grid'] or indices != manifest['selected_row_indices_zero_based']:
                raise ValueError(f"All corner files must share the same source grid: {path}")
            destination = staged/path.name
            with destination.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow([f'Gm_full (mcparamset={i}) {axis}' for i in ids for axis in ('X','Y')])
                for index in indices:
                    row = rows[index]
                    if not all(math.isfinite(float(value)) for value in row):
                        raise ValueError(f"Non-finite selected sample: {path}")
                    writer.writerow([value for y in row[1:] for value in (row[0],y)])
            with destination.open(newline='') as stream:
                exported = list(csv.reader(stream))[1:]
            assert all(out == [v for y in rows[i][1:] for v in (rows[i][0],y)]
                       for out,i in zip(exported,indices))
            manifest['files'].append(dict(name=path.name, source_rows=len(rows),
                source_sha256=hashlib.sha256(raw).hexdigest(),
                output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
        (staged/'downsampling_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        staged.rename(output)
    return manifest


def select_adaptive_rows(voltages, curves, points=150):
    """Keep endpoints, then split the largest interpolation error over all curves."""
    import numpy as np
    x, y = np.asarray(voltages, dtype=float), np.asarray(curves, dtype=float)
    if x.ndim != 1 or y.ndim != 2 or len(y) != len(x) or y.shape[1] == 0:
        raise ValueError('Expected one voltage grid and a nonempty [rows, curves] bank')
    if isinstance(points, bool) or not isinstance(points, int) or not 3 <= points <= len(x):
        raise ValueError('Point count must be between 3 and the original row count')
    if (not np.isfinite(x).all() or not np.isfinite(y).all()
            or not (np.diff(x) > 0).all()):
        raise ValueError('Source samples must be finite with a strictly increasing grid')
    selected, segments = {0, len(x)-1}, []

    def add_segment(left, right):
        if right-left <= 1:
            return
        fraction = (x[left+1:right]-x[left])/(x[right]-x[left])
        interpolated = y[left] + fraction[:, None]*(y[right]-y[left])
        error = np.abs(y[left+1:right]-interpolated)
        row = left+1+int(np.unravel_index(error.argmax(), error.shape)[0])
        heapq.heappush(segments, (-float(error.max()), left, right, row))

    add_segment(0, len(x)-1)
    while len(selected) < points:
        _, left, right, row = heapq.heappop(segments)
        selected.add(row)
        add_segment(left, row)
        add_segment(row, right)
    return sorted(selected)


def export_buffer_bank(source, output, points=150, kind='wta_buffer'):
    """Copy adaptive native rows verbatim; measure fidelity against every source row."""
    import numpy as np
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    files = sorted(source.glob('*.csv'))
    if not files:
        raise ValueError(f'No source CSVs in {source}')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=str(source), kind=kind, points_per_curve=points,
        curves_per_file=100, selection='endpoints, then native row with largest '
        'absolute linear-interpolation error across all curves; independently per file',
        numeric_fields='verbatim source strings; no interpolation, scaling, averaging or rounding',
        error_reference='piecewise-linear interpolation of the full-resolution source',
        source_grids=[], files=[])
    with tempfile.TemporaryDirectory(prefix='.wta_downsample_', dir=output.parent) as temporary:
        staged = Path(temporary)/'bank'
        staged.mkdir()
        for path in files:
            raw = path.read_bytes()
            reader = csv.reader(io.StringIO(raw.decode('utf-8')))
            header = next(reader)
            if header != ['Vin', *[f'Vout_{i}' for i in range(1, 101)]]:
                raise ValueError(f'Expected Vin plus Vout_1 through Vout_100: {path}')
            rows = [row for row in reader if row]
            if any(len(row) != 101 for row in rows):
                raise ValueError(f'Invalid data row width: {path}')
            data = np.asarray(rows, dtype=float)
            if data.ndim != 2 or len(data) < 3:
                raise ValueError(f'Expected at least three data rows: {path}')
            x, y = data[:, 0], data[:, 1:]
            indices = select_adaptive_rows(x, y, points)
            corner = re.fullmatch(r'(?:tt|ff|ss|fs|sf)_(?:-20|25|85)_([012])', path.stem)
            if (corner is None or x[0] != 0
                    or abs(x[-1]-(1.176, 1.2, 1.224)[int(corner[1])]) > 1e-12
                    or (np.diff(y, axis=0) < -1e-8).any()):
                raise ValueError(f'Invalid WTA buffer corner, supply, or monotonicity: {path}')
            grid = x.tolist()
            if grid not in manifest['source_grids']:
                manifest['source_grids'].append(grid)
            grid_id = manifest['source_grids'].index(grid)
            destination = staged/path.name
            with destination.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows[index] for index in indices)
            with destination.open(newline='') as stream:
                exported = list(csv.reader(stream))
            if exported != [header, *[rows[index] for index in indices]]:
                raise ValueError(f'Export changed native data fields: {path}')
            reconstructed = np.column_stack([
                np.interp(x, x[indices], y[indices, column]) for column in range(100)])
            threshold_errors = {}
            for fraction in (.5, .6, .7, .8, .9):
                threshold = fraction*x[-1]
                threshold_errors[str(fraction)] = float(max(abs(
                    np.interp(threshold, y[:, column], x)
                    - np.interp(threshold, y[indices, column], x[indices]))
                    for column in range(100)))
            manifest['files'].append(dict(name=path.name, source_rows=len(rows),
                source_grid_id=grid_id, selected_row_indices_zero_based=indices,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                max_output_interpolation_error_V=float(np.abs(y-reconstructed).max()),
                max_assertion_input_error_V=threshold_errors))
        (staged/'downsampling_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        staged.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--points', type=int, default=150)
    parser.add_argument('--kind', choices=('coupler', 'wta-buffer', 'pooling-buffer'), default='coupler',
                        help='Coupler paired X/Y export (default) or adaptive WTA Vin/Vout export.')
    parser.add_argument('--keep-first-rows', type=int, default=1,
                        help='Retain this many leading native rows; default preserves the original selection.')
    args = parser.parse_args()
    if args.kind in ('wta-buffer', 'pooling-buffer'):
        if args.keep_first_rows != 1:
            parser.error('--keep-first-rows is only supported for coupler exports')
        manifest = export_buffer_bank(args.source, args.output, args.points,
                                     kind=args.kind.replace('-', '_'))
    else:
        manifest = export_bank(args.source, args.output, args.points,
                               keep_first_rows=args.keep_first_rows)
    print(f"Exported {len(manifest['files'])} files, 100 curves/file, {args.points} native samples/curve to {args.output}")


if __name__ == '__main__':
    main()
