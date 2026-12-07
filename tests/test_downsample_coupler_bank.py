import csv
import hashlib
import json
import numpy as np
import pytest

from diagnostic_scripts.downsample_coupler_bank import (
    export_bank, export_buffer_bank, select_adaptive_rows, select_rows)
from utils import load_mc_res_curve_bank


def test_selection_preserves_native_endpoints_and_zero():
    grid = [(i-1199)/2000 for i in range(2400)]
    selected = select_rows(grid)
    assert len(selected) == len(set(selected)) == 150
    assert selected == sorted(selected)
    assert selected[0] == 0 and selected[-1] == 2399 and 1199 in selected
    with pytest.raises(ValueError):
        select_rows([1.,2.,3.])


def test_selection_retains_requested_boundary_rows():
    grid = [(i-1199)/2000 for i in range(2400)]
    default = select_rows(grid)
    selected = select_rows(grid, keep_first_rows=3)
    assert selected == [0, 1, 2, *default[3:]]
    assert len(selected) == len(set(selected)) == 150
    assert selected[-1] == 2399 and 1199 in selected
    with pytest.raises(ValueError):
        select_rows(grid, keep_first_rows=0)
    with pytest.raises(ValueError):
        select_rows(grid, points=3, keep_first_rows=3)


@pytest.mark.parametrize('keep_first_rows', [1, 3])
def test_export_copies_strings_and_loads_as_paired_bank(tmp_path, keep_first_rows):
    source = tmp_path/'source'
    source.mkdir()
    source_file = source/'tt_25_1.csv'
    with source_file.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Vin',*[f'Gm_full_{i}' for i in range(1,101)]])
        for i in range(2400):
            writer.writerow([f'{(i-1199)/2000:.8f}',*['0.000020000000000000']*100])
    before = source_file.read_bytes()
    output = tmp_path/'output'
    manifest = export_bank(source,output, keep_first_rows=keep_first_rows)
    assert manifest['selected_row_indices_zero_based'][:keep_first_rows] == list(range(keep_first_rows))
    assert source_file.read_bytes() == before
    with (output/source_file.name).open(newline='') as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == 151 and all(len(row)==200 for row in rows)
    assert rows[1][1] == '0.000020000000000000'
    original = list(csv.reader(source_file.open()))[1:]
    for row,index in zip(rows[1:],manifest['selected_row_indices_zero_based']):
        assert row == [v for y in original[index][1:] for v in (original[index][0],y)]
    bank = load_mc_res_curve_bank(str(output/source_file.name), quantity='conductance')
    assert bank['v_grid'].shape[0] == 100
    with pytest.raises(FileExistsError):
        export_bank(source,output)


def test_adaptive_selection_preserves_sharp_transitions_and_is_deterministic():
    x = np.linspace(0, 1.2, 1000)
    centers = np.linspace(.59, .65, 100)
    y = 1.2/(1+np.exp(np.clip(-(x[:, None]-centers)/.0004, -700, 700)))
    indices = select_adaptive_rows(x, y)
    assert indices == select_adaptive_rows(x, y)
    assert len(indices) == len(set(indices)) == 150
    assert indices[0] == 0 and indices[-1] == len(x)-1
    reconstructed = np.column_stack([
        np.interp(x, x[indices], y[indices, j]) for j in range(100)])
    assert np.abs(reconstructed-y).max() < .001
    uniform = select_rows(x)
    uniform_error = np.column_stack([
        np.interp(x, x[uniform], y[uniform, j])-y[:, j] for j in range(100)])
    assert np.abs(uniform_error).max() > .1
    assert select_adaptive_rows(x[:5], y[:5], points=5) == list(range(5))
    # Exactly linear/constant banks still return the requested number of rows.
    assert len(select_adaptive_rows(x, np.zeros((1000, 100)))) == 150


@pytest.mark.parametrize('case', ['grid', 'nan_curve', 'shape', 'points', 'bool_points'])
def test_adaptive_selection_rejects_invalid_data(case):
    x, y, points = np.linspace(0, 1.2, 200), np.ones((200, 2)), 150
    if case == 'grid':
        x[10] = x[9]
    elif case == 'nan_curve':
        y[19, 1] = np.nan
    elif case == 'shape':
        y = y[:-1]
    elif case == 'points':
        points = 201
    else:
        points = True
    with pytest.raises(ValueError):
        select_adaptive_rows(x, y, points)


def _write_buffer_source(path, supply):
    x = np.linspace(0, supply, 1000)
    centers = np.linspace(.59, .65, 100)
    y = supply/(1+np.exp(np.clip(-(x[:, None]-centers)/.0004, -700, 700)))
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Vin', *[f'Vout_{i}' for i in range(1, 101)]])
        writer.writerows([[f'{v:.14e}', *[f'{o:.14e}' for o in outputs]]
                         for v, outputs in zip(x, y)])


def test_buffer_export_preserves_format_values_grids_and_sources(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    for name, supply in [('tt_25_0.csv', 1.176), ('tt_25_1.csv', 1.2)]:
        _write_buffer_source(source/name, supply)
    originals = {p.name: p.read_bytes() for p in source.glob('*.csv')}
    output = tmp_path/'output'
    manifest = export_buffer_bank(source, output)
    assert manifest == json.loads((output/'downsampling_manifest.json').read_text())
    assert len(manifest['source_grids']) == 2
    for entry in manifest['files']:
        assert (source/entry['name']).read_bytes() == originals[entry['name']]
        original = list(csv.reader((source/entry['name']).read_text().splitlines()))
        exported = list(csv.reader((output/entry['name']).read_text().splitlines()))
        indices = entry['selected_row_indices_zero_based']
        assert exported == [original[0], *[original[index+1] for index in indices]]
        assert len(exported) == 151 and all(len(row) == 101 for row in exported)
        assert manifest['source_grids'][entry['source_grid_id']] == [
            float(row[0]) for row in original[1:]]
        assert entry['source_sha256'] == hashlib.sha256(originals[entry['name']]).hexdigest()
        assert entry['output_sha256'] == hashlib.sha256((output/entry['name']).read_bytes()).hexdigest()
        assert entry['max_output_interpolation_error_V'] < .001
        assert set(entry['max_assertion_input_error_V']) == {'0.5', '0.6', '0.7', '0.8', '0.9'}
        full, reduced = np.asarray(original[1:], dtype=float), np.asarray(exported[1:], dtype=float)
        reconstruction = np.column_stack([np.interp(
            full[:, 0], reduced[:, 0], reduced[:, column]) for column in range(1, 101)])
        assert entry['max_output_interpolation_error_V'] == pytest.approx(
            np.abs(full[:, 1:]-reconstruction).max())
        for fraction, recorded_error in entry['max_assertion_input_error_V'].items():
            target = float(fraction)*full[-1, 0]
            actual_error = max(abs(np.interp(target, full[:, column], full[:, 0])
                - np.interp(target, reduced[:, column], reduced[:, 0])) for column in range(1, 101))
            assert recorded_error == pytest.approx(actual_error)
    with pytest.raises(FileExistsError):
        export_buffer_bank(source, output)


@pytest.mark.parametrize('case', ['header', 'nan', 'monotonic', 'supply', 'empty'])
def test_buffer_export_rejects_invalid_sources_without_partial_output(tmp_path, case):
    source = tmp_path/'source'
    source.mkdir()
    path = source/'tt_25_1.csv'
    _write_buffer_source(path, 1.2)
    rows = list(csv.reader(path.read_text().splitlines()))
    if case == 'header':
        rows[0][1] = 'Gm_1'
    elif case == 'nan':
        rows[20][2] = 'nan'
    elif case == 'monotonic':
        rows[20][2] = '-0.01'
    elif case == 'supply':
        rows[-1][0] = '1.21'
    else:
        rows = rows[:1]
    with path.open('w', newline='') as stream:
        csv.writer(stream).writerows(rows)
    original = path.read_bytes()
    output = tmp_path/'output'
    with pytest.raises(ValueError):
        export_buffer_bank(source, output)
    assert path.read_bytes() == original and not output.exists()


def test_buffer_cli_dispatch_and_reject_coupler_only_option(tmp_path, monkeypatch, capsys):
    import sys
    from diagnostic_scripts.downsample_coupler_bank import main
    source = tmp_path/'source'
    source.mkdir()
    _write_buffer_source(source/'tt_25_1.csv', 1.2)
    argv = ['downsample', '--kind', 'wta-buffer', '--source', str(source),
            '--output', str(tmp_path/'output')]
    monkeypatch.setattr(sys, 'argv', argv)
    main()
    assert '1 files, 100 curves/file, 150 native samples/curve' in capsys.readouterr().out
    monkeypatch.setattr(sys, 'argv', [*argv, '--keep-first-rows', '3'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
