"""Validate downloaded PCN campaigns and compare Dopri5 AvgPool/MaxPool results.

No inference, training, benchmark replacement, or changes to historical files.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import pickle
import statistics

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT.parent / 'papers/hardware-native-neural-ode/shared/evidence/generic-mismatch'
DATASETS = ('cifar10', 'cifar100')
SIZES = ('16_2', '16_4', '28_2', '28_4')
MODELS = ('PCNetNoBatchNorm', 'PCNetBoundaryBN')
POLICIES = {'P0': 'No BN', 'PB-F': 'Boundary BN frozen', 'PB-R': 'Boundary BN recalibrated'}
GRIDS = {'max_additive': tuple(i / 100 for i in range(11)),
         'multiplicative': tuple(i / 100 for i in range(0, 41, 5)),
         'rms_additive': (.25, .5, .75, 1., 1.25)}
SEVERE = {'max_additive': (.08, .09, .10), 'multiplicative': (.30, .35, .40)}
MODERATE = {'max_additive': .04, 'multiplicative': .15}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def trials(path, condition):
    with Path(path).open('rb') as stream:
        payload = pickle.load(stream)
    require(len(payload) == 1 and float(next(iter(payload))) == 1.75, f'Wrong integration time: {path}')
    raw = next(iter(payload.values()))['noise_acc_spec']['Johnson']
    result = {round(float(level), 8): values for level, values in raw.items()}
    require(len(result) == len(raw) and set(result) == set(GRIDS[condition]), f'Wrong grid: {path}')
    for level, values in result.items():
        require(len(values) == (1 if level == 0 else 10), f'Wrong trial count: {path}, {level}')
        require(all(math.isfinite(float(v)) and 0 <= float(v) <= 100 for v in values), f'Invalid accuracy: {path}')
    return result


def policies(model):
    return [('P0', '')] if model == MODELS[0] else [('PB-F', 'frozen'), ('PB-R', 'recalibrated')]


def checkpoint_args(state):
    return {**state['init_args']['kwargs'], **state['init_args']['model_args']}


def load_checkpoint(path, model, avg_pooling, expected_hash=None):
    import torch
    if expected_hash is not None:
        require(sha256(path) == expected_hash, f'Checkpoint hash mismatch: {path}')
    state = torch.load(path, map_location='cpu', weights_only=False)
    require(state['net_type'] == model, f'Checkpoint class mismatch: {path}')
    require(bool(checkpoint_args(state).get('avg_pooling', False)) == avg_pooling, f'Wrong pooling: {path}')
    require(1 <= state['epoch'] <= 300, f'Invalid best epoch: {path}')
    require(all(torch.isfinite(v).all().item() for v in state['net'].values() if v.is_floating_point()),
            f'Nonfinite checkpoint weights: {path}')
    return state


def validate_campaign(root, method):
    root = Path(root)
    configs = sorted(root.rglob('config.json'))
    expected = set(itertools.product(MODELS, DATASETS, SIZES))
    plan = [tuple(line.split('\t')) for line in (root / 'planned_jobs.tsv').read_text().splitlines()]
    require(len(plan) == 16 and set(plan) == expected, 'Wrong planned model inventory')
    with (root / 'submissions.tsv').open() as stream:
        submitted = list(csv.reader(stream, delimiter='\t'))
    require(len(submitted) == 16 and {tuple(r[1:4]) for r in submitted} == expected,
            'Wrong submission inventory')
    require(len({r[0] for r in submitted}) == 16, 'Duplicate SLURM IDs')
    job_ids = {tuple(r[1:4]): r[0] for r in submitted}
    found, values, audit = set(), {}, []
    for cfg_path in configs:
        cfg, job = read_json(cfg_path), cfg_path.parent
        model, dataset, arch = cfg['PCN'], cfg['DATASET_NAME'], cfg['ARCHITECTURE']
        size = arch.removeprefix('WRN_')
        identity = model, dataset, size
        require(identity in expected and identity not in found, f'Unexpected/duplicate job: {job}')
        found.add(identity)
        require(read_json(job / 'state.json')['status'] == 'complete', f'Incomplete job: {job}')
        record = read_json(job / 'train_complete.json')
        require(record['status'] == 'complete' and not record['rehearsal'] and record['config'] == cfg,
                f'Invalid training record: {job}')
        args = record['args']
        recipe = dict(pcn=model, dataset=dataset, method=method, avg_pooling=True,
                      n_steps=5 if method == 'euler' else 15, ode_block='ODEXInitFFFB',
                      t_end=1.75, tol=.0001, num_epochs=300, batch_size=128,
                      learning_rate=.01, weight_decay=.001, dropout=.25, warmup_epoch=5,
                      timm_trainer=True, timm_sched='cosine', distill_method='none',
                      reuse_accepted_step_training=True, pc_conv='PCConv', bypass=False)
        require(all(args.get(k) == v for k, v in recipe.items()), f'Training recipe mismatch: {job}')
        checkpoint = job / 'checkpoints' / record['model_name'] / (record['model_name'] + '_best_ckpt.pth')
        state = load_checkpoint(checkpoint, model, True, record['checkpoint_sha256'])
        init = checkpoint_args(state)
        require(init['inp_channels'] == args['inp_channels'] and
                init['out_channels'] == args['out_channels'] and
                init['max_pool'] == args['max_pool'], f'Wrong checkpoint architecture: {job}')
        for condition in GRIDS:
            directory = job / 'results' / dataset / arch / condition
            paired = None
            if model == MODELS[1]:
                paired = read_json(directory / 'paired_complete.json')
                require(paired['status'] == 'complete' and paired['checkpoint_sha256'] == record['checkpoint_sha256'],
                        f'Wrong paired evaluation checkpoint: {directory}')
                evaluation = paired['args']
                require(all(evaluation[k] == v for k, v in dict(method=method, n_steps=recipe['n_steps'],
                            ts_scale=1, tol=.0001, ode_block='ODEXInitFFFB', seed=123,
                            model_index=int(cfg['MODEL_INDEX']), noise_to_bn=False,
                            noise_to_conv_bias=False, noisy_trials=10, test_bs=128,
                            calibration_num_samples=5120, calibration_batch_size=128,
                            calibration_subset_seed=20240618, thermal_noise=False,
                            mismatch_type='mul' if condition == 'multiplicative' else 'add',
                            additive_scale_mode='rms' if condition == 'rms_additive' else 'max_abs').items()),
                        f'Wrong paired evaluation protocol: {directory}')
            raw_policies = {}
            for variant, mode in policies(model):
                path = directory / mode / 'result.pkl'
                raw = trials(path, condition)
                raw_policies[mode] = raw
                for level, observations in raw.items():
                    values[dataset, arch, condition, level, variant] = dict(
                        mean=statistics.mean(observations), std=statistics.pstdev(observations),
                        trials=len(observations), source=str(path))
            if paired:
                aggregate = list(csv.DictReader((directory / 'full_aggregate.csv').open()))
                require(len(aggregate) == len(GRIDS[condition]), f'Wrong aggregate inventory: {directory}')
                for row in aggregate:
                    level = float(row['level'])
                    for mode, raw in raw_policies.items():
                        require(int(row['num_trials']) == len(raw[level]) and
                                math.isclose(float(row[mode + '_mean_accuracy']), statistics.mean(raw[level]), abs_tol=1e-9) and
                                math.isclose(float(row[mode + '_std_accuracy']), statistics.pstdev(raw[level]), abs_tol=1e-9),
                                f'Aggregate/raw disagreement: {directory}')
                recorded = read_json(directory / 'trials.json')
                expected_trials = {(level, trial) for level, observations in raw_policies['frozen'].items()
                                   for trial in range(len(observations))}
                require(len(recorded) == len(expected_trials) and
                        {(r['level'], r['trial']) for r in recorded} == expected_trials,
                        f'Invalid paired trial inventory: {directory}')
                require(all(r[mode + '_accuracy'] == raw[r['level']][r['trial']]
                            for r in recorded for mode, raw in raw_policies.items()),
                        f'Trial JSON/raw disagreement: {directory}')
        audit.append(dict(model=model, dataset=dataset, architecture=arch, slurm_id=job_ids[identity],
                          checkpoint=str(checkpoint), checkpoint_sha256=record['checkpoint_sha256'],
                          epoch=state['epoch'], checkpoint_accuracy=state['acc'],
                          training_seed=args['seed'], config=str(cfg_path),
                          init_args=init, tensor_shapes={k: list(v.shape) for k, v in state['net'].items()}))
    require(found == expected and len(configs) == 16, f'Incomplete model inventory: {root}')
    return values, audit


def load_maxpool(reference_csv, bn_root):
    values = {}
    for row in csv.DictReader(Path(reference_csv).open()):
        if row['variant'] in POLICIES and row['mismatch_type'] in SEVERE:
            key = row['dataset'], row['architecture'], row['mismatch_type'], float(row['level']), row['variant']
            require(key not in values, f'Duplicate historical benchmark: {key}')
            values[key] = dict(mean=float(row['accuracy']), std=float(row['std']) if row['std'] else None,
                               trials=None, source=row['source'])
    old_checkpoints = {}
    for dataset, size in itertools.product(DATASETS, SIZES):
        arch = 'WRN_' + size
        for condition in SEVERE:
            sources = [('P0', ROOT / 'logs/rms_additive_full/pcn/max_abs' / dataset / arch / 'result.pkl')] if condition == 'max_additive' else []
            directory = Path(bn_root) / dataset / (arch + '_PCNetBoundaryBN_no_x') / condition
            marker = read_json(directory / 'paired_complete.json')
            require(marker['status'] == 'complete' and all(marker['args'][k] == v for k, v in
                    dict(method='dopri5', tol=.0001, n_steps=15, ts_scale=1, seed=123, test_bs=128,
                         noise_to_bn=False, noise_to_conv_bias=False, noisy_trials=10,
                         calibration_num_samples=5120, calibration_batch_size=128,
                         calibration_subset_seed=20240618, thermal_noise=False).items()),
                    f'Invalid historical BN evaluation: {directory}')
            old_key = dataset, arch, MODELS[1]
            require(old_key not in old_checkpoints or old_checkpoints[old_key]['checkpoint_sha256'] ==
                    marker['checkpoint_sha256'], f'Historical BN conditions used different checkpoints: {directory}')
            old_checkpoints[dataset, arch, MODELS[1]] = marker
            sources += [(variant, directory / mode / 'result.pkl') for variant, mode in policies(MODELS[1])]
            for variant, path in sources:
                for level, observations in trials(path, condition).items():
                    key = dataset, arch, condition, level, variant
                    mean = statistics.mean(observations)
                    require(abs(values[key]['mean'] - mean) <= .0050001, f'Historical CSV/raw mismatch: {key}')
                    values[key] = dict(mean=mean, std=statistics.pstdev(observations),
                                       trials=len(observations), source=str(path))
    original = ROOT / 'logs/wrn_bn_recalibration_full_5120_bn_fold_no_mismatch_bias/full_presentation_table.csv'
    for row in csv.DictReader(original.open()):
        if row['mismatch_type'] == 'multiplicative':
            key = row['dataset'], row['architecture'], MODELS[0]
            name = row['pcn_node_column']
            require(key not in old_checkpoints or old_checkpoints[key]['model_name'] == name, 'Ambiguous old PCN')
            old_checkpoints[key] = dict(model_name=name)
    audit = []
    for (dataset, arch, model), marker in sorted(old_checkpoints.items()):
        name = marker['model_name']
        paths = [base / name / (name + '_best_ckpt.pth')
                 for base in (ROOT / 'saved_ckpt', ROOT.parent / 'ScAN-PCN/saved_ckpt')]
        path = next((p for p in paths if p.is_file()), None)
        require(path is not None, f'Historical checkpoint missing: {name}')
        state = load_checkpoint(path, model, False, marker.get('checkpoint_sha256'))
        audit.append(dict(model=model, dataset=dataset, architecture=arch, checkpoint=str(path),
                          checkpoint_sha256=sha256(path), init_args=checkpoint_args(state),
                          tensor_shapes={k: list(v.shape) for k, v in state['net'].items()}))
    require(len(values) == 480 and len(audit) == 16, 'Historical comparison inventory incomplete')
    return values, audit


def comparison_rows(old, new):
    rows = []
    for key in sorted(old):
        dataset, arch, condition, level, variant = key
        a, b = new[key], old[key]
        clean_key = dataset, arch, condition, 0., variant
        ac, bc = new[clean_key]['mean'], old[clean_key]['mean']
        rows.append(dict(dataset=dataset, architecture=arch, condition=condition, level=level,
                         variant=variant, max_accuracy=b['mean'], avg_accuracy=a['mean'],
                         avg_minus_max=a['mean'] - b['mean'], max_clean=bc, avg_clean=ac,
                         max_accuracy_drop=bc - b['mean'], avg_accuracy_drop=ac - a['mean'],
                         drop_improvement=(bc - b['mean']) - (ac - a['mean']),
                         max_std=b['std'], avg_std=a['std'], max_trials=b['trials'], avg_trials=a['trials'],
                         max_source=b['source'], avg_source=a['source']))
    return rows


def counts(rows):
    gaps = [r['avg_minus_max'] for r in rows]
    return sum(g > 0 for g in gaps), sum(g >= 1 for g in gaps), sum(abs(g) < 1 for g in gaps), sum(g <= -1 for g in gaps)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join('---' for _ in headers) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]) + '\n'


def report(rows, output):
    lines = ['# PCN Pooling Comparison: Adaptive AvgPool versus MaxPool', '',
             'Only Dopri5, no-X ODEXInitFFFB, T=1.75 and tolerance 1e-4 are compared here. '
             'Both CIFAR datasets and all four sizes are included. BN modes are never mixed. '
             'The Euler campaign is extracted and validated separately, not substituted into this pooling comparison.', '',
             'Accuracy and differences are percentage points. Moderate-to-severe levels: max-additive 0.04-0.10 '
             'and multiplicative 0.15-0.40. Severe levels: max-additive 0.08/0.09/0.10 and multiplicative '
             '0.30/0.35/0.40. A difference smaller than one point in magnitude is a descriptive tie, '
             'not a statistical equivalence test.', '',
             '## Severe-level comparison', '',
             'Each row averages 24 points (8 model pairs x 3 levels). Positive gap or drop improvement favors AvgPool.', '']
    summary = []
    for variant in POLICIES:
        for condition in SEVERE:
            subset = [r for r in rows if r['variant'] == variant and r['condition'] == condition and r['level'] in SEVERE[condition]]
            wins, strong, ties, losses = counts(subset)
            summary.append([POLICIES[variant], condition, f"{statistics.mean(r['max_accuracy'] for r in subset):.2f}",
                            f"{statistics.mean(r['avg_accuracy'] for r in subset):.2f}",
                            f"{statistics.mean(r['avg_minus_max'] for r in subset):+.2f}",
                            f'{wins}/24', strong, ties, losses,
                            f"{statistics.mean(r['drop_improvement'] for r in subset):+.2f}"])
    lines += [table(['Mode', 'Mismatch', 'Max mean', 'Avg mean', 'Avg-Max', 'Nominal wins',
                     'Wins >=1', 'Ties <1', 'Losses >=1', 'Drop improvement'], summary),
              '## Clean accuracy', '']
    clean_rows = []
    for dataset, size in itertools.product(DATASETS, SIZES):
        row = [dataset, size]
        for variant in POLICIES:
            r = next(r for r in rows if r['dataset'] == dataset and r['architecture'] == 'WRN_' + size and
                     r['variant'] == variant and r['condition'] == 'max_additive' and r['level'] == 0)
            row.extend([f"{r['max_clean']:.2f}", f"{r['avg_clean']:.2f}"])
        clean_rows.append(row)
    lines += [table(['Dataset', 'Size', 'NoBN Max', 'NoBN Avg', 'BN-F Max', 'BN-F Avg', 'BN-R Max', 'BN-R Avg'], clean_rows),
              '## Nonzero and moderate-to-severe summaries', '']
    summary = []
    for variant, condition in itertools.product(POLICIES, SEVERE):
        for label, threshold in [('All nonzero', 0), ('Moderate-to-severe', MODERATE[condition])]:
            subset = [r for r in rows if r['variant'] == variant and r['condition'] == condition and
                      r['level'] > 0 and r['level'] >= threshold]
            wins, strong, ties, losses = counts(subset)
            summary.append([POLICIES[variant], condition, label, len(subset),
                            f"{statistics.mean(r['avg_minus_max'] for r in subset):+.2f}",
                            f'{wins}/{len(subset)}', strong, ties, losses,
                            f"{statistics.mean(r['drop_improvement'] for r in subset):+.2f}"])
    lines += [table(['Mode', 'Mismatch', 'Range', 'Points', 'Avg-Max', 'Nominal wins', 'Wins >=1',
                     'Ties <1', 'Losses >=1', 'Drop improvement'], summary),
              '## Severe means by model pair', '']
    summary = []
    for variant, dataset, size in itertools.product(POLICIES, DATASETS, SIZES):
        row = [POLICIES[variant], dataset, size]
        for condition in SEVERE:
            subset = [r for r in rows if r['variant'] == variant and r['dataset'] == dataset and
                      r['architecture'] == 'WRN_' + size and r['condition'] == condition and r['level'] in SEVERE[condition]]
            row.extend(f'{statistics.mean(r[k] for r in subset):.2f}' for k in ('max_accuracy', 'avg_accuracy', 'avg_minus_max'))
        summary.append(row)
    lines += [table(['Mode', 'Dataset', 'Size', 'Max-add Max', 'Max-add Avg', 'Gap', 'Mul Max', 'Mul Avg', 'Gap'], summary),
              '## Severe regressions of at least one point', '',
              'All severe regressions for no-BN and recalibrated-BN models are listed; for frozen BN only '
              'the five largest are shown. The CSV contains every level and every regression.', '']
    bad = [r for r in rows if r['level'] in SEVERE[r['condition']] and r['avg_minus_max'] <= -1]
    selected = [r for r in bad if r['variant'] != 'PB-F'] + sorted(
        [r for r in bad if r['variant'] == 'PB-F'], key=lambda r: r['avg_minus_max'])[:5]
    interpretation = ('AvgPool is not a uniformly non-degrading replacement: some severe-level accuracy losses '
                      'exceed the one-point threshold.' if bad else
                      'No severe-level accuracy losses of at least one point were observed; this is a '
                      'descriptive result, not a statistical equivalence test.')
    lines += [table(['Mode', 'Dataset', 'Size', 'Mismatch', 'Level', 'Max', 'Avg', 'Avg-Max'],
                    [[POLICIES[r['variant']], r['dataset'], r['architecture'], r['condition'], r['level'],
                      f"{r['max_accuracy']:.2f}", f"{r['avg_accuracy']:.2f}", f"{r['avg_minus_max']:+.2f}"] for r in selected]),
              '## Interpretation and provenance', '',
              interpretation + ' No benchmark or pinned conclusion has been replaced by this report.', '',
              'The architectures/tensor shapes, no-X dynamics, solver, integration horizon and evaluation BN policies '
              'are matched. Recorded recipes agree on LR .01, WD .001, batch 128, dropout .25, 300 epochs and TIMM '
              'cosine/warmup settings. These are separately trained checkpoints, not a pooling swap on the same '
              'weights. New training seeds are unspecified; the new adaptive accepted-step reuse flag is enabled '
              'and was numerically validated separately. Older full training environment/seed records are incomplete. '
              'This is a matched-family descriptive comparison, not a replicated, single-variable causal estimate.', '',
              'Noisy accuracy is compared at each exact common level, not averaged together with clean accuracy. '
              'Drop improvement = (Max clean - Max noisy) - (Avg clean - Avg noisy); positive means AvgPool loses '
              'fewer points relative to its own clean accuracy. Clean recalibrated accuracy is its own zero-mismatch '
              'recalibrated result, not the training-best accuracy.', '',
              'MaxPool no-BN max-additive values are checked against corrected raw pickles; BN values against '
              'both raw policy pickles and the existing benchmark CSV. Historical no-BN multiplicative values '
              'are retained at their recorded CSV precision; no trial STD or paired significance is invented. '
              'Trial draws do not represent independently trained networks.', '',
              'Generator: `baseline/compare_pcn_pooling.py`. '
              '[All 480 point comparisons](pcn_avgpool_vs_maxpool_dopri5.csv). '
              '[Checkpoint/provenance validation](pcn_avgpool_vs_maxpool_manifest.json). '
              'Existing handoff, accuracy reports, plots, and Claim 1/2 results are unchanged.', '']
    (output / 'pcn_avgpool_vs_maxpool_dopri5.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dopri5-root', type=Path, default=ROOT / 'logs/pcn_pipeline/avgpool_20261021_173827_dopri5')
    parser.add_argument('--euler-root', type=Path, default=ROOT / 'logs/pcn_pipeline/avgpool_20261021_173827_euler5')
    parser.add_argument('--reference-csv', type=Path, default=EVIDENCE / 'robustness_report_values.csv')
    parser.add_argument('--bn-root', type=Path, default=ROOT / 'logs/pcn_boundary_bn_mismatch_slurm')
    parser.add_argument('--output-dir', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    new, adaptive_audit = validate_campaign(args.dopri5_root, 'dopri5')
    _, euler_audit = validate_campaign(args.euler_root, 'euler')
    old, old_audit = load_maxpool(args.reference_csv, args.bn_root)
    for previous in old_audit:
        current = next(r for r in adaptive_audit if all(r[k] == previous[k] for k in ('model', 'dataset', 'architecture')))
        require(current['tensor_shapes'] == previous['tensor_shapes'], 'Pooling comparison tensor shapes differ')
        for key in ('inp_channels', 'out_channels', 'max_pool', 'stride', 'kernel_size', 'bias', 'bypass', 'tie_weights', 'tie_bp'):
            require(current['init_args'].get(key) == previous['init_args'].get(key), f'Architecture differs: {key}')
    rows = comparison_rows(old, new)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'pcn_avgpool_vs_maxpool_dopri5.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Class-valued init_args are already checked above; store their names in JSON.
    manifest = dict(generator=str(Path(__file__).resolve()), reference_csv=str(args.reference_csv),
                    reference_sha256=sha256(args.reference_csv), adaptive=adaptive_audit,
                    euler=euler_audit, maxpool=old_audit, validated_new_checkpoints=32,
                    validated_new_condition_directories=96, compared_points=len(rows))
    sources = {Path(r[key]) for r in rows for key in ('max_source', 'avg_source')}
    manifest['result_source_sha256'] = {str(p): sha256(p) for p in sorted(sources)}
    (args.output_dir / 'pcn_avgpool_vs_maxpool_manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')
    report(rows, args.output_dir)
    print(f'Validated 32 new checkpoints and 96 condition directories; compared {len(rows)} points. Output: {args.output_dir}')


if __name__ == '__main__':
    main()
