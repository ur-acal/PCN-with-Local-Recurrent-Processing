"""Compare trusted validation-pickle trials with circuit endpoint voltages."""
import argparse
import csv
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--circuit-offset', type=float, default=0.6)
    args = parser.parse_args()
    paths = list(args.root.rglob('10samples_dopri5.pkl'))
    if len(paths) != 1:
        raise ValueError(f'Expected one pickle, found {paths}')
    with paths[0].open('rb') as handle:
        data = pickle.load(handle)  # Trusted local simulation artifact only.
    with (args.root / 'circuit_sim_data/FB5_FF5_spin_cap_values.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    output = args.root / 'circuit_comparison_input0'
    output.mkdir(exist_ok=True)
    trials = sorted(data)
    print(f'Trials: {len(trials)}; sample: {args.sample}; output: {output}', flush=True)
    print('Layer State Spins Within1_pct Within2_pct Bias_mV RMSE_mV Median_abs_z Max_abs_z Near_zero_std', flush=True)
    for layer_id in sorted({int(row['layer']) for row in rows}):
        for state, phase, component, endpoint in [('Y', 'FF5', 0, 154), ('Z', 'FB5', 1, 139)]:
            group = sorted((r for r in rows if int(r['layer']) == layer_id and r['state'] == state), key=lambda r: int(r['spin_number']))
            assert all(r['phase'] == phase and int(r['pair']) == 5 for r in group)
            assert [int(r['spin_number']) for r in group] == list(range(len(group)))
            values = np.stack([np.asarray(data[t][f'layer_{layer_id}']['traj'][component][endpoint, args.sample], dtype=np.float64) for t in trials])
            assert values.shape[1] == len(group)
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1)
            circuit = np.array([float(r['wait20_native_spin_cap_V']) for r in group]) - args.circuit_offset
            reference = np.array([float(r['reference_spin_cap_V']) for r in group]) - args.circuit_offset
            if args.sample == 0:
                assert np.max(np.abs(reference - values[0])) < 1e-8
            assert np.isfinite(values).all() and np.isfinite(circuit).all()
            delta = circuit - mean
            valid = std > 1e-12
            z = np.full(mean.shape, np.nan)
            z[valid] = delta[valid] / std[valid]
            coverage = [100 * np.mean(np.abs(delta) <= k * std) for k in (1, 2)]
            print(f'{layer_id + 1} {state} {len(mean)} {coverage[0]:.2f} {coverage[1]:.2f} {delta.mean()*1000:.3f} {np.sqrt(np.mean(delta**2))*1000:.3f} {np.nanmedian(np.abs(z)):.3f} {np.nanmax(np.abs(z)):.3f} {np.sum(~valid)}', flush=True)
            # PDF only: no raster or tabular output artifacts.
            fig, ax = plt.subplots(figsize=(max(12, min(32, len(mean)/28)), 5))
            x = np.arange(len(mean))
            ax.errorbar(x, mean, yerr=std, fmt='o', markersize=2,
                        linestyle='none', color='tab:blue', elinewidth=0.65,
                        capsize=1.2, label=f'Python mean ±1σ ({len(trials)} trials)')
            ax.plot(x, circuit, marker='*', linestyle='none', color='red',
                    markersize=4.5, label='Circuit (one realization)')
            ax.set(xlabel='Flattened spin index (zero-based)', ylabel='Voltage (V)',
                   title=f'Layer {layer_id+1} — final {state} ({phase}), input {args.sample}')
            ax.text(0.01, 0.02, f'Within ±1σ: {coverage[0]:.2f}% | ±2σ: {coverage[1]:.2f}% | Bias: {delta.mean()*1000:.3f} mV | RMSE: {np.sqrt(np.mean(delta**2))*1000:.3f} mV', transform=ax.transAxes, fontsize=9)
            ax.grid(axis='y', alpha=0.2)
            ax.legend(loc='best')
            fig.tight_layout()
            fig.savefig(output / f'layer_{layer_id+1:02d}_final_{state}.pdf')
            plt.close(fig)


if __name__ == '__main__':
    main()
