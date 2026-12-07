# Diagnostic scripts

## Expanded FF/FB circuit layout

`plot_expanded_matrix_layout.py` reads a **trusted hardware-validation pickle**
and writes a separate PDF per spatial/channel pattern (`<output_stem>_pattern_1.pdf`,
etc.), with text scaled to each page size. It displays
FB-transpose on the left, a shared y vector in the middle, FF on the right,
and z / measured-ReLU(z) below. Every stored CSR slot is occupied, including
zero-weight couplers. Vectors show layout, not sampled voltage values.

```bash
python diagnostic_scripts/plot_expanded_matrix_layout.py \
  /path/to/10samples_dopri5.pkl --trial 0 \
  --output /path/to/expanded_matrix_layout.pdf
```

Patterns are contiguous stages with the same output channel count and spatial
size. Channel-expansion layers belong to their destination stage; each page
lists all members and preferentially plots a non-expansion representative.
Geometry inference supports the exported square, same-padded, stride-one 3×3
PC convolutions (spatial side at least 3), rejecting incompatible exports.
Each structural coupler is an inset vector square, separated from adjacent
couplers. All vector elements are physically square cells, not divided stripes.
All cells and wires are drawn: blue for matrix inputs, red for
matrix outputs. Dense patterns get larger pages automatically. Loading the whole
pickle requires sufficient RAM.

## Hardware bank downsampling

`downsample_coupler_bank.py` retains native CSV values verbatim and writes a
manifest with source/output hashes and selected rows. Its default coupler mode
is unchanged. `--kind wta-buffer` instead preserves `Vin,Vout_1,...,Vout_100`
and selects adaptive rows separately for every corner, prioritizing the worst
linear-interpolation error across all 100 buffer curves.

```bash
# Rebuild into a new directory; existing destinations are never overwritten.
python diagnostic_scripts/downsample_coupler_bank.py --kind wta-buffer \
  --source hardware_data/mc_45_corners/wta/Buffer_raw \
  --output /tmp/wta_buffer_rebuilt --points 150
```

The versioned WTA `Buffer/` bank contains 150 rows per curve. Full-resolution
sources are retained locally in ignored `Buffer_raw/`; they are not needed at
runtime. See `docs/wta_no_feedback.md` for interpolation fidelity and the
unchanged nominal-curve selection. Do not uniformly downsample these sharp
buffer transitions or recompute the nominal medoid on the adaptive grid.

The model-dependent scripts default to the latest CiFAIR-100 checkpoint. Set
`MODEL_NAME` and `MODEL_DIR` to inspect another checkpoint; the CIFAR task and
input representation are inferred from the model name. The latest CiFAIR-10
checkpoint is the other built-in default and is selected by supplying its model
name (or by passing `--model_name` and `--model_dir` directly).

```bash
./diagnostic_scripts/run_print_quant_timing.sh
./diagnostic_scripts/run_print_weight_distribution.sh

# Paired one-batch forward: propagated output SNR after every ODE layer.
./diagnostic_scripts/run_print_layer_snr.sh

# Paired clean/all-on forward: propagated SINAD and equivalent ENOB.
./diagnostic_scripts/run_print_layer_sinad.sh

# Exact per-layer, per-toggle-step deterministic/total current statistics.
./diagnostic_scripts/run_print_toggle_current_stats.sh

# Full-train-set summing-current histograms for one or more Level-3 corners.
# Produces deterministic/total and FF/FB-separated/combined plot collections.
./diagnostic_scripts/run_plot_toggle_current_distributions.sh \
  --corners FS_V2_T1

# Exact pulse-slice z/y trajectories for every layer in one forward pass,
# with paired equivalence validation.
./diagnostic_scripts/run_plot_spin_trajectories.sh

# Optionally run the full test accuracy with first-batch instrumentation.
./diagnostic_scripts/run_plot_spin_trajectories.sh --full_accuracy

# With no curve flags or corners, plot both complete 4500-curve banks.
./diagnostic_scripts/run_plot_corner_curves.sh

# Plot one Monte Carlo mean curve for each of the 45 hardware corners.
./diagnostic_scripts/run_plot_corner_mean_curves.sh

# Plot selected corner banks only.
./diagnostic_scripts/run_plot_corner_curves.sh \
  --nonlinear_R --relu --corners "tt_v1_t0,fs_v2_t0"

# Reproduce the existing accuracy histogram and violin PDFs unchanged.
./diagnostic_scripts/run_plot_accuracy_distributions.sh
```

The accuracy launcher accepts `BASELINE_DIR`, `PATCHED_DIR`, and `OUTPUT_DIR`
environment overrides. The quantization/timing script accepts `--csv PATH`.

The runtime scripts use the up-to-date 45-corner configuration. Override their
defaults with `MODEL_NAME`, `MODEL_DIR`, `CORNER`, `TRIAL`, and `BATCH_SIZE`; both accept
`--seed`, `--device`, and `--csv PATH` where applicable. The trajectory
launcher additionally accepts optional `LAYER`, plus `TOGGLE_STEP` and
`N_SPINS`. If `LAYER` is omitted, every ODE layer is recorded. Their
instrumentation is installed only inside the diagnostic process and does not change `ode_pc.py` or production
launch scripts.

The current-distribution launcher also accepts `--corners` with a comma-separated
list or `all`. It evaluates the training split with evaluation preprocessing in
two bounded-memory passes, reports train accuracy, and writes fitted-Gaussian
95% intervals and histogram data alongside the plots.
