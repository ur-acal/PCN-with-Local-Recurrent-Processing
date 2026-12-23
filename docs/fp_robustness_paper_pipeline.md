# Floating-Point Paper Robustness: Models, Pipelines, and Figure

Scope: ordinary floating-point RGB CIFAR weight-mismatch inference from this
repository. This is GENERIC_MISMATCH evidence, not the later cascode,
1022-ReLU, PWM, quantized, or hardware-aware training experiments. No new jobs
were launched while preparing this guide.

## Start From the Manuscript Figure

The paper includes
[`figures/combined_cifar10_cifar100_max_mul.pdf`](../../papers/pwm-ds-toggle/figures/combined_cifar10_cifar100_max_mul.pdf)
in [`sec_1_intro.tex`](../../papers/pwm-ds-toggle/sections/sec_1_intro.tex),
as `fig:weight_mismatch`. The corresponding experiment description is in
[`sec_3_robust_network_design.tex`](../../papers/pwm-ds-toggle/sections/sec_3_robust_network_design.tex).

Its matching analysis configuration is
[`no_bn_vs_frozen_bn_euler_only/panels/combined_cifar10_cifar100_max_mul.pdf`](../../papers/hardware-native-neural-ode/shared/evidence/generic-mismatch/plots/pcn_avg_paper_ranges/no_bn_vs_frozen_bn_euler_only/panels/combined_cifar10_cifar100_max_mul.pdf).
This uses one fixed trained configuration per curve, not a per-level best-model
envelope or the retrospective top-three WRN ranking.

| Curve | Actual model | Checkpoint source |
|---|---|---|
| D-PCN | `PCNetNoBatchNorm`, `PCConv`, no-X `ODEXInitFFFB`, AvgPool, five-step Euler, T=1.75 | `logs/pcn_pipeline/avgpool_20261021_173827_euler5/PCNetNoBatchNorm/`; jobs 2189930-2189937 |
| WRN | Original standard WRN, W0, original unfused frozen BN | `checkpoint/baselines/<dataset>/custom_noresize/wrn_<size>_cifar/` |
| WRN-AvgPool | Row 7, R7, AvgPool main downsampling plus parameter-free padding shortcuts, unfused frozen BN | `checkpoint/baselines_wrn_controls/row7/`; historical remote training root `logs/wrn_controls_slurm/row7/`, job 1901148 |

All three cover CIFAR-10/100 and `16_2,16_4,28_2,28_4`. The PCNs have 7/13 PC
layers, including the first mapping, stage widths 32/64/128 or 64/128/256, and
the corresponding spatial transitions. They are not exactly parameter- or
compute-matched networks.

The Boundary-BN plot is a separate supplementary configuration:
[`boundary_bn_recal_vs_recal_bn_euler_only`](../../papers/hardware-native-neural-ode/shared/evidence/generic-mismatch/plots/pcn_avg_paper_ranges/boundary_bn_recal_vs_recal_bn_euler_only).
Do not use that folder to describe the paper's no-BN/frozen-BN figure.

The manuscript PDF is a copied, older-styled asset, not a live link. Its SHA-256
on this audit is `a6969f1723425dad72760861393a323cf41fca126ae80ada925038dd72953f94`;
it is not byte-identical to the latest analysis PDF. Regenerating analysis plots
does not automatically replace the paper asset. No manuscript file was changed.

## Training and Checkpoint Selection

| Setting | D-PCN | W0 | R7 |
|---|---:|---:|---:|
| Epochs | 300 | 300 | 300 |
| Training batch size | 128 | 128 | 128 |
| Learning rate | 0.01 | 0.1 | 0.1 |
| Weight decay | 0.001 | 0.0005 | 0.001 |
| Final dropout | 0.25 | 0 | 0.25 |
| Optimizer / schedule | SGD / cosine | SGD / cosine | SGD / cosine |
| Warmup epochs | 5 | 5 | 5 |

All are scratch RGB CIFAR models without mismatch injection or distillation.
The workers use the existing TIMM-style augmentation/training infrastructure.
WRN's `test_batch_size=1024` in saved training configurations is its clean
evaluation batch size, not its training batch size. Mismatch tests use 128.

The evaluated files are `*_best_ckpt.pth`, selected by clean test accuracy at
recorded evaluations, not by mismatch robustness. This uses the test set for
checkpoint selection; it is not selection on a separate validation split.
Each experiment is a trained checkpoint, not ten training-seed replications.
The PCN training record has `seed=null`; do not promise bitwise reproduction of
its training merely from the fixed mismatch seed 123.

Inspect these saved records before relying on current defaults:

- PCN: each model's `config.json` and `train_complete.json` under its campaign.
- W0: `checkpoint/baselines/<dataset>/custom_noresize/<model>/baseline_config.json`.
- R7: `logs/wrn_controls_analysis_minimal.tar.gz`, member
  `row7/<dataset>/<size>/checkpoints/<dataset>/custom_noresize/<model>/baseline_config.json`.
- [Euler checkpoint/source manifest](../../papers/hardware-native-neural-ode/shared/evidence/generic-mismatch/pcn_euler5_avgpool_claim_audit_manifest.json).

## PCN: The Chained Training and Evaluation Pipeline

Execution chain:

```text
source launch_scripts/launch_pcn_pipeline.sh
  -> sbatch launch_scripts/run_pcn_pipeline.sh       (one model / GPU job)
     -> source activate base; conda activate scanbase
     -> pcn_pipeline.py prepare
     -> source run_rgb_ode_train.sh -> train_ode_cifar.py -> TrainerCiFarTimmStyle
     -> pcn_pipeline.py handoff -> exact checkpoint name and SHA-256 validation
     -> source run_rgb_ode_mismatch_eval.sh -> ode_inference.py
     -> pcn_pipeline.py finish -> complete grid/trial validation and state.json
```

Relevant code: [launcher](../launch_scripts/launch_pcn_pipeline.sh),
[worker](../launch_scripts/run_pcn_pipeline.sh),
[handoff/completion contract](../pcn_pipeline.py),
[training worker](../launch_scripts/run_rgb_ode_train.sh),
[evaluation worker](../launch_scripts/run_rgb_ode_mismatch_eval.sh).

Run the following only to start an intentional NEW campaign. From the remote
worktree root, use the existing submission shell with the known-working SLURM
module selected. Do not add an outer `bash -c` or activate another environment
on the login node. Worker activation is already inside the scripts.

```bash
mkdir -p logs/scheduler_slurm
(
  export BACKEND=slurm STAGE=train-test
  export RUN_ROOT="$PWD/logs/pcn_pipeline/fp_euler_avg_$(date +%Y%m%d_%H%M%S)"
  export PCNS=PCNetNoBatchNorm
  export DATASETS=cifar10,cifar100 SIZES=16_2,16_4,28_2,28_4
  export PCCONV=PCConv ODE_BLOCK=ODEXInitFFFB
  export AVG_POOLING=true METHOD=euler N_STEPS=5 T_END=1.75
  export REUSE_ACCEPTED_STEP_TRAINING=true
  export CONDITIONS=max_additive,multiplicative
  export MAX_ADD_LEVELS=0,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.1
  export MUL_LEVELS=0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8
  export NOISY_TRIALS=10 BASE_SEED=123 TEST_BS=128
  source launch_scripts/launch_pcn_pipeline.sh
) > logs/scheduler_slurm/fp_euler_avg_train_test.log 2>&1 < /dev/null &
```

This submits eight model jobs. Inside each GPU allocation, training finishes
first, then the two mismatch types run sequentially; levels and trials are
sequential. SLURM controls concurrency between model jobs. The pipeline's
historical default grid stops at multiplicative 0.40, so the explicit extended
grid above is necessary for a new one-pass run through 0.80.

For local use, activate the intended local Python environment and use the same
exports with `BACKEND=local`, then `bash launch_scripts/launch_pcn_pipeline.sh`.
Local model jobs execute sequentially. For the supplementary Boundary-BN family,
use `PCNS=PCNetBoundaryBN`; it produces paired frozen/recalibrated evaluations.

`STAGE=train` trains only. `STAGE=test` reuses the recorded best checkpoints,
with the same explicit run root, recipe, selectors and grids. It does not train
again. Do not change the recorded campaign's grids in place to extend an old
run: use a separate evaluation output root instead. New training requires a new
`RUN_ROOT`; no silent resume or overwrite is performed.

Outputs: `RUN_ROOT/submissions.tsv`, `planned_jobs.tsv`, and each model's
`config.json`, `train_complete.json`, `handoff.env`, `state.json`,
`checkpoints/`, `logs/`, `results/`, and `expanded_weights/`.
Scheduler stdout/stderr stays at `logs/slurm_jobs/slurm_<job_id>.out`.
`state.json` is marked complete only after the pipeline validates the result
grids and trial counts; inspect the result pickle/CSVs as the numerical evidence.
See [the pipeline guide](launching_guide.md#pcn-train-to-mismatch-pipeline-local-and-slurm)
for isolated rehearsal and packing.

## WRN Pipelines

### R7: Existing Control Pipeline

```text
source slurm_run_wrn_controls.sh, ROWS=7
  -> sbatch run_wrn_controls.sbatch
     -> activate base, then scanbase
     -> python -m baseline.run_wrn_controls --phased
        -> baseline/train_baseline_cifar.py       (up to 4 training processes)
        -> wait for row training to finish
        -> baseline/run_wrn_bn_recalibration_experiment.py
           (up to 8 models; one mismatch type at a time; both BN columns saved)
```

```bash
mkdir -p logs/scheduler_slurm
(
  export ROWS=7 STAGE=train-test PARALLELISM=4 EVAL_PARALLELISM=8
  export DATASETS=cifar10,cifar100 SIZES=16_2,16_4,28_2,28_4
  export CONDITIONS=max_additive,multiplicative
  export OUTPUT_ROOT="$PWD/logs/fp_r7_$(date +%Y%m%d_%H%M%S)"
  source launch_scripts/slurm_run_wrn_controls.sh
) > logs/scheduler_slurm/fp_r7_train_test.log 2>&1 < /dev/null &
```

Use `DRY_RUN=1` with a separate root to print submissions without submitting.
The row recipe is pinned in [wrn_control_specs.py](../baseline/wrn_control_specs.py).
The evaluation grids are pinned in [run_wrn_controls.py](../baseline/run_wrn_controls.py)
and stop at multiplicative 0.40. `MUL_LEVELS` does NOT extend this controller;
use the standalone evaluator for the extension.

### W0: Original Baseline Pipeline

Historical chain:
[`slurm_run_baseline.sh`](../launch_scripts/slurm_run_baseline.sh)
-> [`run_baseline_cifar_train.sh`](../launch_scripts/run_baseline_cifar_train.sh)
-> `baseline/train_baseline_cifar.py` -> best checkpoint ->
`baseline/run_baseline.py` for its original additive/multiplicative tests.

Do NOT source that historical scheduler as a targeted paper rerun: it hardcodes
the old repository path and submits extra architectures. The baseline worker
accepts explicit `REPO_ROOT`, `MODEL_NAME`, `DATASET_NAME`, `MODEL_OUTPUT_DIR`,
`OUTPUT_DIR`, and `RUN_EVAL`. For a targeted W0 retrain, submit that worker directly
for each `wrn_<size>_cifar` and dataset, using fresh output directories.
Set `CASE_NAME=custom_noresize PRETRAINED=false PREFER_RESIZE=false`,
`DISTILL_METHOD=none`, and `EXTRA_OVERRIDE=eval_every=5`.

`RUN_EVAL=true` runs the old evaluator's noise-to-normalization false/true
branches. That is NOT the later paired frozen/recalibrated evaluator used in the
figure's consolidated values. Set `RUN_EVAL=false` if following training with
the paired evaluator below. There is no current single shared W0/R7/PCN launcher
that reproduces this whole paper figure automatically.

## Mismatch Evaluation and the Later Extension

The recorded PCN campaign originally evaluated additive 0-0.10 and
multiplicative 0-0.40. The separate
`logs/mul_to1_20261102_163946/` campaign evaluates the SAME no-BN PCN and WRN
checkpoints at 0.45-1.00. Its `models.tsv` records exact remote checkpoint paths.
The companion Boundary-BN extension is under
`logs/boundary_bn_mul_to1_20261102_164557/` and is not used for the main FP figure.

- PCN: [run_rgb_ode_mismatch_eval.sh](../launch_scripts/run_rgb_ode_mismatch_eval.sh)
  accepts `MODEL_NAME`, `MODEL_DIR`, `MODEL_INDEX`, `ARCHITECTURE`, `RESULT_TAG`,
  `METHOD=euler`, `N_STEPS=5`, `ODE_BLOCK=ODEXInitFFFB`, `BN_EVAL_MODE=legacy`,
  `CONDITIONS`, `MAX_ADD_LEVELS`, `MUL_LEVELS`, `NOISY_TRIALS`, `BASE_SEED`,
  `TEST_BS`, `OUTPUT_ROOT`, and `EXPANDED_W_DIR`. `MODEL_DIR` is the directory
  ABOVE the model-name directory. Use fresh evaluation/cache roots and the
  dataset/size model index 0-7 used by the original campaign.
- WRN: [run_wrn_bn_recalibration_experiment.py](../baseline/run_wrn_bn_recalibration_experiment.py)
  accepts `--noise_levels` dynamically. It evaluates both frozen and recalibrated
  BN on the same noisy weights; the FP figure uses its frozen column.
- The optional [extension launcher](../launch_scripts/slurm_eval_mul_extended.sh)
  supports `check`, `dry-run`, and `submit`, but selects a 48-model superset
  including adaptive PCNs and extra WRNs. It is not an exact figure-only launcher.
  Read [its existing instructions](common_launch_commands.md#multiplicative-extension-to-10)
  before using it. Its `check` writes an inventory; it is not strictly read-only.

Example for one existing W0 checkpoint (change dataset, architecture, model and
checkpoint explicitly for R7 or another counterpart):

```bash
python -u baseline/run_wrn_bn_recalibration_experiment.py \
  --mode full --standalone --pcn_reference_policy none \
  --datasets cifar10 --architectures WRN_16_2 --case custom_noresize \
  --model_name_override wrn_16_2_cifar \
  --checkpoint_override "$CKPT" --data_dir ../data \
  --mismatch_types multiplicative --noise_levels 0,0.2,0.4,0.6,0.8 \
  --noisy_trials 10 --seed 123 --batch_size 128 --num_workers 2 \
  --calibration_num_samples 5120 --calibration_batch_size 128 \
  --calibration_subset_seed 20240618 --calibration_num_workers 2 \
  --mismatch_parameter_policy existing --output_dir "$NEW_OUTPUT"
```

Set `CKPT` to the exact existing best file and `NEW_OUTPUT` to a new directory.
For max-abs-additive, use `--mismatch_types additive --additive_scale_mode max_abs`
and `--noise_levels 0,0.02,0.04,0.06,0.08`, with a separate output directory.
This direct Python command runs locally in an activated environment. For SLURM,
use the existing extension worker pattern; do not invoke the training scheduler
merely to evaluate existing checkpoints.

Protocol: full 10,000-image test set, ten fixed Gaussian mismatch realizations
per nonzero level, base mismatch seed 123, and one clean PCN evaluation at zero.
The WRN paired evaluator retains ten trial rows even at zero. Perturbations stay
fixed across all test images in a trial. Max-abs-additive scales Gaussian error
by each parameter tensor's maximum absolute weight; multiplicative error scales
with the weight itself. No normalization-parameter mismatch, thermal/read noise,
or per-batch resampling is used. The frozen WRN branch does not recalibrate BN;
the companion recalibrated branch uses 5120 training images, subset seed 20240618.
The evaluators' parameter policies are not blindly interchangeable: keep the
recorded `existing` WRN policy and PCN's `noise_to_conv_bias=false` settings.

## From Saved Results to the Paper Plot

The persistent plotter is [plot_pcn_paper_ranges.py](../baseline/plot_pcn_paper_ranges.py):

1. `collect()` reads `pcn_euler5_avgpool_claim_audit.csv` for Euler PCNs and
   `robustness_report_values.csv` for W0/R7 at the original levels.
2. `load_campaign()` reads raw extension PCN pickles and WRN per-trial/aggregate
   CSVs from the two fixed extension campaign directories.
3. `--euler-only --group no_bn_vs_frozen_bn_euler_only` fixes PCN to the no-BN
   Euler model, WRNs to W0-F/R7-F, renames the curve D-PCN and excludes R14.
4. `--combined-only` uses 0/2/4/6/8% additive and 0/20/40/60/80% multiplicative
   values; each plotted point is a trial mean, never a per-point model maximum.

To redraw the existing evidence, without any training/inference:

```bash
python -m baseline.plot_pcn_paper_ranges --combined-only --euler-only \
  --group no_bn_vs_frozen_bn_euler_only
```

This overwrites the analysis PDF linked at the top, NOT the manuscript PDF.
The Boundary-BN folder is redrawn by selecting its own group explicitly, but is
outside the main FP figure's model selection.

Fresh training/evaluation roots are NOT automatically discovered by this plotter.
The historical snapshots and campaign roots are pinned in `collect()`. Also,
`audit_pcn_euler5_avgpool.py` currently validates the original two-PCN-family,
original-grid campaign inventory. A new eight-model or extended-grid campaign
cannot simply be substituted and assumed to refresh every snapshot. Integrating
new experimental results requires explicit source configuration/validation;
`--output-dir` changes only the destination, not the input campaigns.

After reviewing a regenerated figure and its provenance, a separate deliberate
copy to the manuscript's `figures/` directory is required to update the paper.
Do not replace the published asset merely to redraw or inspect the evidence.

