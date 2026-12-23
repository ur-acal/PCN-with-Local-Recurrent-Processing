# Launching Guide

## New Pooling Controls: Rows 11-18

These are additional identities, not changes to rows 2-10. Each row covers
16-2, 16-4, 28-2, 28-4 on CIFAR-10 and CIFAR-100: eight rows, 64 new models.

| Row | Reference | Main downsampling | Shortcut | BN | Conv bias | LR / init |
|---|---|---|---|---|---|---|
| 11 | 4 | Stride-2 conv | MaxPool + channel padding | On | Off | 0.1 / WRN |
| 12 | 5 | Stride-2 conv | MaxPool + channel padding | Off | On | 0.1 / WRN |
| 13 | 6 | Stride-2 conv | MaxPool + channel padding | Off | Off | 0.1 / WRN |
| 14 | 7 | Stride-1 conv; shared MaxPool after addition | Channel padding before addition | On | Off | 0.1 / WRN |
| 15 | 8 | Stride-1 conv; shared MaxPool after addition | Channel padding before addition | Off | On | 0.1 / WRN |
| 16 | 9 | Stride-1 conv; shared MaxPool after addition | Channel padding before addition | Off | Off | 0.1 / WRN |
| 17 | Combined control | Stride-1 conv; shared AvgPool after addition | Channel padding before addition | On | Off | 0.01 / PyTorch default |
| 18 | Combined control | Stride-1 conv; shared MaxPool after addition | Channel padding before addition | On | Off | 0.01 / PyTorch default |

All retain WD=1e-3, final dropout=0.25, block dropout=0, 300 epochs, seed 4096,
and the existing WRN-control training recipe. Classifier bias stays enabled;
global average pooling stays unchanged. All learned shortcut convolutions are
removed in these rows, including the first stage's channel-expansion shortcut.

`pool_type=avg|max` selects downsampling, not global pooling. The existing
`WideResNetPoolAfterAddCIFAR` / `WideBasicBlockPoolAfterAdd` implementation is
reused for rows 14-18, exposing `block.pre_pool` after addition and before pooling
for later Claim 1/2 instrumentation. No running diagnostic cohort is changed.
Old `avgpool_*` flags retain their historical layout meaning; `pool_type`
defaults to avg so existing registrations/checkpoints retain their behavior.
The old transition-only `maxpool_downsample_shortcut` mode is unchanged.

From the remote mismatch_analysis root after pulling the committed code:

```bash
module swap slurm slurm/24.05.0.b1
mkdir -p logs/scheduler_slurm logs/slurm_jobs
(
  export ROWS=11,12,13,14,15,16,17,18
  export DATASETS=cifar10,cifar100 SIZES=16_2,16_4,28_2,28_4
  export STAGE=train-test PARALLELISM=4 EVAL_PARALLELISM=8
  export CONDITIONS=max_additive,multiplicative,rms_additive
  export OUTPUT_ROOT="$PWD/logs/wrn_pool_controls_slurm"
  export SIMULATE=0 DRY_RUN=0
  source ./launch_scripts/slurm_run_wrn_controls.sh
) > logs/scheduler_slurm/wrn_pool_controls_train_test.log 2>&1 < /dev/null &
```

The working submission and activation chain is unchanged. Only the scheduler's
allowed row list is extended. Train four at a time; after training, evaluate
eight at a time, with mismatch types sequential. Ten trials at the existing
levels: max 0:0.01:0.10, mul 0:0.05:0.40, RMS 0.25/0.5/0.75/1/1.25.
BN rows have unfused frozen/recalibrated evaluations; BN-free rows have one
branch. Noise excludes BN and conv biases, includes classifier weight/bias.

Outputs: `logs/wrn_pool_controls_slurm/row<11-18>/<dataset>/<size>/`, using
the same manifest/config/checkpoint/evaluation structure as the first campaign.
Submission inventory is under this root's `submissions/`.

```bash
python -m baseline.wrn_control_artifacts pack \
  --output-root "$PWD/logs/wrn_pool_controls_slurm" \
  --archive "$PWD/logs/wrn_pool_controls_results.tar.gz" --allow-incomplete
```

This result archive excludes checkpoints. Best checkpoint files remain under
each row/dataset/size's `checkpoints/` for separate transfer. No real jobs are
launched by unit tests; full-campaign simulation verifies 64 fake training runs,
192 evaluations and packaging under a temporary `SIMULATED` directory.

Quick commands and the required university SLURM environment pattern are in
[Common Launch Commands](common_launch_commands.md). The WRN worker calls the
Python controller directly after Conda activation, with no additional Bash wrapper.

Scientific handoff, comparison reports and pending records now live in the [paper evidence package](../../papers/hardware-native-neural-ode/shared/evidence/generic-mismatch/README.md). This guide stays with the implementation code. Old report/document locations redirect to their canonical paper-folder files.

Work in the `mismatch_analysis` worktree. Commands below are manual launch instructions, not evidence that a job has run. Updated 2026-09-11.

The pinned WRN study is **64 model training runs in eight SLURM jobs plus deferred local row 3**, not the exhaustive 288-combination search. Each SLURM job owns one row and all sizes `16_2,16_4,28_2,28_4` across datasets `cifar10,cifar100` unless filtered.

| Row | Main downsampling | Shortcuts | BN | Conv bias | Location |
|---|---|---|---|---|---|
| 1 | Stride-2 conv | Learned | On | Off | Reuse eight existing models; no new launch |
| 2 | Stride-2 conv | Learned | Off | On | SLURM |
| 3 | Stride-2 conv | Learned | Off | Off | Local, later |
| 4 | Stride-2 conv | AvgPool/padding | On | Off | SLURM |
| 5 | Stride-2 conv | AvgPool/padding | Off | On | SLURM |
| 6 | Stride-2 conv | AvgPool/padding | Off | Off | SLURM |
| 7 | Stride-1 conv then AvgPool | AvgPool/padding | On | Off | SLURM |
| 8 | Stride-1 conv then AvgPool | AvgPool/padding | Off | On | SLURM |
| 9 | Stride-1 conv then AvgPool | AvgPool/padding | Off | Off | SLURM |
| 10 | Standard WRN, as row 1 | Learned | On | Off | SLURM: additional LR/init control |

Rows 2-9: original WRN training recipe, LR=0.1, WRN initialization, **WD=1e-3 and final dropout=0.25**, block dropout=0. Row 10 changes only LR to 0.01 and Conv/Linear initialization to PyTorch default; BN gamma/beta remain 1/0. All have classifier bias. Historical searched BN-free recipes are NOT used. Training is 300 epochs, seed 4096, with existing standard-WRN augmentation and checkpoint-selection settings. LR/init change jointly in row 10.

All new scripts derive the repository from their own location; explicitly setting `REPO_ROOT` is optional. Data defaults to the sibling `../data` locally and remotely. Set `DATA_DIR` only for another location. Activate `scanbase` locally; SLURM workers activate it themselves. Select a new `OUTPUT_ROOT` for a genuinely new experiment.

## 1. SLURM Training

The latest reported WRN submission and outstanding checks are pinned in [pending WRN controls](wrn_controls_pending.md).

Scripts: [scheduler](../launch_scripts/slurm_run_wrn_controls.sh), [one-GPU worker](../launch_scripts/run_wrn_controls.sbatch), [local-only wrapper](../launch_scripts/run_wrn_controls.sh), [controller](../baseline/run_wrn_controls.py).

From the remote mismatch-analysis repository root:

```bash
mkdir -p logs/scheduler_slurm logs/slurm_jobs
( export DRY_RUN=1; source ./launch_scripts/slurm_run_wrn_controls.sh )
```

This prints **eight submissions without submitting**: rows 2,4,5,6,7,8,9,10, each containing eight model/dataset pairs. Then launch:

```bash
(
  export STAGE=train-test PARALLELISM=4 EVAL_PARALLELISM=8
  export CONDITIONS=max_additive,multiplicative,rms_additive
  source ./launch_scripts/slurm_run_wrn_controls.sh
) > logs/scheduler_slurm/wrn_controls_train_test.log 2>&1 < /dev/null &
```

Each sbatch job runs its eight-model row on one GPU: `ising`, 16 CPUs, 72:10:00, `scanbase`, matching the baseline worker resources. SLURM decides placement and simultaneous GPU count. Submission returns after scheduling; jobs survive terminal logout.

The WRN scheduler changes into `REPO_ROOT` before calling `sbatch`, and the batch worker also changes into `REPO_ROOT` before activating Conda and calling Python directly. The redundant `--chdir` option is omitted for compatibility with older submission executables.

### Preserve the working submission environment

Use the existing interactive submission shell (base in the successful examples), with `( source ... )`, not `bash script.sh`. Two references are the posted inline `PCNetBoundaryBN` eight-model loop and the "running with" comment in `slurm_run_rgb_ode_train.sh`. Both call `sbatch` without starting a fresh Bash or activating scanbase first. The latter also documents `module swap slurm slurm/24.05.0.b1` when needed; inspect the selected executable before changing modules.

Observed on BlueHive: the interactive shell selected `/software/slurm/24.05.0.b1/bin/sbatch` (24.05), but `bash -c` selected `/software/slurm/current/bin/sbatch` (16.05.9), which recognizes `--workdir` rather than `--chdir`. This was a shell-environment difference, not a demonstrated Conda problem. Copying only resource headers is insufficient: preserve where and how submission occurs.

The scheduler resolves and logs the absolute `sbatch` executable and version before submission. Real submissions explicitly export `IS_SLURM=1`. Inside each worker, `source activate base` then `conda activate scanbase` runs before selecting its Python; an inherited `PYTHON_BIN` cannot bypass this. The inventory uses the submission shell's Python and does not require activating scanbase. Simulations bypass actual SLURM and therefore cannot validate the university's shell/module setup. Future launcher changes must check this boundary separately.

- `train-test` is the SLURM default. Train up to four models concurrently until the row's training phase finishes. Then evaluate successfully trained models, up to eight concurrently, under max-additive; wait for that condition to finish before multiplicative, then RMS. No training/evaluation overlap, second submission or manual trigger. Set `STAGE=train` explicitly for training only.
- `PARALLELISM=4` controls training processes and `EVAL_PARALLELISM=8` controls evaluation processes per GPU, not per model. Each condition uses the exact standalone evaluator command. Frozen/recalibrated BN are paired within that condition. Failures remain recorded, while other models and conditions continue. GPU capacity and completion within the unchanged 72:10:00 allocation limit are not established by simulation.
- The scheduler records all expected tasks in `submissions/*.json` before submitting, then records each returned job ID. Keep the submission shell environment; the workers activate `scanbase` themselves.
- Filters: e.g. `ROWS=4 DATASETS=cifar100 SIZES=28_2`. Rows 1 and 3 are rejected by this scheduler.
- Default output: `logs/wrn_controls_slurm/row<row>/<dataset>/<size>/`.
- Training command/recipe, code revision, dirty status and SLURM ID: `manifest.json`; resolved trainer settings: `checkpoints/<dataset>/custom_noresize/<model>/baseline_config.json`.
- Training output: `train.log`; progress/completion/failure: `state.json`; verified completion/checkpoint hash: `train_complete.json`.
- Existing successful outputs under this new root are skipped after hash/config verification. Historical row-4/7 checkpoints are not silently substituted; all eight are intentionally trained anew.

### Executable pipeline simulation

Unlike `DRY_RUN=1` (print only), this executes the worker/controller with fake training and evaluation subprocesses, without `sbatch`, CUDA or real training:

```bash
SIMULATE=1 ROWS=4,6 DATASETS=cifar100 SIZES=16_2 \
  CONDITIONS=max_additive,multiplicative,rms_additive \
  OUTPUT_ROOT="$PWD/logs/wrn_control_pipeline_check" \
  bash launch_scripts/slurm_run_wrn_controls.sh
```

All outputs go under `OUTPUT_ROOT/SIMULATED`, with explicit simulated markers and placeholder accuracies. Fake training emits the expected checkpoint path and completion log; fake evaluations create the expected result files through the same completion checks. It validates orchestration, not numerical accuracy or cluster resources. Omit the row/dataset/size filters to exercise all 64 tasks. Tests also cover failed training, missing/wrong checkpoints, failed/incomplete evaluation, concurrent evaluation, and safe reruns. Never merge simulation results into research tables.

### Existing PCN training

The eight submitted Boundary-BN jobs (1874361-1874368), expected settings and outstanding verification are pinned in [pending PCN experiments](pcn_boundary_bn_pending.md).

[PCN scheduler](../launch_scripts/slurm_run_rgb_ode_train.sh) -> [RGB worker](../launch_scripts/run_rgb_ode_train.sh) -> [train_ode_cifar.py](../train_ode_cifar.py). Review the scheduler's dataset/architecture and ODE/t_end maps before sourcing it; its current defaults are not a universal eight-model plan.

For one explicit model, export `PCN`, `ODE_BLOCK`, `T_END`, `INP_CHANNELS`, `OUT_CHANNELS`, `MAX_POOL`, `DATASET_NAME`, `WARMUP_EPOCH=5`, `IS_TIMM=true`, `TIMM_SCHED=cosine`, `PCCONV=PCConv`, then:

```bash
export IS_SLURM=1 REPO_ROOT="$PWD"
sbatch --chdir="$REPO_ROOT" --export=ALL --gres=gpu:1 \
  --output="$REPO_ROOT/logs/slurm_jobs/slurm_%j.out" \
  "$REPO_ROOT/launch_scripts/run_rgb_ode_train.sh"
```

Boundary-BN PCN uses `PCN=PCNetBoundaryBN`, `ODE_BLOCK=ODEXInitFFFB`, `T_END=1.75`. These training jobs are separate from the new WRN schedule.

## 2. SLURM Mismatch Testing

After training, use the same WRN `OUTPUT_ROOT`, training seed, and filters:

```bash
( export STAGE=test; source ./launch_scripts/slurm_run_wrn_controls.sh ) \
  > logs/scheduler_slurm/wrn_controls_test.log 2>&1 < /dev/null &
```

SLURM defaults to max-absolute additive `0:0.01:0.10`, multiplicative `0:0.05:0.40`, then RMS additive `0.25,0.5,0.75,1,1.25`; 10 trials, mismatch seed 123, test batch 128. Conditions execute sequentially, with up to eight models evaluated concurrently per condition. Evaluation reuses the existing [BN](../baseline/run_wrn_bn_recalibration_experiment.py) and [BN-free](../baseline/run_wrn_nobn_mismatch_experiment.py) evaluators, not a new noise implementation.

BN controls produce **unfused frozen-BN and unfused recalibrated-BN** results using the same perturbed weights per pair. Calibration uses 5120 training samples, seed 20240618, batch 128; dropout and BN mismatch are off. BN-free models have one result per trial. Convolution biases are excluded; classifier weight/bias are included. No folding is requested here. Standalone WRN evaluation reads no old PCN comparison CSVs.

Outputs under each model directory: `evaluation/<condition>/run.log`, `full_per_trial.csv`, `full_aggregate.csv`, `full_summary.json`, and verified `complete.json`. Tests require a verified training completion, not merely a best checkpoint from an unfinished/failed run.

Each evaluation verifies the task-specific checkpoint hash before and after testing, model/dataset identity, seed and complete level/trial coverage. `complete.json` stores result hashes; condition-level `state.json` records failures. A model is complete only after all requested conditions succeed. Failed/partial logs are not silently overwritten.

### Pack results for analysis

From the repository root, after the integrated jobs finish:

```bash
python -m baseline.wrn_control_artifacts pack \
  --output-root "$PWD/logs/wrn_controls_slurm" \
  --archive "$PWD/logs/wrn_controls_slurm_results.tar.gz"
```

Download that archive. It contains submission inventories/job IDs, manifests, resolved training configs, training/evaluation logs, completion records, CSV/JSON results and `inventory.json` with each expected task's status. Checkpoints are excluded. External scheduler/SLURM stdout files are unnecessary for normal result analysis because per-task logs are included.

Packing refuses missing/failed tasks or invalid results by default; add `--allow-incomplete` to collect diagnostic evidence with explicit missing-task statuses. Existing archives are never overwritten: choose a new archive name. To test packaging the simulation above, use `--output-root "$PWD/logs/wrn_control_pipeline_check/SIMULATED"` and a separate archive name. The same packer works for local runs.

### Existing PCN mismatch testing

[Scheduler](../launch_scripts/slurm_run_rgb_ode_mismatch_eval.sh) -> [worker](../launch_scripts/run_rgb_ode_mismatch_eval.sh) -> [ode_inference.py](../ode_inference.py). Export these for one checkpoint:

```bash
export MODEL_NAME="<exact checkpoint directory name>"
export MODEL_INDEX="<0-7 comparison index>"
export ARCHITECTURE="WRN_28_2"  # replace with the actual size
export RESULT_TAG="<unique result tag>"
export ODE_BLOCK="ODEXInitFFFB" # must match training dynamics
export PC_CONV="PCConvNoisy" EVAL_MODE="mismatch"
export CONDITIONS="max_additive,multiplicative,rms_additive"
export NOISY_TRIALS=10 BASE_SEED=123
export OUTPUT_ROOT="$PWD/logs/pcn_boundary_bn_mismatch_slurm"
export BN_EVAL_MODE="paired" NOISE_TO_BN="false"
source launch_scripts/slurm_run_rgb_ode_mismatch_eval.sh
```

`paired` is for PCNs with BN: frozen evaluation, recalibration via the WRN routine, then reevaluation; both accuracies appear in `run.log`. Separate `frozen/result.pkl`, `recalibrated/result.pkl`, `trials.json`, `full_aggregate.csv`, `paired_complete.json` live under `<dataset>/<result_tag>/<condition>/`. For historical no-BN PCNs use `BN_EVAL_MODE=legacy` and a separate output root. Dataset/t_end are inferred from the model name; dynamics are explicitly supplied. Default `MODEL_DIR` is this worktree's `saved_ckpt`; a checkpoint symlink or explicit override is needed if files reside elsewhere.

## 3. Local Training

The [shared WRN wrapper](../launch_scripts/run_wrn_controls.sh) defaults to **row 3, all eight pairs, parallelism four**. It uses the active Python unless `PYTHON_BIN` is set. First inspect commands without training:

```bash
conda activate scanbase
DRY_RUN=1 bash launch_scripts/run_wrn_controls.sh
```

When ready to launch independently of the terminal:

```bash
mkdir -p logs/wrn_controls_local
nohup env ROWS=3 STAGE=train PARALLELISM=4 \
  bash launch_scripts/run_wrn_controls.sh \
  > logs/wrn_controls_local/controller.log 2>&1 < /dev/null &
```

Four subprocess slots share the visible GPU; memory capacity is not assumed validated on every machine. Use `CUDA_VISIBLE_DEVICES` and/or lower `PARALLELISM` as needed. Row 3 is not launched by the SLURM scheduler. Default local output is `logs/wrn_controls_local`; old row-3 results remain untouched. Default eight-run execution retrains the three prior successes. To run only the four untrained C10 models set `DATASETS=cifar10`; to retry only C100/16-4 set `DATASETS=cifar100 SIZES=16_4`. Use a new output root after a failed/partial attempt: scripts refuse to overwrite its logs.

For PCN local training, use the same explicit model/channel exports as section 1, activate `scanbase`, set `IS_SLURM=0`, and run `bash launch_scripts/run_rgb_ode_train.sh` instead of `sbatch`. No WRN recipe or PCN dynamics are automatically selected by this instruction.

## 4. Local Mismatch Testing

For the newly trained local row-3 models:

```bash
nohup env ROWS=3 STAGE=test PARALLELISM=4 \
  bash launch_scripts/run_wrn_controls.sh \
  > logs/wrn_controls_local/test_controller.log 2>&1 < /dev/null &
```

Keep the same `OUTPUT_ROOT`/filters/seed as training. Use `STAGE=train-test` during training to have each model's tests follow its successful training automatically. Conditions, exclusions, result paths and completion checks are identical to section 2. A failure is recorded per model; other models continue and the controller ultimately exits nonzero if any failed. No partial log is considered a completed run.

Local evaluation concurrency can reach `PARALLELISM * EVAL_PARALLELISM` processes. With four model slots, use `EVAL_PARALLELISM=1` to cap this at four; the default three allows up to twelve. Choose based on available memory, not the simulation results.

To use the SLURM row-style ordering locally, set `PHASED=1 PARALLELISM=4 EVAL_PARALLELISM=8 CONDITIONS=max_additive,multiplicative,rms_additive`. This replaces the preceding per-model concurrency behavior with a training barrier and sequential conditions, capped at eight evaluation processes total.

For PCN, retain section 2's explicit exports, set `IS_SLURM=0`, and run `bash launch_scripts/run_rgb_ode_mismatch_eval.sh`. This evaluates that selected model sequentially; it does not submit SLURM jobs. Use `nohup` and a unique outer log for logout-safe local execution.

Historical WRN launch paths are indexed in the [paper handoff](../logs/pcn_wrn_robustness_summary/paper_handoff_max_mul.md). The new WRN controller delegates training to [train_baseline_cifar.py](../baseline/train_baseline_cifar.py), with [configs](../baseline/baseline_cifar_configs.py) and shared `TrainerCiFarTimmStyle`; models use [WideResNetCIFAR](../baseline/cifar_resnet.py). Row definitions and override strings are in [wrn_control_specs.py](../baseline/wrn_control_specs.py). This guide does not authorize regenerating or overwriting historical reports.
# Compute-node Git availability

The September 13 log for WRN job 1891478 showed all eight model tasks failing
before training because `git` was absent from the worker PATH. Git is now
optional for provenance: the controller records unavailable commit/status as
null, preserves the error, and records source SHA-256 hashes in the manifest.
Do not require a Git module or alter the Conda/training environment merely to
collect this metadata. A regression test simulates missing Git through the
fake-training and all-three-condition evaluation pipeline.

## PCN Train-to-Mismatch Pipeline (Local and SLURM)

### BlueHive Figure 1 extension — floating-point two-state PCNs

From the `mismatch_analysis` checkout in your BlueHive Bash login shell, run

```bash
module swap slurm slurm/24.05.0.b1 &&
( source ./launch_scripts/submit_fp_s2_mismatch.sh )
```

The launcher submits eight 300-epoch training jobs for the no-BN AvgPool
`S2NoisyIYAsXZAs0` model with Dopri5, `T_END=1.75` and `OFFSET_EPS=0`.
The S2 retry uses 20 epochs of learning-rate warmup to test early training stability.
The original S2 campaign used 5.
It crosses CIFAR-10/100 with sizes 16-2, 16-4, 28-2 and 28-4. Each training job
requests 10 days. A separate 24-hour RGB evaluation job depends on that model's
training ID through `--dependency=afterok:<id>`. It verifies the best checkpoint
and runs the Figure 1 max-additive and multiplicative grids through 0.08 and 0.80,
with ten fixed weight-mismatch draws per nonzero level and base seed 123.

The launcher prints each experiment name and Slurm ID. Retrieve those lines from
the recorded campaigns with

```bash
grep -H '^S2NoisyIYAsXZAs0_.*: [0-9]' logs/scheduler_slurm/fp_s2_mismatch_*/submit.log
```

Compute output is in `logs/slurm_jobs/slurm_<id>.out`. Checkpoints, mismatch
results and the submission manifest are in `logs/pcn_pipeline/<campaign>/`.

### General pipeline

Use [launch_pcn_pipeline.sh](../launch_scripts/launch_pcn_pipeline.sh). It defaults to
both `PCNetNoBatchNorm` and `PCNetBoundaryBN`, CIFAR-10/100, and WRN-like
`16_2,16_4,28_2,28_4`: **16 independent model jobs**. Set `PCNS`, `DATASETS`,
and `SIZES` (space- or comma-separated) to restrict the matrix. This launcher
does not change the older standalone schedulers' model selections.
The pipeline accepts only `PCCONV=PCConv`, paired with `PCConvNoisy` at evaluation;
other activations are rejected before training rather than silently replaced.
Each job holds a sibling `.lock` file descriptor for the entire worker lifetime,
including `STAGE=test`; duplicate workers fail without modifying the active job.
The lock file may remain after exit, but its OS lock is automatically released.

The recipe remains RGB, PCConv, no-X `ODEXInitFFFB`, T=1.75, Dopri5/tolerance
1e-4, SGD LR=0.01, WD=1e-3, batch=128, final dropout=0.25, 300 epochs,
five warmup epochs, and the existing timm cosine/augmentation configuration.
**`REUSE_ACCEPTED_STEP_TRAINING=true` is the launcher default**; explicitly
set `false` to disable it. Pooling remains MaxPool unless `AVG_POOLING=true`.
With `METHOD=euler`, `N_STEPS` defaults to 5; it is forwarded unchanged to
training and evaluation. Pooling/solver/step-count choices have distinct job
directories and checkpoint names (historical Dopri5/MaxPool names are unchanged).

### Submit on SLURM

Use the already-working module selection in the existing login shell. This
script directly calls `sbatch`; it does not activate Conda or call Python on
the login node. The worker retains `source activate base; conda activate scanbase`.

```bash
mkdir -p logs/scheduler_slurm
(
  export BACKEND=slurm STAGE=train-test
  export RUN_ROOT="$PWD/logs/pcn_pipeline/noX_20261021"
  source launch_scripts/launch_pcn_pipeline.sh
) > logs/scheduler_slurm/pcn_pipeline_20261021.log 2>&1 < /dev/null &
```

One GPU allocation per model: train, confirm completion and checkpoint hash,
then execute max-additive, multiplicative and RMS-additive **sequentially**.
SLURM controls concurrency across model jobs. No extra Bash is started after
worker activation: the existing training and evaluation workers are sourced
in that same shell. No Git executable is required.
SLURM stdout/stderr retain the existing repository location:
`logs/slurm_jobs/slurm_<job_id>.out`, not a directory under `RUN_ROOT`.

### Run Locally

Activate `scanbase` in your local shell. The same launcher executes model jobs
sequentially on the visible GPU; it does not assume that all 16 fit concurrently.

```bash
mkdir -p logs/scheduler_slurm
nohup env BACKEND=local STAGE=train-test \
  RUN_ROOT="$PWD/logs/pcn_pipeline/noX_local_20261021" \
  bash launch_scripts/launch_pcn_pipeline.sh \
  > logs/scheduler_slurm/pcn_pipeline_local_20261021.log 2>&1 < /dev/null &
```

For either backend, add `PCNS=PCNetBoundaryBN DATASETS=cifar100 SIZES=28_4`
to run one model. Add `AVG_POOLING=true METHOD=euler N_STEPS=5` to select the
AvgPool/five-step Euler configuration. `STAGE=train` stops after training;
`STAGE=test` uses the **same explicit RUN_ROOT and identical recipe/selectors**
to evaluate its recorded checkpoints. Existing training directories are never
retrained or silently resumed; use a new RUN_ROOT for a new attempt.

### Evaluation and Artifact Contract

Defaults: max-additive `0,0.01,...,0.10`, multiplicative `0,0.05,...,0.40`,
RMS-additive `0.25,0.5,0.75,1.0,1.25`; ten trials at nonzero levels and one
at zero, base seed 123, test batch 128. No-BN uses the existing single-result
evaluation path (`BN_EVAL_MODE=legacy`, not a different model).
Boundary-BN uses paired frozen/recalibrated evaluation, including recalibration
at zero, the existing 5120-image train-subset calibration protocol, and no BN
parameter mismatch. Training failure/collapse prevents evaluation.

Each model has `<RUN_ROOT>/<PCN>/<dataset>/<size>/<solver-pooling-reuse identity>/`:

- `config.json`, `train_complete.json`, `handoff.env`, `state.json`.
- `checkpoints/<exact model name>/*_best_ckpt.pth` and `*_last_ckpt.pth`.
- `logs/train_*.log` and `results/<dataset>/WRN_<size>/<condition>/run.log`.
- No-BN: `result.pkl` per condition. Boundary-BN: `frozen/result.pkl`,
  `recalibrated/result.pkl`, `trials.json`, `full_aggregate.csv`, BN diagnostics,
  and `paired_complete.json` per condition.

The completion record contains full resolved training arguments and a SHA-256
of the exact best checkpoint. The handoff validates its identity/hash before
evaluation; the final status requires all configured levels/trials to contain
finite accuracies. SLURM job IDs/paths are in `<RUN_ROOT>/submissions.tsv`.
No guessed REP number or external checkpoint search is used.

### Isolated Rehearsal (No SLURM Needed)

```bash
BACKEND=local REHEARSAL=1 RUN_ROOT=/tmp/pcn-pipeline-rehearsal-unique \
  bash launch_scripts/launch_pcn_pipeline.sh
```

Use a **new directory outside this repository**. All model jobs run through
the real launcher, training command, recipe, model initialization, optimizer,
checkpoint writer, and evaluation command. Each trains one real batch and
validates one batch. Its best/last checkpoints represent that shortened
dependency, not a fabricated checkpoint or a completed scientific experiment.
Evaluation loads that exact checkpoint, initializes each mismatch type at its
highest configured level, and executes one test batch (plus one calibration
batch and frozen/recalibrated tests for Boundary-BN). The requested full grids,
ten trials, and training recipe remain recorded in the arguments; the shortened
work is explicitly recorded separately.

Execution stops before optional expanded-weight cache generation. These FP
ODE evaluations do not use expanded-weight caches at all, so none are
fabricated. Checkpoints, logs, configs, results, library scratch directories,
and the reserved `expanded_weights/` directory all stay under the rehearsal
root. Installed CIFAR data are read-only inputs; missing data fail preflight
instead of downloading. No production checkpoint is loaded. Rehearsals write
`rehearsal_initialization.json` and status `rehearsed`, **not** `result.pkl` or
`paired_complete.json`; real execution refuses rehearsal roots.

Review `<rehearsal root>/isolation_audit.json`: it checks production checkpoint,
expanded-weight and log metadata before/after, containment of rehearsal files,
and completion of every rehearsed job. Rehearsal artifacts cannot affect real
REP naming, resume/skip checks, dependency records, or result completion.

### Pack Completed Results and Best Checkpoints Separately

Run after the real jobs finish, using the actual RUN_ROOT. Archives must not
already exist. These commands do not exit your interactive SSH shell.

```bash
python pcn_pipeline.py pack --root "$RUN_ROOT" \
  --archive "$PWD/logs/pcn_pipeline_analysis.tar.gz"
python pcn_pipeline.py pack --root "$RUN_ROOT" --checkpoints \
  --archive "$PWD/logs/pcn_pipeline_best_checkpoints.tar"
```

The analysis archive contains small configuration/status/CSV/JSON/pickle/log
files only; it excludes checkpoints, scratch directories and expanded weights.
The checkpoint archive contains only each recorded best checkpoint. Rehearsals
and incomplete jobs are rejected. Extract into a dedicated local directory,
preserving the per-job paths; do not mix their model directories manually.

Validation on 2026-10-21: 47 regression tests passed. The local GPU rehearsed
all 16 default model jobs and all 48 mismatch initializations, plus both
CIFAR-100/28-4 families with AvgPool/five-step Euler and reuse explicitly off.
Both isolation audits reported zero production artifact changes, zero expanded
weights, and zero production evaluation markers. SLURM submission was tested
with a stand-in `sbatch`; the remote cluster environment was not executed.
