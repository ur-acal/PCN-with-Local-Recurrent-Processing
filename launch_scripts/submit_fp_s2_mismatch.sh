#!/usr/bin/env bash
# From the BlueHive Bash login shell in the mismatch_analysis checkout:
# module swap slurm slurm/24.05.0.b1 && ( source ./launch_scripts/submit_fp_s2_mismatch.sh )
(
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export REPO_ROOT="$PWD"
campaign="fp_s2_mismatch_${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export RUN_ROOT="$REPO_ROOT/logs/pcn_pipeline/$campaign"
log_dir="$REPO_ROOT/logs/scheduler_slurm/$campaign"
command -v sbatch >/dev/null || { echo "Source this launcher in the Slurm login shell." >&2; exit 1; }
mkdir -p logs/scheduler_slurm logs/slurm_jobs || exit 1
mkdir "$log_dir" || exit 1
echo "Submission log: $log_dir/submit.log"

export BACKEND=slurm IS_SLURM=1 PCNS=PCNetNoBatchNorm PCCONV=PCConv AVG_POOLING=true
export DATASETS="cifar10 cifar100" SIZES="16_2 16_4 28_2 28_4"
export ODE_BLOCK=S2NoisyIYAsXZAs0 OFFSET_EPS=0 METHOD=dopri5 T_END=1.75 N_STEPS=15
export IS_TIMM=true TIMM_SCHED=cosine WARMUP_EPOCH=20 REUSE_ACCEPTED_STEP_TRAINING=true
export CONDITIONS=max_additive,multiplicative NOISY_TRIALS=10 BASE_SEED=123 TEST_BS=128
export MAX_ADD_LEVELS=0,0.02,0.04,0.06,0.08 MUL_LEVELS=0,0.2,0.4,0.6,0.8
unset SBATCH_DEPENDENCY REHEARSAL REHEARSAL_ROOT

(
  export STAGE=train SBATCH_TIMELIMIT=10-00:00:00
  source ./launch_scripts/launch_pcn_pipeline.sh || exit 1

  # Test submissions append to the same manifest. Snapshot the training rows first.
  mapfile -t parents < "$RUN_ROOT/submissions.tsv" || exit 1
  export STAGE=test SBATCH_TIMELIMIT=24:00:00
  for parent in "${parents[@]}"; do
    IFS=$'\t' read -r train_id PCNS DATASETS SIZES _ <<< "$parent"
    export SBATCH_DEPENDENCY="afterok:${train_id%%;*}"
    source ./launch_scripts/launch_pcn_pipeline.sh || exit 1
  done
) 2>&1 | tee "$log_dir/submit.log"
)
