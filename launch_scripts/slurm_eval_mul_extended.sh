#!/bin/bash -l
#SBATCH -p ising
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -t 72:10:00
#SBATCH -o logs/slurm_jobs/slurm_%j.out

# Source with check, dry-run, or submit. Submission stays in the caller's shell
# environment. Workers use the established base -> scanbase activation pattern.
# No training, existing result overwrite, or changes to existing SLURM scripts.
# Defaults: no-BN AvgPool PCNs, both solvers; multiplicative-selected WRN top3
# plus original baseline/AvgPool-main/MaxPool-main, deduplicated per dataset.
# Override checkpoint roots below if the historical models live elsewhere.
(
  set -euo pipefail
  SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$SCRIPT")/.." && pwd)}"
  cd "$REPO_ROOT"

  if [[ "${1:-}" == --wrn-worker ]]; then
    source activate base
    conda activate scanbase
    [[ -s "$EVAL_CHECKPOINT" ]] || { echo "Missing checkpoint: $EVAL_CHECKPOINT"; exit 3; }
    mkdir -p "$EVAL_OUTPUT"
    python -u baseline/run_wrn_bn_recalibration_experiment.py \
      --mode full --standalone --pcn_reference_policy none \
      --checkpoint_override "$EVAL_CHECKPOINT" --model_name_override "$EVAL_MODEL" \
      --datasets "$EVAL_DATASET" --architectures "WRN_$EVAL_SIZE" \
      --mismatch_types multiplicative --noise_levels "$MUL_LEVELS" \
      --noisy_trials "$NOISY_TRIALS" --seed "$BASE_SEED" \
      --data_dir "$DATA_DIR" --output_dir "$EVAL_OUTPUT" \
      --batch_size "$TEST_BS" --num_workers 2 --case custom_noresize \
      --calibration_num_samples 5120 --calibration_batch_size 128 \
      --calibration_subset_seed 20240618 --calibration_num_workers 2 \
      --mismatch_parameter_policy existing
    [[ -s "$EVAL_OUTPUT/full_aggregate.csv" && -s "$EVAL_OUTPUT/full_per_trial.csv" ]]
    exit
  fi

  action="${1:-check}"
  case "$action" in check|dry-run|submit) ;; *) echo 'Use: source launch_scripts/slurm_eval_mul_extended.sh check|dry-run|submit'; exit 2 ;; esac
  export MUL_LEVELS="${MUL_LEVELS:-0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,1.00}"
  export NOISY_TRIALS="${NOISY_TRIALS:-10}" BASE_SEED="${BASE_SEED:-123}" TEST_BS="${TEST_BS:-128}"
  export DATA_DIR="${DATA_DIR:-$REPO_ROOT/../data}"
  export EVAL_DATA_DIR="$DATA_DIR"
  export RUN_TAG="${RUN_TAG:-mul_extended_1p0}"
  [[ "$RUN_TAG" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'Invalid RUN_TAG'; exit 2; }
  root="$REPO_ROOT/logs/$RUN_TAG"
  mkdir -p "$root" "$REPO_ROOT/logs/slurm_jobs" "$REPO_ROOT/logs/scheduler_slurm"
  manifest="$root/checkpoints.tsv"
  partial="$root/checkpoints.partial.tsv"
  : > "$partial"
  missing=0

  record() {
    local family="$1" dataset="$2" size="$3" index="$4" method="$5" steps="$6" pattern="$7"
    shift 7
    local -a matches=()
    local path
    while IFS= read -r path; do matches+=("$path"); done < <(
      for path in "$@"; do
        [[ ! -d "$path" ]] || find "$path" -type f -name "$pattern" -size +0c -exec realpath {} \;
      done | sort -u
    )
    if [[ ${#matches[@]} != 1 ]]; then
      echo "CHECK FAILED $family/$dataset/$size: ${#matches[@]} checkpoints; searched: $*"
      printf '  %s\n' "${matches[@]}"
      missing=$((missing+1))
      return
    fi
    local checkpoint="${matches[0]}" model
    model="$(basename "$checkpoint" _best_ckpt.pth)"
    case "$family" in
      W0|W2) model="wrn_${size}_cifar" ;;
      R*) model="wrn_${size}_cifar_control_r${family#R}" ;;
    esac
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$family" "$dataset" "$size" "$checkpoint" "$model" "$method" "$steps" "$index" >> "$partial"
    echo "OK $family/$dataset/$size: $checkpoint"
  }

  for dataset in cifar10 cifar100; do
    index=0
    [[ "$dataset" != cifar100 ]] || index=4
    for size in 16_2 16_4 28_2 28_4; do
      record pcn-avg-adaptive "$dataset" "$size" "$index" dopri5 15 'TIMMPCNetNoBatchNorm_*_best_ckpt.pth' \
        "${PCN_ADAPTIVE_ROOT:-$REPO_ROOT/logs/pcn_pipeline/avgpool_20261021_173827_dopri5}/PCNetNoBatchNorm/$dataset/$size/ODEXInitFFFB_dopri5_n15_t1.75_avgtrue_reusetrue/checkpoints"
      record pcn-avg-euler5 "$dataset" "$size" "$index" euler 5 'TIMMPCNetNoBatchNorm_*_best_ckpt.pth' \
        "${PCN_EULER_ROOT:-$REPO_ROOT/logs/pcn_pipeline/avgpool_20261021_173827_euler5}/PCNetNoBatchNorm/$dataset/$size/ODEXInitFFFB_euler_n5_t1.75_avgtrue_reusetrue/checkpoints"
      name="wrn_${size}_cifar"
      pattern="custom_noresize_${dataset}_${name}_best_ckpt.pth"
      record W0 "$dataset" "$size" "$index" none 0 "$pattern" \
        "${WRN_BASELINE_ROOT:-$REPO_ROOT/checkpoint/baselines}/$dataset" \
        "$REPO_ROOT/logs/baselines/checkpoints/$dataset"
      if [[ "$dataset" == cifar10 ]]; then
        record W2 "$dataset" "$size" "$index" none 0 "$pattern" \
          "${WRN_FINALDROP_ROOT:-$REPO_ROOT/checkpoint/baselines_wd1e3_finaldrop025}/$dataset"
      fi
      rows=(7 14)
      [[ "$dataset" != cifar100 ]] || rows+=(4)
      for row in "${rows[@]}"; do
        source_root="${WRN_CONTROLS_ROOT:-$REPO_ROOT/logs/wrn_controls_slurm}"
        [[ "$row" != 14 ]] || source_root="${WRN_POOL_ROOT:-$REPO_ROOT/logs/wrn_pool_controls_slurm}"
        name="wrn_${size}_cifar_control_r${row}"
        record "R$row" "$dataset" "$size" "$index" none 0 \
          "custom_noresize_${dataset}_${name}_best_ckpt.pth" "$source_root/row$row/$dataset/$size"
      done
      index=$((index+1))
    done
  done
  [[ "$missing" == 0 && $(wc -l < "$partial") == 48 ]] || {
    echo "Preflight failed: $missing missing/ambiguous tasks. Nothing submitted. Check $partial and checkpoint-root overrides."
    exit 3
  }
  mv "$partial" "$manifest"
  echo "Checkpoints: 48/48 (16 PCNs + 32 WRNs). Inventory: $manifest"
  [[ "$action" != check ]] || exit 0
  [[ -d "$DATA_DIR" ]] || { echo "Dataset directory missing: $DATA_DIR"; exit 3; }
  [[ ! -s "$root/submissions.tsv" ]] || { echo "Already submitted; inspect $root/submissions.tsv. Use a new RUN_TAG only for an intentional new campaign."; exit 3; }
  echo "Submission executable: $(command -v sbatch)"
  sbatch --version

  while IFS=$'\t' read -r family dataset size checkpoint model method steps index; do
    output="$root/results/$family/$dataset/WRN_$size"
    [[ ! -e "$output" ]] || { echo "Refusing existing output: $output"; exit 3; }
  done < "$manifest"
  while IFS=$'\t' read -r family dataset size checkpoint model method steps index; do
    export EVAL_CHECKPOINT="$checkpoint" EVAL_MODEL="$model" EVAL_DATASET="$dataset" EVAL_SIZE="$size"
    export EVAL_OUTPUT="$root/results/$family/$dataset/WRN_$size"
    export IS_SLURM=1
    worker=("$SCRIPT" --wrn-worker)
    if [[ "$family" == pcn-* ]]; then
      export MODEL_NAME="$model" MODEL_DIR="$(dirname "$(dirname "$checkpoint")")"
      export MODEL_INDEX="$index" ARCHITECTURE="WRN_$size" RESULT_TAG="WRN_$size"
      export METHOD="$method" N_STEPS="$steps" ODE_BLOCK=ODEXInitFFFB PC_CONV=PCConvNoisy
      export CONDITIONS=multiplicative DATASETS="$dataset" EVAL_MODE=mismatch
      export BN_EVAL_MODE=legacy NOISE_TO_BN=false FORCE_RERUN=false
      export OUTPUT_ROOT="$root/results/$family" SHARD_ID=0
      export EXPANDED_W_DIR="$root/expanded_weights/$family/$dataset/WRN_$size"
      unset REHEARSAL_ROOT
      worker=("$REPO_ROOT/launch_scripts/run_rgb_ode_mismatch_eval.sh")
    fi
    args=(--parsable --chdir="$REPO_ROOT" --output="$REPO_ROOT/logs/slurm_jobs/slurm_%j.out"
          --gres=gpu:1 --job-name="mul1-${family}-${dataset}-${size}" --export=ALL "${worker[@]}")
    if [[ "$action" == dry-run ]]; then
      printf 'WOULD SUBMIT %s/%s/%s: ' "$family" "$dataset" "$size"
      printf '%q ' sbatch "${args[@]}"
      printf '\n  checkpoint=%s output=%s levels=%s method=%s n_steps=%s\n' "$checkpoint" "$EVAL_OUTPUT" "$MUL_LEVELS" "$method" "$steps"
    else
      jid=$(sbatch "${args[@]}")
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$jid" "$family" "$dataset" "$size" "$checkpoint" "$EVAL_OUTPUT" >> "$root/submissions.tsv"
      echo "submitted job $jid: $family/$dataset/$size; levels=$MUL_LEVELS; output=$EVAL_OUTPUT"
    fi
  done < "$manifest"
)
