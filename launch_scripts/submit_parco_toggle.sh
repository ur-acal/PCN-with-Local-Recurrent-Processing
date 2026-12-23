#!/usr/bin/env bash
# Section V. Source from the module-configured BlueHive Bash login shell.
(
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export REPO_ROOT="$PWD"
run_id="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
log_dir="logs/scheduler_slurm/parco_toggle_${run_id}"
command -v sbatch >/dev/null || { echo "Run on the Slurm login node with sbatch on PATH." >&2; exit 1; }
mkdir -p logs/scheduler_slurm logs/slurm_jobs
mkdir "$log_dir"  # A second invocation must not submit over the same checkpoints.
echo "Submission logs: $log_dir"

export IS_SLURM=1 TC_NONIDEALITIES=false TC_FEEDFORWARD=false SWITCH_INF=false VALIDATION_MODE=false
export FINAL_HEAD_TYPE=analog LINEAR_BIAS=false FINAL_EVAL_ONLY=true
export INPUT_QUANT_BITS=12 CENTER_STUDENT_INPUT=false
export DISTILL_METHOD=srrl TEACHER_ARCH=efficientnet_v2_l TEACHER_ARCH_SOURCE=torchvision ADAPT_PIL_TEACHER=false
export PRETRAIN_NUM_EPOCHS=300 TIMM_RE_PROB=0.0 FT_TIMM_AUG_LEVEL=no_aug
export R_VAL=67e3 C_VAL=500e-15 V_DD=0.6 TOGGLE_ONE_OVER_Q=6 TOGGLE_TIMING_MODE=fixed Z_OVER_Y_TIME=1
export SCALE_TRAIN_RECIPE=1 WEIGHT_QUANT_FACTOR_BITS=1 MISMATCH_LEVEL=0.0 ENOB=none
export NONLINEAR_R_TABLE=coupler_low_volt_cascode MC_COUPLER_NONLINEAR_VARIATION_SOURCE=coupler_low_volt_cascode
export MC_RELU_MONTE_CARLO_SOURCE=1022_RELU_Voltage MEASURED_ACTIVATION_SCOPE=all
export UNITLESS_MEASURED_PULLBACK_MODE=direct PRETRAIN_ACTIVATION_CORNER_MODE=fixed
export ACTIVATION_CORNER_MODE=random_per_forward ACTIVATION_RANDOM_CURVE_SHARING=per_spin FT_CORNER_COUPLED_SAMPLING=true
export ENABLE_MEASURED_POOLING=true MEASURED_POOLING_MODE=buffer
export POOLING_BUFFER_SOURCE=hardware_data/mc_45_corners/pooling_buffer_200
export VOLTAGE_RAIL_MODE=corner CORNER_SUPPLY_VOLTAGES=1.176:1.200:1.224
export CHECKPOINT_ODE_RHS_TRAINING=false DATALOADER_NUM_WORKERS=2
unset SBATCH_DEPENDENCY MODEL_CKPT PRETRAIN_RESUME_CKPT ONE_OVER_Q_FILE MC45_WORKER
unset CORNER_IDS OUTPUT_DIR FIXED_COUPLER_MC_INDEX FIXED_RELU_MC_INDEX ACTIVATION_CURVE_PATH ACTIVATION_CORNER RHS_CURRENT_SUMMARY
bank=hardware_data/mc_45_corners
singleton="$bank/coupler_low_volt_cascode_tt_representative_singleton.csv"
[[ -s $singleton ]] || { echo "Missing raw-control coupler: $singleton" >&2; exit 1; }

submit_training() {
  local stage_log="$log_dir/${EXP_PREFIX}.log" jid
  if [[ $model == pcn96 ]]; then
    (
      export SUBMIT_ONLY=true
      source ./launch_scripts/slurm_search_config.sh
    ) > "$stage_log" || return 1
    jid=$(awk '$1 == "->" && $2 == "job" {print $3}' "$stage_log")
  else
    ( source ./launch_scripts/slurm_search_feedforward_config.sh ) > "$stage_log" || return 1
    jid=$(tail -n 1 "$stage_log")
  fi
  [[ $jid =~ ^[0-9]+(\;[^[:space:]]+)?$ ]] || { echo "Expected one Slurm job ID in $stage_log" >&2; return 1; }
  printf '%s %s\n' "$EXP_PREFIX" "$jid" >&2
  printf '%s\n' "${jid%%;*}"
}

submit_branch() (
  branch=$1
  export mode=ft_only EXP_PREFIX="${parent}_${branch}" SBATCH_DEPENDENCY="afterok:$pt_job"
  export FT_OUTPUT_SAVE_PATH="saved_ckpt_runs/${EXP_PREFIX}_iq12_toggle_odexinit"
  export FT_OUTPUT_DIR="saved_ckpt_runs/${EXP_PREFIX}_ft_iq12"
  export SELECTION_OUTPUT_DIR="results/${EXP_PREFIX}_selection"
  if [[ $branch == raw ]]; then
    export NONLINEAR_R_TABLE="$singleton" FT_COUPLER_BANK_MODE=single FT_CORNER_COUPLED_SAMPLING=false
    export ACTIVATION_CURVE_PATH="$bank/1022_RELU_Voltage/tt_25_1.csv" ACTIVATION_CORNER=MC42 ACTIVATION_CORNER_MODE=fixed
    export ENABLE_SPIN_VARIATION=false ENABLE_SUMMING_CURRENT_NOISE=false ENABLE_COUPLER_NOISE=false
    if [[ $model == wrn27 ]]; then
      # Figure 4 singleton checkpoints used 32 on CiFAIR-10 and 20 on CiFAIR-100.
      export SELECT_ONE_OVER_Q=false TOGGLE_ONE_OVER_Q=32
      if [[ $TASK == cifar100 ]]; then export TOGGLE_ONE_OVER_Q=20; fi
    fi
  fi
  ft_job=$(submit_training)

  export SBATCH_DEPENDENCY="afterok:$ft_job" SBATCH_TIMELIMIT=12:00:00
  # The paper's 32x32 RGB PCN took about 18 hours per 12 corners at ten trials.
  if [[ $IMG_TYPE == rgb ]]; then export SBATCH_TIMELIMIT=24:00:00; fi
  export N_SERVERS=4 N_TRIALS=10 MAX_EVAL_BATCHES=0 JOBS=1 OUTPUT_ROOT="results/${EXP_PREFIX}_mc45"
  export FULL_45_CORNER_C=500e-15 MC_COUPLER_NOMINAL_R=67e3 MC_COUPLER_NONLINEAR_VARIATION_QUANTITY=conductance
  export NONLINEAR_R_CURVE_SAMPLING=empirical_with_replacement ACTIVATION_CURVE_SHARING=per_spin
  export ENABLE_DTC_NONIDEALITY=true ONE_OVER_Q="$TOGGLE_ONE_OVER_Q"
  if [[ $model == pcn96 ]]; then
    export MODEL_DIR="$FT_OUTPUT_SAVE_PATH" MODEL_NAME="$pcn_name" CKPT=last
  else
    export MC45_WORKER="$REPO_ROOT/launch_scripts/run_feedforward_mc45_ablation.sh"
    wrn_run="custom_noresize_${TASK}_${MODEL_NAME}"
    export MODEL_CKPT="$FT_OUTPUT_DIR/$TASK/custom_noresize/$MODEL_NAME/$wrn_run/${wrn_run}_full_param_last_ckpt.pth"
    export EXPANDED_WEIGHT_DIR="expanded_weights/${EXP_PREFIX}" ENABLE_BN_RECALIBRATION=false
    if [[ $SELECT_ONE_OVER_Q == true ]]; then export ONE_OVER_Q_FILE="$SELECTION_OUTPUT_DIR/selected_one_over_q.txt"; fi
  fi
  ( source ./launch_scripts/slurm_run_mc45_toggle_ablation.sh ) | tee "$log_dir/${EXP_PREFIX}_mc45.log"
)

for IMG_TYPE in CiFAIR rgb; do
  for TASK in cifar10 cifar100; do
    for model in pcn96 wrn27; do (
      export IMG_TYPE TASK SBATCH_TIMELIMIT=10-00:00:00
      parent="C${TASK#cifar}_${IMG_TYPE}_${model}_analog_buf200_crail_${run_id}"
      export EXP_PREFIX="${parent}_pt" mode=pretrain_only
      export TEACHER_CKPT="./checkpoint/efficientnet_v2_l_${TASK}_${IMG_TYPE}_OldNoTimm_MatchDistill.pth"
      if [[ $IMG_TYPE == rgb ]]; then
        export TEACHER_CKPT="${TEACHER_CKPT%.pth}_NoNorm.pth" NORMALIZE_STUDENT_INPUT=false
      fi
      [[ -s $TEACHER_CKPT ]] || { echo "Missing teacher: $TEACHER_CKPT" >&2; exit 1; }
      if [[ $model == pcn96 ]]; then
        export TOGGLE_MODE=odexinit ODE_BLOCK=ODEXInitFFFB TOGGLE_Y_TIME=10e-9
        export SEARCH_ARCH=default PCN_CHAN_0_LIST=24 PCN_NUM_LAYERS_LIST=16 NUM_COMB_PER_NUM_LAYER=2 COMB_SEL_SET=2
        export PRETRAIN_SAVE_PATH="saved_ckpt_runs/${EXP_PREFIX}_iq12_toggle_odexinit"
        if [[ $TASK == cifar10 ]]; then
          export PRETRAIN_LEARNING_RATE=0.005 WARMUP_PRETRAIN=5 FT_LEARNING_RATE=0.002 FT_NUM_EPOCHS=200 WARMUP_FT=5
        else
          export PRETRAIN_LEARNING_RATE=0.01 WARMUP_PRETRAIN=0 FT_LEARNING_RATE=0.005 FT_NUM_EPOCHS=140 WARMUP_FT=0
        fi
        pcn_name="TIMMQAT5bNoneaNT0p0mulTIMMPCNetNoBatchNorm_PCConvReLU6_0.0eps_ToggleODEXInitFFFB_dopri5Solver_1.75TEnd_0.0001Tol_0.001WD_128BS_${PRETRAIN_LEARNING_RATE}LR"
        if [[ $TASK == cifar100 ]]; then pcn_name+="_C100"; fi
        pcn_name+="_3K1S96C_0.25Dropout_16Layers4l5l4_2Pool_srrlDistill_a0p3_t2p0"
        if [[ $IMG_TYPE == CiFAIR ]]; then pcn_name+="_CiFAIR"; fi
        pcn_name+="_1REP"
      else
        export MODEL_NAME=wrn_flexible_cifar_avgpool_shortcut WRN_DEPTH=28 WRN_FIRST_STAGE_CHANNELS=27 TOGGLE_Y_TIME=50e-9
        export PRETRAIN_LEARNING_RATE=0.1 WARMUP_PRETRAIN=0 FT_LEARNING_RATE=0.005 FT_NUM_EPOCHS=140 WARMUP_FT=0
        export BATCH_SIZE=128 SELECT_ONE_OVER_Q=true PRETRAIN_OUTPUT_DIR="saved_ckpt_runs/${EXP_PREFIX}_iq12"
      fi
      pt_job=$(submit_training)
      submit_branch adapted
      if [[ $IMG_TYPE == CiFAIR ]]; then submit_branch raw; fi
    ); done
  done
done
)
