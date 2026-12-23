#!/usr/bin/env bash
source ./launch_scripts/normalize_validation_mode.sh || return 2
if [[ "${TC_NONIDEALITIES:-false}" == true ]]; then
  source ./launch_scripts/tc_nonideality_args.sh ft || return 2
fi
#set -euo pipefail

# Pack how many combos to run within ONE sbatch job (one GPU)
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
GPUS_PER_JOB="${GPUS_PER_JOB:-1}"

###############################################################################################
# running with
# module swap slurm slurm/24.05.0.b1
# ( source ./launch_scripts/slurm_search_config.sh ) \
#  > ./logs/scheduler_slurm/search_scheduler.log 2>&1 < /dev/null &
# Or with TOGGLE:
# ( export TOGGLE_MODE=persistent; source ./launch_scripts/slurm_search_config.sh ) > ./logs/scheduler_slurm/search_scheduler_persistent.log 2>&1 < /dev/null &
#(
#  export TOGGLE_MODE=odexinit \
#         ENABLE_MEASURED_ACTIVATION=true \
#         SCALE_MEASURED_ACTIVATION=false
#
#  source ./launch_scripts/slurm_search_config.sh
#) > ./logs/scheduler_slurm/search_scheduler_odexinit.log 2>&1 < /dev/null &
#
# sched_pid=$!
# disown -h "$sched_pid"
# run with SHOW_COMB_ONLY model
# SHOW_COMB_ONLY=1 ./launch_scripts/slurm_search_config.sh
###############################################################################################

TASK="${TASK:-cifar100}"                 # for naming / future use
if [[ -z "${IMG_TYPE:-}" ]]; then
  if [[ "${MODEL_NAME:-}" == *[Cc][Ii][Ff][Aa][Ii][Rr]* ]]; then IMG_TYPE="CiFAIR"; else IMG_TYPE="scanGFI"; fi
fi
case "${IMG_TYPE,,}" in
  cifair) IMG_TYPE="CiFAIR" ;;
  scangfi|raw|_raw) IMG_TYPE="scanGFI" ;;
esac
source ./launch_scripts/rgb_teacher_defaults.sh
if [[ "${IMG_TYPE}" == "CiFAIR" ]]; then
  _DEFAULT_TEACHER_CKPT="checkpoint/efficientnet_v2_l_${TASK}_CiFAIR_timm.pth"
  _DEFAULT_TEACHER_ARCH="efficientnet_v2_l"
elif [[ "${TASK}" == "cifar10" ]]; then
  _DEFAULT_TEACHER_CKPT="checkpoint/b4.pth"
  _DEFAULT_TEACHER_ARCH="efficientnet-b4"
else
  _DEFAULT_TEACHER_CKPT="checkpoint/b4_100.pth"
  _DEFAULT_TEACHER_ARCH="efficientnet_v2_l"
fi
TEACHER_CKPT="${TEACHER_CKPT:-${_DEFAULT_TEACHER_CKPT}}"
if [[ "${VALIDATION_MODE:-false}" == true && "${TEACHER_CKPT}" != *"_val5k"* ]]; then
  TEACHER_CKPT="${TEACHER_CKPT%.pth}_val5k.pth"
fi
TEACHER_ARCH="${TEACHER_ARCH:-${_DEFAULT_TEACHER_ARCH}}"
TEACHER_ARCH_SOURCE="${TEACHER_ARCH_SOURCE:-auto}"
TEACHER_INPUT_SIZE="${TEACHER_INPUT_SIZE:-224}"
TEACHER_CENTER_CROP="${TEACHER_CENTER_CROP:-true}"
ODE_BLOCK="${ODE_BLOCK:-ODEXInitFFFB}"   # fixed block for now ODEXInitFFFB

##############################################################################################
# Toggle dynamics and physical scaling
##############################################################################################
TOGGLE_MODE="${TOGGLE_MODE:-none}"       # none, reset, persistent, odexinit, or pulse_odexinit
# This controls the scaling for the toggle class. approximating the old 1state or directly scale.
ODEXINIT_SCALING_MODE="${ODEXINIT_SCALING_MODE:-direct}"
TOGGLE_N_CYCLES="${TOGGLE_N_CYCLES:-5}"
TOGGLE_TIME_SPLIT="${TOGGLE_TIME_SPLIT:-0.5}"
TOGGLE_FAST_PATH="${TOGGLE_FAST_PATH:-true}"
TOGGLE_ONE_OVER_Q="${TOGGLE_ONE_OVER_Q:-1}"
V_DD="${V_DD:-0.1}"
TOGGLE_TIMING_MODE="${TOGGLE_TIMING_MODE:-derived}"
TOGGLE_Y_TIME="${TOGGLE_Y_TIME:-5e-9}"
Z_OVER_Y_TIME="${Z_OVER_Y_TIME:-3}"
SCALE_TRAIN_RECIPE="${SCALE_TRAIN_RECIPE:-false}"
if [[ "${TOGGLE_MODE}" == "none" ]]; then
  R_MAX="${R_MAX:-150e3}"
  C_VAL="${C_VAL:-49e-15}"
  MISMATCH_LEVEL="${MISMATCH_LEVEL:-0.25}"
  ENABLE_SUMMING_CURRENT_NOISE="${ENABLE_SUMMING_CURRENT_NOISE:-false}"
  ENABLE_SLOW_SUMMING_CURRENT="${ENABLE_SLOW_SUMMING_CURRENT:-false}"
  ENABLE_SLOW_COUPLER_NOISE="${ENABLE_SLOW_COUPLER_NOISE:-false}"
  SUMMING_CURRENT_P="${SUMMING_CURRENT_P:-18.5e-12}"
  ENABLE_NONLINEAR_R="${ENABLE_NONLINEAR_R:-false}"
else
  R_MAX="${R_MAX:-none}"
  C_VAL="${C_VAL:-282e-15}"
  MISMATCH_LEVEL="${MISMATCH_LEVEL:-0.0}"
  ENABLE_SUMMING_CURRENT_NOISE="${ENABLE_SUMMING_CURRENT_NOISE:-true}"
  ENABLE_SLOW_SUMMING_CURRENT="${ENABLE_SLOW_SUMMING_CURRENT:-false}"
  ENABLE_SLOW_COUPLER_NOISE="${ENABLE_SLOW_COUPLER_NOISE:-false}"
  SUMMING_CURRENT_P="${SUMMING_CURRENT_P:-0.6e-12}"
  ENABLE_NONLINEAR_R="${ENABLE_NONLINEAR_R:-true}"
fi

##############################################################################################
# Measured activation
##############################################################################################
ENABLE_MEASURED_ACTIVATION="${ENABLE_MEASURED_ACTIVATION:-true}"
FUSE_MEASURED_ACTIVATION="${FUSE_MEASURED_ACTIVATION:-true}"
FUSE_TOGGLE_NONLINEAR_R_INPUT="${FUSE_TOGGLE_NONLINEAR_R_INPUT:-false}"
ENABLE_PRETRAIN_MEASURED_ACTIVATION="${ENABLE_PRETRAIN_MEASURED_ACTIVATION:-false}"
SCALE_MEASURED_ACTIVATION="${SCALE_MEASURED_ACTIVATION:-false}"
# This controls if we are using different measure activation curves per forward pass in training.
ACTIVATION_CORNER_MODE="${ACTIVATION_CORNER_MODE:-fixed}"
PRETRAIN_ACTIVATION_CORNER_MODE="${PRETRAIN_ACTIVATION_CORNER_MODE:-${ACTIVATION_CORNER_MODE}}"
ACTIVATION_RANDOM_CURVE_SHARING="${ACTIVATION_RANDOM_CURVE_SHARING:-per_layer}"
FT_CORNER_COUPLED_SAMPLING="${FT_CORNER_COUPLED_SAMPLING:-false}"
MC_RELU_MONTE_CARLO_SOURCE="${MC_RELU_MONTE_CARLO_SOURCE:-relu_monteCarlo}"
voltage_relu_bank="${MC_RELU_MONTE_CARLO_SOURCE%/}"
if [[ "${voltage_relu_bank##*/}" == "0906_RELU_Voltage" || "${voltage_relu_bank##*/}" == "1022_RELU_Voltage" ]]; then
  if [[ "${voltage_relu_bank}" != */* ]]; then
    voltage_relu_bank="./hardware_data/mc_45_corners/${voltage_relu_bank}"
  fi
  if [[ "${ACTIVATION_CORNER_MODE}" == "random_per_forward" ]]; then
    ACTIVATION_CURVE_PATH="${ACTIVATION_CURVE_PATH:-${voltage_relu_bank}}"
    ACTIVATION_CORNER="${ACTIVATION_CORNER:-TT_25_1_MC18}"
  else
    # Preserve the pinned curve index when switching voltage banks.
    ACTIVATION_CURVE_PATH="${ACTIVATION_CURVE_PATH:-${voltage_relu_bank}/tt_25_1.csv}"
    ACTIVATION_CORNER="${ACTIVATION_CORNER:-MC18}"
  fi
elif [[ "${ACTIVATION_CORNER_MODE}" == "random_per_forward" ]]; then
  ACTIVATION_CURVE_PATH="${ACTIVATION_CURVE_PATH:-./hardware_data/relu_current_0p2uA_all.csv}"
else
  ACTIVATION_CURVE_PATH="${ACTIVATION_CURVE_PATH:-./hardware_data/relu_current_0p2uA_finer.csv}"
fi
ACTIVATION_CORNER="${ACTIVATION_CORNER:-TT}"
ACTIVATION_INTERPOLATION="${ACTIVATION_INTERPOLATION:-piecewise_linear}"
ACTIVATION_SPLINE_PARAMETERS="${ACTIVATION_SPLINE_PARAMETERS:-10}"
ACTIVATION_FIT_CONSTRAINT="${ACTIVATION_FIT_CONSTRAINT:-auto}"

# Not used if ENABLE_PRETRAIN_MEASURED_ACTIVATION is false.
UNITLESS_MEASURED_PULLBACK_MODE="${UNITLESS_MEASURED_PULLBACK_MODE:-none}"
UNITLESS_PULLBACK_Q="${UNITLESS_PULLBACK_Q:-none}"
UNITLESS_PULLBACK_K="${UNITLESS_PULLBACK_K:-1e3}"
UNITLESS_PULLBACK_R="${UNITLESS_PULLBACK_R:-10e3}"

##############################################################################################
# Spin variation and current noise used during fine-tuning
##############################################################################################
ENABLE_SPIN_VARIATION="${ENABLE_SPIN_VARIATION:-true}"
SIGMA_SPIN="${SIGMA_SPIN:-0.10}"
ENABLE_COUPLER_NOISE="${ENABLE_COUPLER_NOISE:-true}"
COUPLER_NOISE_P="${COUPLER_NOISE_P:-0.6e-12}"
SLOW_SUMMING_CURRENT="${SLOW_SUMMING_CURRENT:-2.47e-9}"
SLOW_COUPLER_NOISE="${SLOW_COUPLER_NOISE:-2.47e-9}"

##############################################################################################
# Quantization, mismatch, and nonlinear-R-aware fine-tuning
##############################################################################################
ENABLE_MEASURED_POOLING="${ENABLE_MEASURED_POOLING:-false}"
PULSE_MISMATCH_TRAINING_MODE="${PULSE_MISMATCH_TRAINING_MODE:-post_quant_amplitude}" # post_quant_amplitude and pre_quant_weight (this is same as before, add mismatch and then quantize.)
WEIGHT_QUANT_FACTOR_BITS="${WEIGHT_QUANT_FACTOR_BITS:-none}"
ENOB="${ENOB:-8}"
TRAIN_CONV_EXPANDED="${TRAIN_CONV_EXPANDED:-false}"
NONLINEAR_R_CORNER_RANGE="${NONLINEAR_R_CORNER_RANGE:-all}"
if [[ "${TOGGLE_MODE}" == "none" ]]; then
  R_VAL="${R_VAL:-10e3}"
  NONLINEAR_R_TRAIN_MODE="${NONLINEAR_R_TRAIN_MODE:-none}"
else
  R_VAL="${R_VAL:-67e3}"
  NONLINEAR_R_TRAIN_MODE="${NONLINEAR_R_TRAIN_MODE:-exact_curve}"
fi
NONLINEAR_R_TABLE="${NONLINEAR_R_TABLE:-coupler_monte}"
NONLINEAR_R_MC_QUANTITY="${NONLINEAR_R_MC_QUANTITY:-conductance}"
NONLINEAR_R_CURVE_SHARING="${NONLINEAR_R_CURVE_SHARING:-shared}"
NONLINEAR_R_CURVE_SEED="${NONLINEAR_R_CURVE_SEED:-none}"
NUM_COMB_PER_NUM_LAYER="${NUM_COMB_PER_NUM_LAYER:-3}"
COMB_SEL_SET="${COMB_SEL_SET:-}"
if [[ -n "${COMB_SEL_SET}" ]]; then
  for _comb_sel in ${COMB_SEL_SET}; do
    if [[ ! "${_comb_sel}" =~ ^[1-9][0-9]*$ ]] ||
       (( _comb_sel > NUM_COMB_PER_NUM_LAYER )); then
      echo "ERROR: COMB_SEL_SET entries must be between 1 and NUM_COMB_PER_NUM_LAYER=${NUM_COMB_PER_NUM_LAYER}; got '${_comb_sel}'." >&2
      return 2 2>/dev/null || exit 2
    fi
  done
fi
if [[ "${TC_NONIDEALITIES:-false}" == true ]]; then
  WARMUP_PRETRAIN="${WARMUP_PRETRAIN:-5}"
  FINAL_EVAL_ONLY="${FINAL_EVAL_ONLY:-true}"
else
  WARMUP_PRETRAIN="${WARMUP_PRETRAIN:-0}"
  FINAL_EVAL_ONLY="${FINAL_EVAL_ONLY:-false}"
fi
VALIDATION_SPLIT_SEED="${VALIDATION_SPLIT_SEED:-4096}"
if [[ "${VALIDATION_MODE}" == "true" ]]; then
  FINAL_EVAL_ONLY=false
fi
WARMUP_FT="${WARMUP_FT:-0}"
FT_LEARNING_RATE="${FT_LEARNING_RATE:-0.005}"
FT_NUM_EPOCHS="${FT_NUM_EPOCHS:-140}"
FT_TIMM_AUG_LEVEL="${FT_TIMM_AUG_LEVEL:-no_aug}"
TIMM_RE_PROB="${TIMM_RE_PROB:-0.0}"
DISTILL_METHOD="${DISTILL_METHOD:-srrl}"
REVIEWKD_WEIGHT="${REVIEWKD_WEIGHT:-1.0}"
REVIEWKD_WARMUP_EPOCHS="${REVIEWKD_WARMUP_EPOCHS:-20}"
REVIEWKD_NUM_STAGES="${REVIEWKD_NUM_STAGES:-4}"

##############################################################################################
# Two special modes
##############################################################################################
# 1. Toggle mode. If set, this will ignore SWITCH_INF.
# Works with three pattern-2 pool model archs.
case "${TOGGLE_MODE}" in
  none) ;;
  reset) ODE_BLOCK="ToggleResetZ" ;;
  persistent) ODE_BLOCK="ToggleKeepZ" ;;
  odexinit) ODE_BLOCK="ToggleODEXInitFFFB" ;;
  pulse_odexinit) ODE_BLOCK="ToggleODEXInitFFFB" ;;
  *) echo "ERROR: TOGGLE_MODE must be none/reset/persistent/odexinit/pulse_odexinit, got '${TOGGLE_MODE}'" >&2; exit 2 ;;
esac

# 2. SWITCH_INF mode. This is for the time-interleaved model.
# Works with both the three pattern and two pattern model arch.
# If true, train with 5-step euler and inferencing using switched ODEBlock with 5 iters
SWITCH_INF="${SWITCH_INF:-false}"
##############################################################################################

# Space-separated model variants; the default preserves all existing launches.
read -r -a PCNS <<< "${PCN_LIST:-PCNetNoBatchNorm}"
IMG_TYPES=( "${IMG_TYPE}" )
CIRC_CONFS=( "" )

# CHAN_0 options (order matters). Override with a space-separated list, e.g.
# PCN_CHAN_0_LIST="16".
read -r -a CHAN_0_LIST <<< "${PCN_CHAN_0_LIST:-24}"
#CHAN_0_LIST=( 40 42 44 46 48 ) # For the time-interleaving, two_stage_fixed
#CHAN_0_LIST=( 72 74 76 78 80 ) # For the time-interleaving, one_stage_fixed

# NUM_LAYERS dict: key=CHAN_0, value="layers...". The optional override is
# applied unchanged to every selected CHAN_0, e.g. PCN_NUM_LAYERS_LIST="22 28".
# For two_stage_fixed, an entry can instead be STAGE0:STAGE1, e.g. "13:7 11:9".
declare -A NUM_LAYERS_BY_CHAN0
# For the default three pattern
#NUM_LAYERS_BY_CHAN0[18]="20 22"
#NUM_LAYERS_BY_CHAN0[20]="18 20"
#NUM_LAYERS_BY_CHAN0[22]="22 24"
for _pcn_chan_0 in "${CHAN_0_LIST[@]}"; do
  NUM_LAYERS_BY_CHAN0[${_pcn_chan_0}]="${PCN_NUM_LAYERS_LIST:-16}"
done
#NUM_LAYERS_BY_CHAN0[26]="16 18"
#NUM_LAYERS_BY_CHAN0[28]="14 16"
#NUM_LAYERS_BY_CHAN0[30]="12 14"
#NUM_LAYERS_BY_CHAN0[32]="10 12"
# For the time-interleaving, two_stage_fixed
#NUM_LAYERS_BY_CHAN0[40]="7"
#NUM_LAYERS_BY_CHAN0[42]="6"
#NUM_LAYERS_BY_CHAN0[44]="6"
#NUM_LAYERS_BY_CHAN0[46]="5"
#NUM_LAYERS_BY_CHAN0[48]="5"
# For the time-interleaving, one_stage_fixed
#NUM_LAYERS_BY_CHAN0[72]="11"
#NUM_LAYERS_BY_CHAN0[74]="11"
#NUM_LAYERS_BY_CHAN0[76]="10"
#NUM_LAYERS_BY_CHAN0[78]="10"
#NUM_LAYERS_BY_CHAN0[80]="9"

SHOW_COMB_ONLY="${SHOW_COMB_ONLY:-0}"   # 1 => print comb_tag only and exit
COMB_MODE="${COMB_MODE:-balanced_A}"      # choose in (n_params | balanced_A)
SEARCH_ARCH="${SEARCH_ARCH:-default}"     # choose in (default | two_stage_fixed | one_stage_fixed)
TWO_STAGE_POOL_POSITION="${TWO_STAGE_POOL_POSITION:-after_expansion}"
case "${TWO_STAGE_POOL_POSITION}" in
  before_expansion|after_expansion) ;;
  *)
    echo "ERROR: TWO_STAGE_POOL_POSITION must be before_expansion or after_expansion, got '${TWO_STAGE_POOL_POSITION}'." >&2
    return 2 2>/dev/null || exit 2
    ;;
esac
ONE_STAGE_POOL_MODE="${ONE_STAGE_POOL_MODE:-search}"
case "${ONE_STAGE_POOL_MODE}" in
  search|no_pool) ;;
  *)
    echo "ERROR: ONE_STAGE_POOL_MODE must be search or no_pool, got '${ONE_STAGE_POOL_MODE}'." >&2
    return 2 2>/dev/null || exit 2
    ;;
esac
##############################################################################################

TRAIN_MODE="kd_crd_ft" # "kd_crd_ft", "train_ft", "mix_all"
REPO_ROOT="${REPO_ROOT:-/scratch/rzeng7/repos/PCN-with-Local-Recurrent-Processing}"
if [[ "${TRAIN_MODE}" == "mix_all" ]]; then
  SBATCH_SCRIPT="${REPO_ROOT}/launch_scripts/run_all_mixed.sbatch"
elif [[ "${TRAIN_MODE}" == "kd_crd_ft" ]]; then
  SBATCH_SCRIPT="${REPO_ROOT}/launch_scripts/run_kdcrd_then_ft.sbatch"
else
  SBATCH_SCRIPT="${REPO_ROOT}/launch_scripts/run_search_config.sbatch"
fi
SLURM_LOG_DIR="${REPO_ROOT}/logs/slurm_jobs"

declare -A JOBS_BY_EXP
MERGE_OUT_DIR="${REPO_ROOT}/shell_utils/parse_res/neural_ode_res"
MERGE_SCRIPT="${REPO_ROOT}/shell_utils/merge_csvs.py"

SUMMARY_CSV_SCRIPT="${REPO_ROOT}/shell_utils/summary_csvs_as_dict.py"
####################################################
# Experiment naming
####################################################
RUN_DATE="${RUN_DATE:-$(date +%m%d)}"
EXP_PREFIX="${EXP_PREFIX:-${RUN_DATE}_${TRAIN_MODE}_${ODE_BLOCK}}"
if [[ "${VALIDATION_MODE,,}" == "true" && "${EXP_PREFIX}" != *"_val5k"* ]]; then
  EXP_PREFIX+="_val5k"
fi
INPUT_QUANT_BITS="${INPUT_QUANT_BITS:-none}"
CENTER_STUDENT_INPUT="${CENTER_STUDENT_INPUT:-false}"
LINEAR_BIAS="${LINEAR_BIAS:-true}"
INPUT_PREPROCESS_SUFFIX=""
if [[ "${INPUT_QUANT_BITS,,}" != "none" && -n "${INPUT_QUANT_BITS}" ]]; then
  INPUT_PREPROCESS_SUFFIX="_iq${INPUT_QUANT_BITS}"
fi
if [[ "${CENTER_STUDENT_INPUT,,}" == "true" ]]; then
  INPUT_PREPROCESS_SUFFIX+="_ctr"
fi
RUN_TAG="${EXP_PREFIX}${INPUT_PREPROCESS_SUFFIX}"
if [[ "${VALIDATION_MODE,,}" == "true" && "${RUN_TAG}" != *"_val5k"* ]]; then
  RUN_TAG+="_val5k"
fi
if [[ "${TOGGLE_MODE}" != "none" ]]; then
  RUN_TAG+="_toggle_${TOGGLE_MODE}"
elif [[ "${SWITCH_INF}" == "true" ]]; then
  RUN_TAG+="_switch_inf"
fi
OUTPUT_SAVE_PATH="${OUTPUT_SAVE_PATH:-saved_ckpt_runs/${RUN_TAG}}"
OUTPUT_SAVE_PATH="$(validation_output_path "${OUTPUT_SAVE_PATH}")"
PRETRAIN_SAVE_PATH="${PRETRAIN_SAVE_PATH:-${OUTPUT_SAVE_PATH}}"
FT_OUTPUT_SAVE_PATH="${FT_OUTPUT_SAVE_PATH:-${OUTPUT_SAVE_PATH}}"
PRETRAIN_SAVE_PATH="$(validation_output_path "${PRETRAIN_SAVE_PATH}")"
FT_OUTPUT_SAVE_PATH="$(validation_output_path "${FT_OUTPUT_SAVE_PATH}")"
SUMMARY_PKL_OUT="${MERGE_OUT_DIR}/summary_dict_${EXP_PREFIX}_AvgPool_TIMM_SRRL.pkl"
####################################################
# Change EXP in submit_chunk
####################################################

# ---------------------------
# Generate top-K combinations for a given (chan0, num_layers).
# Output format per line (TAB-delimited, 7 fields):
#   params \t comb_tag \t chan0 \t num_layers \t inp_str \t out_str \t pool_str
# ---------------------------
generate_combs() {
  local chan0="$1"
  local num_layers="$2"
  local k="$3"

  case "$SEARCH_ARCH" in
    default)
      case "$COMB_MODE" in
        n_params)    generate_top_combs   "$chan0" "$num_layers" "$k" ;;
        balanced_A)  generate_ruleA_combs "$chan0" "$num_layers" "$k" ;;
        *)
          echo "ERROR: Unknown COMB_MODE='$COMB_MODE' (expected: n_params | balanced_A)" >&2
          return 2
          ;;
      esac
      ;;
    two_stage_fixed)
      generate_two_stage_fixed_combs "$chan0" "$num_layers" "$k"
      ;;
    one_stage_fixed)
      generate_one_stage_fixed_combs "$chan0" "$num_layers" "$k"
      ;;
    *)
      echo "ERROR: Unknown SEARCH_ARCH='$SEARCH_ARCH' (expected: default | two_stage_fixed | one_stage_fixed)" >&2
      return 2
      ;;
  esac
}

select_generated_combs() {
  if [[ -z "${COMB_SEL_SET}" ]]; then
    cat
  else
    awk -v selected=" ${COMB_SEL_SET} " \
      'index(selected, " " NR " ") != 0'
  fi
}

generate_top_combs() {
  local chan0="$1"
  local num_layers="$2"
  local topk="$3"

  if (( num_layers < 6 )); then
    echo "ERROR: NUM_LAYERS must be >= 6 (got ${num_layers})" >&2
    return 1
  fi

  local chan1=$((chan0 * 2))
  local chan2=$((chan0 * 4))
  local extra=$((num_layers - 6))
  local K2=9  # 3x3

  local lines=()
  local a0 a1 a2 n0 n1 n2 params
  local -a INP OUT POOL
  local i

  for ((a0=0; a0<=extra; a0++)); do
    for ((a1=0; a1<=extra-a0; a1++)); do
      a2=$((extra - a0 - a1))

      n0=$((1 + a0))
      n1=$((1 + a1))
      n2=$((1 + a2))

      INP=(); OUT=(); POOL=()

      # L1: 3 -> c0
      INP+=(3);         OUT+=("$chan0"); POOL+=(0)

      # Stage0: c0->c0 (n0), pool on last
      for ((i=1; i<=n0; i++)); do
        INP+=("$chan0"); OUT+=("$chan0")
        (( i == n0 )) && POOL+=(1) || POOL+=(0)
      done

      # Exp1: c0->c1
      INP+=("$chan0"); OUT+=("$chan1"); POOL+=(0)

      # Stage1: c1->c1 (n1), pool on last
      for ((i=1; i<=n1; i++)); do
        INP+=("$chan1"); OUT+=("$chan1")
        (( i == n1 )) && POOL+=(1) || POOL+=(0)
      done

      # Exp2: c1->c2
      INP+=("$chan1"); OUT+=("$chan2"); POOL+=(0)

      # Stage2: c2->c2 (n2), never pool
      for ((i=1; i<=n2; i++)); do
        INP+=("$chan2"); OUT+=("$chan2"); POOL+=(0)
      done

      params=$(( K2 * (
        3*chan0 +
        n0*chan0*chan0 +
        chan0*chan1 +
        n1*chan1*chan1 +
        chan1*chan2 +
        n2*chan2*chan2
      ) ))

      local comb_tag="N${num_layers}_C${chan0}_n0${n0}_n1${n1}_n2${n2}"
      lines+=( "${params}"$'\t'"${comb_tag}"$'\t'"${chan0}"$'\t'"${num_layers}"$'\t'"${INP[*]}"$'\t'"${OUT[*]}"$'\t'"${POOL[*]}" )
    done
  done

  printf '%s\n' "${lines[@]}" | sort -nr -k1,1 | head -n "${topk}"
}

generate_ruleA_combs() {
  local chan0="$1"
  local num_layers="$2"
  local k="$3"

  if (( num_layers < 6 )); then
    echo "ERROR: NUM_LAYERS must be >= 6 (got ${num_layers})" >&2
    return 1
  fi

  local chan1=$((chan0 * 2))
  local chan2=$((chan0 * 4))
  local extra=$((num_layers - 6))
  local q=$((extra / 3))
  local K2=9  # 3x3

  abs() { local x=$1; (( x < 0 )) && echo $(( -x )) || echo "$x"; }
  max3() { local a=$1 b=$2 c=$3; local m=$a; (( b>m )) && m=$b; (( c>m )) && m=$c; echo "$m"; }
  min3() { local a=$1 b=$2 c=$3; local m=$a; (( b<m )) && m=$b; (( c<m )) && m=$c; echo "$m"; }

  local lines=()
  local a0 a1 a2 n0 n1 n2 params
  local spread l1 maxv minv
  local -a INP OUT POOL
  local i

  for ((a0=0; a0<=extra; a0++)); do
    for ((a1=0; a1<=extra-a0; a1++)); do
      a2=$((extra - a0 - a1))

      n0=$((1 + a0))
      n1=$((1 + a1))
      n2=$((1 + a2))

      maxv="$(max3 "$a0" "$a1" "$a2")"
      minv="$(min3 "$a0" "$a1" "$a2")"
      spread=$((maxv - minv))
      l1=$(( $(abs $((a0-q))) + $(abs $((a1-q))) + $(abs $((a2-q))) ))

      INP=(); OUT=(); POOL=()

      INP+=(3);         OUT+=("$chan0"); POOL+=(0)

      for ((i=1; i<=n0; i++)); do
        INP+=("$chan0"); OUT+=("$chan0")
        (( i == n0 )) && POOL+=(1) || POOL+=(0)
      done

      INP+=("$chan0"); OUT+=("$chan1"); POOL+=(0)

      for ((i=1; i<=n1; i++)); do
        INP+=("$chan1"); OUT+=("$chan1")
        (( i == n1 )) && POOL+=(1) || POOL+=(0)
      done

      INP+=("$chan1"); OUT+=("$chan2"); POOL+=(0)

      for ((i=1; i<=n2; i++)); do
        INP+=("$chan2"); OUT+=("$chan2"); POOL+=(0)
      done

      params=$(( K2 * (
        3*chan0 +
        n0*chan0*chan0 +
        chan0*chan1 +
        n1*chan1*chan1 +
        chan1*chan2 +
        n2*chan2*chan2
      ) ))

      local comb_tag="N${num_layers}_C${chan0}_n0${n0}_n1${n1}_n2${n2}"

      # spread \t l1 \t params \t comb_tag \t chan0 \t num_layers \t inp \t out \t pool
      lines+=( "${spread}"$'\t'"${l1}"$'\t'"${params}"$'\t'"${comb_tag}"$'\t'"${chan0}"$'\t'"${num_layers}"$'\t'"${INP[*]}"$'\t'"${OUT[*]}"$'\t'"${POOL[*]}" )
    done
  done

  printf '%s\n' "${lines[@]}" \
    | sort -n -k1,1 -k2,2 -k3,3r \
    | head -n "${k}" \
    | awk -F'\t' 'BEGIN{OFS="\t"} {print $3,$4,$5,$6,$7,$8,$9}'
}

generate_two_stage_fixed_combs() {
  local chan0="$1"
  local num_layers_spec="$2"
  local k="$3"

  local chan1=$((chan0 * 2))
  local K2=9  # 3x3
  local stage0_layers stage1_layers

  if [[ "${num_layers_spec}" =~ ^([0-9]+):([0-9]+)$ ]]; then
    stage0_layers="${BASH_REMATCH[1]}"
    stage1_layers="${BASH_REMATCH[2]}"
  elif [[ "${num_layers_spec}" =~ ^[0-9]+$ ]]; then
    # Backward compatibility: one value means equal depths in both stages.
    stage0_layers="${num_layers_spec}"
    stage1_layers="${num_layers_spec}"
  else
    echo "ERROR: two_stage_fixed depth '${num_layers_spec}' must be N or STAGE0:STAGE1." >&2
    return 2
  fi
  if (( stage0_layers < 1 || stage1_layers < 1 )); then
    echo "ERROR: two_stage_fixed requires at least one same-channel layer in each stage." >&2
    return 2
  fi

  local -a INP OUT POOL
  local i params
  local comb_tag

  INP=(); OUT=(); POOL=()

  # 3 -> chan0
  INP+=(3); OUT+=("$chan0"); POOL+=(0)

  # chan0 -> chan0 * stage0_layers
  for ((i=1; i<=stage0_layers; i++)); do
    INP+=("$chan0"); OUT+=("$chan0")
    if [[ "${TWO_STAGE_POOL_POSITION}" == "before_expansion" ]] && (( i == stage0_layers )); then
      POOL+=(1)
    else
      POOL+=(0)
    fi
  done

  # chan0 -> chan1; legacy behavior pools after this expansion layer.
  INP+=("$chan0"); OUT+=("$chan1")
  if [[ "${TWO_STAGE_POOL_POSITION}" == "after_expansion" ]]; then
    POOL+=(1)
  else
    POOL+=(0)
  fi

  # chan1 -> chan1 * stage1_layers
  for ((i=1; i<=stage1_layers; i++)); do
    INP+=("$chan1"); OUT+=("$chan1"); POOL+=(0)
  done

  params=$(( K2 * (
    3*chan0 +
    stage0_layers*chan0*chan0 +
    chan0*chan1 +
    stage1_layers*chan1*chan1
  ) ))

  comb_tag="TwoStage_C${chan0}_n0${stage0_layers}_n1${stage1_layers}"
  if [[ "${TWO_STAGE_POOL_POSITION}" == "before_expansion" ]]; then
    comb_tag+="_poolPreExp"
  else
    comb_tag+="_poolPostExp"
  fi

  # keep same output format as existing generate_combs:
  # params \t comb_tag \t chan0 \t num_layers \t inp_str \t out_str \t pool_str
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${params}" "${comb_tag}" "${chan0}" "${num_layers_spec}" \
    "${INP[*]}" "${OUT[*]}" "${POOL[*]}"
}

generate_one_stage_fixed_combs() {
  local chan0="$1"
  local num_layers="$2"
  local k="$3"

  local K2=9  # 3x3
  local params
  local lines=()

  local mid_pos=$(( (num_layers + 1) / 2 ))   # if even, picks the smaller middle
  local pool_pos
  local i

  if [[ "${ONE_STAGE_POOL_MODE}" == "no_pool" ]]; then
    local -a INP=(3) OUT=("$chan0") POOL=(0)
    for ((i=1; i<=num_layers; i++)); do
      INP+=("$chan0"); OUT+=("$chan0"); POOL+=(0)
    done
    params=$(( K2 * (
      3*chan0 +
      num_layers*chan0*chan0
    ) ))
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${params}" "OneStage_N${num_layers}_C${chan0}_noPool" \
      "${chan0}" "${num_layers}" "${INP[*]}" "${OUT[*]}" "${POOL[*]}"
    return
  fi

  # ranked pool positions:
  # middle, then all the way left, then continue right
  for ((pool_pos=mid_pos; pool_pos>=1; pool_pos--)); do
    local -a INP OUT POOL
    local comb_tag

    INP=(); OUT=(); POOL=()

    # 3 -> chan0, never pool here
    INP+=(3); OUT+=("$chan0"); POOL+=(0)

    # chan0 -> chan0 repeated num_layers, exactly one pool
    for ((i=1; i<=num_layers; i++)); do
      INP+=("$chan0"); OUT+=("$chan0")
      if (( i == pool_pos )); then
        POOL+=(1)
      else
        POOL+=(0)
      fi
    done

    params=$(( K2 * (
      3*chan0 +
      num_layers*chan0*chan0
    ) ))

    comb_tag="OneStage_N${num_layers}_C${chan0}_pool${pool_pos}"
    lines+=( "${params}"$'\t'"${comb_tag}"$'\t'"${chan0}"$'\t'"${num_layers}"$'\t'"${INP[*]}"$'\t'"${OUT[*]}"$'\t'"${POOL[*]}" )
  done

  for ((pool_pos=mid_pos+1; pool_pos<=num_layers; pool_pos++)); do
    local -a INP OUT POOL
    local comb_tag

    INP=(); OUT=(); POOL=()

    # 3 -> chan0, never pool here
    INP+=(3); OUT+=("$chan0"); POOL+=(0)

    # chan0 -> chan0 repeated num_layers, exactly one pool
    for ((i=1; i<=num_layers; i++)); do
      INP+=("$chan0"); OUT+=("$chan0")
      if (( i == pool_pos )); then
        POOL+=(1)
      else
        POOL+=(0)
      fi
    done

    params=$(( K2 * (
      3*chan0 +
      num_layers*chan0*chan0
    ) ))

    comb_tag="OneStage_N${num_layers}_C${chan0}_pool${pool_pos}"
    lines+=( "${params}"$'\t'"${comb_tag}"$'\t'"${chan0}"$'\t'"${num_layers}"$'\t'"${INP[*]}"$'\t'"${OUT[*]}"$'\t'"${POOL[*]}" )
  done

  # return top-k ranked candidates; if fewer exist, return all
  printf '%s\n' "${lines[@]}" | head -n "${k}"
}

# Submit ONE sbatch job for the current chunk.
# Inputs:
#   $1 pcn, $2 img_type, $3 circ_conf, $4 chan0, $5 num_layers, $6 chunk_id, $7 chunk_tag, $8 comb_list
submit_chunk() {
  if (( ${SHOW_COMB_ONLY:-0} == 1 )); then
    # Do NOT submit in show comb only mode.
    return 0
  fi

  local pcn="$1" img_type="$2" circ_conf="$3"
  local chan0="$4" num_layers="$5"
  # chunk_tag and chunk_id are used for creating unique EXP for log files
  # If MAX_TASKS_PER_GPU > 1, chunk_tag is first_comb_tag__to__last_comb_tag
  local chunk_id="$6" chunk_tag="$7"
  # comb_list contains multiple configs used for training and is separated by new-lines
  # if MAX_TASKS_PER_GPU > 1.
  # Each string in comb_list is separated by tab.
  local comb_list="$8"

  # Human-readable + unique EXP:
  # - if MAX_TASKS_PER_GPU==1, chunk_tag will be the exact comb_tag
  # - else it is first__to__last
  local toggle_exp_suffix=""
  if [[ "${TOGGLE_MODE}" != "none" ]]; then
    toggle_exp_suffix="_toggle_${TOGGLE_MODE}"
  fi
  local EXP="${EXP_PREFIX}_${pcn}_NODE_search_${TASK}_${img_type}_${circ_conf:-NoCirc}_C${chan0}_N${num_layers}_${chunk_tag}_chunk${chunk_id}${toggle_exp_suffix}_Exp"

  # one fixed block; keep passing BLOCKS_LIST for sbatch compatibility
  local BLOCKS_LIST="${ODE_BLOCK}"
  local sbatch_exports="ALL"
  sbatch_exports+=",mode=${mode:-default}"
  sbatch_exports+=",PCN=${pcn},IMG_TYPE=${img_type},SWITCH_INF=${SWITCH_INF}"
  sbatch_exports+=",EXP=${EXP},CIRC_CONF=${circ_conf},TASK=${TASK}"
  sbatch_exports+=",TEACHER_CKPT=${TEACHER_CKPT},TEACHER_ARCH=${TEACHER_ARCH}"
  sbatch_exports+=",TEACHER_ARCH_SOURCE=${TEACHER_ARCH_SOURCE}"
  sbatch_exports+=",TEACHER_INPUT_SIZE=${TEACHER_INPUT_SIZE},TEACHER_CENTER_CROP=${TEACHER_CENTER_CROP}"
  # Search jobs always use the direct tensor teacher path. Legacy PIL adaptation
  # remains available to explicit non-search launches only.
  sbatch_exports+=",ADAPT_PIL_TEACHER=false"
  sbatch_exports+=",RUN_TAG=${RUN_TAG},OUTPUT_SAVE_PATH=${OUTPUT_SAVE_PATH}"
  sbatch_exports+=",PRETRAIN_SAVE_PATH=${PRETRAIN_SAVE_PATH},FT_OUTPUT_SAVE_PATH=${FT_OUTPUT_SAVE_PATH}"
  sbatch_exports+=",ODE_BLOCK=${ODE_BLOCK},TOGGLE_MODE=${TOGGLE_MODE}"
  sbatch_exports+=",WARMUP_PRETRAIN=${WARMUP_PRETRAIN},WARMUP_FT=${WARMUP_FT}"
  sbatch_exports+=",PRETRAIN_NUM_EPOCHS=${PRETRAIN_NUM_EPOCHS:-300}"
  sbatch_exports+=",FINAL_EVAL_ONLY=${FINAL_EVAL_ONLY}"
  sbatch_exports+=",VALIDATION_MODE=${VALIDATION_MODE},VALIDATION_SPLIT_SEED=${VALIDATION_SPLIT_SEED}"
  [[ -z "${VALIDATION_MANIFEST:-}" ]] || sbatch_exports+=",VALIDATION_MANIFEST=${VALIDATION_MANIFEST}"
  sbatch_exports+=",INPUT_QUANT_BITS=${INPUT_QUANT_BITS},CENTER_STUDENT_INPUT=${CENTER_STUDENT_INPUT}"
  if [[ -n "${NORMALIZE_STUDENT_INPUT:-}" ]]; then
    sbatch_exports+=",NORMALIZE_STUDENT_INPUT=${NORMALIZE_STUDENT_INPUT}"
  fi
  sbatch_exports+=",LINEAR_BIAS=${LINEAR_BIAS}"
  sbatch_exports+=",FT_LEARNING_RATE=${FT_LEARNING_RATE}"
  sbatch_exports+=",FT_NUM_EPOCHS=${FT_NUM_EPOCHS}"
  sbatch_exports+=",FT_TIMM_AUG_LEVEL=${FT_TIMM_AUG_LEVEL}"
  sbatch_exports+=",TIMM_RE_PROB=${TIMM_RE_PROB}"
  sbatch_exports+=",DISTILL_METHOD=${DISTILL_METHOD},REVIEWKD_WEIGHT=${REVIEWKD_WEIGHT}"
  sbatch_exports+=",REVIEWKD_WARMUP_EPOCHS=${REVIEWKD_WARMUP_EPOCHS},REVIEWKD_NUM_STAGES=${REVIEWKD_NUM_STAGES}"
  sbatch_exports+=",TOGGLE_N_CYCLES=${TOGGLE_N_CYCLES},TOGGLE_TIME_SPLIT=${TOGGLE_TIME_SPLIT}"
  sbatch_exports+=",TOGGLE_FAST_PATH=${TOGGLE_FAST_PATH},TOGGLE_ONE_OVER_Q=${TOGGLE_ONE_OVER_Q}"
  sbatch_exports+=",ODEXINIT_SCALING_MODE=${ODEXINIT_SCALING_MODE}"
  sbatch_exports+=",TOGGLE_TIMING_MODE=${TOGGLE_TIMING_MODE},TOGGLE_Y_TIME=${TOGGLE_Y_TIME}"
  sbatch_exports+=",Z_OVER_Y_TIME=${Z_OVER_Y_TIME},SCALE_TRAIN_RECIPE=${SCALE_TRAIN_RECIPE}"
  sbatch_exports+=",R_VAL=${R_VAL},R_MAX=${R_MAX},C_VAL=${C_VAL},V_DD=${V_DD},MISMATCH_LEVEL=${MISMATCH_LEVEL}"
  sbatch_exports+=",ENABLE_MEASURED_ACTIVATION=${ENABLE_MEASURED_ACTIVATION}"
  local head_key
  for head_key in FINAL_HEAD_TYPE FINAL_REPR_BITS FINAL_WEIGHT_BITS FINAL_BIAS_BITS FINAL_ACCUMULATOR_BITS FINAL_ADC_NOISE_LSB FINAL_HEAD_QUANTIZE FINAL_HEAD_CLAMP; do
    if [[ -n "${!head_key:-}" ]]; then
      sbatch_exports+=",${head_key}=${!head_key}"
    fi
  done
  if [[ -n "${MEASURED_ACTIVATION_SCOPE:-}" ]]; then
    sbatch_exports+=",MEASURED_ACTIVATION_SCOPE=${MEASURED_ACTIVATION_SCOPE}"
  fi
  sbatch_exports+=",FUSE_MEASURED_ACTIVATION=${FUSE_MEASURED_ACTIVATION}"
  sbatch_exports+=",FUSE_TOGGLE_NONLINEAR_R_INPUT=${FUSE_TOGGLE_NONLINEAR_R_INPUT}"
  sbatch_exports+=",ENABLE_MEASURED_POOLING=${ENABLE_MEASURED_POOLING}"
for pooling_key in MEASURED_POOLING_MODE POOLING_BUFFER_SOURCE VOLTAGE_RAIL_MODE CORNER_SUPPLY_VOLTAGES; do
    if [[ -n "${!pooling_key:-}" ]]; then
      sbatch_exports+=",${pooling_key}=${!pooling_key}"
    fi
  done
  sbatch_exports+=",ENABLE_PRETRAIN_MEASURED_ACTIVATION=${ENABLE_PRETRAIN_MEASURED_ACTIVATION}"
  sbatch_exports+=",SCALE_MEASURED_ACTIVATION=${SCALE_MEASURED_ACTIVATION}"
  sbatch_exports+=",ACTIVATION_CURVE_PATH=${ACTIVATION_CURVE_PATH}"
  sbatch_exports+=",ACTIVATION_CORNER=${ACTIVATION_CORNER}"
  sbatch_exports+=",ACTIVATION_CORNER_MODE=${ACTIVATION_CORNER_MODE}"
  sbatch_exports+=",PRETRAIN_ACTIVATION_CORNER_MODE=${PRETRAIN_ACTIVATION_CORNER_MODE}"
  sbatch_exports+=",ACTIVATION_RANDOM_CURVE_SHARING=${ACTIVATION_RANDOM_CURVE_SHARING}"
  sbatch_exports+=",FT_CORNER_COUPLED_SAMPLING=${FT_CORNER_COUPLED_SAMPLING}"
  sbatch_exports+=",ACTIVATION_INTERPOLATION=${ACTIVATION_INTERPOLATION}"
  sbatch_exports+=",ACTIVATION_SPLINE_PARAMETERS=${ACTIVATION_SPLINE_PARAMETERS}"
  sbatch_exports+=",ACTIVATION_FIT_CONSTRAINT=${ACTIVATION_FIT_CONSTRAINT}"
  sbatch_exports+=",MC_RELU_MONTE_CARLO_SOURCE=${MC_RELU_MONTE_CARLO_SOURCE}"
  sbatch_exports+=",UNITLESS_MEASURED_PULLBACK_MODE=${UNITLESS_MEASURED_PULLBACK_MODE}"
  sbatch_exports+=",UNITLESS_PULLBACK_Q=${UNITLESS_PULLBACK_Q}"
  sbatch_exports+=",UNITLESS_PULLBACK_K=${UNITLESS_PULLBACK_K},UNITLESS_PULLBACK_R=${UNITLESS_PULLBACK_R}"
  sbatch_exports+=",ENABLE_SPIN_VARIATION=${ENABLE_SPIN_VARIATION},SIGMA_SPIN=${SIGMA_SPIN}"
  sbatch_exports+=",ENABLE_SUMMING_CURRENT_NOISE=${ENABLE_SUMMING_CURRENT_NOISE}"
  sbatch_exports+=",SUMMING_CURRENT_P=${SUMMING_CURRENT_P}"
  sbatch_exports+=",ENABLE_COUPLER_NOISE=${ENABLE_COUPLER_NOISE}"
  sbatch_exports+=",COUPLER_NOISE_P=${COUPLER_NOISE_P}"
  sbatch_exports+=",ENABLE_SLOW_SUMMING_CURRENT=${ENABLE_SLOW_SUMMING_CURRENT}"
  sbatch_exports+=",SLOW_SUMMING_CURRENT=${SLOW_SUMMING_CURRENT}"
  sbatch_exports+=",ENABLE_SLOW_COUPLER_NOISE=${ENABLE_SLOW_COUPLER_NOISE}"
  sbatch_exports+=",SLOW_COUPLER_NOISE=${SLOW_COUPLER_NOISE}"
  sbatch_exports+=",PULSE_MISMATCH_TRAINING_MODE=${PULSE_MISMATCH_TRAINING_MODE}"
  sbatch_exports+=",WEIGHT_QUANT_FACTOR_BITS=${WEIGHT_QUANT_FACTOR_BITS}"
  sbatch_exports+=",ENOB=${ENOB}"
  sbatch_exports+=",TRAIN_CONV_EXPANDED=${TRAIN_CONV_EXPANDED}"
  sbatch_exports+=",ENABLE_NONLINEAR_R=${ENABLE_NONLINEAR_R}"
  sbatch_exports+=",NONLINEAR_R_TRAIN_MODE=${NONLINEAR_R_TRAIN_MODE}"
  sbatch_exports+=",NONLINEAR_R_CORNER_RANGE=${NONLINEAR_R_CORNER_RANGE}"
  sbatch_exports+=",NONLINEAR_R_TABLE=${NONLINEAR_R_TABLE}"
  sbatch_exports+=",NONLINEAR_R_MC_QUANTITY=${NONLINEAR_R_MC_QUANTITY}"
  sbatch_exports+=",NONLINEAR_R_CURVE_SHARING=${NONLINEAR_R_CURVE_SHARING}"
  sbatch_exports+=",NONLINEAR_R_CURVE_SEED=${NONLINEAR_R_CURVE_SEED}"
  sbatch_exports+=",CHAN_0=${chan0},NUM_LAYERS=${num_layers}"
  sbatch_exports+=",CHUNK_ID=${chunk_id},CHUNK_TAG=${chunk_tag},COMB_LIST=${comb_list}"

  echo "Submitting: C${chan0} N${num_layers} chunk=${chunk_id} tag=${chunk_tag} combos_in_job=${MAX_TASKS_PER_GPU}"
  [[ ! -v RESISTANCE_FLOOR_OHMS ]] || sbatch_exports+=",RESISTANCE_FLOOR_OHMS=${RESISTANCE_FLOOR_OHMS}"
  if [[ "${TC_NONIDEALITIES:-false}" == true ]]; then
    for key in TC_EVAL_ACTIVATION_CURVE_PATH TC_EVAL_ACTIVATION_CORNER TC_SOLVER_DENSE_OUTPUT TC_NOISE_REPLAY_CACHE; do
      [[ ! -v "$key" ]] || sbatch_exports+=",${key}=${!key}"
    done
    [[ ! -v TC_CONV_METHOD ]] || sbatch_exports+=",TC_CONV_METHOD=${TC_CONV_METHOD}"
    [[ ! -v TC_CURVE_SAMPLING ]] || sbatch_exports+=",TC_CURVE_SAMPLING=${TC_CURVE_SAMPLING}"
    [[ ! -v TC_CURVE_TOP_N ]] || sbatch_exports+=",TC_CURVE_TOP_N=${TC_CURVE_TOP_N}"
    for key in TC_NONIDEALITIES TC_STATE TC_EVAL_METHOD TC_MEAN_TABLE TC_COVARIANCE_TABLE NONLINEAR_R_CURVE_SAMPLING TC_EMPIRICAL_CURVE_BANK TC_FB_ASD_PATH TC_NOISE_REFERENCE_R TC_ASD_REFERENCE_P TC_METADATA_PATH EXPANDED_GAUSSIAN_CURVE_CPU_OFFLOAD TC_CURVE_CPU_OFFLOAD MEASURED_POOLING_CURVE_PATH MEASURED_POOLING_NOMINAL_R SPIN_VARIATION_MEAN SPIN_VARIATION_SEED SUMMING_NOISE_SEED COUPLER_NOISE_SEED ACTIVATION_CURVE_SEED HARDWARE_SEED DATA_SEED N_TRIALS; do
      [[ ! -v "$key" ]] || sbatch_exports+=",${key}=${!key}"
    done
  fi
  local -a submit_args=(--parsable)
  if [[ -n ${SBATCH_DEPENDENCY:-} ]]; then
    submit_args+=("--dependency=$SBATCH_DEPENDENCY")
  fi
  submit_args+=("--gres=gpu:$GPUS_PER_JOB" "--export=$sbatch_exports" "$SBATCH_SCRIPT")
  if [[ "${TC_DRY_RUN:-false}" == true ]]; then
    printf 'sbatch'
    printf ' %q' "${submit_args[@]}"
    printf '\n'
    return 0
  fi
  jid=$(
    BLOCKS_LIST="${BLOCKS_LIST}" \
    sbatch "${submit_args[@]}"
  ) || { echo "Failed to submit ${EXP}" >&2; exit 1; }
  echo "  -> job ${jid}"
  JOBS_BY_EXP["${EXP}"]+="${jid}:"
}

wait_for_jobs() {
  local -a ids=("$@")
  for i in "${!ids[@]}"; do
    ids[$i]="${ids[$i]%%;*}"
    ids[$i]="${ids[$i]%%.*}"
  done
  [[ ${#ids[@]} -gt 0 ]] || return 0

  while :; do
    local done=0
    for j in "${ids[@]}"; do
      local state
      state=$(sacct -X -n -j "$j" -o State 2>/dev/null | head -n1)
      case "$state" in
        *COMPLETED*|*FAILED*|*CANCELLED*|*TIMEOUT*|*OUT_OF_MEMORY*) ((done++)) ;;
        ""|RUNNING|PENDING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED|RESIZING|PREEMPTED|NODE_FAIL) : ;;
        *) : ;;
      esac
    done
    (( done == ${#ids[@]} )) && break
    sleep 20
  done
}

merge_csvs_for_exp() {
  local exp="$1"
  local joblist="${JOBS_BY_EXP[$exp]}"
  joblist="${joblist%:}"
  IFS=':' read -r -a ids <<< "$joblist"
  echo "EXP: ${exp}, joblist: ${joblist}"

  wait_for_jobs "${ids[@]}"

  mkdir -p "${MERGE_OUT_DIR}"
  local merged_out="${MERGE_OUT_DIR}/${exp}_merged.csv"

  local csvs=()
  for j in "${ids[@]}"; do
    local slog="${SLURM_LOG_DIR}/slurm_${j}.out"
    [[ -s "$slog" ]] || { echo "[WARN] Missing slurm log $slog"; continue; }
    local last; last=$(tail -n 1 "$slog" || true)
    local csv_path
    csv_path=$(sed -nE 's/^Wrote[[:space:]]+(.+\.csv)$/\1/p' <<< "$last")
    if [[ -n "$csv_path" && -f "$csv_path" ]]; then
      csvs+=("$csv_path")
    else
      echo "[WARN] No CSV path found in last line of $slog: $last"
    fi
  done

  if ((${#csvs[@]}==0)); then
    echo "[WARN] No CSVs to merge for ${exp}"
    return 0
  fi

  echo "[MERGE] ${exp}: ${#csvs[@]} files -> ${merged_out}"
  python -u "${MERGE_SCRIPT}" "${merged_out}" "${csvs[@]}"
  echo "[MERGED SAVED] ${merged_out}"
}

# ---------------------------
# Main launch: pack combos into COMB_LIST chunks.
#
# COMB_LIST content (newline-delimited records):
#   comb_tag<TAB>params<TAB>inp_str<TAB>out_str<TAB>pool_str
#
# This avoids fragile delimiters like commas/semicolons.
# ---------------------------
for IMG_TYPE in "${IMG_TYPES[@]}"; do
  for PCN in "${PCNS[@]}"; do
    for CIRC_CONF in "${CIRC_CONFS[@]}"; do
      for CHAN_0 in "${CHAN_0_LIST[@]}"; do
        layers_str="${NUM_LAYERS_BY_CHAN0[${CHAN_0}]:-}"
        [[ -n "${layers_str}" ]] || { echo "[WARN] No layers for CHAN_0=${CHAN_0}, skip."; continue; }
        read -r -a LAYERS_ARR <<< "${layers_str}"

        for NUM_LAYERS in "${LAYERS_ARR[@]}"; do
          chunk_id=0
          chunk_count=0
          first_tag=""
          last_tag=""
          comb_list=""

          if (( SHOW_COMB_ONLY == 1 )); then
            echo "CHAN_0=${CHAN_0} NUM_LAYERS=${NUM_LAYERS}"
          fi

          while IFS=$'\t' read -r params comb_tag chan0 num_layers inp_str out_str pool_str; do
            if (( SHOW_COMB_ONLY == 1 )); then
              echo "${comb_tag}"
              continue
            fi

            # record: comb_tag<TAB>params<TAB>inp_str<TAB>out_str<TAB>pool_str
            rec="${comb_tag}"$'\t'"${params}"$'\t'"${inp_str}"$'\t'"${out_str}"$'\t'"${pool_str}"

            if (( chunk_count == 0 )); then
              comb_list="${rec}"
              first_tag="${comb_tag}"
              last_tag="${comb_tag}"
            else
              # If multiple combs, comb_list is separated by new lines.
              comb_list+=$'\n'"${rec}"
              last_tag="${comb_tag}"
            fi

            ((chunk_count++))

            if (( chunk_count >= MAX_TASKS_PER_GPU )); then
              # if only 1 combo in chunk, make EXP include exact comb tag
              if (( chunk_count == 1 )); then
                chunk_tag="${first_tag}"
              else
                chunk_tag="${first_tag}__to__${last_tag}"
              fi
              submit_chunk "${PCN}" "${IMG_TYPE}" "${CIRC_CONF}" "${CHAN_0}" "${NUM_LAYERS}" "${chunk_id}" "${chunk_tag}" "${comb_list}"
              ((chunk_id++))
              chunk_count=0
              first_tag=""
              last_tag=""
              comb_list=""
            fi
          done < <(
            generate_combs \
              "${CHAN_0}" "${NUM_LAYERS}" "${NUM_COMB_PER_NUM_LAYER}" |
              select_generated_combs
          )

          # flush remainder
          if (( chunk_count > 0 )); then
            if (( chunk_count == 1 )); then
              chunk_tag="${first_tag}"
            else
              chunk_tag="${first_tag}__to__${last_tag}"
            fi
            submit_chunk "${PCN}" "${IMG_TYPE}" "${CIRC_CONF}" "${CHAN_0}" "${NUM_LAYERS}" "${chunk_id}" "${chunk_tag}" "${comb_list}"
          fi
        done
      done
    done
  done
done

# In show-only mode: stop after printing all combs (CHAN_0, NUM_LAYERS)
if (( SHOW_COMB_ONLY == 1 )); then
  exit 0
fi

# A dependent campaign consumes the submitted IDs and handles its own results.
if [[ "${SUBMIT_ONLY:-false}" == true ]]; then
  exit 0
fi

# Wait and merge
for exp in "${!JOBS_BY_EXP[@]}"; do
  merge_csvs_for_exp "$exp"
done

echo "Merged CSVs:"
CSV_PATHS=()
for exp in "${!JOBS_BY_EXP[@]}"; do
  csv_path="${MERGE_OUT_DIR}/${exp}_merged.csv"
  echo "  ${csv_path}"
  [[ -f "${csv_path}" ]] && CSV_PATHS+=( "${csv_path}" )
done


if ((${#CSV_PATHS[@]} > 0)); then
  echo "[SUMMARY] Writing dict pickle -> ${SUMMARY_PKL_OUT}"
  python -u "${SUMMARY_CSV_SCRIPT}" --out "${SUMMARY_PKL_OUT}" "${CSV_PATHS[@]}"
else
  echo "[SUMMARY] No merged CSVs found; skip pickle summary."
fi
