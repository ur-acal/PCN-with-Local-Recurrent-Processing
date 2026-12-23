#!/bin/bash

REPO_ROOT="${REPO_ROOT:-/scratch/rzeng7/repos/PCN-with-Local-Recurrent-Processing}"
SBATCH_SCRIPT="${MC45_WORKER:-${REPO_ROOT}/launch_scripts/run_mc45_toggle_ablation.sh}"

###############################################################################################
# running with
# module swap slurm slurm/24.05.0.b1
# ( source ./launch_scripts/slurm_run_mc45_toggle_ablation.sh ) \
#  > ./logs/scheduler_slurm/slurm_mc45_toggle_ablation.log 2>&1 < /dev/null &
# Optional total-current clamp (export before sourcing this scheduler):
# export RHS_CURRENT_SUMMARY=hardware_data/summing_current_limit/current_limits_stage_pooled_p99.md
# Use a path accessible on the compute nodes. Explicit custom tables already
# contain the bounds; no percentile override is needed. Pooled rows limit FF
# and FB independently with the same bounds; the classifier keeps its own row.
# For original percentile summaries, RHS_CURRENT_BOUND_PERCENTILE selects the
# column (default 99). Empty/unset RHS_CURRENT_SUMMARY disables clamping.
# RHS_CURRENT_AUDIT_PATH is optional reporting only. Use a distinct OUTPUT_ROOT.
# Pinned model/settings: docs/current_pcn_reference.md (checkpoint restores head,
# classifier bias and measured-ReLU scope unless explicitly overridden).

#(
#  export N_TRIALS=5 \
#         N_SERVERS=6 \
#         OUTPUT_ROOT=results/nonlinearR_mean_curve_noMT \
#         MODEL_NAME=TIMMQAT5b8aNT0p0mulTIMMPCNetNoBatchNorm_PCConvReLU6_0.0eps_ToggleODEXInitFFFB_dopri5Solver_1.75TEnd_0.0001Tol_0.001WD_128BS_0.01LR_C100_3K1S96C_0.25Dropout_16Layers4l5l4_2Pool_srrlDistill_a0p3_t2p0_scanGFI_1REP \
#         MODEL_DIR=saved_ckpt_runs/nonlinearR_mean_curve_noMT \
#         FULL_45_CORNER_C=282e-15 \
#         MC_COUPLER_NONLINEAR_VARIATION_SOURCE=coupler_monte \
#         MC_COUPLER_NONLINEAR_VARIATION_QUANTITY=conductance \
#         MC_COUPLER_NOMINAL_R=67e3 \
#         NONLINEAR_R_CURVE_SAMPLING=empirical_with_replacement
#
#  source ./launch_scripts/slurm_run_mc45_toggle_ablation.sh
#) > ./logs/scheduler_slurm/slurm_mc45_nonlinearR_mean_curve_noMT.log 2>&1 < /dev/null &
###############################################################################################

N_SERVERS="${N_SERVERS:-6}"
N_TRIALS="${N_TRIALS:-2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/mc45_alternative_gaussian_2trials_59p50}"
CORNER_IDS="${CORNER_IDS:-}"
export FIXED_COUPLER_MC_INDEX="${FIXED_COUPLER_MC_INDEX:-}"
export RHS_CURRENT_SUMMARY="${RHS_CURRENT_SUMMARY:-}"
export RHS_CURRENT_BOUND_PERCENTILE="${RHS_CURRENT_BOUND_PERCENTILE:-99}"
export RHS_CURRENT_AUDIT_PATH="${RHS_CURRENT_AUDIT_PATH:-}"
export MODEL_NAME="${MODEL_NAME:-TIMMQAT5b8aNT0p25mulTIMMPCNetNoBatchNorm_PCConvReLU6_0.0eps_ToggleODEXInitFFFB_dopri5Solver_1.75TEnd_0.0001Tol_0.001WD_128BS_0.01LR_C100_3K1S96C_0.25Dropout_16Layers4l5l4_2Pool_srrlDistill_a0p3_t2p0_scanGFI_1REP}"
export MODEL_DIR="${MODEL_DIR:-saved_ckpt_runs/direct_fixed}"
export WEIGHT_QUANT_FACTOR_BITS="${WEIGHT_QUANT_FACTOR_BITS:-none}"
export ENOB="${ENOB:-8}"
export TOGGLE_TIMING_MODE="${TOGGLE_TIMING_MODE:-derived}"
export TOGGLE_N_CYCLES="${TOGGLE_N_CYCLES:-5}"
export TOGGLE_TIME_SPLIT="${TOGGLE_TIME_SPLIT:-0.5}"
export TOGGLE_FAST_PATH="${TOGGLE_FAST_PATH:-true}"
export TOGGLE_Y_TIME="${TOGGLE_Y_TIME:-5e-9}"
export Z_OVER_Y_TIME="${Z_OVER_Y_TIME:-3}"
export V_DD="${V_DD:-0.1}"
export ONE_OVER_Q="${ONE_OVER_Q:-1}"

export MC_45_CORNER_DIR="${MC_45_CORNER_DIR:-hardware_data/mc_45_corners}"
export ROOM_TEMPERATURE_C="${ROOM_TEMPERATURE_C:-25.0}"
export FULL_45_CORNER_C="${FULL_45_CORNER_C:-1.2e-13}"
# coupler non-linearity and variation
export MC_COUPLER_NONLINEAR_VARIATION_SOURCE="${MC_COUPLER_NONLINEAR_VARIATION_SOURCE:-CU_4500_r_vs_vin.csv}" # or coupler_monte
export MC_COUPLER_NONLINEAR_VARIATION_QUANTITY="${MC_COUPLER_NONLINEAR_VARIATION_QUANTITY:-resistance}" # conductance for coupler_monte
export MC_COUPLER_NOMINAL_R="${MC_COUPLER_NOMINAL_R:-30e3}" # 67k for coupler_monte
export ENABLE_NONLINEAR_R="${ENABLE_NONLINEAR_R:-true}"
export ENABLE_DIFF_MISMATCH="${ENABLE_DIFF_MISMATCH:-false}"
export NONLINEAR_R_CURVE_SHARING="${NONLINEAR_R_CURVE_SHARING:-per_coupler}"
export NONLINEAR_R_CURVE_SAMPLING="${NONLINEAR_R_CURVE_SAMPLING:-multivariate_gaussian}"
export NONLINEAR_R_CURVE_EDGE_CHUNK_SIZE="${NONLINEAR_R_CURVE_EDGE_CHUNK_SIZE:-65536}"
# Spin variation
export MC_SPIN_VARIATION_SOURCE="${MC_SPIN_VARIATION_SOURCE:-PVT_Monte_Carlo_Results_SPIN.csv}"
export ENABLE_SPIN_VARIATION="${ENABLE_SPIN_VARIATION:-true}"
# measured act function
export MC_RELU_MONTE_CARLO_SOURCE="${MC_RELU_MONTE_CARLO_SOURCE:-relu_monteCarlo}"
export ENABLE_MEASURED_ACTIVATION="${ENABLE_MEASURED_ACTIVATION:-true}"
export MEASURED_ACTIVATION_SCOPE="${MEASURED_ACTIVATION_SCOPE:-}"
export FUSE_MEASURED_ACTIVATION="${FUSE_MEASURED_ACTIVATION:-true}"
export ACTIVATION_CURVE_SHARING="${ACTIVATION_CURVE_SHARING:-per_model}"
export ACTIVATION_INTERPOLATION="${ACTIVATION_INTERPOLATION:-piecewise_linear}"
export ACTIVATION_FIT_CONSTRAINT="${ACTIVATION_FIT_CONSTRAINT:-auto}"
export ACTIVATION_NORMALIZE_POSITIVE_ENDPOINT="${ACTIVATION_NORMALIZE_POSITIVE_ENDPOINT:-false}"
export COMPILE_MEASURED_ACTIVATION="${COMPILE_MEASURED_ACTIVATION:-false}"
# measured pooling
export ENABLE_MEASURED_POOLING="${ENABLE_MEASURED_POOLING:-false}"
# noise
export ENABLE_SUMMING_CURRENT_NOISE="${ENABLE_SUMMING_CURRENT_NOISE:-true}"
export SUMMING_CURRENT_P="${SUMMING_CURRENT_P:-0.6e-12}"
export ENABLE_COUPLER_NOISE="${ENABLE_COUPLER_NOISE:-true}"
export COUPLER_NOISE_P="${COUPLER_NOISE_P:-0.6e-12}"
export ENABLE_SLOW_SUMMING_CURRENT="${ENABLE_SLOW_SUMMING_CURRENT:-false}"
export SLOW_SUMMING_CURRENT="${SLOW_SUMMING_CURRENT:-2.47e-9}"
export ENABLE_SLOW_COUPLER_NOISE="${ENABLE_SLOW_COUPLER_NOISE:-false}"
export SLOW_COUPLER_NOISE="${SLOW_COUPLER_NOISE:-2.47e-9}"
# DTC pulse
export ENABLE_DTC_NONIDEALITY="${ENABLE_DTC_NONIDEALITY:-true}"
export MC_DTC_PULSE_WIDTH_VARIATION_SOURCE="${MC_DTC_PULSE_WIDTH_VARIATION_SOURCE:-PVT_45corner_DTC_pulse_width.csv}"
export DTC_CHARACTERIZED_NOMINAL_FRACTION="${DTC_CHARACTERIZED_NOMINAL_FRACTION:-0.0625}"
export DTC_LEADING_EDGE_VARIATION_STD="${DTC_LEADING_EDGE_VARIATION_STD:-0.0}"
export DTC_LEADING_EDGE_JITTER_STD="${DTC_LEADING_EDGE_JITTER_STD:-0.005}"
export DTC_FALLING_EDGE_JITTER_STD="${DTC_FALLING_EDGE_JITTER_STD:-0.005}"

ALL_CORNER_IDS=()
if [[ -n "${CORNER_IDS:-}" ]]; then
  read -r -a ALL_CORNER_IDS <<< "${CORNER_IDS}"
else
  for process in TT FF SS FS SF; do
    for voltage in 0 1 2; do
      for temperature in 0 1 2; do
        ALL_CORNER_IDS+=("${process}_V${voltage}_T${temperature}")
      done
    done
  done
fi

N_SHARDS="${N_SERVERS}"
if (( N_SHARDS > ${#ALL_CORNER_IDS[@]} )); then
  N_SHARDS="${#ALL_CORNER_IDS[@]}"
fi

echo "scheduler_n_servers=${N_SERVERS}"
echo "scheduler_n_shards=${N_SHARDS}"
echo "scheduler_n_trials=${N_TRIALS}"
echo "scheduler_corner_ids=${CORNER_IDS:-all}"
echo "scheduler_fixed_coupler_mc_index=${FIXED_COUPLER_MC_INDEX:-none}"
echo "scheduler_output_root=${OUTPUT_ROOT}"
echo "scheduler_weight_quant_factor_bits=${WEIGHT_QUANT_FACTOR_BITS}"
echo "scheduler_enob=${ENOB}"
echo "scheduler_toggle_n_cycles=${TOGGLE_N_CYCLES}"
echo "scheduler_v_dd=${V_DD}"
echo "scheduler_one_over_q=${ONE_OVER_Q}"
echo "scheduler_input_quant_bits=${INPUT_QUANT_BITS:-auto}"
echo "scheduler_center_student_input=${CENTER_STUDENT_INPUT:-auto}"
echo "scheduler_coupler_source=${MC_COUPLER_NONLINEAR_VARIATION_SOURCE}"
echo "scheduler_curve_sampling=${NONLINEAR_R_CURVE_SAMPLING}"
echo "scheduler_activation_curve_sharing=${ACTIVATION_CURVE_SHARING}"
echo "scheduler_enable_slow_summing_current=${ENABLE_SLOW_SUMMING_CURRENT}"
echo "scheduler_slow_summing_current=${SLOW_SUMMING_CURRENT}"
echo "scheduler_enable_slow_coupler_noise=${ENABLE_SLOW_COUPLER_NOISE}"
echo "scheduler_slow_coupler_noise=${SLOW_COUPLER_NOISE}"

CORNER_GROUPS=()
corner_index=0
for corner_id in "${ALL_CORNER_IDS[@]}"; do
  shard=$((corner_index % N_SHARDS))
  CORNER_GROUPS[${shard}]="${CORNER_GROUPS[${shard}]} ${corner_id}"
  corner_index=$((corner_index + 1))
done

dependency_args=()
if [[ -n ${SBATCH_DEPENDENCY:-} ]]; then
  dependency_args+=("--dependency=$SBATCH_DEPENDENCY")
fi

for ((shard = 0; shard < N_SHARDS; shard++)); do
  corner_ids="${CORNER_GROUPS[${shard}]# }"
  output_dir="${OUTPUT_ROOT}/shard_${shard}"
  jid=$(
    sbatch --parsable "${dependency_args[@]}" \
      --export=ALL,IS_SLURM=1,REPO_ROOT="${REPO_ROOT}",N_TRIALS="${N_TRIALS}",CORNER_IDS="${corner_ids}",OUTPUT_DIR="${output_dir}" \
      "${SBATCH_SCRIPT}"
  ) || { echo "Failed to submit MC45 shard ${shard}" >&2; exit 1; }
  echo "submitted job ${jid}: shard=${shard}, corners=${corner_ids}"
  sleep "1"
done
