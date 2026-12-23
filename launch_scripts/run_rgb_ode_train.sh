#!/bin/bash -l
#SBATCH -N 1
#SBATCH -p ising
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16            # modest CPU request so the node can be shared
#SBATCH --gres=gpu:1                  # exactly ONE GPU; allows packing on 4-GPU nodes
#SBATCH -t 90:10:00
#SBATCH -o logs/slurm_jobs/slurm_%j.out

set -o pipefail

# OpenMP settings:
#export OMP_NUM_THREADS=1
#export OMP_PLACES=threads
#export OMP_PROC_BIND=spread

IS_SLURM="${IS_SLURM:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

cd "${REPO_ROOT}"

if [[ "${IS_SLURM}" == 1 ]]; then
  source activate base
  conda activate scanbase
fi

ORIG_T_INP="${ORIG_T_INP:-false}"
DATASET_NAME="${DATASET_NAME:-cifar100}"
EXP="DS_PCN"
LOGDIR="${TRAIN_LOG_DIR:-./logs/${EXP}}"
mkdir -p "${LOGDIR}"

if [[ "${ORIG_T_INP}" == "true" ]]; then
  TEACHER_CKPT="${TEACHER_CKPT:-checkpoint/efficientnet_v2_l_${DATASET_NAME}.pth}"
  TEACHER_ARCH="${TEACHER_ARCH:-efficientnet_v2_l}"
else
  TEACHER_CKPT="${TEACHER_CKPT:-checkpoint/b4_100.pth}"
  TEACHER_ARCH="${TEACHER_ARCH:-efficientnet_v2_l}"
  if [[ "${DATASET_NAME}" == "cifar10" ]]; then
    TEACHER_CKPT="checkpoint/b4.pth"
    TEACHER_ARCH="efficientnet-b4"
  fi
fi
TEACHER_ARCH_SOURCE="${TEACHER_ARCH_SOURCE:-auto}"
TEACHER_INPUT_SIZE="${TEACHER_INPUT_SIZE:-224}"
TEACHER_CENTER_CROP="${TEACHER_CENTER_CROP:-true}"

NEG_SAMPLE="${NEG_SAMPLE:-index}"
CONTRAST_METHOD="${CONTRAST_METHOD:-memory}"
DISTILL_ALPHA="${DISTILL_ALPHA:-0.3}"
DISTILL_TEMPERATURE="${DISTILL_TEMPERATURE:-2.0}"

PCN="${PCN:-PCNetNoBatchNorm}"
PCCONV="${PCCONV:-PCConvReLU6}"
ODE_BLOCK="${ODE_BLOCK:-ODEXInitFFFB}"
T_END="${T_END:-1.75}"
WARMUP_EPOCH="${WARMUP_EPOCH:-0}"
IS_TIMM="${IS_TIMM:-true}"
TIMM_SCHED="${TIMM_SCHED:-cosine}"
METHOD="${METHOD:-dopri5}"
AVG_POOLING="${AVG_POOLING:-false}"

TRAIN_EXTRA_ARGS=()
[[ -z "${TRAIN_SAVE_PATH:-}" ]] || TRAIN_EXTRA_ARGS+=(--save_path "${TRAIN_SAVE_PATH}")
[[ -z "${TRAIN_COMPLETION_JSON:-}" ]] || TRAIN_EXTRA_ARGS+=(--completion_json "${TRAIN_COMPLETION_JSON}")
[[ -z "${N_STEPS:-}" ]] || TRAIN_EXTRA_ARGS+=(--n_steps "${N_STEPS}")
[[ -z "${REHEARSAL_ROOT:-}" ]] || TRAIN_EXTRA_ARGS+=(--rehearsal_root "${REHEARSAL_ROOT}")

INP_CHANNELS="${INP_CHANNELS:-3 64 64 128 128 256 256 256}"
OUT_CHANNELS="${OUT_CHANNELS:-64 64 128 128 256 256 256 256}"
MAX_POOL="${MAX_POOL:-0 0 1 0 1 0 0 0}"

# XInit blocks still needs to apply pooling to initialize the state
# if we are using stride-2 conv. So no savings so far.
#INP_CHANNELS="${INP_CHANNELS:-3 16 64 64 128 128 256}"
#OUT_CHANNELS="${OUT_CHANNELS:-16 64 64 128 128 256 256}"
#MAX_POOL="${MAX_POOL:-0 0 0 0 0 0 0}"
#STRIDE=(1 1 1 2 1 2 1)
#MAX_POOL="${MAX_POOL:-0 0 0 1 0 1 0}"

read -r -a INP <<< "${INP_CHANNELS}"
read -r -a OUT <<< "${OUT_CHANNELS}"
read -r -a POOL <<< "${MAX_POOL}"

# Consecutive output-channel groups, including the stem; full arrays remain in training args.
CHANNEL_GROUPS=""
PREV_CHANNEL=""
CHANNEL_COUNT=0
for CHANNEL in "${OUT[@]}"; do
  if [[ "${CHANNEL}" != "${PREV_CHANNEL}" && ${CHANNEL_COUNT} -gt 0 ]]; then
    CHANNEL_GROUPS+="${CHANNEL_COUNT}x${PREV_CHANNEL}_"
    CHANNEL_COUNT=0
  fi
  PREV_CHANNEL="${CHANNEL}"
  CHANNEL_COUNT=$((CHANNEL_COUNT + 1))
done
CHANNEL_GROUPS+="${CHANNEL_COUNT}x${PREV_CHANNEL}"
POOL_COUNT=0
for POOL_FLAG in "${POOL[@]}"; do
  if [[ "${POOL_FLAG}" -ne 0 ]]; then
    POOL_COUNT=$((POOL_COUNT + 1))
  fi
done
EXP_SUFFIX="${PCN}_${ODE_BLOCK}_${T_END}TEnd_${DATASET_NAME}_${CHANNEL_GROUPS}_${POOL_COUNT}P"
EXP_SUFFIX="${EXP_SUFFIX}_job${SLURM_JOB_ID:-local_${BASHPID}}"

#INP=(3  64 64  128 128 128 256 256) # ~0.73 on CiFar-100
#OUT=(64 64 128 128 128 256 256 256)
#POOL=(0 0  1   0   0   1   0   0)
#INP=(3  64 64  128 128 128 128 256 256 256 512 512)
#OUT=(64 64 128 128 128 128 256 256 256 512 512 512)
#POOL=(0 0  1   0   0   0   1   0   0   0   0   0  )
#INP=(3  64 64  128 128 256 256 256)
#OUT=(64 64 128 128 256 256 256 256)
#POOL=(0 0  1   0   1   0   0   0)
STRIDE=(1)
KSZ=(3)
PADDING=1
NOISE_LEVEL=0.

python train_ode_cifar.py \
  --optim         "SGD" \
  --img_type      "rgb" \
  --rggb_to_rgb   "false" \
  --dataset       "${DATASET_NAME}" \
  --timm_trainer  "${IS_TIMM}" \
  --timm_sched    "${TIMM_SCHED}" \
  --num_epochs    300 \
  --warmup_epoch  "${WARMUP_EPOCH}" \
  --eval_every    5 \
  --offset_eps    "${OFFSET_EPS:-0.0}" \
  --inp_channels  "${INP[@]}" \
  --out_channels  "${OUT[@]}" \
  --max_pool      "${POOL[@]}" \
  --kernel_size   "${KSZ[@]}" \
  --padding       "${PADDING}" \
  --stride        "${STRIDE[@]}" \
  --dropout       0.25 \
  --tie_weights   "false" \
  --tie_bp        "false" \
  --bypass        "false" \
  --batch_size    128 \
  --method        "${METHOD}" \
  --avg_pooling   "${AVG_POOLING}" \
  --tol           "0.0001" \
  --t_end         "${T_END}" \
  --noise_type    "mul" \
  --pcn           "${PCN}" \
  --pc_conv       "${PCCONV}" \
  --ode_block     "${ODE_BLOCK}" \
  --teacher_ckpt "${TEACHER_CKPT}" \
  --teacher_arch "${TEACHER_ARCH}" \
  --teacher_arch_source "${TEACHER_ARCH_SOURCE}" \
  --teacher_input_size "${TEACHER_INPUT_SIZE}" \
  --teacher_center_crop "${TEACHER_CENTER_CROP}" \
  --distill_method none \
  --contrast_method "${CONTRAST_METHOD}" \
  --neg_sample      "${NEG_SAMPLE}" \
  --orig_t_inp      "${ORIG_T_INP}" \
  --distill_alpha "${DISTILL_ALPHA}" \
  --distill_temperature "${DISTILL_TEMPERATURE}" \
  "${TRAIN_EXTRA_ARGS[@]}" \
  2>&1 | tee "${LOGDIR}/train_${EXP}_${EXP_SUFFIX}.log"
