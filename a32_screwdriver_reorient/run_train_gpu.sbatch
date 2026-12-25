#!/bin/bash
#SBATCH --job-name=a32-reor-ppo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-reor-ppo-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export PYTHONPATH="${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

RL_PY="${DATA_ROOT}/envs/rl/bin/python"
HAND_SIDE="${HAND_SIDE:-left}"
STAGE_MODE="${STAGE_MODE:-full}"
OBS_MODALITY="${OBS_MODALITY:-no_tactile}"
if [ "$OBS_MODALITY" != "no_tactile" ] && [ "$OBS_MODALITY" != "with_tactile" ]; then
  echo "ERROR: Invalid OBS_MODALITY=${OBS_MODALITY}; expected no_tactile or with_tactile" >&2
  exit 1
fi
SCENE_DIR="${SCENE_DIR:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/scene_${HAND_SIDE}}"
if [ "$STAGE_MODE" = "stage2_only" ]; then
  DEFAULT_META="${SCENE_DIR}/scene_stage2_meta.json"
else
  DEFAULT_META="${SCENE_DIR}/scene_meta.json"
fi
SCENE_META="${SCENE_META:-${DEFAULT_META}}"
if [ ! -f "$SCENE_META" ]; then
  echo "ERROR: Missing canonical scene metadata: ${SCENE_META}" >&2
  echo "Build canonical scenes first via: OUT_DIR=${DATA_ROOT}/platform-migration/a32-screwdriver-reorient sbatch a32_screwdriver_reorient/run_cpu_verify.sbatch" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/ppo-${HAND_SIDE}-${STAGE_MODE}-${OBS_MODALITY}-${SLURM_JOB_ID:-local}}"
MODALITY_2X2_ROOT="${MODALITY_2X2_ROOT:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/modality_2x2_bundle}"
SEED="${SEED:-42}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1500000}"
mkdir -p "$OUT_DIR"

INIT_ARGS=()
if [ -n "${INIT_DIR:-}" ]; then
  INIT_MODEL="${INIT_DIR}/latest_model.zip"
  [ -f "$INIT_MODEL" ] || INIT_MODEL="${INIT_DIR}/final_model.zip"
  INIT_VN="${INIT_DIR}/latest_vecnorm.pkl"
  [ -f "$INIT_VN" ] || INIT_VN="${INIT_DIR}/final_vecnorm.pkl"
  if [ ! -f "$INIT_MODEL" ] || [ ! -f "$INIT_VN" ]; then
    echo "ERROR: INIT_DIR=${INIT_DIR} missing latest/final model & vecnorm checkpoints" >&2
    exit 1
  fi
  INIT_ARGS=(--init-model "$INIT_MODEL" --init-vecnorm "$INIT_VN")
  if [ "${RESUME:-0}" = "1" ]; then
    INIT_ARGS+=(--resume)
  fi
fi

"$RL_PY" -u -m a32_screwdriver_reorient.train_reorient_ppo \
  --mode train \
  --device cuda \
  --stage-mode "$STAGE_MODE" \
  --obs-modality "$OBS_MODALITY" \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --modality-2x2-root "$MODALITY_2X2_ROOT" \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps "$TOTAL_TIMESTEPS" \
  --episode-seconds 12.0 \
  --save-every-updates 8 \
  --seed "$SEED" \
  "${INIT_ARGS[@]}"
