#!/bin/bash
#SBATCH --job-name=a32-reor-ppo
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-reor-ppo-%j.out

# CPU-only cluster hygiene: small 256x256 MLP PPO with CPU Newton/MuJoCo rollouts MUST use --gres=none (0 GPUs).
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export CUDA_VISIBLE_DEVICES=""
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
# Isolate candidate bundle by default; only publish to the shared live modality_2x2_bundle when PUBLISH_2X2=1 AND STAGE_MODE=full!
PUBLISH_2X2="${PUBLISH_2X2:-0}"
MODALITY_2X2_ROOT="${MODALITY_2X2_ROOT:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/modality_2x2_bundle}"
MIN_PUBLISH_SR="${MIN_PUBLISH_SR:-0.50}"
MIN_PUBLISH_PCT_LE4N="${MIN_PUBLISH_PCT_LE4N:-0.90}"
SEED="${SEED:-42}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1500000}"
mkdir -p "$OUT_DIR"

PUBLISH_ARGS=()
if [ "$PUBLISH_2X2" = "1" ] && [ "$STAGE_MODE" = "full" ]; then
  PUBLISH_ARGS=(
    --modality-2x2-root "$MODALITY_2X2_ROOT"
    --min-publish-success-rate "$MIN_PUBLISH_SR"
    --min-publish-pct-le4n "$MIN_PUBLISH_PCT_LE4N"
  )
fi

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
  --device cpu \
  --stage-mode "$STAGE_MODE" \
  --obs-modality "$OBS_MODALITY" \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps "$TOTAL_TIMESTEPS" \
  --episode-seconds 12.0 \
  --save-every-updates 8 \
  --seed "$SEED" \
  "${PUBLISH_ARGS[@]}" \
  "${INIT_ARGS[@]}"
