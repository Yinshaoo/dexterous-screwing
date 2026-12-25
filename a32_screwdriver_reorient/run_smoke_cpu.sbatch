#!/bin/bash
#SBATCH --job-name=a32-reor-smk
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-reor-smk-%j.out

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

OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/smoke-${HAND_SIDE}-${STAGE_MODE}-${OBS_MODALITY}-${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT_DIR"

"$RL_PY" -u -m a32_screwdriver_reorient.train_reorient_ppo \
  --mode smoke \
  --device cpu \
  --stage-mode "$STAGE_MODE" \
  --obs-modality "$OBS_MODALITY" \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --n-envs 4 \
  --n-steps 64 \
  --episode-seconds 10.0
