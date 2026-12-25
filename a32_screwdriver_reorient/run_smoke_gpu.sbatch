#!/bin/bash
#SBATCH --job-name=a32-reor-smk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-reor-smk-%j.out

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
SCENE_DIR="${SCENE_DIR:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/cpu_verify_32891/scene_${HAND_SIDE}}"
if [ "$STAGE_MODE" = "stage2_only" ]; then
  DEFAULT_META="${SCENE_DIR}/scene_stage2_meta.json"
else
  DEFAULT_META="${SCENE_DIR}/scene_meta.json"
fi
SCENE_META="${SCENE_META:-${DEFAULT_META}}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/smoke-${HAND_SIDE}-${STAGE_MODE}-${SLURM_JOB_ID}}"

"$RL_PY" -u -m a32_screwdriver_reorient.train_reorient_ppo \
  --mode smoke \
  --device cuda \
  --stage-mode "$STAGE_MODE" \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --n-envs 4 \
  --n-steps 64 \
  --episode-seconds 10.0
