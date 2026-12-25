#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --job-name=a32-ph2-v12-train
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-train-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-train-%j.err

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
HAND_SIDE="${HAND_SIDE:-left}"
OBS_MODALITY="${OBS_MODALITY:-no_tactile}"
RUN_TAG="${RUN_TAG:-v12_2x2_${HAND_SIDE}_${OBS_MODALITY}}"
OUT_BASE="${OUT_BASE:-${DATA_ROOT}/platform-migration/a32-ph2-v12-2x2}"

export PYTHONPATH="${REPO_ROOT}"
export DATA_ROOT="${DATA_ROOT}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

SCENE_DIR="${OUT_BASE}/scene_${HAND_SIDE}"
if [ ! -f "${SCENE_DIR}/scene_meta.json" ]; then
  "${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python" -c \
    "from pathlib import Path; from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene; build_and_save_v12_scene(Path('${SCENE_DIR}'), hand_side='${HAND_SIDE}')"
fi

"${DATA_ROOT}/envs/rl/bin/python" -u -m a32_ph2_screwdriver.train_ph2_ppo \
  --mode train \
  --hand-side "${HAND_SIDE}" \
  --obs-modality "${OBS_MODALITY}" \
  --scene-meta "${SCENE_DIR}/scene_meta.json" \
  --out-dir "${OUT_BASE}/${RUN_TAG}" \
  --dual-bundle-root "${OUT_BASE}/bundles_2x2" \
  --n-envs 20 \
  --episode-seconds 12.0 \
  --total-timesteps 2000000 \
  --n-steps 256 \
  --batch-size 512 \
  --n-epochs 8 \
  --lr-start 3e-4 \
  --lr-end 3e-5 \
  --dr-stages "0.0:0.25,0.20:0.65,0.50:1.00" \
  --device cuda \
  "$@"
