#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=14
#SBATCH --mem=48G
#SBATCH --gres=none
#SBATCH --time=06:00:00
#SBATCH --job-name=a32-ph2-v12-train-cpu
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-train-cpu-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-train-cpu-%j.err

# Hard cluster rule: small-MLP PPO with CPU MuJoCo rollouts MUST run CPU-only (--gres=none, --device cpu).
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
HAND_SIDE="${HAND_SIDE:-left}"
OBS_MODALITY="${OBS_MODALITY:-no_tactile}"
RUN_TAG="${RUN_TAG:-v12_res_2x2_${HAND_SIDE}_${OBS_MODALITY}}"
OUT_BASE="${OUT_BASE:-${DATA_ROOT}/platform-migration/a32-ph2-v12-residual-2x2}"

export PYTHONPATH="${REPO_ROOT}"
export DATA_ROOT="${DATA_ROOT}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p "${OUT_BASE}"
SCENE_DIR="${OUT_BASE}/scene_${HAND_SIDE}"
flock "${OUT_BASE}/.scene_${HAND_SIDE}.lock" bash -c "
  set -euo pipefail
  if [ ! -f '${SCENE_DIR}/scene_meta.json' ]; then
    '${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python' -c \
      \"from pathlib import Path; from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene; build_and_save_v12_scene(Path('${SCENE_DIR}'), hand_side='${HAND_SIDE}')\"
  fi
  if [ ! -f '${SCENE_DIR}/reference_cycle.npz' ]; then
    '${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python' -u -m a32_ph2_screwdriver.cyclic_gait \
      --scene-meta '${SCENE_DIR}/scene_meta.json' --cycles 10 --verify-seconds 12.0
  fi
"

"${DATA_ROOT}/envs/rl/bin/python" -u -m a32_ph2_screwdriver.train_ph2_ppo \
  --mode train \
  --hand-side "${HAND_SIDE}" \
  --obs-modality "${OBS_MODALITY}" \
  --scene-meta "${SCENE_DIR}/scene_meta.json" \
  --out-dir "${OUT_BASE}/${RUN_TAG}" \
  --dual-bundle-root "${OUT_BASE}/bundles_2x2" \
  --only-promote-qualified \
  --n-envs 12 \
  --episode-seconds 12.0 \
  --total-timesteps 800000 \
  --eval-every 50000 \
  --eval-seeds 4 \
  --n-steps 256 \
  --batch-size 512 \
  --n-epochs 8 \
  --lr-start 2e-4 \
  --lr-end 3e-5 \
  --dr-stages "0.0:0.0,0.15:0.35,0.40:0.70,0.70:1.00" \
  --device cpu \
  "$@"
