#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=none
#SBATCH --time=00:15:00
#SBATCH --job-name=a32-ph2-v12-smoke
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-smoke-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-smoke-%j.err

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
OUT_BASE="${OUT_BASE:-${DATA_ROOT}/platform-migration/a32-ph2-v12-2x2-smoke}"

export PYTHONPATH="${REPO_ROOT}"
export DATA_ROOT="${DATA_ROOT}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

mkdir -p "${OUT_BASE}"
for SIDE in left right; do
  flock "${OUT_BASE}/.scene_${SIDE}.lock" bash -c "
    set -euo pipefail
    '${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python' -c \
      \"from pathlib import Path; from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene; build_and_save_v12_scene(Path('${OUT_BASE}/scene_${SIDE}'), hand_side='${SIDE}')\"
  "
  for MOD in no_tactile with_tactile; do
    "${DATA_ROOT}/envs/rl/bin/python" -u -m a32_ph2_screwdriver.train_ph2_ppo \
      --mode smoke \
      --hand-side "${SIDE}" \
      --obs-modality "${MOD}" \
      --scene-meta "${OUT_BASE}/scene_${SIDE}/scene_meta.json" \
      --out-dir "${OUT_BASE}/smoke_${SIDE}_${MOD}" \
      --smoke-bundle-root "${OUT_BASE}/smoke_bundles_2x2" \
      --n-envs 2 \
      --episode-seconds 1.2 \
      --n-steps 24 \
      --device cpu
  done
done
