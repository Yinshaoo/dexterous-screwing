#!/bin/bash
#SBATCH --job-name=a32-s2r-ppo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-s2r-ppo-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export PYTHONPATH="${DATA_ROOT}/platform-migration/platform-ae4adf9/src:${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

RL_PY="${DATA_ROOT}/envs/rl/bin/python"
HAND_SIDE="${HAND_SIDE:-left}"
SCENE_META="${SCENE_META:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/scene_${HAND_SIDE}/scene_meta.json}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/ppo-${HAND_SIDE}-${SLURM_JOB_ID}}"
DUAL_BUNDLE_ROOT="${DUAL_BUNDLE_ROOT:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/dual_deploy_bundle}"
SEED="${SEED:-42}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1800000}"

"$RL_PY" -u -m a32_knob_sim2real.train_sim2real_ppo \
  --mode train \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --dual-bundle-root "$DUAL_BUNDLE_ROOT" \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps "$TOTAL_TIMESTEPS" \
  --episode-seconds 20.0 \
  --goal-turns 9.0 \
  --eval-every-updates 8 \
  --seed "$SEED"
