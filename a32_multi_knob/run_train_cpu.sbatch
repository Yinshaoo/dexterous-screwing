#!/bin/bash
#SBATCH --job-name=a32-ms-ppo
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-ms-ppo-%j.out

# HARD CLUSTER RULE: CPU Newton/MuJoCo rollouts + small (256x256) MLP PPO MUST run CPU-only (--gres=none, --device cpu).
# P0-1 SAFETY: Defaults to a run-local candidate matrix dir; promotion to live matrix requires explicit --promote-to-matrix.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export PYTHONPATH="${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

RL_PY="${DATA_ROOT}/envs/rl/bin/python"
HAND_SIDE="${HAND_SIDE:-left}"
OBS_MODALITY="${OBS_MODALITY:-no_tactile}"
SCENE_META="${SCENE_META:-${DATA_ROOT}/platform-migration/a32-multi-knob-v12/scene_${HAND_SIDE}/train_scene_meta.json}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-multi-knob-v12/ppo-${HAND_SIDE}-${OBS_MODALITY}-${SLURM_JOB_ID}}"
MATRIX_BUNDLE_ROOT="${MATRIX_BUNDLE_ROOT:-${OUT_DIR}/candidate_matrix_2x2_bundle}"
SEED="${SEED:-42}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-1800000}"

"$RL_PY" -u -m a32_multi_knob.train_multi_screw_ppo \
  --mode train \
  --scene-meta "$SCENE_META" \
  --hand-side "$HAND_SIDE" \
  --obs-modality "$OBS_MODALITY" \
  --out-dir "$OUT_DIR" \
  --matrix-bundle-root "$MATRIX_BUNDLE_ROOT" \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps "$TOTAL_TIMESTEPS" \
  --episode-seconds 20.0 \
  --goal-turns 9.0 \
  --save-every-updates 8 \
  --seed "$SEED" \
  --device cpu
