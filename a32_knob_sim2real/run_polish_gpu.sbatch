#!/bin/bash
# NOTE: a32_knob_sim2real rollouts run on CPU MuJoCo; prefer run_polish_cpu.sbatch (--gres=none, --device cpu).
#SBATCH --job-name=a32-s2r-pol
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-s2r-pol-%j.out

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
OBS_MODALITY="${OBS_MODALITY:-no_tactile}"
case "${OBS_MODALITY}" in
  no_tactile|with_tactile) ;;
  *) echo "ERROR: Invalid OBS_MODALITY='${OBS_MODALITY}' (expected no_tactile or with_tactile)" >&2; exit 1 ;;
esac
SCENE_META="${SCENE_META:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/scene_${HAND_SIDE}/scene_meta.json}"
INIT_DIR="${INIT_DIR:?Set INIT_DIR to Stage-1 checkpoint directory containing final_model.zip/final_vecnorm.pkl (or latest_*)}"
INIT_PREFIX_EXPLICIT="${INIT_PREFIX+1}"
INIT_PREFIX="${INIT_PREFIX:-final}"
if [ -z "${INIT_PREFIX_EXPLICIT}" ] && [ ! -f "${INIT_DIR}/${INIT_PREFIX}_model.zip" ] && [ -f "${INIT_DIR}/latest_model.zip" ]; then
  INIT_PREFIX="latest"
fi
INIT_MODEL="${INIT_DIR}/${INIT_PREFIX}_model.zip"
INIT_VECNORM="${INIT_DIR}/${INIT_PREFIX}_vecnorm.pkl"
if [ ! -f "${INIT_MODEL}" ] || [ ! -f "${INIT_VECNORM}" ]; then
  echo "ERROR: Missing Stage-1 polish seed checkpoint: model=${INIT_MODEL} vecnorm=${INIT_VECNORM}" >&2
  exit 1
fi

if [ "${OBS_MODALITY}" = "with_tactile" ]; then
  OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/ppo-polish-${HAND_SIDE}-with_tactile-${SLURM_JOB_ID:-local}}"
  DUAL_BUNDLE_ROOT="${DUAL_BUNDLE_ROOT:-${OUT_DIR}/dual_deploy_bundle_with_tactile_candidate}"
else
  OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/ppo-polish-${HAND_SIDE}-${SLURM_JOB_ID:-local}}"
  # Default to an isolated per-run candidate bundle so live Stage-1 dual_deploy_bundle is NEVER silently overwritten;
  # promotion into live dual_deploy_bundle happens post-certification (run_cert_render.sbatch) or only when qualified.
  DUAL_BUNDLE_ROOT="${DUAL_BUNDLE_ROOT:-${OUT_DIR}/dual_deploy_bundle_candidate}"
fi
SEED="${SEED:-42}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-720000}"

DEVICE="${DEVICE:-cuda}"
"$RL_PY" -u -m a32_knob_sim2real.train_sim2real_ppo \
  --mode train \
  --device "${DEVICE}" \
  --polish \
  --obs-modality "${OBS_MODALITY}" \
  --init-model "${INIT_MODEL}" \
  --init-vecnorm "${INIT_VECNORM}" \
  --scene-meta "${SCENE_META}" \
  --out-dir "${OUT_DIR}" \
  --dual-bundle-root "${DUAL_BUNDLE_ROOT}" \
  --only-promote-qualified \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --episode-seconds 20.0 \
  --goal-turns 9.0 \
  --eval-every-updates 8 \
  --seed "${SEED}"
