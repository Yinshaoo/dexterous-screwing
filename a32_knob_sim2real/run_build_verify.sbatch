#!/bin/bash
#SBATCH --job-name=a32-s2r-bld
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-s2r-bld-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="${DATA_ROOT}/platform-migration/platform-ae4adf9/src:${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

SIM_PY="${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python"
HAND_MODEL="${HAND_MODEL:-A3.2_v1.2}"
HAND_SIDE="${HAND_SIDE:-left}"
SCENE_DIR="${SCENE_DIR:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/scene_${HAND_SIDE}}"
mkdir -p "$SCENE_DIR"

echo "=== [1/3] Build Fixed-Wrist Sim2Real Scene (${HAND_MODEL}, side=${HAND_SIDE}) ==="
"$SIM_PY" -u -m a32_knob_sim2real.scene_sim2real \
  --out-dir "$SCENE_DIR" \
  --hand-model "$HAND_MODEL" \
  --hand-side "$HAND_SIDE"

echo "=== [2/3] Build Gentle (<=4N) Staggered 3-Finger Tripod Gait (CW Tighten) ==="
"$SIM_PY" -u -m a32_knob_sim2real.build_gentle_gait --scene-meta "$SCENE_DIR/scene_meta.json"

echo "=== [3/3] Full Physical Contract, Negative Control, DR & Open-Loop Verification ==="
"$SIM_PY" -u -m a32_knob_sim2real.verify_sim2real --scene-dir "$SCENE_DIR"
