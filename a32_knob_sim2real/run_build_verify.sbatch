#!/bin/bash
#SBATCH --job-name=a32-s2r-ver
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-s2r-ver-%j.out

set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="/data/shared/yinsh/lyn-bolt-nut/platform-migration/env-ae4adf9-mjcf/bin/python"
SCENE_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/scene"
mkdir -p "$SCENE_DIR" /data/shared/yinsh/lyn-bolt-nut/logs

echo "=== [1/3] Build 100% Fixed-Wrist Sim-to-Real Scene ==="
"$PY" -m a32_knob_sim2real.scene_sim2real --out-dir "$SCENE_DIR"

echo "=== [2/3] Build & Audit Gentle (<=4N) Fixed-Wrist Tripod Gait ==="
"$PY" -m a32_knob_sim2real.build_gentle_gait --scene-meta "$SCENE_DIR/scene_meta.json"

echo "=== [3/3] Full Physical Contract, DR & Open-Loop Verification ==="
"$PY" -m a32_knob_sim2real.verify_sim2real --scene-dir "$SCENE_DIR"
