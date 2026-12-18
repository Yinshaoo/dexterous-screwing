#!/bin/bash
#SBATCH --job-name=a32-s2r-cert
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-s2r-cert-%j.out

set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

SIM_PY="/data/shared/yinsh/lyn-bolt-nut/platform-migration/env-ae4adf9-mjcf/bin/python"
RL_PY="/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python"
SCENE_META="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/scene/scene_meta.json"
BUNDLE_DIR="${BUNDLE_DIR:?Set BUNDLE_DIR to deploy_bundle path}"
EVAL_DIR="${EVAL_DIR:?Set EVAL_DIR}"
OUT_MP4="${OUT_MP4:-/data/shared/yinsh/lyn-bolt-nut/platform-migration/latest-videos/00_a32_knob_sim2real_fixed_wrist_4N_1x.mp4}"

echo "=== [1/2] Independent Pure-NumPy Sim-to-Real Hardware Certification ==="
"$SIM_PY" -u -m a32_knob_sim2real.eval_sim2real \
  --scene-meta "$SCENE_META" \
  --bundle-dir "$BUNDLE_DIR" \
  --out-dir "$EVAL_DIR" \
  --goal-turns "${GOAL_TURNS:-8.0}" \
  --episode-seconds 20.0

echo "=== [2/2] Render 1.0x Dual-View Live <=4N Force-Telemetry Video ==="
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="/data/shared/yinsh/lyn-bolt-nut/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

"$RL_PY" -u -m a32_knob_sim2real.render_sim2real_video \
  --scene-meta "$SCENE_META" \
  --eval-dir "$EVAL_DIR" \
  --out-mp4 "$OUT_MP4" \
  --keyframes-dir "$EVAL_DIR/keyframes"
