#!/bin/bash
#SBATCH --job-name=a32-mk-demo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=none
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.err

set -euo pipefail
export PYTHONPATH="/home/yinsh/code/lyn-bolt-nut:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="/data/shared/yinsh/lyn-bolt-nut/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

CKPT_DIR="${1:?Pass checkpoint directory as arg 1}"
OUT_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/demo-${SLURM_JOB_ID}"

echo "=== 1. Independent 24-angle 360-deg 3-Finger Coop Audit ==="
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.train_coop_ppo \
  --mode eval \
  --scene-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/train_scene_meta.json \
  --checkpoint "${CKPT_DIR}" \
  --out-dir "${OUT_DIR}/audit_24angle" \
  --n-eval-workers 6 \
  --goal-turns 12.0 \
  --action-rate 6.0 \
  --device cpu

echo "=== 2. Continuous 4-Knob Sequential Assembly Demo on 4x5 (20-Knob) Birch Board + Open-Loop Replay ==="
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.run_4knob_demo \
  --demo-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/demo_scene_meta.json \
  --train-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/train_scene_meta.json \
  --checkpoint "${CKPT_DIR}" \
  --out-dir "${OUT_DIR}" \
  --goal-turns 12.0 \
  --action-rate 6.0 \
  --yaws-deg "15.0,128.0,245.0,310.0" \
  --device cpu

echo "=== 3. Rendering 1.0x Dual-View 1280x720 @ 25fps Demo Video ==="
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.render_demo_video \
  --scene-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/demo_scene_meta.json \
  --trace "${OUT_DIR}/demo_4knob_trace.json" \
  --out-dir "${OUT_DIR}/video" \
  --workers 6

echo "=== DONE: ${OUT_DIR} ==="
