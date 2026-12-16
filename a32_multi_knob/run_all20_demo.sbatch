#!/bin/bash
#SBATCH --job-name=a32-mk-all20
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gres=none
#SBATCH --mem=32G
#SBATCH --time=00:40:00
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
OUT_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/demo-all20-${SLURM_JOB_ID}"

echo "=== 1. Independent 24-angle 360-deg High-Speed 3-Finger Coop Audit ==="
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.train_coop_ppo \
  --mode eval \
  --scene-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/train_scene_meta.json \
  --checkpoint "${CKPT_DIR}" \
  --out-dir "${OUT_DIR}/audit_24angle" \
  --n-eval-workers 8 \
  --goal-turns 12.0 \
  --action-rate 8.5 \
  --device cpu

echo "=== 2. Continuous ALL-20-KNOBS (4x5) Sequential Demo + Bit-Exact Open-Loop Replay ==="
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.run_4knob_demo \
  --demo-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/demo_all20_meta.json \
  --train-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/train_scene_meta.json \
  --checkpoint "${CKPT_DIR}" \
  --out-dir "${OUT_DIR}" \
  --goal-turns 12.0 \
  --action-rate 8.5 \
  --yaws-deg auto \
  --snappy-transit \
  --report-name demo_all20_report.json \
  --trace-name demo_all20_trace.json \
  --device cpu

echo "=== 3. Rendering 1.0x Dual-View 1280x720 @ 25fps ALL-20-KNOBS Video ==="
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.render_demo_video \
  --scene-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/demo_all20_meta.json \
  --trace "${OUT_DIR}/demo_all20_trace.json" \
  --out-dir "${OUT_DIR}/video" \
  --out-name a32-multi-knob-4x5-all20-1x.mp4 \
  --workers 12

echo "=== DONE: ${OUT_DIR} ==="
