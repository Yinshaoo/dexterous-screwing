#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --gres=none
#SBATCH --time=00:10:00
#SBATCH --job-name=a32-res-render
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-res-render-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/a32-res-render-%j.err

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
test "$(hostname)" = TenseiNode1

DATA="${DATA_ROOT}"
EVAL_DIR="${1:-$DATA/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/final_eval}"
TITLE="${2:-A3.2 + PH2 Robust Residual PPO (v3)  |  DR=1.0 (13 Lateral Pushes + Offset)  |  1.0x Real Time}"

export PYTHONPATH="${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="$DATA/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

RL_PY="$DATA/envs/rl/bin/python"

echo "=== 1. Render 1.0x Side-by-Side Comparison Video (${EVAL_DIR}) ==="
${RL_PY} -u "${REPO_ROOT}/a32_ph2_screwdriver/render_comparison_video.py" \
  --base-dir "${EVAL_DIR}/comp_base" \
  --rl-dir "${EVAL_DIR}/comp_rl" \
  --output "${EVAL_DIR}/video_comparison" \
  --fps 25 \
  --workers 6

echo "=== 2. Render 1.0x 50s Continuous Multi-Turn DR Endurance Video (${EVAL_DIR}) ==="
${RL_PY} -u "${REPO_ROOT}/a32_ph2_screwdriver/render_ph2_video.py" \
  "${EVAL_DIR}/endurance_rl" \
  --output "${EVAL_DIR}/video_endurance" \
  --fps 25 \
  --workers 6 \
  --title "${TITLE}" \
  --filename "a32-ph2-residual-endurance-1x.mp4"

echo "=== ALL 1.0x RENDERS COMPLETE ==="
