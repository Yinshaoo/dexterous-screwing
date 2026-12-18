#!/bin/bash
#SBATCH --job-name=a32-s2r-pol
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-s2r-pol-%j.out

set -euo pipefail
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

RL_PY="/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python"
SCENE_META="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/scene/scene_meta.json"
INIT_DIR="${INIT_DIR:-/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/ppo-sim2real-31228}"
OUT_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/ppo-polish-${SLURM_JOB_ID}"

"$RL_PY" -u -m a32_knob_sim2real.train_sim2real_ppo \
  --mode train \
  --polish \
  --init-model "$INIT_DIR/latest_model.zip" \
  --init-vecnorm "$INIT_DIR/latest_vecnorm.pkl" \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps 720000 \
  --episode-seconds 20.0 \
  --goal-turns 9.0 \
  --eval-every-updates 8
