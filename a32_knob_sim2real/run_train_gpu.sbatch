#!/bin/bash
#SBATCH --job-name=a32-s2r-ppo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-s2r-ppo-%j.out

set -euo pipefail
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

RL_PY="/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python"
SCENE_META="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/scene/scene_meta.json"
OUT_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/ppo-sim2real-${SLURM_JOB_ID}"

"$RL_PY" -u -m a32_knob_sim2real.train_sim2real_ppo \
  --mode train \
  --scene-meta "$SCENE_META" \
  --out-dir "$OUT_DIR" \
  --n-envs 16 \
  --n-steps 256 \
  --total-timesteps 1600000 \
  --episode-seconds 20.0 \
  --goal-turns "${GOAL_TURNS:-9.0}" \
  --eval-every-updates 10
