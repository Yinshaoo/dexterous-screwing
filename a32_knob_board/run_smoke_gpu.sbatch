#!/bin/bash
#SBATCH --job-name=a32-knob-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:08:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.err
set -euo pipefail
cd /home/yinsh/code/lyn-bolt-nut
export PYTHONPATH="/home/yinsh/code/lyn-bolt-nut"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_knob_board.train_knob_ppo \
  --mode smoke \
  --scene-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/scene/scene_meta.json \
  --out-dir /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/smoke-$SLURM_JOB_ID \
  --device cuda
