#!/bin/bash
#SBATCH --job-name=a32-mk-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=00:12:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.err

set -euo pipefail
export PYTHONPATH="/home/yinsh/code/lyn-bolt-nut:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | GPU: ${CUDA_VISIBLE_DEVICES} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u -m a32_multi_knob.train_coop_ppo \
  --mode smoke \
  --scene-meta /data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/scene/train_scene_meta.json \
  --out-dir "/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-multi-knob/smoke-${SLURM_JOB_ID}" \
  --action-rate 8.5 \
  --device cuda
