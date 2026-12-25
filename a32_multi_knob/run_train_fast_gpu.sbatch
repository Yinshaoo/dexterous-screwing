#!/bin/bash
#SBATCH --job-name=a32-mk-fast
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.err

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | GPU: ${CUDA_VISIBLE_DEVICES} | CPUs: ${SLURM_CPUS_PER_TASK} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

INIT_FROM="${1:-${DATA_ROOT}/platform-migration/a32-multi-knob/ppo-res-coop-30949}"

"${DATA_ROOT}/envs/rl/bin/python" -u -m a32_multi_knob.train_coop_ppo \
  --mode train \
  --scene-meta "${DATA_ROOT}/platform-migration/a32-multi-knob/scene/train_scene_meta.json" \
  --out-dir "${DATA_ROOT}/platform-migration/a32-multi-knob/ppo-fast-${SLURM_JOB_ID}" \
  --init-from "${INIT_FROM}" \
  --n-envs 34 \
  --n-eval-workers 6 \
  --total-timesteps 5000000 \
  --n-steps 512 \
  --batch-size 2176 \
  --n-epochs 8 \
  --lr 2.2e-4 \
  --lr-end 3e-5 \
  --gamma 0.992 \
  --ent-coef 0.004 \
  --episode-seconds 15.0 \
  --goal-turns 12.0 \
  --action-rate 8.5 \
  --eval-every 243712 \
  --ckpt-every 487424 \
  --wall-limit-s 9600 \
  --seed 108 \
  --device cuda
