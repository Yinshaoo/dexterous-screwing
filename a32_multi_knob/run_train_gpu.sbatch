#!/bin/bash
#SBATCH --job-name=a32-mk-coop
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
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

N_ENVS="${N_ENVS:-34}"
N_EVAL="${N_EVAL:-6}"
TOTAL_STEPS="${TOTAL_STEPS:-6000000}"

"${DATA_ROOT}/envs/rl/bin/python" -u -m a32_multi_knob.train_coop_ppo \
  --mode train \
  --scene-meta "${DATA_ROOT}/platform-migration/a32-multi-knob/scene/train_scene_meta.json" \
  --out-dir "${DATA_ROOT}/platform-migration/a32-multi-knob/ppo-res-coop-${SLURM_JOB_ID}" \
  --n-envs "${N_ENVS}" \
  --n-eval-workers "${N_EVAL}" \
  --total-timesteps "${TOTAL_STEPS}" \
  --n-steps 512 \
  --batch-size 2176 \
  --n-epochs 8 \
  --lr 3e-4 \
  --lr-end 5e-5 \
  --gamma 0.992 \
  --ent-coef 0.004 \
  --episode-seconds 20.0 \
  --goal-turns 12.0 \
  --action-rate 6.0 \
  --eval-every 243712 \
  --ckpt-every 487424 \
  --wall-limit-s 12000 \
  --seed 42 \
  --device cuda
