#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --gres=none
#SBATCH --time=00:35:00
#SBATCH --job-name=a32-ph2-res-ppo
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-ph2-res-ppo-%j.out
#SBATCH --error=/data/shared/yinsh/lyn-bolt-nut/logs/a32-ph2-res-ppo-%j.err

set -euo pipefail

export PYTHONPATH="/home/yinsh/code/lyn-bolt-nut"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)  JobID: ${SLURM_JOB_ID:-local}  CPUs: ${SLURM_CPUS_PER_TASK:-24}  Args: $*"
/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python -u \
  /home/yinsh/code/lyn-bolt-nut/a32_ph2_screwdriver/train_residual_ppo.py "$@"
