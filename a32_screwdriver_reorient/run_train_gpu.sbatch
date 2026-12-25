#!/bin/bash
#SBATCH --job-name=a32-reor-ppo
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-reor-ppo-%j.out

# Compatibility shim: small-MLP PPO with CPU Newton/MuJoCo rollouts MUST NOT allocate a GPU (--gres=none).
# Prefer submitting a32_screwdriver_reorient/run_train_cpu.sbatch directly.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
exec bash "${REPO_ROOT}/a32_screwdriver_reorient/run_train_cpu.sbatch" "$@"
