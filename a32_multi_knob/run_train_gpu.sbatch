#!/bin/bash
#SBATCH --job-name=a32-ms-ppo
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-ms-ppo-%j.out

# Compatibility wrapper: enforces cluster CPU-only rule (--gres=none, --device cpu) for CPU Newton/MuJoCo + small MLP PPO.
# Prefer submitting a32_multi_knob/run_train_cpu.sbatch directly.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
exec bash "${REPO_ROOT}/a32_multi_knob/run_train_cpu.sbatch"
