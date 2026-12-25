#!/bin/bash
#SBATCH --job-name=a32-swbank-ver
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-swbank-ver-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

SIM_PY="${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-switch-bank/cpu_verify_${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT_DIR"

echo "=== Newton 1.9 / SolverMuJoCo Left + Right 5-Switch Mechanical Bank CPU Verification ==="
"$SIM_PY" -u -m a32_switch_bank.verify_switch_bank \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_DIR" \
  --sides left right
