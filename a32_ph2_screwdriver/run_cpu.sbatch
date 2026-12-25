#!/bin/bash
#SBATCH --job-name=a32-ph2-cpu
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.err
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
test "$(hostname)" = TenseiNode1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${DATA_ROOT}/platform-migration/platform-ae4adf9/src:${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
PYTHON="${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python"
echo "Job=$SLURM_JOB_ID Host=$(hostname) Start=$(date -Iseconds)"
"$PYTHON" "$@"
echo "Job=$SLURM_JOB_ID Done=$(date -Iseconds)"
