#!/bin/bash
#SBATCH --job-name=a32-ph2-cpu
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/lyn-bolt-nut/logs/%x-%j.err
set -euo pipefail
test "$(hostname)" = TenseiNode1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
PYTHON="/data/shared/yinsh/lyn-bolt-nut/platform-migration/env-ae4adf9-mjcf/bin/python"
echo "Job=$SLURM_JOB_ID Host=$(hostname) Start=$(date -Iseconds)"
"$PYTHON" "$@"
echo "Job=$SLURM_JOB_ID Done=$(date -Iseconds)"
