#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=none
#SBATCH --time=00:15:00
#SBATCH --job-name=a32-ph2-v12-verify
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-verify-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/a32-ph2-v12-verify-%j.err

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"

export PYTHONPATH="${REPO_ROOT}"
export DATA_ROOT="${DATA_ROOT}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

"${DATA_ROOT}/envs/rl/bin/python" -m unittest -v "${REPO_ROOT}/tests/test_ph2_screwdriver_v12.py" "$@"
