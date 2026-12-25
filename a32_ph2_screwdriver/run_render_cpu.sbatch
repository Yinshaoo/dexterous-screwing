#!/bin/bash
#SBATCH --job-name=a32-ph2-render
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.err
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
test "$(hostname)" = TenseiNode1
DATA="${DATA_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="$DATA/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_ROOT}"
echo "Job=$SLURM_JOB_ID Host=$(hostname) Start=$(date -Iseconds)"
"$DATA/envs/rl/bin/python" ${REPO_ROOT}/a32_ph2_screwdriver/render_ph2_video.py "$@"
echo "Job=$SLURM_JOB_ID Done=$(date -Iseconds)"
