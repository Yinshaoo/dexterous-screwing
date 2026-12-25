#!/bin/bash
#SBATCH --job-name=a32-knob-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:08:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.err
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${DATA_ROOT}/envs/rl/bin/python" -u -m a32_knob_board.train_knob_ppo \
  --mode smoke \
  --scene-meta "${DATA_ROOT}/platform-migration/a32-knob-board/scene/scene_meta.json" \
  --out-dir "${DATA_ROOT}/platform-migration/a32-knob-board/smoke-$SLURM_JOB_ID" \
  --device cuda
