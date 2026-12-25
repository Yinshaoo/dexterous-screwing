#!/bin/bash
#SBATCH --job-name=a32-knob-ppo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=38
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.out
#SBATCH --error=/data/shared/yinsh/dexterous-screwing/logs/%x-%j.err
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-knob-board/ppo-speed-${SLURM_JOB_ID}}"
EXTRA_ARGS=("$@")

"${DATA_ROOT}/envs/rl/bin/python" -u -m a32_knob_board.train_knob_ppo \
  --mode train \
  --scene-meta "${DATA_ROOT}/platform-migration/a32-knob-board/scene/scene_meta.json" \
  --out-dir "$OUT_DIR" \
  --n-envs "${N_ENVS:-30}" \
  --total-timesteps "${TOTAL_TIMESTEPS:-12000000}" \
  --n-steps 512 \
  --batch-size 2048 \
  --n-epochs 8 \
  --lr 3e-4 \
  --lr-end 5e-5 \
  --gamma 0.992 \
  --ent-coef 0.004 \
  --episode-seconds 18.0 \
  --goal-turns 12.0 \
  --action-rate "${ACTION_RATE:-6.5}" \
  --eval-every 307200 \
  --ckpt-every 614400 \
  --wall-limit-s 15600 \
  --seed "${SEED:-42}" \
  --device cuda \
  "${EXTRA_ARGS[@]}"
