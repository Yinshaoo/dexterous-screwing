#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=none
#SBATCH --time=06:00:00
#SBATCH --job-name=v5p5-rl-cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Strictly 0-GPU Pure-CPU Slurm template for V5.5 Residual RL (small MLP + CPU MuJoCo rollouts).
# Configure REPO_ROOT, DATA_ROOT, RL_PY, SIM_PY, ARM_NAME, SCENE_META, and OUT_DIR via environment.

set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-${DEX_DATA_ROOT:?Set DATA_ROOT or DEX_DATA_ROOT}}"
RL_PY="${RL_PY:-${DATA_ROOT}/envs/rl/bin/python}"
export DEX_SIM_PYTHON="${SIM_PY:-${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

mkdir -p logs "${OUT_DIR:?Set OUT_DIR}"

echo "[SLURM] job_id=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-16} arm=${ARM_NAME:?Set ARM_NAME} CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'"

"${RL_PY}" -u -m a32_ph2_screwdriver.v5p5_residual_rl.train_v5p5_ppo \
  --arm-name "${ARM_NAME}" \
  --scene-meta "${SCENE_META:?Set SCENE_META}" \
  --out-dir "${OUT_DIR}" \
  --worker-python "${DEX_SIM_PYTHON}" \
  --n-envs "${N_ENVS:-14}" \
  --episode-seconds "${EPISODE_SECONDS:-10.0}" \
  --eval-seconds "${EVAL_SECONDS:-8.0}" \
  --total-timesteps "${TOTAL_TIMESTEPS:-3000000}" \
  --eval-every "${EVAL_EVERY:-100000}" \
  --n-steps "${N_STEPS:-256}" \
  --batch-size "${BATCH_SIZE:-512}" \
  --n-epochs "${N_EPOCHS:-6}" \
  --lr-start "${LR_START:-1.5e-4}" \
  --lr-end "${LR_END:-2.0e-5}" \
  --ent-coef "${ENT_COEF:-0.0005}" \
  --clip-range "${CLIP_RANGE:-0.15}" \
  --target-kl "${TARGET_KL:-0.025}" \
  --init-log-std "${INIT_LOG_STD:--2.2}" \
  --dr-stages "${DR_STAGES:-0.0:0.0,0.06:0.25,0.18:0.60,0.35:1.00}" \
  --reward-preset "${REWARD_PRESET:-standard}" \
  --seed "${SEED:-202700}" \
  --torch-threads 2 \
  ${EXTRA_ARGS:-}
