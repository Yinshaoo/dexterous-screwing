#!/bin/bash
set -euo pipefail

# Submit all 4 V5.5 pure-CPU (--gres=none) residual RL arms.
# Usage:
#   REPO_ROOT=/path/to/dexterous-screwing DATA_ROOT=/path/to/data_root \
#     bash a32_ph2_screwdriver/v5p5_residual_rl/submit_v5p5_all4.sh

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-${DEX_DATA_ROOT:?Set DATA_ROOT or DEX_DATA_ROOT}}"
V5P4B_DIR="${V5P4B_DIR:-${DATA_ROOT}/tmp_dl260002b_v5_egg_grasp/v5p4b_lowfreq_bigstroke}"
V5P5_OUT_ROOT="${V5P5_OUT_ROOT:-${DATA_ROOT}/tmp_dl260002b_v5_egg_grasp/v5p5_residual_rl}"
MID_META="${MID_META:-${V5P4B_DIR}/V5p4b_Mid_BigStroke/scene_meta.json}"
CALM_META="${CALM_META:-${V5P4B_DIR}/V5p4b_Calm_BigStroke/scene_meta.json}"
SBATCH_SCRIPT="${REPO_ROOT}/a32_ph2_screwdriver/v5p5_residual_rl/run_v5p5_arm.sbatch"

mkdir -p "${V5P5_OUT_ROOT}/logs" "${V5P5_OUT_ROOT}/runs"

# Arm A0: V5.4b Mid + pure 20-DoF Delta_q (exact 152D Thor 8790 direct-compatible)
J0=$(sbatch --parsable \
  --job-name=v5p5-a0-mid-dq \
  --output="${V5P5_OUT_ROOT}/logs/%x-%j.out" \
  --error="${V5P5_OUT_ROOT}/logs/%x-%j.err" \
  --export=ALL,REPO_ROOT="${REPO_ROOT}",DATA_ROOT="${DATA_ROOT}",ARM_NAME=v5p5_a0_mid_dq_dr,SCENE_META="${MID_META}",OUT_DIR="${V5P5_OUT_ROOT}/runs/v5p5_a0_mid_dq_dr",N_ENVS=14,TOTAL_TIMESTEPS=3000000,EVAL_EVERY=100000,REWARD_PRESET=standard,SEED=202700,EXTRA_ARGS="--residual-max-rad 0.24 --residual-alpha 0.55" \
  "${SBATCH_SCRIPT}")

# Arm A1: V5.4b Mid + 21-DoF (Delta_q + bounded phase rate [0.75x, 1.35x])
J1=$(sbatch --parsable \
  --job-name=v5p5-a1-mid-dphi \
  --output="${V5P5_OUT_ROOT}/logs/%x-%j.out" \
  --error="${V5P5_OUT_ROOT}/logs/%x-%j.err" \
  --export=ALL,REPO_ROOT="${REPO_ROOT}",DATA_ROOT="${DATA_ROOT}",ARM_NAME=v5p5_a1_mid_dq_dphi_dr,SCENE_META="${MID_META}",OUT_DIR="${V5P5_OUT_ROOT}/runs/v5p5_a1_mid_dq_dphi_dr",N_ENVS=14,TOTAL_TIMESTEPS=3000000,EVAL_EVERY=100000,REWARD_PRESET=standard,SEED=202701,EXTRA_ARGS="--enable-phase-rate --phase-rate-min 0.75 --phase-rate-max 1.35 --residual-max-rad 0.24 --residual-alpha 0.55" \
  "${SBATCH_SCRIPT}")

# Arm A2: V5.4b Mid + 21-DoF Fast (Delta_q + phase rate [0.75x, 1.45x])
J2=$(sbatch --parsable \
  --job-name=v5p5-a2-mid-fast \
  --output="${V5P5_OUT_ROOT}/logs/%x-%j.out" \
  --error="${V5P5_OUT_ROOT}/logs/%x-%j.err" \
  --export=ALL,REPO_ROOT="${REPO_ROOT}",DATA_ROOT="${DATA_ROOT}",ARM_NAME=v5p5_a2_mid_dq_dphi_fast_dr,SCENE_META="${MID_META}",OUT_DIR="${V5P5_OUT_ROOT}/runs/v5p5_a2_mid_dq_dphi_fast_dr",N_ENVS=14,TOTAL_TIMESTEPS=3000000,EVAL_EVERY=100000,REWARD_PRESET=fast,SEED=202702,EXTRA_ARGS="--enable-phase-rate --phase-rate-min 0.75 --phase-rate-max 1.45 --residual-max-rad 0.24 --residual-alpha 0.55" \
  "${SBATCH_SCRIPT}")

# Arm A3: V5.4b Calm + 21-DoF (Delta_q + phase rate [0.75x, 1.40x])
J3=$(sbatch --parsable \
  --job-name=v5p5-a3-calm-dphi \
  --output="${V5P5_OUT_ROOT}/logs/%x-%j.out" \
  --error="${V5P5_OUT_ROOT}/logs/%x-%j.err" \
  --export=ALL,REPO_ROOT="${REPO_ROOT}",DATA_ROOT="${DATA_ROOT}",ARM_NAME=v5p5_a3_calm_dq_dphi_dr,SCENE_META="${CALM_META}",OUT_DIR="${V5P5_OUT_ROOT}/runs/v5p5_a3_calm_dq_dphi_dr",N_ENVS=14,TOTAL_TIMESTEPS=3000000,EVAL_EVERY=100000,REWARD_PRESET=standard,SEED=202703,EXTRA_ARGS="--enable-phase-rate --phase-rate-min 0.75 --phase-rate-max 1.40 --residual-max-rad 0.24 --residual-alpha 0.55" \
  "${SBATCH_SCRIPT}")

echo "SUBMITTED_JOBS: A0=${J0} A1=${J1} A2=${J2} A3=${J3}"
