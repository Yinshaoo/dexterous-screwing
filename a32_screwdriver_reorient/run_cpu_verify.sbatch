#!/bin/bash
#SBATCH --job-name=a32-reorient-ver
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-reorient-ver-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

SIM_PY="${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/platform-migration/a32-screwdriver-reorient/cpu_verify_${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT_DIR"

echo "=== [1/2] Static Feasibility, Geometry & Hygiene Audit ==="
"$SIM_PY" -u -m a32_screwdriver_reorient.audit_feasibility \
  --data-root "$DATA_ROOT" \
  --json-out "${OUT_DIR}/audit_feasibility_report.json"

echo "=== [2/2] Newton 1.9 / SolverMuJoCo Left + Right Scene, Negative-Control, CoM-DR & SDK 2.0.0 Verification ==="
"$SIM_PY" -u -m a32_screwdriver_reorient.verify_reorient \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_DIR" \
  --sides left right
