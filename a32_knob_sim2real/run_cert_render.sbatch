#!/bin/bash
#SBATCH --job-name=a32-s2r-cert
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/data/shared/yinsh/dexterous-screwing/logs/a32-s2r-cert-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/yinsh/code/dexterous-screwing}"
DATA_ROOT="${DATA_ROOT:-/data/shared/yinsh/dexterous-screwing}"
export DATA_ROOT
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="${DATA_ROOT}/platform-migration/platform-ae4adf9/src:${REPO_ROOT}"
export WARP_CACHE_PATH="${DATA_ROOT}/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

SIM_PY="${DATA_ROOT}/platform-migration/env-ae4adf9-mjcf/bin/python"
RL_PY="${DATA_ROOT}/envs/rl/bin/python"
HAND_SIDE="${HAND_SIDE:-left}"
OBS_MODALITY="${OBS_MODALITY:-no_tactile}"
case "${OBS_MODALITY}" in
  no_tactile|with_tactile) ;;
  *) echo "ERROR: Invalid OBS_MODALITY='${OBS_MODALITY}' (expected no_tactile or with_tactile)" >&2; exit 1 ;;
esac
export OBS_MODALITY
SCENE_META="${SCENE_META:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/scene_${HAND_SIDE}/scene_meta.json}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to trained run directory containing deploy_bundle and final_model.zip}"
if [ "${OBS_MODALITY}" = "with_tactile" ]; then
  DUAL_BUNDLE_ROOT="${DUAL_BUNDLE_ROOT:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/dual_deploy_bundle_with_tactile}"
  OUT_MP4="${OUT_MP4:-${DATA_ROOT}/platform-migration/latest-videos/00_a32_knob_sim2real_v12_${HAND_SIDE}_with_tactile_fixed_wrist_4N_1x.mp4}"
else
  DUAL_BUNDLE_ROOT="${DUAL_BUNDLE_ROOT:-${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/dual_deploy_bundle}"
  OUT_MP4="${OUT_MP4:-${DATA_ROOT}/platform-migration/latest-videos/00_a32_knob_sim2real_v12_${HAND_SIDE}_fixed_wrist_4N_1x.mp4}"
fi
BEST_BUNDLE="${RUN_DIR}/deploy_bundle"
FINAL_BUNDLE="${RUN_DIR}/final_deploy_bundle"

echo "=== [1/4] Export Final Pure-NumPy Deploy Bundle (${HAND_SIDE}, ${OBS_MODALITY}) ==="
"$RL_PY" -u -c "
import json, os
from pathlib import Path
import gymnasium as gym, numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from a32_knob_sim2real.asym_ppo import export_deploy_actor
from a32_knob_sim2real.train_sim2real_ppo import write_deploy_config
from a32_knob_sim2real.gait_math import ACT_DIM, obs_dims_for_modality

obs_mod = os.environ['OBS_MODALITY']
_, critic_dim = obs_dims_for_modality(obs_mod)

class _Dummy(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-20, 20, shape=(critic_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(ACT_DIM,), dtype=np.float32)
    def reset(self, **kw): return np.zeros(critic_dim, np.float32), {}
    def step(self, a): return np.zeros(critic_dim, np.float32), 0.0, True, False, {}

rdir = Path('${RUN_DIR}')
meta = json.loads(Path('${SCENE_META}').read_text())
gait = json.loads((Path('${SCENE_META}').parent / 'tripod_gait_sim2real.json').read_text())
vn = VecNormalize.load(str(rdir / 'final_vecnorm.pkl'), DummyVecEnv([_Dummy]))
model = PPO.load(str(rdir / 'final_model.zip'), device='cpu')
info = export_deploy_actor(model, vn, Path('${FINAL_BUNDLE}'), export_onnx=False, obs_modality=obs_mod)
write_deploy_config(meta, gait, Path('${FINAL_BUNDLE}'), goal_turns=9.0, obs_modality=obs_mod)
print('Exported final_deploy_bundle:', json.dumps(info, indent=2))
"

echo "=== [2/4] Independent 84-Episode Pure-NumPy Certification: best_deploy_bundle (${HAND_SIDE}, ${OBS_MODALITY}) ==="
"$SIM_PY" -u -m a32_knob_sim2real.eval_sim2real \
  --scene-meta "${SCENE_META}" \
  --bundle-dir "${BEST_BUNDLE}" \
  --hand-side "${HAND_SIDE}" \
  --obs-modality "${OBS_MODALITY}" \
  --out-dir "${RUN_DIR}/cert_best" \
  --goal-turns 9.0 \
  --episode-seconds 20.0

echo "=== [3/4] Independent 84-Episode Pure-NumPy Certification: final_deploy_bundle (${HAND_SIDE}, ${OBS_MODALITY}) ==="
"$SIM_PY" -u -m a32_knob_sim2real.eval_sim2real \
  --scene-meta "${SCENE_META}" \
  --bundle-dir "${FINAL_BUNDLE}" \
  --hand-side "${HAND_SIDE}" \
  --obs-modality "${OBS_MODALITY}" \
  --out-dir "${RUN_DIR}/cert_final" \
  --goal-turns 9.0 \
  --episode-seconds 20.0

echo "=== [4/4] Select Champion, Register Dual-Hand Bundle & Render 8-Worker 1.0x Dual-View HD Video ==="
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="${DATA_ROOT}/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

CHAMPION_DIR="$("$SIM_PY" -c "
import json
from pathlib import Path
cb = json.loads(Path('${RUN_DIR}/cert_best/sim2real_certification.json').read_text())
cf = json.loads(Path('${RUN_DIR}/cert_final/sim2real_certification.json').read_text())
def score(c):
    n, d1, d13 = c['nominal_24'], c['dr1_36'], c['dr13_24']
    return (
        3.0 * d1['pass_rate_pct'] + 1.5 * d13['pass_rate_pct'] + 1.0 * n['pass_rate_pct']
        + 2.5 * d1['mean_pct_le_4N'] + 2.0 * n['mean_pct_le_4N']
        + 1.5 * d1['mean_sub_pct_le_4N']
        - 35.0 * max(0.0, d1['mean_p90_f_n'] - 3.8)
        - 25.0 * max(0.0, n['max_board_n'] - 0.05)
        - 1.5 * max(0.0, d1['max_board_n'] - 0.5)
    )
print('cert_final' if score(cf) >= score(cb) else 'cert_best')
")"
echo "Selected champion eval dir: ${CHAMPION_DIR}"
echo "${CHAMPION_DIR}" > "${RUN_DIR}/champion_choice.txt"

CHAMPION_BUNDLE="${BEST_BUNDLE}"
if [ "${CHAMPION_DIR}" = "cert_final" ]; then
  CHAMPION_BUNDLE="${FINAL_BUNDLE}"
fi

"$RL_PY" -u -c "
import json, os
from pathlib import Path
from a32_knob_sim2real.sdk_v2 import update_dual_hand_bundle
meta = json.loads(Path('${SCENE_META}').read_text())
update_dual_hand_bundle(
    '${DUAL_BUNDLE_ROOT}',
    side='${HAND_SIDE}',
    bundle_dir='${CHAMPION_BUNDLE}',
    hand_model=str(meta.get('hand_model', 'A3.2_v1.2')),
    screw_direction=str(meta.get('screw_direction', 'cw_tighten')),
    obs_modality=os.environ['OBS_MODALITY'],
    source_run='${RUN_DIR}',
)
print('Updated dual-hand bundle (${HAND_SIDE}, ' + os.environ['OBS_MODALITY'] + ') at ${DUAL_BUNDLE_ROOT}')
"

"$RL_PY" -u -m a32_knob_sim2real.render_sim2real_video \
  --scene-meta "${SCENE_META}" \
  --eval-dir "${RUN_DIR}/${CHAMPION_DIR}" \
  --out-mp4 "${OUT_MP4}" \
  --workers 8 \
  --keyframes-dir "${RUN_DIR}/${CHAMPION_DIR}/keyframes"
