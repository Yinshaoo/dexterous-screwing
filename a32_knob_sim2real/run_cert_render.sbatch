#!/bin/bash
#SBATCH --job-name=a32-s2r-cert
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-s2r-cert-%j.out

set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

SIM_PY="/data/shared/yinsh/lyn-bolt-nut/platform-migration/env-ae4adf9-mjcf/bin/python"
RL_PY="/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python"
SCENE_META="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/scene/scene_meta.json"
RUN_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/ppo-polish-31239"
BEST_BUNDLE="$RUN_DIR/deploy_bundle"
FINAL_BUNDLE="$RUN_DIR/final_deploy_bundle"

echo "=== [1/4] Export Final (Update 176) Pure-NumPy Deploy Bundle ==="
"$RL_PY" -u -c "
import json
from pathlib import Path
import gymnasium as gym, numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from a32_knob_sim2real.asym_ppo import export_deploy_actor
from a32_knob_sim2real.train_sim2real_ppo import write_deploy_config
from a32_knob_sim2real.gait_math import CRITIC_OBS_DIM, ACT_DIM

class _Dummy(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-20, 20, shape=(CRITIC_OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(ACT_DIM,), dtype=np.float32)
    def reset(self, **kw): return np.zeros(CRITIC_OBS_DIM, np.float32), {}
    def step(self, a): return np.zeros(CRITIC_OBS_DIM, np.float32), 0.0, True, False, {}

rdir = Path('$RUN_DIR')
meta = json.loads(Path('$SCENE_META').read_text())
gait = json.loads((Path('$SCENE_META').parent / 'tripod_gait_sim2real.json').read_text())
vn = VecNormalize.load(str(rdir / 'final_vecnorm.pkl'), DummyVecEnv([_Dummy]))
model = PPO.load(str(rdir / 'final_model.zip'), device='cpu')
info = export_deploy_actor(model, vn, Path('$FINAL_BUNDLE'), export_onnx=False)
write_deploy_config(meta, gait, Path('$FINAL_BUNDLE'), goal_turns=9.0)
print('Exported final_deploy_bundle:', json.dumps(info, indent=2))
"

echo "=== [2/4] Independent 84-Episode Pure-NumPy Certification: Update 96 (best_deploy_bundle) ==="
"$SIM_PY" -u -m a32_knob_sim2real.eval_sim2real \
  --scene-meta "$SCENE_META" \
  --bundle-dir "$BEST_BUNDLE" \
  --out-dir "$RUN_DIR/cert_upd96" \
  --goal-turns 9.0 \
  --episode-seconds 20.0

echo "=== [3/4] Independent 84-Episode Pure-NumPy Certification: Update 176 (final_deploy_bundle) ==="
"$SIM_PY" -u -m a32_knob_sim2real.eval_sim2real \
  --scene-meta "$SCENE_META" \
  --bundle-dir "$FINAL_BUNDLE" \
  --out-dir "$RUN_DIR/cert_upd176" \
  --goal-turns 9.0 \
  --episode-seconds 20.0

echo "=== [4/4] Select Undisputed Champion & Render 8-Worker Parallel 1.0x Dual-View HD Video ==="
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="/data/shared/yinsh/lyn-bolt-nut/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

CHAMPION_DIR="$("$SIM_PY" -c "
import json
from pathlib import Path
c96 = json.loads(Path('$RUN_DIR/cert_upd96/sim2real_certification.json').read_text())
c176 = json.loads(Path('$RUN_DIR/cert_upd176/sim2real_certification.json').read_text())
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
s96, s176 = score(c96), score(c176)
print('cert_upd176' if s176 >= s96 else 'cert_upd96')
")"
echo "Selected champion eval dir: $CHAMPION_DIR"
echo "$CHAMPION_DIR" > "$RUN_DIR/champion_choice.txt"

"$RL_PY" -u -m a32_knob_sim2real.render_sim2real_video \
  --scene-meta "$SCENE_META" \
  --eval-dir "$RUN_DIR/$CHAMPION_DIR" \
  --out-mp4 "/data/shared/yinsh/lyn-bolt-nut/platform-migration/latest-videos/00_a32_knob_sim2real_fixed_wrist_4N_1x.mp4" \
  --workers 8 \
  --keyframes-dir "$RUN_DIR/$CHAMPION_DIR/keyframes"
