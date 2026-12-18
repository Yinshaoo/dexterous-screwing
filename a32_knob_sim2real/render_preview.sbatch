#!/bin/bash
#SBATCH --job-name=a32-s2r-prev
#SBATCH --partition=gpu
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/data/shared/yinsh/lyn-bolt-nut/logs/a32-s2r-prev-%j.out

set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/platform-ae4adf9/src:/home/yinsh/code/lyn-bolt-nut"
export WARP_CACHE_PATH="/data/shared/yinsh/lyn-bolt-nut/platform-migration/warp-cache"
export OMP_NUM_THREADS=1

RL_PY="/data/shared/yinsh/lyn-bolt-nut/envs/rl/bin/python"
SIM_PY="/data/shared/yinsh/lyn-bolt-nut/platform-migration/env-ae4adf9-mjcf/bin/python"
RUN_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/ppo-sim2real-31228"
SCENE_META="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/scene/scene_meta.json"
WORK_DIR="/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-sim2real/preview-${SLURM_JOB_ID}"
OUT_MP4="/data/shared/yinsh/lyn-bolt-nut/platform-migration/latest-videos/00_a32_knob_sim2real_preview_1x.mp4"
mkdir -p "$WORK_DIR/bundle" "$WORK_DIR/eval"

# 1. Safely snapshot latest checkpoint without touching running 31228 and export pure-NumPy Actor
cp "$RUN_DIR/latest_model.zip" "$WORK_DIR/model.zip"
cp "$RUN_DIR/latest_vecnorm.pkl" "$WORK_DIR/vecnorm.pkl"

"$RL_PY" -u -c "
import json
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym, numpy as np
from a32_knob_sim2real.asym_ppo import export_deploy_actor
from a32_knob_sim2real.train_sim2real_ppo import write_deploy_config
from a32_knob_sim2real.gait_math import CRITIC_OBS_DIM, ACT_DIM

class _Dummy(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-20, 20, shape=(CRITIC_OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(ACT_DIM,), dtype=np.float32)
    def reset(self, **kw): return np.zeros(CRITIC_OBS_DIM, np.float32), {}
    def step(self, a): return np.zeros(CRITIC_OBS_DIM, np.float32), 0.0, True, False, {}

wdir = Path('$WORK_DIR')
meta = json.loads(Path('$SCENE_META').read_text())
gait = json.loads((Path('$SCENE_META').parent / 'tripod_gait_sim2real.json').read_text())
vn = VecNormalize.load(str(wdir / 'vecnorm.pkl'), DummyVecEnv([_Dummy]))
model = PPO.load(str(wdir / 'model.zip'), device='cpu')
info = export_deploy_actor(model, vn, wdir / 'bundle', export_onnx=False)
write_deploy_config(meta, gait, wdir / 'bundle', goal_turns=9.0)
print('Exported preview bundle:', json.dumps(info, indent=2))
"

# 2. Roll out 3 crisp clips (Nominal + 2 DR=1.0 perturbed runs) using pure-NumPy Sim2RealKnobController
"$SIM_PY" -u -c "
import json, numpy as np
from pathlib import Path
from a32_knob_sim2real.env_sim2real import A32KnobSim2RealEnv
from a32_knob_sim2real.deploy_real_hand import Sim2RealKnobController
from a32_knob_sim2real.eval_sim2real import run_deploy_episode

wdir = Path('$WORK_DIR')
meta = json.loads(Path('$SCENE_META').read_text())
env = A32KnobSim2RealEnv(meta)
ctrl = Sim2RealKnobController(wdir / 'bundle', startup_ramp_s=0.0)

clips = []
# Clip 0: Nominal fixed-wrist (0 mm offset, 3.0 mNm thread)
s0, t0 = run_deploy_episode(env, ctrl, seed=50000, yaw_deg=15.0, dr_level=0.0, goal_turns=9.0, max_seconds=18.0, record_trace=True)
clips.append(t0)
print('Clip 0 (NOM):', {k: s0[k] for k in ('turns','rpm','pct_le_4N','p50_f_n','p90_f_n','max_f_n','max_board_n','tau_shares')}, flush=True)

# Clip 1 & 2: Two clean diverse DR=1.0 real-world clips (misaligned XY/Z + stiff thread + latency + noise)
for sd in (60002, 60004):
    sc, tc = run_deploy_episode(env, ctrl, seed=sd, yaw_deg=None, dr_level=1.0, goal_turns=9.0, max_seconds=18.0, record_trace=True)
    clips.append(tc)
    print(f'Clip DR(seed={sd}):', {k: sc[k] for k in ('turns','rpm','pct_le_4N','p50_f_n','p90_f_n','max_f_n','max_board_n','tau_shares')}, 'off=', sc['dr_info']['offset_xyz_mm'], 'thread_mNm=', round(sc['dr_info']['thread_friction_nm']*1000,1), flush=True)

edir = wdir / 'eval'
np.savez_compressed(
    edir / 'video_traces.npz',
    n_clips=np.array(len(clips), dtype=np.int32),
    **{f'qpos_{i}': c['qpos'] for i, c in enumerate(clips)},
    **{f'base_pos_{i}': c['base_pos'] for i, c in enumerate(clips)},
    **{f'base_quat_{i}': c['base_quat'] for i, c in enumerate(clips)},
)
(edir / 'video_traces_meta.json').write_text(json.dumps([
    {'summary': c['summary'], 'telemetry': c['telemetry']} for c in clips
], indent=2) + '\n')
"

# 3. Render 1.0x Dual-View 1280x720 @ 25fps MP4 with live per-finger <=4.0N force bars!
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="/data/shared/yinsh/lyn-bolt-nut/envs/osmesa-speed/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

"$RL_PY" -u -m a32_knob_sim2real.render_sim2real_video \
  --scene-meta "$SCENE_META" \
  --eval-dir "$WORK_DIR/eval" \
  --out-mp4 "$OUT_MP4" \
  --keyframes-dir "$WORK_DIR/eval/keyframes"
