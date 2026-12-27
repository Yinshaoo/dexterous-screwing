"""Pure-NumPy shared constants, gait evaluation, and 197D pure-proprioception observation builder.

Zero Newton/MuJoCo/PyTorch dependencies so training, evaluation, and real-hardware deployment
(`deploy_real_hand.py`) execute the EXACT same observation and action math down to float32 precision.
"""

from __future__ import annotations

import math
import numpy as np


from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    tactile_feature_dim_for_modality,
)


# Control & Residual Tripod Gait constants (50 Hz real-hardware interface)
CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
ACT_DIM = 13               # 12D active finger (Thumb/Index/Middle) smooth residual + 1D gait cadence
RES_SCALE_RAD = 0.28       # bounded residual joint offset (+-0.28 rad) around gentle tripod gait
RES_ALPHA = 0.45           # smooth low-pass residual filter at 50 Hz (hardware-friendly, zero chatter)
BASE_FREQ_HZ = 1.80        # nominal cadence (1.80 Hz -> ~18 RPM at act=0 -> strong positive signal on rollout 1!)
FREQ_SPAN_HZ = 1.60        # cadence modulation span -> [0.60, 3.40] Hz (unlocks 35-70 RPM under <= 4 N!)
MIN_FREQ_HZ = 0.60
MAX_FREQ_HZ = 3.40
BLEND_STEPS = 16           # 0.32 s smooth cosine close-in from wide safe pre-approach q_start onto knob

# Pure-Proprioception Actor Observation layout (ZERO simulator-only / privileged channels!)
#   Current frame (53D):
#     - q12_norm       (12): active 12 joint angles normalized to [-1, 1] using mechanical limits
#     - qd12_scaled    (12): active 12 joint velocities / 6.0 rad/s
#     - q_err12_scaled (12): (q_cmd_prev[:12] - q_meas[:12]) / 0.20 rad  [implicit proprioceptive force cue!]
#     - prev_act13     (13): previous policy action in [-1, 1]
#     - gait_phase4     (4): [sin(2pi*phi), cos(2pi*phi), sin(6pi*phi), freq_hz / 2.5]
#   History stack (4 past frames x 36D = 144D, covering 100 ms total window with current frame):
#     - each past frame stores [q12_norm (12), q_err12_scaled (12), prev_act12 (12)]
HIST_LEN = 4
HIST_FRAME_DIM = 36
CURR_FRAME_DIM = 53
POLICY_OBS_DIM = CURR_FRAME_DIM + HIST_LEN * HIST_FRAME_DIM  # 53 + 144 = 197D

# Training-only Critic privileged extras (concatenated with POLICY_OBS_DIM inside Critic ONLY)
#   knob_kin (9) + finger_forces_3d_and_norm (12) + board_force (1) + pad_rel_knob (9)
#   + tau_shares (3) + dr_params (9) = 43D
PRIV_OBS_DIM = 43
CRITIC_OBS_DIM = POLICY_OBS_DIM + PRIV_OBS_DIM  # 197 + 43 = 240D (no_tactile default)

# Reference simulation full-scale contact force (N) normalizing 6-slot tactile proxy into [0, 1].
# Heavy tactile DR (gain 0.5-2.0x) covers effective full-scale [3.0, 12.0] N across episodes.
TACTILE_SIM_FORCE_FULL_SCALE_N = 6.0


def obs_dims_for_modality(obs_modality: str = MODALITY_NO_TACTILE) -> tuple[int, int]:
    """Return `(policy_obs_dim, critic_obs_dim)` for `no_tactile` (197, 240) or `with_tactile` (233, 276)."""
    t_dim = tactile_feature_dim_for_modality(obs_modality)
    policy_dim = POLICY_OBS_DIM + t_dim
    return policy_dim, policy_dim + PRIV_OBS_DIM


def eval_gait_knots(knots12: np.ndarray, phi: float) -> np.ndarray:
    """Periodic linear interpolation over C-infinity Fourier-smoothed 12D tripod gait knots."""
    n = int(knots12.shape[0])
    x = (float(phi) % 1.0) * n
    i0 = int(math.floor(x)) % n
    i1 = (i0 + 1) % n
    t = x - math.floor(x)
    return (1.0 - t) * knots12[i0] + t * knots12[i1]


def normalize_q12(q12: np.ndarray, lower12: np.ndarray, span12: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * (q12 - lower12) / span12 - 1.0, -2.5, 2.5)


class ProprioceptionHistory:
    """Exact 197D pure-proprioception observation builder shared identically by sim and real hardware."""

    def __init__(self, lower12: np.ndarray, upper12: np.ndarray):
        self.lower12 = np.asarray(lower12, dtype=np.float64).copy()
        self.upper12 = np.asarray(upper12, dtype=np.float64).copy()
        self.span12 = np.maximum(self.upper12 - self.lower12, 1e-6)
        self.hist = np.zeros((HIST_LEN, HIST_FRAME_DIM), dtype=np.float64)

    def reset(self, q12_meas: np.ndarray, q12_cmd: np.ndarray) -> None:
        q_n = normalize_q12(q12_meas, self.lower12, self.span12)
        q_err = np.clip((q12_cmd - q12_meas) / 0.20, -5.0, 5.0)
        frame = np.concatenate([q_n, q_err, np.zeros(12, dtype=np.float64)])
        self.hist[:] = frame[None, :]

    def build(
        self,
        q12_meas: np.ndarray,
        qd12_meas: np.ndarray,
        q12_cmd: np.ndarray,
        prev_act13: np.ndarray,
        phi: float,
        freq_hz: float,
        *,
        push_history: bool = True,
    ) -> np.ndarray:
        q_n = normalize_q12(q12_meas, self.lower12, self.span12)
        qd_s = np.clip(qd12_meas / 6.0, -5.0, 5.0)
        q_err = np.clip((q12_cmd - q12_meas) / 0.20, -5.0, 5.0)
        gait_feat = np.array([
            math.sin(2.0 * math.pi * phi),
            math.cos(2.0 * math.pi * phi),
            math.sin(6.0 * math.pi * phi),
            float(freq_hz) / 2.5,
        ], dtype=np.float64)

        curr = np.concatenate([q_n, qd_s, q_err, prev_act13, gait_feat])
        obs = np.concatenate([curr, self.hist.ravel()])
        if push_history:
            self.hist[1:] = self.hist[:-1]
            self.hist[0] = np.concatenate([q_n, q_err, prev_act13[:12]])
        return np.clip(obs, -20.0, 20.0).astype(np.float32)


def compute_residual_target_20(
    action13: np.ndarray,
    *,
    knots12: np.ndarray,
    q_start20: np.ndarray,
    q_rl_curled8: np.ndarray,
    lower12: np.ndarray,
    upper12: np.ndarray,
    res12_state: np.ndarray,
    phi: float,
    step_idx: int,
    dt: float = CONTROL_DT,
    blend_steps: int = BLEND_STEPS,
    min_freq_hz: float = MIN_FREQ_HZ,
    max_freq_hz: float = MAX_FREQ_HZ,
    residual_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Deterministic action-to-20D-joint-target mapping shared by RL worker and real-hand deploy SDK."""
    act = np.clip(np.asarray(action13, dtype=np.float64), -1.0, 1.0)
    freq_hz = float(np.clip(BASE_FREQ_HZ + FREQ_SPAN_HZ * act[12], float(min_freq_hz), float(max_freq_hz)))
    phi_next = (float(phi) + freq_hz * dt) % 1.0

    res_next = (1.0 - RES_ALPHA) * res12_state + RES_ALPHA * (RES_SCALE_RAD * float(residual_scale) * act[:12])
    q_ref12 = eval_gait_knots(knots12, phi_next)

    # Smooth cosine blend-in from safe wide pre-approach q_start onto the knob over first `blend_steps` ticks
    ramp = 0.5 - 0.5 * math.cos(math.pi * min(1.0, float(step_idx + 1) / max(float(blend_steps), 1.0)))
    q12_des = (1.0 - ramp) * q_start20[:12] + ramp * (q_ref12 + res_next)
    q12_des = np.clip(q12_des, lower12, upper12)

    q20_des = np.empty(20, dtype=np.float64)
    q20_des[:12] = q12_des
    q20_des[12:] = q_rl_curled8
    return q20_des, res_next, phi_next, freq_hz
