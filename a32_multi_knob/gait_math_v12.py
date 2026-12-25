"""Pure-NumPy shared contracts, 2x2 observation builders, stall detector, and arm-wrist indexing interface.

Zero Newton/MuJoCo/PyTorch dependencies so training (`rl_worker_v12.py`), verification, and standalone
real-hardware deployment (`deploy_real_multi_screw.py`) execute identical math down to float32 precision.

2x2 Matrix Observation Contract:
  - `hand_side`    in `{"left", "right"}` (separate policies, NEVER mirrored for CW screwing!)
  - `obs_modality` in `{"no_tactile", "with_tactile"}`:
      * `no_tactile`   -> `POLICY_OBS_DIM = 197` (100% pure proprioception: 53D current + 4x36D history)
      * `with_tactile` -> `POLICY_OBS_DIM = 233` (197D proprioception + 12D current kFunTouchData(0x04)
                           `[touch_norm6, touch_valid6]` + 4x6D=24D tactile history)
  - Training-only Critic privileged extras: `PRIV_OBS_DIM = 48` (strictly sliced out of Actor!).
      * `no_tactile`   Critic = `245D`
      * `with_tactile` Critic = `281D`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from a32_multi_knob.tactile_proxy_v2 import (
    TACTILE_FEATURE_DIM,
    TACTILE_NUM_SLOTS,
    TACTILE_PROTOCOL_NAME,
    sanitize_touch_frame_6,
)


VALID_OBS_MODALITIES: tuple[str, ...] = ("no_tactile", "with_tactile")
VALID_HAND_SIDES: tuple[str, ...] = ("left", "right")

# 50 Hz real-hardware control & residual tripod gait constants
CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
ACT_DIM = 13               # 12D active tripod finger residual + 1D cadence modulation
RES_SCALE_RAD = 0.28       # bounded residual offset (+-0.28 rad) around gentle CW tripod gait
RES_ALPHA = 0.45           # smooth 50 Hz low-pass residual filter
BASE_FREQ_HZ = 1.80        # nominal CW tripod cadence
FREQ_SPAN_HZ = 1.50        # cadence modulation span -> [0.60, 3.30] Hz
MIN_FREQ_HZ = 0.60
MAX_FREQ_HZ = 3.30
BLEND_STEPS = 16           # 0.32 s cosine blend-in from wide safe pre-approach q_start

# Pure-proprioception 197D base layout (identical to a32_knob_sim2real)
HIST_LEN = 4
HIST_FRAME_DIM = 36        # [q12_norm (12), q_err12_scaled (12), prev_act12 (12)]
CURR_FRAME_DIM = 53        # [q12_norm (12), qd12_scaled (12), q_err12_scaled (12), prev_act13 (13), gait_phase4 (4)]
PROPRIO_OBS_DIM = CURR_FRAME_DIM + HIST_LEN * HIST_FRAME_DIM  # 197D

# Tactile-augmented extra dims (strictly SDK 2.0.0 kFunTouchData 0x04)
TACTILE_HIST_DIM = HIST_LEN * TACTILE_NUM_SLOTS               # 24D
TACTILE_EXTRA_OBS_DIM = TACTILE_FEATURE_DIM + TACTILE_HIST_DIM  # 12 + 24 = 36D

# Training-only Critic privileged extras (NEVER exposed to Actor!)
#   knob_kin(9) + finger_force_3d_norm(12) + board_force(1) + neighbor_force(1)
#   + pad_rel_knob(9) + tau_shares(3) + dr_params(13) = 48D
PRIV_OBS_DIM = 48

# Exact 4x5 birch board screw grid coordinates (meters)
GRID_COLS_X_M: tuple[float, ...] = (-0.084, -0.028, 0.028, 0.084)         # dx = 56 mm
GRID_ROWS_Y_M: tuple[float, ...] = (-0.124, -0.062, 0.000, 0.062, 0.124)  # dy = 62 mm

# Default 4-screw 2x2 center sequence & full 20-screw serpentine sequence
DEFAULT_4_SCREW_CELLS: tuple[tuple[int, int], ...] = (
    (2, 3),
    (1, 3),
    (2, 2),
    (1, 2),
)
ALL_20_SCREW_CELLS: tuple[tuple[int, int], ...] = (
    (3, 4), (2, 4), (1, 4), (0, 4),
    (0, 3), (1, 3), (2, 3), (3, 3),
    (3, 2), (2, 2), (1, 2), (0, 2),
    (0, 1), (1, 1), (2, 1), (3, 1),
    (3, 0), (2, 0), (1, 0), (0, 0),
)


def policy_obs_dim_for_modality(obs_modality: str) -> int:
    if obs_modality == "no_tactile":
        return PROPRIO_OBS_DIM
    if obs_modality == "with_tactile":
        return PROPRIO_OBS_DIM + TACTILE_EXTRA_OBS_DIM
    raise ValueError(f"Unsupported obs_modality={obs_modality!r}; expected one of {VALID_OBS_MODALITIES}")


def critic_obs_dim_for_modality(obs_modality: str) -> int:
    return policy_obs_dim_for_modality(obs_modality) + PRIV_OBS_DIM


def eval_gait_knots(knots12: np.ndarray, phi: float) -> np.ndarray:
    """Periodic linear interpolation over C-infinity Fourier-smoothed 12D CW tripod gait knots."""
    n = int(knots12.shape[0])
    x = (float(phi) % 1.0) * n
    i0 = int(math.floor(x)) % n
    i1 = (i0 + 1) % n
    t = x - math.floor(x)
    return (1.0 - t) * knots12[i0] + t * knots12[i1]


def normalize_q12(q12: np.ndarray, lower12: np.ndarray, span12: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * (q12 - lower12) / span12 - 1.0, -2.5, 2.5)


class MultiScrewObsHistory:
    """Modality-aware Actor observation builder (`no_tactile`: 197D, `with_tactile`: 233D).

    Zero privileged simulator variables enter this builder.
    """

    def __init__(
        self,
        lower12: np.ndarray,
        upper12: np.ndarray,
        *,
        obs_modality: str = "no_tactile",
    ):
        if obs_modality not in VALID_OBS_MODALITIES:
            raise ValueError(f"Invalid obs_modality={obs_modality!r}")
        self.obs_modality = obs_modality
        self.policy_obs_dim = policy_obs_dim_for_modality(obs_modality)
        self.lower12 = np.asarray(lower12, dtype=np.float64).copy()
        self.upper12 = np.asarray(upper12, dtype=np.float64).copy()
        self.span12 = np.maximum(self.upper12 - self.lower12, 1e-6)
        self.hist = np.zeros((HIST_LEN, HIST_FRAME_DIM), dtype=np.float64)
        self.tactile_hist = np.zeros((HIST_LEN, TACTILE_NUM_SLOTS), dtype=np.float64)

    def reset(
        self,
        q12_meas: np.ndarray,
        q12_cmd: np.ndarray,
        touch_norm_6: np.ndarray | None = None,
    ) -> None:
        q_n = normalize_q12(q12_meas, self.lower12, self.span12)
        q_err = np.clip((q12_cmd - q12_meas) / 0.20, -5.0, 5.0)
        frame = np.concatenate([q_n, q_err, np.zeros(12, dtype=np.float64)])
        self.hist[:] = frame[None, :]
        if touch_norm_6 is None:
            self.tactile_hist.fill(0.0)
        else:
            tn = np.asarray(touch_norm_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
            tn = np.where(np.isfinite(tn), np.clip(tn, 0.0, 2.0), 0.0)
            self.tactile_hist[:] = tn[None, :]

    def build(
        self,
        q12_meas: np.ndarray,
        qd12_meas: np.ndarray,
        q12_cmd: np.ndarray,
        prev_act13: np.ndarray,
        phi: float,
        freq_hz: float,
        *,
        touch_norm_6: np.ndarray | None = None,
        touch_valid_6: np.ndarray | None = None,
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
        prop = np.concatenate([curr, self.hist.ravel()])
        if push_history:
            self.hist[1:] = self.hist[:-1]
            self.hist[0] = np.concatenate([q_n, q_err, prev_act13[:12]])

        if self.obs_modality == "no_tactile":
            assert prop.shape == (PROPRIO_OBS_DIM,)
            return np.clip(prop, -20.0, 20.0).astype(np.float32)

        # `with_tactile`: strictly sanitized 6-slot kFunTouchData (0x04) + valid mask + 4-step history
        if touch_norm_6 is None:
            t_norm = np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)
            t_valid = np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)
        else:
            tn_arr = np.asarray(touch_norm_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
            fin = np.isfinite(tn_arr)
            t_norm = np.where(fin, np.clip(tn_arr, 0.0, 2.0), 0.0)
            if touch_valid_6 is None:
                t_valid = fin.astype(np.float64)
            else:
                tv_arr = np.asarray(touch_valid_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
                t_valid = np.where(fin & np.isfinite(tv_arr), np.clip(tv_arr, 0.0, 1.0), 0.0)
                t_norm = np.where(t_valid > 0.5, t_norm, 0.0)

        out = np.concatenate([prop, t_norm, t_valid, self.tactile_hist.ravel()])
        if push_history:
            self.tactile_hist[1:] = self.tactile_hist[:-1]
            self.tactile_hist[0] = t_norm
        assert out.shape == (self.policy_obs_dim,)
        return np.clip(out, -20.0, 20.0).astype(np.float32)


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
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Deterministic 13D residual action -> 20D joint target mapping shared by training & real deployment."""
    act = np.clip(np.asarray(action13, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    freq_hz = float(np.clip(BASE_FREQ_HZ + FREQ_SPAN_HZ * act[12], MIN_FREQ_HZ, MAX_FREQ_HZ))
    phi_next = (float(phi) + freq_hz * dt) % 1.0

    res_next = (1.0 - RES_ALPHA) * res12_state + RES_ALPHA * (RES_SCALE_RAD * act[:12])
    q_ref12 = eval_gait_knots(knots12, phi_next)

    ramp = 0.5 - 0.5 * math.cos(math.pi * min(1.0, float(step_idx + 1) / max(float(blend_steps), 1.0)))
    q12_des = (1.0 - ramp) * q_start20[:12] + ramp * (q_ref12 + res_next)
    q12_des = np.clip(q12_des, lower12, upper12)

    q20_des = np.empty(20, dtype=np.float64)
    q20_des[:12] = q12_des
    q20_des[12:] = q_rl_curled8
    return q20_des, res_next, phi_next, freq_hz


def compute_sync_cw_torque_probe_20(
    knots12: np.ndarray,
    q_rl_curled8: np.ndarray,
    s_frac: float,
    *,
    phase_offsets: tuple[float, float, float] = (0.0, 1.0 / 3.0, 2.0 / 3.0),
) -> np.ndarray:
    """3-finger synchronous CW torque-verification probe (<= 2.6 N) for pure-proprioception bottom-out detection.

    Places Thumb, Index, and Middle simultaneously in their inward CW stance window (`u_local in [0.15, 0.55]`):
      - Free / sticky screw (<= 15 mNm): knob yields CW -> 12-joint hold RMS error settles <= 0.0155 rad.
      - Bottomed-out / jammed screw: knob resists rotation -> hold RMS error stays >= 0.020..0.035 rad!
    Uses strictly proprioception (ZERO `screw_z` oracle!).
    """
    u_local = 0.16 + 0.30 * float(np.clip(s_frac, 0.0, 1.0))
    q12 = np.empty(12, dtype=np.float64)
    for fi in range(3):
        phi_f = (u_local - float(phase_offsets[fi])) % 1.0
        q12[4 * fi : 4 * (fi + 1)] = eval_gait_knots(knots12, phi_f)[4 * fi : 4 * (fi + 1)]
    q20 = np.empty(20, dtype=np.float64)
    q20[:12] = q12
    q20[12:] = q_rl_curled8
    return q20


# ==============================================================================
# Real-Robot Pure-Proprioception Stall / Bottom-Out Detector (ZERO screw_z oracle!)
# ==============================================================================


class ProprioceptiveStallDetector:
    """Detects screw bottom-out / torque-stall using ONLY real-robot sensors (ZERO sim `screw_z` oracle!).

    Trigger logic:
      - Primary signal (always active in both `no_tactile` & `with_tactile`):
          * EMA of 12-joint active finger tracking deflection `err_rms = sqrt(mean((q_cmd - q_meas)^2))`
            exceeds `err_thresh_rad` AND measured joint velocity RMS `qd_rms` is quiescent (`<= qd_stall_max_rad_s`)
            while commanded target keeps trying to drive (`cmd_motion_rms >= cmd_motion_min_rad_s`),
            OR sustained high tracking deflection `err_ema >= 1.30 * err_thresh_rad` (hard torque lock).
      - Optional corroboration (`with_tactile` when valid slots present):
          * If >= 2 active tripod tactile slots (`thumb/index/middle`) are valid and read sustained load
            `>= tactile_load_thresh`, lowers the required tracking deflection threshold slightly (0.85x),
            while remaining 100% functional if tactile slots drop out (`valid == 0`).
      - Dwell & hold protection:
          * Ignores initial blend-in (`step < min_dwell_steps`) so initial engagement never false-triggers.
          * Requires `hold_steps` consecutive stall ticks (`default 0.70 s`) before asserting `stall_detected`.
    """

    def __init__(
        self,
        *,
        dt: float = CONTROL_DT,
        err_thresh_rad: float = 0.145,
        qd_stall_max_rad_s: float = 0.90,
        cmd_motion_min_rad_s: float = 0.15,
        min_dwell_s: float = 1.20,
        hold_s: float = 0.70,
        ema_alpha: float = 0.15,
        tactile_load_thresh: float = 0.35,
    ):
        self.dt = float(dt)
        self.err_thresh_rad = float(err_thresh_rad)
        self.qd_stall_max_rad_s = float(qd_stall_max_rad_s)
        self.cmd_motion_min_rad_s = float(cmd_motion_min_rad_s)
        self.min_dwell_steps = int(round(max(0.0, min_dwell_s) / self.dt))
        self.hold_steps = max(1, int(round(max(0.05, hold_s) / self.dt)))
        self.ema_alpha = float(np.clip(ema_alpha, 0.02, 1.0))
        self.tactile_load_thresh = float(tactile_load_thresh)
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.err_ema = 0.0
        self.qd_ema = 0.0
        self.cmd_vel_ema = 0.0
        self.prev_q_cmd12: np.ndarray | None = None
        self.stall_counter = 0
        self.stall_detected = False
        self.trigger_reason = ""

    def update(
        self,
        q_meas12: np.ndarray,
        qd_meas12: np.ndarray,
        q_cmd12: np.ndarray,
        *,
        touch_norm_6: np.ndarray | None = None,
        touch_valid_6: np.ndarray | None = None,
    ) -> dict[str, Any]:
        qm = np.asarray(q_meas12, dtype=np.float64).reshape(12)
        qdm = np.asarray(qd_meas12, dtype=np.float64).reshape(12)
        qc = np.asarray(q_cmd12, dtype=np.float64).reshape(12)

        err_rms = float(np.sqrt(np.mean(np.square(qc - qm))))
        qd_rms = float(np.sqrt(np.mean(np.square(qdm))))
        if self.prev_q_cmd12 is None:
            cmd_vel_rms = 0.0
        else:
            cmd_vel_rms = float(np.sqrt(np.mean(np.square((qc - self.prev_q_cmd12) / self.dt))))
        self.prev_q_cmd12 = qc.copy()

        a = self.ema_alpha
        self.err_ema = err_rms if self.step_count == 0 else (1.0 - a) * self.err_ema + a * err_rms
        self.qd_ema = qd_rms if self.step_count == 0 else (1.0 - a) * self.qd_ema + a * qd_rms
        self.cmd_vel_ema = cmd_vel_rms if self.step_count == 0 else (1.0 - a) * self.cmd_vel_ema + a * cmd_vel_rms

        tactile_corroborated = False
        if touch_norm_6 is not None and touch_valid_6 is not None:
            tn = np.asarray(touch_norm_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)[:3]
            tv = np.asarray(touch_valid_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)[:3]
            loaded_valid = (tv > 0.5) & np.isfinite(tn) & (tn >= self.tactile_load_thresh)
            tactile_corroborated = bool(np.sum(loaded_valid) >= 2)

        eff_thresh = self.err_thresh_rad * (0.85 if tactile_corroborated else 1.0)
        self.step_count += 1

        if self.step_count >= self.min_dwell_steps:
            hard_lock = self.err_ema >= (1.30 * eff_thresh)
            drive_stall = (
                self.err_ema >= eff_thresh
                and self.qd_ema <= self.qd_stall_max_rad_s
                and self.cmd_vel_ema >= self.cmd_motion_min_rad_s
            )
            if hard_lock or drive_stall:
                self.stall_counter += 1
                if self.stall_counter >= self.hold_steps and not self.stall_detected:
                    self.stall_detected = True
                    self.trigger_reason = (
                        "proprio_hard_torque_lock"
                        if hard_lock
                        else ("proprio_plus_tactile_stall" if tactile_corroborated else "proprio_drive_stall")
                    )
            else:
                self.stall_counter = max(0, self.stall_counter - 1)

        return {
            "stall_detected": bool(self.stall_detected),
            "trigger_reason": self.trigger_reason,
            "err_rms_rad": round(err_rms, 4),
            "err_ema_rad": round(self.err_ema, 4),
            "qd_ema_rad_s": round(self.qd_ema, 4),
            "cmd_vel_ema_rad_s": round(self.cmd_vel_ema, 4),
            "stall_counter": int(self.stall_counter),
            "stall_hold_steps": int(self.hold_steps),
            "tactile_corroborated": bool(tactile_corroborated),
        }


# ==============================================================================
# Explicit Bounded Arm-Wrist Positioning / Indexing Contract (Zero Teleporting!)
# ==============================================================================


@dataclass(frozen=True)
class ScrewBoardWaypoint:
    """Explicit arm-flange waypoint for one screw on the 4x5 birch board."""

    screw_index: int
    col: int
    row: int
    xy_m: tuple[float, float]
    engage_z_m: float = 0.0            # relative to nominal engage flange Z (0.0 m)
    clearance_z_m: float = 0.045       # +45 mm clear above 24 mm proud neighbor knobs
    max_xy_speed_m_s: float = 0.25     # bounded arm Cartesian speed (NO teleporting!)
    max_z_speed_m_s: float = 0.10      # bounded vertical lift/descent speed


def quintic_blend(u: float) -> float:
    u_c = float(np.clip(u, 0.0, 1.0))
    return u_c * u_c * u_c * (10.0 + u_c * (-15.0 + 6.0 * u_c))


def build_board_waypoints(
    cells: tuple[tuple[int, int], ...] = DEFAULT_4_SCREW_CELLS,
    *,
    clearance_z_m: float = 0.045,
    max_xy_speed_m_s: float = 0.25,
    max_z_speed_m_s: float = 0.10,
) -> list[ScrewBoardWaypoint]:
    """Generate ordered arm-flange waypoints for a subset (e.g. 4 or 20) of the 4x5 screw board."""
    wps: list[ScrewBoardWaypoint] = []
    for idx, (col, row) in enumerate(cells):
        if not (0 <= col < len(GRID_COLS_X_M) and 0 <= row < len(GRID_ROWS_Y_M)):
            raise ValueError(f"Invalid board cell ({col}, {row})")
        wps.append(
            ScrewBoardWaypoint(
                screw_index=idx,
                col=col,
                row=row,
                xy_m=(float(GRID_COLS_X_M[col]), float(GRID_ROWS_Y_M[row])),
                engage_z_m=0.0,
                clearance_z_m=float(clearance_z_m),
                max_xy_speed_m_s=float(max_xy_speed_m_s),
                max_z_speed_m_s=float(max_z_speed_m_s),
            )
        )
    return wps


def plan_bounded_quintic_transit(
    start_xyz_m: np.ndarray,
    goal_waypoint: ScrewBoardWaypoint,
    *,
    dt: float = CONTROL_DT,
    min_segment_s: float = 0.30,
) -> np.ndarray:
    """Plan a 3-segment collision-free, speed-bounded, zero-teleport Cartesian arm transit:
      1) Vertical lift straight UP to `clearance_z_m` (clearing all 24 mm proud neighbor knobs)
      2) Horizontal XY glide at `clearance_z_m` to `goal_waypoint.xy_m`
      3) Vertical descent straight DOWN to `goal_waypoint.engage_z_m`

    Peak quintic velocity = 1.875 * distance / duration -> duration is chosen so peak velocity
    strictly respects `max_xy_speed_m_s` and `max_z_speed_m_s` on every control tick!
    """
    p0 = np.asarray(start_xyz_m, dtype=np.float64).reshape(3)
    z_clear = max(float(p0[2]), float(goal_waypoint.clearance_z_m))
    p_lift = np.array([p0[0], p0[1], z_clear], dtype=np.float64)
    p_over = np.array([goal_waypoint.xy_m[0], goal_waypoint.xy_m[1], z_clear], dtype=np.float64)
    p_down = np.array([goal_waypoint.xy_m[0], goal_waypoint.xy_m[1], float(goal_waypoint.engage_z_m)], dtype=np.float64)

    segments = [
        (p0, p_lift, float(goal_waypoint.max_z_speed_m_s)),
        (p_lift, p_over, float(goal_waypoint.max_xy_speed_m_s)),
        (p_over, p_down, float(goal_waypoint.max_z_speed_m_s)),
    ]

    traj: list[np.ndarray] = []
    for a, b, vmax in segments:
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-6:
            continue
        # Quintic peak speed is 1.875 * dist / dur -> dur >= 1.875 * dist / vmax
        dur = max(float(min_segment_s), 1.875 * dist / max(vmax, 1e-3))
        n_steps = max(2, int(math.ceil(dur / dt)))
        for k in range(1, n_steps + 1):
            s = quintic_blend(k / float(n_steps))
            traj.append(a + s * (b - a))
    if not traj:
        traj.append(p_down.copy())
    return np.asarray(traj, dtype=np.float64)
