"""Pure-NumPy shared contracts, 2x2 observation builders, stall detector, and arm-wrist indexing interface.

Zero Newton/MuJoCo/PyTorch dependencies so training (`rl_worker_v12.py`), verification, and standalone
real-hardware deployment (`deploy_real_multi_screw.py`) execute bit-exact identical math.

2x2 Matrix Observation Contract (unified with `a32_knob_sim2real.tactile_proxy`):
  - `hand_side`    in `{"left", "right"}` (separate policies, NEVER mirrored for CW screwing!)
  - `obs_modality` in `{"no_tactile", "with_tactile"}`:
      * `no_tactile`   -> `POLICY_OBS_DIM = 197` (100% pure proprioception: 53D current + 4x36D history)
      * `with_tactile` -> `POLICY_OBS_DIM = 233` (197D proprioception + canonical 36D SDK 2.0.0
                           `kFunTouchData (0x04)` tactile vector: `[valid_mask(6), force_norm(6),
                           contact_flag(6), centroid_u(6), centroid_v(6), force_delta(6)]`)
  - Training-only Critic privileged extras: `PRIV_OBS_DIM = 48` (strictly sliced out of Actor!).
      * `no_tactile`   Critic = `245D`
      * `with_tactile` Critic = `281D`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from a32_knob_sim2real.sdk_v2 import VALID_HAND_SIDES
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TOUCH_SLOT_COUNT,
    VALID_MODALITIES,
    TactileFrame,
    assemble_actor_observation,
    tactile_feature_dim_for_modality,
)


VALID_OBS_MODALITIES: tuple[str, ...] = VALID_MODALITIES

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

# Training-only Critic privileged extras (NEVER exposed to Actor!)
#   knob_kin(9) + finger_force_3d_norm(12) + board_force(1) + neighbor_force(1)
#   + pad_rel_knob(9) + tau_shares(3) + dr_params(13) = 48D
PRIV_OBS_DIM = 48

# Nominal 4.0 N hardware-safe redline used to normalize simulated contact forces into [0, 1] tactile load
TACTILE_FORCE_SCALE_N = 4.0

# Calibrated stall thresholds verified in Newton/MuJoCo (free 3 mNm <= 0.0163 rad vs jammed >= 0.0270 rad)
TORQUE_PROBE_STALL_ERR_THRESH_RAD = 0.0175
CONTINUOUS_HARD_STALL_ERR_THRESH_RAD = 0.145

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
    return PROPRIO_OBS_DIM + tactile_feature_dim_for_modality(obs_modality)


def critic_obs_dim_for_modality(obs_modality: str) -> int:
    return policy_obs_dim_for_modality(obs_modality) + PRIV_OBS_DIM


def eval_gait_knots(knots12: np.ndarray, phi: float) -> np.ndarray:
    """Periodic linear interpolation over C-infinity Fourier-smoothed 12D CW tripod gait knots."""
    n = int(knots12.shape[0])
    if n <= 0:
        raise ValueError("knots12 must be non-empty")
    x = (float(phi) % 1.0) * n
    i0 = int(math.floor(x)) % n
    i1 = (i0 + 1) % n
    t = x - math.floor(x)
    return (1.0 - t) * knots12[i0] + t * knots12[i1]


def normalize_q12(q12: np.ndarray, lower12: np.ndarray, span12: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * (q12 - lower12) / span12 - 1.0, -2.5, 2.5)


class MultiScrewObsHistory:
    """Modality-aware Actor observation builder (`no_tactile`: 197D, `with_tactile`: 233D).

    Uses canonical `a32_knob_sim2real.tactile_proxy.assemble_actor_observation` so `no_tactile`
    strictly rejects any tactile input and `with_tactile` uses the canonical 36D SDK 2.0.0 schema.
    Zero privileged simulator variables enter this builder.
    """

    def __init__(
        self,
        lower12: np.ndarray,
        upper12: np.ndarray,
        *,
        obs_modality: str = MODALITY_NO_TACTILE,
    ):
        if obs_modality not in VALID_OBS_MODALITIES:
            raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected {VALID_OBS_MODALITIES}")
        self.obs_modality = obs_modality
        self.policy_obs_dim = policy_obs_dim_for_modality(obs_modality)
        self.lower12 = np.asarray(lower12, dtype=np.float64).reshape(12).copy()
        self.upper12 = np.asarray(upper12, dtype=np.float64).reshape(12).copy()
        if not (np.isfinite(self.lower12).all() and np.isfinite(self.upper12).all()):
            raise ValueError("lower12/upper12 must be finite")
        self.span12 = np.maximum(self.upper12 - self.lower12, 1e-6)
        self.hist = np.zeros((HIST_LEN, HIST_FRAME_DIM), dtype=np.float64)

    def reset(
        self,
        q12_meas: np.ndarray,
        q12_cmd: np.ndarray,
    ) -> None:
        qm = np.asarray(q12_meas, dtype=np.float64).reshape(12)
        qc = np.asarray(q12_cmd, dtype=np.float64).reshape(12)
        q_n = normalize_q12(qm, self.lower12, self.span12)
        q_err = np.clip((qc - qm) / 0.20, -5.0, 5.0)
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
        tactile_frame: TactileFrame | np.ndarray | None = None,
        push_history: bool = True,
    ) -> np.ndarray:
        qm = np.asarray(q12_meas, dtype=np.float64).reshape(12)
        qdm = np.asarray(qd12_meas, dtype=np.float64).reshape(12)
        qc = np.asarray(q12_cmd, dtype=np.float64).reshape(12)
        pa = np.asarray(prev_act13, dtype=np.float64).reshape(ACT_DIM)

        q_n = normalize_q12(qm, self.lower12, self.span12)
        qd_s = np.clip(qdm / 6.0, -5.0, 5.0)
        q_err = np.clip((qc - qm) / 0.20, -5.0, 5.0)
        gait_feat = np.array([
            math.sin(2.0 * math.pi * float(phi)),
            math.cos(2.0 * math.pi * float(phi)),
            math.sin(6.0 * math.pi * float(phi)),
            float(freq_hz) / 2.5,
        ], dtype=np.float64)

        curr = np.concatenate([q_n, qd_s, q_err, pa, gait_feat])
        prop = np.clip(np.concatenate([curr, self.hist.ravel()]), -20.0, 20.0).astype(np.float32)
        if prop.shape != (PROPRIO_OBS_DIM,):
            raise RuntimeError(f"Unexpected proprio obs shape {prop.shape}; expected ({PROPRIO_OBS_DIM},)")

        if push_history:
            self.hist[1:] = self.hist[:-1]
            self.hist[0] = np.concatenate([q_n, q_err, pa[:12]])

        if self.obs_modality == MODALITY_NO_TACTILE:
            out = assemble_actor_observation(
                prop,
                None,
                modality=MODALITY_NO_TACTILE,
                expected_proprio_dim=PROPRIO_OBS_DIM,
            )
        else:
            t_in = np.zeros(TACTILE_FEATURE_DIM, dtype=np.float32) if tactile_frame is None else tactile_frame
            out = assemble_actor_observation(
                prop,
                t_in,
                modality=MODALITY_WITH_TACTILE,
                expected_proprio_dim=PROPRIO_OBS_DIM,
            )
        if out.shape != (self.policy_obs_dim,):
            raise RuntimeError(f"Actor obs dim mismatch: got {out.shape}, expected ({self.policy_obs_dim},)")
        return out


def validate_cadence_params(
    *,
    base_freq_hz: float = BASE_FREQ_HZ,
    freq_span_hz: float = FREQ_SPAN_HZ,
    min_freq_hz: float = MIN_FREQ_HZ,
    max_freq_hz: float = MAX_FREQ_HZ,
) -> tuple[float, float, float, float]:
    """Validate finite, positive, ordered cadence parameters (rejects bool/NaN/Inf/inverted bounds)."""
    vals = {
        "base_freq_hz": base_freq_hz,
        "freq_span_hz": freq_span_hz,
        "min_freq_hz": min_freq_hz,
        "max_freq_hz": max_freq_hz,
    }
    for name, v in vals.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"Invalid {name}={v!r}; must be a finite non-bool number")
        if not math.isfinite(float(v)):
            raise ValueError(f"Non-finite {name}={v!r}")
    bf, fs, fmin, fmax = float(base_freq_hz), float(freq_span_hz), float(min_freq_hz), float(max_freq_hz)
    if fmin <= 0.0 or bf <= 0.0 or fmax <= 0.0:
        raise ValueError(f"Cadence frequencies must be > 0: min={fmin}, base={bf}, max={fmax}")
    if fs < 0.0:
        raise ValueError(f"freq_span_hz must be >= 0, got {fs}")
    if not (fmin <= bf <= fmax):
        raise ValueError(f"Expected min_freq_hz ({fmin}) <= base_freq_hz ({bf}) <= max_freq_hz ({fmax})")
    return bf, fs, fmin, fmax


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
    base_freq_hz: float = BASE_FREQ_HZ,
    freq_span_hz: float = FREQ_SPAN_HZ,
    min_freq_hz: float = MIN_FREQ_HZ,
    max_freq_hz: float = MAX_FREQ_HZ,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Deterministic 13D residual action -> 20D joint target mapping shared by training & real deployment."""
    act = np.clip(np.asarray(action13, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    if not np.isfinite(act).all():
        raise ValueError("Non-finite action passed to compute_residual_target_20")
    if isinstance(dt, (bool, np.bool_)) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
        raise ValueError(f"Invalid dt={dt!r}; must be finite > 0")
    bf, fs, fmin, fmax = validate_cadence_params(
        base_freq_hz=base_freq_hz,
        freq_span_hz=freq_span_hz,
        min_freq_hz=min_freq_hz,
        max_freq_hz=max_freq_hz,
    )
    freq_hz = float(np.clip(bf + fs * act[12], fmin, fmax))
    phi_next = (float(phi) + freq_hz * float(dt)) % 1.0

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
    """3-finger synchronous CW torque-verification probe (<= 4.0 N) for pure-proprioception bottom-out detection.

    Places Thumb, Index, and Middle simultaneously in their inward CW stance window (`u_local in [0.16, 0.46]`):
      - Free / sticky screw (<= 15 mNm): knob yields CW -> 12-joint hold RMS error settles <= 0.0165 rad.
      - Bottomed-out / jammed screw: knob resists rotation -> hold RMS error stays >= 0.025..0.035 rad!
    Uses strictly proprioception (ZERO `screw_z` oracle!).
    """
    if not math.isfinite(float(s_frac)):
        raise ValueError(f"Non-finite s_frac={s_frac!r}")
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
    """Detects screw bottom-out / torque-stall using ONLY real-robot sensors (ZERO sim `screw_z` oracle!)."""

    def __init__(
        self,
        *,
        dt: float = CONTROL_DT,
        err_thresh_rad: float = CONTINUOUS_HARD_STALL_ERR_THRESH_RAD,
        qd_stall_max_rad_s: float = 0.90,
        cmd_motion_min_rad_s: float = 0.15,
        min_dwell_s: float = 1.20,
        hold_s: float = 0.70,
        ema_alpha: float = 0.15,
        tactile_load_thresh: float = 0.35,
    ):
        for name, val in (
            ("dt", dt),
            ("err_thresh_rad", err_thresh_rad),
            ("qd_stall_max_rad_s", qd_stall_max_rad_s),
            ("cmd_motion_min_rad_s", cmd_motion_min_rad_s),
            ("min_dwell_s", min_dwell_s),
            ("hold_s", hold_s),
            ("ema_alpha", ema_alpha),
            ("tactile_load_thresh", tactile_load_thresh),
        ):
            if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)):
                raise ValueError(f"Invalid {name}={val!r}; must be finite non-bool float")
        if float(dt) <= 0.0 or float(err_thresh_rad) <= 0.0:
            raise ValueError("dt and err_thresh_rad must be strictly > 0")
        self.dt = float(dt)
        self.err_thresh_rad = float(err_thresh_rad)
        self.qd_stall_max_rad_s = float(qd_stall_max_rad_s)
        self.cmd_motion_min_rad_s = float(cmd_motion_min_rad_s)
        self.min_dwell_steps = int(round(max(0.0, float(min_dwell_s)) / self.dt))
        self.hold_steps = max(1, int(round(max(0.05, float(hold_s)) / self.dt)))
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
        if not (np.isfinite(qm).all() and np.isfinite(qdm).all() and np.isfinite(qc).all()):
            raise ValueError("Non-finite proprioception reading passed to ProprioceptiveStallDetector.update")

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
            tn = np.asarray(touch_norm_6, dtype=np.float64).reshape(TOUCH_SLOT_COUNT)[:3]
            tv = np.asarray(touch_valid_6, dtype=np.float64).reshape(TOUCH_SLOT_COUNT)[:3]
            # Strict finiteness on BOTH tv and tn so +inf / NaN can NEVER set tactile_corroborated!
            valid_ok = np.isfinite(tv) & (tv > 0.5) & (tv <= 1.0 + 1e-6)
            load_ok = np.isfinite(tn) & (tn >= self.tactile_load_thresh)
            tactile_corroborated = bool(np.sum(valid_ok & load_ok) >= 2)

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

    def __post_init__(self) -> None:
        vals = (
            self.xy_m[0],
            self.xy_m[1],
            self.engage_z_m,
            self.clearance_z_m,
            self.max_xy_speed_m_s,
            self.max_z_speed_m_s,
        )
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError(f"Non-finite waypoint fields: {self!r}")
        if float(self.max_xy_speed_m_s) <= 0.0 or float(self.max_z_speed_m_s) <= 0.0:
            raise ValueError("max_xy_speed_m_s and max_z_speed_m_s must be strictly positive")


def quintic_blend(u: float) -> float:
    if not math.isfinite(float(u)):
        raise ValueError(f"Non-finite quintic parameter u={u!r}")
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
    """Plan a 3-segment collision-free, speed-bounded, zero-teleport Cartesian arm transit."""
    p0 = np.asarray(start_xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(p0).all():
        raise ValueError(f"Non-finite start_xyz_m={p0!r}")
    if not (math.isfinite(float(dt)) and float(dt) > 0.0):
        raise ValueError(f"Invalid dt={dt!r}")
    if not (math.isfinite(float(min_segment_s)) and float(min_segment_s) >= 0.0):
        raise ValueError(f"Invalid min_segment_s={min_segment_s!r}")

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
        dur = max(float(min_segment_s), 1.875 * dist / max(vmax, 1e-3))
        n_steps = max(2, int(math.ceil(dur / float(dt))))
        for k in range(1, n_steps + 1):
            s = quintic_blend(k / float(n_steps))
            traj.append(a + s * (b - a))
    if not traj:
        traj.append(p_down.copy())
    arr = np.asarray(traj, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise RuntimeError("Quintic transit planner produced non-finite waypoint")
    return arr
