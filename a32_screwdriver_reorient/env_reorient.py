"""Asymmetric Actor-Critic RL environment core, 2x2 modality obs builder, and anti-cheat reward for Demo 1.

Supports the mandatory 2x2 real-robot policy matrix (`left`/`right` x `no_tactile`/`with_tactile`):
  - `obs_modality="no_tactile"` (default):
      * Actor sees STRICTLY `148D` pure proprioception (noisy/biased encoders, tracking error, commands, action
        history, and wrist/stage encoder scalars) — ZERO tool dimensions, mass, CoM, friction, pose, or contacts!
      * Critic sees `204D` (`148D` Actor + `56D` privileged tool pose/twist/contacts/geometry/physics DR).
  - `obs_modality="with_tactile"`:
      * Actor sees `172D` (`148D` proprioception + `24D` skin tactile proxy aligned to SDK 2.0.0 `kFunTouchData 0x04`
        / `touch()` / `zeroTouch()`, `kTouchSlotNum = 6` slots: 5 fingers + palm/slot 6, `Force 0x21` / `Combined 0x22`;
        strictly NOT `setTouchIqFeed` CAN `0x212`, which is motor touch-key IQ feedforward).
      * Heavy skin-tactile calibration DR: gain `0.5-2.0x`, per-slot deadzone, zero-baseline drift, dead-slot &
        per-step dropout, saturation, `0-2` step latency, and strict `NaN -> 0.0` sanitization + explicit `valid_mask`.
      * Critic sees `228D` (`172D` Actor + `56D` privileged); privileged leakage into Actor remains EXACTLY `0.0`.

Tool geometry & physics DR:
  - Continuous 4-axis rigid-body screwdriver rescaling (handle diam `0.75..1.30x`, handle len `0.80..1.25x`,
    blade diam/len `0.75..1.35x`), mass `0.040..0.140 kg`, scaled CoM around bistable front-bulge pivot,
    coupled rigid-body inertia + jitter, separate handle/blade/hand/table friction, PD/effort/slew DR, and latency.
  - Supports deterministic named OOD / in-distribution size evaluation buckets (`ood_small`, `small`, `nominal`,
    `large`, `ood_large`, `slim_long`, `stubby_thick`).
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import quat
from a32_knob_sim2real.sdk_v2 import (
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)
from a32_screwdriver_reorient.scene_reorient import (
    COM_OFFSET_FROM_PIVOT_DR_RANGE_M,
    NOMINAL_TOOL_GEOMETRY,
    PH2_NOM_MASS_KG,
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    TOOL_GEOMETRY_DR_RANGES,
    TOOL_SIZE_EVAL_BUCKETS,
    ReorientPhysicsEnv,
    ToolGeometrySpec,
    _flat_tool_pose,
    evaluate_handoff_to_ph2,
)


ACT_DIM: int = 20
POLICY_OBS_DIM: int = 148
SDK2_TOUCH_SLOT_NUM: int = 6
SDK2_TOUCH_SLOT_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little", "palm")
SDK2_TOUCH_FUN_DATA: int = 0x04
SDK2_TOUCH_FUN_ACK: int = 0x05
SDK2_TOUCH_FUN_CMD: int = 0x30
SDK2_TOUCH_MODE_FORCE: int = 0x21
SDK2_TOUCH_MODE_COMBINED: int = 0x22

# 6 TouchSlots x 4 channels: [normal_n / 5.0, shear_n / 3.0, contact_flag, valid_mask]
TACTILE_PROXY_DIM: int = 4 * SDK2_TOUCH_SLOT_NUM  # 24D
PRIV_OBS_DIM: int = 56
CRITIC_OBS_DIM: int = POLICY_OBS_DIM + PRIV_OBS_DIM  # 204D (default no_tactile)

OBS_MODALITY_NO_TACTILE: str = "no_tactile"
OBS_MODALITY_WITH_TACTILE: str = "with_tactile"
VALID_OBS_MODALITIES: tuple[str, ...] = (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE)

TACTILE_CALIBRATION_DR_RANGES: dict[str, Any] = {
    "gain_scale": [0.50, 2.00],
    "deadzone_n": [0.05, 0.35],
    "zero_baseline_drift_n": [-0.25, 0.25],
    "step_drift_std_n": 0.003,
    "noise_std_n": 0.12,
    "saturation_n": [6.0, 12.0],
    "dead_slot_prob": 0.25,
    "step_dropout_prob": 0.06,
    "latency_steps_50hz": [0, 2],
    "nan_policy": "sanitize_to_zero_and_clear_valid_mask",
}

RESIDUAL_MAX_RAD: float = 0.45
RESIDUAL_ALPHA: float = 0.65
RESIDUAL_GAIN: float = 0.1575  # steady-state gain = 0.1575 / (1 - 0.65) = 0.45 rad
HANDOFF_HOLD_STEPS_REQUIRED: int = 25  # 0.50 s continuous hold @ 50 Hz
STAGE1_PREAPPROACH_Z_M: float = 0.055  # clears up to 1.33x OOD handle diameter cleanly on tabletop reset
OVER_FORCE_ABORT_N: float = 12.0  # matches docs/demos/screwdriver-inhand-reorient.md spec §2.3/§3

# Pure-proprioception Stage 1 capture->lift trigger thresholds (zero contact oracle!)
STAGE1_MIN_CAPTURE_DWELL_STEPS: int = 15   # 0.30 s minimum dwell at tabletop grasp height
STAGE1_MAX_CAPTURE_DWELL_STEPS: int = 35   # 0.70 s deterministic schedule fallback
STAGE1_GRIP_TRACKING_ERR_RAD: float = 0.035  # encoder tracking residual ||q_cmd - q_meas|| indicating physical grasp


def validate_obs_modality(obs_modality: str) -> str:
    if obs_modality not in VALID_OBS_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_OBS_MODALITIES}")
    return str(obs_modality)


def obs_dims_for_modality(obs_modality: str = OBS_MODALITY_NO_TACTILE) -> tuple[int, int, int]:
    """Return `(policy_obs_dim, priv_obs_dim, critic_obs_dim)` for `no_tactile` (148/56/204) or `with_tactile` (172/56/228)."""
    mod = validate_obs_modality(obs_modality)
    policy_dim = POLICY_OBS_DIM + (TACTILE_PROXY_DIM if mod == OBS_MODALITY_WITH_TACTILE else 0)
    return policy_dim, PRIV_OBS_DIM, policy_dim + PRIV_OBS_DIM


def sanitize_and_encode_tactile_24(
    normal_n: np.ndarray | None,
    shear_n: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    deadzone_n: float | np.ndarray = 0.10,
) -> np.ndarray:
    """Encode 6-slot SDK 2.0.0 skin tactile readings into `24D` float32 with strict `NaN -> 0.0` + `valid_mask`.

    Shared identically between `env_reorient.py` (training) and `deploy_real_reorient.py` (hardware deployment).
    Any missing, non-finite (NaN/Inf), or explicitly masked slot outputs `normal=0, shear=0, contact=0, valid=0`.
    """
    if normal_n is None:
        return np.zeros(TACTILE_PROXY_DIM, dtype=np.float32)

    norm = np.asarray(normal_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
    if shear_n is None:
        shr = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
    else:
        shr = np.asarray(shear_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()

    finite_mask = np.isfinite(norm) & np.isfinite(shr)
    if valid_mask is None:
        vmask = finite_mask.astype(np.float64)
    else:
        vm_in = np.asarray(valid_mask, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
        vmask = (finite_mask & np.isfinite(vm_in) & (vm_in > 0.5)).astype(np.float64)

    norm = np.where(vmask > 0.5, np.maximum(0.0, norm), 0.0)
    shr = np.where(vmask > 0.5, np.maximum(0.0, shr), 0.0)

    dz = np.broadcast_to(np.asarray(deadzone_n, dtype=np.float64), (SDK2_TOUCH_SLOT_NUM,))
    norm_dz = np.where(norm >= dz, norm, 0.0)
    shr_dz = np.where(norm >= dz, shr, 0.0)
    contact = ((vmask > 0.5) & (norm_dz > 0.0)).astype(np.float64)

    feat = np.concatenate(
        [
            np.clip(norm_dz / 5.0, 0.0, 3.0),
            np.clip(shr_dz / 3.0, 0.0, 3.0),
            contact,
            vmask,
        ]
    )
    if feat.shape != (TACTILE_PROXY_DIM,):
        raise ValueError(f"Expected TACTILE_PROXY_DIM={TACTILE_PROXY_DIM}, got {feat.shape}")
    return feat.astype(np.float32)


class TactileProxyCalibrationDR:
    """Heavy sim-to-real calibration DR for SDK 2.0.0 6-slot skin tactile proxy (`kFunTouchData 0x04`).

    Models uncalibrated real-hardware skin sensors:
      - Gain DR `[0.5, 2.0]x` per slot
      - Deadzone `[0.05, 0.35] N` per slot
      - Zero-baseline drift (`zeroTouch()` residual `±0.25 N` + slow random walk)
      - Per-episode dead-slot failure + per-step packet/slot dropout
      - Per-slot force saturation `[6.0, 12.0] N`
      - Latency queue `0..2` steps @ 50 Hz
      - Strict `NaN -> 0.0` sanitization with explicit `valid_mask`
    """

    def __init__(self) -> None:
        self.gain = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        self.deadzone_n = np.full(SDK2_TOUCH_SLOT_NUM, 0.10, dtype=np.float64)
        self.zero_bias_n = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        self.saturation_n = np.full(SDK2_TOUCH_SLOT_NUM, 12.0, dtype=np.float64)
        self.alive_mask = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=bool)
        self.latency_steps = 0
        self.dr_level = 0.0
        self._queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()

    def reset(self, rng: np.random.Generator, dr_level: float) -> dict[str, Any]:
        dr = float(np.clip(dr_level, 0.0, 1.5))
        self.dr_level = dr
        if dr > 0.0:
            gain_lo = max(0.50, 1.0 - 0.50 * dr)
            gain_hi = min(2.00, 1.0 + 1.00 * dr)
            self.gain = rng.uniform(gain_lo, gain_hi, size=SDK2_TOUCH_SLOT_NUM)
            self.deadzone_n = rng.uniform(0.05, 0.10 + 0.25 * min(dr, 1.0), size=SDK2_TOUCH_SLOT_NUM)
            self.zero_bias_n = rng.uniform(-0.25 * dr, 0.25 * dr, size=SDK2_TOUCH_SLOT_NUM)
            self.saturation_n = rng.uniform(max(6.0, 12.0 - 6.0 * dr), 12.0, size=SDK2_TOUCH_SLOT_NUM)
            self.alive_mask = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=bool)
            if rng.random() < min(0.35, 0.25 * dr):
                dead_slot = int(rng.integers(0, SDK2_TOUCH_SLOT_NUM))
                self.alive_mask[dead_slot] = False
            p2 = min(0.25, 0.20 * dr)
            p1 = min(0.45, 0.45 * dr)
            self.latency_steps = int(rng.choice([0, 1, 2], p=[max(0.0, 1.0 - p1 - p2), p1, p2]))
        else:
            self.gain = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
            self.deadzone_n = np.full(SDK2_TOUCH_SLOT_NUM, 0.10, dtype=np.float64)
            self.zero_bias_n = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
            self.saturation_n = np.full(SDK2_TOUCH_SLOT_NUM, 12.0, dtype=np.float64)
            self.alive_mask = np.ones(SDK2_TOUCH_SLOT_NUM, dtype=bool)
            self.latency_steps = 0

        z = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        self._queue = deque(
            [(z.copy(), z.copy(), self.alive_mask.astype(np.float64)) for _ in range(self.latency_steps + 1)]
        )
        return {
            "tactile_gain_min_max": [round(float(self.gain.min()), 3), round(float(self.gain.max()), 3)],
            "tactile_deadzone_mean_n": round(float(self.deadzone_n.mean()), 3),
            "tactile_dead_slots": [int(i) for i in range(SDK2_TOUCH_SLOT_NUM) if not self.alive_mask[i]],
            "tactile_latency_steps": int(self.latency_steps),
        }

    def observe(
        self,
        raw_normal_n: np.ndarray,
        raw_shear_n: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        norm = np.asarray(raw_normal_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
        shr = np.asarray(raw_shear_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
        dr = self.dr_level

        valid = self.alive_mask.copy()
        if dr > 0.0:
            self.zero_bias_n = np.clip(
                self.zero_bias_n + rng.normal(0.0, 0.003 * dr, size=SDK2_TOUCH_SLOT_NUM),
                -0.35 * dr,
                0.35 * dr,
            )
            step_drop = rng.random(size=SDK2_TOUCH_SLOT_NUM) < min(0.12, 0.06 * dr)
            valid = valid & (~step_drop)
            noise_n = rng.normal(0.0, 0.12 * dr, size=SDK2_TOUCH_SLOT_NUM)
            noise_s = rng.normal(0.0, 0.08 * dr, size=SDK2_TOUCH_SLOT_NUM)
            norm = np.clip(norm * self.gain + self.zero_bias_n + noise_n, 0.0, self.saturation_n)
            shr = np.clip(shr * self.gain + 0.5 * np.abs(self.zero_bias_n) + noise_s, 0.0, self.saturation_n)
            # Inject rare NaN on dropped slots to verify strict NaN -> 0.0 + valid_mask=0 invariance!
            norm = np.where(valid, norm, np.nan)
            shr = np.where(valid, shr, np.nan)
        else:
            norm = np.clip(norm, 0.0, self.saturation_n)
            shr = np.clip(shr, 0.0, self.saturation_n)

        self._queue.append((norm, shr, valid.astype(np.float64)))
        if len(self._queue) > self.latency_steps + 1:
            self._queue.popleft()
        d_norm, d_shr, d_valid = self._queue[0]
        return sanitize_and_encode_tactile_24(d_norm, d_shr, d_valid, deadzone_n=self.deadzone_n)


def normalize_q20(q20: np.ndarray, lo20: np.ndarray, hi20: np.ndarray) -> np.ndarray:
    span = np.maximum(hi20 - lo20, 1e-6)
    return np.clip(2.0 * (q20 - lo20) / span - 1.0, -1.5, 1.5)


def compute_blended_q_ref(stage1_q: np.ndarray, stage2_q: np.ndarray, lift_progress: float) -> np.ndarray:
    """Smooth C^1 cosine blend from `stage1_q` to `stage2_q` over `lift_progress in [0, 1]` (zero mid-air jerk)."""
    p = float(np.clip(lift_progress, 0.0, 1.0))
    alpha = 0.5 - 0.5 * math.cos(math.pi * p)
    return (1.0 - alpha) * stage1_q + alpha * stage2_q


def compute_sdk2_action_target_20(
    act20: np.ndarray,
    *,
    q_ref20: np.ndarray,
    res20_state: np.ndarray,
    urdf_lo20: np.ndarray,
    urdf_hi20: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized 20D policy action `[-1, 1]` to smooth, strictly SDK-2.0.0-safe 20D joint targets (rad)."""
    act = np.clip(np.asarray(act20, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    new_res = np.clip(RESIDUAL_ALPHA * res20_state + RESIDUAL_GAIN * act, -RESIDUAL_MAX_RAD, RESIDUAL_MAX_RAD)
    q_des = clamp_rad_for_sdk2(q_ref20 + new_res, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
    _ = rad_to_sdk2_deg(q_des, strict=True)
    return q_des, new_res


def build_pure_proprio_obs(
    *,
    q_meas20: np.ndarray,
    qd_meas20: np.ndarray,
    q_cmd20: np.ndarray,
    q_prev2_meas20: np.ndarray,
    prev_act20: np.ndarray,
    prev_prev_act20: np.ndarray,
    lo20: np.ndarray,
    hi20: np.ndarray,
    stage: int,
    wrist_q_meas2: np.ndarray,
    wrist_cmd2: np.ndarray,
    lift_progress: float,
    ep_time_frac: float,
) -> np.ndarray:
    """Build strictly 148D non-privileged Actor observation (encoders, commands, action history, stage clock ONLY)."""
    if isinstance(stage, bool) or stage not in (1, 2):
        raise ValueError(f"Invalid stage={stage!r}; expected integer 1 or 2")
    q_n = normalize_q20(q_meas20, lo20, hi20)
    qd_n = np.clip(qd_meas20 / 6.0, -5.0, 5.0)
    q_err = np.clip((q_cmd20 - q_meas20) / 0.5, -5.0, 5.0)
    q_cmd_n = normalize_q20(q_cmd20, lo20, hi20)
    q_delta = np.clip((q_meas20 - q_prev2_meas20) / 0.3, -5.0, 5.0)

    # Match full-mode lifted wrist normalization identically in `stage2_only` (`STAGE1_LIFT_Z_M / 0.28`).
    stage2_wz_norm = STAGE1_LIFT_Z_M / 0.28
    stage2_wp_norm = STAGE1_PITCH_DELTA_RAD / 0.80
    wz_m = float(wrist_q_meas2[0]) / 0.28 if len(wrist_q_meas2) >= 2 else stage2_wz_norm
    wp_m = float(wrist_q_meas2[1]) / 0.80 if len(wrist_q_meas2) >= 2 else stage2_wp_norm
    wz_c = float(wrist_cmd2[0]) / 0.28 if len(wrist_cmd2) >= 2 else stage2_wz_norm
    wp_c = float(wrist_cmd2[1]) / 0.80 if len(wrist_cmd2) >= 2 else stage2_wp_norm
    scalars = np.array(
        [
            1.0 if stage == 1 else 0.0,
            1.0 if stage == 2 else 0.0,
            wz_m,
            wp_m,
            wz_c,
            wp_c,
            float(np.clip(lift_progress, 0.0, 1.0)),
            float(np.clip(ep_time_frac, 0.0, 1.0)),
        ],
        dtype=np.float64,
    )
    prop = np.concatenate([q_n, qd_n, q_err, q_cmd_n, prev_act20, prev_prev_act20, q_delta, scalars])
    if prop.shape != (POLICY_OBS_DIM,):
        raise ValueError(f"Expected POLICY_OBS_DIM={POLICY_OBS_DIM}, got {prop.shape}")
    return np.clip(prop, -20.0, 20.0).astype(np.float32)


class ReorientRewardTracker:
    """Anti-cheat monotonic high-water-mark reward with zero hover/oscillation profit & full failure revocation."""

    STEP_COST: float = 0.08  # strictly exceeds max per-step shaping (0.06) so hovering is always net-negative!
    COMPLETION_BONUS: float = 60.0
    TIME_EFFICIENCY_BONUS: float = 15.0

    def __init__(self) -> None:
        self.reset()

    def reset(self, *, init_tool_z_m: float = 0.01726, init_cos_align: float = 0.0) -> None:
        self.earned_pos_reward: float = 0.0
        self.best_tool_z_m: float = float(init_tool_z_m)
        self.best_cos_align: float = float(init_cos_align)
        self.best_hold_steps: int = 0
        self.hold_steps: int = 0
        self.total_steps: int = 0
        self.steps_le_4n: int = 0

    def compute(
        self,
        *,
        stage: int,
        tool_z_m: float,
        cos_align: float,
        handoff: dict[str, Any],
        finger_forces_n: np.ndarray,
        hand_tool_contacts: int,
        hand_table_contacts: int,
        tool_table_contacts: int,
        act20: np.ndarray,
        prev_act20: np.ndarray,
        prev_prev_act20: np.ndarray,
        all_finite: bool,
        lifted_once: bool,
        is_last_step: bool = False,
        remaining_frac: float = 0.0,
        grip_center_mm: float = 146.0,
    ) -> tuple[float, bool, bool, str]:
        """Compute step reward & termination (strictly NaN-safe; any non-finite signal revokes 100% progress)."""
        forces = np.asarray(finger_forces_n, dtype=np.float64).reshape(5)
        tip_z_mm = float(handoff["blade_tip_z_mm"])
        inputs_finite = bool(
            all_finite
            and np.isfinite(forces).all()
            and math.isfinite(float(tool_z_m))
            and math.isfinite(float(cos_align))
            and math.isfinite(tip_z_mm)
            and np.isfinite(act20).all()
            and np.isfinite(prev_act20).all()
            and np.isfinite(prev_prev_act20).all()
        )
        self.total_steps += 1
        if not inputs_finite:
            reward = -(self.earned_pos_reward + 25.0)
            self.earned_pos_reward = 0.0
            return float(reward), True, False, "non_finite"

        max_f = float(np.max(forces))
        if max_f <= 4.0:
            self.steps_le_4n += 1

        n_belly = int(handoff["belly_pad_digits"])
        thumb_opp = bool(handoff["thumb_opposed"])
        grip_z_mm = handoff["grip_z_tool_mm"]

        supported = hand_tool_contacts >= 2 and n_belly >= 2
        force_ok = 1.0 if (supported and max_f <= 4.0) else 0.0

        # 1. Strictly monotonic high-water-mark progress (non-repeatable, zero oscillation loophole!)
        dz_hwm = 0.0
        if stage == 1 and supported and float(tool_z_m) > self.best_tool_z_m:
            dz_hwm = float(tool_z_m) - self.best_tool_z_m
            self.best_tool_z_m = float(tool_z_m)

        d_align_hwm = 0.0
        if stage == 2 and supported and float(cos_align) > self.best_cos_align:
            d_align_hwm = float(cos_align) - self.best_cos_align
            self.best_cos_align = float(cos_align)

        hwm_rew = (25.0 * dz_hwm + 15.0 * d_align_hwm) * (0.5 + 0.5 * force_ok)

        # 2. Bounded per-step shaping strictly < STEP_COST (max 0.06 < 0.08 -> hovering always loses >= 0.02/step!)
        grip_score = 0.0
        if grip_z_mm is not None and math.isfinite(float(grip_z_mm)):
            grip_score = math.exp(-(((float(grip_z_mm) - float(grip_center_mm)) / 15.0) ** 2))
        oppose_score = 1.0 if (thumb_opp and n_belly >= 3) else 0.0
        step_shaping = force_ok * (0.04 * grip_score + 0.02 * oppose_score)

        # 3. Monotonic hold-step HWM progression (breaking & restarting hold cannot farm reward!)
        if stage == 2 and bool(handoff["handoff_ready"]):
            self.hold_steps += 1
        else:
            self.hold_steps = 0
        d_hold_hwm = 0
        if self.hold_steps > self.best_hold_steps:
            d_hold_hwm = self.hold_steps - self.best_hold_steps
            self.best_hold_steps = self.hold_steps
        hold_hwm_rew = 0.50 * float(d_hold_hwm)

        # 4. <= 4.0 N hardware-safe gentle-force barrier + table collision + smoothness + time cost
        exc_soft = np.maximum(0.0, forces - 3.5)
        exc_hard = np.maximum(0.0, forces - 4.0)
        force_pen = min(
            3.5,
            0.35 * float(np.sum(exc_soft)) + 0.30 * float(np.sum(np.minimum(exc_hard, 5.0) ** 2)),
        )
        table_pen = 0.25 if hand_table_contacts > 0 else 0.0
        da = act20 - prev_act20
        dda = act20 - 2.0 * prev_act20 + prev_prev_act20
        smooth_pen = 0.02 * float(np.dot(da, da)) + 0.01 * float(np.dot(dda, dda))

        reward = hwm_rew + hold_hwm_rew + step_shaping - self.STEP_COST - force_pen - table_pen - smooth_pen
        if reward > 0.0:
            self.earned_pos_reward += reward

        # 5. Failure / drop / over-force (> 12 N) -> STRICT 100% PROGRESS REVOCATION
        dropped_after_lift = (stage == 2 or lifted_once) and (
            tip_z_mm < 15.0 or (tool_table_contacts > 0 and hand_tool_contacts == 0)
        )
        over_force_abort = max_f > OVER_FORCE_ABORT_N
        bad_physics = (not all_finite) or over_force_abort or dropped_after_lift

        if bad_physics:
            reason = "non_finite" if not all_finite else ("over_force" if over_force_abort else "tool_dropped")
            reward -= self.earned_pos_reward + 25.0
            self.earned_pos_reward = 0.0
            return float(reward), True, False, reason

        # 6. Success: dominates any hover-to-timeout trajectory by > +60 points!
        if stage == 2 and self.hold_steps >= HANDOFF_HOLD_STEPS_REQUIRED:
            pct_le4 = float(self.steps_le_4n) / max(float(self.total_steps), 1.0)
            force_qual = 0.4 + 0.6 * pct_le4
            reward += (
                self.COMPLETION_BONUS * force_qual
                + self.TIME_EFFICIENCY_BONUS * float(np.clip(remaining_frac, 0.0, 1.0)) * force_qual
            )
            return float(reward), True, True, "handoff_complete"

        # 7. Timeout without completion: partial revocation + penalty so completion always dominates!
        if is_last_step:
            reward -= 0.5 * self.earned_pos_reward + 10.0
            return float(reward), False, False, "timeout"

        return float(reward), False, False, "running"


class A32ReorientRLEnv:
    """Single-instance Newton 1.9 / SolverMuJoCo Asymmetric Actor-Critic RL environment for Demo 1."""

    def __init__(
        self,
        scene_meta_path: Path,
        *,
        stage_mode: str = "full",
        obs_modality: str = OBS_MODALITY_NO_TACTILE,
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        eval_bucket: str | None = None,
    ):
        if stage_mode not in ("full", "stage2_only"):
            raise ValueError(f"Invalid stage_mode={stage_mode!r}; expected 'full' or 'stage2_only'")
        self.obs_modality = validate_obs_modality(obs_modality)
        self.policy_obs_dim, self.priv_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        if eval_bucket is not None and eval_bucket not in TOOL_SIZE_EVAL_BUCKETS:
            raise ValueError(
                f"Invalid eval_bucket={eval_bucket!r}; expected one of {tuple(TOOL_SIZE_EVAL_BUCKETS.keys())}"
            )

        self.meta_path = Path(scene_meta_path)
        self.meta = json.loads(self.meta_path.read_text())
        self.stage_mode = stage_mode
        self.eval_bucket = eval_bucket
        self.hand_side = str(self.meta["hand_side"])
        self.include_stage1_wrist = bool(self.meta["include_stage1_wrist"])
        if stage_mode == "full" and not self.include_stage1_wrist:
            raise ValueError("stage_mode='full' requires scene_meta with include_stage1_wrist=True")
        if stage_mode == "stage2_only" and self.include_stage1_wrist:
            raise ValueError("stage_mode='stage2_only' requires fixed-wrist scene_stage2_meta.json (nu=20)")

        self.sim = ReorientPhysicsEnv(self.meta)
        self.dt = self.sim.dt
        self.episode_seconds = float(episode_seconds)
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.dr_level = float(dr_level)

        self.lo20 = np.maximum(self.sim.hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
        self.hi20 = np.minimum(self.sim.hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)
        self.rng = np.random.default_rng(0)
        self.reward_tracker = ReorientRewardTracker()
        self.tactile_dr = TactileProxyCalibrationDR()

        self.stage = 1 if stage_mode == "full" else 2
        self.lifted_once = stage_mode == "stage2_only"
        self.steps = 0
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.q_cmd20 = self.sim.open_q.copy()
        self.q_bias20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.wrist_target2 = np.array([STAGE1_PREAPPROACH_Z_M, 0.0], dtype=np.float64)
        self.stage1_phase = "approach"
        self.capture_dwell_steps = 0
        self.act_delay_steps = 0
        self.obs_delay_steps = 0
        self.act_queue: deque[np.ndarray] = deque()
        self.obs_meas_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.q_hist: deque[np.ndarray] = deque(maxlen=3)
        self._last_raw: dict[str, Any] = {}
        self.active_tool_geom: ToolGeometrySpec = NOMINAL_TOOL_GEOMETRY
        self.dr_info: dict[str, Any] = {}
        self.stats: dict[str, Any] = {}

    def _noisy_proprio(self, raw: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        q20 = raw["q_hand_rad"].copy()
        qd20 = self.sim.data.qvel[self.sim.native_hand_dof].copy()
        if self.dr_level > 0.0:
            q20 = q20 + self.q_bias20 + self.rng.normal(0.0, 0.004 * self.dr_level, size=20)
            qd20 = qd20 + self.rng.normal(0.0, 0.08 * self.dr_level, size=20)
        return q20, qd20

    def _priv_obs(self, raw: dict[str, Any], handoff: dict[str, Any]) -> np.ndarray:
        geom = self.active_tool_geom
        q_wxyz = raw["tool_quat_wxyz"]
        rot_t = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
        waist_world = raw["tool_pos_m"] + rot_t.apply(np.array([0.0, 0.0, geom.waist_z_m]))
        pos_rel = (waist_world - raw["palm_pos_m"]) / 0.25
        tool_z_w = rot_t.apply(np.array([0.0, 0.0, 1.0]))
        tip_z = float(raw["blade_tip_z_m"]) / 0.25
        axis_err_rad = math.radians(float(handoff["axis_err_deg"])) / math.pi
        pose_8 = np.concatenate([pos_rel, tool_z_w, [tip_z, axis_err_rad]])

        vel_6 = np.concatenate([raw["tool_lin_vel_mps"] / 0.5, raw["tool_ang_vel_rps"] / 5.0])

        f5 = raw["finger_forces_n"] / 5.0
        bp5 = raw["belly_pad_contact_mask"].astype(np.float64)
        waist_mm = geom.waist_z_m * 1000.0
        gz = 0.0 if handoff["grip_z_tool_mm"] is None else (float(handoff["grip_z_tool_mm"]) - waist_mm) / 40.0
        n_con = np.array(
            [
                min(int(raw["hand_tool_contacts"]), 10) / 10.0,
                min(int(raw["hand_table_contacts"]), 5) / 5.0,
                min(int(raw["tool_table_contacts"]), 5) / 5.0,
            ],
            dtype=np.float64,
        )
        con_14 = np.concatenate([f5, bp5, [gz], n_con])

        pad_rel_15 = ((raw["pad_world_m"] - waist_world[None, :]) / 0.10).ravel()

        dr = self.dr_info
        com_rel_pivot_mm = float(dr.get("com_z_mm", geom.nominal_com_z_m * 1000.0)) - geom.front_bulge_pivot_z_m * 1000.0
        # 13D privileged physical & 4-axis geometry DR vector (STRICTLY Critic-only — NEVER enters Actor!).
        dr_13 = np.array(
            [
                com_rel_pivot_mm / 20.0,
                float(dr.get("mass_kg", PH2_NOM_MASS_KG)) / PH2_NOM_MASS_KG - 1.0,
                float(dr.get("handle_mu_scale", 1.0)) - 1.0,
                float(dr.get("blade_mu_scale", 1.0)) - 1.0,
                float(dr.get("hand_mu_scale", 1.0)) - 1.0,
                float(dr.get("table_mu_scale", 1.0)) - 1.0,
                float(dr.get("kp_scale", 1.0)) - 1.0,
                float(dr.get("effort_scale", 1.0)) - 1.0,
                float(geom.handle_diam_scale) - 1.0,
                float(geom.handle_len_scale) - 1.0,
                float(geom.blade_diam_scale) - 1.0,
                float(geom.blade_len_scale) - 1.0,
                float(dr.get("inertia_jitter", 1.0)) - 1.0,
            ],
            dtype=np.float64,
        )

        priv = np.concatenate([pose_8, vel_6, con_14, pad_rel_15, dr_13])
        if priv.shape != (PRIV_OBS_DIM,):
            raise ValueError(f"Expected PRIV_OBS_DIM={PRIV_OBS_DIM}, got {priv.shape}")
        return np.clip(priv, -20.0, 20.0).astype(np.float32)

    def _lift_progress(self, wrist_q: np.ndarray) -> float:
        if not self.include_stage1_wrist or self.stage == 2:
            return 1.0
        if self.stage1_phase != "lift":
            return 0.0
        return float(np.clip(float(wrist_q[0]) / STAGE1_LIFT_Z_M, 0.0, 1.0))

    def _build_obs(self, raw: dict[str, Any], handoff: dict[str, Any]) -> np.ndarray:
        q20_m, qd20_m = self._noisy_proprio(raw)
        self.obs_meas_queue.append((q20_m, qd20_m))
        if len(self.obs_meas_queue) > self.obs_delay_steps + 1:
            self.obs_meas_queue.popleft()
        q20_obs, qd20_obs = self.obs_meas_queue[0]
        self.q_hist.append(q20_obs.copy())
        q_prev2 = self.q_hist[0]

        prop = build_pure_proprio_obs(
            q_meas20=q20_obs,
            qd_meas20=qd20_obs,
            q_cmd20=self.q_cmd20,
            q_prev2_meas20=q_prev2,
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            lo20=self.lo20,
            hi20=self.hi20,
            stage=self.stage,
            wrist_q_meas2=raw["wrist_q"],
            wrist_cmd2=self.sim.current_wrist_cmd,
            lift_progress=self._lift_progress(raw["wrist_q"]),
            ep_time_frac=float(self.steps) / max(float(self.max_steps), 1.0),
        )
        if self.obs_modality == OBS_MODALITY_WITH_TACTILE:
            tac24 = self.tactile_dr.observe(
                raw["touch_slot_normal_n"],
                raw["touch_slot_shear_n"],
                self.rng,
            )
            actor_obs = np.concatenate([prop, tac24])
        else:
            actor_obs = prop

        if actor_obs.shape != (self.policy_obs_dim,):
            raise ValueError(f"Expected policy_obs_dim={self.policy_obs_dim}, got {actor_obs.shape}")
        priv = self._priv_obs(raw, handoff)
        full = np.concatenate([actor_obs, priv])
        if full.shape != (self.critic_obs_dim,):
            raise ValueError(f"Expected critic_obs_dim={self.critic_obs_dim}, got {full.shape}")
        return full

    def _evaluate_handoff(self, raw: dict[str, Any]) -> dict[str, Any]:
        return evaluate_handoff_to_ph2(
            tool_quat_wxyz=raw["tool_quat_wxyz"],
            blade_tip_z_m=raw["blade_tip_z_m"],
            tool_lin_vel_mps=raw["tool_lin_vel_mps"],
            tool_ang_vel_rps=raw["tool_ang_vel_rps"],
            finger_forces_n=raw["finger_forces_n"],
            belly_pad_contact_mask=raw["belly_pad_contact_mask"],
            contact_z_tool_m=raw["belly_pad_contact_z_tool_m"],
            q20_cmd_rad=self.q_cmd20,
            hand_side=self.hand_side,
            source_side=self.hand_side,
            is_mirrored_copy=False,
            require_contact=True,
            tool_geom=self.active_tool_geom,
        )

    def _sample_lerp_range(self, lo: float, hi: float, nominal: float, dr: float) -> float:
        d = float(np.clip(dr, 0.0, 1.0))
        a = nominal - d * (nominal - lo)
        b = nominal + d * (hi - nominal)
        return float(self.rng.uniform(a, b))

    def reset(
        self,
        seed: int | None = None,
        *,
        dr_level: float | None = None,
        eval_bucket: str | None = None,
        tool_geom_override: ToolGeometrySpec | None = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        if dr_level is not None:
            self.dr_level = float(dr_level)
        bucket_name = self.eval_bucket if eval_bucket is None else eval_bucket
        if bucket_name is not None and bucket_name not in TOOL_SIZE_EVAL_BUCKETS:
            raise ValueError(f"Invalid eval_bucket={bucket_name!r}")

        dr = self.dr_level
        ranges = TOOL_GEOMETRY_DR_RANGES
        tool_geom = NOMINAL_TOOL_GEOMETRY
        mass_kg = PH2_NOM_MASS_KG
        inertia_jitter = 1.0
        handle_mu_scale = 1.0
        blade_mu_scale = 1.0
        hand_mu_scale = 1.0
        table_mu_scale = 1.0
        kp_scale = 1.0
        kd_scale = 1.0
        effort_scale = 1.0
        slew_scale = 1.0
        stage2_init_tilt_deg = 0.0
        tool_pos_m = None
        tool_quat_wxyz = None

        if tool_geom_override is not None:
            tool_geom = tool_geom_override
            com_z_m = tool_geom.nominal_com_z_m
        elif bucket_name is not None:
            bspec = TOOL_SIZE_EVAL_BUCKETS[bucket_name]
            tool_geom = bspec["geom"]
            mass_kg = float(bspec["mass_kg"])
            com_z_m = tool_geom.front_bulge_pivot_z_m + float(bspec["com_offset_from_pivot_m"]) * tool_geom.handle_len_scale
            handle_mu_scale = float(bspec["handle_mu_scale"])
            blade_mu_scale = float(bspec["blade_mu_scale"])
        elif dr > 0.0:
            tool_geom = ToolGeometrySpec(
                handle_diam_scale=self._sample_lerp_range(*ranges["handle_diam_scale"], 1.0, dr),
                handle_len_scale=self._sample_lerp_range(*ranges["handle_len_scale"], 1.0, dr),
                blade_diam_scale=self._sample_lerp_range(*ranges["blade_diam_scale"], 1.0, dr),
                blade_len_scale=self._sample_lerp_range(*ranges["blade_len_scale"], 1.0, dr),
            )
            mass_kg = self._sample_lerp_range(*ranges["mass_kg"], PH2_NOM_MASS_KG, dr)
            com_lo, com_hi = tool_geom.com_z_dr_range_m
            com_z_m = self._sample_lerp_range(com_lo, com_hi, tool_geom.nominal_com_z_m, dr)
            inertia_jitter = self._sample_lerp_range(*ranges["inertia_jitter"], 1.0, dr)
            handle_mu_scale = self._sample_lerp_range(*ranges["handle_friction_scale"], 1.0, dr)
            blade_mu_scale = self._sample_lerp_range(*ranges["blade_friction_scale"], 1.0, dr)
            hand_mu_scale = self._sample_lerp_range(*ranges["hand_friction_scale"], 1.0, dr)
            table_mu_scale = self._sample_lerp_range(*ranges["table_friction_scale"], 1.0, dr)
        else:
            com_z_m = tool_geom.nominal_com_z_m

        if dr > 0.0:
            # +-25% PD & actuator DR + encoder noise/bias + latency DR
            kp_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.25, 0.25), 0.70, 1.30))
            kd_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.25, 0.25), 0.70, 1.30))
            effort_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.25, 0.25), 0.70, 1.30))
            slew_scale = float(np.clip(1.0 + dr * self.rng.uniform(-0.25, 0.25), 0.70, 1.30))
            self.q_bias20 = self.rng.uniform(-0.005 * dr, 0.005 * dr, size=20)
            p_d2 = min(0.25, 0.20 * dr)
            p_d1 = min(0.45, 0.45 * dr)
            self.act_delay_steps = int(self.rng.choice([0, 1, 2], p=[max(0.0, 1.0 - p_d1 - p_d2), p_d1, p_d2]))
            self.obs_delay_steps = int(self.rng.random() < min(0.50, 0.45 * dr))
        else:
            self.q_bias20.fill(0.0)
            self.act_delay_steps = 0
            self.obs_delay_steps = 0

        self.active_tool_geom = tool_geom

        if self.stage_mode == "full":
            self.stage = 1
            self.lifted_once = False
            self.stage1_phase = "approach"
            self.capture_dwell_steps = 0
            init_q = self.sim.open_q.copy()
            init_w = np.array([STAGE1_PREAPPROACH_Z_M, 0.0], dtype=np.float64)
            self.wrist_target2 = init_w.copy()
            base_pos, base_rot = _flat_tool_pose(z_offset_m=0.001, tool_geom=tool_geom)
            if dr > 0.0:
                yaw_deg = float(self.rng.uniform(-10.0 * dr, 10.0 * dr))
                dx_m = float(self.rng.uniform(-0.006 * dr, 0.006 * dr))
                dy_m = float(self.rng.uniform(-0.006 * dr, 0.006 * dr))
                rot_dr = Rotation.from_euler("z", math.radians(yaw_deg)) * base_rot
                waist_w = np.array([dx_m, dy_m, base_pos[2]], dtype=np.float64)
                tool_pos_m = waist_w - rot_dr.apply(np.array([0.0, 0.0, tool_geom.waist_z_m], dtype=np.float64))
                tool_quat_wxyz = quat(rot_dr)
            else:
                tool_pos_m = base_pos
                tool_quat_wxyz = quat(base_rot)
        else:
            # Stage 2-only reorientation curriculum: spawn tilted/near-horizontal around scaled handle waist!
            self.stage = 2
            self.lifted_once = True
            self.stage1_phase = "stage2"
            self.capture_dwell_steps = 0
            init_q = self.sim.open_q.copy()
            init_w = None
            base_tool_pos = np.asarray(self.meta["tool_init_pos_m"], dtype=np.float64)
            waist_world = base_tool_pos + np.array([0.0, 0.0, 0.146], dtype=np.float64)
            tilt_mag_deg = float(self.rng.uniform(15.0, 15.0 + 50.0 * max(dr, 0.25)))
            tilt_sign = float(self.rng.choice([-1.0, 1.0]))
            stage2_init_tilt_deg = tilt_sign * tilt_mag_deg
            axial_roll_deg = float(self.rng.uniform(-180.0, 180.0))
            rot_s2 = Rotation.from_euler("y", math.radians(stage2_init_tilt_deg)) * Rotation.from_euler(
                "z", math.radians(axial_roll_deg)
            )
            tool_pos_m = waist_world - rot_s2.apply(np.array([0.0, 0.0, tool_geom.waist_z_m], dtype=np.float64))
            tool_quat_wxyz = quat(rot_s2)

        tactile_dr_summary = self.tactile_dr.reset(self.rng, dr) if self.obs_modality == OBS_MODALITY_WITH_TACTILE else {}

        self.dr_info = {
            "obs_modality": self.obs_modality,
            "eval_bucket": bucket_name or "random_dr",
            "dr_level": round(dr, 3),
            "handle_diam_scale": round(tool_geom.handle_diam_scale, 4),
            "handle_len_scale": round(tool_geom.handle_len_scale, 4),
            "blade_diam_scale": round(tool_geom.blade_diam_scale, 4),
            "blade_len_scale": round(tool_geom.blade_len_scale, 4),
            "tool_total_length_mm": round(tool_geom.total_length_m * 1000.0, 2),
            "com_z_mm": round(com_z_m * 1000.0, 2),
            "pivot_z_mm": round(tool_geom.front_bulge_pivot_z_m * 1000.0, 2),
            "mass_kg": round(mass_kg, 4),
            "inertia_jitter": round(inertia_jitter, 3),
            "handle_mu_scale": round(handle_mu_scale, 3),
            "blade_mu_scale": round(blade_mu_scale, 3),
            "hand_mu_scale": round(hand_mu_scale, 3),
            "table_mu_scale": round(table_mu_scale, 3),
            "mu_scale": round(handle_mu_scale, 3),  # backwards-compatible alias
            "kp_scale": round(kp_scale, 3),
            "kd_scale": round(kd_scale, 3),
            "effort_scale": round(effort_scale, 3),
            "slew_scale": round(slew_scale, 3),
            "stage2_init_tilt_deg": round(stage2_init_tilt_deg, 2),
            "act_delay_steps": self.act_delay_steps,
            "obs_delay_steps": self.obs_delay_steps,
            **tactile_dr_summary,
        }

        raw = self.sim.reset(
            hand_q=init_q,
            wrist_q=init_w,
            tool_pos_m=tool_pos_m,
            tool_quat_wxyz=tool_quat_wxyz,
            tool_geom=tool_geom,
            com_z_m=com_z_m,
            mass_kg=mass_kg,
            inertia_jitter=inertia_jitter,
            handle_mu_scale=handle_mu_scale,
            blade_mu_scale=blade_mu_scale,
            hand_mu_scale=hand_mu_scale,
            table_mu_scale=table_mu_scale,
            kp_scale=kp_scale,
            kd_scale=kd_scale,
            effort_scale=effort_scale,
            slew_scale=slew_scale,
        )

        self._last_raw = raw
        self.steps = 0
        self.res20.fill(0.0)
        self.prev_act20.fill(0.0)
        self.prev_prev_act20.fill(0.0)
        self.q_cmd20 = init_q.copy()
        self.act_queue = deque([init_q.copy() for _ in range(self.act_delay_steps + 1)])
        q20_m, qd20_m = self._noisy_proprio(raw)
        self.obs_meas_queue = deque([(q20_m, qd20_m) for _ in range(self.obs_delay_steps + 1)])
        self.q_hist = deque([q20_m.copy(), q20_m.copy(), q20_m.copy()], maxlen=3)

        rot0 = Rotation.from_quat(
            [raw["tool_quat_wxyz"][1], raw["tool_quat_wxyz"][2], raw["tool_quat_wxyz"][3], raw["tool_quat_wxyz"][0]]
        )
        cos0 = float(np.dot(rot0.apply([0.0, 0.0, -1.0]), [0.0, 0.0, -1.0]))
        self.reward_tracker.reset(init_tool_z_m=float(raw["tool_pos_m"][2]), init_cos_align=cos0)
        self.stats = {
            "max_f_n": 0.0,
            "steps_le_4N": 0,
            "reached_stage2": self.stage == 2,
            "min_axis_err_deg": 180.0,
            "max_hold_steps": 0,
            "dr_info": dict(self.dr_info),
        }
        handoff = self._evaluate_handoff(raw)
        return self._build_obs(raw, handoff)

    def _update_stage1_wrist_schedule(
        self,
        wrist_q_meas: np.ndarray,
        q_cmd20: np.ndarray,
        q_meas20: np.ndarray,
    ) -> np.ndarray | None:
        """Pure-proprioception Stage 1 lift schedule (ZERO privileged contact oracles, zero wrist_yaw)."""
        if not self.include_stage1_wrist or self.stage == 2:
            return None

        wz = float(wrist_q_meas[0])
        wp = float(wrist_q_meas[1])

        if self.stage1_phase == "approach":
            self.wrist_target2 = np.array([0.0, 0.0], dtype=np.float64)
            if wz <= 0.008:
                self.stage1_phase = "capture"
        elif self.stage1_phase == "capture":
            self.wrist_target2 = np.array([0.0, 0.0], dtype=np.float64)
            self.capture_dwell_steps += 1
            grip_track_err = float(np.linalg.norm(q_cmd20[:16] - q_meas20[:16]))
            if (
                self.capture_dwell_steps >= STAGE1_MIN_CAPTURE_DWELL_STEPS
                and grip_track_err >= STAGE1_GRIP_TRACKING_ERR_RAD
            ) or self.capture_dwell_steps >= STAGE1_MAX_CAPTURE_DWELL_STEPS:
                self.stage1_phase = "lift"
        elif self.stage1_phase == "lift":
            self.wrist_target2 = np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD], dtype=np.float64)
            if wz >= 0.12:
                self.lifted_once = True
            if wz >= STAGE1_LIFT_Z_M - 0.005 and wp >= STAGE1_PITCH_DELTA_RAD - 0.03:
                self.stage = 2
                self.stage1_phase = "stage2"
                self.stats["reached_stage2"] = True
                return None

        return self.wrist_target2.copy()

    def step(self, action20: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action20, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)

        # 1. Update pure-proprioception Stage 1 wrist schedule & `self.stage` BEFORE computing blended `q_ref`!
        raw_prev = self._last_raw
        q_meas_prev = self.obs_meas_queue[0][0]
        w_target = self._update_stage1_wrist_schedule(raw_prev["wrist_q"], self.q_cmd20, q_meas_prev)
        lift_prog = self._lift_progress(raw_prev["wrist_q"])
        q_ref = compute_blended_q_ref(self.sim.stage1_q, self.sim.stage2_q, lift_prog)

        q_des20, self.res20 = compute_sdk2_action_target_20(
            act,
            q_ref20=q_ref,
            res20_state=self.res20,
            urdf_lo20=self.sim.hand.limits[:, 0],
            urdf_hi20=self.sim.hand.limits[:, 1],
        )
        self.act_queue.append(q_des20)
        q_applied20 = self.act_queue.popleft()
        self.q_cmd20 = q_des20.copy()

        raw = self.sim.step(q_applied20, wrist_target_2d=w_target, stage=self.stage)
        self._last_raw = raw
        self.steps += 1

        handoff = self._evaluate_handoff(raw)
        rot_t = Rotation.from_quat(
            [raw["tool_quat_wxyz"][1], raw["tool_quat_wxyz"][2], raw["tool_quat_wxyz"][3], raw["tool_quat_wxyz"][0]]
        )
        cos_align = float(np.dot(rot_t.apply([0.0, 0.0, -1.0]), [0.0, 0.0, -1.0]))

        is_last = self.steps >= self.max_steps
        rem_frac = max(0.0, float(self.max_steps - self.steps) / max(float(self.max_steps), 1.0))
        reward, terminated, success, reason = self.reward_tracker.compute(
            stage=self.stage,
            tool_z_m=float(raw["tool_pos_m"][2]),
            cos_align=cos_align,
            handoff=handoff,
            finger_forces_n=raw["finger_forces_n"],
            hand_tool_contacts=int(raw["hand_tool_contacts"]),
            hand_table_contacts=int(raw["hand_table_contacts"]),
            tool_table_contacts=int(raw["tool_table_contacts"]),
            act20=act,
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            all_finite=bool(raw["all_finite"]),
            lifted_once=self.lifted_once,
            is_last_step=is_last,
            remaining_frac=rem_frac,
            grip_center_mm=self.active_tool_geom.waist_z_m * 1000.0,
        )

        truncated = bool((not terminated) and is_last)
        if truncated and reason == "running":
            reason = "timeout"

        forces_raw = np.asarray(raw["finger_forces_n"], dtype=np.float64)
        if not np.isfinite(forces_raw).all():
            self.stats["max_f_n"] = float("nan")
        else:
            max_f = float(np.max(forces_raw))
            if math.isfinite(self.stats["max_f_n"]) and max_f > self.stats["max_f_n"]:
                self.stats["max_f_n"] = max_f
            if max_f <= 4.0:
                self.stats["steps_le_4N"] += 1
        ax_err = float(handoff["axis_err_deg"])
        if not math.isfinite(ax_err):
            self.stats["min_axis_err_deg"] = float("nan")
        elif math.isfinite(self.stats["min_axis_err_deg"]) and ax_err < self.stats["min_axis_err_deg"]:
            self.stats["min_axis_err_deg"] = ax_err
        self.stats["max_hold_steps"] = max(self.stats["max_hold_steps"], int(self.reward_tracker.hold_steps))

        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act.copy()
        obs = self._build_obs(raw, handoff)

        info: dict[str, Any] = {}
        if terminated or truncated or full_info:
            info = {
                "success": bool(success),
                "reason": reason,
                "stage": int(self.stage),
                "stage1_phase": self.stage1_phase,
                "reached_stage2": bool(self.stats["reached_stage2"]),
                "time_s": round(float(raw["time_s"]), 3),
                "axis_err_deg": float(handoff["axis_err_deg"]),
                "min_axis_err_deg": round(float(self.stats["min_axis_err_deg"]), 3),
                "grip_z_tool_mm": handoff["grip_z_tool_mm"],
                "grip_band_mm": handoff["grip_band_mm"],
                "belly_pad_digits": int(handoff["belly_pad_digits"]),
                "blade_tip_z_mm": float(handoff["blade_tip_z_mm"]),
                "max_f_n": round(float(self.stats["max_f_n"]), 3),
                "pct_le_4N": round(float(self.stats["steps_le_4N"]) / max(self.steps, 1), 4),
                "max_hold_steps": int(self.stats["max_hold_steps"]),
                "handoff_ready": bool(handoff["handoff_ready"]),
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "dr_level": round(self.dr_level, 3),
                "dr_info": dict(self.dr_info),
            }
        return obs, float(reward), terminated, truncated, info
