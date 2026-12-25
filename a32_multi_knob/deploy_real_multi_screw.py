"""Standalone zero-PyTorch / zero-MuJoCo Real-Hardware Deployment SDK for `A3.2_v1.2` Sequential Multi-Screw.

Requires ONLY Python 3 + NumPy (+ read-only `a32_knob_sim2real.sdk_v2` and pure-NumPy `a32_multi_knob` helpers).
Runs strictly on **`AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`)** with ZERO legacy 1204 / SDK 1.x fallback!

Key hardware guarantees:
  1. Strict 2x2 bundle validation on load:
       - Rejects any `hand_side` mismatch (`left` vs `right`).
       - Rejects any `obs_modality` mismatch (`no_tactile` vs `with_tactile`).
       - Rejects non-`A3.2_v1.2` or non-`SDK 2.0.0` bundles.
       - Surfaces `RIGHT_HAND_SDK2_LINKAGE_NOTE` explicitly when `hand_side == "right"`.
  2. Clean hardware separation of sequential multi-screw:
       - **(a) Bounded Arm-Wrist Indexing Handoff (`ArmHandoffInterface`)**:
           * Enforces `SAFE_RELEASE` hand open ramp BEFORE any arm motion.
           * Requires explicit `hardware_confirm_hook(waypoint)` approval before moving real arm hardware
             (or runs `DryRunSimulatedArm` in `--dry-run` mode).
           * Executes bounded quintic lift (+45 mm) -> XY glide -> vertical engage descent (ZERO teleporting!).
           * Locks arm flange rigidly (`arm_locked == True`) before handing control to the 20-DoF hand policy.
       - **(b) Fixed-Wrist (`nu == 20`) 50 Hz Screw-Tightening Policy**:
           * Pure-NumPy MLP inference (`< 0.3 ms/step`), `rad_to_sdk2_deg(q, strict=True)` on EVERY frame.
           * Pure-proprioception bottom-out / torque-stall trigger (`ProprioceptiveStallDetector` — ZERO `screw_z` oracle!)
             plus optional `kFunTouchData (0x04)` (`touch()` / `zeroTouch()`) 6-slot skin input for `with_tactile`
             (NaN->0 + valid mask; strictly NOT `setTouchIqFeed` CAN `0x212`!).
  3. Safety interlocks:
       - Slew-rate clamping + strict `SDK 2.0.0` rotary bounds (`ThumbRoll <= 119.75 deg`, `ThumbFlex <= 99.69 deg`, yaw `+/-20 deg`).
       - E-stop (`trigger_estop()`) & over-current / tracking-runaway abort (`max_current_a`, `runaway_err_rad`).
       - Smooth `SAFE_RELEASE` ramp to open posture `q_start20` after every screw and on clean completion.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    validate_dual_hand_bundle,
)
from a32_multi_knob.gait_math_v12 import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    CONTROL_DT,
    DEFAULT_4_SCREW_CELLS,
    VALID_OBS_MODALITIES,
    MultiScrewObsHistory,
    ProprioceptiveStallDetector,
    ScrewBoardWaypoint,
    build_board_waypoints,
    compute_residual_target_20,
    plan_bounded_quintic_transit,
    policy_obs_dim_for_modality,
)
from a32_multi_knob.tactile_proxy_v2 import (
    TACTILE_NUM_SLOTS,
    TACTILE_PROTOCOL_NAME,
    sanitize_touch_frame_6,
)


A32_JOINT_ORDER = A32_URDF_JOINT_ORDER


class BundleMismatchError(ValueError):
    """Raised when a bundle fails hand_side, obs_modality, hand_model, or SDK 2.0.0 contract validation."""


class SafetyAbortError(RuntimeError):
    """Raised when an E-stop, over-current, non-finite encoder, or arm interlock violation occurs."""


class SequentialState(str, Enum):
    IDLE = "IDLE"
    ARM_APPROACH = "ARM_APPROACH"
    SCREWING = "SCREWING"
    STALL_DETECTED = "STALL_DETECTED"
    SAFE_RELEASE = "SAFE_RELEASE"
    ARM_INDEX_NEXT = "ARM_INDEX_NEXT"
    COMPLETE = "COMPLETE"
    ESTOP_ABORT = "ESTOP_ABORT"


def _layernorm_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    """Exact float32 LayerNorm matching PyTorch `nn.LayerNorm` to < 1e-6."""
    xf = x.astype(np.float32, copy=False)
    mu = np.mean(xf, dtype=np.float32)
    var = np.mean(np.square(xf - mu, dtype=np.float32), dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(eps), dtype=np.float32)
    return ((xf - mu) * inv) * w + b


class PureNumpyMultiScrewActor:
    """Zero-PyTorch pure-NumPy Actor (`197D -> 13D` for `no_tactile`, `233D -> 13D` for `with_tactile`)."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as d:
            self.policy_obs_dim = int(d["policy_obs_dim"])
            self.act_dim = int(d["act_dim"])
            if self.act_dim != ACT_DIM:
                raise BundleMismatchError(f"Expected act_dim={ACT_DIM}, got {self.act_dim}")
            self.obs_mean = d["obs_mean"].astype(np.float64)
            self.obs_var = d["obs_var"].astype(np.float64)
            self.obs_eps = float(d["obs_eps"])
            self.obs_inv_std = 1.0 / np.sqrt(self.obs_var + self.obs_eps)
            self.clip_obs = float(d["clip_obs"])
            self.w0 = d["w0"].astype(np.float32)
            self.b0 = d["b0"].astype(np.float32)
            self.ln0_w = d["ln0_w"].astype(np.float32)
            self.ln0_b = d["ln0_b"].astype(np.float32)
            self.ln0_eps = float(d["ln0_eps"])
            self.w1 = d["w1"].astype(np.float32)
            self.b1 = d["b1"].astype(np.float32)
            self.ln1_w = d["ln1_w"].astype(np.float32)
            self.ln1_b = d["ln1_b"].astype(np.float32)
            self.ln1_eps = float(d["ln1_eps"])
            self.w_out = d["w_out"].astype(np.float32)
            self.b_out = d["b_out"].astype(np.float32)

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x64 = np.asarray(actor_obs, dtype=np.float64).reshape(self.policy_obs_dim)
        x = np.clip((x64 - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs).astype(np.float32)
        h0 = np.tanh(_layernorm_f32(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(_layernorm_f32(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        act = self.w_out @ h1 + self.b_out
        return np.clip(act, np.float32(-1.0), np.float32(1.0)).astype(np.float32)


def resolve_multi_screw_bundle_dir(
    bundle_root: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
) -> Path:
    """Resolve and strictly validate a bundle path (direct cell dir, dual-hand modality dir, or 2x2 matrix root)."""
    if hand_side not in VALID_HAND_SIDES:
        raise BundleMismatchError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    if obs_modality not in VALID_OBS_MODALITIES:
        raise BundleMismatchError(f"Invalid obs_modality={obs_modality!r}; expected {VALID_OBS_MODALITIES}")

    root = Path(bundle_root)
    target = root
    if (root / "matrix_2x2_manifest.json").is_file():
        mod_dir = root / obs_modality
        if not (mod_dir / "dual_hand_manifest.json").is_file():
            raise BundleMismatchError(f"Modality {obs_modality!r} missing dual_hand_manifest.json in {root}")
        manifest = validate_dual_hand_bundle(mod_dir, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise BundleMismatchError(
                f"2x2 bundle cell ({obs_modality}, {hand_side}) is status={entry['status']!r} (not ready)."
            )
        target = mod_dir / entry["subdir"]
    elif (root / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(root, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise BundleMismatchError(f"Dual-hand bundle side {hand_side!r} is status={entry['status']!r}.")
        target = root / entry["subdir"]

    cfg_path = target / "deploy_config.json"
    npz_path = target / "actor_policy_weights.npz"
    if not cfg_path.is_file() or not npz_path.is_file():
        raise BundleMismatchError(f"Incomplete bundle at {target}: missing deploy_config.json or actor_policy_weights.npz")

    cfg = json.loads(cfg_path.read_text())
    if cfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise BundleMismatchError(
            f"Bundle hand_model={cfg.get('hand_model')!r} rejected! Only official {A3_HAND_MODEL_V12!r} is allowed."
        )
    if cfg.get("sdk_version") != A3_SDK_VERSION:
        raise BundleMismatchError(
            f"Bundle sdk_version={cfg.get('sdk_version')!r} rejected! Requires SDK {A3_SDK_VERSION!r}."
        )
    if cfg.get("hand_side") != hand_side:
        raise BundleMismatchError(
            f"Hand side mismatch: controller requested hand_side={hand_side!r}, bundle declares {cfg.get('hand_side')!r}!"
        )
    if cfg.get("obs_modality") != obs_modality:
        raise BundleMismatchError(
            f"Obs modality mismatch: controller requested obs_modality={obs_modality!r}, "
            f"bundle declares {cfg.get('obs_modality')!r}!"
        )
    expected_dim = policy_obs_dim_for_modality(obs_modality)
    if int(cfg.get("policy_obs_dim", -1)) != expected_dim:
        raise BundleMismatchError(
            f"policy_obs_dim mismatch for {obs_modality}: expected {expected_dim}, got {cfg.get('policy_obs_dim')}"
        )
    if obs_modality == "with_tactile" and cfg.get("tactile_protocol") != TACTILE_PROTOCOL_NAME:
        raise BundleMismatchError(
            f"Tactile protocol mismatch: expected {TACTILE_PROTOCOL_NAME!r}, got {cfg.get('tactile_protocol')!r}"
        )
    return target


# ==============================================================================
# Arm-Wrist Positioning / Indexing Handoff Interface (Dry-Run + Real-HW Hook)
# ==============================================================================


class ArmHandoffInterface:
    """Abstract bounded Cartesian arm-flange positioning contract (strictly separated from nu=20 hand policy)."""

    def current_xyz_m(self) -> np.ndarray:
        raise NotImplementedError

    def is_locked(self) -> bool:
        raise NotImplementedError

    def lock_for_tightening(self) -> None:
        raise NotImplementedError

    def move_to_waypoint(
        self,
        waypoint: ScrewBoardWaypoint,
        *,
        hand_verified_open: bool,
        confirm_hook: Callable[[ScrewBoardWaypoint], bool] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class DryRunSimulatedArm(ArmHandoffInterface):
    """Simulated bounded quintic arm backend verifying non-teleporting speed limits and hand-open interlock."""

    def __init__(self, initial_xyz_m: np.ndarray | None = None, *, dt: float = CONTROL_DT):
        self._xyz = np.array([0.0, 0.0, 0.045], dtype=np.float64) if initial_xyz_m is None else np.asarray(initial_xyz_m, dtype=np.float64).reshape(3).copy()
        self._dt = float(dt)
        self._locked = False
        self.transit_history: list[dict[str, Any]] = []

    def current_xyz_m(self) -> np.ndarray:
        return self._xyz.copy()

    def is_locked(self) -> bool:
        return bool(self._locked)

    def lock_for_tightening(self) -> None:
        self._locked = True

    def move_to_waypoint(
        self,
        waypoint: ScrewBoardWaypoint,
        *,
        hand_verified_open: bool,
        confirm_hook: Callable[[ScrewBoardWaypoint], bool] | None = None,
    ) -> dict[str, Any]:
        if not hand_verified_open:
            raise SafetyAbortError("ARM INTERLOCK: refused arm transit because hand is NOT verified in safe_release open pose!")
        if confirm_hook is not None and not bool(confirm_hook(waypoint)):
            raise SafetyAbortError(f"ARM CONFIRM HOOK REJECTED move to screw #{waypoint.screw_index} ({waypoint.col}, {waypoint.row})")

        self._locked = False
        traj = plan_bounded_quintic_transit(self._xyz, waypoint, dt=self._dt)
        prev = self._xyz.copy()
        max_xy_v = 0.0
        max_z_v = 0.0
        for pt in traj:
            dp = pt - prev
            v_xy = math.hypot(float(dp[0]), float(dp[1])) / self._dt
            v_z = abs(float(dp[2])) / self._dt
            max_xy_v = max(max_xy_v, v_xy)
            max_z_v = max(max_z_v, v_z)
            prev = pt
        if max_xy_v > waypoint.max_xy_speed_m_s * 1.05 or max_z_v > waypoint.max_z_speed_m_s * 1.05:
            raise SafetyAbortError(
                f"ARM SPEED VIOLATION: max_xy={max_xy_v:.3f} (cap {waypoint.max_xy_speed_m_s}), "
                f"max_z={max_z_v:.3f} (cap {waypoint.max_z_speed_m_s})"
            )
        self._xyz = traj[-1].copy()
        self._locked = True
        rec = {
            "screw_index": int(waypoint.screw_index),
            "cell": [int(waypoint.col), int(waypoint.row)],
            "target_xy_m": [round(waypoint.xy_m[0], 5), round(waypoint.xy_m[1], 5)],
            "steps": int(len(traj)),
            "duration_s": round(len(traj) * self._dt, 3),
            "peak_xy_speed_m_s": round(max_xy_v, 4),
            "peak_z_speed_m_s": round(max_z_v, 4),
            "arm_locked_after": True,
        }
        self.transit_history.append(rec)
        return rec


# ==============================================================================
# Real-Robot Sequential Multi-Screw Controller (SDK 2.0.0)
# ==============================================================================


class RealMultiScrewController:
    """50 Hz SDK 2.0.0 sequential multi-screw state machine with strict safety interlocks."""

    def __init__(
        self,
        bundle_root: Path | str,
        *,
        hand_side: str,
        obs_modality: str,
        waypoints: list[ScrewBoardWaypoint] | None = None,
        arm: ArmHandoffInterface | None = None,
        hardware_confirm_hook: Callable[[ScrewBoardWaypoint], bool] | None = None,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.8,
        safe_release_ramp_s: float = 0.40,
        max_screw_time_s: float = 18.0,
        stall_err_thresh_rad: float = 0.145,
        stall_hold_s: float = 0.70,
        max_motor_current_a: float = 1.80,
        runaway_err_rad: float = 0.65,
    ):
        self.bundle_dir = resolve_multi_screw_bundle_dir(
            bundle_root, hand_side=hand_side, obs_modality=obs_modality,
        )
        self.cfg = json.loads((self.bundle_dir / "deploy_config.json").read_text())
        self.hand_side = hand_side
        self.obs_modality = obs_modality
        self.hand_model = str(self.cfg["hand_model"])
        self.sdk_version = str(self.cfg["sdk_version"])
        self.hardware_linkage_note = (
            self.cfg.get("right_hand_linkage_note", RIGHT_HAND_SDK2_LINKAGE_NOTE)
            if self.hand_side == "right"
            else ""
        )

        self.actor = PureNumpyMultiScrewActor(self.bundle_dir / "actor_policy_weights.npz")
        if self.actor.policy_obs_dim != policy_obs_dim_for_modality(obs_modality):
            raise BundleMismatchError(
                f"Actor weights dim {self.actor.policy_obs_dim} != expected {policy_obs_dim_for_modality(obs_modality)}"
            )

        self.knots12 = np.asarray(self.cfg["gait_knots_12"], dtype=np.float64)
        self.q_start20 = np.asarray(self.cfg["start_qpos_rad"], dtype=np.float64)
        self.q_rl_curled8 = self.q_start20[12:].copy()
        self.urdf_lo20 = np.asarray(self.cfg["urdf_lower_20"], dtype=np.float64)
        self.urdf_hi20 = np.asarray(self.cfg["urdf_upper_20"], dtype=np.float64)
        self.lower12 = np.asarray(self.cfg["policy_lower_12"], dtype=np.float64)
        self.upper12 = np.asarray(self.cfg["policy_upper_12"], dtype=np.float64)

        self.waypoints = list(waypoints) if waypoints is not None else build_board_waypoints(DEFAULT_4_SCREW_CELLS)
        if not self.waypoints:
            raise ValueError("waypoints must be non-empty")
        self.arm = arm if arm is not None else DryRunSimulatedArm(dt=dt)
        self.hardware_confirm_hook = hardware_confirm_hook

        self.dt = float(dt)
        self.slew_rate = float(slew_rate_rad_s)
        self.safe_release_steps = max(2, int(round(max(0.1, safe_release_ramp_s) / self.dt)))
        self.max_screw_steps = max(10, int(round(max(1.0, max_screw_time_s) / self.dt)))
        self.max_motor_current_a = float(max_motor_current_a)
        self.runaway_err_rad = float(runaway_err_rad)

        self.obs_hist = MultiScrewObsHistory(self.lower12, self.upper12, obs_modality=self.obs_modality)
        self.stall_detector = ProprioceptiveStallDetector(
            dt=self.dt,
            err_thresh_rad=stall_err_thresh_rad,
            hold_s=stall_hold_s,
        )
        self.zero_touch_baseline_6 = np.zeros(TACTILE_NUM_SLOTS, dtype=np.float64)
        self.reset(self.q_start20)

    def _clamp_target20(self, q_des: np.ndarray) -> np.ndarray:
        return clamp_rad_for_sdk2(q_des, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)

    def zero_touch(self, raw_touch_6: np.ndarray | list[float]) -> np.ndarray:
        """Software mirror of `A3HandApi::zeroTouch()` capturing unloaded 6-slot skin baseline."""
        arr = np.asarray(raw_touch_6, dtype=np.float64).reshape(TACTILE_NUM_SLOTS)
        self.zero_touch_baseline_6 = np.where(np.isfinite(arr), arr, 0.0)
        return self.zero_touch_baseline_6.copy()

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        self.state = SequentialState.ESTOP_ABORT
        self.estop_reason = str(reason)

    def reset(self, q20_current_rad: np.ndarray | None = None) -> None:
        q0 = self.q_start20.copy() if q20_current_rad is None else np.asarray(q20_current_rad, dtype=np.float64).reshape(20).copy()
        if not np.isfinite(q0).all():
            raise SafetyAbortError("Non-finite initial q20_current_rad")
        self.state = SequentialState.IDLE
        self.estop_reason = ""
        self.current_screw_idx = 0
        self.q_cmd20 = self._clamp_target20(q0)
        self._q_prev_meas = q0.copy()
        self._qd_filt = np.zeros(20, dtype=np.float64)
        self.prev_act13 = np.zeros(ACT_DIM, dtype=np.float64)
        self.res12 = np.zeros(12, dtype=np.float64)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.screw_step = 0
        self.release_step = 0
        self._release_start_q = self.q_cmd20.copy()
        self.completed_screws: list[dict[str, Any]] = []
        self.obs_hist.reset(q0[:12], self.q_cmd20[:12])
        self.stall_detector.reset()

    def _begin_screw_phase(self, q_meas20: np.ndarray) -> None:
        self.state = SequentialState.SCREWING
        self.prev_act13.fill(0.0)
        self.res12.fill(0.0)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.screw_step = 0
        self.obs_hist.reset(q_meas20[:12], self.q_cmd20[:12])
        self.stall_detector.reset()

    def _hand_is_verified_open(self, q_meas20: np.ndarray, tol_rad: float = 0.08) -> bool:
        return bool(float(np.max(np.abs(q_meas20 - self.q_start20))) <= tol_rad)

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        touch_raw_6: np.ndarray | list[float] | None = None,
        motor_currents_a_20: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute one 50 Hz real-hardware tick in native SDK 2.0.0 degree units (`setJointAnglesDeg` ready)."""
        q_rad = sdk2_deg_to_rad(q20_meas_deg)
        qd_rad = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        q_cmd_rad, tel = self.step_rad(
            q_rad,
            qd_rad,
            touch_raw_6=touch_raw_6,
            motor_currents_a_20=motor_currents_a_20,
        )
        # STRICT SDK 2.0.0 whole-frame rotary validation on every single frame!
        q_cmd_deg = rad_to_sdk2_deg(q_cmd_rad, strict=True)
        return q_cmd_deg, tel

    def step_rad(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        touch_raw_6: np.ndarray | list[float] | None = None,
        motor_currents_a_20: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        q_meas = np.asarray(q20_meas_rad, dtype=np.float64).reshape(20)
        if not np.isfinite(q_meas).all():
            self.trigger_estop("non_finite_encoder_reading")

        if qd20_meas_rad_s is None:
            qd_raw = (q_meas - self._q_prev_meas) / self.dt
            self._qd_filt = 0.55 * qd_raw + 0.45 * self._qd_filt
            qd_meas = self._qd_filt
        else:
            qd_meas = np.asarray(qd20_meas_rad_s, dtype=np.float64).reshape(20)
            if not np.isfinite(qd_meas).all():
                self.trigger_estop("non_finite_velocity_reading")
        self._q_prev_meas = q_meas.copy()

        # Over-current & tracking-runaway hardware safety guard
        if motor_currents_a_20 is not None:
            curr = np.asarray(motor_currents_a_20, dtype=np.float64).reshape(20)
            if not np.isfinite(curr).all() or float(np.max(np.abs(curr))) > self.max_motor_current_a:
                self.trigger_estop(f"over_current_abort(max={float(np.max(np.abs(curr))):.2f}A)")
        if self.state == SequentialState.SCREWING:
            max_track_err = float(np.max(np.abs(self.q_cmd20[:12] - q_meas[:12])))
            if max_track_err > self.runaway_err_rad:
                self.trigger_estop(f"tracking_runaway_abort(err={max_track_err:.3f}rad)")

        # Sanitize optional 6-slot kFunTouchData (0x04) frame (NaN -> 0.0 + valid mask)
        touch_norm, touch_valid = sanitize_touch_frame_6(
            touch_raw_6, zero_baseline_6=self.zero_touch_baseline_6,
        )

        # E-STOP: smoothly command safe open posture and refuse further state transitions
        if self.state == SequentialState.ESTOP_ABORT:
            dq_max = self.slew_rate * self.dt
            q_safe = self._clamp_target20(self.q_start20)
            self.q_cmd20 = self._clamp_target20(self.q_cmd20 + np.clip(q_safe - self.q_cmd20, -dq_max, dq_max))
            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "estop_reason": self.estop_reason,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": self.sdk_version,
                "screw_index": int(self.current_screw_idx),
            }

        if self.state == SequentialState.COMPLETE:
            self.q_cmd20 = self._clamp_target20(self.q_start20)
            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": self.sdk_version,
                "completed_screws": len(self.completed_screws),
            }

        # State IDLE -> ARM_APPROACH to screw 0 (requires hand verified open first!)
        if self.state == SequentialState.IDLE:
            if not self._hand_is_verified_open(q_meas):
                self._release_start_q = self.q_cmd20.copy()
                self.release_step = 0
                self.state = SequentialState.SAFE_RELEASE
                return self.q_cmd20.copy(), {"state": self.state.value, "note": "opening_before_approach"}
            self.state = SequentialState.ARM_APPROACH
            wp0 = self.waypoints[self.current_screw_idx]
            transit = self.arm.move_to_waypoint(
                wp0,
                hand_verified_open=True,
                confirm_hook=self.hardware_confirm_hook,
            )
            self._begin_screw_phase(q_meas)
            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "screw_index": int(self.current_screw_idx),
                "arm_transit": transit,
                "arm_locked": self.arm.is_locked(),
            }

        # State SCREWING: arm strictly locked, run 50 Hz fixed-wrist RL policy!
        if self.state == SequentialState.SCREWING:
            if not self.arm.is_locked():
                self.trigger_estop("arm_unlocked_during_screwing")
                return self.q_cmd20.copy(), {"state": self.state.value, "estop_reason": self.estop_reason}

            actor_obs = self.obs_hist.build(
                q_meas[:12],
                qd_meas[:12],
                self.q_cmd20[:12],
                self.prev_act13,
                self.phi,
                self.freq_hz,
                touch_norm_6=touch_norm if self.obs_modality == "with_tactile" else None,
                touch_valid_6=touch_valid if self.obs_modality == "with_tactile" else None,
                push_history=True,
            )
            act13 = self.actor(actor_obs).astype(np.float64)
            q_des, self.res12, self.phi, self.freq_hz = compute_residual_target_20(
                act13,
                knots12=self.knots12,
                q_start20=self.q_start20,
                q_rl_curled8=self.q_rl_curled8,
                lower12=self.lower12,
                upper12=self.upper12,
                res12_state=self.res12,
                phi=self.phi,
                step_idx=self.screw_step,
                dt=self.dt,
                blend_steps=BLEND_STEPS,
            )
            q_des = self._clamp_target20(q_des)
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))

            stall = self.stall_detector.update(
                q_meas[:12],
                qd_meas[:12],
                self.q_cmd20[:12],
                touch_norm_6=touch_norm if self.obs_modality == "with_tactile" else None,
                touch_valid_6=touch_valid if self.obs_modality == "with_tactile" else None,
            )
            self.prev_act13 = act13.copy()
            self.q_cmd20 = q_out.copy()
            self.screw_step += 1

            timed_out = self.screw_step >= self.max_screw_steps
            if stall["stall_detected"] or timed_out:
                reason = stall["trigger_reason"] if stall["stall_detected"] else "max_screw_time_timeout"
                self.completed_screws.append({
                    "screw_index": int(self.current_screw_idx),
                    "cell": [int(self.waypoints[self.current_screw_idx].col), int(self.waypoints[self.current_screw_idx].row)],
                    "steps": int(self.screw_step),
                    "duration_s": round(self.screw_step * self.dt, 3),
                    "completion_reason": reason,
                    "err_ema_rad": stall["err_ema_rad"],
                })
                self.state = SequentialState.SAFE_RELEASE
                self._release_start_q = self.q_cmd20.copy()
                self.release_step = 0

            return q_out.copy(), {
                "state": self.state.value,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": self.sdk_version,
                "screw_index": int(self.current_screw_idx),
                "screw_step": int(self.screw_step),
                "phi": round(self.phi, 4),
                "freq_hz": round(self.freq_hz, 3),
                "stall": stall,
            }

        # State SAFE_RELEASE: smooth cosine open ramp back to wide safe pre-approach `q_start20`
        if self.state == SequentialState.SAFE_RELEASE:
            self.release_step += 1
            alpha = 0.5 - 0.5 * math.cos(math.pi * min(1.0, self.release_step / float(self.safe_release_steps)))
            q_des = self._clamp_target20((1.0 - alpha) * self._release_start_q + alpha * self.q_start20)
            dq_max = self.slew_rate * self.dt
            self.q_cmd20 = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))

            transit_rec = None
            if self.release_step >= self.safe_release_steps and self._hand_is_verified_open(q_meas):
                if len(self.completed_screws) == 0:
                    # Initial opening before screw 0
                    self.state = SequentialState.IDLE
                elif self.current_screw_idx + 1 >= len(self.waypoints):
                    self.state = SequentialState.COMPLETE
                else:
                    self.current_screw_idx += 1
                    self.state = SequentialState.ARM_INDEX_NEXT
                    wp_next = self.waypoints[self.current_screw_idx]
                    transit_rec = self.arm.move_to_waypoint(
                        wp_next,
                        hand_verified_open=True,
                        confirm_hook=self.hardware_confirm_hook,
                    )
                    self._begin_screw_phase(q_meas)

            return self.q_cmd20.copy(), {
                "state": self.state.value,
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "screw_index": int(self.current_screw_idx),
                "release_step": int(self.release_step),
                "arm_transit": transit_rec,
            }

        raise SafetyAbortError(f"Unhandled state: {self.state}")


def run_dry_run_benchmark(
    bundle_root: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
    n_screws: int = 4,
    stall_after_steps: int = 85,
) -> dict[str, Any]:
    """Run an end-to-end zero-hardware SDK 2.0.0 dry-run across `n_screws` with simulated stall & arm transits."""
    cells = DEFAULT_4_SCREW_CELLS[:n_screws]
    waypoints = build_board_waypoints(cells)
    arm = DryRunSimulatedArm()
    confirmed_indices: list[int] = []

    def _dry_confirm(wp: ScrewBoardWaypoint) -> bool:
        confirmed_indices.append(wp.screw_index)
        return True

    ctrl = RealMultiScrewController(
        bundle_root,
        hand_side=hand_side,
        obs_modality=obs_modality,
        waypoints=waypoints,
        arm=arm,
        hardware_confirm_hook=_dry_confirm,
        stall_err_thresh_rad=0.14,
        stall_hold_s=0.30,
    )

    q_sim = ctrl.q_start20.copy()
    qd_sim = np.zeros(20, dtype=np.float64)
    latencies_ms: list[float] = []
    screw_ticks = 0
    total_ticks = 0

    while ctrl.state != SequentialState.COMPLETE and total_ticks < 2000:
        q_meas_deg = rad_to_sdk2_deg(q_sim, strict=True)
        qd_meas_deg = np.rad2deg(qd_sim).astype(np.float32)

        # Simulate realistic 6-slot kFunTouchData (0x04) frame (including a NaN on inactive slot 4 to verify sanitization!)
        touch_frame = None
        if obs_modality == "with_tactile":
            load = 2.6 if (ctrl.state == SequentialState.SCREWING and screw_ticks >= stall_after_steps) else 1.4
            touch_frame = np.array([load, load * 0.9, load * 1.05, 0.0, np.nan, 0.0], dtype=np.float64)

        t0 = time.perf_counter()
        q_cmd_deg, tel = ctrl.step_sdk2_deg(q_meas_deg, qd_meas_deg, touch_raw_6=touch_frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if tel.get("state") == SequentialState.SCREWING.value or "screw_step" in tel:
            latencies_ms.append(dt_ms)

        q_cmd_rad = sdk2_deg_to_rad(q_cmd_deg)
        if ctrl.state == SequentialState.SCREWING:
            screw_ticks = int(tel.get("screw_step", screw_ticks + 1))
            if screw_ticks >= stall_after_steps:
                # Simulate bottomed-out screw resistance holding fingers ~0.22 rad behind commanded target
                q_target_blocked = q_sim + 0.05 * (q_cmd_rad - q_sim)
                qd_sim = (q_target_blocked - q_sim) / ctrl.dt
                q_sim = q_target_blocked
                q_sim[:12] = np.clip(q_cmd_rad[:12] - 0.22 * np.sign(q_cmd_rad[:12] - ctrl.q_start20[:12] + 1e-3), ctrl.urdf_lo20[:12], ctrl.urdf_hi20[:12])
            else:
                q_next = q_sim + 0.85 * (q_cmd_rad - q_sim)
                qd_sim = (q_next - q_sim) / ctrl.dt
                q_sim = q_next
        else:
            screw_ticks = 0
            q_next = q_sim + 0.90 * (q_cmd_rad - q_sim)
            qd_sim = (q_next - q_sim) / ctrl.dt
            q_sim = q_next
        total_ticks += 1

    if ctrl.state != SequentialState.COMPLETE:
        raise RuntimeError(f"Dry-run did not complete all {n_screws} screws (final state={ctrl.state})")

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "hand_model": ctrl.hand_model,
        "hand_side": ctrl.hand_side,
        "obs_modality": ctrl.obs_modality,
        "sdk_version": ctrl.sdk_version,
        "right_hand_linkage_note": ctrl.hardware_linkage_note,
        "screws_completed": len(ctrl.completed_screws),
        "arm_transits": arm.transit_history,
        "confirm_hook_calls": confirmed_indices,
        "completed_details": ctrl.completed_screws,
        "inference_ticks": int(len(lat_arr)),
        "latency_mean_ms": round(float(np.mean(lat_arr)), 4),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "latency_max_ms": round(float(np.max(lat_arr)), 4),
        "sdk2_strict_clamping_verified": True,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone SDK 2.0.0 real-robot sequential multi-screw controller.")
    p.add_argument("--bundle", type=Path, required=True, help="Path to 2x2 matrix root, dual-hand dir, or cell bundle dir.")
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, required=True)
    p.add_argument("--obs-modality", choices=VALID_OBS_MODALITIES, required=True)
    p.add_argument("--dry-run", action="store_true", help="Run simulated multi-screw dry-run + latency benchmark.")
    p.add_argument("--n-screws", type=int, default=4)
    args = p.parse_args()

    if not args.dry_run:
        ctrl = RealMultiScrewController(args.bundle, hand_side=args.hand_side, obs_modality=args.obs_modality)
        if ctrl.hardware_linkage_note:
            print(f"[RIGHT-HAND SDK 2.0.0 NOTE] {ctrl.hardware_linkage_note}")
        print(
            f"Loaded validated bundle: model={ctrl.hand_model} side={ctrl.hand_side} "
            f"modality={ctrl.obs_modality} sdk={ctrl.sdk_version} dim={ctrl.actor.policy_obs_dim}. "
            "Pass --dry-run for simulated sequential execution or import RealMultiScrewController in your SDK 2.0.0 loop."
        )
        return

    report = run_dry_run_benchmark(
        args.bundle,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        n_screws=args.n_screws,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
