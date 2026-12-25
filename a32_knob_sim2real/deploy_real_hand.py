"""Standalone zero-dependency Real-Hardware Deployment SDK for A3.2 Fixed-Wrist Single-Knob Screwing.

Requires ONLY Python 3 + NumPy (NO Newton, NO MuJoCo, NO PyTorch, NO SB3!).
Runs 197D pure-proprioception MLP inference in < 0.3 ms per 50 Hz step on any Linux/Jetson/x86 host.

Supports BOTH `A3.2_v1.2` (left and right hands, wrist-flange origin, 24 convex hulls) and legacy
`tsensei_v3_2_20d_1204` deploy bundles, with native **A3 C++ Control SDK 2.0.0** (`setJointAnglesDeg`)
degree conversion and strict rotary limit clamping (`ThumbRoll <= 119.75 deg`, `ThumbFlex <= 99.69 deg`,
4-finger yaw `+/-20.0 deg`).

Hardware Interface:
  - Inputs at 50 Hz (`dt = 0.02 s`):
      * `q20_meas_rad`: 20D measured joint angles in exact `a3::Joint` (`A32_JOINT_ORDER`) order
      * `qd20_meas_rad_s`: 20D measured joint velocities (or pass `None` for filtered finite differences)
      * Or call `step_sdk2_deg(q20_meas_deg, qd20_meas_deg_s)` directly in SDK 2.0.0 degree units!
  - Output at 50 Hz:
      * `q20_cmd_rad` (or `q20_cmd_deg` via `step_sdk2_deg`): 20D safe position target command
        (slew-rate clamped, URDF + SDK 2.0.0 rotary-limit clamped, smooth cosine blend-in)
      * `telemetry`: dict with hand side, SDK 2.0.0 status, gait phase, cadence Hz, tracking deflection,
        and pure-proprioceptive `stall_detected`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from a32_knob_sim2real.gait_math import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    CONTROL_DT,
    POLICY_OBS_DIM,
    ProprioceptionHistory,
    compute_residual_target_20,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    validate_dual_hand_bundle,
)


A32_JOINT_ORDER = A32_URDF_JOINT_ORDER
# Backwards-compatible alias kept for existing callers.
A32_LEFT_JOINT_ORDER = A32_URDF_JOINT_ORDER


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, dtype=np.float64)
    var = np.var(x, dtype=np.float64)
    return ((x - mean) / math.sqrt(float(var) + eps)) * w + b


class PureNumpyActor:
    """Exact pure-NumPy 197D -> 256 -> 256 -> 13 MLP matching exported PyTorch AsymmetricActorCriticPolicy."""

    def __init__(self, weights_npz: Path | str):
        d = np.load(weights_npz)
        self.policy_obs_dim = int(d["policy_obs_dim"])
        self.act_dim = int(d["act_dim"])
        assert self.policy_obs_dim == POLICY_OBS_DIM and self.act_dim == ACT_DIM
        self.obs_mean = d["obs_mean"].astype(np.float64)
        self.obs_inv_std = 1.0 / np.sqrt(d["obs_var"].astype(np.float64) + float(d["obs_eps"]))
        self.clip_obs = float(d["clip_obs"])
        self.w0, self.b0 = d["w0"].astype(np.float64), d["b0"].astype(np.float64)
        self.ln0_w, self.ln0_b, self.ln0_eps = d["ln0_w"].astype(np.float64), d["ln0_b"].astype(np.float64), float(d["ln0_eps"])
        self.w1, self.b1 = d["w1"].astype(np.float64), d["b1"].astype(np.float64)
        self.ln1_w, self.ln1_b, self.ln1_eps = d["ln1_w"].astype(np.float64), d["ln1_b"].astype(np.float64), float(d["ln1_eps"])
        self.w_out, self.b_out = d["w_out"].astype(np.float64), d["b_out"].astype(np.float64)

    def __call__(self, proprio_obs_197: np.ndarray) -> np.ndarray:
        x = np.asarray(proprio_obs_197, dtype=np.float64).reshape(POLICY_OBS_DIM)
        x = np.clip((x - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h0 = np.tanh(_layer_norm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(_layer_norm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        act = self.w_out @ h1 + self.b_out
        return np.clip(act, -1.0, 1.0).astype(np.float32)


def resolve_side_bundle_dir(bundle_dir: Path | str, hand_side: str | None = None) -> Path:
    """Resolve either a single-side bundle directory OR a dual-hand (`left/` + `right/`) root."""
    bdir = Path(bundle_dir)
    if (bdir / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(bdir, require_both_ready=False)
        side = hand_side or "left"
        if side not in VALID_HAND_SIDES:
            raise ValueError(f"Invalid hand_side={side!r}; expected one of {VALID_HAND_SIDES}")
        entry = manifest["sides"][side]
        if entry["status"] != "ready":
            raise RuntimeError(
                f"Dual-hand bundle {bdir} side '{side}' has status={entry['status']!r} "
                f"({entry.get('note', 'not trained yet')})."
            )
        return bdir / entry["subdir"]
    if hand_side is not None and (bdir / "deploy_config.json").is_file():
        cfg = json.loads((bdir / "deploy_config.json").read_text())
        cfg_side = cfg.get("hand_side", "left")
        if cfg_side != hand_side:
            raise ValueError(f"Bundle {bdir} is for hand_side={cfg_side!r}, cannot load as {hand_side!r}")
    return bdir


class Sim2RealKnobController:
    """Hardware-ready 50 Hz Pure-Proprioception Controller with SDK 2.0.0 safety guardrails & stall detection."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        hand_side: str | None = None,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.5,
        startup_ramp_s: float = 0.0,
        stall_err_thresh_rad: float = 0.16,
        stall_hold_s: float = 1.2,
        enforce_sdk2_limits: bool = True,
    ):
        bdir = resolve_side_bundle_dir(bundle_dir, hand_side=hand_side)
        self.bundle_dir = bdir
        self.cfg = json.loads((bdir / "deploy_config.json").read_text())
        self.hand_side = str(self.cfg.get("hand_side", "left"))
        self.hand_model = str(self.cfg.get("hand_model", A3_HAND_MODEL_LEGACY))
        self.sdk_version = str(self.cfg.get("sdk_version", A3_SDK_VERSION))
        self.screw_direction = str(self.cfg.get("screw_direction", "cw_tighten"))
        self.enforce_sdk2_limits = bool(enforce_sdk2_limits)
        if self.hand_side == "right":
            self.hardware_linkage_note = self.cfg.get("right_hand_linkage_note", RIGHT_HAND_SDK2_LINKAGE_NOTE)
        else:
            self.hardware_linkage_note = ""

        self.actor = PureNumpyActor(bdir / "actor_policy_weights.npz")
        self.knots12 = np.asarray(self.cfg["gait_knots_12"], dtype=np.float64)
        self.q_start20 = np.asarray(self.cfg["start_qpos_rad"], dtype=np.float64)
        self.q_rl_curled8 = self.q_start20[12:].copy()
        self.urdf_lo20 = np.asarray(self.cfg["urdf_lower_20"], dtype=np.float64)
        self.urdf_hi20 = np.asarray(self.cfg["urdf_upper_20"], dtype=np.float64)
        self.lower12 = np.asarray(self.cfg["policy_lower_12"], dtype=np.float64)
        self.upper12 = np.asarray(self.cfg["policy_upper_12"], dtype=np.float64)

        self.dt = float(dt)
        self.slew_rate = float(slew_rate_rad_s)
        self.startup_ramp_steps = int(round(max(0.0, startup_ramp_s) / self.dt))
        self.stall_err_thresh = float(stall_err_thresh_rad)
        self.stall_hold_steps = int(round(max(0.1, stall_hold_s) / self.dt))

        self.hist = ProprioceptionHistory(self.lower12, self.upper12)
        self.reset(self.q_start20)

    def _clamp_target20(self, q_des: np.ndarray) -> np.ndarray:
        if self.enforce_sdk2_limits:
            return clamp_rad_for_sdk2(q_des, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)
        return np.clip(q_des, self.urdf_lo20, self.urdf_hi20)

    def reset(self, q20_current_rad: np.ndarray | None = None) -> None:
        q0 = self.q_start20.copy() if q20_current_rad is None else np.asarray(q20_current_rad, dtype=np.float64).copy()
        if q0.shape != (20,) or not np.isfinite(q0).all():
            raise ValueError("q20_current_rad must be finite shape (20,)")
        self._q_init_hw = q0.copy()
        self._q_prev_meas = q0.copy()
        self._qd_filt = np.zeros(20, dtype=np.float64)
        self.q_cmd20 = self._clamp_target20(q0)
        self.prev_act13 = np.zeros(ACT_DIM, dtype=np.float64)
        self.res12 = np.zeros(12, dtype=np.float64)
        self.phi = 0.0
        self.freq_hz = BASE_FREQ_HZ
        self.step_idx = 0
        self.policy_step_idx = 0
        self.err_ema = 0.0
        self.stall_counter = 0
        self.stall_detected = False
        self.hist.reset(q0[:12], self.q_cmd20[:12])

    def reset_sdk2_deg(self, q20_current_deg: np.ndarray | None = None) -> None:
        """Reset controller from SDK 2.0.0 joint angles in degrees."""
        self.reset(None if q20_current_deg is None else sdk2_deg_to_rad(q20_current_deg))

    def step(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick using STRICTLY real proprioceptive measurements (radians)."""
        q_meas = np.asarray(q20_meas_rad, dtype=np.float64).reshape(20)
        if not np.isfinite(q_meas).all():
            raise RuntimeError("WATCHDOG: non-finite joint encoder reading!")

        if qd20_meas_rad_s is None:
            qd_raw = (q_meas - self._q_prev_meas) / self.dt
            self._qd_filt = 0.55 * qd_raw + 0.45 * self._qd_filt
            qd_meas = self._qd_filt
        else:
            qd_meas = np.asarray(qd20_meas_rad_s, dtype=np.float64).reshape(20)
            if not np.isfinite(qd_meas).all():
                raise RuntimeError("WATCHDOG: non-finite joint velocity reading!")
        self._q_prev_meas = q_meas.copy()

        # Optional smooth hardware startup ramp from arbitrary initial posture -> safe wide q_start20
        if self.step_idx < self.startup_ramp_steps:
            alpha = 0.5 - 0.5 * math.cos(math.pi * (self.step_idx + 1) / self.startup_ramp_steps)
            q_des = self._clamp_target20((1.0 - alpha) * self._q_init_hw + alpha * self.q_start20)
            if apply_slew_clamp:
                dq_max = self.slew_rate * self.dt
                self.q_cmd20 = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
            else:
                self.q_cmd20 = q_des
            self.step_idx += 1
            if self.step_idx == self.startup_ramp_steps:
                self.hist.reset(q_meas[:12], self.q_cmd20[:12])
            return self.q_cmd20.copy(), {
                "mode": "startup_ramp",
                "hand_side": self.hand_side,
                "sdk_version": A3_SDK_VERSION,
                "step": self.step_idx,
                "phi": 0.0,
                "freq_hz": 0.0,
                "err_rms_rad": float(np.sqrt(np.mean((self.q_cmd20[:12] - q_meas[:12]) ** 2))),
                "stall_detected": False,
            }

        # Build exact 197D pure-proprioception observation (ZERO privileged variables!)
        obs197 = self.hist.build(
            q_meas[:12],
            qd_meas[:12],
            self.q_cmd20[:12],
            self.prev_act13,
            self.phi,
            self.freq_hz,
            push_history=True,
        )
        act13 = self.actor(obs197).astype(np.float64)

        q_des, self.res12, self.phi, self.freq_hz = compute_residual_target_20(
            act13,
            knots12=self.knots12,
            q_start20=self.q_start20,
            q_rl_curled8=self.q_rl_curled8,
            lower12=self.lower12,
            upper12=self.upper12,
            res12_state=self.res12,
            phi=self.phi,
            step_idx=self.policy_step_idx,
            dt=self.dt,
            blend_steps=BLEND_STEPS,
        )
        q_des = self._clamp_target20(q_des)
        if apply_slew_clamp:
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
        else:
            q_out = q_des

        # Pure-proprioceptive bottom-out / torque-stall monitor (no tactile or screw_z needed!)
        err_rms = float(np.sqrt(np.mean((self.q_cmd20[:12] - q_meas[:12]) ** 2)))
        self.err_ema = 0.90 * self.err_ema + 0.10 * err_rms
        if self.policy_step_idx > BLEND_STEPS + 40 and self.err_ema >= self.stall_err_thresh:
            self.stall_counter += 1
        else:
            self.stall_counter = max(0, self.stall_counter - 1)
        if self.stall_counter >= self.stall_hold_steps:
            self.stall_detected = True

        self.prev_act13 = act13.copy()
        self.q_cmd20 = q_out.copy()
        self.step_idx += 1
        self.policy_step_idx += 1
        return q_out.copy(), {
            "mode": "screwing",
            "hand_side": self.hand_side,
            "sdk_version": A3_SDK_VERSION,
            "step": self.step_idx,
            "policy_step": self.policy_step_idx,
            "phi": round(self.phi, 4),
            "freq_hz": round(self.freq_hz, 3),
            "err_rms_rad": round(err_rms, 4),
            "err_ema_rad": round(self.err_ema, 4),
            "stall_detected": bool(self.stall_detected),
            "action13": act13.astype(np.float32),
        }

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz tick in native A3 C++ SDK 2.0.0 degree units (`setJointAnglesDeg` ready)."""
        q_rad = sdk2_deg_to_rad(q20_meas_deg)
        qd_rad_s = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        q_cmd_rad, tel = self.step(q_rad, qd_rad_s, apply_slew_clamp=apply_slew_clamp)
        q_cmd_deg = rad_to_sdk2_deg(q_cmd_rad, strict=True)
        return q_cmd_deg, tel

    def safe_release_target(self) -> np.ndarray:
        """Return wide safe pre-approach open posture (rad) for clean withdrawal after screwing finishes."""
        return self._clamp_target20(self.q_start20.copy())

    def safe_release_target_sdk2_deg(self) -> np.ndarray:
        """Return wide safe pre-approach open posture in SDK 2.0.0 degrees (`float32[20]`)."""
        return rad_to_sdk2_deg(self.safe_release_target(), strict=True)
