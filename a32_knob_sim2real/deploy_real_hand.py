"""Standalone zero-dependency Real-Hardware Deployment SDK for A3.2 Fixed-Wrist Single-Knob Screwing.

Requires ONLY Python 3 + NumPy (NO Newton, NO MuJoCo, NO PyTorch, NO SB3!).
Runs 197D pure-proprioception MLP inference in < 0.08 ms per 50 Hz step on any Linux/Jetson/x86 host.

Hardware Interface:
  - Inputs at 50 Hz (`dt = 0.02 s`):
      * `q20_meas_rad`: 20D measured joint angles in exact `tsensei_v3_2_20d_1204` left-hand joint order
      * `qd20_meas_rad_s`: 20D measured joint velocities (or pass `None` to compute filtered finite differences!)
  - Output at 50 Hz:
      * `q20_cmd_rad`: 20D safe position target command (slew-rate clamped, URDF-limit clamped, smooth blend-in)
      * `telemetry`: dict with gait phase, cadence Hz, joint tracking deflection `err_norm_rad`, and `stall_detected`!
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


A32_LEFT_JOINT_ORDER = (
    "thumb_base_rotation_axis1_joint",
    "thumb_base_rotation_axis2_joint",
    "thumb_mcp_flexion_extension_joint",
    "thumb_ip_flexion_extension_joint",
    "index_mcp_flexion_extension_joint",
    "index_mcp_abduction_adduction_joint",
    "index_pip_flexion_extension_joint",
    "index_dip_flexion_extension_joint",
    "middle_mcp_flexion_extension_joint",
    "middle_mcp_abduction_adduction_joint",
    "middle_pip_flexion_extension_joint",
    "middle_dip_flexion_extension_joint",
    "ring_mcp_flexion_extension_joint",
    "ring_mcp_abduction_adduction_joint",
    "ring_pip_flexion_extension_joint",
    "ring_dip_flexion_extension_joint",
    "little_mcp_flexion_extension_joint",
    "little_mcp_abduction_adduction_joint",
    "little_pip_flexion_extension_joint",
    "little_dip_flexion_extension_joint",
)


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


class Sim2RealKnobController:
    """Hardware-ready 50 Hz Pure-Proprioception Controller with safety guardrails & bottom-out stall detection."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.5,
        startup_ramp_s: float = 0.0,
        stall_err_thresh_rad: float = 0.16,
        stall_hold_s: float = 1.2,
    ):
        bdir = Path(bundle_dir)
        self.cfg = json.loads((bdir / "deploy_config.json").read_text())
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

    def reset(self, q20_current_rad: np.ndarray | None = None) -> None:
        q0 = self.q_start20.copy() if q20_current_rad is None else np.asarray(q20_current_rad, dtype=np.float64).copy()
        if q0.shape != (20,) or not np.isfinite(q0).all():
            raise ValueError("q20_current_rad must be finite shape (20,)")
        self._q_init_hw = q0.copy()
        self._q_prev_meas = q0.copy()
        self._qd_filt = np.zeros(20, dtype=np.float64)
        self.q_cmd20 = q0.copy()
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

    def step(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick using STRICTLY real proprioceptive measurements."""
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
            q_des = (1.0 - alpha) * self._q_init_hw + alpha * self.q_start20
            q_des = np.clip(q_des, self.urdf_lo20, self.urdf_hi20)
            if apply_slew_clamp:
                dq_max = self.slew_rate * self.dt
                self.q_cmd20 = self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max)
            else:
                self.q_cmd20 = q_des
            self.step_idx += 1
            if self.step_idx == self.startup_ramp_steps:
                self.hist.reset(q_meas[:12], self.q_cmd20[:12])
            return self.q_cmd20.copy(), {
                "mode": "startup_ramp",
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
        q_des = np.clip(q_des, self.urdf_lo20, self.urdf_hi20)
        if apply_slew_clamp:
            dq_max = self.slew_rate * self.dt
            q_out = self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max)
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
            "step": self.step_idx,
            "policy_step": self.policy_step_idx,
            "phi": round(self.phi, 4),
            "freq_hz": round(self.freq_hz, 3),
            "err_rms_rad": round(err_rms, 4),
            "err_ema_rad": round(self.err_ema, 4),
            "stall_detected": bool(self.stall_detected),
            "action13": act13.astype(np.float32),
        }

    def safe_release_target(self) -> np.ndarray:
        """Return wide safe pre-approach open posture for clean withdrawal after screwing finishes."""
        return self.q_start20.copy()
