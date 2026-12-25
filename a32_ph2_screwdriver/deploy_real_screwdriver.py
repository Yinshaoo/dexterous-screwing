"""Standalone zero-PyTorch/zero-MuJoCo `SDK 2.0.0` real-robot deployer for `A3.2_v1.2` PH2 screwdriver driving.

Requires ONLY Python 3 + NumPy (zero PyTorch, zero SB3, zero Newton, zero MuJoCo!).
Supports the full 2x2 policy matrix:
  - `--hand-side {left,right}` (strict mismatch rejection + right-hand linkage check)
  - `--obs-modality {no_tactile,with_tactile}` (strict mismatch rejection; `with_tactile` uses SDK 2.0.0
    `kFunTouchData 0x04` 6-slot skin tactile proxy with `NaN -> 0.0` + `valid_mask=0` sanitization, NEVER `0x212`!)

Safety & Hardware Guardrails:
  - Rejects any non-`A3.2_v1.2` or non-`SDK 2.0.0` bundle, or any bundle with `zero_priv_leakage_diff != 0.0`.
  - Enforces `rad_to_sdk2_deg(q_cmd_rad, strict=True)` on EVERY 50 Hz tick (`ThumbRoll <= 119.748 deg`,
    `ThumbFlex <= 99.695 deg`, 4-finger yaw `+/-20.0 deg`, float32 round-trip safe).
  - Pure-proprioception (+ optional skin tactile) stall/bottom-out detector, drop/grasp-loss detector,
    smooth cosine startup ramp, safe release posture, and immediate hardware E-stop!
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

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
from a32_ph2_screwdriver.tactile_proxy import (
    OBS_MODALITY_NO_TACTILE,
    OBS_MODALITY_WITH_TACTILE,
    SDK2_TOUCH_SLOT_NUM,
    TACTILE_PROXY_DIM,
    VALID_OBS_MODALITIES,
    sanitize_and_encode_tactile_24,
    validate_obs_modality,
)


ACT_DIM: int = 20
POLICY_PROPRIO_DIM: int = 152
CONTROL_DT: float = 0.02
A32_JOINT_ORDER = A32_URDF_JOINT_ORDER


class DeploymentContractError(ValueError):
    """Raised when a bundle fails A3.2_v1.2, SDK 2.0.0, hand-side, obs-modality, or zero-leakage validation."""


class StandalonePH2NumpyActor:
    """Zero-dependency pure-NumPy MLP Actor (`152D` or `176D` -> `20D`) matching exported PyTorch weights."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as z:
            self.policy_obs_dim = int(z["policy_obs_dim"])
            self.act_dim = int(z["act_dim"])
            if self.act_dim != ACT_DIM:
                raise DeploymentContractError(f"Expected act_dim={ACT_DIM}, got {self.act_dim}")
            self.obs_mean = z["obs_mean"].astype(np.float64)
            self.obs_var = z["obs_var"].astype(np.float64)
            self.obs_eps = float(z["obs_eps"])
            self.clip_obs = float(z["clip_obs"])
            self.w0, self.b0 = z["w0"].astype(np.float32), z["b0"].astype(np.float32)
            self.ln0_w, self.ln0_b, self.ln0_eps = z["ln0_w"].astype(np.float32), z["ln0_b"].astype(np.float32), float(z["ln0_eps"])
            self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
            self.ln1_w, self.ln1_b, self.ln1_eps = z["ln1_w"].astype(np.float32), z["ln1_b"].astype(np.float32), float(z["ln1_eps"])
            self.w_out, self.b_out = z["w_out"].astype(np.float32), z["b_out"].astype(np.float32)

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
        xf = x.astype(np.float32, copy=False)
        mu = np.mean(xf, dtype=np.float32)
        var = np.mean((xf - mu) ** 2, dtype=np.float32)
        return ((xf - mu) / np.sqrt(var + np.float32(eps))) * w + b

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x64 = np.asarray(actor_obs, dtype=np.float64).reshape(self.policy_obs_dim)
        x = np.clip((x64 - self.obs_mean) / np.sqrt(self.obs_var + self.obs_eps), -self.clip_obs, self.clip_obs).astype(np.float32)
        h0 = np.tanh(self._layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        return np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0).astype(np.float32)


def _normalize_q20(q20: np.ndarray, lo20: np.ndarray, hi20: np.ndarray) -> np.ndarray:
    span = np.maximum(hi20 - lo20, 1e-6)
    return np.clip(2.0 * (q20 - lo20) / span - 1.0, -1.5, 1.5)


def _build_proprio_152(
    *,
    q_meas20: np.ndarray,
    qd_meas20: np.ndarray,
    q_cmd20: np.ndarray,
    q_prev2_meas20: np.ndarray,
    prev_act20: np.ndarray,
    prev_prev_act20: np.ndarray,
    lo20: np.ndarray,
    hi20: np.ndarray,
    phi: float,
    cadence_hz: float,
    ep_time_frac: float,
    blend_alpha: float,
) -> np.ndarray:
    q_n = _normalize_q20(q_meas20, lo20, hi20)
    qd_n = np.clip(qd_meas20 / 6.0, -5.0, 5.0)
    q_err_raw = q_cmd20 - q_meas20
    q_err = np.clip(q_err_raw / 0.5, -5.0, 5.0)
    q_cmd_n = _normalize_q20(q_cmd20, lo20, hi20)
    q_delta = np.clip((q_meas20 - q_prev2_meas20) / 0.3, -5.0, 5.0)
    finger_err_rms = np.array(
        [math.sqrt(float(np.mean(q_err_raw[4 * i : 4 * (i + 1)] ** 2))) / 0.25 for i in range(5)],
        dtype=np.float64,
    )
    scalars = np.array(
        [
            math.sin(2.0 * math.pi * phi),
            math.cos(2.0 * math.pi * phi),
            math.sin(4.0 * math.pi * phi),
            math.cos(4.0 * math.pi * phi),
            float(cadence_hz) / 2.0,
            float(np.clip(ep_time_frac, 0.0, 1.0)),
            float(np.clip(blend_alpha, 0.0, 1.0)),
            *np.clip(finger_err_rms, 0.0, 4.0).tolist(),
        ],
        dtype=np.float64,
    )
    return np.clip(
        np.concatenate([q_n, qd_n, q_err, q_cmd_n, prev_act20, prev_prev_act20, q_delta, scalars]),
        -20.0,
        20.0,
    ).astype(np.float32)


def resolve_ph2_bundle_dir(
    bundle_dir: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
) -> Path:
    """Resolve a single bundle, dual-hand (`left/`+`right/`), or 2x2 matrix bundle root with strict verification."""
    if hand_side not in VALID_HAND_SIDES:
        raise DeploymentContractError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    mod = validate_obs_modality(obs_modality)
    bdir = Path(bundle_dir)
    if (bdir / "matrix_2x2_manifest.json").is_file():
        bdir = bdir / mod
    if (bdir / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(bdir, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise DeploymentContractError(
                f"Dual-hand bundle {bdir} side '{hand_side}' status={entry['status']!r} ({entry.get('note', '')})"
            )
        bdir = bdir / entry["subdir"]
    if not (bdir / "deploy_config.json").is_file() or not (bdir / "actor_policy_weights.npz").is_file():
        raise DeploymentContractError(f"Missing deploy_config.json or actor_policy_weights.npz in {bdir}")
    return bdir


class PH2RealHardwareController:
    """50 Hz `A3.2_v1.2` + `SDK 2.0.0` real-robot screwdriver driving controller (zero sim oracle)."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        hand_side: str,
        obs_modality: str,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.5,
        startup_ramp_s: float = 0.20,
        stall_err_thresh_rad: float = 0.16,
        stall_hold_s: float = 1.2,
        drop_err_thresh_rad: float = 0.006,
        drop_hold_s: float = 0.40,
        max_episode_s: float = 12.0,
        require_right_linkage_ack: bool = False,
        ack_right_hand_linkage: bool = False,
    ):
        bdir = resolve_ph2_bundle_dir(bundle_dir, hand_side=hand_side, obs_modality=obs_modality)
        self.bundle_dir = bdir
        self.cfg = json.loads((bdir / "deploy_config.json").read_text())

        # Strict deployment contract verification (ZERO legacy fallback, ZERO mismatch tolerance!).
        if self.cfg.get("hand_model") != A3_HAND_MODEL_V12:
            raise DeploymentContractError(
                f"Legacy hand_model={self.cfg.get('hand_model')!r} forbidden; expected {A3_HAND_MODEL_V12!r}"
            )
        if self.cfg.get("sdk_version") != A3_SDK_VERSION:
            raise DeploymentContractError(
                f"Expected sdk_version={A3_SDK_VERSION!r}, got {self.cfg.get('sdk_version')!r}"
            )
        if self.cfg.get("hand_side") != hand_side:
            raise DeploymentContractError(
                f"Hand side mismatch: bundle declares hand_side={self.cfg.get('hand_side')!r}, requested {hand_side!r}"
            )
        if self.cfg.get("obs_modality") != obs_modality:
            raise DeploymentContractError(
                f"Modality mismatch: bundle declares obs_modality={self.cfg.get('obs_modality')!r}, requested {obs_modality!r}"
            )
        if float(self.cfg.get("zero_priv_leakage_diff", 1.0)) != 0.0:
            raise DeploymentContractError(
                f"Bundle failed zero-privilege-leakage check: {self.cfg.get('zero_priv_leakage_diff')}"
            )
        exp_manifest_p = bdir / "export_manifest.json"
        if exp_manifest_p.is_file():
            em = json.loads(exp_manifest_p.read_text())
            if float(em.get("zero_priv_leakage_diff", 1.0)) != 0.0:
                raise DeploymentContractError("export_manifest.json reports non-zero privilege leakage!")
            if float(em.get("numpy_vs_pytorch_max_err", 1.0)) >= 1e-6:
                raise DeploymentContractError("export_manifest.json reports numpy_vs_pytorch_max_err >= 1e-6!")

        self.hand_side = hand_side
        self.obs_modality = obs_modality
        self.expected_obs_dim = POLICY_PROPRIO_DIM + (TACTILE_PROXY_DIM if obs_modality == OBS_MODALITY_WITH_TACTILE else 0)
        if int(self.cfg.get("policy_obs_dim", -1)) != self.expected_obs_dim:
            raise DeploymentContractError(
                f"policy_obs_dim mismatch: config has {self.cfg.get('policy_obs_dim')}, expected {self.expected_obs_dim}"
            )

        if self.hand_side == "right":
            self.right_hand_linkage_note = self.cfg.get("right_hand_linkage_note", RIGHT_HAND_SDK2_LINKAGE_NOTE)
            if require_right_linkage_ack and not ack_right_hand_linkage:
                raise DeploymentContractError(
                    f"Right-hand hardware requires explicit --ack-right-hand-linkage confirmation: "
                    f"{self.right_hand_linkage_note}"
                )
        else:
            self.right_hand_linkage_note = ""

        self.actor = StandalonePH2NumpyActor(bdir / "actor_policy_weights.npz")
        if self.actor.policy_obs_dim != self.expected_obs_dim:
            raise DeploymentContractError(
                f"Weight file policy_obs_dim={self.actor.policy_obs_dim} != expected {self.expected_obs_dim}"
            )

        self.q_home20 = np.asarray(self.cfg["q_home_rad"], dtype=np.float64)
        self.q_open20 = np.asarray(self.cfg["q_open_rad"], dtype=np.float64)
        self.urdf_lo20 = np.asarray(self.cfg["urdf_lower_20"], dtype=np.float64)
        self.urdf_hi20 = np.asarray(self.cfg["urdf_upper_20"], dtype=np.float64)
        self.sdk_lo20 = np.asarray(self.cfg["sdk2_lower_20"], dtype=np.float64)
        self.sdk_hi20 = np.asarray(self.cfg["sdk2_upper_20"], dtype=np.float64)
        self.base_freq_hz = float(self.cfg.get("base_freq_hz", 0.75))
        self.blend_steps = int(self.cfg.get("blend_steps", 15))
        self.res_max = float(self.cfg.get("residual_max_rad", 0.55))
        self.res_alpha = float(self.cfg.get("residual_alpha", 0.65))
        self.res_gain = float(self.cfg.get("residual_gain", 0.1925))

        self.dt = float(dt)
        self.slew_rate = float(slew_rate_rad_s)
        self.startup_ramp_steps = int(round(max(0.0, startup_ramp_s) / self.dt))
        self.stall_err_thresh = float(stall_err_thresh_rad)
        self.stall_hold_steps = int(round(max(0.1, stall_hold_s) / self.dt))
        self.drop_err_thresh = float(drop_err_thresh_rad)
        self.drop_hold_steps = int(round(max(0.1, drop_hold_s) / self.dt))
        self.max_episode_steps = max(1, int(round(max_episode_s / self.dt)))

        self.reset(self.q_home20)

    def _clamp_target20(self, q_des: np.ndarray) -> np.ndarray:
        return clamp_rad_for_sdk2(q_des, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)

    def reset(self, q20_current_rad: np.ndarray | None = None) -> None:
        q0 = self.q_home20.copy() if q20_current_rad is None else np.asarray(q20_current_rad, dtype=np.float64).reshape(20).copy()
        if not np.isfinite(q0).all():
            raise ValueError("q20_current_rad must be finite shape (20,)")
        self._q_init_hw = q0.copy()
        self._q_prev_meas = q0.copy()
        self._qd_filt = np.zeros(20, dtype=np.float64)
        self.q_cmd20 = self._clamp_target20(q0)
        self.q_hist: deque[np.ndarray] = deque([q0.copy(), q0.copy(), q0.copy()], maxlen=3)
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.phi = 0.0
        self.step_idx = 0
        self.policy_step_idx = 0
        self.err_ema = 0.0
        self.stall_counter = 0
        self.drop_counter = 0
        self.stall_detected = False
        self.drop_detected = False
        self.estop_active = False

    def reset_sdk2_deg(self, q20_current_deg: np.ndarray | None = None) -> None:
        self.reset(None if q20_current_deg is None else sdk2_deg_to_rad(q20_current_deg))

    def trigger_estop(self) -> np.ndarray:
        """Immediately latch E-stop and return current safe clamped pose in SDK 2.0.0 degrees."""
        self.estop_active = True
        return rad_to_sdk2_deg(self._clamp_target20(self.q_cmd20), strict=True)

    def safe_release_target_rad(self) -> np.ndarray:
        return self._clamp_target20(self.q_open20.copy())

    def safe_release_target_sdk2_deg(self) -> np.ndarray:
        return rad_to_sdk2_deg(self.safe_release_target_rad(), strict=True)

    def step(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        touch_normal_6: np.ndarray | None = None,
        touch_shear_6: np.ndarray | None = None,
        touch_valid_6: np.ndarray | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick in radians (pure proprioception + optional 6-slot skin tactile)."""
        q_meas = np.asarray(q20_meas_rad, dtype=np.float64).reshape(20)
        if not np.isfinite(q_meas).all():
            self.estop_active = True
            raise RuntimeError("WATCHDOG: non-finite joint encoder reading!")

        if self.estop_active:
            return self.q_cmd20.copy(), {
                "mode": "estop_latched",
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": A3_SDK_VERSION,
                "step": self.step_idx,
                "stall_detected": self.stall_detected,
                "drop_detected": self.drop_detected,
                "estop_active": True,
            }

        if qd20_meas_rad_s is None:
            qd_raw = (q_meas - self._q_prev_meas) / self.dt
            self._qd_filt = 0.55 * qd_raw + 0.45 * self._qd_filt
            qd_meas = self._qd_filt
        else:
            qd_meas = np.asarray(qd20_meas_rad_s, dtype=np.float64).reshape(20)
            if not np.isfinite(qd_meas).all():
                self.estop_active = True
                raise RuntimeError("WATCHDOG: non-finite joint velocity reading!")
        self._q_prev_meas = q_meas.copy()
        self.q_hist.append(q_meas.copy())

        # Smooth cosine startup ramp from arbitrary initial pose -> q_home20.
        if self.step_idx < self.startup_ramp_steps:
            alpha = 0.5 - 0.5 * math.cos(math.pi * (self.step_idx + 1) / self.startup_ramp_steps)
            q_des = self._clamp_target20((1.0 - alpha) * self._q_init_hw + alpha * self.q_home20)
            if apply_slew_clamp:
                dq_max = self.slew_rate * self.dt
                self.q_cmd20 = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
            else:
                self.q_cmd20 = q_des
            self.step_idx += 1
            return self.q_cmd20.copy(), {
                "mode": "startup_ramp",
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": A3_SDK_VERSION,
                "step": self.step_idx,
                "err_rms_rad": round(float(np.sqrt(np.mean((self.q_cmd20[:16] - q_meas[:16]) ** 2))), 4),
                "stall_detected": False,
                "drop_detected": False,
                "estop_active": False,
            }

        if self.blend_steps > 0 and self.policy_step_idx < self.blend_steps:
            blend_alpha = 0.5 - 0.5 * math.cos(math.pi * (self.policy_step_idx + 1) / float(self.blend_steps))
        else:
            blend_alpha = 1.0

        proprio152 = _build_proprio_152(
            q_meas20=q_meas,
            qd_meas20=qd_meas,
            q_cmd20=self.q_cmd20,
            q_prev2_meas20=self.q_hist[0],
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            lo20=self.sdk_lo20,
            hi20=self.sdk_hi20,
            phi=self.phi,
            cadence_hz=self.base_freq_hz,
            ep_time_frac=float(self.policy_step_idx) / float(self.max_episode_steps),
            blend_alpha=blend_alpha,
        )
        tactile_active_slots = 0
        if self.obs_modality == OBS_MODALITY_WITH_TACTILE:
            tac24 = sanitize_and_encode_tactile_24(touch_normal_6, touch_shear_6, touch_valid_6)
            tactile_active_slots = int(np.sum(tac24[12:18] > 0.5))
            actor_in = np.concatenate([proprio152, tac24])
        else:
            actor_in = proprio152

        act20 = self.actor(actor_in).astype(np.float64)
        self.res20 = np.clip(self.res_alpha * self.res20 + self.res_gain * act20, -self.res_max, self.res_max)
        q_des = self._clamp_target20(self.q_home20 + blend_alpha * self.res20)

        if apply_slew_clamp:
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
        else:
            q_out = q_des

        # Pure-proprioception (+ optional tactile) stall/bottom-out and drop/grasp-loss monitors (ZERO sim oracle!).
        err_rms = float(np.sqrt(np.mean((self.q_cmd20[:16] - q_meas[:16]) ** 2)))
        self.err_ema = 0.88 * self.err_ema + 0.12 * err_rms
        if self.policy_step_idx > self.blend_steps + 25:
            if self.err_ema >= self.stall_err_thresh:
                self.stall_counter += 1
            else:
                self.stall_counter = max(0, self.stall_counter - 1)
            if self.stall_counter >= self.stall_hold_steps:
                self.stall_detected = True

            # Drop detector: active 4-finger tracking deflection collapses to free-air (~0) while fingers close past grasp
            # (or, in `with_tactile`, zero skin tactile slots report contact alongside collapsed tracking deflection).
            free_air_collapse = self.err_ema < self.drop_err_thresh
            if self.obs_modality == OBS_MODALITY_WITH_TACTILE and touch_normal_6 is not None:
                free_air_collapse = free_air_collapse and (tactile_active_slots == 0)
            if free_air_collapse:
                self.drop_counter += 1
            else:
                self.drop_counter = max(0, self.drop_counter - 1)
            if self.drop_counter >= self.drop_hold_steps:
                self.drop_detected = True

        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act20.copy()
        self.q_cmd20 = q_out.copy()
        self.phi = (self.phi + self.base_freq_hz * self.dt) % 1.0
        self.step_idx += 1
        self.policy_step_idx += 1

        return q_out.copy(), {
            "mode": "driving",
            "hand_side": self.hand_side,
            "obs_modality": self.obs_modality,
            "sdk_version": A3_SDK_VERSION,
            "step": self.step_idx,
            "policy_step": self.policy_step_idx,
            "phi": round(self.phi, 4),
            "err_rms_rad": round(err_rms, 4),
            "err_ema_rad": round(self.err_ema, 4),
            "tactile_active_slots": tactile_active_slots,
            "stall_detected": bool(self.stall_detected),
            "drop_detected": bool(self.drop_detected),
            "estop_active": False,
        }

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        touch_normal_6: np.ndarray | None = None,
        touch_shear_6: np.ndarray | None = None,
        touch_valid_6: np.ndarray | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick in native `SDK 2.0.0` degree units (`setJointAnglesDeg` ready, strict=True)."""
        q_rad = sdk2_deg_to_rad(q20_meas_deg)
        qd_rad_s = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        q_cmd_rad, tel = self.step(
            q_rad,
            qd_rad_s,
            touch_normal_6=touch_normal_6,
            touch_shear_6=touch_shear_6,
            touch_valid_6=touch_valid_6,
            apply_slew_clamp=apply_slew_clamp,
        )
        q_cmd_deg = rad_to_sdk2_deg(q_cmd_rad, strict=True)
        return q_cmd_deg, tel


def run_dry_run(
    bundle_dir: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
    steps: int = 150,
    ack_right_hand_linkage: bool = False,
) -> dict[str, Any]:
    """Run an offline synthetic 50 Hz SDK 2.0.0 dry-run measuring latency, limit clamping, stall/drop & E-stop."""
    ctrl = PH2RealHardwareController(
        bundle_dir,
        hand_side=hand_side,
        obs_modality=obs_modality,
        startup_ramp_s=0.10,
        require_right_linkage_ack=False,
        ack_right_hand_linkage=ack_right_hand_linkage,
    )
    q_meas = ctrl.q_home20.copy()
    ctrl.reset(q_meas)

    latencies_ms: list[float] = []
    max_abs_deg_step = 0.0
    prev_deg = rad_to_sdk2_deg(q_meas, strict=True)
    last_tel: dict[str, Any] = {}

    for k in range(int(steps)):
        t_normal = np.array([1.8, 1.4, 1.5, 1.2, 0.0, 0.3], dtype=np.float64) if obs_modality == OBS_MODALITY_WITH_TACTILE else None
        t_shear = np.array([0.4, 0.3, 0.3, 0.2, 0.0, 0.1], dtype=np.float64) if obs_modality == OBS_MODALITY_WITH_TACTILE else None
        # Inject NaN on slot 4 periodically to exercise NaN -> 0.0 sanitization on dry-run!
        if t_normal is not None and k % 17 == 0:
            t_normal[4] = np.nan

        t0 = time.perf_counter()
        q_cmd_deg, tel = ctrl.step_sdk2_deg(
            rad_to_sdk2_deg(q_meas, strict=False),
            touch_normal_6=t_normal,
            touch_shear_6=t_shear,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        # Re-verify strict SDK 2.0.0 round-trip on output degrees!
        _ = rad_to_sdk2_deg(sdk2_deg_to_rad(q_cmd_deg), strict=True)
        max_abs_deg_step = max(max_abs_deg_step, float(np.max(np.abs(q_cmd_deg - prev_deg))))
        prev_deg = q_cmd_deg.copy()
        # Synthetic compliant plant with mild contact resistance (0.04 rad tracking lag).
        q_target_rad = sdk2_deg_to_rad(q_cmd_deg)
        q_meas = q_meas + 0.55 * (q_target_rad - q_meas) - 0.015 * np.sign(q_target_rad - q_meas) * (np.abs(q_target_rad - q_meas) > 0.02)
        last_tel = tel

    rel_deg = ctrl.safe_release_target_sdk2_deg()
    estop_deg = ctrl.trigger_estop()
    _, tel_estop = ctrl.step_sdk2_deg(rad_to_sdk2_deg(q_meas, strict=False))

    lat = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "dry_run_ok": True,
        "hand_model": A3_HAND_MODEL_V12,
        "sdk_version": A3_SDK_VERSION,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
        "steps": int(steps),
        "mean_latency_ms": round(float(np.mean(lat)), 4),
        "p99_latency_ms": round(float(np.percentile(lat, 99)), 4),
        "max_latency_ms": round(float(np.max(lat)), 4),
        "max_abs_deg_step": round(max_abs_deg_step, 3),
        "safe_release_valid": bool(np.isfinite(rel_deg).all()),
        "estop_latched_ok": bool(tel_estop["estop_active"] and np.isfinite(estop_deg).all()),
        "right_hand_linkage_note": ctrl.right_hand_linkage_note,
        "last_telemetry": last_tel,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone SDK 2.0.0 real-robot PH2 screwdriver deployer.")
    p.add_argument("--hand-side", choices=list(VALID_HAND_SIDES), required=True)
    p.add_argument("--obs-modality", choices=list(VALID_OBS_MODALITIES), required=True)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dry-run-steps", type=int, default=150)
    p.add_argument("--ack-right-hand-linkage", action="store_true")
    args = p.parse_args()

    if args.dry_run:
        res = run_dry_run(
            args.bundle_dir,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            steps=args.dry_run_steps,
            ack_right_hand_linkage=args.ack_right_hand_linkage,
        )
        print(json.dumps(res, indent=2))
    else:
        ctrl = PH2RealHardwareController(
            args.bundle_dir,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            require_right_linkage_ack=True,
            ack_right_hand_linkage=args.ack_right_hand_linkage,
        )
        raise SystemExit(
            f"Controller initialized and verified for {ctrl.hand_side}/{ctrl.obs_modality} (SDK {A3_SDK_VERSION}). "
            f"Bind PH2RealHardwareController.step_sdk2_deg() to your A3HandApi 50 Hz loop, or pass --dry-run."
        )


if __name__ == "__main__":
    main()
