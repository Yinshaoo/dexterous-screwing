"""Standalone zero-dependency Real-Hardware Deployment SDK for A3.2 Fixed-Wrist Single-Knob Screwing.

Requires ONLY Python 3 + NumPy (NO Newton, NO MuJoCo, NO PyTorch, NO SB3!).
Runs dual-modality (`no_tactile` 197D pure-proprioception OR `with_tactile` 233D proprio + 36D skin tactile)
MLP inference in < 0.3 ms per 50 Hz step on any Linux/Jetson/x86 host.

Targets **A3.2_v1.2** (left and right hands, wrist-flange origin, 24 convex hulls) strictly with
**A3 C++ Control SDK 2.0.0** (`AGIMani/a3.2_cpp_sdk_v2`, `v2.0.0-docs-r3`, `A3HandApi::setJointAnglesDeg`,
zero legacy SDK 1.x fallback):
  - Degree framing in exact 20D `a3::Joint` (`A32_JOINT_ORDER`) order.
  - Strict rotary limit clamping (`ThumbRoll <= 119.75 deg / 2.09 rad`, `ThumbFlex <= 99.69 deg / 1.74 rad`,
    4-finger yaw `+/-20.0 deg`) with float32 round-trip verification so `setJointAnglesDeg` never drops a frame.
  - **Right-hand hardware linkage check**: per A3.2 developer docs, SDK 2.0.0's built-in linear linkage table uses
    left-hand mechanism parameters; verify right-hand slot/linkage calibration against device delivery config
    before energizing physical right-hand hardware.
  - **Permanent 2x2 Dual-Modality Contract (`no_tactile` / `with_tactile`)**:
      * `no_tactile` (197D): 100% pure proprioception; requires ZERO tactile sensors and rejects any tactile stream.
      * `with_tactile` (233D): proprioception + 36D normalized 6-slot skin tactile proxy decoded from SDK 2.0.0
        `A3HandApi::touch()` / `kFunTouchData (0x04)` / `zeroTouch()` (`kTouchSlotNum = 6`, modes `0=Adc`,
        `1=Force` / `0x21`, `2=Combined` / `0x22`) via `tactile_proxy.decode_sdk2_touch_slots()`.
      * Strictly separated from motor touch-key IQ feedforward `setTouchIqFeed` (CAN `0x212`, NOT skin tactile).

Hardware Interface:
  - Inputs at 50 Hz (`dt = 0.02 s`):
      * `step_sdk2_deg(q20_meas_deg, qd20_meas_deg_s)` in native SDK 2.0.0 degrees (`a3::Joint` 0..19)
      * `step(q20_meas_rad, qd20_meas_rad_s)` in radians (still strictly SDK 2.0.0 rotary-limit clamped)
  - Output at 50 Hz:
      * `q20_cmd_deg` (`float32[20]`) / `q20_cmd_rad`: safe position target (slew-rate clamped, URDF + SDK 2.0.0
        rotary-limit clamped, smooth cosine startup ramp, safe release via `safe_release_target_sdk2_deg()`)
      * `telemetry`: dict with hand side, SDK 2.0.0 version, gait phase, cadence Hz, tracking deflection,
        and pure-proprioceptive bottom-out `stall_detected`.

Direct CLI dry-run:
    python3 -m a32_knob_sim2real.deploy_real_hand --bundle <dual_or_side_bundle> --hand-side left --dry-run
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import argparse
import json
import math
from pathlib import Path
import signal
import threading
import time
from typing import Any

import numpy as np

from a32_knob_sim2real.gait_math import (
    ACT_DIM,
    BASE_FREQ_HZ,
    BLEND_STEPS,
    CONTROL_DT,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    POLICY_OBS_DIM,
    TACTILE_SIM_FORCE_FULL_SCALE_N,
    ProprioceptionHistory,
    compute_residual_target_20,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    sdk2_rotary_violations,
    validate_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    SDK2_TOUCH_PROTOCOL,
    TACTILE_FEATURE_DIM,
    TOUCH_MODE_COMBINED,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    VALID_MODALITIES,
    TactileContractError,
    TactileFrame,
    TactileProxyConfig,
    TouchSlotReading,
    assemble_actor_observation,
    build_modality_metadata,
    decode_sdk2_touch_slots,
    tactile_contract_check,
    tactile_feature_dim_for_modality,
)

# Optional SDK 2.0.0 tactile telemetry roadmap constants (`AGIMani/a3.2_cpp_sdk_v2` `Types.h`).
SDK2_TOUCH_SLOT_NUM = 6
SDK2_TOUCH_CMD_FORCE = 0x21
SDK2_TOUCH_CMD_COMBINED = 0x22


A32_JOINT_ORDER = A32_URDF_JOINT_ORDER
# Backwards-compatible alias kept for existing callers.
A32_LEFT_JOINT_ORDER = A32_URDF_JOINT_ORDER


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, dtype=np.float64)
    var = np.var(x, dtype=np.float64)
    return ((x - mean) / math.sqrt(float(var) + eps)) * w + b


def _extract_strict_npz_int(arr: np.ndarray, name: str) -> int:
    a = np.asarray(arr)
    if a.ndim != 0 or a.dtype == np.bool_ or a.dtype.kind not in ("i", "u"):
        raise ValueError(f"NPZ key {name!r} must be a non-bool integer scalar, got shape={a.shape}, dtype={a.dtype}")
    return int(a.item())


class PureNumpyActor:
    """Exact pure-NumPy 197D (`no_tactile`) or 233D (`with_tactile`) -> 256 -> 256 -> 13 MLP."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz) as d:
            self.policy_obs_dim = _extract_strict_npz_int(d["policy_obs_dim"], "policy_obs_dim")
            self.act_dim = _extract_strict_npz_int(d["act_dim"], "act_dim")
            valid_dims = (POLICY_OBS_DIM, POLICY_OBS_DIM + TACTILE_FEATURE_DIM)
            if self.policy_obs_dim not in valid_dims or self.act_dim != ACT_DIM:
                raise ValueError(
                    f"Unsupported actor dims: policy_obs_dim={self.policy_obs_dim} (expected one of {valid_dims}), "
                    f"act_dim={self.act_dim} (expected {ACT_DIM})"
                )
            self.obs_mean = np.asarray(d["obs_mean"], dtype=np.float64).copy()
            obs_var = np.asarray(d["obs_var"], dtype=np.float64).copy()
            obs_eps = float(np.asarray(d["obs_eps"]).item())
            self.clip_obs = float(np.asarray(d["clip_obs"]).item())
            self.w0 = np.asarray(d["w0"], dtype=np.float64).copy()
            self.b0 = np.asarray(d["b0"], dtype=np.float64).copy()
            self.ln0_w = np.asarray(d["ln0_w"], dtype=np.float64).copy()
            self.ln0_b = np.asarray(d["ln0_b"], dtype=np.float64).copy()
            self.ln0_eps = float(np.asarray(d["ln0_eps"]).item())
            self.w1 = np.asarray(d["w1"], dtype=np.float64).copy()
            self.b1 = np.asarray(d["b1"], dtype=np.float64).copy()
            self.ln1_w = np.asarray(d["ln1_w"], dtype=np.float64).copy()
            self.ln1_b = np.asarray(d["ln1_b"], dtype=np.float64).copy()
            self.ln1_eps = float(np.asarray(d["ln1_eps"]).item())
            self.w_out = np.asarray(d["w_out"], dtype=np.float64).copy()
            self.b_out = np.asarray(d["b_out"], dtype=np.float64).copy()

        for name, arr in (
            ("obs_mean", self.obs_mean),
            ("obs_var", obs_var),
            ("w0", self.w0),
            ("b0", self.b0),
            ("ln0_w", self.ln0_w),
            ("ln0_b", self.ln0_b),
            ("w1", self.w1),
            ("b1", self.b1),
            ("ln1_w", self.ln1_w),
            ("ln1_b", self.ln1_b),
            ("w_out", self.w_out),
            ("b_out", self.b_out),
        ):
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in actor weight/stat {name!r}")
        for name, val in (
            ("obs_eps", obs_eps),
            ("clip_obs", self.clip_obs),
            ("ln0_eps", self.ln0_eps),
            ("ln1_eps", self.ln1_eps),
        ):
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"Actor scalar {name!r} must be finite > 0, got {val!r}")
        if np.any(obs_var < 0.0):
            raise ValueError("Actor obs_var contains negative variance entries")
        self.obs_inv_std = 1.0 / np.sqrt(obs_var + obs_eps)
        if not np.isfinite(self.obs_inv_std).all():
            raise ValueError("Non-finite obs_inv_std in PureNumpyActor")

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(actor_obs, dtype=np.float64).reshape(self.policy_obs_dim)
        if not np.isfinite(x).all():
            raise ValueError("PureNumpyActor received non-finite actor_obs")
        x = np.clip((x - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h0 = np.tanh(_layer_norm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(_layer_norm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        act = self.w_out @ h1 + self.b_out
        if not np.isfinite(act).all():
            raise RuntimeError("PureNumpyActor produced non-finite action output")
        return np.clip(act, -1.0, 1.0).astype(np.float32)


def resolve_side_bundle_dir(
    bundle_dir: Path | str,
    hand_side: str | None = None,
    *,
    expected_obs_modality: str | None = None,
) -> Path:
    """Resolve either a single-side bundle directory OR a dual-hand (`left/` + `right/`) root."""
    bdir = Path(bundle_dir)
    if (bdir / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(
            bdir,
            require_both_ready=False,
            expected_obs_modality=expected_obs_modality,
        )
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
    """Hardware-ready 50 Hz Dual-Modality (`no_tactile` / `with_tactile`) Controller with SDK 2.0.0 safety guardrails."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        hand_side: str | None = None,
        obs_modality: str | None = None,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.5,
        startup_ramp_s: float = 0.0,
        stall_err_thresh_rad: float = 0.16,
        stall_hold_s: float = 1.2,
        enforce_sdk2_limits: bool = True,
        tactile_config: TactileProxyConfig | None = None,
        tactile_zero_baseline: np.ndarray | Sequence[float] | None = None,
        tactile_calibration_gain: np.ndarray | Sequence[float] | None = None,
        tactile_combined_layout: str | None = None,
        dry_run: bool = False,
        allow_uncalibrated_tactile: bool = False,
        require_hardware_calibrated: bool = False,
        min_freq_hz: float = MIN_FREQ_HZ,
        max_freq_hz: float = MAX_FREQ_HZ,
        residual_scale: float = 1.0,
        blend_steps: int = BLEND_STEPS,
    ):
        if obs_modality is not None and obs_modality not in VALID_MODALITIES:
            raise TactileContractError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_MODALITIES}")
        bdir = resolve_side_bundle_dir(bundle_dir, hand_side=hand_side)
        self.bundle_dir = bdir
        self.cfg = json.loads((bdir / "deploy_config.json").read_text())
        self.hand_side = str(self.cfg.get("hand_side", "left"))
        self.hand_model = str(self.cfg.get("hand_model", A3_HAND_MODEL_LEGACY))
        self.sdk_version = str(self.cfg.get("sdk_version", A3_SDK_VERSION))
        if not self.sdk_version.startswith("2.0."):
            raise ValueError(
                f"Unsupported sdk_version={self.sdk_version!r}; real-robot deployment strictly requires SDK {A3_SDK_VERSION} (zero SDK 1.x fallback)."
            )
        self.screw_direction = str(self.cfg.get("screw_direction", "cw_tighten"))
        self.enforce_sdk2_limits = bool(enforce_sdk2_limits)
        if self.hand_side == "right":
            self.hardware_linkage_note = self.cfg.get("right_hand_linkage_note", RIGHT_HAND_SDK2_LINKAGE_NOTE)
        else:
            self.hardware_linkage_note = ""

        self.actor = PureNumpyActor(bdir / "actor_policy_weights.npz")

        # Strict deploy-time dual-modality contract verification via `tactile_contract_check()`:
        # Legacy pre-2x2 bundles without a `modality` field are accepted as `no_tactile` ONLY if their Actor
        # weights are strictly 197D; overlay `self.cfg` on top of canonical defaults so recursive forbidden-key
        # checks (`uses_iq_feed_0x212`, `setTouchIqFeed`, `0x212`, `priv_obs`) ALWAYS scan the legacy config!
        if "modality" in self.cfg:
            contract_meta: Mapping[str, Any] = self.cfg
        else:
            if self.actor.policy_obs_dim != POLICY_OBS_DIM:
                raise TactileContractError(
                    f"Bundle {bdir} omits 'modality' metadata yet has policy_obs_dim={self.actor.policy_obs_dim} != {POLICY_OBS_DIM}."
                )
            defaults = build_modality_metadata(
                MODALITY_NO_TACTILE,
                proprio_obs_dim=POLICY_OBS_DIM,
                hand_side=self.hand_side,
            )
            contract_meta = {**defaults, **self.cfg}
        expected_mod = obs_modality if obs_modality is not None else str(contract_meta.get("modality", MODALITY_NO_TACTILE))
        self.dry_run = bool(dry_run)
        self.allow_uncalibrated_tactile = bool(allow_uncalibrated_tactile)
        effective_require_hw_cal = bool(require_hardware_calibrated) or (
            (not self.dry_run)
            and (expected_mod == MODALITY_WITH_TACTILE)
            and (not self.allow_uncalibrated_tactile)
        )
        self.modality_contract = tactile_contract_check(
            contract_meta,
            expected_modality=expected_mod,
            actor_obs_dim=self.actor.policy_obs_dim,
            expected_hand_side=self.hand_side,
            require_hardware_calibrated=effective_require_hw_cal,
        )
        self.obs_modality = expected_mod
        raw_tactile_scale = self.cfg.get("tactile_sim_force_full_scale_n", TACTILE_SIM_FORCE_FULL_SCALE_N)
        if isinstance(raw_tactile_scale, (bool, np.bool_)) or not isinstance(
            raw_tactile_scale, (int, float, np.integer, np.floating)
        ):
            raise TactileContractError(
                f"Invalid tactile_sim_force_full_scale_n={raw_tactile_scale!r}; expected finite float > 0"
            )
        default_force_scale_n = float(raw_tactile_scale)
        if not (math.isfinite(default_force_scale_n) and default_force_scale_n > 0.0):
            raise TactileContractError(
                f"Invalid tactile_sim_force_full_scale_n={raw_tactile_scale!r}; expected finite float > 0"
            )
        self.tactile_config = (
            tactile_config
            if tactile_config is not None
            else TactileProxyConfig(force_full_scale=default_force_scale_n)
        )
        self.tactile_zero_baseline = tactile_zero_baseline
        self.tactile_calibration_gain = tactile_calibration_gain
        self.tactile_combined_layout = tactile_combined_layout
        self._prev_tactile_force: np.ndarray | None = None
        self._prev_tactile_valid: np.ndarray | None = None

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
        self.min_freq_hz = float(min_freq_hz)
        self.max_freq_hz = float(max_freq_hz)
        self.residual_scale = float(residual_scale)
        self.blend_steps = int(blend_steps)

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
        self._prev_tactile_force = None
        self._prev_tactile_valid = None
        self.hist.reset(q0[:12], self.q_cmd20[:12])

    def reset_sdk2_deg(self, q20_current_deg: np.ndarray | None = None) -> None:
        """Reset controller from SDK 2.0.0 joint angles in degrees."""
        self.reset(None if q20_current_deg is None else sdk2_deg_to_rad(q20_current_deg))

    def _resolve_tactile_frame(
        self,
        *,
        touch_slots: Sequence[TouchSlotReading | Mapping[str, Any] | Any] | None,
        tactile_frame: TactileFrame | None,
        combined_layout: str | None,
    ) -> TactileFrame | None:
        if self.obs_modality == MODALITY_NO_TACTILE:
            if touch_slots is not None or tactile_frame is not None:
                raise TactileContractError(
                    "Zero-leakage violation: tactile input provided to a 'no_tactile' pure-proprioception controller."
                )
            return None
        if touch_slots is not None and tactile_frame is not None:
            raise TactileContractError("Provide either touch_slots or tactile_frame, not both.")
        if touch_slots is None and tactile_frame is None:
            raise TactileContractError(
                "Missing tactile input: 'with_tactile' policy requires SDK 2.0.0 kFunTouchData (0x04) "
                "touch_slots (or pre-decoded TactileFrame)."
            )
        if touch_slots is not None:
            eff_layout = combined_layout if combined_layout is not None else self.tactile_combined_layout
            frame = decode_sdk2_touch_slots(
                touch_slots,
                config=self.tactile_config,
                zero_baseline=self.tactile_zero_baseline,
                calibration_gain=self.tactile_calibration_gain,
                prev_force_norm=self._prev_tactile_force,
                prev_valid_mask=self._prev_tactile_valid,
                combined_layout=eff_layout,
                calibrated_for_hardware=bool(self.cfg.get("calibrated_for_hardware", False)),
            )
            self._prev_tactile_force = frame.force_norm.copy()
            self._prev_tactile_valid = frame.valid_mask.copy()
            return frame
        if not isinstance(tactile_frame, TactileFrame):
            raise TactileContractError(f"Expected TactileFrame, got {type(tactile_frame).__name__}")
        self._prev_tactile_force = tactile_frame.force_norm.copy()
        self._prev_tactile_valid = tactile_frame.valid_mask.copy()
        return tactile_frame

    def step(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | Mapping[str, Any] | Any] | None = None,
        tactile_frame: TactileFrame | None = None,
        combined_layout: str | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick using real proprioception (+ SDK 2.0.0 `TouchSlot` in `with_tactile` mode)."""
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
            # Enforce modality hygiene during startup ramp as well (reject tactile stream on no_tactile!).
            if self.obs_modality == MODALITY_NO_TACTILE and (touch_slots is not None or tactile_frame is not None):
                raise TactileContractError(
                    "Zero-leakage violation: tactile input provided to a 'no_tactile' controller during startup ramp."
                )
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
                "obs_modality": self.obs_modality,
                "sdk_version": A3_SDK_VERSION,
                "step": self.step_idx,
                "phi": 0.0,
                "freq_hz": 0.0,
                "err_rms_rad": float(np.sqrt(np.mean((self.q_cmd20[:12] - q_meas[:12]) ** 2))),
                "stall_detected": False,
            }

        # Build exact 197D pure-proprioception vector (+ 36D SDK 2.0.0 skin tactile in `with_tactile` mode)
        obs197 = self.hist.build(
            q_meas[:12],
            qd_meas[:12],
            self.q_cmd20[:12],
            self.prev_act13,
            self.phi,
            self.freq_hz,
            push_history=True,
        )
        t_frame = self._resolve_tactile_frame(
            touch_slots=touch_slots,
            tactile_frame=tactile_frame,
            combined_layout=combined_layout,
        )
        actor_obs = assemble_actor_observation(
            obs197,
            t_frame,
            modality=self.obs_modality,
            expected_proprio_dim=POLICY_OBS_DIM,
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
            step_idx=self.policy_step_idx,
            dt=self.dt,
            blend_steps=self.blend_steps,
            min_freq_hz=self.min_freq_hz,
            max_freq_hz=self.max_freq_hz,
            residual_scale=self.residual_scale,
        )
        q_des = self._clamp_target20(q_des)
        if apply_slew_clamp:
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
        else:
            q_out = q_des

        # Pure-proprioceptive bottom-out / torque-stall monitor
        err_rms = float(np.sqrt(np.mean((self.q_cmd20[:12] - q_meas[:12]) ** 2)))
        self.err_ema = 0.90 * self.err_ema + 0.10 * err_rms
        if self.policy_step_idx > self.blend_steps + 40 and self.err_ema >= self.stall_err_thresh:
            self.stall_counter += 1
        else:
            self.stall_counter = max(0, self.stall_counter - 1)
        if self.stall_counter >= self.stall_hold_steps:
            self.stall_detected = True

        self.prev_act13 = act13.copy()
        self.q_cmd20 = q_out.copy()
        self.step_idx += 1
        self.policy_step_idx += 1
        tel: dict[str, Any] = {
            "mode": "screwing",
            "hand_side": self.hand_side,
            "obs_modality": self.obs_modality,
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
        if t_frame is not None:
            tel["tactile_valid_slots"] = int(np.sum(t_frame.valid_mask > 0.5))
            tel["tactile_nan_replaced"] = int(t_frame.nan_replaced_count)
        return q_out.copy(), tel

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | Mapping[str, Any] | Any] | None = None,
        tactile_frame: TactileFrame | None = None,
        combined_layout: str | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz tick in native A3 C++ SDK 2.0.0 degree units (`setJointAnglesDeg` ready)."""
        q_rad = sdk2_deg_to_rad(q20_meas_deg)
        qd_rad_s = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        q_cmd_rad, tel = self.step(
            q_rad,
            qd_rad_s,
            touch_slots=touch_slots,
            tactile_frame=tactile_frame,
            combined_layout=combined_layout,
            apply_slew_clamp=apply_slew_clamp,
        )
        q_cmd_deg = rad_to_sdk2_deg(q_cmd_rad, strict=True)
        return q_cmd_deg, tel

    def safe_release_target(self) -> np.ndarray:
        """Return wide safe pre-approach open posture (rad) for clean withdrawal after screwing finishes."""
        return self._clamp_target20(self.q_start20.copy())

    def safe_release_target_sdk2_deg(self) -> np.ndarray:
        """Return wide safe pre-approach open posture in SDK 2.0.0 degrees (`float32[20]`)."""
        return rad_to_sdk2_deg(self.safe_release_target(), strict=True)


def _synthetic_sdk2_touch_slots(step_idx: int, *, combined_layout: str = "chw") -> list[TouchSlotReading]:
    """Generate synthetic 6-slot SDK 2.0.0 `kFunTouchData (0x04)` readings for offline `with_tactile` dry-run."""
    phase = 0.08 * step_idx
    slots: list[TouchSlotReading] = []
    for slot_i in range(TOUCH_SLOT_COUNT):
        base = 0.35 + 0.15 * math.sin(phase + 0.9 * slot_i) if slot_i < 3 else 0.0
        if slot_i == 5:
            # Exercise offline palm slot (valid=False) every 5th tick
            is_valid = (step_idx % 5) != 0
            vals = np.zeros((2, 2), dtype=np.float64)
            slots.append(TouchSlotReading(rows=2, cols=2, mode=TOUCH_MODE_FORCE, valid=is_valid, vals=vals, slot_index=slot_i))
        elif slot_i == 1:
            # Exercise SDK 2.0.0 Combined mode (2) with explicit 2x2x2 combined_layout & periodic NaN taxel masking
            adc_g = np.full((2, 2), base * 0.9, dtype=np.float64)
            frc_g = np.full((2, 2), base, dtype=np.float64)
            if step_idx % 7 == 0:
                frc_g[0, 1] = float("nan")
            arr = np.stack([adc_g, frc_g], axis=0) if combined_layout == "chw" else np.stack([adc_g, frc_g], axis=-1)
            slots.append(
                TouchSlotReading(
                    rows=2,
                    cols=2,
                    mode=TOUCH_MODE_COMBINED,
                    valid=True,
                    vals=arr,
                    slot_index=slot_i,
                    combined_layout=combined_layout,
                )
            )
        else:
            grid = np.full((2, 2), max(0.0, base), dtype=np.float64)
            if slot_i == 0 and step_idx % 11 == 0:
                grid[1, 0] = float("nan")
            slots.append(TouchSlotReading(rows=2, cols=2, mode=TOUCH_MODE_FORCE, valid=True, vals=grid, slot_index=slot_i))
    return slots


def run_sdk2_dry_run(
    bundle_dir: Path | str,
    *,
    hand_side: str | None = None,
    obs_modality: str | None = None,
    seconds: float = 10.0,
    startup_ramp_s: float = 1.0,
    slew_rate_rad_s: float = 4.5,
    require_v12: bool = False,
    combined_layout: str = "chw",
) -> dict[str, Any]:
    """Run an offline 50 Hz SDK 2.0.0 dry-run verifying degree framing, modality contract, rotary limits, slew, stall & safe release."""
    ctrl = Sim2RealKnobController(
        bundle_dir,
        hand_side=hand_side,
        obs_modality=obs_modality,
        dt=CONTROL_DT,
        slew_rate_rad_s=slew_rate_rad_s,
        startup_ramp_s=startup_ramp_s,
        enforce_sdk2_limits=True,
        tactile_combined_layout=combined_layout,
        dry_run=True,
    )
    if require_v12 and ctrl.hand_model != A3_HAND_MODEL_V12:
        raise ValueError(f"Expected hand_model={A3_HAND_MODEL_V12!r}, got {ctrl.hand_model!r}")

    q_deg = np.zeros(20, dtype=np.float64)
    qd_deg = np.zeros(20, dtype=np.float64)
    ctrl.reset_sdk2_deg(q_deg)

    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"seconds must be a finite positive duration, got {seconds!r}")
    n_steps = max(1, int(round(seconds / CONTROL_DT)))
    infer_us = []
    max_slew_rad_s = 0.0
    prev_cmd_rad = np.deg2rad(q_deg)
    rotary_violations = 0
    nan_replaced_total = 0
    last_tel: dict[str, Any] = {}
    is_tactile = ctrl.obs_modality == MODALITY_WITH_TACTILE

    for step_i in range(n_steps):
        slots = _synthetic_sdk2_touch_slots(step_i, combined_layout=combined_layout) if is_tactile else None
        t0 = time.perf_counter()
        cmd_deg, tel = ctrl.step_sdk2_deg(
            q_deg,
            qd_deg,
            touch_slots=slots,
            combined_layout=combined_layout if is_tactile else None,
            apply_slew_clamp=True,
        )
        infer_us.append((time.perf_counter() - t0) * 1e6)
        last_tel = tel
        nan_replaced_total += int(tel.get("tactile_nan_replaced", 0))

        cmd_rad = np.deg2rad(cmd_deg.astype(np.float64))
        if sdk2_rotary_violations(cmd_rad):
            rotary_violations += 1
        max_slew_rad_s = max(max_slew_rad_s, float(np.max(np.abs(cmd_rad - prev_cmd_rad)) / CONTROL_DT))
        prev_cmd_rad = cmd_rad

        q_next = 0.70 * q_deg + 0.30 * cmd_deg.astype(np.float64)
        qd_deg = (q_next - q_deg) / CONTROL_DT
        q_deg = q_next

    # Verify bottom-out stall detection triggers cleanly when encoders are held frozen at knob contact
    ctrl_stall = Sim2RealKnobController(
        bundle_dir,
        hand_side=hand_side,
        obs_modality=ctrl.obs_modality,
        dt=CONTROL_DT,
        slew_rate_rad_s=slew_rate_rad_s,
        startup_ramp_s=0.0,
        enforce_sdk2_limits=True,
        tactile_combined_layout=combined_layout,
        dry_run=True,
    )
    q_frozen_deg = np.zeros(20, dtype=np.float64)
    ctrl_stall.reset_sdk2_deg(q_frozen_deg)
    stall_triggered = False
    for st_i in range(180):
        st_slots = _synthetic_sdk2_touch_slots(st_i, combined_layout=combined_layout) if is_tactile else None
        _, st_tel = ctrl_stall.step_sdk2_deg(
            q_frozen_deg,
            np.zeros(20, dtype=np.float64),
            touch_slots=st_slots,
            combined_layout=combined_layout if is_tactile else None,
            apply_slew_clamp=True,
        )
        if st_tel["stall_detected"]:
            stall_triggered = True
            break

    if not stall_triggered:
        raise RuntimeError("Bottom-out stall detector failed to trigger during frozen-encoder self-test")

    q_rel_deg = ctrl.safe_release_target_sdk2_deg()
    if q_rel_deg.shape != (20,) or q_rel_deg.dtype != np.float32:
        raise RuntimeError(f"Invalid safe_release_target_sdk2_deg shape/dtype: {q_rel_deg.shape}, {q_rel_deg.dtype}")
    if sdk2_rotary_violations(np.deg2rad(q_rel_deg.astype(np.float64))):
        raise RuntimeError("safe_release_target_sdk2_deg violated SDK 2.0.0 rotary limits")
    if rotary_violations != 0:
        raise RuntimeError(f"Dry-run observed {rotary_violations} SDK 2.0.0 rotary limit violation(s)")

    return {
        "bundle_dir": str(ctrl.bundle_dir),
        "hand_model": ctrl.hand_model,
        "hand_side": ctrl.hand_side,
        "obs_modality": ctrl.obs_modality,
        "policy_obs_dim": int(ctrl.actor.policy_obs_dim),
        "tactile_feature_dim": tactile_feature_dim_for_modality(ctrl.obs_modality),
        "screw_direction": ctrl.screw_direction,
        "sdk_version": A3_SDK_VERSION,
        "steps": n_steps,
        "mean_infer_us": round(float(np.mean(infer_us)), 1),
        "p99_infer_us": round(float(np.percentile(infer_us, 99)), 1),
        "max_slew_rad_s": round(max_slew_rad_s, 3),
        "rotary_violations": rotary_violations,
        "final_mode": last_tel.get("mode"),
        "final_freq_hz": last_tel.get("freq_hz"),
        "safe_release_deg_range": [round(float(q_rel_deg.min()), 2), round(float(q_rel_deg.max()), 2)],
        "stall_detector_verified": stall_triggered,
        "right_hand_linkage_note": ctrl.hardware_linkage_note or None,
        "tactile_contract": {
            "modality": ctrl.obs_modality,
            "touch_protocol": SDK2_TOUCH_PROTOCOL if is_tactile else "none",
            "sdk2_touch_slot_num": SDK2_TOUCH_SLOT_NUM if is_tactile else 0,
            "combined_layout": combined_layout if is_tactile else None,
            "tactile_nan_replaced_total": nan_replaced_total,
            "uses_iq_feed_0x212": False,
        },
        "tactile_roadmap": {
            "required_for_current_policy": is_tactile,
            "sdk2_touch_slot_num": SDK2_TOUCH_SLOT_NUM,
            "sdk2_modes": {"force": hex(SDK2_TOUCH_CMD_FORCE), "combined": hex(SDK2_TOUCH_CMD_COMBINED)},
        },
    }


def _parse_vec3_arg(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise argparse.ArgumentTypeError(f"Expected 3 finite comma-separated floats, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _install_sigterm_guard() -> tuple[bool, Any]:
    """Install a SIGTERM -> KeyboardInterrupt handler on the main thread; return `(installed, prev)`."""
    if threading.current_thread() is not threading.main_thread():
        return False, None
    prev = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum} (SIGTERM)")

    signal.signal(signal.SIGTERM, _on_sigterm)
    return True, prev


def run_single_screw_live_session(
    ctrl: Sim2RealKnobController,
    *,
    hand_transport: Any,
    arm: Any | None = None,
    target_screw_xyz_m: Sequence[float] | None = None,
    board_rpy_deg: Sequence[float] | None = None,
    orient_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
    nudge_rpy_deg: Sequence[float] | None = None,
    align_only: bool = False,
    seconds: float = 12.0,
    retract_z_m: float = 0.045,
    max_motor_current_a: float = 1.80,
    open_verify_tol_deg: float = 5.0,
    open_verify_timeout_s: float = 2.0,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Execute a fail-closed single-screw hardware session with optional Tianji arm alignment & rigid wrist hold."""
    from a32_knob_sim2real.hand_transport import open_hand_and_verify
    from a32_knob_sim2real.tianji_arm import (
        compute_board_hole_palm_se3,
        default_board_pose_in_arm_base,
        require_bundle_hand_pose,
    )

    nom_pos: list[float] | None = None
    nom_quat: list[float] | None = None
    eff_target_xyz: Sequence[float]
    eff_board_rpy: Sequence[float]
    if arm is not None:
        nom_pos, nom_quat = require_bundle_hand_pose(ctrl.cfg, context="single_screw_live")
        def_xyz, def_rpy = default_board_pose_in_arm_base(ctrl.hand_side)
        eff_target_xyz = (
            getattr(arm, "board_origin_xyz_m", def_xyz) if target_screw_xyz_m is None else target_screw_xyz_m
        )
        eff_board_rpy = (
            getattr(arm, "board_rpy_deg", def_rpy) if board_rpy_deg is None else board_rpy_deg
        )
    else:
        eff_target_xyz = (0.0, 0.0, 0.0) if target_screw_xyz_m is None else target_screw_xyz_m
        eff_board_rpy = (0.0, 0.0, 0.0) if board_rpy_deg is None else board_rpy_deg

    align_rec: dict[str, Any] | None = None
    nudge_rec: dict[str, Any] | None = None
    retract_rec: dict[str, Any] | None = None
    ticks_run = 0
    stall_detected = False
    estop_triggered = False
    estop_reason = ""

    sigterm_installed, prev_sigterm = _install_sigterm_guard()
    try:
        # Step 1: Drain any queued telemetry, read initial hand state, and smoothly open + verify encoders BEFORE arm motion
        hand_transport.poll(timeout_s=0.02)
        q_meas_deg, _, _ = hand_transport.read_joint_state_sdk2_deg()
        ctrl.reset_sdk2_deg(q_meas_deg)
        q_open_deg = ctrl.safe_release_target_sdk2_deg()
        open_hand_and_verify(
            hand_transport,
            q_open_deg,
            dt=ctrl.dt,
            tol_deg=open_verify_tol_deg,
            timeout_s=open_verify_timeout_s,
            sleep_fn=sleep_fn,
        )

        # Step 2: Optional Tianji MARVIN arm wrist positioning & orientation alignment
        if arm is not None:
            assert nom_pos is not None and nom_quat is not None
            T_palm = compute_board_hole_palm_se3(
                board_origin_xyz_m=eff_target_xyz,
                board_rpy_deg=eff_board_rpy,
                hole_xy_m=(0.0, 0.0),
                z_lift_m=0.0,
                nominal_palm_in_knob_xyz_m=nom_pos,
                nominal_palm_quat_wxyz=nom_quat,
                orient_rpy_deg=orient_rpy_deg,
            )
            align_rec = arm.align_palm_pose(T_palm, hand_verified_open=True, lock_after=True)
            hand_transport.poll(timeout_s=0.02)
            if nudge_rpy_deg is not None and any(abs(float(v)) > 1e-6 for v in nudge_rpy_deg):
                open_hand_and_verify(
                    hand_transport,
                    q_open_deg,
                    dt=ctrl.dt,
                    ramp_s=0.10,
                    tol_deg=open_verify_tol_deg,
                    timeout_s=open_verify_timeout_s,
                    sleep_fn=sleep_fn,
                )
                nudge_rec = arm.nudge_palm_rpy_deg(nudge_rpy_deg, hand_verified_open=True)
                hand_transport.poll(timeout_s=0.02)
            if align_only:
                return {
                    "mode": "align_only",
                    "hand_side": ctrl.hand_side,
                    "obs_modality": ctrl.obs_modality,
                    "sdk_version": A3_SDK_VERSION,
                    "arm_aligned": align_rec,
                    "arm_nudged": nudge_rec,
                    "arm_locked": bool(arm.is_locked()),
                    "ticks": 0,
                }
            arm.lock_for_tightening()

        # Drain post-alignment telemetry and re-anchor controller from freshly verified open encoders
        hand_transport.poll(timeout_s=0.02)
        q_meas_deg, _, _ = hand_transport.read_joint_state_sdk2_deg()
        ctrl.reset_sdk2_deg(q_meas_deg)

        # Step 3: 50 Hz fixed-wrist A3.2 finger screwing loop (arm strictly locked; monotonic deadline pacing!)
        n_steps = max(1, int(round(float(seconds) / ctrl.dt)))
        is_tactile = ctrl.obs_modality == MODALITY_WITH_TACTILE
        next_tick = time.monotonic()
        for _ in range(n_steps):
            if arm is not None and not arm.is_locked():
                raise RuntimeError("ARM INTERLOCK: Tianji arm unlocked unexpectedly during 50 Hz screwing!")
            hand_transport.poll(timeout_s=0.005)
            q_meas_deg, curr_a, slots = hand_transport.read_joint_state_sdk2_deg()
            if not np.isfinite(curr_a).all() or float(np.max(np.abs(curr_a))) > float(max_motor_current_a):
                raise RuntimeError(f"OVER-CURRENT ABORT: max motor current {float(np.max(np.abs(curr_a))):.2f} A")
            q_cmd_deg, tel = ctrl.step_sdk2_deg(
                q_meas_deg,
                None,
                touch_slots=slots if is_tactile else None,
                apply_slew_clamp=True,
            )
            hand_transport.send_joint_angles_deg(q_cmd_deg)
            ticks_run += 1
            if tel.get("stall_detected"):
                stall_detected = True
                break
            next_tick += ctrl.dt
            rem = next_tick - time.monotonic()
            if rem > 0.0:
                sleep_fn(rem)

        # Step 4: Smooth finger open release + encoder verification BEFORE safe arm retract
        open_hand_and_verify(
            hand_transport,
            ctrl.safe_release_target_sdk2_deg(),
            dt=ctrl.dt,
            tol_deg=open_verify_tol_deg,
            timeout_s=open_verify_timeout_s,
            sleep_fn=sleep_fn,
        )
        if arm is not None and float(retract_z_m) > 0.0:
            retract_rec = arm.retract_safe(lift_z_m=float(retract_z_m), hand_verified_open=True)
    except BaseException as exc:
        estop_triggered = True
        estop_reason = f"{type(exc).__name__}: {exc}"
        try:
            hand_transport.estop(estop_reason)
        except Exception:
            pass
        if arm is not None:
            try:
                arm.trigger_estop(estop_reason)
            except Exception:
                pass
        raise
    finally:
        if sigterm_installed:
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "mode": "live_single_screw",
        "hand_side": ctrl.hand_side,
        "obs_modality": ctrl.obs_modality,
        "sdk_version": A3_SDK_VERSION,
        "ticks": ticks_run,
        "stall_detected": stall_detected,
        "estop_triggered": estop_triggered,
        "arm_aligned": align_rec,
        "arm_nudged": nudge_rec,
        "arm_retracted": retract_rec,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="A3.2_v1.2 + SDK 2.0.0 pure-NumPy single-knob deployment CLI")
    p.add_argument("--bundle", type=Path, required=True, help="Single-side bundle dir OR dual-hand bundle root")
    p.add_argument("--hand-side", choices=("left", "right"), default=None, help="Select left or right side")
    p.add_argument(
        "--obs-modality",
        choices=VALID_MODALITIES,
        default=None,
        help="Require specific observation modality (default: auto-verify against bundle metadata)",
    )
    p.add_argument("--combined-layout", choices=("chw", "hwc"), default="chw", help="3D layout for SDK 2.0.0 Combined TouchSlot")
    p.add_argument("--dry-run", action="store_true", help="Run offline SDK 2.0.0 framing, limit, stall & release verification")
    p.add_argument("--preflight", action="store_true", help="Run pure-CPU hardware & transform preflight audit and exit")
    p.add_argument(
        "--allow-uncalibrated-tactile",
        action="store_true",
        help="Bench opt-in to load uncalibrated with_tactile bundles in live mode (default: fail closed)",
    )
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--startup-ramp-s", type=float, default=1.0)
    p.add_argument("--slew-rate", type=float, default=4.5)
    p.add_argument("--require-v12", action="store_true", help="Fail if bundle hand_model is not A3.2_v1.2")

    # Optional Tianji MARVIN 7-DoF arm & A3.2 hand live hardware flags
    p.add_argument("--arm-backend", choices=("none", "tianji"), default="none", help="Arm positioning backend (default: none)")
    p.add_argument("--arm-ip", type=str, default=None, help="Tianji MARVIN controller IPv4 address")
    p.add_argument("--tianji-sdk-root", type=Path, default=None, help="Path to local AGIMani/a3.2-tianji-arm-hand-control clone")
    p.add_argument("--target-screw-xyz", type=_parse_vec3_arg, default=None, help="Screw origin x,y,z (m) in MARVIN arm local base (default: column side-mount rig)")
    p.add_argument("--board-rpy-deg", type=_parse_vec3_arg, default=None, help="Board roll,pitch,yaw (deg) in MARVIN arm local base (default: column side-mount rig)")
    p.add_argument("--orient-rpy-deg", type=_parse_vec3_arg, default=(0.0, 0.0, 0.0), help="Local palm orientation tweak R,P,Y (deg)")
    p.add_argument("--nudge-rpy-deg", type=_parse_vec3_arg, default=None, help="Bounded incremental palm orientation nudge R,P,Y (deg)")
    p.add_argument("--align-only", action="store_true", help="Align Tianji wrist over screw and hold without starting finger screwing")
    p.add_argument("--hand-transport", choices=("none", "usb", "tcp"), default="none", help="Live A3.2 hand transport")
    p.add_argument("--hand-usb", type=str, default=None, help="A3.2 hand USB CDC device (e.g. /dev/ttyACM0 or auto)")
    p.add_argument("--hand-tcp-host", type=str, default=None, help="A3.2 hand Ethernet TCP host")
    p.add_argument("--hand-tcp-port", type=int, default=5001, help="A3.2 hand Ethernet TCP port (default: 5001)")
    p.add_argument("--hand-hardware-config", type=Path, default=None, help="Optional a32_hardware.json calibration overlay")
    p.add_argument("--allow-unconfirmed-overlay", action="store_true", help="Explicit opt-in for unconfirmed a32_hardware.json overlay")
    p.add_argument("--allow-unset-hand-side", action="store_true", help="Explicit opt-in if H7 Flash hand_side is unset (0)")
    p.add_argument("--confirm-hardware", action="store_true", help="Explicit safety gate required before energizing real hardware")
    p.add_argument("--ack-right-hand-linkage", action="store_true", help="Acknowledge SDK 2.0.0 right-hand linear linkage caveat")
    p.add_argument("--confirm-right-arm-unverified", action="store_true", help="Acknowledge unverified Tianji right-arm (Arm B) mount/control")
    args = p.parse_args(argv)

    if args.preflight:
        from a32_knob_sim2real.preflight_real_deploy import run_preflight_checks

        rep = run_preflight_checks(
            args.bundle,
            hand_side=args.hand_side or "left",
            obs_modality=args.obs_modality,
            task="single_screw",
            tianji_sdk_root=args.tianji_sdk_root,
            hand_hardware_config=args.hand_hardware_config,
            board_origin_xyz_m=args.target_screw_xyz,
            board_rpy_deg=args.board_rpy_deg,
            orient_rpy_deg=args.orient_rpy_deg,
            run_dry_run=bool(args.dry_run),
        )
        print(json.dumps(rep, indent=2))
        if not rep["preflight_passed"]:
            raise SystemExit(1)
        return

    if args.dry_run:
        summary = run_sdk2_dry_run(
            args.bundle,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            seconds=args.seconds,
            startup_ramp_s=args.startup_ramp_s,
            slew_rate_rad_s=args.slew_rate,
            require_v12=args.require_v12,
            combined_layout=args.combined_layout,
        )
        print(json.dumps(summary, indent=2))
        return

    ctrl = Sim2RealKnobController(
        args.bundle,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        dt=CONTROL_DT,
        slew_rate_rad_s=args.slew_rate,
        startup_ramp_s=args.startup_ramp_s,
        enforce_sdk2_limits=True,
        tactile_combined_layout=args.combined_layout,
        dry_run=False,
        allow_uncalibrated_tactile=args.allow_uncalibrated_tactile,
    )
    if args.require_v12 and ctrl.hand_model != A3_HAND_MODEL_V12:
        raise ValueError(f"Expected hand_model={A3_HAND_MODEL_V12!r}, got {ctrl.hand_model!r}")

    if args.arm_backend == "none" and args.hand_transport == "none":
        raise SystemExit(
            f"Controller initialized and verified for {ctrl.hand_side}/{ctrl.obs_modality} (SDK {A3_SDK_VERSION}). "
            f"Pass --hand-transport usb|tcp (and optionally --arm-backend tianji --arm-ip <IP>) with --confirm-hardware "
            f"for live execution, or pass --dry-run / --preflight for offline verification."
        )

    if not args.confirm_hardware:
        raise SystemExit("BLOCKED: Live hardware execution strictly requires --confirm-hardware.")
    if args.hand_transport == "none":
        raise SystemExit("BLOCKED: Live execution requires --hand-transport usb or --hand-transport tcp (zero silent mock fallback).")

    from a32_knob_sim2real.hand_transport import A3HandTransportBridge
    from a32_knob_sim2real.tianji_arm import TianjiMarvinArmAdapter, require_bundle_hand_pose

    hand_bridge = A3HandTransportBridge(
        hand_side=ctrl.hand_side,
        usb_port=args.hand_usb if args.hand_transport == "usb" else None,
        tcp_host=args.hand_tcp_host if args.hand_transport == "tcp" else None,
        tcp_port=args.hand_tcp_port,
        hardware_config_path=args.hand_hardware_config,
        allow_unconfirmed_overlay=args.allow_unconfirmed_overlay,
        allow_unset_hand_side=args.allow_unset_hand_side,
        acknowledge_right_hand_linkage=args.ack_right_hand_linkage,
    )
    arm_adapter = None
    if args.arm_backend == "tianji":
        nom_pos, nom_quat = require_bundle_hand_pose(ctrl.cfg, context="deploy_real_hand CLI")
        arm_adapter = TianjiMarvinArmAdapter(
            ip=args.arm_ip,
            hand_side=ctrl.hand_side,
            hand_model=ctrl.hand_model,
            sdk_root=args.tianji_sdk_root,
            board_origin_xyz_m=args.target_screw_xyz,
            board_rpy_deg=args.board_rpy_deg,
            nominal_palm_in_knob_xyz_m=nom_pos,
            nominal_palm_quat_wxyz=nom_quat,
            orient_rpy_deg=args.orient_rpy_deg,
            confirm_hardware=args.confirm_hardware,
            confirm_right_arm_unverified=args.confirm_right_arm_unverified,
        )

    with hand_bridge:
        if arm_adapter is not None:
            with arm_adapter:
                try:
                    hand_bridge.enable_all_self_motors()
                    arm_adapter.enter_position_mode()
                    hand_bridge.poll(timeout_s=0.02)
                    res = run_single_screw_live_session(
                        ctrl,
                        hand_transport=hand_bridge,
                        arm=arm_adapter,
                        target_screw_xyz_m=args.target_screw_xyz,
                        board_rpy_deg=args.board_rpy_deg,
                        orient_rpy_deg=args.orient_rpy_deg,
                        nudge_rpy_deg=args.nudge_rpy_deg,
                        align_only=args.align_only,
                        seconds=args.seconds,
                    )
                except BaseException as exc:
                    hand_bridge.estop(f"cli_abort:{type(exc).__name__}:{exc}")
                    arm_adapter.trigger_estop(f"cli_abort:{type(exc).__name__}:{exc}")
                    raise
        else:
            try:
                hand_bridge.enable_all_self_motors()
                res = run_single_screw_live_session(
                    ctrl,
                    hand_transport=hand_bridge,
                    arm=None,
                    seconds=args.seconds,
                )
            except BaseException as exc:
                hand_bridge.estop(f"cli_abort:{type(exc).__name__}:{exc}")
                raise
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
