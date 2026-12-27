"""Standalone zero-PyTorch/zero-MuJoCo `SDK 2.0.0` real-robot deployer for `A3.2_v1.2` PH2 screwdriver driving.

Requires ONLY Python 3 + NumPy (zero PyTorch, zero SB3, zero Newton, zero MuJoCo!).
Supports the full 2x2 policy matrix using the approved shared 36D `a32_knob_sim2real/tactile_proxy.py`:
  - `--hand-side {left,right}` (strict mismatch rejection + right-hand linkage check)
  - `--obs-modality {no_tactile,with_tactile}` (strict mismatch rejection; `no_tactile`=152D pure proprioception,
    `with_tactile`=188D = 152D + 36D SDK 2.0.0 `kFunTouchData 0x04 / touch() / zeroTouch()` skin tactile proxy;
    strictly NOT `setTouchIqFeed` CAN `0x212`!)

Safety & Hardware Guardrails:
  - Unconditionally requires `export_manifest.json` + `deploy_config.json` + `actor_policy_weights.npz`.
  - Rejects any non-`A3.2_v1.2`, non-`SDK 2.0.0`, non-`cw_tighten` (e.g. `ccw_loosen`), `bool`-coerced or `NaN`
    metadata, non-zero privilege leakage, or `numpy_vs_pytorch_max_err >= 1e-6`.
  - Enforces `rad_to_sdk2_deg(q_cmd_rad, strict=True)` on EVERY 50 Hz tick.
  - **Latches safety halt / E-stop immediately** on `drop_detected` or `stall_detected`: stops policy execution and
    holds safe clamped pose until explicit `reset()`.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
import hashlib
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
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    TactileContractError,
    TactileFrame,
    TactileProxyConfig,
    TouchSlotReading,
    VALID_MODALITIES,
    assemble_actor_observation,
    decode_sdk2_touch_slots,
    tactile_contract_check,
    tactile_feature_dim_for_modality,
)


ACT_DIM: int = 20
POLICY_PROPRIO_DIM: int = 152
CONTROL_DT: float = 0.02
A32_JOINT_ORDER = A32_URDF_JOINT_ORDER


class DeploymentContractError(ValueError):
    """Raised when a bundle fails A3.2_v1.2, SDK 2.0.0, chirality, modality, or zero-leakage validation."""


def require_strict_float(val: Any, name: str) -> float:
    """Reject `bool`, non-numeric, `NaN`, and `Inf` values (eliminates `float(False)==0.0` & `NaN` bypasses)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise DeploymentContractError(f"{name} must be a non-bool finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise DeploymentContractError(f"{name} must be finite, got {val!r}")
    return f


def require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise DeploymentContractError(f"{name} must be a non-bool int, got {val!r}")
    return int(val)


class StandalonePH2NumpyActor:
    """Zero-dependency pure-NumPy MLP Actor (`152D` or `188D` -> `20D`) with strict finiteness validation."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as z:
            self.policy_obs_dim = require_strict_int(int(z["policy_obs_dim"]), "policy_obs_dim")
            self.act_dim = require_strict_int(int(z["act_dim"]), "act_dim")
            if self.act_dim != ACT_DIM:
                raise DeploymentContractError(f"Expected act_dim={ACT_DIM}, got {self.act_dim}")
            self.obs_mean = z["obs_mean"].astype(np.float64)
            self.obs_var = z["obs_var"].astype(np.float64)
            self.obs_eps = require_strict_float(float(z["obs_eps"]), "obs_eps")
            self.clip_obs = require_strict_float(float(z["clip_obs"]), "clip_obs")
            self.w0, self.b0 = z["w0"].astype(np.float32), z["b0"].astype(np.float32)
            self.ln0_w, self.ln0_b = z["ln0_w"].astype(np.float32), z["ln0_b"].astype(np.float32)
            self.ln0_eps = require_strict_float(float(z["ln0_eps"]), "ln0_eps")
            self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
            self.ln1_w, self.ln1_b = z["ln1_w"].astype(np.float32), z["ln1_b"].astype(np.float32)
            self.ln1_eps = require_strict_float(float(z["ln1_eps"]), "ln1_eps")
            self.w_out, self.b_out = z["w_out"].astype(np.float32), z["b_out"].astype(np.float32)

        for name, arr in (
            ("obs_mean", self.obs_mean),
            ("obs_var", self.obs_var),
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
                raise DeploymentContractError(f"Corrupted Actor weight '{name}' contains non-finite values")
        if np.any(self.obs_var < 0.0) or self.obs_eps <= 0.0 or self.clip_obs <= 0.0:
            raise DeploymentContractError("Corrupted Actor obs normalization stats (obs_var < 0 or eps/clip <= 0)")
        if self.ln0_eps <= 0.0 or self.ln1_eps <= 0.0:
            raise DeploymentContractError("Corrupted Actor LayerNorm epsilon <= 0")

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
        xf = x.astype(np.float32, copy=False)
        mu = np.mean(xf, dtype=np.float32)
        var = np.mean((xf - mu) ** 2, dtype=np.float32)
        return ((xf - mu) / np.sqrt(var + np.float32(eps))) * w + b

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x64 = np.asarray(actor_obs, dtype=np.float64).reshape(self.policy_obs_dim)
        if not np.isfinite(x64).all():
            raise RuntimeError("WATCHDOG: non-finite Actor observation passed to StandalonePH2NumpyActor")
        x = np.clip((x64 - self.obs_mean) / np.sqrt(self.obs_var + self.obs_eps), -self.clip_obs, self.clip_obs).astype(np.float32)
        h0 = np.tanh(self._layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        out = np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0).astype(np.float32)
        if not np.isfinite(out).all():
            raise RuntimeError("WATCHDOG: non-finite Actor output produced")
        return out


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
    try:
        tactile_feature_dim_for_modality(obs_modality)
    except TactileContractError as exc:
        raise DeploymentContractError(str(exc)) from exc
    bdir = Path(bundle_dir)
    if (bdir / "matrix_2x2_manifest.json").is_file():
        bdir = bdir / obs_modality
    if (bdir / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(
            bdir,
            require_both_ready=False,
            expected_screw_direction="cw_tighten",
            expected_obs_modality=obs_modality,
        )
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise DeploymentContractError(
                f"Dual-hand bundle {bdir} side '{hand_side}' status={entry['status']!r} ({entry.get('note', '')})"
            )
        bdir = bdir / entry["subdir"]
    for req in ("deploy_config.json", "actor_policy_weights.npz", "export_manifest.json"):
        if not (bdir / req).is_file():
            raise DeploymentContractError(f"Missing required bundle artifact '{req}' in {bdir}")
    return bdir


class PH2RealHardwareController:
    """50 Hz `A3.2_v1.2` + `SDK 2.0.0` real-robot screwdriver driving controller (latches safety halt on drop/stall)."""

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
        dry_run: bool = False,
        allow_uncalibrated_tactile: bool = False,
        require_tactile_calibrated: bool = False,
        require_reference_cycle: bool = False,
        tactile_config: TactileProxyConfig | None = None,
        ref_playback_scale: float = 1.0,
        residual_scale: float = 1.0,
    ):
        bdir = resolve_ph2_bundle_dir(bundle_dir, hand_side=hand_side, obs_modality=obs_modality)
        self.bundle_dir = bdir
        self.cfg = json.loads((bdir / "deploy_config.json").read_text())
        self.export_manifest = json.loads((bdir / "export_manifest.json").read_text())

        # Strict deployment contract checks (zero legacy fallback, zero NaN/bool/direction bypasses!).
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
        if self.cfg.get("screw_direction") != "cw_tighten":
            raise DeploymentContractError(
                f"Chirality mismatch: expected screw_direction='cw_tighten', got {self.cfg.get('screw_direction')!r}"
            )
        if self.cfg.get("obs_modality") != obs_modality:
            raise DeploymentContractError(
                f"Modality mismatch: bundle declares obs_modality={self.cfg.get('obs_modality')!r}, requested {obs_modality!r}"
            )

        cfg_leak = require_strict_float(self.cfg.get("zero_priv_leakage_diff"), "deploy_config.zero_priv_leakage_diff")
        em_leak = require_strict_float(self.export_manifest.get("zero_priv_leakage_diff"), "export_manifest.zero_priv_leakage_diff")
        if cfg_leak != 0.0 or em_leak != 0.0:
            raise DeploymentContractError(
                f"Non-zero privilege leakage rejected: deploy_config={cfg_leak}, export_manifest={em_leak}"
            )

        em_parity = require_strict_float(
            self.export_manifest.get("numpy_vs_pytorch_max_err"), "export_manifest.numpy_vs_pytorch_max_err"
        )
        if not (0.0 <= em_parity < 1e-6):
            raise DeploymentContractError(f"export_manifest numpy_vs_pytorch_max_err={em_parity!r} must be in [0, 1e-6)")
        if "numpy_vs_pytorch_max_err" in self.cfg:
            cfg_parity = require_strict_float(self.cfg["numpy_vs_pytorch_max_err"], "deploy_config.numpy_vs_pytorch_max_err")
            if not (0.0 <= cfg_parity < 1e-6):
                raise DeploymentContractError(f"deploy_config numpy_vs_pytorch_max_err={cfg_parity!r} must be in [0, 1e-6)")

        self.hand_side = hand_side
        self.obs_modality = obs_modality
        self.expected_obs_dim = POLICY_PROPRIO_DIM + tactile_feature_dim_for_modality(obs_modality)
        cfg_pdim = require_strict_int(self.cfg.get("policy_obs_dim"), "deploy_config.policy_obs_dim")
        if cfg_pdim != self.expected_obs_dim:
            raise DeploymentContractError(f"policy_obs_dim mismatch: config={cfg_pdim}, expected={self.expected_obs_dim}")

        self.dry_run = bool(dry_run)
        self.allow_uncalibrated_tactile = bool(allow_uncalibrated_tactile)
        effective_require_hw_cal = (
            obs_modality == MODALITY_WITH_TACTILE
            and (
                bool(require_tactile_calibrated)
                or ((not self.dry_run) and (not self.allow_uncalibrated_tactile))
            )
        )
        mod_meta = self.cfg.get("modality_metadata")
        if not isinstance(mod_meta, dict):
            raise DeploymentContractError("deploy_config.json missing shared 'modality_metadata' block")
        try:
            tactile_contract_check(
                mod_meta,
                expected_modality=obs_modality,
                expected_hand_side=hand_side,
                actor_obs_dim=self.expected_obs_dim,
                require_hardware_calibrated=effective_require_hw_cal,
            )
        except TactileContractError as exc:
            raise DeploymentContractError(str(exc)) from exc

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

        self.tactile_cfg = tactile_config if tactile_config is not None else TactileProxyConfig(force_full_scale=4.0)
        self.q_home20 = np.asarray(self.cfg["q_home_rad"], dtype=np.float64)
        self.q_open20 = np.asarray(self.cfg["q_open_rad"], dtype=np.float64)
        self.urdf_lo20 = np.asarray(self.cfg["urdf_lower_20"], dtype=np.float64)
        self.urdf_hi20 = np.asarray(self.cfg["urdf_upper_20"], dtype=np.float64)
        self.sdk_lo20 = np.asarray(self.cfg["sdk2_lower_20"], dtype=np.float64)
        self.sdk_hi20 = np.asarray(self.cfg["sdk2_upper_20"], dtype=np.float64)
        self.base_freq_hz = float(self.cfg.get("base_freq_hz", 0.633))
        self.blend_steps = int(self.cfg.get("blend_steps", 15))
        if "seat_blend_ramp_steps" in self.cfg:
            self.seat_blend_ramp_steps = require_strict_int(
                self.cfg["seat_blend_ramp_steps"], "deploy_config.seat_blend_ramp_steps"
            )
            if self.seat_blend_ramp_steps < 1:
                raise DeploymentContractError(
                    f"deploy_config.seat_blend_ramp_steps must be >= 1, got {self.seat_blend_ramp_steps!r}"
                )
        else:
            # Legacy bundles without explicit seating ramp field default to 12-step ramp.
            self.seat_blend_ramp_steps = 12
        if "seat_blend_mode" in self.cfg:
            sb_mode = self.cfg["seat_blend_mode"]
            if sb_mode not in ("cosine", "linear"):
                raise DeploymentContractError(
                    f"deploy_config.seat_blend_mode must be 'cosine' or 'linear', got {sb_mode!r}"
                )
            self.seat_blend_mode = str(sb_mode)
        else:
            self.seat_blend_mode = "cosine"
        if "seat_blend_power" in self.cfg:
            self.seat_blend_power = require_strict_float(
                self.cfg["seat_blend_power"], "deploy_config.seat_blend_power"
            )
            if self.seat_blend_power <= 0.0:
                raise DeploymentContractError(
                    f"deploy_config.seat_blend_power must be > 0.0, got {self.seat_blend_power!r}"
                )
        else:
            self.seat_blend_power = 1.0
        self.res_max = float(self.cfg.get("residual_max_rad", 0.35))
        self.res_alpha = float(self.cfg.get("residual_alpha", 0.65))
        self.res_gain = float(self.cfg.get("residual_gain", 0.1225))
        self.ref_playback_scale = float(ref_playback_scale)
        if not (math.isfinite(self.ref_playback_scale) and 0.1 <= self.ref_playback_scale <= 2.0):
            raise DeploymentContractError(f"ref_playback_scale={ref_playback_scale!r} must be in [0.1, 2.0]")
        self.residual_scale = float(residual_scale)
        if not (math.isfinite(self.residual_scale) and 0.0 <= self.residual_scale <= 2.0):
            raise DeploymentContractError(f"residual_scale={residual_scale!r} must be in [0.0, 2.0]")
        self._ref_seat_cmds = np.zeros((0, ACT_DIM), dtype=np.float64)
        self._ref_c0_cmds = np.zeros((0, ACT_DIM), dtype=np.float64)
        self._ref_cycle_cmds = np.zeros((0, ACT_DIM), dtype=np.float64)
        expects_ref = (
            bool(require_reference_cycle)
            or ("reference_cycle_file" in self.cfg)
            or ("reference_cycle_sha256" in self.cfg)
            or ("reference_cycle_steps" in self.cfg)
        )
        if expects_ref:
            self._load_and_validate_reference_cycle(bdir)
        self._has_ref_cycle = len(self._ref_cycle_cmds) > 0

        self.dt = float(dt)
        self.slew_rate = float(slew_rate_rad_s)
        self.startup_ramp_steps = int(round(max(0.0, startup_ramp_s) / self.dt))
        self.stall_err_thresh = float(stall_err_thresh_rad)
        self.stall_hold_steps = int(round(max(0.1, stall_hold_s) / self.dt))
        self.drop_err_thresh = float(drop_err_thresh_rad)
        self.drop_hold_steps = int(round(max(0.1, drop_hold_s) / self.dt))
        self.max_episode_steps = max(1, int(round(max_episode_s / self.dt)))

        self.reset(self.q_home20)

    def _load_and_validate_reference_cycle(self, bdir: Path) -> None:
        """Fail-closed validation of `reference_cycle.npz` (never silently falls back to static `q_home20`)."""
        ref_file = self.cfg.get("reference_cycle_file")
        if not isinstance(ref_file, str) or not ref_file or Path(ref_file).name != ref_file:
            raise DeploymentContractError(
                f"Invalid or missing reference_cycle_file in deploy_config.json: {ref_file!r}"
            )
        ref_path = (bdir / ref_file).resolve()
        if ref_path.parent != bdir.resolve():
            raise DeploymentContractError(f"reference_cycle_file escapes bundle dir: {ref_file!r}")
        if not ref_path.is_file():
            raise DeploymentContractError(
                f"Required periodic reference trajectory missing from bundle: {ref_path} "
                f"(refusing to fall back silently to static q_home20)"
            )
        actual_sha = hashlib.sha256(ref_path.read_bytes()).hexdigest()
        exp_sha = self.cfg.get("reference_cycle_sha256")
        if exp_sha is not None:
            if not isinstance(exp_sha, str) or actual_sha != exp_sha:
                raise DeploymentContractError(
                    f"reference_cycle.npz SHA-256 mismatch: expected {exp_sha!r}, got {actual_sha!r}"
                )
        try:
            with np.load(ref_path, allow_pickle=False) as rz:
                for req_key in ("seat_cmds", "c0_cmds", "cycle_cmds"):
                    if req_key not in rz:
                        raise DeploymentContractError(f"reference_cycle.npz missing required key {req_key!r}")
                seat = np.asarray(rz["seat_cmds"], dtype=np.float64)
                c0 = np.asarray(rz["c0_cmds"], dtype=np.float64)
                cyc = np.asarray(rz["cycle_cmds"], dtype=np.float64)
                if "hand_side" in rz:
                    ref_side = str(np.asarray(rz["hand_side"]).item())
                    if ref_side != self.hand_side:
                        raise DeploymentContractError(
                            f"reference_cycle.npz hand_side={ref_side!r} != controller hand_side={self.hand_side!r}"
                        )
        except DeploymentContractError:
            raise
        except Exception as exc:
            raise DeploymentContractError(f"Failed to load reference_cycle.npz ({ref_path}): {exc}") from exc

        if cyc.ndim != 2 or cyc.shape[1] != ACT_DIM or cyc.shape[0] < 2:
            raise DeploymentContractError(f"Invalid cycle_cmds shape {cyc.shape}; expected (>=2, {ACT_DIM})")
        for name, arr in (("seat_cmds", seat), ("c0_cmds", c0), ("cycle_cmds", cyc)):
            if arr.ndim != 2 or arr.shape[1] != ACT_DIM:
                raise DeploymentContractError(f"Invalid {name} shape {arr.shape}; expected (N, {ACT_DIM})")
            if not np.isfinite(arr).all():
                raise DeploymentContractError(f"Non-finite values in reference_cycle.npz '{name}'")
            if arr.shape[0] > 0:
                if np.any(arr < self.sdk_lo20 - 1e-5) or np.any(arr > self.sdk_hi20 + 1e-5):
                    raise DeploymentContractError(
                        f"reference_cycle.npz '{name}' violates SDK 2.0.0 / URDF joint limits"
                    )
                for row in arr:
                    try:
                        _ = rad_to_sdk2_deg(row, strict=True)
                    except Exception as exc:
                        raise DeploymentContractError(
                            f"reference_cycle.npz '{name}' failed strict SDK 2.0.0 conversion: {exc}"
                        ) from exc

        if "reference_cycle_steps" in self.cfg:
            exp_steps = require_strict_int(self.cfg["reference_cycle_steps"], "deploy_config.reference_cycle_steps")
            if exp_steps != int(cyc.shape[0]):
                raise DeploymentContractError(
                    f"reference_cycle_steps={exp_steps} != cycle_cmds length {cyc.shape[0]}"
                )

        self._ref_seat_cmds = seat
        self._ref_c0_cmds = c0
        self._ref_cycle_cmds = cyc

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
        self._prev_tactile_force: np.ndarray | None = None
        self._prev_tactile_valid: np.ndarray | None = None
        self.phi = 0.0
        self.step_idx = 0
        self.policy_step_idx = 0
        self.err_ema = 0.0
        self.stall_counter = 0
        self.drop_counter = 0
        self.stall_detected = False
        self.drop_detected = False
        self.estop_active = False
        self.safety_halt_latched = False
        self.safety_halt_reason = ""

    def reset_sdk2_deg(self, q20_current_deg: np.ndarray | None = None) -> None:
        self.reset(None if q20_current_deg is None else sdk2_deg_to_rad(q20_current_deg))

    def trigger_estop(self, reason: str = "manual_estop") -> np.ndarray:
        """Immediately latch E-stop and return current safe clamped pose in SDK 2.0.0 degrees."""
        self.estop_active = True
        self.safety_halt_latched = True
        self.safety_halt_reason = str(reason)
        return rad_to_sdk2_deg(self._clamp_target20(self.q_cmd20), strict=True)

    def safe_release_target_rad(self) -> np.ndarray:
        return self._clamp_target20(self.q_open20.copy())

    def safe_release_target_sdk2_deg(self) -> np.ndarray:
        return rad_to_sdk2_deg(self.safe_release_target_rad(), strict=True)

    def _decode_tactile(self, touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | TactileFrame | None) -> TactileFrame:
        if isinstance(touch_slots, TactileFrame):
            frame = touch_slots
        elif touch_slots is not None:
            frame = decode_sdk2_touch_slots(
                touch_slots,
                config=self.tactile_cfg,
                prev_force_norm=self._prev_tactile_force,
                prev_valid_mask=self._prev_tactile_valid,
            )
        else:
            raise DeploymentContractError(
                "Missing SDK 2.0.0 kFunTouchData (0x04) TouchSlot stream for obs_modality='with_tactile'"
            )
        self._prev_tactile_force = frame.force_norm.astype(np.float64).copy()
        self._prev_tactile_valid = frame.valid_mask.astype(np.float64).copy()
        return frame

    def _query_ref_q(self, policy_step_idx: int) -> tuple[np.ndarray, float]:
        if not self._has_ref_cycle:
            return self.q_home20, (policy_step_idx * self.base_freq_hz * self.ref_playback_scale * self.dt) % 1.0
        n_seat = len(self._ref_seat_cmds)
        s_f = float(policy_step_idx) * self.ref_playback_scale
        if s_f < n_seat:
            i0 = min(int(math.floor(s_f)), n_seat - 1)
            i1 = min(i0 + 1, n_seat - 1)
            frac = s_f - math.floor(s_f)
            q_seat = (1.0 - frac) * self._ref_seat_cmds[i0] + frac * self._ref_seat_cmds[i1]
            denom = float(max(1, min(self.seat_blend_ramp_steps, n_seat)))
            u = min(1.0, (s_f + 1.0) / denom)
            if self.seat_blend_mode == "linear":
                a = u
            else:
                a = (0.5 - 0.5 * math.cos(math.pi * u)) ** self.seat_blend_power
            return (1.0 - a) * self.q_home20 + a * q_seat, 0.0
        k_f = s_f - float(n_seat)
        n_c0 = len(self._ref_c0_cmds)
        if k_f < n_c0 and n_c0 > 0:
            i0 = min(int(math.floor(k_f)), n_c0 - 1)
            i1 = min(i0 + 1, n_c0 - 1)
            frac = k_f - math.floor(k_f)
            q_c0 = (1.0 - frac) * self._ref_c0_cmds[i0] + frac * self._ref_c0_cmds[i1]
            return q_c0, float(k_f) / float(max(1, n_c0))
        n_cyc = len(self._ref_cycle_cmds)
        c_f = (k_f - float(n_c0)) % float(n_cyc)
        i0 = int(math.floor(c_f)) % n_cyc
        i1 = (i0 + 1) % n_cyc
        frac = c_f - math.floor(c_f)
        q_cyc = (1.0 - frac) * self._ref_cycle_cmds[i0] + frac * self._ref_cycle_cmds[i1]
        return q_cyc, float(c_f) / float(n_cyc)

    def step(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | TactileFrame | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick in radians (latches safe halt immediately on drop/stall/E-stop)."""
        q_meas = np.asarray(q20_meas_rad, dtype=np.float64).reshape(20)
        if not np.isfinite(q_meas).all():
            self.trigger_estop("non_finite_joint_encoder")
            raise RuntimeError("WATCHDOG: non-finite joint encoder reading!")

        if self.estop_active or self.safety_halt_latched:
            return self.q_cmd20.copy(), {
                "mode": "estop_latched" if self.estop_active else "safety_halt_latched",
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": A3_SDK_VERSION,
                "step": self.step_idx,
                "stall_detected": bool(self.stall_detected),
                "drop_detected": bool(self.drop_detected),
                "estop_active": bool(self.estop_active),
                "safety_halt_latched": True,
                "safety_halt_reason": self.safety_halt_reason,
            }

        if qd20_meas_rad_s is None:
            qd_raw = (q_meas - self._q_prev_meas) / self.dt
            self._qd_filt = 0.55 * qd_raw + 0.45 * self._qd_filt
            qd_meas = self._qd_filt
        else:
            qd_meas = np.asarray(qd20_meas_rad_s, dtype=np.float64).reshape(20)
            if not np.isfinite(qd_meas).all():
                self.trigger_estop("non_finite_joint_velocity")
                raise RuntimeError("WATCHDOG: non-finite joint velocity reading!")
        self._q_prev_meas = q_meas.copy()
        self.q_hist.append(q_meas.copy())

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
                "safety_halt_latched": False,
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
            cadence_hz=self.base_freq_hz * self.ref_playback_scale,
            ep_time_frac=float(self.policy_step_idx) / float(self.max_episode_steps),
            blend_alpha=blend_alpha,
        )
        tactile_active_slots = 0
        if self.obs_modality == MODALITY_WITH_TACTILE:
            t_frame = self._decode_tactile(touch_slots)
            tactile_active_slots = int(np.sum(t_frame.contact_flag > 0.5))
            actor_in = assemble_actor_observation(
                proprio152,
                t_frame,
                modality=MODALITY_WITH_TACTILE,
                expected_proprio_dim=POLICY_PROPRIO_DIM,
            )
        else:
            if touch_slots is not None:
                raise DeploymentContractError("Zero-leakage violation: touch_slots passed to obs_modality='no_tactile'")
            actor_in = assemble_actor_observation(
                proprio152,
                None,
                modality=MODALITY_NO_TACTILE,
                expected_proprio_dim=POLICY_PROPRIO_DIM,
            )

        # Pure-proprioception (+ optional tactile) stall & drop monitors evaluated BEFORE issuing new motion!
        err_rms = float(np.sqrt(np.mean((self.q_cmd20[:16] - q_meas[:16]) ** 2)))
        self.err_ema = 0.88 * self.err_ema + 0.12 * err_rms
        if self.policy_step_idx > self.blend_steps + 25:
            if self.err_ema >= self.stall_err_thresh:
                self.stall_counter += 1
            else:
                self.stall_counter = max(0, self.stall_counter - 1)
            if self.stall_counter >= self.stall_hold_steps:
                self.stall_detected = True
                self.safety_halt_latched = True
                self.safety_halt_reason = "stall_detected"

            free_air_collapse = self.err_ema < self.drop_err_thresh
            if self.obs_modality == MODALITY_WITH_TACTILE:
                free_air_collapse = free_air_collapse and (tactile_active_slots == 0)
            if free_air_collapse:
                self.drop_counter += 1
            else:
                self.drop_counter = max(0, self.drop_counter - 1)
            if self.drop_counter >= self.drop_hold_steps:
                self.drop_detected = True
                self.estop_active = True
                self.safety_halt_latched = True
                self.safety_halt_reason = "drop_detected"

        # Immediately latch halt: NEVER advance actor motion once stall or drop is latched!
        if self.safety_halt_latched or self.estop_active:
            self.step_idx += 1
            return self.q_cmd20.copy(), {
                "mode": "estop_latched" if self.estop_active else "safety_halt_latched",
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": A3_SDK_VERSION,
                "step": self.step_idx,
                "policy_step": self.policy_step_idx,
                "err_rms_rad": round(err_rms, 4),
                "err_ema_rad": round(self.err_ema, 4),
                "tactile_active_slots": tactile_active_slots,
                "stall_detected": bool(self.stall_detected),
                "drop_detected": bool(self.drop_detected),
                "estop_active": bool(self.estop_active),
                "safety_halt_latched": True,
                "safety_halt_reason": self.safety_halt_reason,
            }

        act20 = self.actor(actor_in).astype(np.float64)
        self.res20 = np.clip(
            self.res_alpha * self.res20 + self.res_gain * self.residual_scale * act20,
            -self.res_max,
            self.res_max,
        )
        q_ref, _ = self._query_ref_q(self.policy_step_idx)
        q_des = self._clamp_target20(q_ref + blend_alpha * self.res20)

        if apply_slew_clamp:
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp_target20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
        else:
            q_out = q_des

        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act20.copy()
        self.q_cmd20 = q_out.copy()
        _, self.phi = self._query_ref_q(self.policy_step_idx + 1)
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
            "stall_detected": False,
            "drop_detected": False,
            "estop_active": False,
            "safety_halt_latched": False,
        }

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        touch_slots: Sequence[TouchSlotReading | dict[str, Any]] | TactileFrame | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one 50 Hz control tick in native `SDK 2.0.0` degree units (`setJointAnglesDeg` ready, strict=True)."""
        try:
            q_rad = sdk2_deg_to_rad(q20_meas_deg)
            qd_rad_s = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        except Exception:
            self.trigger_estop("non_finite_sdk2_feedback")
            raise
        q_cmd_rad, tel = self.step(
            q_rad,
            qd_rad_s,
            touch_slots=touch_slots,
            apply_slew_clamp=apply_slew_clamp,
        )
        q_cmd_deg = rad_to_sdk2_deg(q_cmd_rad, strict=True)
        return q_cmd_deg, tel


def make_synthetic_touch_slots(slot_forces_n: Sequence[float], *, inject_nan_slot: int | None = None) -> list[TouchSlotReading]:
    """Build 6 valid SDK 2.0.0 `TouchSlotReading` (`mode=1 Force`, 2x2 grid) entries for dry-run / tests."""
    slots: list[TouchSlotReading] = []
    for i in range(TOUCH_SLOT_COUNT):
        f_val = float(slot_forces_n[i])
        vals = np.full((2, 2), f_val, dtype=np.float64)
        if inject_nan_slot is not None and i == inject_nan_slot:
            vals[:] = np.nan
        slots.append(TouchSlotReading(rows=2, cols=2, mode=TOUCH_MODE_FORCE, valid=True, vals=vals, slot_index=i))
    return slots


def run_dry_run(
    bundle_dir: Path | str,
    *,
    hand_side: str,
    obs_modality: str,
    steps: int = 150,
    ack_right_hand_linkage: bool = False,
) -> dict[str, Any]:
    """Run an offline synthetic 50 Hz SDK 2.0.0 dry-run measuring latency, limit clamping, safe release & E-stop."""
    ctrl = PH2RealHardwareController(
        bundle_dir,
        hand_side=hand_side,
        obs_modality=obs_modality,
        startup_ramp_s=0.10,
        require_right_linkage_ack=False,
        ack_right_hand_linkage=ack_right_hand_linkage,
        dry_run=True,
    )
    q_meas = ctrl.q_home20.copy()
    ctrl.reset(q_meas)

    latencies_ms: list[float] = []
    max_abs_deg_step = 0.0
    prev_deg = rad_to_sdk2_deg(q_meas, strict=True)
    last_tel: dict[str, Any] = {}

    for k in range(int(steps)):
        t_slots = (
            make_synthetic_touch_slots([1.8, 1.4, 1.5, 1.2, 0.0, 0.3], inject_nan_slot=(4 if k % 17 == 0 else None))
            if obs_modality == MODALITY_WITH_TACTILE
            else None
        )
        t0 = time.perf_counter()
        q_cmd_deg, tel = ctrl.step_sdk2_deg(
            rad_to_sdk2_deg(q_meas, strict=False),
            touch_slots=t_slots,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        _ = rad_to_sdk2_deg(sdk2_deg_to_rad(q_cmd_deg), strict=True)
        max_abs_deg_step = max(max_abs_deg_step, float(np.max(np.abs(q_cmd_deg - prev_deg))))
        prev_deg = q_cmd_deg.copy()
        q_target_rad = sdk2_deg_to_rad(q_cmd_deg)
        q_meas = q_meas + 0.55 * (q_target_rad - q_meas) - 0.018 * np.sign(q_target_rad - q_meas) * (np.abs(q_target_rad - q_meas) > 0.02)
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
        "tactile_feature_dim": tactile_feature_dim_for_modality(obs_modality),
        "steps": int(steps),
        "mean_latency_ms": round(float(np.mean(lat)), 4),
        "p99_latency_ms": round(float(np.percentile(lat, 99)), 4),
        "max_latency_ms": round(float(np.max(lat)), 4),
        "max_abs_deg_step": round(max_abs_deg_step, 3),
        "safe_release_valid": bool(np.isfinite(rel_deg).all()),
        "estop_latched_ok": bool(tel_estop["estop_active"] and tel_estop["safety_halt_latched"] and np.isfinite(estop_deg).all()),
        "right_hand_linkage_note": ctrl.right_hand_linkage_note,
        "last_telemetry": last_tel,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone SDK 2.0.0 real-robot PH2 screwdriver deployer.")
    p.add_argument("--hand-side", choices=list(VALID_HAND_SIDES), required=True)
    p.add_argument("--obs-modality", choices=list(VALID_MODALITIES), required=True)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dry-run-steps", type=int, default=150)
    p.add_argument("--ack-right-hand-linkage", action="store_true")
    p.add_argument("--require-tactile-calibrated", action="store_true")
    p.add_argument(
        "--allow-uncalibrated-tactile",
        action="store_true",
        help="Bench opt-in to run uncalibrated with_tactile bundles in live mode (default: fail closed)",
    )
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
            dry_run=False,
            allow_uncalibrated_tactile=args.allow_uncalibrated_tactile,
            require_tactile_calibrated=args.require_tactile_calibrated,
        )
        raise SystemExit(
            f"Controller initialized and verified for {ctrl.hand_side}/{ctrl.obs_modality} (SDK {A3_SDK_VERSION}). "
            f"Bind PH2RealHardwareController.step_sdk2_deg() to your A3HandApi 50 Hz loop, or pass --dry-run."
        )


if __name__ == "__main__":
    main()
