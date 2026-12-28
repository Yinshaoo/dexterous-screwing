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
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np

from a32_knob_sim2real.compliant_force_guard import (
    DEFAULT_PH2_COMPLIANT_GUARD,
    CompliantForceGuardConfig,
    apply_compliant_substep_impedance,
)
from a32_knob_sim2real.hand_transport import (
    A3_DEFAULT_TCP_PORT,
    A3HandTransportBridge,
    A3TransportError,
    open_hand_and_verify,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    A32_URDF_JOINT_ORDER,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    SDK2_ROTARY_MASK,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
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
from a32_knob_sim2real.tianji_arm import (
    DEFAULT_MAX_REACH_M,
    DEFAULT_PH2_FIXTURE_HEIGHT_M,
    DEFAULT_PH2_GRIP_OVERLAP_M,
    DEFAULT_PH2_TOOL_LENGTH_M,
    MOUNT_CALIBRATION_PROVENANCE,
    TIANJI_RIG_TABLETOP,
    TianjiMarvinArmAdapter,
    TianjiSafetyAbortError,
    TianjiWorkspaceBounds,
    calibrate_board_from_3_points,
    compute_board_hole_palm_se3,
    compute_min_board_flange_z_m,
    get_world_from_arm_base_transform,
    palm_pose_to_flange_pose,
    pose_xyz_rpy_to_se3,
    require_bundle_hand_pose,
    se3_inverse,
    se3_to_xyz_rpy,
)


ACT_DIM: int = 20
POLICY_PROPRIO_DIM: int = 152
CONTROL_DT: float = 0.02
A32_JOINT_ORDER = A32_URDF_JOINT_ORDER

# Pure-NumPy PH2 screwdriver tool-length floor & column side-mount fixture geometry (zero MuJoCo import!).
# Must stay identical to `a32_ph2_screwdriver/tianji_ph2_scene.py`.
PH2_MIN_BOARD_FLANGE_Z_M: float = compute_min_board_flange_z_m(
    tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
    fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
    grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
)  # 0.350 m (strictly never falls back to bare-hand 0.140 m)
PH2_FIXED_BASE_TABLE_Z_M: float = 0.080
PH2_WORLD_TABLETOP_Z_M: float = float(TIANJI_RIG_TABLETOP["top_z_m"])  # 0.750 m
DEFAULT_PH2_MAX_ORIENT_RPY_DEG: float = 15.0
DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M: dict[str, tuple[float, float, float]] = {
    "left": (-0.36, -0.18, 0.750),
    "right": (+0.42, -0.22, 0.750),
}
DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG: dict[str, tuple[float, float, float]] = {
    "left": (0.0, 0.0, 90.0),
    "right": (0.0, 0.0, 135.0),
}
DEFAULT_PH2_RETRACT_Z_M: float = 0.055
DEFAULT_PH2_MAX_MOTOR_CURRENT_A: float = 1.80
DEFAULT_PH2_ARM_DRIFT_TOL_DEG: float = 0.50


class DeploymentContractError(ValueError):
    """Raised when a bundle fails A3.2_v1.2, SDK 2.0.0, chirality, modality, or zero-leakage validation."""


class PH2LiveSafetyAbortError(RuntimeError):
    """Raised when a live PH2 hardware tier gate, handshake, floor, watchdog, or confirmation check fails."""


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


def default_ph2_fixture_pose_in_arm_base(
    hand_side: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return `(fixture_origin_xyz_m, fixture_rpy_deg)` in MARVIN local arm base frame (`Base_L`/`Base_R`)."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    T_w_arm = get_world_from_arm_base_transform(hand_side)
    T_w_fix = pose_xyz_rpy_to_se3(
        DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[hand_side],
        np.deg2rad(DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG[hand_side]),
    )
    xyz_m, rpy_rad = se3_to_xyz_rpy(se3_inverse(T_w_arm) @ T_w_fix)
    return (
        (round(float(xyz_m[0]), 6), round(float(xyz_m[1]), 6), round(float(xyz_m[2]), 6)),
        (round(float(math.degrees(rpy_rad[0])), 4), round(float(math.degrees(rpy_rad[1])), 4), round(float(math.degrees(rpy_rad[2])), 4)),
    )


def build_ph2_workspace_bounds(
    *,
    min_board_flange_z_m: float | None = None,
    max_reach_m: float = DEFAULT_MAX_REACH_M,
) -> TianjiWorkspaceBounds:
    """Build PH2 Tianji workspace bounds enforcing `min_board_flange_z_m >= 0.350 m` (never 0.140 m!)."""
    reach = require_strict_float(max_reach_m, "max_reach_m")
    if reach <= 0.0 or reach > DEFAULT_MAX_REACH_M + 1e-9:
        raise PH2LiveSafetyAbortError(
            f"max_reach_m={reach:.4f} m outside valid M6-CCS range (0, {DEFAULT_MAX_REACH_M:.3f}] m"
        )
    if min_board_flange_z_m is None:
        eff_floor = PH2_MIN_BOARD_FLANGE_Z_M
    else:
        eff_floor = require_strict_float(min_board_flange_z_m, "min_board_flange_z_m")
        if eff_floor < PH2_MIN_BOARD_FLANGE_Z_M - 1e-9:
            raise PH2LiveSafetyAbortError(
                f"PH2 TOOL-LENGTH FLOOR VIOLATION: min_board_flange_z_m={eff_floor:.4f} m is below "
                f"mandatory PH2 floor {PH2_MIN_BOARD_FLANGE_Z_M:.3f} m (bare-hand 0.140 m fallback is forbidden!)."
            )
    return TianjiWorkspaceBounds(
        max_reach_m=reach,
        min_flange_z_m=-reach,
        max_flange_z_m=reach,
        min_board_flange_z_m=round(eff_floor, 5),
        min_world_tabletop_clearance_m=round(eff_floor, 5),
        world_tabletop_z_m=float(TIANJI_RIG_TABLETOP["top_z_m"]),
    )


def validate_ph2_orient_rpy_deg(
    orient_rpy_deg: Sequence[float] | np.ndarray,
    *,
    max_abs_deg: float = DEFAULT_PH2_MAX_ORIENT_RPY_DEG,
) -> np.ndarray:
    """Shared PH2 orientation cap (+/-15.0 deg, finite, non-bool) enforced in BOTH --preflight and --live (P2-01)."""
    if isinstance(orient_rpy_deg, (str, bytes)) or not isinstance(orient_rpy_deg, (Sequence, np.ndarray)):
        raise PH2LiveSafetyAbortError(f"PH2 ORIENTATION CAP VIOLATION: expected 3-element RPY deg, got {orient_rpy_deg!r}")
    seq = list(orient_rpy_deg)
    if len(seq) != 3 or any(isinstance(v, (bool, np.bool_)) for v in seq):
        raise PH2LiveSafetyAbortError(f"PH2 ORIENTATION CAP VIOLATION: invalid orient_rpy_deg={orient_rpy_deg!r}")
    arr = np.asarray(seq, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > float(max_abs_deg) + 1e-9:
        raise PH2LiveSafetyAbortError(
            f"PH2 ORIENTATION CAP VIOLATION: orient_rpy_deg={arr.tolist()} deg exceeds mandatory PH2 +/-{float(max_abs_deg):.1f} deg cap."
        )
    return arr


def assert_ph2_arm_workspace_bounds(arm: Any) -> float:
    """Fail-closed check ensuring any Tianji arm enforces >= 0.350 m board + world clearance AND world_tabletop_z_m >= 0.750 m."""
    bounds = getattr(arm, "workspace_bounds", None)
    if bounds is None:
        raise PH2LiveSafetyAbortError("Tianji arm missing workspace_bounds; refusing PH2 motion without 0.350 m floor.")
    floor_z = getattr(bounds, "min_board_flange_z_m", None)
    if (
        floor_z is None
        or isinstance(floor_z, (bool, np.bool_))
        or not isinstance(floor_z, (int, float, np.integer, np.floating))
        or not math.isfinite(float(floor_z))
        or float(floor_z) < PH2_MIN_BOARD_FLANGE_Z_M - 1e-9
    ):
        raise PH2LiveSafetyAbortError(
            f"PH2 TOOL-LENGTH FLOOR VIOLATION: arm.workspace_bounds.min_board_flange_z_m={floor_z!r} "
            f"must be >= {PH2_MIN_BOARD_FLANGE_Z_M:.3f} m (refusing bare-hand 0.140 m or disabled floor!)."
        )
    world_floor_z = getattr(bounds, "min_world_tabletop_clearance_m", None)
    if (
        world_floor_z is None
        or isinstance(world_floor_z, (bool, np.bool_))
        or not isinstance(world_floor_z, (int, float, np.integer, np.floating))
        or not math.isfinite(float(world_floor_z))
        or float(world_floor_z) < PH2_MIN_BOARD_FLANGE_Z_M - 1e-9
    ):
        raise PH2LiveSafetyAbortError(
            f"PH2 PHYSICAL WORLD FLOOR VIOLATION: arm.workspace_bounds.min_world_tabletop_clearance_m={world_floor_z!r} "
            f"must be >= {PH2_MIN_BOARD_FLANGE_Z_M:.3f} m (use build_ph2_workspace_bounds()!)."
        )
    # P0-01: Prevent externally constructed bounds from lowering the physical world tabletop datum below 0.750 m!
    table_z = getattr(bounds, "world_tabletop_z_m", None)
    if (
        table_z is None
        or isinstance(table_z, (bool, np.bool_))
        or not isinstance(table_z, (int, float, np.integer, np.floating))
        or not math.isfinite(float(table_z))
        or float(table_z) < PH2_WORLD_TABLETOP_Z_M - 1e-6
    ):
        raise PH2LiveSafetyAbortError(
            f"PH2 WORLD TABLETOP DATUM VIOLATION: arm.workspace_bounds.world_tabletop_z_m={table_z!r} "
            f"must be >= {PH2_WORLD_TABLETOP_Z_M:.3f} m (refusing lowered tabletop datum!)."
        )
    min_abs_world_z = PH2_WORLD_TABLETOP_Z_M + PH2_MIN_BOARD_FLANGE_Z_M
    if float(table_z) + float(world_floor_z) < min_abs_world_z - 1e-6:
        raise PH2LiveSafetyAbortError(
            f"PH2 WORLD FLOOR COMBINED HEIGHT VIOLATION: world_tabletop_z_m ({float(table_z):.4f}) + "
            f"min_world_tabletop_clearance_m ({float(world_floor_z):.4f}) = {float(table_z) + float(world_floor_z):.4f} m "
            f"< mandatory {min_abs_world_z:.3f} m!"
        )
    return float(floor_z)


def resolve_ph2_nominal_palm_pose(
    cfg: Mapping[str, Any],
    *,
    hand_side: str,
    bundle_dir: Path | str | None = None,
    fixed_scene_meta: Path | str | None = None,
) -> tuple[list[float], list[float]]:
    """Resolve nominal A3.2_v1.2 palm pose `(xyz_m[3], quat_wxyz[4])` in fixture frame (fails closed on chirality mismatch or missing pose)."""
    if hand_side not in VALID_HAND_SIDES:
        raise PH2LiveSafetyAbortError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")

    def _assert_matching_side(source: Mapping[str, Any], label: str, *, require_present: bool) -> None:
        src_side = source.get("hand_side")
        if src_side is None:
            if require_present:
                raise PH2LiveSafetyAbortError(
                    f"CHIRALITY GUARD ({label}): missing required 'hand_side' field (expected {hand_side!r})."
                )
            return
        if src_side != hand_side:
            raise PH2LiveSafetyAbortError(
                f"CHIRALITY MISMATCH ({label}): declares hand_side={src_side!r}, expected {hand_side!r}."
            )

    # P1-R5: Unconditionally validate cfg['hand_side'] at function entry BEFORE loading any external scene_meta.json!
    _assert_matching_side(cfg, "deploy_config", require_present=True)

    if "hand_position_in_knob_frame_m" in cfg and "hand_quaternion_wxyz" in cfg:
        return require_bundle_hand_pose(cfg, context="ph2_live")

    pose_cfg: dict[str, Any] = dict(cfg)
    sm_data: dict[str, Any] = {}
    sm_source_label = ""
    candidates: list[Path] = []
    if fixed_scene_meta is not None:
        candidates.append(Path(fixed_scene_meta))
    if bundle_dir is not None:
        bdir = Path(bundle_dir)
        candidates.extend([
            bdir / "scene_meta.json",
            bdir.parent / f"scene_{hand_side}" / "scene_meta.json",
            bdir.parent.parent / f"scene_{hand_side}" / "scene_meta.json",
        ])
    for cand in candidates:
        if cand.is_file():
            sm_data = json.loads(cand.read_text())
            sm_source_label = str(cand)
            break
    if "hand_position_m" in cfg and "hand_quaternion_wxyz" in cfg:
        src: Mapping[str, Any] = cfg
    elif sm_data:
        src = sm_data
        _assert_matching_side(src, f"scene_meta:{sm_source_label}", require_present=True)
    else:
        src = {}
    if "hand_position_m" in src and "hand_quaternion_wxyz" in src:
        raw_p = src["hand_position_m"]
        if isinstance(raw_p, (list, tuple, np.ndarray)) and len(raw_p) == 3:
            p_fix = [float(raw_p[0]), float(raw_p[1]), float(raw_p[2]) - float(PH2_FIXED_BASE_TABLE_Z_M)]
            pose_cfg["hand_position_in_knob_frame_m"] = p_fix
            pose_cfg["hand_quaternion_wxyz"] = [float(v) for v in src["hand_quaternion_wxyz"]]
    return require_bundle_hand_pose(pose_cfg, context="ph2_live")


@dataclass(frozen=True)
class A32RealCompliantProfile:
    """Explicit, transparent mapping from simulation `DEFAULT_PH2_COMPLIANT_GUARD` (<= 4.0 N) to A3.2 SDK 2.0.0.

    Honest SDK 2.0.0 wire protocol boundary (`AGIMani/a3.2_cpp_sdk_v2`, `hand_transport.py`):
      - `FUN 0x20` (`kFunHandPosBatch`, 108 bytes) carries ONLY `self_pos[18]` (mm/deg) + `mit_pos[2]` +
        `mit_vel_ff[2]` + `mit_iq_ff[2]`. There is NO per-tick `kp`, `kd`, motor current/torque limit, or
        independent compliant force-control frame in SDK 2.0.0 (`v2.0.0-docs-r3`).
      - Therefore, this profile enforces every host-executable mechanism directly at 50 Hz (`dt = 0.02 s`):
          1. Position target slew-rate ceiling (`slew_rad_s = 1.80 rad/s` -> `<= 2.063 deg/tick` at 50 Hz).
          2. Excess-velocity active damping brake (`qd_cap_rad_s = 0.35 rad/s`, `k_qd_s = 0.16 s`) from `FUN 0x02`.
          3. Smooth `tanh` encoder-deflection admittance ceiling (`e_cap_prox_rad = 0.092 rad`,
             `e_cap_yaw_dist_rad = 0.054 rad`) across all 20 joints so `|q_cmd_eff - q_meas| < e_cap` every tick.
          4. Zero MIT velocity & current feedforward (`mit_vel_ff = (0, 0) rpm`, `mit_iq_ff = (0, 0) A`).
          5. Strict SDK 2.0.0 rotary & URDF joint limits (`rad_to_sdk2_deg(strict=True)`).
          6. Host-side `FUN 0x02` per-joint lever-arm-scaled & global motor current watchdog cutoff.
      - Motor-loop firmware PD gains (`hand_kp = 2.10`, `hand_kd = 0.40`), firmware current caps corresponding
        to simulation effort limits (`0.027..0.102 Nm`), and sub-20 ms impact transients (50 Hz host vs 2 kHz sim)
        are NOT wire-configurable in `FUN 0x20` and MUST be bench-verified with a digital force gauge on physical
        H7 firmware before contacting the PH2 screwdriver handle.
    """

    enabled: bool
    control_hz: float
    slew_rad_s: float
    max_step_deg_per_tick: float
    blend_steps: int
    residual_scale: float
    ref_playback_scale: float
    qd_cap_rad_s: float
    k_qd_s: float
    e_cap_prox_rad: float
    e_cap_yaw_dist_rad: float
    active_joints_count: int
    mit_vel_ff_out_rpm_2: tuple[float, float]
    mit_iq_ff_a_2: tuple[float, float]
    max_motor_current_a: float
    per_joint_current_limit_a_20: tuple[float, ...]
    sim_reference_effort_limits_nm_20: tuple[float, ...]
    sim_reference_hand_kp: float
    sim_reference_hand_kd: float
    sim_reference_f_eff_n: float
    sdk2_wire_enforced_mechanisms: tuple[str, ...]
    sdk2_protocol_boundaries: tuple[str, ...]

    def to_guard_config(self) -> CompliantForceGuardConfig:
        return CompliantForceGuardConfig(
            enabled=self.enabled,
            hand_kp=self.sim_reference_hand_kp,
            hand_kd=self.sim_reference_hand_kd,
            f_eff_n=self.sim_reference_f_eff_n,
            min_effort_nm=min(self.sim_reference_effort_limits_nm_20),
            max_effort_nm=max(self.sim_reference_effort_limits_nm_20),
            blend_steps=self.blend_steps,
            min_freq_hz=self.ref_playback_scale,
            max_freq_hz=self.ref_playback_scale,
            residual_scale=self.residual_scale,
            slew_rad_s=self.slew_rad_s,
            qd_cap_rad_s=self.qd_cap_rad_s,
            k_qd_s=self.k_qd_s,
            e_cap_prox_rad=self.e_cap_prox_rad,
            e_cap_yaw_dist_rad=self.e_cap_yaw_dist_rad,
            active_joints_count=self.active_joints_count,
        )

    def shape_command_rad(
        self,
        cur_cmd_20: np.ndarray,
        q_des_20: np.ndarray,
        q_meas_20: np.ndarray,
        qd_meas_20: np.ndarray,
        urdf_lo20: np.ndarray,
        urdf_hi20: np.ndarray,
        dt: float,
        *,
        prev_eff_20: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply 50 Hz host-side compliant slew + velocity brake + tanh deflection admittance + strict output slew & SDK 2.0.0 clamp."""
        cur = np.asarray(cur_cmd_20, dtype=np.float64).reshape(20)
        q_des = np.asarray(q_des_20, dtype=np.float64).reshape(20)
        q_meas = np.asarray(q_meas_20, dtype=np.float64).reshape(20)
        qd_meas = np.asarray(qd_meas_20, dtype=np.float64).reshape(20)
        dt_f = require_strict_float(dt, "dt")
        if dt_f <= 0.0:
            raise PH2LiveSafetyAbortError(f"dt must be > 0, got {dt_f}")
        anchor = cur if prev_eff_20 is None else np.asarray(prev_eff_20, dtype=np.float64).reshape(20)
        if not (
            np.isfinite(cur).all()
            and np.isfinite(q_des).all()
            and np.isfinite(q_meas).all()
            and np.isfinite(qd_meas).all()
            and np.isfinite(anchor).all()
        ):
            raise PH2LiveSafetyAbortError("Non-finite joint vector passed to A32RealCompliantProfile.shape_command_rad")
        guard = self.to_guard_config()
        cur_next, q_eff = apply_compliant_substep_impedance(
            cur,
            q_des,
            q_meas,
            qd_meas,
            urdf_lo20,
            urdf_hi20,
            dt_f,
            guard,
        )
        # P1-R3: Enforce exact simultaneous feasible intersection of SDK/URDF limits, deflection cap, and slew cap!
        # If the 3 intervals have an empty intersection on any joint, fail closed (never violate one cap to satisfy another).
        if self.enabled:
            eps = np.where(SDK2_ROTARY_MASK, 1e-6, 0.0)
            sdk_lo = np.maximum(SDK2_SAFE_LOWER_RAD_20, np.asarray(urdf_lo20, dtype=np.float64).reshape(20)) + eps
            sdk_hi = np.minimum(SDK2_SAFE_UPPER_RAD_20, np.asarray(urdf_hi20, dtype=np.float64).reshape(20)) - eps

            ecap = guard.per_joint_deflection_cap_rad()
            n_act = max(0, min(20, int(guard.active_joints_count)))
            defl_lo = np.full(20, -np.inf, dtype=np.float64)
            defl_hi = np.full(20, +np.inf, dtype=np.float64)
            if n_act > 0:
                defl_lo[:n_act] = q_meas[:n_act] - ecap[:n_act]
                defl_hi[:n_act] = q_meas[:n_act] + ecap[:n_act]

            dq_max = float(self.slew_rad_s) * dt_f
            slew_lo = anchor - dq_max
            slew_hi = anchor + dq_max

            inter_lo = np.maximum(np.maximum(sdk_lo, defl_lo), slew_lo)
            inter_hi = np.minimum(np.minimum(sdk_hi, defl_hi), slew_hi)
            if np.any(inter_lo > inter_hi + 1e-9):
                bad_j = int(np.argmax(inter_lo - inter_hi))
                raise PH2LiveSafetyAbortError(
                    f"COMPLIANT CONSTRAINT INFEASIBLE on joint[{bad_j}] ({A32_JOINT_ORDER[bad_j]}): "
                    f"empty intersection of SDK [{sdk_lo[bad_j]:.4f}, {sdk_hi[bad_j]:.4f}], "
                    f"deflection [{defl_lo[bad_j]:.4f}, {defl_hi[bad_j]:.4f}], and "
                    f"slew [{slew_lo[bad_j]:.4f}, {slew_hi[bad_j]:.4f}] rad; aborting safely."
                )
            narrow = inter_lo > inter_hi
            if np.any(narrow):
                mid = 0.5 * (inter_lo + inter_hi)
                inter_lo = np.where(narrow, mid, inter_lo)
                inter_hi = np.where(narrow, mid, inter_hi)
            q_eff = np.clip(q_eff, inter_lo, inter_hi)
        else:
            q_eff = clamp_rad_for_sdk2(q_eff, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
        cur_next = clamp_rad_for_sdk2(cur_next, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
        # P1-03: When caller omits prev_eff_20, align returned cur_next with q_eff so chained calls never exceed slew_rad_s * dt!
        if self.enabled and prev_eff_20 is None:
            return q_eff.copy(), q_eff
        return cur_next, q_eff

    def check_motor_currents(self, curr_a_20: np.ndarray) -> float:
        """Enforce finite FUN 0x02 motor currents within global and lever-arm-scaled per-joint cutoffs."""
        curr = np.asarray(curr_a_20, dtype=np.float64).reshape(20)
        if not np.isfinite(curr).all():
            raise PH2LiveSafetyAbortError("OVER-CURRENT WATCHDOG: non-finite motor current reading in FUN 0x02")
        abs_c = np.abs(curr)
        peak_a = float(np.max(abs_c))
        if peak_a > self.max_motor_current_a + 1e-9:
            j_idx = int(np.argmax(abs_c))
            raise PH2LiveSafetyAbortError(
                f"OVER-CURRENT WATCHDOG: joint[{j_idx}] ({A32_JOINT_ORDER[j_idx]}) |I|={peak_a:.3f} A "
                f"> global limit {self.max_motor_current_a:.3f} A"
            )
        if self.enabled:
            limits = np.asarray(self.per_joint_current_limit_a_20, dtype=np.float64)
            excess = abs_c - limits
            worst_j = int(np.argmax(excess))
            if float(excess[worst_j]) > 1e-9:
                raise PH2LiveSafetyAbortError(
                    f"OVER-CURRENT WATCHDOG: joint[{worst_j}] ({A32_JOINT_ORDER[worst_j]}) |I|={abs_c[worst_j]:.3f} A "
                    f"> lever-arm-scaled limit {limits[worst_j]:.3f} A"
                )
        return peak_a

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "control_hz": self.control_hz,
            "slew_rad_s": self.slew_rad_s,
            "max_step_deg_per_tick": round(self.max_step_deg_per_tick, 4),
            "blend_steps": self.blend_steps,
            "residual_scale": self.residual_scale,
            "ref_playback_scale": self.ref_playback_scale,
            "qd_cap_rad_s": self.qd_cap_rad_s,
            "k_qd_s": self.k_qd_s,
            "e_cap_prox_rad": self.e_cap_prox_rad,
            "e_cap_yaw_dist_rad": self.e_cap_yaw_dist_rad,
            "active_joints_count": self.active_joints_count,
            "mit_vel_ff_out_rpm_2": list(self.mit_vel_ff_out_rpm_2),
            "mit_iq_ff_a_2": list(self.mit_iq_ff_a_2),
            "max_motor_current_a": self.max_motor_current_a,
            "per_joint_current_limit_a_20": list(self.per_joint_current_limit_a_20),
            "sim_reference_effort_limits_nm_20": list(self.sim_reference_effort_limits_nm_20),
            "sim_reference_hand_kp": self.sim_reference_hand_kp,
            "sim_reference_hand_kd": self.sim_reference_hand_kd,
            "sim_reference_f_eff_n": self.sim_reference_f_eff_n,
            "sdk2_wire_enforced_mechanisms": list(self.sdk2_wire_enforced_mechanisms),
            "sdk2_protocol_boundaries": list(self.sdk2_protocol_boundaries),
        }


def map_compliant_guard_to_a32_sdk2(
    guard: CompliantForceGuardConfig = DEFAULT_PH2_COMPLIANT_GUARD,
    *,
    max_motor_current_a: float = DEFAULT_PH2_MAX_MOTOR_CURRENT_A,
    control_hz: float = 50.0,
) -> A32RealCompliantProfile:
    """Map `CompliantForceGuardConfig` (default `DEFAULT_PH2_COMPLIANT_GUARD`) to real A3.2 SDK 2.0.0 profile."""
    max_curr = require_strict_float(max_motor_current_a, "max_motor_current_a")
    hz = require_strict_float(control_hz, "control_hz")
    if max_curr <= 0.0 or max_curr > 5.0:
        raise PH2LiveSafetyAbortError(f"max_motor_current_a={max_curr} outside safe range (0, 5.0] A")
    if hz <= 0.0 or hz > 200.0:
        raise PH2LiveSafetyAbortError(f"control_hz={hz} outside valid range (0, 200] Hz")
    slew = require_strict_float(guard.slew_rad_s, "guard.slew_rad_s")
    if slew <= 0.0:
        raise PH2LiveSafetyAbortError(f"guard.slew_rad_s must be > 0, got {slew}")

    eff_20 = guard.per_joint_effort_limits_nm()
    eff_max = max(float(np.max(eff_20)), 1e-6)
    min_curr_floor = min(0.55, max_curr)
    per_joint_curr_20 = tuple(
        round(min(max_curr, max(min_curr_floor, max_curr * float(e) / eff_max)), 4) for e in eff_20
    )
    return A32RealCompliantProfile(
        enabled=bool(guard.enabled),
        control_hz=hz,
        slew_rad_s=slew,
        max_step_deg_per_tick=math.degrees(slew / hz),
        blend_steps=int(guard.blend_steps),
        residual_scale=float(guard.residual_scale),
        ref_playback_scale=float(guard.min_freq_hz),
        qd_cap_rad_s=float(guard.qd_cap_rad_s),
        k_qd_s=float(guard.k_qd_s),
        e_cap_prox_rad=float(guard.e_cap_prox_rad),
        e_cap_yaw_dist_rad=float(guard.e_cap_yaw_dist_rad),
        active_joints_count=int(guard.active_joints_count),
        mit_vel_ff_out_rpm_2=(0.0, 0.0),
        mit_iq_ff_a_2=(0.0, 0.0),
        max_motor_current_a=max_curr,
        per_joint_current_limit_a_20=per_joint_curr_20,
        sim_reference_effort_limits_nm_20=tuple(round(float(x), 4) for x in eff_20),
        sim_reference_hand_kp=float(guard.hand_kp),
        sim_reference_hand_kd=float(guard.hand_kd),
        sim_reference_f_eff_n=float(guard.f_eff_n),
        sdk2_wire_enforced_mechanisms=(
            "FUN 0x20 (kFunHandPosBatch) 50 Hz position slew-rate clamp (<= 1.80 rad/s / 2.063 deg/tick)",
            "50 Hz excess-velocity damping brake (qd_cap=0.35 rad/s, k_qd=0.16 s) from FUN 0x02 encoders",
            "50 Hz smooth tanh encoder-deflection admittance (e_cap=0.092 rad proximal, 0.054 rad yaw/distal)",
            "FUN 0x20 MIT ThumbRoll/ThumbFlex zero velocity & zero current feedforward (mit_vel=0, mit_iq=0)",
            "Strict SDK 2.0.0 rotary & URDF joint limits via rad_to_sdk2_deg(strict=True)",
            "FUN 0x02 50 Hz global & lever-arm-scaled per-joint motor current watchdog E-stop cutoff",
        ),
        sdk2_protocol_boundaries=(
            "SDK 2.0.0 FUN 0x20 carries ONLY self_pos[18] + mit_pos[2] + mit_vel_ff[2] + mit_iq_ff[2]; "
            "it exposes NO per-tick kp/kd, NO per-tick motor current/torque limit frame, and NO standalone "
            "compliant force-control packet for either self or MIT actuators.",
            "Simulation actuator PD (kp=2.10, kd=0.40) and per-joint effort limits (0.027..0.102 Nm) are "
            "logged for reference only; physical H7 motor firmware gains/current caps must be bench-verified "
            "with a digital force gauge on one finger before touching the PH2 handle.",
            "Host closed loop runs at 50 Hz (20 ms) vs simulation 2 kHz (0.5 ms) substep impedance; sub-20 ms "
            "impact transients depend on physical H7 inner servo loop & mechanical pad compliance.",
        ),
    )


def classify_ph2_readiness_tier(hand_side: str, obs_modality: str) -> str:
    """Classify `(hand_side, obs_modality)` into the three-tier real-hardware readiness taxonomy."""
    if hand_side == "left" and obs_modality == MODALITY_NO_TACTILE:
        return "tier1_left_no_tactile"
    if hand_side == "right" and obs_modality == MODALITY_NO_TACTILE:
        return "tier2_right_hand_arm_b"
    if hand_side == "left" and obs_modality == MODALITY_WITH_TACTILE:
        return "tier3_with_tactile"
    return "tier2_tier3_right_with_tactile"


def validate_ph2_tier_gates(
    *,
    hand_side: str,
    obs_modality: str,
    confirm_hardware: bool,
    ack_right_hand_linkage: bool,
    confirm_right_arm_unverified: bool,
    enable_tactile_live_calibration: bool,
) -> dict[str, Any]:
    """Fail-closed Tier 1/2/3 hardware unlock verification before any motor or arm motion."""
    if not confirm_hardware:
        raise PH2LiveSafetyAbortError("BLOCKED: Live PH2 hardware control strictly requires --confirm-hardware.")
    tier = classify_ph2_readiness_tier(hand_side, obs_modality)
    if hand_side == "right":
        missing: list[str] = []
        if not ack_right_hand_linkage:
            missing.append("--ack-right-hand-linkage")
        if not confirm_right_arm_unverified:
            missing.append("--confirm-right-arm-unverified")
        if missing:
            raise PH2LiveSafetyAbortError(
                f"TIER 2 BLOCKED (right hand / Arm B): missing required unlock flag(s) {missing}. "
                f"Both --ack-right-hand-linkage AND --confirm-right-arm-unverified are mandatory. "
                f"{RIGHT_HAND_SDK2_LINKAGE_NOTE}"
            )
    if obs_modality == MODALITY_WITH_TACTILE and not enable_tactile_live_calibration:
        raise PH2LiveSafetyAbortError(
            "TIER 3 BLOCKED (with_tactile): live tactile execution is fail-closed by default; "
            "pass --enable-tactile-live-calibration after verifying physical FUN 0x04 skin arrays "
            "and allow live zeroTouch() baseline calibration."
        )
    return {
        "readiness_tier": tier,
        "confirm_hardware": True,
        "tier2_right_unlocked": hand_side == "right",
        "tier3_tactile_calibration_enabled": obs_modality == MODALITY_WITH_TACTILE,
    }


def verify_hand_transport_handshake(hand_transport: Any, *, expected_hand_side: str) -> dict[str, Any]:
    """Verify FUN 0x01 firmware handshake (`proto_major == 1`, `app_major == 1`) and strict `hand_side` match."""
    if not getattr(hand_transport, "connected", False):
        raise PH2LiveSafetyAbortError("HAND HANDSHAKE FAILED: A3HandTransportBridge is not connected.")
    fw = getattr(hand_transport, "firmware", None)
    if not isinstance(fw, Mapping):
        raise PH2LiveSafetyAbortError("HAND HANDSHAKE FAILED: missing FUN 0x01 firmware handshake reply.")
    proto_major = fw.get("proto_major")
    app_major = fw.get("app_major")
    fw_side = fw.get("hand_side")
    if proto_major != 1 or app_major != 1:
        raise PH2LiveSafetyAbortError(
            f"HAND HANDSHAKE FAILED: FUN 0x01 reports proto_major={proto_major!r}, app_major={app_major!r} "
            "(strictly require proto_major == 1 and app_major == 1)."
        )
    if fw_side != expected_hand_side:
        raise PH2LiveSafetyAbortError(
            f"HAND CHIRALITY MISMATCH: FUN 0x01 reports hand_side={fw_side!r}, "
            f"strictly requires exact match with --hand-side={expected_hand_side!r}."
        )
    return dict(fw)


def drain_and_verify_fresh_hand_telemetry(
    hand_transport: Any,
    *,
    max_drain_rounds: int = 2048,
    max_drain_bytes: int = 8 * 1024 * 1024,
    wait_timeout_s: float | None = None,
    max_motor_current_a: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[TouchSlotReading], dict[str, Any]]:
    """SOP 3.6: Drain RX until truly empty (0 bytes + 0 residual decoder bytes), reject sticky faults, and require >=1 post-drain forward FUN 0x02 frame."""
    raw_stale = getattr(hand_transport, "max_telem_stale_s", 0.5)
    try:
        stale_cap = require_strict_float(raw_stale, "max_telem_stale_s")
    except DeploymentContractError as exc:
        try:
            hand_transport.estop(f"invalid_max_telem_stale_s({raw_stale!r})")
        except Exception:
            pass
        raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: {exc}") from exc
    if stale_cap <= 0.0:
        try:
            hand_transport.estop(f"invalid_max_telem_stale_s({stale_cap!r})")
        except Exception:
            pass
        raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: max_telem_stale_s must be > 0, got {stale_cap!r}")

    if wait_timeout_s is None:
        eff_wait = min(0.25, stale_cap)
    else:
        try:
            eff_wait = require_strict_float(wait_timeout_s, "wait_timeout_s")
        except DeploymentContractError as exc:
            raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: {exc}") from exc
        if eff_wait <= 0.0:
            raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: wait_timeout_s must be > 0, got {eff_wait!r}")

    curr_cap: float | None = None
    if max_motor_current_a is not None:
        try:
            curr_cap = require_strict_float(max_motor_current_a, "max_motor_current_a")
        except DeploymentContractError as exc:
            raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: {exc}") from exc
        if curr_cap <= 0.0:
            raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: max_motor_current_a must be > 0, got {curr_cap!r}")

    def _check_intermediate_health(phase: str) -> None:
        if hasattr(hand_transport, "check_sticky_telem_fault"):
            try:
                hand_transport.check_sticky_telem_fault()
            except A3TransportError as exc:
                raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG ({phase}): {exc}") from exc
        faults = list(getattr(hand_transport, "_seen_telem_faults", ()))
        rollback = bool(getattr(hand_transport, "_seen_tick_rollback", False))
        if faults or rollback:
            reason = f"sop36_{phase}_fault:{';'.join(faults) if faults else 'tick_ms_rollback'}"
            try:
                hand_transport.estop(reason)
            except Exception:
                pass
            raise PH2LiveSafetyAbortError(
                f"SOP 3.6 WATCHDOG ({phase}): intermediate telemetry fault/rollback detected: {faults or ['tick_ms_rollback']}"
            )
        if curr_cap is not None:
            peak_c = float(getattr(hand_transport, "_seen_telem_peak_curr_a", 0.0))
            if not math.isfinite(peak_c) or peak_c > curr_cap + 1e-9:
                reason = f"sop36_{phase}_overcurrent({peak_c:.3f}A>{curr_cap:.3f}A)"
                try:
                    hand_transport.estop(reason)
                except Exception:
                    pass
                raise PH2LiveSafetyAbortError(
                    f"SOP 3.6 WATCHDOG ({phase}): intermediate frame peak current {peak_c:.3f} A > {curr_cap:.3f} A"
                )

    _check_intermediate_health("pre_drain")
    if hasattr(hand_transport, "reset_telem_drain_diagnostics"):
        hand_transport.reset_telem_drain_diagnostics()

    # Phase 1 (P0-R1): Drain ALL buffered stale RX bytes until non-blocking read returns 0 bytes AND decoder has 0 residual bytes!
    drained_bytes = 0
    drained_rounds = 0
    residual_rx_bytes = 0
    if hasattr(hand_transport, "drain_rx_until_empty"):
        d_info = hand_transport.drain_rx_until_empty(
            max_rounds=max(1, int(max_drain_rounds)),
            max_bytes=max(1, int(max_drain_bytes)),
        )
        _check_intermediate_health("drain")
        drained = int(d_info.get("frames_decoded", 0))
        drained_bytes = int(d_info.get("bytes_read", 0))
        drained_rounds = int(d_info.get("rounds", 0))
        residual_rx_bytes = int(d_info.get("residual_rx_bytes", 0))
        if not bool(d_info.get("drained_empty", False)):
            try:
                hand_transport.estop("sop36_rx_drain_budget_exhausted")
            except Exception:
                pass
            raise PH2LiveSafetyAbortError(
                f"SOP 3.6 WATCHDOG: RX drain budget exhausted after {drained_rounds} rounds / {drained_bytes} bytes "
                "without reaching empty RX buffer; refusing stale backlog."
            )
        if residual_rx_bytes != 0:
            try:
                hand_transport.estop("sop36_rx_residual_half_frame")
            except Exception:
                pass
            raise PH2LiveSafetyAbortError(
                f"SOP 3.6 WATCHDOG: {residual_rx_bytes} undecoded residual byte(s) remain in FrameDecoder buffer "
                "after RX drain (truncated/half frame); refusing stale backlog."
            )
    else:
        drained = 0
        drained_empty_fallback = False
        for _ in range(max(1, int(max_drain_rounds))):
            drained_rounds += 1
            n = int(hand_transport.poll(timeout_s=0.0))
            drained += n
            _check_intermediate_health("drain")
            if n == 0:
                drained_empty_fallback = True
                break
        if not drained_empty_fallback:
            try:
                hand_transport.estop("sop36_rx_drain_budget_exhausted")
            except Exception:
                pass
            raise PH2LiveSafetyAbortError(
                f"SOP 3.6 WATCHDOG: RX drain budget exhausted after {drained_rounds} rounds without emptying buffer."
            )

    # Phase 2: Require >= 1 brand-new forward-advancing FUN 0x02 frame arriving AFTER RX is confirmed empty
    has_fwd_counter = hasattr(hand_transport, "_telem_forward_count")
    fwd_after_drain = int(getattr(hand_transport, "_telem_forward_count", 0))
    tick_after_drain = getattr(hand_transport, "_last_telem_tick_ms", None)
    fresh_frames = 0
    deadline = time.monotonic() + eff_wait
    while True:
        rem = deadline - time.monotonic()
        slice_t = min(0.01, max(0.0, rem))
        n_new = int(hand_transport.poll(timeout_s=slice_t))
        fresh_frames += n_new
        _check_intermediate_health("post_drain_wait")
        if has_fwd_counter:
            if int(getattr(hand_transport, "_telem_forward_count", 0)) > fwd_after_drain:
                break
        elif n_new > 0:
            break
        if time.monotonic() >= deadline:
            break

    if has_fwd_counter and int(getattr(hand_transport, "_telem_forward_count", 0)) <= fwd_after_drain:
        try:
            hand_transport.estop("post_move_no_fresh_telemetry")
        except Exception:
            pass
        raise PH2LiveSafetyAbortError(
            f"SOP 3.6 WATCHDOG: no fresh forward-advancing FUN 0x02 frame arrived within {eff_wait:.3f} s "
            f"after draining {drained} buffered frame(s) ({drained_bytes} B, tick_after_drain={tick_after_drain!r})."
        )

    q_deg, curr_a, slots = hand_transport.read_joint_state_sdk2_deg(max_stale_s=stale_cap)
    _check_intermediate_health("post_read")
    latest = getattr(hand_transport, "latest_telem", None)
    last_mono = getattr(hand_transport, "last_telem_monotonic", None)
    age_s = (time.monotonic() - float(last_mono)) if last_mono is not None else float("nan")
    if not math.isfinite(age_s) or age_s > stale_cap:
        try:
            hand_transport.estop(f"stale_hand_telemetry({age_s:.3f}s>{stale_cap:.3f}s)")
        except Exception:
            pass
        raise PH2LiveSafetyAbortError(f"SOP 3.6 WATCHDOG: telemetry age {age_s!r} s exceeds limit {stale_cap:.3f} s")
    summary = {
        "drained_frames": int(drained),
        "drained_bytes": int(drained_bytes),
        "drained_rounds": int(drained_rounds),
        "residual_rx_bytes": int(residual_rx_bytes),
        "fresh_frames_received": int(fresh_frames),
        "tick_after_drain": int(tick_after_drain) if tick_after_drain is not None else None,
        "tick_ms": int(latest["tick_ms"]) if isinstance(latest, Mapping) and "tick_ms" in latest else None,
        "telem_age_s": round(age_s, 4),
        "fresh_ok": True,
    }
    return q_deg, curr_a, slots, summary


def verify_and_zero_tactile_channel(
    hand_transport: Any,
    tactile_cfg: TactileProxyConfig,
    *,
    window_s: float = 3.0,
    min_valid_slots: int = 1,
    max_touch_stale_s: float = 0.5,
) -> dict[str, Any]:
    """Tier 3 fail-closed FUN 0x04 tactile probe + live `zeroTouch()` baseline calibration gate (hardened per P1-R2)."""
    try:
        eff_window = require_strict_float(window_s, "window_s")
        eff_stale = require_strict_float(max_touch_stale_s, "max_touch_stale_s")
    except DeploymentContractError as exc:
        raise PH2LiveSafetyAbortError(f"TIER 3 TACTILE PROBE FAILED: {exc}") from exc
    if eff_window <= 0.0 or eff_stale <= 0.0:
        raise PH2LiveSafetyAbortError(
            f"TIER 3 TACTILE PROBE FAILED: window_s ({eff_window}) and max_touch_stale_s ({eff_stale}) must be > 0."
        )

    try:
        hand_transport.poll(timeout_s=0.02)
        raw_slots = hand_transport.get_touch_slots()
    except Exception as exc:
        raise PH2LiveSafetyAbortError(f"TIER 3 TACTILE PROBE FAILED: cannot poll FUN 0x04 channel ({exc})") from exc

    if hasattr(hand_transport, "last_touch_monotonic"):
        t_mono = getattr(hand_transport, "last_touch_monotonic", None)
        if t_mono is None:
            raise PH2LiveSafetyAbortError(
                "TIER 3 TACTILE PROBE FAILED: no live FUN 0x04 tactile frame received."
            )
        t_age = time.monotonic() - float(t_mono)
        if not math.isfinite(t_age) or t_age > eff_stale:
            raise PH2LiveSafetyAbortError(
                f"TIER 3 TACTILE PROBE FAILED: FUN 0x04 tactile frame is stale ({t_age:.3f} s > {eff_stale:.3f} s)."
            )

    if len(raw_slots) != TOUCH_SLOT_COUNT:
        raise PH2LiveSafetyAbortError(
            f"TIER 3 TACTILE PROBE FAILED: expected {TOUCH_SLOT_COUNT} slots, got {len(raw_slots)}"
        )

    valid_before: list[int] = []
    for idx, sl in enumerate(raw_slots):
        if not isinstance(sl, TouchSlotReading):
            raise PH2LiveSafetyAbortError(f"TIER 3 TACTILE PROBE FAILED: slot {idx} is not TouchSlotReading")
        if sl.valid:
            if sl.rows <= 0 or sl.cols <= 0 or sl.vals is None:
                raise PH2LiveSafetyAbortError(
                    f"TIER 3 TACTILE PROBE FAILED: slot {idx} reports valid=True with invalid dims ({sl.rows}x{sl.cols})"
                )
            arr = np.asarray(sl.vals, dtype=np.float64)
            if arr.size != sl.rows * sl.cols and arr.size != 2 * sl.rows * sl.cols:
                raise PH2LiveSafetyAbortError(
                    f"TIER 3 TACTILE PROBE FAILED: slot {idx} taxel count mismatch (shape={arr.shape}, {sl.rows}x{sl.cols})"
                )
            if np.any(np.isfinite(arr)):
                valid_before.append(idx)

    if len(valid_before) < int(min_valid_slots):
        raise PH2LiveSafetyAbortError(
            f"TIER 3 TACTILE PROBE FAILED: only {len(valid_before)} valid finite FUN 0x04 slot(s) detected "
            f"(require >= {min_valid_slots}); refusing with_tactile live run."
        )

    t_zero_start = time.monotonic()
    t_before_zero = getattr(hand_transport, "last_touch_monotonic", None)
    rx_before_zero = getattr(hand_transport, "_touch_rx_count", None)
    try:
        try:
            raw_base = hand_transport.zero_touch(
                window_s=eff_window,
                max_gap_s=eff_stale,
                min_fresh_slots=int(min_valid_slots),
            )
        except TypeError:
            raw_base = hand_transport.zero_touch(window_s=eff_window)
        baseline = np.asarray(raw_base, dtype=np.float64).reshape(TOUCH_SLOT_COUNT)
    except Exception as exc:
        raise PH2LiveSafetyAbortError(f"TIER 3 zeroTouch() CALIBRATION FAILED: {exc}") from exc

    # Post-zeroTouch() advancement, continuous-gap & per-slot freshness verification (P1-R2)
    if hasattr(hand_transport, "last_touch_monotonic"):
        t_after_zero = getattr(hand_transport, "last_touch_monotonic", None)
        if t_after_zero is None:
            raise PH2LiveSafetyAbortError("TIER 3 zeroTouch() FAILED: no live FUN 0x04 timestamp recorded.")
        if t_before_zero is not None and float(t_after_zero) <= float(t_before_zero):
            raise PH2LiveSafetyAbortError(
                "TIER 3 zeroTouch() FAILED: FUN 0x04 tactile stream did not advance during zeroTouch() window (frozen/stale stream)."
            )
        if rx_before_zero is not None and int(getattr(hand_transport, "_touch_rx_count", 0)) <= int(rx_before_zero):
            raise PH2LiveSafetyAbortError(
                "TIER 3 zeroTouch() FAILED: zero new FUN 0x04 packets received during zeroTouch() window."
            )
        t_post_age = time.monotonic() - float(t_after_zero)
        if not math.isfinite(t_post_age) or t_post_age > eff_stale:
            raise PH2LiveSafetyAbortError(
                f"TIER 3 zeroTouch() FAILED: post-zero FUN 0x04 frame is stale ({t_post_age:.3f} s > {eff_stale:.3f} s)."
            )

    fresh_slots_attr = getattr(hand_transport, "touch_zero_fresh_slots", None)
    slot_mono_map = getattr(hand_transport, "touch_slot_monotonic", None)
    if fresh_slots_attr is not None:
        fresh_slot_indices = [int(i) for i in fresh_slots_attr]
        if len(fresh_slot_indices) < int(min_valid_slots):
            raise PH2LiveSafetyAbortError(
                f"TIER 3 zeroTouch() FAILED: only {len(fresh_slot_indices)} slot(s) refreshed in window "
                f"(require >= {min_valid_slots})."
            )
        if isinstance(slot_mono_map, Mapping):
            now_chk = time.monotonic()
            for s_i in fresh_slot_indices:
                s_ts = slot_mono_map.get(s_i)
                if s_ts is None or float(s_ts) < t_zero_start - 1e-6:
                    raise PH2LiveSafetyAbortError(
                        f"TIER 3 zeroTouch() FAILED: slot {s_i} timestamp predates calibration window."
                    )
                if (now_chk - float(s_ts)) > eff_stale:
                    raise PH2LiveSafetyAbortError(
                        f"TIER 3 zeroTouch() FAILED: slot {s_i} went stale ({now_chk - float(s_ts):.3f} s > {eff_stale:.3f} s)."
                    )
    else:
        fresh_slot_indices = list(valid_before)

    if not np.isfinite(baseline).all() or np.any(baseline < 0.0):
        raise PH2LiveSafetyAbortError(f"TIER 3 zeroTouch() returned invalid baseline: {baseline.tolist()}")
    if not bool(getattr(hand_transport, "_touch_zero_active", True)):
        raise PH2LiveSafetyAbortError("TIER 3 zeroTouch() did not activate host-side baseline subtraction.")

    post_slots = hand_transport.get_touch_slots()
    try:
        frame = decode_sdk2_touch_slots(post_slots, config=tactile_cfg)
    except Exception as exc:
        raise PH2LiveSafetyAbortError(f"TIER 3 POST-ZERO TACTILE DECODE FAILED: {exc}") from exc

    feat_vec = frame.to_vector()
    if feat_vec.shape != (TACTILE_FEATURE_DIM,) or not np.isfinite(feat_vec).all():
        raise PH2LiveSafetyAbortError("TIER 3 POST-ZERO TACTILE FRAME NON-FINITE OR BAD SHAPE")
    valid_after_indices = [i for i in range(TOUCH_SLOT_COUNT) if float(frame.valid_mask[i]) > 0.5]
    if fresh_slots_attr is not None:
        stale_leaked = [i for i in valid_after_indices if i not in fresh_slot_indices]
        if stale_leaked:
            raise PH2LiveSafetyAbortError(
                f"TIER 3 POST-ZERO STALE CACHE LEAK: unrefreshed slot(s) {stale_leaked} remained valid after zeroTouch()."
            )
    valid_after = len(valid_after_indices)
    if valid_after < int(min_valid_slots):
        raise PH2LiveSafetyAbortError(
            f"TIER 3 POST-ZERO TACTILE FRAME HAS {valid_after} VALID SLOTS (< {min_valid_slots})"
        )

    return {
        "probe_passed": True,
        "zero_touch_window_s": eff_window,
        "valid_slot_indices": valid_after_indices,
        "valid_slot_count": valid_after,
        "zero_touch_baseline_6": [round(float(x), 4) for x in baseline],
        "tactile_feature_dim": TACTILE_FEATURE_DIM,
    }


def _safe_stderr_alert(msg: str) -> None:
    """Emit a hardware safety alert to stderr without EVER raising (immune to BrokenPipeError/OSError, P0-07)."""
    try:
        print(msg, file=sys.stderr, flush=True)
    except Exception:
        pass


def confirm_manual_screwdriver_preplacement(
    *,
    confirm_screwdriver_preplaced: bool,
    context: Mapping[str, Any],
    preplace_confirm_hook: Callable[[dict[str, Any]], bool] | None = None,
    operator_id: str = "",
    confirmation_mode: str = "interactive_tty",
    input_fn: Callable[[str], str] = input,
    arm_monitor_fn: Callable[[], None] | None = None,
    on_monitor_abort_fn: Callable[[BaseException], None] | None = None,
    monitor_interval_s: float = 0.02,
    monitor_join_timeout_s: float = 1.0,
) -> dict[str, Any]:
    """Fail-closed manual PH2 screwdriver pre-placement confirmation gate with hardened background arm health monitor."""
    if not confirm_screwdriver_preplaced:
        raise PH2LiveSafetyAbortError(
            "MANUAL PRE-PLACEMENT GATE BLOCKED: Live PH2 driving strictly requires explicit operator confirmation "
            "that the PH2 screwdriver handle is manually placed in the open hand and tip is seated in the M4 screw "
            "(--confirm-screwdriver-preplaced)."
        )
    ctx_dict = dict(context)
    eff_mode = str(confirmation_mode)
    eff_operator = str(operator_id).strip()

    # P0-05 & P1-01: Background arm watchdog started INSIDE try/finally; immediately triggers hardware E-stop on fault/drift,
    # and fails closed if join() times out with the monitor thread still alive!
    monitor_errors: list[BaseException] = []
    monitor_wedged = False
    stop_evt = threading.Event()
    mon_thread: threading.Thread | None = None
    if arm_monitor_fn is not None:
        arm_monitor_fn()

        def _arm_watch_worker() -> None:
            interval = max(0.005, float(monitor_interval_s))
            while not stop_evt.is_set():
                try:
                    arm_monitor_fn()
                except BaseException as exc:
                    monitor_errors.append(exc)
                    # P0-05: Immediately de-energize arm & hand on live drift/drop — NEVER leave a drifting arm energized next to operator!
                    if on_monitor_abort_fn is not None:
                        try:
                            on_monitor_abort_fn(exc)
                        except Exception:
                            pass
                    _safe_stderr_alert(
                        f"[CRITICAL HARDWARE SAFETY ALERT] Locked Tianji arm anomaly during manual pre-placement "
                        f"({exc}) — IMMEDIATE E-STOP TRIGGERED, PULL HANDS CLEAR!"
                    )
                    return
                stop_evt.wait(interval)

        mon_thread = threading.Thread(target=_arm_watch_worker, name="ph2_preplace_arm_watchdog", daemon=True)

    try:
        # P1-01: Start inside try so SIGTERM/KeyboardInterrupt in the startup window ALWAYS enters finally & joins!
        if mon_thread is not None:
            mon_thread.start()
        if preplace_confirm_hook is not None:
            eff_mode = "callback_hook"
            if not bool(preplace_confirm_hook(ctx_dict)):
                raise PH2LiveSafetyAbortError(
                    "MANUAL PRE-PLACEMENT GATE REJECTED: operator confirmation hook returned False."
                )
            if not eff_operator:
                eff_operator = "hook_verified_operator"
        elif eff_mode == "non_interactive_audit":
            if not eff_operator:
                raise PH2LiveSafetyAbortError(
                    "MANUAL PRE-PLACEMENT GATE BLOCKED: non-interactive audit mode requires non-empty "
                    "--preplace-operator-id."
                )
        else:
            eff_mode = "interactive_tty"
            # P2-R3: Unconditionally enforce sys.stdin.isatty() in interactive_tty mode (no custom input_fn bypass!)
            if not sys.stdin.isatty():
                raise PH2LiveSafetyAbortError(
                    "MANUAL PRE-PLACEMENT GATE BLOCKED: interactive_tty mode unconditionally requires a real TTY stdin "
                    "(refusing non-TTY/piped stdin; use preplace_confirm_hook or --non-interactive-confirm --preplace-operator-id <ID>)."
                )
            prompt = (
                "[PH2 PRE-PLACEMENT CHECK] Confirm PH2 screwdriver handle is seated in open A3.2 hand and "
                "Phillips bit is engaged in M4 screw slot. Type 'SEATED' to start 50 Hz driving: "
            )
            try:
                reply = str(input_fn(prompt)).strip()
            except EOFError as exc:
                raise PH2LiveSafetyAbortError(
                    "MANUAL PRE-PLACEMENT GATE BLOCKED: EOF waiting for interactive 'SEATED' confirmation "
                    "(pass --non-interactive-confirm --preplace-operator-id <ID> for audited non-TTY execution)."
                ) from exc
            if reply != "SEATED":
                raise PH2LiveSafetyAbortError(
                    f"MANUAL PRE-PLACEMENT GATE REJECTED: expected 'SEATED', got {reply!r}."
                )
            if not eff_operator:
                eff_operator = "interactive_tty_operator"
    finally:
        stop_evt.set()
        if mon_thread is not None and mon_thread.is_alive():
            mon_thread.join(timeout=max(0.05, float(monitor_join_timeout_s)))
            # P0-05: If monitor thread is STILL alive (wedged inside arm.read_state()), fail closed & alert!
            if mon_thread.is_alive():
                monitor_wedged = True
                wedge_exc = PH2LiveSafetyAbortError(
                    "preplacement_monitor_thread_wedged_timeout: arm monitor thread did not exit within join timeout"
                )
                monitor_errors.append(wedge_exc)
                if on_monitor_abort_fn is not None:
                    try:
                        on_monitor_abort_fn(wedge_exc)
                    except Exception:
                        pass
                _safe_stderr_alert(
                    "[CRITICAL HARDWARE SAFETY ALERT] Pre-placement arm monitor thread wedged (join timeout) — "
                    "ABORTING SESSION & TRIGGERING E-STOP!"
                )

    if monitor_errors:
        first_err = monitor_errors[0]
        raise PH2LiveSafetyAbortError(
            f"ARM HEALTH ABORT during manual pre-placement wait (wedged={monitor_wedged}): {first_err}"
        ) from first_err
    if arm_monitor_fn is not None:
        arm_monitor_fn()

    return {
        "confirmed": True,
        "mode": eff_mode,
        "operator_id": eff_operator,
        "confirmed_utc": datetime.now(timezone.utc).isoformat(),
        "confirmed_monotonic_s": round(time.monotonic(), 4),
        "hand_side": ctx_dict.get("hand_side"),
        "obs_modality": ctx_dict.get("obs_modality"),
        "readiness_tier": ctx_dict.get("readiness_tier"),
        "arm_backend": ctx_dict.get("arm_backend"),
        "monitor_wedged": False,
    }


def _atomic_write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _install_interrupt_guards(
    sig_record: dict[str, Any],
) -> list[tuple[int, Any]]:
    """Install reentrant-safe SIGINT & SIGTERM guards on main thread (NO I/O inside signal handler!)."""
    if threading.current_thread() is not threading.main_thread():
        return []
    installed: list[tuple[int, Any]] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev = signal.getsignal(sig)

        def _handler(signum: int, _frame: Any, _sig_name: str = sig.name) -> None:
            sig_record["signal"] = _sig_name
            raise KeyboardInterrupt(f"Received signal {signum} ({_sig_name})")

        signal.signal(sig, _handler)
        installed.append((sig, prev))
    return installed


@contextlib.contextmanager
def _mask_interrupt_signals() -> Any:
    """Temporarily ignore SIGINT/SIGTERM during hardware E-stop/shutdown so double Ctrl+C cannot interrupt stop frames."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    saved: list[tuple[int, Any]] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        saved.append((sig, signal.getsignal(sig)))
        signal.signal(sig, signal.SIG_IGN)
    try:
        yield
    finally:
        for sig, prev in saved:
            signal.signal(sig, prev)


def run_ph2_live_session(
    ctrl: PH2RealHardwareController,
    *,
    hand_transport: Any,
    arm: Any | None = None,
    arm_backend: str = "none",
    confirm_hardware: bool = False,
    ack_right_hand_linkage: bool = False,
    confirm_right_arm_unverified: bool = False,
    enable_tactile_live_calibration: bool = False,
    confirm_screwdriver_preplaced: bool = False,
    preplace_confirm_hook: Callable[[dict[str, Any]], bool] | None = None,
    preplace_operator_id: str = "",
    preplace_confirmation_mode: str = "interactive_tty",
    input_fn: Callable[[str], str] = input,
    fixed_scene_meta: Path | str | None = None,
    board_origin_xyz_m: Sequence[float] | None = None,
    target_screw_xyz_m: Sequence[float] | None = None,
    board_rpy_deg: Sequence[float] | None = None,
    calibration_3pt_arm_m: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    orient_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
    nudge_rpy_deg: Sequence[float] | None = None,
    align_only: bool = False,
    retract_on_align_only: bool = False,
    seconds: float = 12.0,
    retract_z_m: float = DEFAULT_PH2_RETRACT_Z_M,
    compliant_profile: A32RealCompliantProfile | None = None,
    tactile_zero_window_s: float = 3.0,
    open_verify_tol_deg: float = 5.0,
    open_verify_timeout_s: float = 2.0,
    arm_drift_tol_deg: float = DEFAULT_PH2_ARM_DRIFT_TOL_DEG,
    audit_log_path: Path | str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute fail-closed 50 Hz PH2 screwdriver live control loop (`--arm-backend none|tianji`).

    Guarantees:
      1. Tier 1/2/3 fail-closed validation, FUN 0x01 (`proto_major==1, app_major==1, hand_side` exact match),
         and dynamic `0.350 m` tool-length flange floor enforcement BEFORE any motion (separating physical
         tabletop reference frame from `--target-screw-xyz` so low targets can never cancel out the floor).
      2. SOP 3.6 post-arm-move & post-preplacement telemetry RX drain rejecting intermediate faults/rollbacks
         and requiring >= 1 brand-new forward-advancing FUN 0x02 frame after drain.
      3. `DEFAULT_PH2_COMPLIANT_GUARD` -> `A32RealCompliantProfile` command shaping (strict output slew cap,
         velocity brake, smooth tanh deflection admittance, synced `seat_blend_ramp_steps`) + FUN 0x02 current
         watchdog on EVERY driving tick, post-loop tail read, and release ramp tick.
      4. Mandatory manual PH2 screwdriver pre-placement confirmation gate (with TTY guard, logged to audit JSON).
      5. Fail-closed in-place E-stop on drop, stall, over-current, arm idle/drift, or signal (never blindly
         retracting a jammed screwdriver) + reentrant-safe `SIGINT`/`SIGTERM` handlers (zero I/O in handler,
         signal-masked shutdown, honest wire-dispatch reporting).
    """
    if arm_backend not in ("none", "tianji"):
        raise PH2LiveSafetyAbortError(f"Invalid arm_backend={arm_backend!r}; expected 'none' or 'tianji'.")
    if arm_backend == "tianji" and arm is None:
        raise PH2LiveSafetyAbortError("arm_backend='tianji' requires a connected TianjiMarvinArmAdapter.")
    if arm_backend == "none" and arm is not None:
        raise PH2LiveSafetyAbortError("arm_backend='none' forbids passing an arm adapter.")
    if align_only and arm_backend != "tianji":
        raise PH2LiveSafetyAbortError("--align-only strictly requires --arm-backend tianji.")

    dur_s = require_strict_float(seconds, "seconds")
    if dur_s <= 0.0:
        raise PH2LiveSafetyAbortError(f"seconds must be > 0, got {dur_s}")
    retract_lift = require_strict_float(retract_z_m, "retract_z_m")
    if retract_lift < 0.0:
        raise PH2LiveSafetyAbortError(f"retract_z_m must be >= 0, got {retract_lift}")

    profile = (
        map_compliant_guard_to_a32_sdk2(DEFAULT_PH2_COMPLIANT_GUARD)
        if compliant_profile is None
        else compliant_profile
    )
    # P2-R1: Strictly align soft-landing ramp steps to profile.blend_steps (22) when compliant profile is active
    if profile.enabled:
        ctrl.seat_blend_ramp_steps = int(profile.blend_steps)

    profile_dict = profile.to_dict()
    profile_dict["applied_seat_blend_ramp_steps"] = int(ctrl.seat_blend_ramp_steps)

    audit: dict[str, Any] = {
        "schema_version": "a32_ph2_live_audit_v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "finished_utc": None,
        "mode": "align_only" if align_only else "live_ph2_driving",
        "hand_model": A3_HAND_MODEL_V12,
        "sdk_version": A3_SDK_VERSION,
        "hand_side": ctrl.hand_side,
        "obs_modality": ctrl.obs_modality,
        "readiness_tier": classify_ph2_readiness_tier(ctrl.hand_side, ctrl.obs_modality),
        "arm_backend": arm_backend,
        "bundle_dir": str(ctrl.bundle_dir),
        "compliant_profile": profile_dict,
        "firmware_handshake": None,
        "calibration_summary": None,
        "tactile_calibration": None,
        "manual_preplacement_gate": None,
        "post_align_telem_drain": None,
        "post_preplace_telem_drain": None,
        "arm_aligned": None,
        "arm_nudged": None,
        "arm_retracted": None,
        "audit_log_persisted": False,
        "audit_log_write_error": None,
        "safety_gates": {
            "tier_gate_passed": False,
            "handshake_verified": False,
            "min_board_flange_z_m": None,
            "estop_triggered": False,
            "estop_reason": "",
            "clean_shutdown_dispatched": False,
            "hand_fun21_dispatched": False,
            "hand_mit_hold_dispatched": False,
            "hand_fun21_and_mit_hold_dispatched": False,
            "hand_estop_error": None,
            "marvin_state0_dispatched": False,
            "marvin_estop_error": None,
        },
        "runtime_metrics": {
            "ticks": 0,
            "stall_detected": False,
            "drop_detected": False,
            "max_cmd_step_deg": 0.0,
            "max_deflection_rad": 0.0,
            "max_motor_current_a": 0.0,
            "admittance_clamped_ticks": 0,
            "max_arm_drift_deg": 0.0,
        },
    }

    estop_state = {"dispatched": False, "reason": ""}
    sig_record: dict[str, Any] = {"signal": None}
    stop_state_lock = threading.Lock()
    # P0-05: Reuse arm._sdk_lock (threading.RLock) so main-thread SIGTERM re-entry into _dispatch_arm_stop()
    # never self-deadlocks (0 ms re-entrant acquire), while cross-thread wedged monitor still times out at 0.5 s!
    arm_lock = getattr(arm, "_sdk_lock", None) if arm is not None else None
    if arm_lock is None:
        arm_lock = threading.RLock()
    q_arm_locked_deg: np.ndarray | None = None

    def _assert_hand_fault_free(stage: str) -> None:
        """P0-03: Refuse ANY arm motion if hand_transport has latched a sticky telemetry fault/over-current/rollback."""
        if hasattr(hand_transport, "check_sticky_telem_fault"):
            try:
                hand_transport.check_sticky_telem_fault()
            except A3TransportError as exc:
                if "overcurrent" in str(exc).lower():
                    raise PH2LiveSafetyAbortError(f"OVER-CURRENT WATCHDOG ({stage}): {exc}") from exc
                raise PH2LiveSafetyAbortError(f"HAND FAULT INTERLOCK ({stage}): {exc}") from exc

    def _verify_arm_locked_health(stage: str) -> None:
        if arm is None:
            return
        acquired = False
        try:
            acquired = arm_lock.acquire(timeout=0.5)
            if not acquired:
                raise PH2LiveSafetyAbortError(
                    f"ARM LOCK TIMEOUT ({stage}): failed to acquire arm_lock within 0.5 s (monitor thread wedged)."
                )
            if not arm.is_locked() or bool(getattr(arm, "estop_latched", False)):
                raise PH2LiveSafetyAbortError(
                    f"ARM INTERLOCK ({stage}): Tianji arm unlocked or E-stopped."
                )
            arm_st = arm.read_state()
            if int(arm_st["state"]) != 1:
                raise PH2LiveSafetyAbortError(
                    f"ARM STATE ABORT ({stage}): Tianji arm dropped out of position mode (state={arm_st['state']} != 1)!"
                )
            arm_err = int(arm_st.get("error", arm_st.get("err_code", 0)))
            if arm_err != 0:
                raise PH2LiveSafetyAbortError(
                    f"ARM FAULT ABORT ({stage}): MARVIN controller fault error={arm_err}!"
                )
            if q_arm_locked_deg is not None:
                q_arm_now = np.asarray(arm_st["q_deg"], dtype=np.float64).reshape(7)
                drift_deg = float(np.max(np.abs(q_arm_now - q_arm_locked_deg)))
                audit["runtime_metrics"]["max_arm_drift_deg"] = round(
                    max(float(audit["runtime_metrics"]["max_arm_drift_deg"]), drift_deg),
                    4,
                )
                if drift_deg > float(arm_drift_tol_deg) + 1e-9:
                    raise PH2LiveSafetyAbortError(
                        f"ARM LOCK DRIFT ABORT ({stage}): locked wrist drifted {drift_deg:.3f} deg > {arm_drift_tol_deg:.3f} deg"
                    )
        finally:
            if acquired:
                arm_lock.release()

    def _dispatch_hand_stop(reason: str, alerts: list[str]) -> bool:
        try:
            res_ok = hand_transport.estop(reason)
            if isinstance(res_ok, bool):
                wire_ok = res_ok
            elif hasattr(hand_transport, "last_estop_wire_ok"):
                wire_ok = bool(hand_transport.last_estop_wire_ok)
            else:
                wire_ok = True
            fun21_ok = (
                bool(hand_transport.last_estop_fun21_ok)
                if hasattr(hand_transport, "last_estop_fun21_ok")
                else wire_ok
            )
            mit_ok = (
                bool(hand_transport.last_estop_mit_hold_ok)
                if hasattr(hand_transport, "last_estop_mit_hold_ok")
                else wire_ok
            )
            combined_ok = bool(fun21_ok and mit_ok and wire_ok)
            with stop_state_lock:
                audit["safety_gates"]["hand_fun21_dispatched"] = fun21_ok
                audit["safety_gates"]["hand_mit_hold_dispatched"] = mit_ok
                audit["safety_gates"]["hand_fun21_and_mit_hold_dispatched"] = combined_ok
                if not combined_ok:
                    err_txt = str(getattr(hand_transport, "last_estop_error", "") or "estop_wire_write_failed")
                    audit["safety_gates"]["hand_estop_error"] = err_txt
                    alerts.append(
                        f"[CRITICAL HARDWARE SAFETY ALERT] A3.2 hand stop incomplete "
                        f"(fun21={fun21_ok}, mit_hold={mit_ok}, err={err_txt}) — PRESS PHYSICAL E-STOP!"
                    )
            return combined_ok
        except Exception as exc:
            with stop_state_lock:
                audit["safety_gates"]["hand_fun21_dispatched"] = False
                audit["safety_gates"]["hand_mit_hold_dispatched"] = False
                audit["safety_gates"]["hand_fun21_and_mit_hold_dispatched"] = False
                audit["safety_gates"]["hand_estop_error"] = f"{type(exc).__name__}: {exc}"
            alerts.append(
                f"[CRITICAL HARDWARE SAFETY ALERT] A3.2 hand stop threw {type(exc).__name__}: {exc} — PRESS PHYSICAL E-STOP!"
            )
            return False

    def _dispatch_arm_stop(reason: str, *, estop: bool, alerts: list[str]) -> bool:
        if arm is None:
            return True
        # P0-05: Acquire re-entrant arm_lock inside try/finally (zero bare acquire->try signal window, bounded 0.5 s cross-thread)!
        acquired = False
        try:
            acquired = arm_lock.acquire(timeout=0.5)
            if not acquired:
                with stop_state_lock:
                    audit["safety_gates"]["marvin_state0_dispatched"] = False
                    audit["safety_gates"]["marvin_estop_error"] = "arm_lock_timeout_monitor_wedged"
                alerts.append(
                    "[CRITICAL HARDWARE SAFETY ALERT] Tianji MARVIN arm_lock timeout (monitor thread wedged) — "
                    "PRESS PHYSICAL E-STOP IMMEDIATELY!"
                )
                return False
            if estop or not hasattr(arm, "stop_idle"):
                res_ok = arm.trigger_estop(reason)
            else:
                res_ok = arm.stop_idle()
            if isinstance(res_ok, bool):
                arm_ok = res_ok
            elif hasattr(arm, "last_stop_wire_ok"):
                arm_ok = bool(arm.last_stop_wire_ok)
            else:
                arm_ok = True
            with stop_state_lock:
                audit["safety_gates"]["marvin_state0_dispatched"] = arm_ok
                if not arm_ok:
                    err_txt = str(getattr(arm, "last_stop_error", "") or "marvin_state0_wire_failed")
                    audit["safety_gates"]["marvin_estop_error"] = err_txt
                    alerts.append(
                        f"[CRITICAL HARDWARE SAFETY ALERT] Tianji MARVIN state=0 stop FAILED ({err_txt}) — "
                        "PRESS PHYSICAL E-STOP IMMEDIATELY!"
                    )
            return arm_ok
        except Exception as exc:
            with stop_state_lock:
                audit["safety_gates"]["marvin_state0_dispatched"] = False
                audit["safety_gates"]["marvin_estop_error"] = f"{type(exc).__name__}: {exc}"
            alerts.append(
                f"[CRITICAL HARDWARE SAFETY ALERT] Tianji MARVIN stop threw {type(exc).__name__}: {exc} — "
                "PRESS PHYSICAL E-STOP IMMEDIATELY!"
            )
            return False
        finally:
            if acquired:
                arm_lock.release()

    def _emergency_stop_all(reason: str) -> None:
        alerts: list[str] = []
        with _mask_interrupt_signals():
            with stop_state_lock:
                if not estop_state["dispatched"]:
                    estop_state["dispatched"] = True
                    estop_state["reason"] = str(reason)
                eff_reason = estop_state["reason"]
                audit["safety_gates"]["estop_triggered"] = True
                audit["safety_gates"]["estop_reason"] = eff_reason
            try:
                ctrl.trigger_estop(eff_reason)
            except Exception:
                pass
            # P0-07: Execute BOTH hand stop and arm stop in strictly isolated blocks BEFORE any stderr printing!
            try:
                _dispatch_hand_stop(eff_reason, alerts)
            except Exception as exc:
                alerts.append(f"[CRITICAL HARDWARE SAFETY ALERT] Hand stop wrapper error: {exc}")
            try:
                _dispatch_arm_stop(eff_reason, estop=True, alerts=alerts)
            except Exception as exc:
                alerts.append(f"[CRITICAL HARDWARE SAFETY ALERT] Arm stop wrapper error: {exc}")
            for msg in alerts:
                _safe_stderr_alert(msg)

    def _clean_shutdown_all() -> None:
        with stop_state_lock:
            if estop_state["dispatched"]:
                return
        alerts: list[str] = []
        with _mask_interrupt_signals():
            hand_ok = False
            arm_ok = False
            try:
                hand_ok = _dispatch_hand_stop("normal_session_shutdown", alerts)
            except Exception as exc:
                alerts.append(f"[CRITICAL HARDWARE SAFETY ALERT] Clean hand stop error: {exc}")
            try:
                arm_ok = _dispatch_arm_stop("normal_session_shutdown", estop=False, alerts=alerts)
            except Exception as exc:
                alerts.append(f"[CRITICAL HARDWARE SAFETY ALERT] Clean arm stop error: {exc}")
            with stop_state_lock:
                audit["safety_gates"]["clean_shutdown_dispatched"] = bool(hand_ok and arm_ok)
            if not (hand_ok and arm_ok):
                alerts.append(
                    "[CRITICAL HARDWARE SAFETY ALERT] Clean shutdown incomplete — VERIFY PHYSICAL E-STOP!"
                )
            for msg in alerts:
                _safe_stderr_alert(msg)

    abnormal_exit = False
    installed_sigs = _install_interrupt_guards(sig_record)
    try:
        # 1. Tier 1/2/3 fail-closed unlock gate & early pre-placement flag check (BEFORE any motion!)
        tier_info = validate_ph2_tier_gates(
            hand_side=ctrl.hand_side,
            obs_modality=ctrl.obs_modality,
            confirm_hardware=confirm_hardware,
            ack_right_hand_linkage=ack_right_hand_linkage,
            confirm_right_arm_unverified=confirm_right_arm_unverified,
            enable_tactile_live_calibration=enable_tactile_live_calibration,
        )
        if (not align_only) and (not confirm_screwdriver_preplaced):
            raise PH2LiveSafetyAbortError(
                "MANUAL PRE-PLACEMENT GATE BLOCKED: Live PH2 driving strictly requires explicit "
                "--confirm-screwdriver-preplaced before energizing motors or moving the arm."
            )
        audit["safety_gates"]["tier_gate_passed"] = True
        audit["safety_gates"]["tier_details"] = tier_info

        # 2. Mandatory FUN 0x01 firmware version & exact chirality handshake check
        fw_info = verify_hand_transport_handshake(hand_transport, expected_hand_side=ctrl.hand_side)
        audit["firmware_handshake"] = fw_info
        audit["safety_gates"]["handshake_verified"] = True

        # P0-R3 & P0-02: Configure per-frame FUN 0x02 global + per-joint current watchdog (with retroactive handshake audit!)
        if hasattr(hand_transport, "set_current_watchdog_limits"):
            try:
                hand_transport.set_current_watchdog_limits(
                    global_max_a=profile.max_motor_current_a,
                    per_joint_max_a_20=profile.per_joint_current_limit_a_20 if profile.enabled else None,
                )
            except A3TransportError as exc:
                if "overcurrent" in str(exc).lower():
                    raise PH2LiveSafetyAbortError(f"OVER-CURRENT WATCHDOG: {exc}") from exc
                raise

        # 3. Dynamic tool-length flange floor check (>= 0.350 m) & calibrated tabletop vs target separation
        nom_pos: list[float] | None = None
        nom_quat: list[float] | None = None
        board_ref_xyz: tuple[float, float, float] | None = None
        board_ref_rpy: tuple[float, float, float] | None = None
        eff_target_xyz: tuple[float, float, float] | None = None
        floor_z: float = PH2_MIN_BOARD_FLANGE_Z_M
        if arm is not None:
            floor_z = assert_ph2_arm_workspace_bounds(arm)
            audit["safety_gates"]["min_board_flange_z_m"] = floor_z
            # P2-R2 & P2-01: Independently enforce shared PH2 +/-15.0 deg finite orientation cap BEFORE adapter check
            orient_arr = validate_ph2_orient_rpy_deg(orient_rpy_deg)
            if hasattr(arm, "_validate_orient_rpy_deg"):
                arm._validate_orient_rpy_deg(orient_arr)
            nom_pos, nom_quat = resolve_ph2_nominal_palm_pose(
                ctrl.cfg,
                hand_side=ctrl.hand_side,
                bundle_dir=ctrl.bundle_dir,
                fixed_scene_meta=fixed_scene_meta,
            )
            def_xyz, def_rpy = default_ph2_fixture_pose_in_arm_base(ctrl.hand_side)
            if calibration_3pt_arm_m is not None:
                p00, p30, p04 = calibration_3pt_arm_m
                cal_xyz, cal_rpy, _ = calibrate_board_from_3_points(p00, p30, p04, hand_side=ctrl.hand_side)
                board_ref_xyz = (float(cal_xyz[0]), float(cal_xyz[1]), float(cal_xyz[2]))
                board_ref_rpy = (float(cal_rpy[0]), float(cal_rpy[1]), float(cal_rpy[2]))
                arm.board_origin_xyz_m = np.asarray(board_ref_xyz, dtype=np.float64).copy()
                arm.board_rpy_deg = np.asarray(board_ref_rpy, dtype=np.float64).copy()
                if hasattr(arm, "_validate_board_orientation"):
                    arm._validate_board_orientation()
                eff_target_xyz = (
                    board_ref_xyz
                    if target_screw_xyz_m is None
                    else tuple(float(v) for v in np.asarray(target_screw_xyz_m, dtype=np.float64).reshape(3))
                )
                cal_source = "3_point_board_calibration"
            else:
                # P0-2: NEVER overwrite physical tabletop reference (`arm.board_origin_xyz_m`) with `target_screw_xyz_m`!
                cur_arm_b_xyz = getattr(arm, "board_origin_xyz_m", def_xyz)
                cur_arm_b_rpy = getattr(arm, "board_rpy_deg", def_rpy)
                board_ref_xyz = (
                    tuple(float(v) for v in np.asarray(cur_arm_b_xyz, dtype=np.float64).reshape(3))
                    if board_origin_xyz_m is None
                    else tuple(float(v) for v in np.asarray(board_origin_xyz_m, dtype=np.float64).reshape(3))
                )
                board_ref_rpy = (
                    tuple(float(v) for v in np.asarray(cur_arm_b_rpy, dtype=np.float64).reshape(3))
                    if board_rpy_deg is None
                    else tuple(float(v) for v in np.asarray(board_rpy_deg, dtype=np.float64).reshape(3))
                )
                arm.board_origin_xyz_m = np.asarray(board_ref_xyz, dtype=np.float64).copy()
                arm.board_rpy_deg = np.asarray(board_ref_rpy, dtype=np.float64).copy()
                if hasattr(arm, "_validate_board_orientation"):
                    arm._validate_board_orientation()
                eff_target_xyz = (
                    board_ref_xyz
                    if target_screw_xyz_m is None
                    else tuple(float(v) for v in np.asarray(target_screw_xyz_m, dtype=np.float64).reshape(3))
                )
                cal_source = (
                    "explicit_board_pose"
                    if (board_origin_xyz_m is not None or board_rpy_deg is not None)
                    else "column_side_mount_default"
                )
            audit["calibration_summary"] = {
                "source": cal_source,
                "board_origin_xyz_m": [round(v, 6) for v in board_ref_xyz],
                "board_rpy_deg": [round(v, 4) for v in board_ref_rpy],
                "target_screw_xyz_m": [round(v, 6) for v in eff_target_xyz],
                "min_board_flange_z_m": floor_z,
                "mount_provenance": dict(MOUNT_CALIBRATION_PROVENANCE[ctrl.hand_side]),
            }
        else:
            audit["calibration_summary"] = {
                "source": "fixed_bench_no_arm",
                "arm_backend": "none",
            }

        # 4. Initial RX drain + encoder-verified open hand BEFORE any arm motion or tactile zeroing
        q_init_deg, curr_init_a, _, _ = drain_and_verify_fresh_hand_telemetry(
            hand_transport,
            max_motor_current_a=profile.max_motor_current_a,
        )
        profile.check_motor_currents(curr_init_a)
        ctrl.reset_sdk2_deg(q_init_deg)
        q_open_deg = ctrl.safe_release_target_sdk2_deg()
        def _open_hand_checked(*args: Any, **kwargs: Any) -> np.ndarray:
            try:
                return open_hand_and_verify(*args, **kwargs)
            except A3TransportError as exc:
                if "overcurrent" in str(exc).lower():
                    raise PH2LiveSafetyAbortError(f"OVER-CURRENT WATCHDOG: {exc}") from exc
                raise

        _open_hand_checked(
            hand_transport,
            q_open_deg,
            dt=ctrl.dt,
            tol_deg=open_verify_tol_deg,
            timeout_s=open_verify_timeout_s,
            sleep_fn=sleep_fn,
            current_check_fn=profile.check_motor_currents,
        )

        # 5. Tier 3 live FUN 0x04 tactile probe + zeroTouch() baseline calibration (in open free air)
        tactile_stale_cap = require_strict_float(getattr(hand_transport, "max_telem_stale_s", 0.5), "max_telem_stale_s")
        if tactile_stale_cap <= 0.0:
            raise PH2LiveSafetyAbortError(f"Invalid max_telem_stale_s={tactile_stale_cap!r}")
        if ctrl.obs_modality == MODALITY_WITH_TACTILE:
            audit["tactile_calibration"] = verify_and_zero_tactile_channel(
                hand_transport,
                ctrl.tactile_cfg,
                window_s=tactile_zero_window_s,
                max_touch_stale_s=tactile_stale_cap,
            )

        # 6. Optional Tianji MARVIN arm alignment (+ bounded RPY nudge) & SOP 3.6 post-move RX drain
        if arm is not None:
            assert nom_pos is not None and nom_quat is not None
            assert board_ref_xyz is not None and board_ref_rpy is not None and eff_target_xyz is not None
            T_palm = compute_board_hole_palm_se3(
                board_origin_xyz_m=eff_target_xyz,
                board_rpy_deg=board_ref_rpy,
                hole_xy_m=(0.0, 0.0),
                z_lift_m=0.0,
                nominal_palm_in_knob_xyz_m=nom_pos,
                nominal_palm_quat_wxyz=nom_quat,
                orient_rpy_deg=orient_rpy_deg,
            )
            T_base_board_ref = pose_xyz_rpy_to_se3(board_ref_xyz, np.deg2rad(board_ref_rpy))
            T_flange = palm_pose_to_flange_pose(T_palm, ctrl.hand_side, hand_model=A3_HAND_MODEL_V12)
            arm.workspace_bounds.check_flange_xyz(T_flange[:3, 3])
            arm.workspace_bounds.check_flange_in_board_frame(T_flange, T_base_board_ref)
            # P0-R2: ALWAYS enforce physical world tabletop >= 0.350 m floor (even after 3-point calibration!)
            arm.workspace_bounds.check_flange_in_world_tabletop(T_flange, ctrl.hand_side)
            # P0-03: Refuse arm alignment if ANY sticky hand fault/over-current/rollback was latched (e.g. during zeroTouch)!
            _assert_hand_fault_free("pre_align")

            audit["arm_aligned"] = arm.align_palm_pose(T_palm, hand_verified_open=True, lock_after=True)
            _, curr_post_align, _, drain_align = drain_and_verify_fresh_hand_telemetry(
                hand_transport,
                max_motor_current_a=profile.max_motor_current_a,
            )
            profile.check_motor_currents(curr_post_align)
            audit["post_align_telem_drain"] = drain_align

            if nudge_rpy_deg is not None and any(abs(float(v)) > 1e-6 for v in nudge_rpy_deg):
                _open_hand_checked(
                    hand_transport,
                    q_open_deg,
                    dt=ctrl.dt,
                    ramp_s=0.10,
                    tol_deg=open_verify_tol_deg,
                    timeout_s=open_verify_timeout_s,
                    sleep_fn=sleep_fn,
                    current_check_fn=profile.check_motor_currents,
                )
                _assert_hand_fault_free("pre_nudge")
                audit["arm_nudged"] = arm.nudge_palm_rpy_deg(nudge_rpy_deg, hand_verified_open=True)
                _, curr_post_nudge, _, drain_nudge = drain_and_verify_fresh_hand_telemetry(
                    hand_transport,
                    max_motor_current_a=profile.max_motor_current_a,
                )
                profile.check_motor_currents(curr_post_nudge)
                audit["post_align_telem_drain"] = drain_nudge

            if align_only:
                if retract_on_align_only and retract_lift > 0.0:
                    _assert_hand_fault_free("pre_align_only_retract")
                    arm_st_align = arm.read_state()
                    if int(arm_st_align["state"]) != 1:
                        raise PH2LiveSafetyAbortError(
                            f"ARM STATE ABORT before align-only retract: expected state=1, got {arm_st_align['state']}"
                        )
                    audit["arm_retracted"] = arm.retract_safe(lift_z_m=retract_lift, hand_verified_open=True)
                audit["arm_locked"] = bool(arm.is_locked())
                return audit

            arm.lock_for_tightening()
            arm_st_lock = arm.read_state()
            if int(arm_st_lock["state"]) != 1:
                raise PH2LiveSafetyAbortError(
                    f"ARM STATE ABORT at wrist lock: expected MARVIN position mode state=1, got state={arm_st_lock['state']}"
                )
            q_arm_locked_deg = np.asarray(arm_st_lock["q_deg"], dtype=np.float64).reshape(7)

        # 7. Mandatory manual PH2 screwdriver pre-placement confirmation gate (with immediate E-stop arm watchdog per P0-05!)
        audit["manual_preplacement_gate"] = confirm_manual_screwdriver_preplacement(
            confirm_screwdriver_preplaced=confirm_screwdriver_preplaced,
            context={
                "hand_side": ctrl.hand_side,
                "obs_modality": ctrl.obs_modality,
                "readiness_tier": audit["readiness_tier"],
                "arm_backend": arm_backend,
                "calibration_summary": audit["calibration_summary"],
            },
            preplace_confirm_hook=preplace_confirm_hook,
            operator_id=preplace_operator_id,
            confirmation_mode=preplace_confirmation_mode,
            input_fn=input_fn,
            arm_monitor_fn=(lambda: _verify_arm_locked_health("preplacement_wait")) if arm is not None else None,
            on_monitor_abort_fn=(
                lambda exc: _emergency_stop_all(f"preplacement_monitor_abort:{type(exc).__name__}: {exc}")
            )
            if arm is not None
            else None,
        )

        # SOP 3.6: Drain again after operator pre-placement pause so tick 0 uses strictly fresh telemetry
        q_meas_deg, curr_pre_a, _, drain_pre = drain_and_verify_fresh_hand_telemetry(
            hand_transport,
            max_motor_current_a=profile.max_motor_current_a,
        )
        profile.check_motor_currents(curr_pre_a)
        _verify_arm_locked_health("post_preplace_drain")
        audit["post_preplace_telem_drain"] = drain_pre
        ctrl.reset_sdk2_deg(q_meas_deg)
        q_compliant_cmd_rad = sdk2_deg_to_rad(q_meas_deg)
        prev_sent_deg = rad_to_sdk2_deg(q_compliant_cmd_rad, strict=True).astype(np.float64)

        # 8. 50 Hz Closed-Loop PH2 Driving Loop
        n_steps = max(1, int(round(dur_s / ctrl.dt)))
        is_tactile = ctrl.obs_modality == MODALITY_WITH_TACTILE
        metrics = audit["runtime_metrics"]
        next_tick = time.monotonic()
        has_fwd_counter = hasattr(hand_transport, "_telem_forward_count")
        has_rx_counter = hasattr(hand_transport, "_telem_rx_count")
        cnt_before_last_send: int | None = None
        tick_before_last_send: int | None = None

        def _read_hand_state() -> tuple[np.ndarray, np.ndarray, list[TouchSlotReading]]:
            try:
                return hand_transport.read_joint_state_sdk2_deg()
            except A3TransportError as exc:
                if "overcurrent" in str(exc).lower():
                    raise PH2LiveSafetyAbortError(f"OVER-CURRENT WATCHDOG: {exc}") from exc
                raise

        for step_idx in range(n_steps):
            _verify_arm_locked_health("driving_loop")

            # P0-08 & P0-04: On the FINAL tick, drain RX to 0 bytes + 0 residual decoder bytes BEFORE reading q_meas
            # and computing compliant command shaping, so the transmitted final target is strictly shaped against the
            # LATEST drained encoder state (never violating deflection cap!) and pre-queued chunks cannot spoof tail feedback.
            if step_idx == n_steps - 1 and hasattr(hand_transport, "drain_rx_until_empty"):
                d_tail = hand_transport.drain_rx_until_empty(max_rounds=2048, max_bytes=8 * 1024 * 1024)
                _assert_hand_fault_free("pre_tail_drain")
                if not bool(d_tail.get("drained_empty", False)) or int(d_tail.get("residual_rx_bytes", 0)) != 0:
                    raise PH2LiveSafetyAbortError(
                        f"TAIL WATCHDOG: RX buffer could not be emptied before final driving command "
                        f"(drained_empty={d_tail.get('drained_empty')}, residual_rx_bytes={d_tail.get('residual_rx_bytes')})."
                    )
            else:
                hand_transport.poll(timeout_s=0.005)
            q_meas_deg, curr_a, slots = _read_hand_state()
            if is_tactile and hasattr(hand_transport, "last_touch_monotonic"):
                t_mono = getattr(hand_transport, "last_touch_monotonic", None)
                if t_mono is None or (time.monotonic() - float(t_mono)) > tactile_stale_cap:
                    raise PH2LiveSafetyAbortError(
                        f"TIER 3 TACTILE WATCHDOG: FUN 0x04 tactile telemetry stale (limit {tactile_stale_cap:.3f} s)."
                    )
            peak_curr = profile.check_motor_currents(curr_a)
            metrics["max_motor_current_a"] = round(max(float(metrics["max_motor_current_a"]), peak_curr), 4)

            q_policy_deg, tel = ctrl.step_sdk2_deg(
                q_meas_deg,
                None,
                touch_slots=slots if is_tactile else None,
                apply_slew_clamp=True,
            )
            if tel.get("drop_detected"):
                metrics["drop_detected"] = True
                raise PH2LiveSafetyAbortError("PH2 DROP DETECTED: immediate in-place E-stop latched.")
            if tel.get("stall_detected"):
                # P0-4: Fail-closed in-place E-stop on stall — NEVER blindly retract a potentially jammed screwdriver!
                metrics["stall_detected"] = True
                raise PH2LiveSafetyAbortError(
                    "PH2 STALL DETECTED: fail-closed in-place E-stop (refusing blind arm retract while bit may be jammed)."
                )
            if tel.get("estop_active") or tel.get("safety_halt_latched"):
                raise PH2LiveSafetyAbortError(
                    f"PH2 CONTROLLER SAFETY HALT: {tel.get('safety_halt_reason', 'unknown')}"
                )

            q_meas_rad = sdk2_deg_to_rad(q_meas_deg)
            q_des_rad = sdk2_deg_to_rad(q_policy_deg)
            qd_meas_rad_s = np.asarray(ctrl._qd_filt, dtype=np.float64).reshape(20)
            q_compliant_cmd_rad, q_eff_rad = profile.shape_command_rad(
                q_compliant_cmd_rad,
                q_des_rad,
                q_meas_rad,
                qd_meas_rad_s,
                ctrl.urdf_lo20,
                ctrl.urdf_hi20,
                ctrl.dt,
                prev_eff_20=sdk2_deg_to_rad(prev_sent_deg),
            )
            if float(np.max(np.abs(q_eff_rad - q_compliant_cmd_rad))) > 1e-4:
                metrics["admittance_clamped_ticks"] = int(metrics["admittance_clamped_ticks"]) + 1
            defl_rad = float(np.max(np.abs(q_eff_rad - q_meas_rad)))
            metrics["max_deflection_rad"] = round(max(float(metrics["max_deflection_rad"]), defl_rad), 5)

            q_send_deg = rad_to_sdk2_deg(q_eff_rad, strict=True)
            step_deg = float(np.max(np.abs(q_send_deg.astype(np.float64) - prev_sent_deg)))
            metrics["max_cmd_step_deg"] = round(max(float(metrics["max_cmd_step_deg"]), step_deg), 4)
            prev_sent_deg = q_send_deg.astype(np.float64).copy()

            if step_idx == n_steps - 1:
                _assert_hand_fault_free("pre_tail_send")
                if has_fwd_counter:
                    cnt_before_last_send = int(getattr(hand_transport, "_telem_forward_count", 0))
                elif has_rx_counter:
                    cnt_before_last_send = int(getattr(hand_transport, "_telem_rx_count", 0))
                tick_before_last_send = getattr(hand_transport, "_last_telem_tick_ms", None)

            hand_transport.send_joint_angles_deg(q_send_deg)
            metrics["ticks"] = int(metrics["ticks"]) + 1

            next_tick += ctrl.dt
            rem = next_tick - time.monotonic()
            if rem > 0.0:
                sleep_fn(rem)
            elif rem < -ctrl.dt:
                next_tick = time.monotonic()

        # 9. Post-loop tail-tick fresh post-command telemetry & arm lock health verification BEFORE release/retract (P0-04 & P0-R5)
        if cnt_before_last_send is not None:
            tail_deadline = time.monotonic() + min(0.20, tactile_stale_cap)
            got_post_tail = False
            while True:
                rem_t = tail_deadline - time.monotonic()
                hand_transport.poll(timeout_s=min(0.01, max(0.0, rem_t)))
                _assert_hand_fault_free("post_tail_wait")
                cur_cnt = (
                    int(getattr(hand_transport, "_telem_forward_count", 0))
                    if has_fwd_counter
                    else int(getattr(hand_transport, "_telem_rx_count", 0))
                )
                cur_tick = getattr(hand_transport, "_last_telem_tick_ms", None)
                tick_advanced = tick_before_last_send is None or cur_tick != tick_before_last_send
                if cur_cnt > cnt_before_last_send and tick_advanced:
                    got_post_tail = True
                    break
                if time.monotonic() >= tail_deadline:
                    break
            if not got_post_tail:
                raise PH2LiveSafetyAbortError(
                    "TAIL WATCHDOG: zero fresh post-command FUN 0x02 frames received after final driving command; "
                    "refusing cached encoder release and arm retract."
                )
        else:
            hand_transport.poll(timeout_s=0.01)

        _, curr_tail_a, _ = _read_hand_state()
        tail_peak = profile.check_motor_currents(curr_tail_a)
        metrics["max_motor_current_a"] = round(max(float(metrics["max_motor_current_a"]), tail_peak), 4)
        _verify_arm_locked_health("post_loop_tail")

        # Smooth encoder-verified open release with per-tick over-current, post-cmd freshness & arm lock watchdog
        _open_hand_checked(
            hand_transport,
            ctrl.safe_release_target_sdk2_deg(),
            dt=ctrl.dt,
            tol_deg=open_verify_tol_deg,
            timeout_s=open_verify_timeout_s,
            sleep_fn=sleep_fn,
            current_check_fn=profile.check_motor_currents,
            arm_health_fn=(lambda: _verify_arm_locked_health("open_release")) if arm is not None else None,
        )
        if arm is not None and retract_lift > 0.0:
            _assert_hand_fault_free("pre_retract")
            _verify_arm_locked_health("pre_retract")
            audit["arm_retracted"] = arm.retract_safe(lift_z_m=retract_lift, hand_verified_open=True)
        return audit
    except BaseException as exc:
        abnormal_exit = True
        sig_note = f"signal:{sig_record['signal']}:" if sig_record.get("signal") else ""
        _emergency_stop_all(f"{sig_note}{type(exc).__name__}: {exc}")
        raise
    finally:
        # P1-1: Perform hardware clean shutdown BEFORE restoring original signal handlers
        if not abnormal_exit:
            _clean_shutdown_all()
        for sig, prev in installed_sigs:
            signal.signal(sig, prev)
        audit["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if audit_log_path is not None:
            out_p = Path(audit_log_path)
            try:
                # P2-R4: Persist exact audit_log_persisted=True & audit_log_path INSIDE the JSON file on disk
                payload_to_write = {
                    **audit,
                    "audit_log_path": str(out_p),
                    "audit_log_persisted": True,
                    "audit_log_write_error": None,
                }
                _atomic_write_json_file(out_p, payload_to_write)
                audit["audit_log_path"] = str(out_p)
                audit["audit_log_persisted"] = True
                audit["audit_log_write_error"] = None
            except Exception as exc:
                audit["audit_log_persisted"] = False
                audit["audit_log_write_error"] = f"{type(exc).__name__}: {exc}"
                _safe_stderr_alert(
                    f"[WARNING] Failed to persist PH2 audit log to {audit_log_path}: {type(exc).__name__}: {exc}"
                )


def _parse_vec3_cli(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise argparse.ArgumentTypeError(f"Expected 3 finite comma-separated floats, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone SDK 2.0.0 real-robot PH2 screwdriver deployer.")
    p.add_argument("--hand-side", choices=list(VALID_HAND_SIDES), required=True)
    p.add_argument("--obs-modality", choices=list(VALID_MODALITIES), required=True)
    p.add_argument("--bundle-dir", "--bundle", dest="bundle_dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="Run offline synthetic 50 Hz SDK 2.0.0 dry-run.")
    p.add_argument("--dry-run-steps", type=int, default=150)
    p.add_argument("--preflight", action="store_true", help="Run pure-CPU hardware & transform preflight audit.")
    p.add_argument("--live", action="store_true", help="Run live 50 Hz hardware PH2 closed-loop control.")

    # Hand transport (USB CDC or TCP 5001)
    p.add_argument("--hand-transport", choices=("none", "usb", "tcp"), default="none")
    p.add_argument("--hand-usb", type=str, default=None, help="A3.2 hand USB CDC port (e.g. /dev/ttyACM0 or auto).")
    p.add_argument("--hand-tcp-host", type=str, default=None, help="A3.2 hand Ethernet TCP host.")
    p.add_argument("--hand-tcp-port", type=int, default=A3_DEFAULT_TCP_PORT)
    p.add_argument("--hand-hardware-config", type=Path, default=None, help="Optional a32_hardware.json overlay.")
    p.add_argument("--allow-unconfirmed-overlay", action="store_true")
    p.add_argument("--max-telem-stale-s", type=float, default=0.5)
    p.add_argument("--max-motor-current-a", type=float, default=DEFAULT_PH2_MAX_MOTOR_CURRENT_A)

    # Dual arm backends (none or tianji)
    p.add_argument("--arm-backend", choices=("none", "tianji"), default="none")
    p.add_argument("--arm-ip", type=str, default=None, help="Tianji MARVIN controller IPv4 address.")
    p.add_argument("--tianji-sdk-root", type=Path, default=None, help="Local AGIMani/a3.2-tianji-arm-hand-control checkout.")
    p.add_argument("--fixed-scene-meta", type=Path, default=None, help="Optional PH2 scene_meta.json supplying nominal palm pose.")
    p.add_argument("--board-origin-xyz", type=_parse_vec3_cli, default=None, help="Calibrated physical tabletop/fixture origin x,y,z (m) in MARVIN arm local base.")
    p.add_argument("--target-screw-xyz", type=_parse_vec3_cli, default=None, help="Target screw pose x,y,z (m) in MARVIN arm local base (checked against calibrated tabletop floor).")
    p.add_argument("--board-rpy-deg", type=_parse_vec3_cli, default=None, help="Fixture/board R,P,Y (deg) in MARVIN arm local base.")
    p.add_argument("--calib-pt-c00", type=_parse_vec3_cli, default=None, help="3-point board calibration corner (0,0) in arm base (m).")
    p.add_argument("--calib-pt-c30", type=_parse_vec3_cli, default=None, help="3-point board calibration corner (3,0) in arm base (m).")
    p.add_argument("--calib-pt-c04", type=_parse_vec3_cli, default=None, help="3-point board calibration corner (0,4) in arm base (m).")
    p.add_argument("--orient-rpy-deg", type=_parse_vec3_cli, default=(0.0, 0.0, 0.0), help="Local palm orientation tweak R,P,Y (deg).")
    p.add_argument("--nudge-rpy-deg", type=_parse_vec3_cli, default=None, help="Bounded incremental palm orientation nudge R,P,Y (deg).")
    p.add_argument("--align-only", action="store_true", help="Align Tianji wrist to PH2 pose and hold/retract without driving.")
    p.add_argument("--retract-on-align-only", action="store_true", help="Safely retract along +Z_board after --align-only check.")
    p.add_argument("--min-board-flange-z-m", type=float, default=PH2_MIN_BOARD_FLANGE_Z_M, help="Dynamic PH2 flange floor (>= 0.350 m enforced).")
    p.add_argument("--arm-vel-ratio", type=int, default=15)
    p.add_argument("--arm-acc-ratio", type=int, default=15)
    p.add_argument("--retract-z-m", type=float, default=DEFAULT_PH2_RETRACT_Z_M)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--startup-ramp-s", type=float, default=0.40)

    # Safety, Tier 1/2/3 & manual pre-placement gates
    p.add_argument("--confirm-hardware", action="store_true", help="Mandatory safety gate before energizing real hardware.")
    p.add_argument("--confirm-screwdriver-preplaced", action="store_true", help="Confirm PH2 screwdriver is manually seated in hand & M4 slot.")
    p.add_argument("--non-interactive-confirm", action="store_true", help="Audited non-TTY pre-placement confirmation (requires --preplace-operator-id).")
    p.add_argument("--preplace-operator-id", type=str, default="", help="Operator identifier recorded in audit log.")
    p.add_argument("--ack-right-hand-linkage", action="store_true", help="Tier 2 gate 1: acknowledge SDK 2.0.0 right-hand linkage caveat.")
    p.add_argument("--confirm-right-arm-unverified", action="store_true", help="Tier 2 gate 2: acknowledge unverified Tianji Arm B control.")
    p.add_argument("--enable-tactile-live-calibration", action="store_true", help="Tier 3 gate: enable live FUN 0x04 probe + zeroTouch() calibration.")
    p.add_argument("--tactile-zero-window-s", type=float, default=3.0)
    p.add_argument("--require-tactile-calibrated", action="store_true")
    p.add_argument(
        "--allow-uncalibrated-tactile",
        action="store_true",
        help="Bench opt-in to run uncalibrated with_tactile bundles in live mode (default: fail closed)",
    )
    p.add_argument("--audit-log", type=Path, default=None, help="Output path for live run JSON audit log.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)

    # P1-04: Parse & validate 3-point calibration BEFORE --preflight so preflight & live enforce identical board/world floors!
    calib_pts = (args.calib_pt_c00, args.calib_pt_c30, args.calib_pt_c04)
    if any(pt is not None for pt in calib_pts) and not all(pt is not None for pt in calib_pts):
        raise SystemExit("BLOCKED: 3-point board calibration requires ALL three of --calib-pt-c00, --calib-pt-c30, --calib-pt-c04.")
    calibration_3pt = (args.calib_pt_c00, args.calib_pt_c30, args.calib_pt_c04) if all(pt is not None for pt in calib_pts) else None
    pre_cal_xyz = None
    pre_cal_rpy = None
    if calibration_3pt is not None:
        cal_xyz_arr, cal_rpy_arr, _ = calibrate_board_from_3_points(
            calibration_3pt[0], calibration_3pt[1], calibration_3pt[2], hand_side=args.hand_side
        )
        pre_cal_xyz = tuple(float(v) for v in cal_xyz_arr)
        pre_cal_rpy = tuple(float(v) for v in cal_rpy_arr)

    if args.preflight:
        from a32_knob_sim2real.preflight_real_deploy import run_preflight_checks

        rep = run_preflight_checks(
            args.bundle_dir,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            task="ph2_screwdriver",
            tianji_sdk_root=args.tianji_sdk_root,
            hand_hardware_config=args.hand_hardware_config,
            board_origin_xyz_m=pre_cal_xyz if pre_cal_xyz is not None else args.board_origin_xyz,
            target_screw_xyz_m=args.target_screw_xyz,
            board_rpy_deg=pre_cal_rpy if pre_cal_rpy is not None else args.board_rpy_deg,
            orient_rpy_deg=args.orient_rpy_deg,
            fixed_scene_meta=args.fixed_scene_meta,
            run_dry_run=bool(args.dry_run),
        )
        print(json.dumps(rep, indent=2))
        if not rep["preflight_passed"]:
            raise SystemExit(1)
        return

    if args.dry_run:
        res = run_dry_run(
            args.bundle_dir,
            hand_side=args.hand_side,
            obs_modality=args.obs_modality,
            steps=args.dry_run_steps,
            ack_right_hand_linkage=args.ack_right_hand_linkage,
        )
        print(json.dumps(res, indent=2))
        return

    if not args.live and not args.align_only:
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
            f"Pass --live --confirm-hardware --hand-transport usb|tcp (plus --confirm-screwdriver-preplaced) "
            f"or --align-only --arm-backend tianji --confirm-hardware, or --dry-run / --preflight."
        )

    # Live / Align-Only Fail-Closed CLI Gates
    validate_ph2_tier_gates(
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        confirm_hardware=args.confirm_hardware,
        ack_right_hand_linkage=args.ack_right_hand_linkage,
        confirm_right_arm_unverified=args.confirm_right_arm_unverified,
        enable_tactile_live_calibration=args.enable_tactile_live_calibration,
    )
    if args.align_only and args.arm_backend != "tianji":
        raise SystemExit("BLOCKED: --align-only strictly requires --arm-backend tianji.")
    if args.live and (not args.align_only):
        if not args.confirm_screwdriver_preplaced:
            raise SystemExit(
                "BLOCKED: Live PH2 driving strictly requires --confirm-screwdriver-preplaced "
                "(manual screwdriver pre-placement confirmation gate)."
            )
        if args.non_interactive_confirm and not str(args.preplace_operator_id).strip():
            raise SystemExit(
                "BLOCKED: --non-interactive-confirm requires non-empty --preplace-operator-id."
            )
    if args.hand_transport == "none":
        raise SystemExit("BLOCKED: Live PH2 execution requires --hand-transport usb or --hand-transport tcp.")

    profile = map_compliant_guard_to_a32_sdk2(
        DEFAULT_PH2_COMPLIANT_GUARD,
        max_motor_current_a=args.max_motor_current_a,
    )
    ctrl = PH2RealHardwareController(
        args.bundle_dir,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        slew_rate_rad_s=profile.slew_rad_s,
        startup_ramp_s=args.startup_ramp_s,
        max_episode_s=max(args.seconds + 2.0, 12.0),
        require_right_linkage_ack=True,
        ack_right_hand_linkage=args.ack_right_hand_linkage,
        dry_run=False,
        allow_uncalibrated_tactile=args.allow_uncalibrated_tactile,
        require_tactile_calibrated=args.require_tactile_calibrated,
        ref_playback_scale=profile.ref_playback_scale,
        residual_scale=profile.residual_scale,
    )
    if profile.enabled:
        ctrl.seat_blend_ramp_steps = int(profile.blend_steps)

    hand_bridge = A3HandTransportBridge(
        hand_side=ctrl.hand_side,
        usb_port=args.hand_usb if args.hand_transport == "usb" else None,
        tcp_host=args.hand_tcp_host if args.hand_transport == "tcp" else None,
        tcp_port=args.hand_tcp_port,
        max_telem_stale_s=args.max_telem_stale_s,
        hardware_config_path=args.hand_hardware_config,
        allow_unconfirmed_overlay=args.allow_unconfirmed_overlay,
        allow_unset_hand_side=False,
        acknowledge_right_hand_linkage=args.ack_right_hand_linkage,
    )
    # P0-02: Install per-joint + global current watchdog limits BEFORE hand_bridge.connect()!
    hand_bridge.set_current_watchdog_limits(
        global_max_a=profile.max_motor_current_a,
        per_joint_max_a_20=profile.per_joint_current_limit_a_20 if profile.enabled else None,
    )

    arm_adapter = None
    if args.arm_backend == "tianji":
        bounds = build_ph2_workspace_bounds(min_board_flange_z_m=args.min_board_flange_z_m)
        nom_pos, nom_quat = resolve_ph2_nominal_palm_pose(
            ctrl.cfg,
            hand_side=ctrl.hand_side,
            bundle_dir=ctrl.bundle_dir,
            fixed_scene_meta=args.fixed_scene_meta,
        )
        def_xyz, def_rpy = default_ph2_fixture_pose_in_arm_base(ctrl.hand_side)
        # P0-2: Physical tabletop origin comes from 3-point calibration or --board-origin-xyz (or side-mount default), NEVER --target-screw-xyz!
        init_board_xyz = pre_cal_xyz if pre_cal_xyz is not None else (def_xyz if args.board_origin_xyz is None else args.board_origin_xyz)
        init_board_rpy = pre_cal_rpy if pre_cal_rpy is not None else (def_rpy if args.board_rpy_deg is None else args.board_rpy_deg)
        arm_adapter = TianjiMarvinArmAdapter(
            ip=args.arm_ip,
            hand_side=ctrl.hand_side,
            hand_model=A3_HAND_MODEL_V12,
            sdk_root=args.tianji_sdk_root,
            board_origin_xyz_m=init_board_xyz,
            board_rpy_deg=init_board_rpy,
            nominal_palm_in_knob_xyz_m=nom_pos,
            nominal_palm_quat_wxyz=nom_quat,
            orient_rpy_deg=args.orient_rpy_deg,
            vel_ratio=args.arm_vel_ratio,
            acc_ratio=args.arm_acc_ratio,
            workspace_bounds=bounds,
            confirm_hardware=args.confirm_hardware,
            confirm_right_arm_unverified=args.confirm_right_arm_unverified,
        )

    audit_path = args.audit_log
    if audit_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        audit_path = Path(tempfile.gettempdir()) / f"a32_ph2_live_audit_{ctrl.hand_side}_{ctrl.obs_modality}_{stamp}.json"

    preplace_mode = "non_interactive_audit" if args.non_interactive_confirm else "interactive_tty"

    # P1-1: Install early SIGTERM -> KeyboardInterrupt guard BEFORE energizing hardware or entering position mode
    cli_sig_record: dict[str, Any] = {"signal": None}
    cli_sigs = _install_interrupt_guards(cli_sig_record)
    try:
        with hand_bridge:
            # P0-02: Verify zero sticky faults from handshake BEFORE energizing hand motors or entering arm position mode!
            hand_bridge.check_sticky_telem_fault()
            if arm_adapter is not None:
                with arm_adapter:
                    try:
                        hand_bridge.check_sticky_telem_fault()
                        hand_bridge.enable_all_self_motors()
                        hand_bridge.check_sticky_telem_fault()
                        arm_adapter.enter_position_mode()
                        hand_bridge.poll(timeout_s=0.02)
                        hand_bridge.check_sticky_telem_fault()
                        res = run_ph2_live_session(
                            ctrl,
                            hand_transport=hand_bridge,
                            arm=arm_adapter,
                            arm_backend="tianji",
                            confirm_hardware=args.confirm_hardware,
                            ack_right_hand_linkage=args.ack_right_hand_linkage,
                            confirm_right_arm_unverified=args.confirm_right_arm_unverified,
                            enable_tactile_live_calibration=args.enable_tactile_live_calibration,
                            confirm_screwdriver_preplaced=args.confirm_screwdriver_preplaced,
                            preplace_operator_id=args.preplace_operator_id,
                            preplace_confirmation_mode=preplace_mode,
                            fixed_scene_meta=args.fixed_scene_meta,
                            board_origin_xyz_m=args.board_origin_xyz,
                            target_screw_xyz_m=args.target_screw_xyz,
                            board_rpy_deg=args.board_rpy_deg,
                            calibration_3pt_arm_m=calibration_3pt,
                            orient_rpy_deg=args.orient_rpy_deg,
                            nudge_rpy_deg=args.nudge_rpy_deg,
                            align_only=args.align_only,
                            retract_on_align_only=args.retract_on_align_only,
                            seconds=args.seconds,
                            retract_z_m=args.retract_z_m,
                            compliant_profile=profile,
                            tactile_zero_window_s=args.tactile_zero_window_s,
                            audit_log_path=audit_path,
                        )
                    except BaseException as exc:
                        with _mask_interrupt_signals():
                            try:
                                hand_bridge.estop(f"cli_abort:{type(exc).__name__}:{exc}")
                            except Exception:
                                pass
                            try:
                                arm_adapter.trigger_estop(f"cli_abort:{type(exc).__name__}:{exc}")
                            except Exception:
                                pass
                        raise
            else:
                try:
                    hand_bridge.check_sticky_telem_fault()
                    hand_bridge.enable_all_self_motors()
                    res = run_ph2_live_session(
                        ctrl,
                        hand_transport=hand_bridge,
                        arm=None,
                        arm_backend="none",
                        confirm_hardware=args.confirm_hardware,
                        ack_right_hand_linkage=args.ack_right_hand_linkage,
                        confirm_right_arm_unverified=args.confirm_right_arm_unverified,
                        enable_tactile_live_calibration=args.enable_tactile_live_calibration,
                        confirm_screwdriver_preplaced=args.confirm_screwdriver_preplaced,
                        preplace_operator_id=args.preplace_operator_id,
                        preplace_confirmation_mode=preplace_mode,
                        seconds=args.seconds,
                        compliant_profile=profile,
                        tactile_zero_window_s=args.tactile_zero_window_s,
                        audit_log_path=audit_path,
                    )
                except BaseException as exc:
                    with _mask_interrupt_signals():
                        try:
                            hand_bridge.estop(f"cli_abort:{type(exc).__name__}:{exc}")
                        except Exception:
                            pass
                    raise
    finally:
        for sig, prev in cli_sigs:
            signal.signal(sig, prev)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
