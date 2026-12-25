"""Standalone Real-Hardware 50 Hz Deployment SDK & CLI for Demo 1 (PH2 Screwdriver Pickup -> In-Hand Reorient).

Zero heavy ML/sim dependencies at runtime: requires ONLY Python 3 + NumPy + `a32_knob_sim2real.sdk_v2`
(NO PyTorch, NO SB3, NO Newton, NO MuJoCo!).

Strict hardware contracts enforced:
  1. Official `A3.2_v1.2` + `A3 C++ Control SDK 2.0.0` (`v2.0.0-docs-r3`) ONLY — zero legacy `1204` or SDK `1.x`
     fallback; every 20D command passes `rad_to_sdk2_deg(q, strict=True)` (`0` whole-frame rotary rejections).
  2. Mandatory 2x2 policy matrix (`left`/`right` x `no_tactile`/`with_tactile`) with strict bundle modality guard:
       - Rejects mismatched `--obs-modality` vs bundle `deploy_config.json` / `actor_policy_weights.npz`.
       - Rejects running a `with_tactile` bundle with `--tactile-mode off`.
       - Verifies `export_manifest.json` `zero_priv_leakage_diff == 0.0` and `validate_dual_hand_bundle` integrity.
  3. SDK 2.0.0 skin tactile hook (`kTouchSlotNum = 6`: 5 fingers + palm/slot 6; `kFunTouchData 0x04` /
     `kFunTouchAck 0x05` / `kFunTouchCmd 0x30`; `Force 0x21` / `Combined 0x22`; `touch()` / `telemetrySnapshot()` /
     `sendTouch()` / `zeroTouch()` host-side 3s max-baseline subtraction). Explicitly NOT `setTouchIqFeed`
     (FUN `0x12` / CAN `0x212`, which is motor touch-key IQ feedforward, not fingertip skin tactile). Never crashes
     when physical skin hardware is absent; `NaN -> 0.0` + `valid_mask = 0` sanitization is enforced on every tick.
  4. Stage 1 bounded arm-wrist lift handoff contract (`wrist_z in [-0.020, 0.300] m`, `wrist_pitch in [-0.200, 0.800] rad`,
     pure horizontal pitch axis `|axis_z| < 1e-9`, strictly ZERO `wrist_yaw` — hard abort if `|wrist_yaw| > 1e-4 rad` —
     and permanent Stage 2 wrist freeze).
  5. Hardware safety gates: E-stop latch, sustained tracking-error abort, sustained over-torque / over-force abort,
     non-finite sensor watchdog, smooth C^1 cosine startup & safe-release ramps, and right-hand linear linkage
     hardware-config guard (`--ack-right-hand-linkage` required before energizing live right-hand hardware).

Dry-run self-test example:
    python3 -m a32_screwdriver_reorient.deploy_real_reorient \
        --hand-side left \
        --bundle-dir /path/to/bundle \
        --obs-modality no_tactile \
        --tactile-mode off \
        --dry-run --seconds 10.0
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_INTERFACE_RELEASE,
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


ACT_DIM: int = 20
PROPRIO_OBS_DIM: int = 148
SDK2_TOUCH_SLOT_NUM: int = 6
SDK2_TOUCH_SLOT_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little", "palm")
SDK2_TOUCH_FUN_DATA: int = 0x04
SDK2_TOUCH_FUN_ACK: int = 0x05
SDK2_TOUCH_FUN_CMD: int = 0x30
SDK2_TOUCH_MODE_FORCE: int = 0x21
SDK2_TOUCH_MODE_COMBINED: int = 0x22
TACTILE_OBS_DIM: int = 4 * SDK2_TOUCH_SLOT_NUM  # 24D

OBS_MODALITY_NO_TACTILE: str = "no_tactile"
OBS_MODALITY_WITH_TACTILE: str = "with_tactile"
VALID_OBS_MODALITIES: tuple[str, ...] = (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE)
VALID_TACTILE_MODES: tuple[str, ...] = ("off", "monitor")

RESIDUAL_MAX_RAD: float = 0.45
RESIDUAL_ALPHA: float = 0.65
RESIDUAL_GAIN: float = 0.1575
STAGE1_MIN_CAPTURE_DWELL_STEPS: int = 15
STAGE1_MAX_CAPTURE_DWELL_STEPS: int = 35
STAGE1_GRIP_TRACKING_ERR_RAD: float = 0.035
CONTROL_DT: float = 0.02


class HardwareContractError(ValueError):
    """Raised when a bundle or live configuration violates the strict A3.2_v1.2 + SDK 2.0.0 contract."""


class ModalityMismatchError(ValueError):
    """Raised when requested `--obs-modality` / `--tactile-mode` mismatches the loaded policy bundle."""


class SafetyAbortError(RuntimeError):
    """Raised on E-stop, wrist_yaw violation, non-finite sensor reading, or sustained tracking/torque fault."""


def _require_nonbool_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise HardwareContractError(f"Expected non-bool int for {name}, got {val!r} ({type(val).__name__})")
    return int(val)


def _require_finite_nonbool_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise HardwareContractError(f"Expected finite non-bool float for {name}, got {val!r} ({type(val).__name__})")
    f = float(val)
    if not math.isfinite(f):
        raise HardwareContractError(f"Expected finite float for {name}, got {val!r}")
    if strictly_positive and f <= 0.0:
        raise HardwareContractError(f"Expected positive float for {name}, got {f}")
    if min_val is not None and f < min_val:
        raise HardwareContractError(f"Expected {name} >= {min_val}, got {f}")
    return f


def _expected_policy_dim(obs_modality: str) -> int:
    if obs_modality == OBS_MODALITY_NO_TACTILE:
        return PROPRIO_OBS_DIM
    if obs_modality == OBS_MODALITY_WITH_TACTILE:
        return PROPRIO_OBS_DIM + TACTILE_OBS_DIM
    raise ModalityMismatchError(f"Unsupported obs_modality={obs_modality!r}; expected {VALID_OBS_MODALITIES}")


def sanitize_and_encode_tactile_24(
    normal_n: np.ndarray | None,
    shear_n: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    deadzone_n: float = 0.10,
) -> np.ndarray:
    """Pure-NumPy 6-slot SDK 2.0.0 skin tactile encoder with strict `NaN -> 0.0` + `valid_mask` (matches `env_reorient.py`)."""
    if normal_n is None:
        return np.zeros(TACTILE_OBS_DIM, dtype=np.float32)
    norm = np.asarray(normal_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
    shr = (
        np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        if shear_n is None
        else np.asarray(shear_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM).copy()
    )
    finite_mask = np.isfinite(norm) & np.isfinite(shr)
    if valid_mask is None:
        vmask = finite_mask.astype(np.float64)
    else:
        vm_in = np.asarray(valid_mask, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
        vmask = (finite_mask & np.isfinite(vm_in) & (vm_in > 0.5)).astype(np.float64)
    norm = np.where(vmask > 0.5, np.maximum(0.0, norm), 0.0)
    shr = np.where(vmask > 0.5, np.maximum(0.0, shr), 0.0)
    norm_dz = np.where(norm >= deadzone_n, norm, 0.0)
    shr_dz = np.where(norm >= deadzone_n, shr, 0.0)
    contact = ((vmask > 0.5) & (norm_dz > 0.0)).astype(np.float64)
    return np.concatenate(
        [np.clip(norm_dz / 5.0, 0.0, 3.0), np.clip(shr_dz / 3.0, 0.0, 3.0), contact, vmask]
    ).astype(np.float32)


def _normalize_q20(q20: np.ndarray, lo20: np.ndarray, hi20: np.ndarray) -> np.ndarray:
    span = np.maximum(hi20 - lo20, 1e-6)
    return np.clip(2.0 * (q20 - lo20) / span - 1.0, -1.5, 1.5)


def _blended_q_ref(stage1_q: np.ndarray, stage2_q: np.ndarray, lift_progress: float) -> np.ndarray:
    p = float(np.clip(lift_progress, 0.0, 1.0))
    alpha = 0.5 - 0.5 * math.cos(math.pi * p)
    return (1.0 - alpha) * stage1_q + alpha * stage2_q


class PureNumpyReorientActorDeploy:
    """Zero-PyTorch pure-NumPy deployment Actor (`148D` no_tactile or `172D` with_tactile -> `20D`)."""

    def __init__(self, weights_npz: Path | str):
        with np.load(weights_npz, allow_pickle=False) as z:
            required_keys = (
                "policy_obs_dim", "act_dim", "obs_mean", "obs_var", "obs_eps", "clip_obs",
                "w0", "b0", "ln0_w", "ln0_b", "ln0_eps",
                "w1", "b1", "ln1_w", "ln1_b", "ln1_eps",
                "w_out", "b_out",
            )
            missing = [k for k in required_keys if k not in z.files]
            if missing:
                raise HardwareContractError(f"Missing weight arrays in {weights_npz}: {missing}")

            self.policy_obs_dim = int(z["policy_obs_dim"])
            self.act_dim = int(z["act_dim"])
            if self.act_dim != ACT_DIM:
                raise HardwareContractError(f"Expected act_dim={ACT_DIM}, got {self.act_dim}")
            self.obs_modality = (
                str(z["obs_modality"].item())
                if "obs_modality" in z.files
                else (OBS_MODALITY_WITH_TACTILE if self.policy_obs_dim > PROPRIO_OBS_DIM else OBS_MODALITY_NO_TACTILE)
            )
            if self.obs_modality not in VALID_OBS_MODALITIES:
                raise ModalityMismatchError(f"Invalid obs_modality={self.obs_modality!r} in {weights_npz}")
            if self.policy_obs_dim != _expected_policy_dim(self.obs_modality):
                raise ModalityMismatchError(
                    f"Weights policy_obs_dim={self.policy_obs_dim} != expected {_expected_policy_dim(self.obs_modality)}"
                )

            self.obs_mean = z["obs_mean"].astype(np.float32)
            obs_var = z["obs_var"].astype(np.float32)
            obs_eps = float(z["obs_eps"])
            self.clip_obs = float(z["clip_obs"])
            self.w0, self.b0 = z["w0"].astype(np.float32), z["b0"].astype(np.float32)
            self.ln0_w, self.ln0_b, self.ln0_eps = z["ln0_w"].astype(np.float32), z["ln0_b"].astype(np.float32), float(z["ln0_eps"])
            self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
            self.ln1_w, self.ln1_b, self.ln1_eps = z["ln1_w"].astype(np.float32), z["ln1_b"].astype(np.float32), float(z["ln1_eps"])
            self.w_out, self.b_out = z["w_out"].astype(np.float32), z["b_out"].astype(np.float32)

            if not (math.isfinite(obs_eps) and math.isfinite(self.clip_obs) and self.clip_obs > 0.0):
                raise HardwareContractError(f"Invalid obs_eps={obs_eps} or clip_obs={self.clip_obs} in {weights_npz}")
            if not (math.isfinite(self.ln0_eps) and self.ln0_eps > 0.0 and math.isfinite(self.ln1_eps) and self.ln1_eps > 0.0):
                raise HardwareContractError(f"Invalid LayerNorm eps in {weights_npz}")

            h0 = int(self.w0.shape[0]) if self.w0.ndim == 2 else -1
            h1 = int(self.w1.shape[0]) if self.w1.ndim == 2 else -1
            expected_shapes = {
                "obs_mean": (self.policy_obs_dim,),
                "obs_var": (self.policy_obs_dim,),
                "w0": (h0, self.policy_obs_dim),
                "b0": (h0,),
                "ln0_w": (h0,),
                "ln0_b": (h0,),
                "w1": (h1, h0),
                "b1": (h1,),
                "ln1_w": (h1,),
                "ln1_b": (h1,),
                "w_out": (ACT_DIM, h1),
                "b_out": (ACT_DIM,),
            }
            arrays = {
                "obs_mean": self.obs_mean, "obs_var": obs_var,
                "w0": self.w0, "b0": self.b0, "ln0_w": self.ln0_w, "ln0_b": self.ln0_b,
                "w1": self.w1, "b1": self.b1, "ln1_w": self.ln1_w, "ln1_b": self.ln1_b,
                "w_out": self.w_out, "b_out": self.b_out,
            }
            if h0 <= 0 or h1 <= 0:
                raise HardwareContractError(f"Invalid hidden layer shapes w0={self.w0.shape}, w1={self.w1.shape}")
            for name, arr in arrays.items():
                if arr.shape != expected_shapes[name]:
                    raise HardwareContractError(f"Weight {name!r} shape {arr.shape} != expected {expected_shapes[name]}")
                if not np.isfinite(arr).all():
                    raise HardwareContractError(f"Non-finite values in weight array {name!r} of {weights_npz}")
            denom = obs_var.astype(np.float64) + obs_eps
            if not np.all(denom > 0.0):
                raise HardwareContractError(f"Non-positive obs_var + obs_eps in {weights_npz}")
            self.obs_inv_std = (1.0 / np.sqrt(denom)).astype(np.float32)

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
        mu = float(np.mean(x))
        var = float(np.mean((x - mu) ** 2))
        return ((x - mu) / math.sqrt(var + eps)) * w + b

    def __call__(self, actor_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(actor_obs, dtype=np.float32).reshape(self.policy_obs_dim)
        x = np.clip((x - self.obs_mean) * self.obs_inv_std, -self.clip_obs, self.clip_obs)
        h0 = np.tanh(self._layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b, self.ln0_eps))
        h1 = np.tanh(self._layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b, self.ln1_eps))
        return np.clip(self.w_out @ h1 + self.b_out, -1.0, 1.0)


@dataclass(frozen=True)
class Stage1WristHandoffContract:
    """Arm-wrist interface & safety contract for Stage 1 bounded lift -> Stage 2 fixed-wrist handoff."""

    include_stage1_wrist: bool = True
    wrist_z_bounds_m: tuple[float, float] = (-0.020, 0.300)
    wrist_pitch_bounds_rad: tuple[float, float] = (-0.200, 0.800)
    lift_z_target_m: float = 0.265
    pitch_target_rad: float = math.radians(36.0)
    max_z_rate_mps: float = 0.22
    max_pitch_rate_rps: float = 1.20
    max_abs_wrist_yaw_rad: float = 1e-4  # strictly zero wrist_yaw!
    max_stage2_wrist_drift_m: float = 0.005
    max_stage2_pitch_drift_rad: float = 0.03

    def validate_waypoint(
        self,
        *,
        wrist_z_m: float,
        wrist_pitch_rad: float,
        wrist_yaw_rad: float = 0.0,
        stage: int = 1,
        locked_stage2_wrist: tuple[float, float] | None = None,
    ) -> None:
        if not (math.isfinite(wrist_z_m) and math.isfinite(wrist_pitch_rad) and math.isfinite(wrist_yaw_rad)):
            raise SafetyAbortError("Non-finite arm-wrist state detected!")
        if abs(float(wrist_yaw_rad)) > self.max_abs_wrist_yaw_rad:
            raise SafetyAbortError(
                f"STAGE 1/2 CONTRACT VIOLATION: non-zero wrist_yaw={math.degrees(wrist_yaw_rad):.4f} deg "
                f"(strictly 0.0 deg required)."
            )
        if wrist_z_m < self.wrist_z_bounds_m[0] - 1e-4 or wrist_z_m > self.wrist_z_bounds_m[1] + 1e-4:
            raise SafetyAbortError(
                f"wrist_z={wrist_z_m:.4f} m outside safe Stage 1 bounds {self.wrist_z_bounds_m}"
            )
        if wrist_pitch_rad < self.wrist_pitch_bounds_rad[0] - 1e-4 or wrist_pitch_rad > self.wrist_pitch_bounds_rad[1] + 1e-4:
            raise SafetyAbortError(
                f"wrist_pitch={wrist_pitch_rad:.4f} rad outside safe Stage 1 bounds {self.wrist_pitch_bounds_rad}"
            )
        if stage == 2 and locked_stage2_wrist is not None:
            dz = abs(float(wrist_z_m) - float(locked_stage2_wrist[0]))
            dp = abs(float(wrist_pitch_rad) - float(locked_stage2_wrist[1]))
            if dz > self.max_stage2_wrist_drift_m or dp > self.max_stage2_pitch_drift_rad:
                raise SafetyAbortError(
                    f"STAGE 2 FROZEN-WRIST VIOLATION: drift dz={dz:.4f} m, dpitch={dp:.4f} rad"
                )


class SDK2TouchSlotHook:
    """Optional SDK 2.0.0 skin tactile reader/logger (`kTouchSlotNum = 6`: 5 fingers + palm/slot 6).

    Aligned strictly to `AGIMani/a3.2_cpp_sdk_v2` skin tactile protocol:
      - `kFunTouchData (0x04)`, `kFunTouchAck (0x05)`, `kFunTouchCmd (0x30)`
      - `Force 0x21` / `Combined 0x22`
      - `touch()` / `telemetrySnapshot()` / `sendTouch()` / `zeroTouch()` (host-side 3s max-baseline subtraction)
      - Explicitly NOT `setTouchIqFeed` (FUN `0x12` / CAN `0x212`), which is motor touch-key IQ feedforward.

    Gracefully returns `(available=False, normal=None, shear=None, valid_mask=zeros)` when hardware skin sensors
    are not installed or disconnected — NEVER crashes the 50 Hz hand control loop.
    """

    def __init__(self, *, mode: str = "off", reader_fn=None, zero_fn=None):
        if mode not in VALID_TACTILE_MODES:
            raise ValueError(f"Invalid tactile mode={mode!r}; expected one of {VALID_TACTILE_MODES}")
        self.mode = mode
        self._reader_fn = reader_fn
        self._zero_fn = zero_fn
        self.available = reader_fn is not None
        self.zeroed = False
        self.read_errors = 0
        self.last_telemetry: dict[str, Any] = {
            "tactile_mode": mode,
            "tactile_available": bool(self.available),
            "sdk2_slot_num": SDK2_TOUCH_SLOT_NUM,
            "sdk2_fun_touch_data": hex(SDK2_TOUCH_FUN_DATA),
            "sdk2_mode_force": hex(SDK2_TOUCH_MODE_FORCE),
            "sdk2_mode_combined": hex(SDK2_TOUCH_MODE_COMBINED),
        }

    def zero_touch(self) -> bool:
        """Invoke SDK 2.0.0 `zeroTouch()` (host-side 3s max-baseline subtraction) if hardware skin is connected."""
        if self.mode == "off" or self._zero_fn is None:
            return False
        try:
            self._zero_fn()
            self.zeroed = True
            return True
        except Exception:
            self.read_errors += 1
            return False

    def poll(self) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, dict[str, Any]]:
        """Read 6-slot skin tactile snapshot without ever crashing when tactile hardware is absent."""
        empty_valid = np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
        if self.mode == "off":
            return None, None, empty_valid, {
                "tactile_mode": "off",
                "tactile_available": False,
                "active_slots": 0,
                "peak_skin_force_n": 0.0,
            }
        if self._reader_fn is None:
            return None, None, empty_valid, {
                "tactile_mode": "monitor",
                "tactile_available": False,
                "active_slots": 0,
                "peak_skin_force_n": 0.0,
                "note": "No SDK 2.0.0 skin tactile device attached (A3.2_v1.2 default); NaN->0 / valid_mask=0.",
            }
        try:
            frame = self._reader_fn()
            if frame is None:
                return None, None, empty_valid, {
                    "tactile_mode": "monitor",
                    "tactile_available": False,
                    "active_slots": 0,
                    "peak_skin_force_n": 0.0,
                }
            norm = np.asarray(frame["normal_n"], dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
            shr = (
                np.zeros(SDK2_TOUCH_SLOT_NUM, dtype=np.float64)
                if frame.get("shear_n") is None
                else np.asarray(frame["shear_n"], dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
            )
            finite = np.isfinite(norm) & np.isfinite(shr)
            if frame.get("valid_mask") is not None:
                vm_in = np.asarray(frame["valid_mask"], dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
                vmask = (finite & np.isfinite(vm_in) & (vm_in > 0.5)).astype(np.float64)
            else:
                vmask = finite.astype(np.float64)
            safe_norm = np.where(vmask > 0.5, np.maximum(0.0, norm), 0.0)
            tel = {
                "tactile_mode": "monitor",
                "tactile_available": True,
                "active_slots": int(np.sum(vmask > 0.5)),
                "peak_skin_force_n": round(float(np.max(safe_norm)), 4),
            }
            self.last_telemetry = tel
            return norm, shr, vmask, tel
        except Exception as exc:
            self.read_errors += 1
            return None, None, empty_valid, {
                "tactile_mode": "monitor",
                "tactile_available": False,
                "active_slots": 0,
                "peak_skin_force_n": 0.0,
                "read_error": str(exc),
            }


def resolve_reorient_bundle_dir(
    bundle_dir: Path | str,
    *,
    hand_side: str,
    obs_modality: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve single-side, dual-hand (`dual_hand_manifest.json`), or 2x2 (`modality_2x2_manifest.json`) bundle."""
    if hand_side not in VALID_HAND_SIDES:
        raise HardwareContractError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    if obs_modality is not None and obs_modality not in VALID_OBS_MODALITIES:
        raise ModalityMismatchError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_OBS_MODALITIES}")

    root = Path(bundle_dir)
    if (root / "modality_2x2_manifest.json").is_file():
        m2x2 = json.loads((root / "modality_2x2_manifest.json").read_text())
        if m2x2.get("hand_model") != A3_HAND_MODEL_V12:
            raise HardwareContractError(
                f"2x2 manifest {root} declares unsupported hand_model={m2x2.get('hand_model')!r}; expected {A3_HAND_MODEL_V12!r}."
            )
        if m2x2.get("sdk_version") != A3_SDK_VERSION:
            raise HardwareContractError(
                f"2x2 manifest {root} declares unsupported sdk_version={m2x2.get('sdk_version')!r}; expected {A3_SDK_VERSION!r}."
            )
        mod = obs_modality or OBS_MODALITY_NO_TACTILE
        if mod not in m2x2.get("modalities", {}):
            raise ModalityMismatchError(f"2x2 manifest at {root} missing modality {mod!r}")
        dual_root = root / m2x2["modalities"][mod]["subdir"]
        dm = validate_dual_hand_bundle(dual_root, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = dm["sides"][hand_side]
        if entry["status"] != "ready":
            raise HardwareContractError(
                f"2x2 bundle {root} ({mod}/{hand_side}) status={entry['status']!r}: {entry.get('note', 'not trained')}"
            )
        side_dir = dual_root / entry["subdir"]
    elif (root / "dual_hand_manifest.json").is_file():
        dm = validate_dual_hand_bundle(root, require_both_ready=False, expected_screw_direction="cw_tighten")
        entry = dm["sides"][hand_side]
        if entry["status"] != "ready":
            raise HardwareContractError(
                f"Dual-hand bundle {root} side={hand_side!r} status={entry['status']!r}: {entry.get('note', 'not trained')}"
            )
        side_dir = root / entry["subdir"]
    else:
        side_dir = root

    cfg_path = side_dir / "deploy_config.json"
    npz_path = side_dir / "actor_policy_weights.npz"
    em_path = side_dir / "export_manifest.json"
    if not cfg_path.is_file() or not npz_path.is_file() or not em_path.is_file():
        raise FileNotFoundError(
            f"Incomplete Demo 1 deploy bundle at {side_dir} "
            f"(requires deploy_config.json, actor_policy_weights.npz, and export_manifest.json)"
        )

    cfg = json.loads(cfg_path.read_text())
    # Strict A3.2_v1.2 + SDK 2.0.0 contract (ZERO legacy 1204 or SDK 1.x fallback!)
    if cfg.get("hand_model") != A3_HAND_MODEL_V12:
        raise HardwareContractError(
            f"Legacy/unsupported hand_model={cfg.get('hand_model')!r}; Demo 1 strictly requires {A3_HAND_MODEL_V12!r}."
        )
    if cfg.get("sdk_version") != A3_SDK_VERSION:
        raise HardwareContractError(
            f"Unsupported sdk_version={cfg.get('sdk_version')!r}; Demo 1 strictly requires SDK {A3_SDK_VERSION!r} ({A3_SDK_INTERFACE_RELEASE})."
        )
    if cfg.get("hand_side") != hand_side:
        raise HardwareContractError(
            f"Hand side mismatch: bundle {side_dir} declares hand_side={cfg.get('hand_side')!r}, requested {hand_side!r}."
        )

    bundle_mod = cfg.get("obs_modality")
    if not isinstance(bundle_mod, str) or bundle_mod not in VALID_OBS_MODALITIES:
        raise ModalityMismatchError(f"Missing or invalid bundle obs_modality={bundle_mod!r} in {cfg_path}")
    if obs_modality is not None and bundle_mod != obs_modality:
        raise ModalityMismatchError(
            f"Strict modality guard: requested --obs-modality {obs_modality!r}, "
            f"but bundle {side_dir} was trained with obs_modality={bundle_mod!r}."
        )

    exp_pdim = _expected_policy_dim(bundle_mod)
    cfg_pdim = _require_nonbool_int(cfg.get("policy_obs_dim"), "deploy_config.policy_obs_dim")
    if cfg_pdim != exp_pdim:
        raise ModalityMismatchError(
            f"Bundle deploy_config.json policy_obs_dim={cfg_pdim} != expected {exp_pdim} for {bundle_mod!r}"
        )

    em = json.loads(em_path.read_text())
    leak = _require_finite_nonbool_float(em.get("zero_priv_leakage_diff"), "export_manifest.zero_priv_leakage_diff")
    if leak != 0.0:
        raise HardwareContractError(f"Refusing to deploy bundle with non-zero privilege leakage: {leak}")
    if "obs_modality" in em and em["obs_modality"] != bundle_mod:
        raise ModalityMismatchError(
            f"export_manifest.json obs_modality={em['obs_modality']!r} != deploy_config.json {bundle_mod!r}"
        )
    if "policy_obs_dim" in em:
        em_pdim = _require_nonbool_int(em["policy_obs_dim"], "export_manifest.policy_obs_dim")
        if em_pdim != exp_pdim:
            raise ModalityMismatchError(
                f"export_manifest.json policy_obs_dim={em_pdim} != expected {exp_pdim} for {bundle_mod!r}"
            )
    return side_dir, cfg


class Sim2RealReorientController:
    """Hardware-ready 50 Hz Demo 1 Controller (`A3.2_v1.2` + `SDK 2.0.0`, 2x2 modality & safety guards)."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        hand_side: str,
        obs_modality: str | None = None,
        tactile_mode: str = "off",
        tactile_hook: SDK2TouchSlotHook | None = None,
        dt: float = CONTROL_DT,
        slew_rate_rad_s: float = 4.5,
        startup_ramp_s: float = 1.0,
        episode_seconds: float = 12.0,
        max_tracking_err_rad: float = 0.35,
        rms_tracking_err_rad: float = 0.22,
        tracking_fault_hold_s: float = 0.40,
        over_torque_abort_nm: float = 0.48,
        over_force_abort_n: float = 12.0,
        sustained_force_abort_n: float = 6.0,
        force_fault_hold_s: float = 0.20,
        dry_run: bool = False,
        ack_right_hand_linkage: bool = False,
    ):
        if tactile_mode not in VALID_TACTILE_MODES:
            raise ValueError(f"Invalid tactile_mode={tactile_mode!r}; expected one of {VALID_TACTILE_MODES}")

        side_dir, cfg = resolve_reorient_bundle_dir(bundle_dir, hand_side=hand_side, obs_modality=obs_modality)
        self.bundle_dir = side_dir
        self.cfg = cfg
        self.hand_side = str(cfg["hand_side"])
        self.hand_model = str(cfg["hand_model"])
        self.sdk_version = str(cfg["sdk_version"])
        self.stage_mode = str(cfg.get("stage_mode", "full"))
        self.obs_modality = str(cfg.get("obs_modality", OBS_MODALITY_NO_TACTILE))
        self.tactile_mode = tactile_mode

        # Strict modality guard: a `with_tactile` bundle MUST NOT run with `--tactile-mode off`.
        if self.obs_modality == OBS_MODALITY_WITH_TACTILE and self.tactile_mode == "off":
            raise ModalityMismatchError(
                "Strict modality guard: loaded bundle uses obs_modality='with_tactile' (172D), "
                "which requires --tactile-mode monitor (SDK 2.0.0 skin tactile channel; NaN->0 safe fallback when absent)."
            )

        # Right-hand linear linkage hardware-config guard (blocks live right-hand energization without explicit ack).
        self.hardware_linkage_note = RIGHT_HAND_SDK2_LINKAGE_NOTE if self.hand_side == "right" else ""
        if self.hand_side == "right" and (not dry_run) and (not ack_right_hand_linkage):
            raise HardwareContractError(
                "RIGHT-HAND HARDWARE GUARD: refusing live right-hand execution without --ack-right-hand-linkage. "
                + RIGHT_HAND_SDK2_LINKAGE_NOTE
            )

        self.actor = PureNumpyReorientActorDeploy(side_dir / "actor_policy_weights.npz")
        if self.actor.obs_modality != self.obs_modality:
            raise ModalityMismatchError(
                f"Weights obs_modality={self.actor.obs_modality!r} != deploy_config.json {self.obs_modality!r}"
            )
        if self.actor.policy_obs_dim != _expected_policy_dim(self.obs_modality):
            raise ModalityMismatchError(
                f"Weights policy_obs_dim={self.actor.policy_obs_dim} != expected {_expected_policy_dim(self.obs_modality)}"
            )

        self.tactile_hook = tactile_hook if tactile_hook is not None else SDK2TouchSlotHook(mode=tactile_mode)
        ws = cfg.get("stage1_wrist_contract", {})
        b_lo = ws.get("bounds_lo", [-0.020, -0.200])
        b_hi = ws.get("bounds_hi", [0.300, 0.800])
        rates = ws.get("rates", [0.22, 1.20])
        self.wrist_contract = Stage1WristHandoffContract(
            include_stage1_wrist=bool(ws.get("include_stage1_wrist", self.stage_mode == "full")),
            wrist_z_bounds_m=(float(b_lo[0]), float(b_hi[0])),
            wrist_pitch_bounds_rad=(float(b_lo[1]), float(b_hi[1])),
            lift_z_target_m=float(ws.get("lift_z_target_m", 0.265)),
            pitch_target_rad=float(ws.get("pitch_target_rad", math.radians(36.0))),
            max_z_rate_mps=float(rates[0]),
            max_pitch_rate_rps=float(rates[1]),
        )

        self.open_q = np.asarray(cfg["open_clear_q_rad"], dtype=np.float64).reshape(20)
        self.stage1_q = np.asarray(cfg["stage1_q_rad"], dtype=np.float64).reshape(20)
        self.stage2_q = np.asarray(cfg["stage2_q_rad"], dtype=np.float64).reshape(20)
        self.urdf_lo20 = np.asarray(cfg["urdf_lower_20"], dtype=np.float64).reshape(20)
        self.urdf_hi20 = np.asarray(cfg["urdf_upper_20"], dtype=np.float64).reshape(20)
        self.sdk_lo20 = np.asarray(cfg["sdk2_lower_20"], dtype=np.float64).reshape(20)
        self.sdk_hi20 = np.asarray(cfg["sdk2_upper_20"], dtype=np.float64).reshape(20)

        self.dt = _require_finite_nonbool_float(dt, "dt", strictly_positive=True)
        self.slew_rate = _require_finite_nonbool_float(slew_rate_rad_s, "slew_rate_rad_s", strictly_positive=True)
        ramp_s = _require_finite_nonbool_float(startup_ramp_s, "startup_ramp_s", min_val=0.0)
        ep_s = _require_finite_nonbool_float(episode_seconds, "episode_seconds", strictly_positive=True)
        self.startup_ramp_steps = int(round(ramp_s / self.dt))
        self.max_policy_steps = max(1, int(round(ep_s / self.dt)))

        # Safety thresholds (strictly finite positive)
        self.max_tracking_err_rad = _require_finite_nonbool_float(max_tracking_err_rad, "max_tracking_err_rad", strictly_positive=True)
        self.rms_tracking_err_rad = _require_finite_nonbool_float(rms_tracking_err_rad, "rms_tracking_err_rad", strictly_positive=True)
        t_hold = _require_finite_nonbool_float(tracking_fault_hold_s, "tracking_fault_hold_s", strictly_positive=True)
        self.tracking_fault_steps_req = max(1, int(round(t_hold / self.dt)))
        self.over_torque_abort_nm = _require_finite_nonbool_float(over_torque_abort_nm, "over_torque_abort_nm", strictly_positive=True)
        self.over_force_abort_n = _require_finite_nonbool_float(over_force_abort_n, "over_force_abort_n", strictly_positive=True)
        self.sustained_force_abort_n = _require_finite_nonbool_float(sustained_force_abort_n, "sustained_force_abort_n", strictly_positive=True)
        f_hold = _require_finite_nonbool_float(force_fault_hold_s, "force_fault_hold_s", strictly_positive=True)
        self.force_fault_steps_req = max(1, int(round(f_hold / self.dt)))

        self.estop_latched = False
        self.abort_reason = ""
        self.reset(self.open_q)

    def _clamp20(self, q_rad: np.ndarray) -> np.ndarray:
        return clamp_rad_for_sdk2(q_rad, urdf_lo20=self.urdf_lo20, urdf_hi20=self.urdf_hi20)

    def trigger_estop(self, reason: str = "operator_estop") -> None:
        self.estop_latched = True
        self.abort_reason = str(reason)

    def reset(
        self,
        q20_current_rad: np.ndarray | None = None,
        *,
        wrist_state_2d: np.ndarray | None = None,
    ) -> None:
        q0 = self.open_q.copy() if q20_current_rad is None else np.asarray(q20_current_rad, dtype=np.float64).reshape(20).copy()
        if not np.isfinite(q0).all():
            raise SafetyAbortError("Non-finite initial joint angles passed to reset()")
        self.estop_latched = False
        self.abort_reason = ""
        self._q_init_hw = q0.copy()
        self._q_prev_meas = q0.copy()
        self._qd_filt = np.zeros(20, dtype=np.float64)
        self.q_cmd20 = self._clamp20(q0)
        self.q_hist: deque[np.ndarray] = deque([q0.copy(), q0.copy(), q0.copy()], maxlen=3)
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)

        self.stage = 1 if self.wrist_contract.include_stage1_wrist else 2
        self.stage1_phase = "approach" if self.stage == 1 else "stage2"
        self.capture_dwell_steps = 0
        if self.stage == 1:
            w0 = np.array([0.055, 0.0], dtype=np.float64) if wrist_state_2d is None else np.asarray(wrist_state_2d, dtype=np.float64).reshape(2)
            self.wrist_contract.validate_waypoint(wrist_z_m=float(w0[0]), wrist_pitch_rad=float(w0[1]), wrist_yaw_rad=0.0, stage=1)
            self.wrist_cmd2 = w0.copy()
            self.locked_stage2_wrist: tuple[float, float] | None = None
        else:
            if wrist_state_2d is not None:
                w0 = np.asarray(wrist_state_2d, dtype=np.float64).reshape(2)
                self.wrist_contract.validate_waypoint(wrist_z_m=float(w0[0]), wrist_pitch_rad=float(w0[1]), wrist_yaw_rad=0.0, stage=2)
                self.wrist_cmd2 = w0.copy()
            else:
                self.wrist_cmd2 = np.array([self.wrist_contract.lift_z_target_m, self.wrist_contract.pitch_target_rad], dtype=np.float64)
            self.locked_stage2_wrist = (float(self.wrist_cmd2[0]), float(self.wrist_cmd2[1]))

        self.step_idx = 0
        self.policy_step_idx = 0
        self._tracking_fault_count = 0
        self._force_fault_count = 0

    def reset_sdk2_deg(
        self,
        q20_current_deg: np.ndarray | None = None,
        *,
        wrist_state_2d: np.ndarray | None = None,
    ) -> None:
        self.reset(
            None if q20_current_deg is None else sdk2_deg_to_rad(q20_current_deg),
            wrist_state_2d=wrist_state_2d,
        )

    def _lift_progress(self, wz: float) -> float:
        if not self.wrist_contract.include_stage1_wrist or self.stage == 2:
            return 1.0
        if self.stage1_phase != "lift":
            return 0.0
        return float(np.clip(wz / max(self.wrist_contract.lift_z_target_m, 1e-6), 0.0, 1.0))

    def _update_stage1_wrist(self, wrist_meas2: np.ndarray, q_meas20: np.ndarray) -> np.ndarray:
        if not self.wrist_contract.include_stage1_wrist or self.stage == 2:
            return self.wrist_cmd2.copy()

        wz, wp = float(wrist_meas2[0]), float(wrist_meas2[1])
        target = self.wrist_cmd2.copy()
        if self.stage1_phase == "approach":
            target = np.array([0.0, 0.0], dtype=np.float64)
            if wz <= 0.008:
                self.stage1_phase = "capture"
        elif self.stage1_phase == "capture":
            target = np.array([0.0, 0.0], dtype=np.float64)
            self.capture_dwell_steps += 1
            grip_err = float(np.linalg.norm(self.q_cmd20[:16] - q_meas20[:16]))
            if (
                self.capture_dwell_steps >= STAGE1_MIN_CAPTURE_DWELL_STEPS
                and grip_err >= STAGE1_GRIP_TRACKING_ERR_RAD
            ) or self.capture_dwell_steps >= STAGE1_MAX_CAPTURE_DWELL_STEPS:
                self.stage1_phase = "lift"
        elif self.stage1_phase == "lift":
            target = np.array([self.wrist_contract.lift_z_target_m, self.wrist_contract.pitch_target_rad], dtype=np.float64)
            if wz >= self.wrist_contract.lift_z_target_m - 0.005 and wp >= self.wrist_contract.pitch_target_rad - 0.03:
                self.stage = 2
                self.stage1_phase = "stage2"
                self.locked_stage2_wrist = (wz, wp)
                self.wrist_cmd2 = np.array([wz, wp], dtype=np.float64)
                return self.wrist_cmd2.copy()

        max_step = np.array([self.wrist_contract.max_z_rate_mps * self.dt, self.wrist_contract.max_pitch_rate_rps * self.dt])
        self.wrist_cmd2 = self.wrist_cmd2 + np.clip(target - self.wrist_cmd2, -max_step, max_step)
        self.wrist_cmd2[0] = float(np.clip(self.wrist_cmd2[0], *self.wrist_contract.wrist_z_bounds_m))
        self.wrist_cmd2[1] = float(np.clip(self.wrist_cmd2[1], *self.wrist_contract.wrist_pitch_bounds_rad))
        return self.wrist_cmd2.copy()

    def _check_safety_gates(
        self,
        q_meas: np.ndarray,
        joint_torque_nm: np.ndarray | None,
        touch_norm_n: np.ndarray | None,
        touch_valid: np.ndarray,
    ) -> None:
        if self.estop_latched:
            raise SafetyAbortError(f"E-STOP LATCHED: {self.abort_reason}")

        # 1. Sustained tracking-error abort (explicit NaN-safe check)
        err_vec = np.abs(self.q_cmd20 - q_meas)
        if not np.isfinite(err_vec).all():
            self.trigger_estop("non_finite_tracking_error")
            raise SafetyAbortError(self.abort_reason)
        max_err = float(np.max(err_vec))
        rms_err = float(np.sqrt(np.mean(err_vec ** 2)))
        if (not math.isfinite(max_err)) or (not math.isfinite(rms_err)):
            self.trigger_estop("non_finite_tracking_error")
            raise SafetyAbortError(self.abort_reason)
        if max_err > self.max_tracking_err_rad or rms_err > self.rms_tracking_err_rad:
            self._tracking_fault_count += 1
        else:
            self._tracking_fault_count = max(0, self._tracking_fault_count - 1)
        if self._tracking_fault_count >= self.tracking_fault_steps_req:
            self.trigger_estop(
                f"sustained_tracking_error (max={max_err:.3f} rad, rms={rms_err:.3f} rad for {self._tracking_fault_count} steps)"
            )
            raise SafetyAbortError(self.abort_reason)

        # 2. Over-torque abort (immediate on non-finite or hard peak > over_torque_abort_nm)
        if joint_torque_nm is not None:
            tau = np.asarray(joint_torque_nm, dtype=np.float64).reshape(20)
            if not np.isfinite(tau).all():
                self.trigger_estop("non_finite_joint_torque")
                raise SafetyAbortError(self.abort_reason)
            peak_tau = float(np.max(np.abs(tau)))
            if (not math.isfinite(peak_tau)) or peak_tau > self.over_torque_abort_nm:
                self.trigger_estop(f"over_torque_abort (peak={peak_tau:.3f} Nm > {self.over_torque_abort_nm:.3f} Nm)")
                raise SafetyAbortError(self.abort_reason)

        # 3. Skin tactile force safety gate (NaN-safe: non-finite value on any valid slot triggers E-stop!)
        tv = np.asarray(touch_valid, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
        if not np.isfinite(tv).all():
            self.trigger_estop("non_finite_tactile_valid_mask")
            raise SafetyAbortError(self.abort_reason)
        if touch_norm_n is not None and np.any(tv > 0.5):
            tn = np.asarray(touch_norm_n, dtype=np.float64).reshape(SDK2_TOUCH_SLOT_NUM)
            if np.any((tv > 0.5) & (~np.isfinite(tn))):
                self.trigger_estop("non_finite_valid_tactile_force")
                raise SafetyAbortError(self.abort_reason)
            safe_f = np.where(tv > 0.5, np.maximum(0.0, np.where(np.isfinite(tn), tn, 0.0)), 0.0)
            peak_f = float(np.max(safe_f))
            if (not math.isfinite(peak_f)) or peak_f > self.over_force_abort_n:
                self.trigger_estop(f"over_force_abort (peak_skin_force={peak_f:.2f} N > {self.over_force_abort_n:.2f} N)")
                raise SafetyAbortError(self.abort_reason)
            if peak_f > self.sustained_force_abort_n:
                self._force_fault_count += 1
            else:
                self._force_fault_count = max(0, self._force_fault_count - 1)
            if self._force_fault_count >= self.force_fault_steps_req:
                self.trigger_estop(
                    f"sustained_over_force (peak_skin_force={peak_f:.2f} N > {self.sustained_force_abort_n:.2f} N)"
                )
                raise SafetyAbortError(self.abort_reason)

    def step(
        self,
        q20_meas_rad: np.ndarray,
        qd20_meas_rad_s: np.ndarray | None = None,
        *,
        wrist_meas_2d: np.ndarray | None = None,
        wrist_yaw_rad: float = 0.0,
        joint_torque_nm: np.ndarray | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Run one 50 Hz hardware control tick. Returns `(q20_cmd_rad, wrist_cmd_2d, telemetry)`."""
        q_meas = np.asarray(q20_meas_rad, dtype=np.float64).reshape(20)
        if not np.isfinite(q_meas).all():
            self.trigger_estop("non_finite_joint_angles")
            raise SafetyAbortError(self.abort_reason)

        if qd20_meas_rad_s is None:
            qd_raw = (q_meas - self._q_prev_meas) / self.dt
            self._qd_filt = 0.55 * qd_raw + 0.45 * self._qd_filt
            qd_meas = self._qd_filt
        else:
            qd_meas = np.asarray(qd20_meas_rad_s, dtype=np.float64).reshape(20)
            if not np.isfinite(qd_meas).all():
                self.trigger_estop("non_finite_joint_velocities")
                raise SafetyAbortError(self.abort_reason)
        self._q_prev_meas = q_meas.copy()

        w_meas = self.wrist_cmd2.copy() if wrist_meas_2d is None else np.asarray(wrist_meas_2d, dtype=np.float64).reshape(2)
        try:
            self.wrist_contract.validate_waypoint(
                wrist_z_m=float(w_meas[0]),
                wrist_pitch_rad=float(w_meas[1]),
                wrist_yaw_rad=float(wrist_yaw_rad),
                stage=self.stage,
                locked_stage2_wrist=self.locked_stage2_wrist,
            )
        except SafetyAbortError as exc:
            self.trigger_estop(str(exc))
            raise

        # Poll optional SDK 2.0.0 skin tactile hook (graceful no-crash when absent).
        t_norm, t_shear, t_valid, t_tel = self.tactile_hook.poll()
        self._check_safety_gates(q_meas, joint_torque_nm, t_norm, t_valid)

        # Startup ramp from arbitrary hardware pose -> safe wide open_clear_q
        if self.step_idx < self.startup_ramp_steps:
            alpha = 0.5 - 0.5 * math.cos(math.pi * (self.step_idx + 1) / self.startup_ramp_steps)
            q_des = self._clamp20((1.0 - alpha) * self._q_init_hw + alpha * self.open_q)
            if apply_slew_clamp:
                dq_max = self.slew_rate * self.dt
                q_out = self._clamp20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
            else:
                q_out = q_des
            _ = rad_to_sdk2_deg(q_out, strict=True)
            self.q_cmd20 = q_out.copy()
            self.step_idx += 1
            if self.step_idx == self.startup_ramp_steps:
                self.q_hist = deque([q_meas.copy(), q_meas.copy(), q_meas.copy()], maxlen=3)
            return q_out.copy(), self.wrist_cmd2.copy(), {
                "mode": "startup_ramp",
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "sdk_version": self.sdk_version,
                "stage": self.stage,
                "stage1_phase": self.stage1_phase,
                "step": self.step_idx,
                "tactile": t_tel,
            }

        # Update Stage 1 bounded arm-wrist lift schedule (pure proprioception!)
        w_cmd = self._update_stage1_wrist(w_meas, q_meas)
        lift_prog = self._lift_progress(float(w_meas[0]))

        self.q_hist.append(q_meas.copy())
        q_prev2 = self.q_hist[0]

        q_n = _normalize_q20(q_meas, self.sdk_lo20, self.sdk_hi20)
        qd_n = np.clip(qd_meas / 6.0, -5.0, 5.0)
        q_err = np.clip((self.q_cmd20 - q_meas) / 0.5, -5.0, 5.0)
        q_cmd_n = _normalize_q20(self.q_cmd20, self.sdk_lo20, self.sdk_hi20)
        q_delta = np.clip((q_meas - q_prev2) / 0.3, -5.0, 5.0)
        scalars = np.array(
            [
                1.0 if self.stage == 1 else 0.0,
                1.0 if self.stage == 2 else 0.0,
                float(w_meas[0]) / 0.28,
                float(w_meas[1]) / 0.80,
                float(w_cmd[0]) / 0.28,
                float(w_cmd[1]) / 0.80,
                float(np.clip(lift_prog, 0.0, 1.0)),
                float(np.clip(self.policy_step_idx / max(float(self.max_policy_steps), 1.0), 0.0, 1.0)),
            ],
            dtype=np.float64,
        )
        prop148 = np.clip(
            np.concatenate([q_n, qd_n, q_err, q_cmd_n, self.prev_act20, self.prev_prev_act20, q_delta, scalars]),
            -20.0,
            20.0,
        ).astype(np.float32)

        if self.obs_modality == OBS_MODALITY_WITH_TACTILE:
            tac24 = sanitize_and_encode_tactile_24(t_norm, t_shear, t_valid)
            actor_in = np.concatenate([prop148, tac24])
        else:
            actor_in = prop148

        act20 = self.actor(actor_in).astype(np.float64)
        q_ref = _blended_q_ref(self.stage1_q, self.stage2_q, lift_prog)
        self.res20 = np.clip(RESIDUAL_ALPHA * self.res20 + RESIDUAL_GAIN * act20, -RESIDUAL_MAX_RAD, RESIDUAL_MAX_RAD)
        q_des = self._clamp20(q_ref + self.res20)

        if apply_slew_clamp:
            dq_max = self.slew_rate * self.dt
            q_out = self._clamp20(self.q_cmd20 + np.clip(q_des - self.q_cmd20, -dq_max, dq_max))
        else:
            q_out = q_des

        # Verify strict SDK 2.0.0 float32 rotary safety on every command!
        _ = rad_to_sdk2_deg(q_out, strict=True)

        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act20.copy()
        self.q_cmd20 = q_out.copy()
        self.step_idx += 1
        self.policy_step_idx += 1

        return q_out.copy(), w_cmd.copy(), {
            "mode": "reorient",
            "hand_side": self.hand_side,
            "obs_modality": self.obs_modality,
            "sdk_version": self.sdk_version,
            "stage": self.stage,
            "stage1_phase": self.stage1_phase,
            "lift_progress": round(lift_prog, 4),
            "step": self.step_idx,
            "policy_step": self.policy_step_idx,
            "err_rms_rad": round(float(np.sqrt(np.mean((self.q_cmd20 - q_meas) ** 2))), 4),
            "tactile": t_tel,
        }

    def step_sdk2_deg(
        self,
        q20_meas_deg: np.ndarray,
        qd20_meas_deg_s: np.ndarray | None = None,
        *,
        wrist_meas_2d: np.ndarray | None = None,
        wrist_yaw_rad: float = 0.0,
        joint_torque_nm: np.ndarray | None = None,
        apply_slew_clamp: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Run one 50 Hz tick in native SDK 2.0.0 degree units (`A3HandApi::setJointAnglesDeg` ready)."""
        q_rad = sdk2_deg_to_rad(q20_meas_deg)
        qd_rad = None if qd20_meas_deg_s is None else sdk2_deg_to_rad(qd20_meas_deg_s)
        q_cmd_rad, w_cmd, tel = self.step(
            q_rad,
            qd_rad,
            wrist_meas_2d=wrist_meas_2d,
            wrist_yaw_rad=wrist_yaw_rad,
            joint_torque_nm=joint_torque_nm,
            apply_slew_clamp=apply_slew_clamp,
        )
        return rad_to_sdk2_deg(q_cmd_rad, strict=True), w_cmd, tel

    def safe_release_ramp_sdk2_deg(
        self,
        q20_current_deg: np.ndarray,
        *,
        duration_s: float = 1.0,
    ) -> list[np.ndarray]:
        """Generate a smooth, slew-limited, SDK-2.0.0-strict cosine release trajectory back to `open_clear_q`."""
        dur = _require_finite_nonbool_float(duration_s, "duration_s", strictly_positive=True)
        q_cur = self._clamp20(sdk2_deg_to_rad(q20_current_deg))
        q_open = self._clamp20(self.open_q)
        n_steps = max(1, int(round(max(self.dt, dur) / self.dt)))
        dq_max = self.slew_rate * self.dt
        traj: list[np.ndarray] = []
        q_prev = q_cur.copy()
        for k in range(1, n_steps + 1):
            alpha = 0.5 - 0.5 * math.cos(math.pi * k / n_steps)
            q_des = self._clamp20((1.0 - alpha) * q_cur + alpha * q_open)
            q_step = self._clamp20(q_prev + np.clip(q_des - q_prev, -dq_max, dq_max))
            traj.append(rad_to_sdk2_deg(q_step, strict=True))
            q_prev = q_step
        return traj


class DryRunHardwareStub:
    """Offline 50 Hz hand + bounded 2-DoF arm-wrist emulator for pre-flight dry-run verification."""

    def __init__(self, initial_q20_deg: np.ndarray, initial_wrist_2d: np.ndarray):
        self.q_deg = np.asarray(initial_q20_deg, dtype=np.float64).copy()
        self.qd_deg_s = np.zeros(20, dtype=np.float64)
        self.wrist_2d = np.asarray(initial_wrist_2d, dtype=np.float64).copy()

    def read_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.q_deg.copy(), self.qd_deg_s.copy(), self.wrist_2d.copy()

    def send_command(self, q_cmd_deg: np.ndarray, w_cmd_2d: np.ndarray) -> None:
        q_next = 0.72 * self.q_deg + 0.28 * np.asarray(q_cmd_deg, dtype=np.float64)
        self.qd_deg_s = (q_next - self.q_deg) / CONTROL_DT
        self.q_deg = q_next
        self.wrist_2d = 0.70 * self.wrist_2d + 0.30 * np.asarray(w_cmd_2d, dtype=np.float64)


def run_deploy(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Demo 1 deployment loop (dry-run benchmark or live hardware interface)."""
    seconds = _require_finite_nonbool_float(args.seconds, "seconds", min_val=CONTROL_DT)
    slew_rate = _require_finite_nonbool_float(args.slew_rate, "slew_rate", strictly_positive=True)
    startup_ramp_s = _require_finite_nonbool_float(args.startup_ramp_s, "startup_ramp_s", min_val=0.0)
    release_ramp_s = _require_finite_nonbool_float(args.release_ramp_s, "release_ramp_s", strictly_positive=True)

    ctrl = Sim2RealReorientController(
        args.bundle_dir,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        tactile_mode=args.tactile_mode,
        dt=CONTROL_DT,
        slew_rate_rad_s=slew_rate,
        startup_ramp_s=startup_ramp_s,
        episode_seconds=seconds,
        dry_run=bool(args.dry_run),
        ack_right_hand_linkage=bool(args.ack_right_hand_linkage),
    )

    if not args.dry_run:
        raise NotImplementedError(
            "Live CAN/MIT A3HandApi transport must be bound to the physical robot C++/pybind bridge; "
            "run with --dry-run on development hosts."
        )

    init_q_deg = np.rad2deg(ctrl.open_q)
    init_w = np.array([0.055, 0.0], dtype=np.float64) if ctrl.wrist_contract.include_stage1_wrist else np.array(
        [ctrl.wrist_contract.lift_z_target_m, ctrl.wrist_contract.pitch_target_rad], dtype=np.float64
    )
    hw = DryRunHardwareStub(init_q_deg, init_w)
    ctrl.reset_sdk2_deg(init_q_deg, wrist_state_2d=init_w)

    if ctrl.hardware_linkage_note:
        print(f"WARNING (right-hand hardware guard): {ctrl.hardware_linkage_note}", flush=True)

    n_steps = max(1, int(round(seconds / CONTROL_DT)))
    infer_us: list[float] = []
    max_slew_rad_s = 0.0
    slew_finite = True
    sdk2_rejections = 0
    prev_q_rad = sdk2_deg_to_rad(init_q_deg)
    last_tel: dict[str, Any] = {}

    for _ in range(n_steps):
        q_meas_deg, qd_meas_deg, w_meas = hw.read_state()
        t0 = time.perf_counter()
        q_cmd_deg, w_cmd, tel = ctrl.step_sdk2_deg(
            q_meas_deg,
            qd_meas_deg,
            wrist_meas_2d=w_meas,
            wrist_yaw_rad=0.0,
            apply_slew_clamp=True,
        )
        infer_us.append((time.perf_counter() - t0) * 1e6)
        q_cmd_rad = sdk2_deg_to_rad(q_cmd_deg)
        if sdk2_rotary_violations(q_cmd_rad):
            sdk2_rejections += 1
        step_slew = float(np.max(np.abs(q_cmd_rad - prev_q_rad)) / CONTROL_DT)
        if not math.isfinite(step_slew):
            slew_finite = False
        elif step_slew > max_slew_rad_s:
            max_slew_rad_s = step_slew
        prev_q_rad = q_cmd_rad
        hw.send_command(q_cmd_deg, w_cmd)
        last_tel = tel

    release_traj = ctrl.safe_release_ramp_sdk2_deg(hw.q_deg, duration_s=release_ramp_s)
    release_sdk2_ok = all(not sdk2_rotary_violations(sdk2_deg_to_rad(q_d)) for q_d in release_traj)

    report = {
        "mode": "dry_run",
        "bundle_dir": str(ctrl.bundle_dir),
        "hand_model": ctrl.hand_model,
        "hand_side": ctrl.hand_side,
        "sdk_version": ctrl.sdk_version,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "stage_mode": ctrl.stage_mode,
        "obs_modality": ctrl.obs_modality,
        "policy_obs_dim": ctrl.actor.policy_obs_dim,
        "tactile_mode": ctrl.tactile_mode,
        "tactile_available": bool(last_tel.get("tactile", {}).get("tactile_available", False)),
        "right_hand_linkage_guard_active": bool(ctrl.hand_side == "right"),
        "joint_order_first": A32_URDF_JOINT_ORDER[0],
        "joint_order_last": A32_URDF_JOINT_ORDER[-1],
        "n_steps": n_steps,
        "mean_infer_us": round(float(np.mean(infer_us)), 2),
        "p99_infer_us": round(float(np.percentile(infer_us, 99)), 2),
        "max_slew_rad_s": round(max_slew_rad_s, 3),
        "sdk2_rotary_rejections": sdk2_rejections,
        "final_stage": int(last_tel.get("stage", ctrl.stage)),
        "final_stage1_phase": str(last_tel.get("stage1_phase", ctrl.stage1_phase)),
        "safe_release_steps": len(release_traj),
        "safe_release_sdk2_valid": bool(release_sdk2_ok),
        "pass": bool(slew_finite and sdk2_rejections == 0 and release_sdk2_ok and max_slew_rad_s <= slew_rate + 1e-3),
    }
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"]:
        raise SystemExit(1)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Real-hardware SDK 2.0.0 deployment runner for Demo 1 screwdriver reorient.")
    p.add_argument("--hand-side", choices=list(VALID_HAND_SIDES), required=True)
    p.add_argument("--bundle-dir", type=Path, required=True, help="Single-side, dual-hand, or 2x2 modality bundle directory")
    p.add_argument("--obs-modality", choices=list(VALID_OBS_MODALITIES), default=None)
    p.add_argument("--tactile-mode", choices=list(VALID_TACTILE_MODES), default="off")
    p.add_argument("--dry-run", action="store_true", help="Run offline 50 Hz benchmark & SDK 2.0.0 safety verification")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--slew-rate", type=float, default=4.5)
    p.add_argument("--startup-ramp-s", type=float, default=1.0)
    p.add_argument("--release-ramp-s", type=float, default=1.0)
    p.add_argument(
        "--ack-right-hand-linkage",
        action="store_true",
        help="Required for LIVE right-hand hardware confirming SDK 2.0.0 linear linkage calibration against delivery config.",
    )
    args = p.parse_args(argv)
    run_deploy(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
