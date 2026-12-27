"""Zero-dependency A3 C++ Control SDK 2.0.0 interface helpers & dual-hand policy bundle contract.

Ground-truth constants verified directly from:
  - `AGIMani/a3.2_cpp_sdk_v2` (`A3_SDK_VERSION = "2.0.0"`, `include/a3/Stroke.h`, `src/Stroke.cpp`)
  - `AGIMani/hand-models` (`models/A3.2/shell/A3.2_v1.2/control-order.json`, `manifest.json`)

Key SDK 2.0.0 guarantees enforced here:
  1. Exact 20-channel `a3::Joint` ordering (`thumb[0..3], index[4..7], middle[8..11], ring[12..15], little[16..19]`),
     identical across `A3.2_v1.2` left/right URDFs and `A3HandApi::setJointAnglesDeg`.
  2. Strict rotary bounds matching `src/Stroke.cpp` (`setJointAnglesDeg` rejects the ENTIRE 20D frame if any
     rotary joint exceeds these bounds!):
       - `[0] JointThumbRoll`  (MIT 1): `[0.0, 2.09] rad` (`[0.0, 119.748] deg`) -- tighter than URDF 130 deg!
       - `[1] JointThumbFlex`  (MIT 0): `[0.0, 1.74] rad` (`[0.0,  99.695] deg`) -- tighter than URDF 100 deg!
       - `[5, 9, 13, 17]` 4-finger yaw: `[-0.35, +0.35] rad` (`[-20.054, +20.054] deg`; URDF is +/-20.0 deg).
       - Remaining 14 linear joints: `[0.0, pi/2] rad` (`[0.0, 90.0] deg`), with SDK 2.0.0 pinky PIP updated to
         the 16.939022 mm medium linkage (`make_link(4.0, 10.190119226, 11.0, 10.2)`).
  3. Right-hand hardware linkage caveat: per A3.2 developer docs, SDK 2.0.0's built-in linear linkage table uses
     left-hand mechanism parameters; verify right-hand slot/linkage calibration against device delivery config
     before energizing physical right-hand hardware.
  4. Dual-hand single-policy retention contract + chirality guard:
       - Every single-hand policy bundle retains both `left/` and `right/` entries in `dual_hand_manifest.json`.
       - Because standard screw threads are chiral (CW = tighten, CCW = loosen) and the `A3.2_v1.2` right hand is
         the exact palm-XZ mirror of the left hand, mirroring a left-hand CW tightening policy onto the right hand
         produces right-hand **CCW unscrewing**, NOT CW tightening.
       - Therefore `package_dual_hand_bundle` and `validate_dual_hand_bundle` strictly reject fabricating a
         right-hand CW tightening policy by mirroring a left-hand CW policy; untrained sides must be marked
         honestly as `pending_retrain`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np


A3_SDK_VERSION = "2.0.0"
A3_SDK_INTERFACE_RELEASE = "v2.0.0-docs-r3"
A3_SDK_SOURCE_REPO = "AGIMani/a3.2_cpp_sdk_v2"
A3_HAND_MODEL_V12 = "A3.2_v1.2"
A3_HAND_MODEL_LEGACY = "tsensei_v3_2_20d_1204"
VALID_HAND_SIDES = ("left", "right")
VALID_SCREW_DIRECTIONS = ("cw_tighten", "ccw_loosen")

# Exact 20-channel `a3::Joint` enum order (`include/a3/Stroke.h` & `A3.2_v1.2/control-order.json`).
A3_JOINT_ENUM_NAMES: tuple[str, ...] = (
    "JointThumbRoll",
    "JointThumbFlex",
    "JointThumbMcp",
    "JointThumbDip",
    "JointIndexMcp",
    "JointIndexYaw",
    "JointIndexPip",
    "JointIndexDip",
    "JointMiddleMcp",
    "JointMiddleYaw",
    "JointMiddlePip",
    "JointMiddleDip",
    "JointRingMcp",
    "JointRingYaw",
    "JointRingPip",
    "JointRingDip",
    "JointPinkyMcp",
    "JointPinkyYaw",
    "JointPinkyPip",
    "JointPinkyDip",
)

A32_URDF_JOINT_ORDER: tuple[str, ...] = (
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

# Exact `src/Stroke.cpp` kJoints table: (is_linear, lo_rad, hi_rad, dest_slot_or_mit, link_id)
# dest == -2 -> MIT 1 (ThumbRoll); dest == -1 -> MIT 0 (ThumbFlex); dest >= 0 -> CAN self-motor slot #dest.
_SDK2_JOINT_SPECS: tuple[tuple[bool, float, float, int, int], ...] = (
    (False, 0.0, 2.09, -2, 0),
    (False, 0.0, 1.74, -1, 0),
    (True, 0.0, math.pi / 2.0, 17, 2),
    (True, 0.0, math.pi / 2.0, 16, 3),
    (True, 0.0, math.pi / 2.0, 13, 1),
    (False, -0.35, 0.35, 15, 0),
    (True, 0.0, math.pi / 2.0, 12, 2),
    (True, 0.0, math.pi / 2.0, 11, 3),
    (True, 0.0, math.pi / 2.0, 10, 1),
    (False, -0.35, 0.35, 14, 0),
    (True, 0.0, math.pi / 2.0, 9, 2),
    (True, 0.0, math.pi / 2.0, 8, 3),
    (True, 0.0, math.pi / 2.0, 5, 1),
    (False, -0.35, 0.35, 7, 0),
    (True, 0.0, math.pi / 2.0, 4, 2),
    (True, 0.0, math.pi / 2.0, 3, 3),
    (True, 0.0, math.pi / 2.0, 2, 1),
    (False, -0.35, 0.35, 6, 0),
    (True, 0.0, math.pi / 2.0, 1, 2),   # SDK 2.0.0: pinky PIP uses link 2 (0..16.939022 mm)
    (True, 0.0, math.pi / 2.0, 0, 3),
)

SDK2_LINEAR_MASK = np.array([s[0] for s in _SDK2_JOINT_SPECS], dtype=bool)
SDK2_ROTARY_MASK = ~SDK2_LINEAR_MASK
SDK2_LOWER_RAD_20 = np.array([s[1] for s in _SDK2_JOINT_SPECS], dtype=np.float64)
SDK2_UPPER_RAD_20 = np.array([s[2] for s in _SDK2_JOINT_SPECS], dtype=np.float64)
SDK2_LOWER_DEG_20 = np.rad2deg(SDK2_LOWER_RAD_20)
SDK2_UPPER_DEG_20 = np.rad2deg(SDK2_UPPER_RAD_20)

# Safe operational limits = intersection of URDF mechanical limits and SDK 2.0.0 Stroke.cpp limits.
# Notably tightens ThumbRoll from 130.0 deg -> 119.748 deg and ThumbFlex from 100.0 deg -> 99.695 deg,
# while keeping 4-finger yaw within URDF +/-20.0 deg (+/-0.34906585 rad).
URDF_YAW_RAD = math.radians(20.0)
SDK2_SAFE_LOWER_RAD_20 = np.maximum(
    SDK2_LOWER_RAD_20,
    np.array([0.0, 0.0, 0.0, 0.0, 0.0, -URDF_YAW_RAD, 0.0, 0.0, 0.0, -URDF_YAW_RAD, 0.0, 0.0, 0.0, -URDF_YAW_RAD, 0.0, 0.0, 0.0, -URDF_YAW_RAD, 0.0, 0.0], dtype=np.float64),
)
SDK2_SAFE_UPPER_RAD_20 = np.minimum(
    SDK2_UPPER_RAD_20,
    np.array([2.09, 1.74, math.pi / 2.0, math.pi / 2.0, math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0, math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0, math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0, math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0], dtype=np.float64),
)

# Exact `src/Stroke.cpp` four-bar linkage geometries (mm): (b, c, d, L)
_LINK_GEOM: dict[int, tuple[float, float, float, float]] = {
    1: (5.5, 12.0, 11.0, 8.0),             # Large (4-finger MCP): 0..19.627779 mm
    2: (4.0, 10.190119226, 11.0, 10.2),    # Medium (4-finger PIP + thumb MCP): 0..16.939022 mm
    3: (2.0, 7.998645498, 8.0, 8.6),       # Small (4-finger DIP + thumb IP): 0..12.437477 mm
}

RIGHT_HAND_SDK2_LINKAGE_NOTE = (
    "Per A3.2 developer docs, SDK 2.0.0 linear linkage stroke conversion uses left-hand mechanism "
    "parameters; confirm right-hand slot/linkage mapping against device delivery config before "
    "running on physical right-hand hardware."
)


class SDK2LimitViolationError(ValueError):
    """Raised when a 20D joint command would be rejected whole-frame by `A3HandApi::setJointAnglesDeg`."""


class ChiralityViolationError(ValueError):
    """Raised when attempting to mirror/copy a left-hand CW screwing policy into a right-hand CW slot."""


def _stroke_mm_scalar(link_id: int, deg: float) -> float:
    b, c, d, L = _LINK_GEOM[link_id]
    base = math.sqrt(L * L - (d - c) ** 2)
    th = math.radians(min(90.0, max(0.0, float(deg))))
    C, S = math.cos(th), math.sin(th)
    u = d - b * S - c * C
    inner = max(0.0, L * L - u * u)
    return b * (1.0 - C) + c * S + base - math.sqrt(inner)


def _stroke_mm_to_deg_scalar(link_id: int, stroke_mm: float, tol_mm: float = 1e-5) -> float:
    hi_mm = _stroke_mm_scalar(link_id, 90.0)
    if not math.isfinite(stroke_mm) or stroke_mm < -tol_mm or stroke_mm > hi_mm + tol_mm:
        raise SDK2LimitViolationError(f"Link {link_id} stroke {stroke_mm:.6f} mm outside [0, {hi_mm:.6f}] mm")
    target = min(hi_mm, max(0.0, float(stroke_mm)))
    lo, hi = 0.0, 90.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _stroke_mm_scalar(link_id, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sdk2_rotary_violations(q20_rad: np.ndarray, *, tol_rad: float = 1e-6) -> list[dict[str, Any]]:
    """Return every rotary channel that would trigger whole-frame rejection in `A3HandApi::setJointAnglesDeg`."""
    q = np.asarray(q20_rad, dtype=np.float64).reshape(20)
    violations: list[dict[str, Any]] = []
    if not np.isfinite(q).all():
        return [{"index": -1, "joint": "non_finite", "reason": "non-finite value in q20"}]
    for i in range(20):
        if not SDK2_ROTARY_MASK[i]:
            continue
        lo, hi = float(SDK2_LOWER_RAD_20[i]), float(SDK2_UPPER_RAD_20[i])
        val = float(q[i])
        if val < lo - tol_rad or val > hi + tol_rad:
            violations.append({
                "index": i,
                "joint": A3_JOINT_ENUM_NAMES[i],
                "value_rad": val,
                "value_deg": math.degrees(val),
                "limit_rad": [lo, hi],
                "limit_deg": [math.degrees(lo), math.degrees(hi)],
            })
    return violations


def clamp_rad_for_sdk2(q20_rad: np.ndarray, *, urdf_lo20: np.ndarray | None = None, urdf_hi20: np.ndarray | None = None) -> np.ndarray:
    """Clamp 20D joint angles (rad) to the safe intersection of URDF limits and SDK 2.0.0 limits."""
    q = np.asarray(q20_rad, dtype=np.float64).reshape(20)
    if not np.isfinite(q).all():
        raise SDK2LimitViolationError("Non-finite joint target passed to clamp_rad_for_sdk2")
    lo = SDK2_SAFE_LOWER_RAD_20.copy()
    hi = SDK2_SAFE_UPPER_RAD_20.copy()
    if urdf_lo20 is not None:
        lo = np.maximum(lo, np.asarray(urdf_lo20, dtype=np.float64).reshape(20))
    if urdf_hi20 is not None:
        hi = np.minimum(hi, np.asarray(urdf_hi20, dtype=np.float64).reshape(20))
    # Tiny inward margin (1e-6 rad) on rotary caps guarantees float32 deg conversion stays strictly valid in C++ SDK.
    eps = np.where(SDK2_ROTARY_MASK, 1e-6, 0.0)
    return np.clip(q, lo + eps, hi - eps)


def rad_to_sdk2_deg(q20_rad: np.ndarray, *, strict: bool = True) -> np.ndarray:
    """Convert 20D joint angles (rad) to float32 degrees for `A3HandApi::setJointAnglesDeg(float[20])`.

    When `strict=True`, raises `SDK2LimitViolationError` if any rotary channel exceeds SDK 2.0.0 bounds
    (matching C++ SDK whole-frame rejection). Applies an inward `1e-6 rad` safety margin and verifies
    float32 round-trip so boundary values like `ThumbFlex = 1.74 rad` never round upward past the C++ cap.
    When `strict=False`, clamps safely inside SDK 2.0.0 bounds first.
    """
    q = np.asarray(q20_rad, dtype=np.float64).reshape(20)
    if not np.isfinite(q).all():
        raise SDK2LimitViolationError("Non-finite joint target passed to rad_to_sdk2_deg")
    if strict:
        bad = sdk2_rotary_violations(q)
        if bad:
            raise SDK2LimitViolationError(f"SDK 2.0.0 whole-frame rotary rejection: {bad}")
        eps = np.where(SDK2_ROTARY_MASK, 1e-6, 0.0)
        q_use = np.clip(q, SDK2_LOWER_RAD_20 + eps, SDK2_UPPER_RAD_20 - eps)
    else:
        q_use = clamp_rad_for_sdk2(q)
    deg32 = np.rad2deg(q_use).astype(np.float32)
    # Guarantee float32 -> rad round-trip stays strictly within C++ SDK rotary limits in both float32 & float64.
    for i in range(20):
        if not SDK2_ROTARY_MASK[i]:
            continue
        val = np.float32(deg32[i])
        while math.radians(float(val)) > float(SDK2_UPPER_RAD_20[i]) or float(np.deg2rad(val)) > float(SDK2_UPPER_RAD_20[i]):
            val = np.nextafter(val, np.float32(-np.inf))
        while math.radians(float(val)) < float(SDK2_LOWER_RAD_20[i]) or float(np.deg2rad(val)) < float(SDK2_LOWER_RAD_20[i]):
            val = np.nextafter(val, np.float32(np.inf))
        deg32[i] = val
    return deg32


def sdk2_deg_to_rad(q20_deg: np.ndarray) -> np.ndarray:
    """Convert 20D joint angles (deg) from SDK 2.0.0 feedback into float64 radians."""
    q_deg = np.asarray(q20_deg, dtype=np.float64).reshape(20)
    if not np.isfinite(q_deg).all():
        raise SDK2LimitViolationError("Non-finite joint feedback passed to sdk2_deg_to_rad")
    return np.deg2rad(q_deg)


def angles_deg_to_actuator_20(angle_deg_20: np.ndarray) -> np.ndarray:
    """Exact Python mirror of `a3::anglesDegToActuator` (SDK 2.0.0 `src/Stroke.cpp`).

    Returns 20D actuator commands: mm for the 14 linear joints, deg for the 6 rotary joints.
    Raises `SDK2LimitViolationError` on non-finite inputs or out-of-range rotary angles.
    """
    deg = np.asarray(angle_deg_20, dtype=np.float64).reshape(20)
    if not np.isfinite(deg).all():
        raise SDK2LimitViolationError("Non-finite angle in angles_deg_to_actuator_20")
    bad = sdk2_rotary_violations(np.deg2rad(deg))
    if bad:
        raise SDK2LimitViolationError(f"SDK 2.0.0 rotary range exceeded: {bad}")
    out = np.empty(20, dtype=np.float64)
    for i, (is_lin, _, _, _, link_id) in enumerate(_SDK2_JOINT_SPECS):
        out[i] = _stroke_mm_scalar(link_id, float(deg[i])) if is_lin else float(deg[i])
    return out


def actuator_to_angles_deg_20(
    actuator_20: np.ndarray,
    *,
    clamp_feedback_jitter: bool = False,
    linear_jitter_tol_mm: float = 0.5,
    rotary_jitter_tol_deg: float = 2.0,
) -> np.ndarray:
    """Exact Python mirror of `a3::actuatorToAnglesDeg` (SDK 2.0.0 `src/Stroke.cpp`).

    When `clamp_feedback_jitter=True` (intended strictly for physical hardware encoder feedback,
    NEVER for outgoing commands), tolerates small physical homing/sensor jitter within
    `[-linear_jitter_tol_mm, hi_mm + linear_jitter_tol_mm]` and `+/-rotary_jitter_tol_deg` by
    clamping cleanly to valid joint bounds while still raising `SDK2LimitViolationError` on
    NaN/Inf or gross out-of-range faults.
    """
    act = np.asarray(actuator_20, dtype=np.float64).reshape(20)
    if not np.isfinite(act).all():
        raise SDK2LimitViolationError("Non-finite actuator feedback in actuator_to_angles_deg_20")
    lin_tol = float(linear_jitter_tol_mm) if clamp_feedback_jitter else 1e-5
    rot_tol_rad = math.radians(float(rotary_jitter_tol_deg)) if clamp_feedback_jitter else 1e-6
    out = np.empty(20, dtype=np.float64)
    for i, (is_lin, lo, hi, _, link_id) in enumerate(_SDK2_JOINT_SPECS):
        if is_lin:
            out[i] = _stroke_mm_to_deg_scalar(link_id, float(act[i]), tol_mm=lin_tol)
        else:
            rad = math.radians(float(act[i]))
            if rad < lo - rot_tol_rad or rad > hi + rot_tol_rad:
                raise SDK2LimitViolationError(f"Rotary feedback joint {i} ({act[i]} deg) out of bounds")
            out[i] = math.degrees(min(hi, max(lo, rad)))
    return out


def actuator_to_hand_slots(actuator_20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Python mirror of `a3::actuatorToHand`: returns `(self_pos[18], mit_out_deg[2])`."""
    act = np.asarray(actuator_20, dtype=np.float64).reshape(20)
    if not np.isfinite(act).all():
        raise SDK2LimitViolationError("Non-finite actuator command in actuator_to_hand_slots")
    self_out = np.zeros(18, dtype=np.float64)
    mit_out = np.zeros(2, dtype=np.float64)
    for i, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
        if dest == -2:
            mit_out[1] = act[i]   # JointThumbRoll -> MIT 1
        elif dest == -1:
            mit_out[0] = act[i]   # JointThumbFlex -> MIT 0
        else:
            self_out[dest] = act[i]
    return self_out, mit_out


def mirror_left_to_right_chirality_effect(screw_direction: str) -> str:
    """Under palm-XZ reflection (left <-> right hand), screwing direction strictly inverts."""
    if screw_direction == "cw_tighten":
        return "ccw_loosen"
    if screw_direction == "ccw_loosen":
        return "cw_tighten"
    raise ValueError(f"Unknown screw_direction: {screw_direction!r}")


def assert_no_chiral_mirror_fabrication(
    *,
    source_side: str,
    target_side: str,
    source_screw_direction: str = "cw_tighten",
    target_screw_direction: str = "cw_tighten",
    is_mirrored_copy: bool = False,
) -> None:
    """Block silently fabricating a right-hand CW tightening policy by mirroring a left-hand CW policy."""
    if source_side not in VALID_HAND_SIDES or target_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand side: source={source_side!r}, target={target_side!r}")
    if is_mirrored_copy and source_side != target_side:
        actual_dir = mirror_left_to_right_chirality_effect(source_screw_direction)
        if actual_dir != target_screw_direction:
            raise ChiralityViolationError(
                f"Chirality guard: mirroring a {source_side}-hand '{source_screw_direction}' policy onto the "
                f"{target_side} hand produces '{actual_dir}', NOT '{target_screw_direction}'. "
                f"Train a dedicated {target_side}-hand '{target_screw_direction}' policy instead."
            )


REQUIRED_SIDE_BUNDLE_FILES: tuple[str, ...] = ("actor_policy_weights.npz", "deploy_config.json")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _npz_weights_identical(left_npz: Path, right_npz: Path) -> bool:
    """Check whether two weight files are identical by raw digest OR by unpacked NumPy array contents."""
    if _sha256_file(left_npz) == _sha256_file(right_npz):
        return True
    try:
        with np.load(left_npz) as dl, np.load(right_npz) as dr:
            keys_l = sorted(dl.files)
            keys_r = sorted(dr.files)
            if keys_l != keys_r or not keys_l:
                return False
            return all(np.array_equal(dl[k], dr[k]) for k in keys_l)
    except Exception:
        return False


def _bundle_cfg_obs_modality(cfg: dict[str, Any]) -> str:
    """Resolve bundle modality from either `obs_modality` (PH2/reorient) or legacy `modality` (knob) keys."""
    mod = cfg.get("obs_modality")
    if mod is None:
        mod = cfg.get("modality", "no_tactile")
    return str(mod)


def _validated_bundle_relpath(bundle_dir: Path, rel_name: Any, field_name: str) -> Path:
    if not isinstance(rel_name, str) or not rel_name or Path(rel_name).name != rel_name:
        raise ValueError(f"{field_name} must be a plain filename inside bundle directory, got {rel_name!r}")
    fp = (bundle_dir / rel_name).resolve()
    if fp.parent != bundle_dir.resolve():
        raise ValueError(f"{field_name} escapes bundle directory: {rel_name!r}")
    return fp


def _copy_side_bundle(src_dir: Path, dst_dir: Path) -> dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for fname in REQUIRED_SIDE_BUNDLE_FILES:
        sp = src_dir / fname
        if not sp.is_file():
            raise FileNotFoundError(f"Missing required bundle file: {sp}")
        dp = dst_dir / fname
        if sp.resolve() != dp.resolve():
            tmp_dp = dst_dir / f".{fname}.{os.getpid()}.tmp"
            shutil.copy2(sp, tmp_dp)
            os.replace(tmp_dp, dp)
        copied[fname] = _sha256_file(dp)
    cfg = json.loads((dst_dir / "deploy_config.json").read_text())

    # If deploy_config.json references a periodic reference trajectory, copy & hash it REQUIRED (never silently drop!).
    referenced_extras: list[str] = []
    for key in ("reference_cycle_file", "reference_meta_file"):
        if key in cfg and cfg[key] is not None:
            sp = _validated_bundle_relpath(src_dir, cfg[key], f"deploy_config.{key}")
            if not sp.is_file():
                raise FileNotFoundError(f"Missing referenced bundle artifact ({key}): {sp}")
            referenced_extras.append(sp.name)

    opt_names = list(dict.fromkeys([
        "export_manifest.json",
        "actor_policy_torchscript.pt",
        "reference_cycle.npz",
        "reference_meta.json",
        *referenced_extras,
    ]))
    for opt in opt_names:
        sp = src_dir / opt
        if sp.is_file():
            dp = dst_dir / opt
            if sp.resolve() != dp.resolve():
                tmp_dp = dst_dir / f".{opt}.{os.getpid()}.tmp"
                shutil.copy2(sp, tmp_dp)
                os.replace(tmp_dp, dp)
            copied[opt] = _sha256_file(dp)
    return {"files_sha256": copied, "deploy_config_summary": {
        "hand_model": cfg.get("hand_model", A3_HAND_MODEL_LEGACY),
        "hand_side": cfg.get("hand_side", "left"),
        "sdk_version": cfg.get("sdk_version", A3_SDK_VERSION),
        "screw_direction": cfg.get("screw_direction", "cw_tighten"),
        "obs_modality": _bundle_cfg_obs_modality(cfg),
    }}


VALID_BUNDLE_OBS_MODALITIES: tuple[str, ...] = ("no_tactile", "with_tactile")


def _package_dual_hand_bundle_unlocked(
    out: Path,
    *,
    left_bundle_dir: Path | str | None = None,
    right_bundle_dir: Path | str | None = None,
    hand_model: str = A3_HAND_MODEL_V12,
    screw_direction: str = "cw_tighten",
    obs_modality: str = "no_tactile",
    left_source_run: str | None = None,
    right_source_run: str | None = None,
    prior_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if screw_direction not in VALID_SCREW_DIRECTIONS:
        raise ValueError(f"Invalid screw_direction={screw_direction!r}; expected one of {VALID_SCREW_DIRECTIONS}")
    if obs_modality not in VALID_BUNDLE_OBS_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_BUNDLE_OBS_MODALITIES}")
    if prior_manifest is not None:
        prior_mod = prior_manifest.get("obs_modality", "no_tactile")
        if prior_mod != obs_modality:
            raise ValueError(
                f"Modality isolation violation: dual-hand bundle {out} has obs_modality={prior_mod!r}, "
                f"cannot overwrite with {obs_modality!r}. Use a separate modality bundle directory."
            )
    prior_sides = (prior_manifest or {}).get("sides", {})
    sides_meta: dict[str, dict[str, Any]] = {}

    # Phase 1: Strictly pre-validate ALL source side bundles BEFORE copying or overwriting any file in out/<side>/.
    validated_sources: dict[str, tuple[Path, str | None]] = {}
    for side, src, src_run in (
        ("left", left_bundle_dir, left_source_run),
        ("right", right_bundle_dir, right_source_run),
    ):
        if src is None:
            continue
        src_p = Path(src)
        for fname in REQUIRED_SIDE_BUNDLE_FILES:
            fp = src_p / fname
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required bundle file: {fp}")
        cfg = json.loads((src_p / "deploy_config.json").read_text())
        cfg_side = cfg.get("hand_side", "left")
        if cfg_side != side:
            raise ChiralityViolationError(
                f"Side mismatch: bundle {src_p} declares hand_side='{cfg_side}' but was assigned to '{side}/'."
            )
        cfg_dir = cfg.get("screw_direction", "cw_tighten")
        if cfg_dir != screw_direction:
            raise ChiralityViolationError(
                f"Screw direction mismatch for {side}/: expected '{screw_direction}', got '{cfg_dir}'."
            )
        cfg_mod = _bundle_cfg_obs_modality(cfg)
        if cfg_mod != obs_modality:
            raise ValueError(
                f"Modality mismatch for {side}/: bundle {src_p} declares modality={cfg_mod!r}, "
                f"expected obs_modality={obs_modality!r}."
            )
        # Pre-validate referenced trajectory artifacts BEFORE mutating destination directory.
        for key in ("reference_cycle_file", "reference_meta_file"):
            if key in cfg and cfg[key] is not None:
                rfp = _validated_bundle_relpath(src_p, cfg[key], f"{side}/deploy_config.{key}")
                if not rfp.is_file():
                    raise FileNotFoundError(f"Missing referenced {side}/ bundle artifact ({key}): {rfp}")
        # If referencing an already-packaged side directory inside `out`, verify its SHA-256 against prior_manifest.
        prev_entry = prior_sides.get(side, {})
        if (
            prev_entry.get("status") == "ready"
            and (out / side).is_dir()
            and src_p.resolve() == (out / side).resolve()
        ):
            prev_shas = prev_entry.get("files_sha256", {})
            for fname, exp_sha in prev_shas.items():
                pfp = src_p / fname
                if not pfp.is_file() or _sha256_file(pfp) != exp_sha:
                    raise ValueError(f"Existing {side}/ bundle failed pre-update SHA-256 check on {pfp}")
        validated_sources[side] = (src_p, src_run)

    # Guard against identical weight reuse (raw digest OR re-zipped array equality) BEFORE writing to out/<side>/!
    if "left" in validated_sources and "right" in validated_sources:
        l_src_npz = validated_sources["left"][0] / "actor_policy_weights.npz"
        r_src_npz = validated_sources["right"][0] / "actor_policy_weights.npz"
        if _npz_weights_identical(l_src_npz, r_src_npz):
            raise ChiralityViolationError(
                "Left and right bundles have identical actor_policy_weights.npz contents! "
                "A left-hand CW tightening policy cannot be reused as a right-hand CW tightening policy."
            )

    # Phase 2: All validations passed; safely copy validated side bundles and atomically write manifest.
    for side in VALID_HAND_SIDES:
        if side not in validated_sources:
            sides_meta[side] = {
                "status": "pending_retrain",
                "subdir": side,
                "hand_side": side,
                "obs_modality": obs_modality,
                "screw_direction": screw_direction,
                "note": f"Dedicated {side}-hand {screw_direction} ({obs_modality}) policy not yet trained; mirroring opposite hand is forbidden due to thread chirality.",
            }
            continue
        src_p, src_run = validated_sources[side]
        info = _copy_side_bundle(src_p, out / side)
        cfg_dir = info["deploy_config_summary"]["screw_direction"]
        cfg_mod = info["deploy_config_summary"]["obs_modality"]
        # Preserve original source_run provenance when re-referencing an already-packaged side directory.
        resolved_source_run = src_run
        if resolved_source_run is None:
            prev_entry = prior_sides.get(side, {})
            if prev_entry.get("status") == "ready" and prev_entry.get("source_run"):
                resolved_source_run = str(prev_entry["source_run"])
            else:
                resolved_source_run = str(src_p)
        sides_meta[side] = {
            "status": "ready",
            "subdir": side,
            "hand_side": side,
            "obs_modality": cfg_mod,
            "screw_direction": cfg_dir,
            "hand_model": info["deploy_config_summary"]["hand_model"],
            "sdk_version": info["deploy_config_summary"]["sdk_version"],
            "source_run": resolved_source_run,
            "files_sha256": info["files_sha256"],
        }
        if side == "right":
            sides_meta[side]["hardware_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE

    manifest = {
        "schema_version": 1,
        "policy_retention_rule": "dual_hand_left_and_right_per_single_hand_policy",
        "hand_model": hand_model,
        "obs_modality": obs_modality,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "sdk_source_repo": A3_SDK_SOURCE_REPO,
        "screw_direction": screw_direction,
        "chirality_policy": (
            "A3.2_v1.2 right hand is the palm-XZ mirror of the left hand; mirroring a left-hand CW tightening "
            "policy yields right-hand CCW unscrewing. Left and right CW tightening policies are trained separately."
        ),
        "right_hand_linkage_note": RIGHT_HAND_SDK2_LINKAGE_NOTE,
        "sides": sides_meta,
    }
    _atomic_write_json(out / "dual_hand_manifest.json", manifest)
    return manifest


def package_dual_hand_bundle(
    output_root: Path | str,
    *,
    left_bundle_dir: Path | str | None = None,
    right_bundle_dir: Path | str | None = None,
    hand_model: str = A3_HAND_MODEL_V12,
    screw_direction: str = "cw_tighten",
    obs_modality: str = "no_tactile",
    left_source_run: str | None = None,
    right_source_run: str | None = None,
) -> dict[str, Any]:
    """Assemble/update a dual-hand (`left/` + `right/`) single-hand policy retention package safely under flock."""
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".dual_hand_bundle.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            prior = None
            mpath = out / "dual_hand_manifest.json"
            if mpath.is_file():
                prior = json.loads(mpath.read_text())
            return _package_dual_hand_bundle_unlocked(
                out,
                left_bundle_dir=left_bundle_dir,
                right_bundle_dir=right_bundle_dir,
                hand_model=hand_model,
                screw_direction=screw_direction,
                obs_modality=obs_modality,
                left_source_run=left_source_run,
                right_source_run=right_source_run,
                prior_manifest=prior,
            )
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def update_dual_hand_bundle(
    output_root: Path | str,
    *,
    side: str,
    bundle_dir: Path | str,
    hand_model: str = A3_HAND_MODEL_V12,
    screw_direction: str = "cw_tighten",
    obs_modality: str = "no_tactile",
    source_run: str | None = None,
) -> dict[str, Any]:
    """Concurrency-safe single-side update to a shared dual-hand bundle preserving the opposite side verbatim."""
    if side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid side={side!r}; expected one of {VALID_HAND_SIDES}")
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".dual_hand_bundle.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            prior = None
            mpath = out / "dual_hand_manifest.json"
            if mpath.is_file():
                prior = json.loads(mpath.read_text())
            existing_left = out / "left" if (out / "left" / "deploy_config.json").is_file() else None
            existing_right = out / "right" if (out / "right" / "deploy_config.json").is_file() else None
            left_src_run = None
            right_src_run = None
            if side == "left":
                existing_left = Path(bundle_dir)
                left_src_run = source_run or str(bundle_dir)
            else:
                existing_right = Path(bundle_dir)
                right_src_run = source_run or str(bundle_dir)
            return _package_dual_hand_bundle_unlocked(
                out,
                left_bundle_dir=existing_left,
                right_bundle_dir=existing_right,
                hand_model=hand_model,
                screw_direction=screw_direction,
                obs_modality=obs_modality,
                left_source_run=left_src_run,
                right_source_run=right_src_run,
                prior_manifest=prior,
            )
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def validate_dual_hand_bundle(
    bundle_root: Path | str,
    *,
    require_both_ready: bool = False,
    expected_screw_direction: str | None = "cw_tighten",
    expected_obs_modality: str | None = None,
) -> dict[str, Any]:
    """Verify integrity, SHA-256 checksums, SDK 2.0.0 compatibility, modality consistency, and chirality safety."""
    root = Path(bundle_root)
    mpath = root / "dual_hand_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing dual_hand_manifest.json in {root}")
    manifest = json.loads(mpath.read_text())
    if manifest.get("sdk_version") != A3_SDK_VERSION:
        raise ValueError(f"Expected sdk_version={A3_SDK_VERSION!r}, got {manifest.get('sdk_version')!r}")
    manifest_dir = manifest.get("screw_direction")
    if manifest_dir not in VALID_SCREW_DIRECTIONS:
        raise ChiralityViolationError(f"Invalid manifest screw_direction={manifest_dir!r}")
    if expected_screw_direction is not None and manifest_dir != expected_screw_direction:
        raise ChiralityViolationError(
            f"Expected screw_direction={expected_screw_direction!r}, got {manifest_dir!r}"
        )
    manifest_mod = manifest.get("obs_modality", "no_tactile")
    if manifest_mod not in VALID_BUNDLE_OBS_MODALITIES:
        raise ValueError(f"Invalid manifest obs_modality={manifest_mod!r}")
    if expected_obs_modality is not None and manifest_mod != expected_obs_modality:
        raise ValueError(
            f"Dual-hand bundle {root} has obs_modality={manifest_mod!r}, expected {expected_obs_modality!r}"
        )

    sides = manifest.get("sides", {})
    for side in VALID_HAND_SIDES:
        if side not in sides:
            raise ValueError(f"dual_hand_manifest.json missing '{side}' entry")
        entry = sides[side]
        st = entry.get("status")
        if st == "ready":
            files_sha = entry.get("files_sha256")
            if not isinstance(files_sha, dict) or not set(REQUIRED_SIDE_BUNDLE_FILES).issubset(files_sha):
                raise ValueError(
                    f"Side '{side}' files_sha256 must include {REQUIRED_SIDE_BUNDLE_FILES}, got {files_sha!r}"
                )
            if entry.get("screw_direction") != manifest_dir:
                raise ChiralityViolationError(
                    f"Side '{side}' manifest entry screw_direction={entry.get('screw_direction')!r} != {manifest_dir!r}"
                )
            if entry.get("obs_modality", manifest_mod) != manifest_mod:
                raise ValueError(
                    f"Side '{side}' manifest entry obs_modality={entry.get('obs_modality')!r} != {manifest_mod!r}"
                )
            sdir = root / entry["subdir"]
            for fname, expected_sha in files_sha.items():
                fp = sdir / fname
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing {side} bundle file: {fp}")
                actual_sha = _sha256_file(fp)
                if actual_sha != expected_sha:
                    raise ValueError(f"SHA-256 mismatch on {fp}: expected {expected_sha}, got {actual_sha}")
            cfg = json.loads((sdir / "deploy_config.json").read_text())
            if cfg.get("hand_side", "left") != side:
                raise ChiralityViolationError(f"{side}/deploy_config.json declares hand_side={cfg.get('hand_side')!r}")
            cfg_dir = cfg.get("screw_direction")
            if cfg_dir != manifest_dir:
                raise ChiralityViolationError(
                    f"{side}/deploy_config.json declares screw_direction={cfg_dir!r}, expected {manifest_dir!r}"
                )
            cfg_mod = _bundle_cfg_obs_modality(cfg)
            if cfg_mod != manifest_mod:
                raise ValueError(
                    f"{side}/deploy_config.json declares modality={cfg_mod!r}, expected {manifest_mod!r}"
                )
            for key in ("reference_cycle_file", "reference_meta_file"):
                if key in cfg and cfg[key] is not None:
                    rfp = _validated_bundle_relpath(sdir, cfg[key], f"{side}/deploy_config.{key}")
                    if rfp.name not in files_sha:
                        raise ValueError(
                            f"{side}/deploy_config.json declares {key}={rfp.name!r} but it is missing from files_sha256"
                        )
                    if not rfp.is_file():
                        raise FileNotFoundError(f"Missing referenced {side} bundle artifact ({key}): {rfp}")
        elif st == "pending_retrain":
            if require_both_ready:
                raise ValueError(f"Side '{side}' is still pending_retrain (require_both_ready=True)")
        else:
            raise ValueError(f"Invalid status for side '{side}': {st!r}")

    if sides["left"]["status"] == "ready" and sides["right"]["status"] == "ready":
        l_npz = root / sides["left"]["subdir"] / "actor_policy_weights.npz"
        r_npz = root / sides["right"]["subdir"] / "actor_policy_weights.npz"
        if _npz_weights_identical(l_npz, r_npz):
            raise ChiralityViolationError("Left and right weights have identical contents; chiral mirror reuse detected.")
    return manifest
