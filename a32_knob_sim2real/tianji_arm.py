"""Zero-PyTorch / Zero-MuJoCo Tianji MARVIN M6-CCS 7-DoF Arm Adapter & Flange <-> A3.2_v1.2 Transform Math.

Directly integrates with `AGIMani/a3.2-tianji-arm-hand-control` (`tianji_sdk`, `tianji_left_arm`) and
`AGIMani/robot-sim-platform` (`assets/embodiments/tianji_a32/mount_evidence.json`, `rig.json`) without
vendoring any binary `.so` files into `dexterous-screwing`.

Key physical & safety guarantees:
  1. **Exact Flange <-> A3.2_v1.2 `palm_link` SE(3) Transform**:
       - Sourced from `robot-sim-platform/assets/embodiments/tianji_a32/mount_evidence.json`
         (`T_link7_from_sdk_flange` and `T_sdk_flange_from_1204_base`) composed with the exact URDF
         offset `T_1204_base_from_v12_palm` (`[+13.5252, +/-4.0102, -3.9990] mm`, 0 deg rotation)
         verified across all five MCP/thumb-base carriers between `tsensei_v3_2_20d_1204` and
         official `A3.2_v1.2`.
       - Composed `T_sdk_flange_from_v12_palm`:
           * Left : `xyz = [-0.8179, +0.0190, +22.1383] mm`, `rpy = [-0.0133, +0.5565, -0.1136] deg`
           * Right: `xyz = [-0.8179, -0.0190, +22.1383] mm`, `rpy = [+0.0133, +0.5565, +0.1136] deg`
       - Explicit calibration provenance: `mount_evidence.json` is model-registered to historical
         inferred flange clocking (right is a simulation mirror); verify physically on the real
         robot before enabling motors.
  2. **Dynamic SDK Loading (`--tianji-sdk-root` / `TIANJI_SDK_ROOT`)**:
       - Loads `tianji_sdk.fx_robot` (`Marvin_Robot`, `DCSS`) and `tianji_sdk.fx_kine` (`Marvin_Kine`,
         `FX_InvKineSolvePara`) dynamically from a local clone of `AGIMani/a3.2-tianji-arm-hand-control`.
       - Enforces Linux x86-64 checks for upstream `.so` binaries (`libMarvinSDK.so`, `libKine.so`)
         with clear error messages on unsupported OS/arch or missing checkout.
  3. **Left vs Right Arm Safety Split**:
       - MARVIN `fx_robot` / `fx_kine` support Arm A (`left`, `arm_type=0`) and Arm B (`right`,
         `arm_type=1`) via `ccs_m6_40.MvKDCfg`.
       - Upstream `a3.2-tianji-arm-hand-control` only field-verified Arm A (left arm) and right-hand
         mount is a simulation mirror; live right-arm operation therefore FAILS CLOSED unless
         `confirm_right_arm_unverified=True` is explicitly passed.
  4. **Rigid Wrist Lock & Latched E-Stop**:
       - `lock_for_tightening()` enforces strict `0.0 deg` wrist yaw / zero arm motion while the
         50 Hz A3.2 finger screwing policy executes.
       - Any SDK fault, limit violation, J6-J7 coupling violation, workspace breach, or E-stop
         permanently latches `estop_latched = True` and commands MARVIN idle (`state=0`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import ipaddress
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from a32_knob_sim2real.sdk_v2 import A3_HAND_MODEL_LEGACY, A3_HAND_MODEL_V12, VALID_HAND_SIDES


# ==============================================================================
# MARVIN M6-S-CCS-696-V4.0 Kinematic & Safety Constants (`ccs_m6_40.MvKDCfg`)
# ==============================================================================

TIANJI_MODEL_NAME = "Marvin M6-S-CCS-696-V4.0"
TIANJI_SDK_SOURCE_REPO = "AGIMani/a3.2-tianji-arm-hand-control"
TIANJI_DEFAULT_CFG_REL = Path("tianji_sdk/config/ccs_m6_40.MvKDCfg")

# Joint limits in degrees from `tianji_sdk/config/ccs_m6_40.MvKDCfg` (tighter than URDF +/-178 deg).
TIANJI_M6S_LOWER_DEG_7 = np.array([-170.0, -120.0, -170.0, -145.0, -170.0, -60.0, -90.0], dtype=np.float64)
TIANJI_M6S_UPPER_DEG_7 = np.array([+170.0, +120.0, +170.0, +60.0, +170.0, +60.0, +90.0], dtype=np.float64)
TIANJI_M6S_LOWER_RAD_7 = np.deg2rad(TIANJI_M6S_LOWER_DEG_7)
TIANJI_M6S_UPPER_RAD_7 = np.deg2rad(TIANJI_M6S_UPPER_DEG_7)

# Hardware velocity/acceleration maxima from `ccs_m6_40.MvKDCfg` (deg/s, deg/s^2) and URDF effort limits (Nm).
TIANJI_M6S_MAX_VEL_DEG_S_7 = np.array([180.0, 180.0, 180.0, 180.0, 180.0, 180.0, 180.0], dtype=np.float64)
TIANJI_M6S_MAX_ACC_DEG_S2_7 = np.array([450.0, 450.0, 900.0, 900.0, 900.0, 900.0, 900.0], dtype=np.float64)
TIANJI_M6S_EFFORT_NM_7 = np.array([108.0, 108.0, 66.0, 66.0, 18.0, 18.0, 18.0], dtype=np.float64)

# Pilot-CCS J6-J7 wrist self-interference quadratic envelope coefficients from `ccs_m6_40.MvKDCfg` (`BD`):
#   |q7_deg| <= 110.5 - 1.025 * |q6_deg| (conservative inner margin applied for safe operation).
TIANJI_CCS_J6_J7_INTERCEPT_DEG = 110.5
TIANJI_CCS_J6_J7_SLOPE = 1.025

# Default conservative real-hardware operating bounds
DEFAULT_SAFE_VEL_DEG_S = 20.0
DEFAULT_SAFE_ACC_DEG_S2 = 60.0
DEFAULT_MAX_STEP_DEG = 2.0
DEFAULT_MAX_REACH_M = 0.696
# Hand-length tabletop floor guard for SDK flange in board frame (nominal screwing flange Z = +0.1796 m,
# palm_link Z = +0.1756 m, fingertips at 0..11 mm). 0.140 m leaves ~39.6 mm downward tolerance margin while
# preventing the A3.2 hand palm and 6-piece flange adapter from crashing into the birch board / tabletop.
DEFAULT_MIN_BOARD_FLANGE_Z_M = 0.140
# PH2 screwdriver tool-length safety constants (`ph2_a32_stock`: 205 mm total length, 60 mm fixture block, ~55 mm handle grip overlap)
DEFAULT_PH2_TOOL_LENGTH_M = 0.205
DEFAULT_PH2_FIXTURE_HEIGHT_M = 0.060
DEFAULT_PH2_GRIP_OVERLAP_M = 0.055


def compute_min_board_flange_z_m(
    *,
    tool_length_m: float = 0.0,
    fixture_height_m: float = 0.0,
    grip_overlap_m: float = 0.0,
    base_hand_floor_z_m: float = DEFAULT_MIN_BOARD_FLANGE_Z_M,
) -> float:
    """Compute tool-length-aware dynamic SDK flange floor Z (m) in board/tabletop frame.

    Never drops below `base_hand_floor_z_m` (`0.140 m`). For a bare hand (`tool_length_m == 0.0`,
    `fixture_height_m == 0.0`), returns `0.140 m`. For a `205 mm` PH2 screwdriver on a `60 mm` fixture
    with `55 mm` handle-grip overlap, returns `0.350 m` (~41-48 mm margin below nominal 0.391-0.398 m flange Z).
    """
    for name, val in (
        ("tool_length_m", tool_length_m),
        ("fixture_height_m", fixture_height_m),
        ("grip_overlap_m", grip_overlap_m),
        ("base_hand_floor_z_m", base_hand_floor_z_m),
    ):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a finite float, got {val!r}")
        if not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} must be finite >= 0.0, got {val!r}")
    if float(base_hand_floor_z_m) < DEFAULT_MIN_BOARD_FLANGE_Z_M - 1e-9:
        raise ValueError(
            f"base_hand_floor_z_m={base_hand_floor_z_m} must be >= {DEFAULT_MIN_BOARD_FLANGE_Z_M:.3f} m"
        )
    if float(grip_overlap_m) > float(tool_length_m) + 1e-9:
        raise ValueError(
            f"grip_overlap_m={grip_overlap_m} cannot exceed tool_length_m={tool_length_m}"
        )
    protruding = max(0.0, float(tool_length_m) - float(grip_overlap_m))
    return round(float(base_hand_floor_z_m) + protruding + float(fixture_height_m), 5)
DEFAULT_CONTROL_HZ = 50.0
DEFAULT_MAX_ORIENT_RPY_DEG = 15.0
DEFAULT_MAX_IK_JUMP_DEG = 45.0
DEFAULT_MAX_GLIDE_STEP_M = 0.025
DEFAULT_MAX_FOLLOWING_ERR_DEG = 5.0


# ==============================================================================
# Authoritative `AGIMani/robot-sim-platform` Column Side-Mount Rig Constants
# ==============================================================================
# Exact transforms from `AGIMani/robot-sim-platform`:
#   - `assets/embodiments/tianji_a32/rig.json`
#   - `assets/robots/tianji_m6_s/dual_tianji.urdf`
#   - `src/robot_sim/scenes/spec.py` (`tabletop_scene`)

TIANJI_RIG_ROBOT_WORLD_XYZ_M = (0.0, -0.58, 0.0)
TIANJI_RIG_ROBOT_WORLD_RPY_RAD = (0.0, 0.0, -1.5707963267948966)
TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_XYZ_M = (0.25, -0.25, 0.0)
TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_RPY_RAD = (0.0, 0.0, 0.0)

TIANJI_RIG_SUPPORT_COLUMN: dict[str, tuple[float, float, float]] = {
    "center_m": (-0.253, 0.253, 0.75),
    "size_m": (0.1, 0.1, 1.5),
}
TIANJI_RIG_SUPPORT_FOOT: dict[str, tuple[float, float, float]] = {
    "center_m": (-0.253, 0.253, 0.015),
    "size_m": (0.4, 0.45, 0.03),
}

TIANJI_RIG_ARM_MOUNTS: dict[str, dict[str, tuple[float, float, float]]] = {
    "left": {
        "xyz_m": (-0.253, 0.203, 1.23),
        "rpy_rad": (+1.57079633, -1.57079633, 0.0),
    },
    "right": {
        "xyz_m": (-0.253, 0.303, 1.23),
        "rpy_rad": (-1.57079633, -1.57079633, 0.0),
    },
}

TIANJI_RIG_TABLETOP: dict[str, Any] = {
    "center_m": (0.0, 0.0, 0.725),
    "size_m": (1.2, 0.8, 0.05),
    "top_z_m": 0.750,
}

# Natural elbow-out side-mount initial postures from `rig.json`
TIANJI_RIG_INITIAL_ARM_Q_RAD: dict[str, np.ndarray] = {
    "left": np.array([-0.122112, 0.747619, 1.663147, -1.886192, 0.971841, 0.34556, -0.362129], dtype=np.float64),
    "right": np.array([0.249461, 1.088797, -1.915574, -1.895042, -1.185585, 0.452673, 0.385747], dtype=np.float64),
}

# Verified ergonomic birch-board placement on the `tabletop_scene` table (z_top = 0.750 m).
# Board yaw = +90 deg aligns board +X with world +Y (forward away from the column at y = -0.577 m).
DEFAULT_BOARD_IN_WORLD_XYZ_M: dict[str, tuple[float, float, float]] = {
    "left": (-0.28, -0.06, 0.750),
    "right": (+0.28, -0.06, 0.750),
}
DEFAULT_BOARD_IN_WORLD_RPY_DEG: dict[str, tuple[float, float, float]] = {
    "left": (0.0, 0.0, 90.0),
    "right": (0.0, 0.0, 90.0),
}


# ==============================================================================
# Exact Physical Mounting Transforms (`robot-sim-platform` + `A3.2_v1.2`)
# ==============================================================================

# Exact `T_link7_from_sdk_flange` from `robot-sim-platform/assets/embodiments/tianji_a32/mount_evidence.json`
T_LINK7_FROM_SDK_FLANGE = np.array([
    [1.101962880197985e-05, -0.9999999999325382, -3.6731646259767147e-06, -2.6887822902425342e-06],
    [1.4692779935038343e-05, 3.673326534784219e-06, -0.9999999998853148, -0.09499999998456454],
    [0.9999999998313451, 1.1019574831716544e-05, 1.4692820412742017e-05, 1.3958347642443526e-06],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

# Exact `T_sdk_flange_from_1204_base` from `mount_evidence.json` (SDK flange -> legacy 1204 `base_link`)
T_SDK_FLANGE_FROM_1204_BASE: dict[str, np.ndarray] = {
    "left": np.array([
        [0.9999508717297919, 0.0019799674875182493, 0.009712561741250198, -0.014311507931936033],
        [-0.001982122745766157, 0.9999980130606497, 0.00021228323861929299, -0.003963581597974321],
        [-0.009712122129068407, -0.00023152429905768195, 0.9999528094266495, 0.026269456769499037],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
    "right": np.array([
        [0.9999508717297917, -0.0019799674875173937, 0.00971256174124769, -0.014311507931935814],
        [0.0019821227457655103, 0.9999980130606497, -0.00021228323862021496, 0.00396358159797442],
        [-0.009712122129066214, 0.00023152429905875127, 0.9999528094266494, 0.026269456769498996],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
}

# Exact rigid translation from legacy `1204` `base_link` -> official `A3.2_v1.2` `palm_link`
# (verified to 2e-16 rotation error across all 5 MCP/thumb-base carriers in both left and right URDFs).
# Equivalently, `T_v12_palm_from_1204_base` is `[-13.5252, -/+4.0102, +3.9990] mm`.
V12_OFFSET_FROM_1204_BASE_M: dict[str, np.ndarray] = {
    "left": np.array([0.0135252, +0.0040102, -0.0039990], dtype=np.float64),
    "right": np.array([0.0135252, -0.0040102, -0.0039990], dtype=np.float64),
}


def _make_translation_se3(xyz_m: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = np.asarray(xyz_m, dtype=np.float64).reshape(3)
    return t


T_1204_BASE_FROM_V12_PALM: dict[str, np.ndarray] = {
    side: _make_translation_se3(V12_OFFSET_FROM_1204_BASE_M[side])
    for side in VALID_HAND_SIDES
}

# Exact composed `T_sdk_flange_from_v12_palm = T_sdk_flange_from_1204_base @ T_1204_base_from_v12_palm`
# Result: Left xyz ≈ [-0.818, +0.019, +22.138] mm, Right xyz ≈ [-0.818, -0.019, +22.138] mm.
T_SDK_FLANGE_FROM_V12_PALM: dict[str, np.ndarray] = {
    side: (T_SDK_FLANGE_FROM_1204_BASE[side] @ T_1204_BASE_FROM_V12_PALM[side])
    for side in VALID_HAND_SIDES
}

MOUNT_CALIBRATION_PROVENANCE: dict[str, dict[str, Any]] = {
    "left": {
        "status": "model_registered_historical_inferred_hardware_unverified",
        "physical_calibration_verified": False,
        "source": "AGIMani/robot-sim-platform mount_evidence.json + A3.2_v1.2 URDF MCP delta",
        "note": (
            "Flange -> A3.2_v1.2 palm_link transform is mathematically exact relative to robot-sim-platform "
            "mount_evidence.json, whose historical flange clocking is inferred and not physically re-measured "
            "on A3.2_v1.2. Verify clocking & Z-height with --align-only before enabling screwing."
        ),
    },
    "right": {
        "status": "simulation_mirror_hardware_unverified",
        "physical_calibration_verified": False,
        "source": "AGIMani/robot-sim-platform mount_evidence.json (mirror) + A3.2_v1.2 URDF MCP delta",
        "note": (
            "Right-arm adapter mount is a simulation mirror AND upstream a3.2-tianji-arm-hand-control only "
            "field-verified Arm A (left arm). Measure flange clocking and verify Arm B config before live use."
        ),
    },
}


class TianjiSafetyAbortError(RuntimeError):
    """Raised on Tianji arm E-stop, limit breach, workspace violation, or hardware interlock failure."""


class TianjiSDKUnavailableError(RuntimeError):
    """Raised when `TIANJI_SDK_ROOT` / upstream `.so` binaries are missing or incompatible with OS/arch."""


# ==============================================================================
# Pure-NumPy SE(3) & Orientation Math (Zero SciPy / Zero MuJoCo Required)
# ==============================================================================

def rpy_to_rotmat(rpy_rad: Sequence[float] | np.ndarray) -> np.ndarray:
    """Intrinsic ZYX / extrinsic XYZ Euler angles `(roll, pitch, yaw)` in radians -> 3x3 rotation matrix."""
    r, p, y = (float(v) for v in np.asarray(rpy_rad, dtype=np.float64).reshape(3))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def rotmat_to_rpy(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> extrinsic XYZ Euler angles `(roll, pitch, yaw)` in radians."""
    Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
    sy = -float(Rm[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(float(Rm[2, 1]), float(Rm[2, 2]))
        yaw = math.atan2(float(Rm[1, 0]), float(Rm[0, 0]))
    else:
        roll = math.atan2(-float(Rm[1, 2]), float(Rm[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def quat_wxyz_to_rotmat(q_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Unit quaternion `(w, x, y, z)` -> 3x3 rotation matrix."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not (math.isfinite(n) and n > 1e-12):
        raise ValueError(f"Invalid quaternion {q_wxyz!r}")
    w, x, y, z = (q / n).tolist()
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def pose_xyz_rpy_to_se3(
    xyz_m: Sequence[float] | np.ndarray,
    rpy_rad: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Build a 4x4 SE(3) homogeneous matrix from position (m) and extrinsic XYZ RPY (rad)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_rotmat(rpy_rad)
    T[:3, 3] = np.asarray(xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(T).all():
        raise ValueError("Non-finite SE(3) pose")
    return T


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a 4x4 SE(3) homogeneous transform."""
    Tm = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = Tm[:3, :3]
    p = Tm[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ p)
    return out


def se3_to_xyz_rpy(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose 4x4 SE(3) into `(xyz_m[3], rpy_rad[3])`."""
    Tm = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return Tm[:3, 3].copy(), rotmat_to_rpy(Tm[:3, :3])


def se3_m_to_mm(T_m: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) transform with meter translation to MARVIN SDK millimeter translation."""
    out = np.asarray(T_m, dtype=np.float64).reshape(4, 4).copy()
    out[:3, 3] *= 1000.0
    return out


def se3_mm_to_m(T_mm: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) transform with MARVIN SDK millimeter translation to meters."""
    out = np.asarray(T_mm, dtype=np.float64).reshape(4, 4).copy()
    out[:3, 3] *= 0.001
    return out


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angular error in degrees between two 3x3 rotation matrices."""
    dR = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))
    return math.degrees(math.acos(tr))


def _interp_rotmat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Pure-NumPy geodesic SO(3) interpolation from R0 to R1 at alpha in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    R0m = np.asarray(R0, dtype=np.float64).reshape(3, 3)
    R1m = np.asarray(R1, dtype=np.float64).reshape(3, 3)
    if a <= 0.0:
        return R0m.copy()
    if a >= 1.0:
        return R1m.copy()
    dR = R0m.T @ R1m
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))
    theta = math.acos(tr)
    if theta < 1e-10:
        return R0m.copy()
    if abs(math.pi - theta) > 1e-5:
        s = 2.0 * math.sin(theta)
        axis = np.array([
            float(dR[2, 1] - dR[1, 2]) / s,
            float(dR[0, 2] - dR[2, 0]) / s,
            float(dR[1, 0] - dR[0, 1]) / s,
        ], dtype=np.float64)
    else:
        # 180-degree fallback: extract unit eigenvector for eigenvalue +1 of symmetric (dR + I) / 2
        sym = 0.5 * (dR + np.eye(3, dtype=np.float64))
        col_norms = np.linalg.norm(sym, axis=0)
        axis = sym[:, int(np.argmax(col_norms))]
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-12:
        return R0m.copy()
    axis = axis / nrm
    ang = a * theta
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    R_step = np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    return R0m @ R_step


def require_bundle_hand_pose(
    cfg: Mapping[str, Any],
    *,
    context: str = "",
) -> tuple[list[float], list[float]]:
    """Fail closed unless deploy_config.json specifies valid nominal palm pos/quat in knob frame."""
    prefix = f"[{context}] " if context else ""
    missing = [k for k in ("hand_position_in_knob_frame_m", "hand_quaternion_wxyz") if k not in cfg or cfg[k] is None]
    if missing:
        raise ValueError(
            f"{prefix}Bundle deploy_config.json is missing required nominal palm pose key(s): {missing}. "
            "Refusing to fall back to hardcoded [0, 0, 0.12] / [1, 0, 0, 0] for real-arm alignment."
        )
    raw_pos = cfg["hand_position_in_knob_frame_m"]
    raw_quat = cfg["hand_quaternion_wxyz"]
    if not isinstance(raw_pos, (list, tuple, np.ndarray)) or len(raw_pos) != 3:
        raise ValueError(f"{prefix}Invalid hand_position_in_knob_frame_m={raw_pos!r}; expected 3 floats")
    if not isinstance(raw_quat, (list, tuple, np.ndarray)) or len(raw_quat) != 4:
        raise ValueError(f"{prefix}Invalid hand_quaternion_wxyz={raw_quat!r}; expected 4 floats")
    if any(isinstance(v, (bool, np.bool_)) for v in raw_pos) or any(isinstance(v, (bool, np.bool_)) for v in raw_quat):
        raise ValueError(f"{prefix}Boolean value found in hand_position_in_knob_frame_m / hand_quaternion_wxyz")
    pos = [float(v) for v in raw_pos]
    quat = [float(v) for v in raw_quat]
    if not all(math.isfinite(v) for v in pos) or not all(math.isfinite(v) for v in quat):
        raise ValueError(f"{prefix}Non-finite value in hand_position_in_knob_frame_m / hand_quaternion_wxyz")
    q_norm = math.sqrt(sum(v * v for v in quat))
    if not (math.isfinite(q_norm) and q_norm > 1e-6):
        raise ValueError(f"{prefix}Degenerate hand_quaternion_wxyz={quat!r} (norm={q_norm})")
    return pos, quat


def get_flange_from_palm_transform(
    hand_side: str,
    *,
    hand_model: str = A3_HAND_MODEL_V12,
    extra_offset_xyz_m: Sequence[float] | None = None,
    extra_offset_rpy_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Return exact `T_sdk_flange_from_hand_root` (4x4, meters) for `A3.2_v1.2` or legacy `1204`."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    if hand_model in (A3_HAND_MODEL_V12, "a32_v1.2", "v1.2"):
        base_T = T_SDK_FLANGE_FROM_V12_PALM[hand_side].copy()
    elif hand_model in (A3_HAND_MODEL_LEGACY, "1204"):
        base_T = T_SDK_FLANGE_FROM_1204_BASE[hand_side].copy()
    else:
        raise ValueError(f"Unsupported hand_model={hand_model!r}")
    if extra_offset_xyz_m is not None or extra_offset_rpy_rad is not None:
        xyz = extra_offset_xyz_m if extra_offset_xyz_m is not None else (0.0, 0.0, 0.0)
        rpy = extra_offset_rpy_rad if extra_offset_rpy_rad is not None else (0.0, 0.0, 0.0)
        base_T = base_T @ pose_xyz_rpy_to_se3(xyz, rpy)
    return base_T


def palm_pose_to_flange_pose(
    T_base_palm: np.ndarray,
    hand_side: str,
    *,
    hand_model: str = A3_HAND_MODEL_V12,
    T_flange_from_palm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute required Tianji SDK flange pose `T_base_flange` to place `palm_link` at `T_base_palm`."""
    T_fp = (
        np.asarray(T_flange_from_palm, dtype=np.float64).reshape(4, 4)
        if T_flange_from_palm is not None
        else get_flange_from_palm_transform(hand_side, hand_model=hand_model)
    )
    return np.asarray(T_base_palm, dtype=np.float64).reshape(4, 4) @ se3_inverse(T_fp)


def flange_pose_to_palm_pose(
    T_base_flange: np.ndarray,
    hand_side: str,
    *,
    hand_model: str = A3_HAND_MODEL_V12,
    T_flange_from_palm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute resulting A3.2 `palm_link` pose `T_base_palm` from Tianji SDK flange pose `T_base_flange`."""
    T_fp = (
        np.asarray(T_flange_from_palm, dtype=np.float64).reshape(4, 4)
        if T_flange_from_palm is not None
        else get_flange_from_palm_transform(hand_side, hand_model=hand_model)
    )
    return np.asarray(T_base_flange, dtype=np.float64).reshape(4, 4) @ T_fp


def apply_palm_orientation_adjustment(
    T_base_palm: np.ndarray,
    orient_rpy_deg: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Rotate a target palm pose about the palm origin by local `(roll, pitch, yaw)` in degrees."""
    dR = rpy_to_rotmat(np.deg2rad(np.asarray(orient_rpy_deg, dtype=np.float64).reshape(3)))
    out = np.asarray(T_base_palm, dtype=np.float64).reshape(4, 4).copy()
    out[:3, :3] = out[:3, :3] @ dR
    return out


def get_world_from_arm_base_transform(hand_side: str) -> np.ndarray:
    """Return exact `T_world_from_arm_base` (4x4, m) for the `robot-sim-platform` column side-mount."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    T_w_root = pose_xyz_rpy_to_se3(TIANJI_RIG_ROBOT_WORLD_XYZ_M, TIANJI_RIG_ROBOT_WORLD_RPY_RAD)
    T_root_bstl = pose_xyz_rpy_to_se3(
        TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_XYZ_M,
        TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_RPY_RAD,
    )
    mount = TIANJI_RIG_ARM_MOUNTS[hand_side]
    T_bstl_arm = pose_xyz_rpy_to_se3(mount["xyz_m"], mount["rpy_rad"])
    return T_w_root @ T_root_bstl @ T_bstl_arm


def compute_board_in_arm_base_from_world(
    hand_side: str,
    *,
    board_world_xyz_m: Sequence[float] | np.ndarray | None = None,
    board_world_rpy_deg: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map a world-frame tabletop birch board pose into MARVIN arm local base frame (`Base_L`/`Base_R`).

    Because MARVIN `fx_kine` FK/IK operates strictly in the arm's own local base frame (`Base_L`/`Base_R`),
    a column side-mounted arm (`rpy = [+/-pi/2, -pi/2, 0]` on `base_stl`) sees the horizontal tabletop rotated
    by ~90 deg in arm base coordinates. Returns `(xyz_m[3], rpy_deg[3], T_arm_base_from_board[4,4])`.
    """
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    b_xyz = DEFAULT_BOARD_IN_WORLD_XYZ_M[hand_side] if board_world_xyz_m is None else board_world_xyz_m
    b_rpy = DEFAULT_BOARD_IN_WORLD_RPY_DEG[hand_side] if board_world_rpy_deg is None else board_world_rpy_deg
    T_world_board = pose_xyz_rpy_to_se3(b_xyz, np.deg2rad(np.asarray(b_rpy, dtype=np.float64)))
    T_world_arm = get_world_from_arm_base_transform(hand_side)
    T_arm_board = se3_inverse(T_world_arm) @ T_world_board
    xyz_m, rpy_rad = se3_to_xyz_rpy(T_arm_board)
    return xyz_m, np.rad2deg(rpy_rad), T_arm_board


def default_board_pose_in_arm_base(hand_side: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return `(board_origin_xyz_m, board_rpy_deg)` in MARVIN local arm base frame for the column side-mount."""
    xyz_m, rpy_deg, _ = compute_board_in_arm_base_from_world(hand_side)
    return (
        (round(float(xyz_m[0]), 6), round(float(xyz_m[1]), 6), round(float(xyz_m[2]), 6)),
        (round(float(rpy_deg[0]), 4), round(float(rpy_deg[1]), 4), round(float(rpy_deg[2]), 4)),
    )


def calibrate_board_from_3_points(
    p_c00_arm_m: Sequence[float] | np.ndarray,
    p_c30_arm_m: Sequence[float] | np.ndarray,
    p_c04_arm_m: Sequence[float] | np.ndarray,
    *,
    c00_board_xy_m: Sequence[float] = (-0.084, -0.124),
    c30_board_xy_m: Sequence[float] = (+0.084, -0.124),
    c04_board_xy_m: Sequence[float] = (-0.084, +0.124),
    hand_side: str | None = None,
    expected_up_in_arm_base: Sequence[float] | np.ndarray | None = None,
    max_non_orthogonality: float = 0.25,
    edge_length_tol_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover exact `T_arm_base_from_board` directly from 3 measured MARVIN arm-base FK corner points.

    Measured in the MARVIN arm's own local base frame (`Base_L`/`Base_R`), this 3-point calibration yields
    `(board_origin_xyz_m[3], board_rpy_deg[3], T_arm_base_from_board[4,4])` for live deployment and enforces:
      1. Non-degenerate edge lengths matching the nominal corner spacing within `edge_length_tol_ratio`.
      2. Corner orthogonality (`|dot(ex_raw, ey_raw)| < max_non_orthogonality`, default `< 0.25`).
      3. Strictly upward board normal (`dot(ez, expected_up) > 0.5`), rejecting swapped corner orderings
         such as `(p00, p04, p30)` whose inverted `-Z_world` normal would drive `retract_safe()` into the table!
    """
    p00 = np.asarray(p_c00_arm_m, dtype=np.float64).reshape(3)
    p30 = np.asarray(p_c30_arm_m, dtype=np.float64).reshape(3)
    p04 = np.asarray(p_c04_arm_m, dtype=np.float64).reshape(3)
    if not (np.isfinite(p00).all() and np.isfinite(p30).all() and np.isfinite(p04).all()):
        raise ValueError("Non-finite 3-point calibration coordinates")

    if expected_up_in_arm_base is not None:
        up = np.asarray(expected_up_in_arm_base, dtype=np.float64).reshape(3)
        up_norm = float(np.linalg.norm(up))
        if not np.isfinite(up).all() or up_norm < 1e-6:
            raise ValueError(f"Invalid expected_up_in_arm_base={expected_up_in_arm_base!r}")
        expected_up = up / up_norm
    else:
        eff_side = "left" if hand_side is None else hand_side
        if eff_side not in VALID_HAND_SIDES:
            raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
        T_world_arm = get_world_from_arm_base_transform(eff_side)
        expected_up = T_world_arm[:3, :3].T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        expected_up = expected_up / float(np.linalg.norm(expected_up))

    x00, y00 = float(c00_board_xy_m[0]), float(c00_board_xy_m[1])
    x30, y30 = float(c30_board_xy_m[0]), float(c30_board_xy_m[1])
    x04, y04 = float(c04_board_xy_m[0]), float(c04_board_xy_m[1])
    exp_nx = math.hypot(x30 - x00, y30 - y00)
    exp_ny = math.hypot(x04 - x00, y04 - y00)
    if not (math.isfinite(exp_nx) and math.isfinite(exp_ny)) or exp_nx < 1e-3 or exp_ny < 1e-3:
        raise ValueError("Degenerate nominal board corner coordinates")

    vx = p30 - p00
    nx = float(np.linalg.norm(vx))
    if nx < 1e-2:
        raise ValueError(
            f"Degenerate 3-point calibration: edge (0,0)->(3,0) too short ({nx:.4f} m, expected ~{exp_nx:.4f} m)"
        )
    ex = vx / nx

    vy_raw = p04 - p00
    ny_raw = float(np.linalg.norm(vy_raw))
    if ny_raw < 1e-2:
        raise ValueError(
            f"Degenerate 3-point calibration: edge (0,0)->(0,4) too short ({ny_raw:.4f} m, expected ~{exp_ny:.4f} m)"
        )
    ey_raw = vy_raw / ny_raw
    cos_xy = abs(float(np.dot(ex, ey_raw)))
    if cos_xy >= float(max_non_orthogonality):
        raise ValueError(
            f"Non-orthogonal or collinear 3-point calibration: |dot(ex, ey_raw)|={cos_xy:.4f} >= {max_non_orthogonality:.2f} "
            "(check corner points p_c00, p_c30, p_c04)"
        )

    vy_orth = vy_raw - float(np.dot(vy_raw, ex)) * ex
    ny = float(np.linalg.norm(vy_orth))
    if ny < 1e-4:
        raise ValueError("Degenerate 3-point calibration: 3 corner points are collinear")
    ey = vy_orth / ny
    ez = np.cross(ex, ey)
    ez = ez / float(np.linalg.norm(ez))

    up_dot = float(np.dot(ez, expected_up))
    if up_dot <= 0.5:
        raise ValueError(
            f"Inverted or non-upward 3-point board normal: dot(ez, expected_up)={up_dot:.4f} <= 0.5; "
            "check corner ordering (p_c00, p_c30, p_c04) so board +Z points UP away from the tabletop!"
        )

    if abs(nx - exp_nx) / exp_nx > float(edge_length_tol_ratio):
        raise ValueError(
            f"3-point calibration edge (0,0)->(3,0) length mismatch: measured {nx:.4f} m vs expected {exp_nx:.4f} m "
            "(check corner ordering p_c00, p_c30, p_c04)"
        )
    if abs(ny_raw - exp_ny) / exp_ny > float(edge_length_tol_ratio):
        raise ValueError(
            f"3-point calibration edge (0,0)->(0,4) length mismatch: measured {ny_raw:.4f} m vs expected {exp_ny:.4f} m "
            "(check corner ordering p_c00, p_c30, p_c04)"
        )

    R_arm_board = np.column_stack([ex, ey, ez])
    # Average origin estimate across all 3 points for minimal measurement noise
    o00 = p00 - R_arm_board @ np.array([x00, y00, 0.0])
    o30 = p30 - R_arm_board @ np.array([x30, y30, 0.0])
    o04 = p04 - R_arm_board @ np.array([x04, y04, 0.0])
    origin_m = (o00 + o30 + o04) / 3.0

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_arm_board
    T[:3, 3] = origin_m
    xyz_m, rpy_rad = se3_to_xyz_rpy(T)
    return xyz_m, np.rad2deg(rpy_rad), T


def compute_board_hole_palm_se3(
    *,
    board_origin_xyz_m: Sequence[float] | np.ndarray,
    board_rpy_deg: Sequence[float] | np.ndarray,
    hole_xy_m: Sequence[float] | np.ndarray,
    z_lift_m: float,
    nominal_palm_in_knob_xyz_m: Sequence[float] | np.ndarray,
    nominal_palm_quat_wxyz: Sequence[float] | np.ndarray,
    orient_rpy_deg: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Compute target A3.2 `palm_link` SE(3) in Tianji arm base frame for a board hole `(hx, hy, z_lift)`."""
    T_base_board = pose_xyz_rpy_to_se3(board_origin_xyz_m, np.deg2rad(np.asarray(board_rpy_deg, dtype=np.float64)))
    hx, hy = float(hole_xy_m[0]), float(hole_xy_m[1])
    T_board_hole = pose_xyz_rpy_to_se3([hx, hy, float(z_lift_m)], [0.0, 0.0, 0.0])

    T_hole_palm = np.eye(4, dtype=np.float64)
    T_hole_palm[:3, :3] = quat_wxyz_to_rotmat(nominal_palm_quat_wxyz)
    T_hole_palm[:3, 3] = np.asarray(nominal_palm_in_knob_xyz_m, dtype=np.float64).reshape(3)
    T_hole_palm = apply_palm_orientation_adjustment(T_hole_palm, orient_rpy_deg)
    return T_base_board @ T_board_hole @ T_hole_palm


# ==============================================================================
# MARVIN M6-CCS Joint Limits, J6-J7 Coupling & Quintic Trajectory Guards
# ==============================================================================

def check_j6_j7_coupling(q6_deg: float, q7_deg: float, *, margin_deg: float = 1.0) -> tuple[bool, float]:
    """Check Pilot-CCS wrist J6-J7 self-interference envelope (`ccs_m6_40.MvKDCfg` BD curve).

    Returns `(is_valid, max_allowed_abs_q7_deg)`.
    """
    max_q7 = min(90.0, max(0.0, TIANJI_CCS_J6_J7_INTERCEPT_DEG - TIANJI_CCS_J6_J7_SLOPE * abs(float(q6_deg)) - float(margin_deg)))
    return abs(float(q7_deg)) <= max_q7 + 1e-6, max_q7


def check_tianji_joint_limits_deg(
    q7_deg: Sequence[float] | np.ndarray,
    *,
    margin_deg: float = 0.0,
    check_coupling: bool = True,
) -> list[str]:
    """Return list of MARVIN M6-CCS joint limit or J6-J7 coupling violation strings (empty if valid)."""
    q = np.asarray(q7_deg, dtype=np.float64).reshape(7)
    if not np.isfinite(q).all():
        return ["non-finite Tianji joint angles"]
    errs: list[str] = []
    lo = TIANJI_M6S_LOWER_DEG_7 + float(margin_deg)
    hi = TIANJI_M6S_UPPER_DEG_7 - float(margin_deg)
    for idx in range(7):
        if q[idx] < lo[idx] - 1e-6 or q[idx] > hi[idx] + 1e-6:
            errs.append(f"J{idx + 1}={q[idx]:.2f} deg outside [{lo[idx]:.1f}, {hi[idx]:.1f}] deg")
    if check_coupling:
        ok, max_q7 = check_j6_j7_coupling(float(q[5]), float(q[6]), margin_deg=max(0.5, margin_deg))
        if not ok:
            errs.append(
                f"CCS J6-J7 coupling violation: J6={q[5]:.2f} deg, |J7|={abs(q[6]):.2f} deg > {max_q7:.2f} deg"
            )
    return errs


def plan_quintic_joint_trajectory_deg(
    q_start_deg: Sequence[float] | np.ndarray,
    q_goal_deg: Sequence[float] | np.ndarray,
    *,
    dt: float = 1.0 / DEFAULT_CONTROL_HZ,
    max_vel_deg_s: float = DEFAULT_SAFE_VEL_DEG_S,
    max_acc_deg_s2: float = DEFAULT_SAFE_ACC_DEG_S2,
    min_duration_s: float = 0.20,
) -> np.ndarray:
    """Plan a C2 minimum-jerk quintic joint trajectory (N, 7) in degrees respecting speed & accel caps."""
    q0 = np.asarray(q_start_deg, dtype=np.float64).reshape(7)
    q1 = np.asarray(q_goal_deg, dtype=np.float64).reshape(7)
    if not (np.isfinite(q0).all() and np.isfinite(q1).all()):
        raise TianjiSafetyAbortError("Non-finite joint endpoints in quintic trajectory planner")
    if dt <= 0.0 or max_vel_deg_s <= 0.0 or max_acc_deg_s2 <= 0.0:
        raise ValueError("dt, max_vel_deg_s, and max_acc_deg_s2 must be strictly positive")

    dq = q1 - q0
    max_dq = float(np.max(np.abs(dq)))
    if max_dq < 1e-6:
        return q1[None, :].copy()

    # Quintic peak velocity = 1.875 * |dq| / T, peak accel = (10 / sqrt(3)) * |dq| / T^2 ≈ 5.7735 * |dq| / T^2
    t_vel = 1.875 * max_dq / float(max_vel_deg_s)
    t_acc = math.sqrt(5.7735026919 * max_dq / float(max_acc_deg_s2))
    dur = max(float(min_duration_s), t_vel, t_acc)
    n_steps = max(2, int(math.ceil(dur / float(dt))))
    s = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)[1:]
    blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    traj = q0[None, :] + blend[:, None] * dq[None, :]
    traj[-1] = q1
    return traj


# ==============================================================================
# Dynamic Upstream SDK Discovery & Probing (`TIANJI_SDK_ROOT`)
# ==============================================================================

def resolve_tianji_sdk_root(sdk_root: Path | str | None = None) -> Path | None:
    """Resolve `AGIMani/a3.2-tianji-arm-hand-control` checkout from arg or `TIANJI_SDK_ROOT` env var."""
    raw = sdk_root if sdk_root is not None else os.environ.get("TIANJI_SDK_ROOT")
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def probe_tianji_sdk_environment(sdk_root: Path | str | None = None) -> dict[str, Any]:
    """Non-destructive preflight probe of OS/arch and `TIANJI_SDK_ROOT` contents (never loads `.so`)."""
    sys_name = platform.system()
    arch = platform.machine()
    os_ok = sys_name == "Linux"
    arch_ok = arch in ("x86_64", "amd64")
    root = resolve_tianji_sdk_root(sdk_root)

    checks: dict[str, Any] = {
        "os": sys_name,
        "arch": arch,
        "os_arch_supported": bool(os_ok and arch_ok),
        "sdk_root": str(root) if root is not None else None,
        "sdk_root_exists": bool(root is not None and root.is_dir()),
        "files_present": {},
        "missing_files": [],
        "ready_for_live_sdk": False,
        "issues": [],
    }
    if not os_ok:
        checks["issues"].append(f"Upstream MARVIN .so binaries require Linux (detected {sys_name})")
    if not arch_ok:
        checks["issues"].append(f"Upstream MARVIN .so binaries require x86-64 (detected {arch})")
    if root is None:
        checks["issues"].append(
            "TIANJI_SDK_ROOT not set and --tianji-sdk-root not provided; clone AGIMani/a3.2-tianji-arm-hand-control locally"
        )
        return checks
    if not root.is_dir():
        checks["issues"].append(f"TIANJI_SDK_ROOT directory does not exist: {root}")
        return checks

    required = (
        "tianji_sdk/fx_robot.py",
        "tianji_sdk/fx_kine.py",
        "tianji_sdk/libMarvinSDK.so",
        "tianji_sdk/libKine.so",
        "tianji_sdk/config/ccs_m6_40.MvKDCfg",
        "tianji_left_arm/kinematics.py",
    )
    for rel in required:
        ok = (root / rel).is_file()
        checks["files_present"][rel] = ok
        if not ok:
            checks["missing_files"].append(rel)
    if checks["missing_files"]:
        checks["issues"].append(f"Missing required upstream Tianji SDK files: {checks['missing_files']}")
    checks["ready_for_live_sdk"] = bool(checks["os_arch_supported"] and not checks["missing_files"])
    return checks


def load_tianji_sdk_modules(sdk_root: Path | str | None = None) -> tuple[Any, Any, Path]:
    """Dynamically import `tianji_sdk.fx_robot` and `tianji_sdk.fx_kine` from `TIANJI_SDK_ROOT`."""
    probe = probe_tianji_sdk_environment(sdk_root)
    if not probe["ready_for_live_sdk"]:
        raise TianjiSDKUnavailableError(
            "Cannot load upstream Tianji MARVIN SDK: " + "; ".join(probe["issues"])
        )
    root = Path(probe["sdk_root"])
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    import importlib

    fx_robot = importlib.import_module("tianji_sdk.fx_robot")
    fx_kine = importlib.import_module("tianji_sdk.fx_kine")
    cfg_path = root / TIANJI_DEFAULT_CFG_REL
    return fx_robot, fx_kine, cfg_path


# ==============================================================================
# Tianji MARVIN Live Arm Adapter (Implements Multi-Screw ArmHandoffInterface)
# ==============================================================================

@dataclass(frozen=True)
class TianjiWorkspaceBounds:
    """Safe Cartesian workspace limits in Tianji arm local base frame (meters) + optional board-Z floor guard.

    Note: On a column side-mounted arm (`rpy = [+/-90, -90, 0] deg`), MARVIN's arm local base `+Z` is
    HORIZONTAL (along J1 out of the column), NOT world vertical! Therefore:
      - `max_reach_m` enforces the rotation-invariant spherical reach cap (`<= 0.696 m`).
      - `min_flange_z_m` / `max_flange_z_m` bound arm local base Z (default `[-0.696, +0.696] m`).
      - `min_board_flange_z_m` (when set) enforces strict height clearance above the birch board / tabletop
        surface in the **board frame**, independent of arm mounting orientation!
    """

    max_reach_m: float = DEFAULT_MAX_REACH_M
    min_flange_z_m: float = -DEFAULT_MAX_REACH_M
    max_flange_z_m: float = DEFAULT_MAX_REACH_M
    min_board_flange_z_m: float | None = DEFAULT_MIN_BOARD_FLANGE_Z_M
    min_world_tabletop_clearance_m: float | None = None
    world_tabletop_z_m: float = float(TIANJI_RIG_TABLETOP["top_z_m"])

    @classmethod
    def for_tool(
        cls,
        *,
        tool_length_m: float = 0.0,
        fixture_height_m: float = 0.0,
        grip_overlap_m: float = 0.0,
        max_reach_m: float = DEFAULT_MAX_REACH_M,
        min_world_tabletop_clearance_m: float | None = None,
        world_tabletop_z_m: float = float(TIANJI_RIG_TABLETOP["top_z_m"]),
    ) -> "TianjiWorkspaceBounds":
        """Build workspace bounds with dynamic tool-length-aware tabletop flange floor guard."""
        floor_z = compute_min_board_flange_z_m(
            tool_length_m=tool_length_m,
            fixture_height_m=fixture_height_m,
            grip_overlap_m=grip_overlap_m,
        )
        return cls(
            max_reach_m=float(max_reach_m),
            min_flange_z_m=-float(max_reach_m),
            max_flange_z_m=float(max_reach_m),
            min_board_flange_z_m=floor_z,
            min_world_tabletop_clearance_m=min_world_tabletop_clearance_m,
            world_tabletop_z_m=float(world_tabletop_z_m),
        )

    def check_flange_xyz(self, xyz_m: Sequence[float] | np.ndarray) -> None:
        p = np.asarray(xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(p).all():
            raise TianjiSafetyAbortError(f"Non-finite flange position {xyz_m!r}")
        r = float(np.linalg.norm(p))
        if r > self.max_reach_m + 1e-6:
            raise TianjiSafetyAbortError(
                f"Flange target {np.round(p, 4).tolist()} exceeds M6-CCS max reach {self.max_reach_m:.3f} m (r={r:.3f} m)"
            )
        if p[2] < self.min_flange_z_m or p[2] > self.max_flange_z_m:
            raise TianjiSafetyAbortError(
                f"Flange target arm-base Z={p[2]:.4f} m outside safe Z bounds [{self.min_flange_z_m:.3f}, {self.max_flange_z_m:.3f}] m"
            )

    def check_flange_in_board_frame(
        self,
        T_base_flange_m: np.ndarray,
        T_base_board_m: np.ndarray,
    ) -> None:
        if self.min_board_flange_z_m is None:
            return
        T_board_flange = se3_inverse(T_base_board_m) @ np.asarray(T_base_flange_m, dtype=np.float64).reshape(4, 4)
        z_board = float(T_board_flange[2, 3])
        if not math.isfinite(z_board) or z_board < float(self.min_board_flange_z_m) - 1e-6:
            raise TianjiSafetyAbortError(
                f"Flange target board-frame Z={z_board:.4f} m breaches tabletop floor guard "
                f"min_board_flange_z_m={self.min_board_flange_z_m:.4f} m"
            )

    def check_flange_in_world_tabletop(
        self,
        T_base_flange_m: np.ndarray,
        hand_side: str,
    ) -> None:
        """Enforce physical world-frame flange clearance above rig tabletop (`z_world - world_tabletop_z_m >= clearance`)."""
        if self.min_world_tabletop_clearance_m is None:
            return
        T_w_flange = get_world_from_arm_base_transform(hand_side) @ np.asarray(T_base_flange_m, dtype=np.float64).reshape(4, 4)
        z_world = float(T_w_flange[2, 3])
        z_clear = z_world - float(self.world_tabletop_z_m)
        if not math.isfinite(z_clear) or z_clear < float(self.min_world_tabletop_clearance_m) - 1e-6:
            raise TianjiSafetyAbortError(
                f"Flange physical world tabletop clearance {z_clear:.4f} m (z_world={z_world:.4f} m, "
                f"tabletop={self.world_tabletop_z_m:.3f} m) breaches world floor guard "
                f"min_world_tabletop_clearance_m={self.min_world_tabletop_clearance_m:.4f} m"
            )


class TianjiMarvinArmAdapter:
    """Production Tianji MARVIN M6-CCS 7-DoF arm adapter for single-screw & multi-screw real deployment.

    Compatible with `a32_multi_knob.deploy_real_multi_screw.ArmHandoffInterface` (`current_xyz_m`,
    `is_locked`, `lock_for_tightening`, `move_to_waypoint`) AND supports single-screw wrist alignment,
    orientation nudging, rigid hold during 50 Hz finger screwing, and safe retraction.
    """

    def __init__(
        self,
        *,
        ip: str | None = None,
        hand_side: str = "left",
        hand_model: str = A3_HAND_MODEL_V12,
        sdk_root: Path | str | None = None,
        board_origin_xyz_m: Sequence[float] | None = None,
        board_rpy_deg: Sequence[float] | None = None,
        nominal_palm_in_knob_xyz_m: Sequence[float] = (0.0, 0.0, 0.12),
        nominal_palm_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        orient_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
        max_orient_rpy_deg: float = DEFAULT_MAX_ORIENT_RPY_DEG,
        max_ik_jump_deg: float = DEFAULT_MAX_IK_JUMP_DEG,
        max_glide_step_m: float = DEFAULT_MAX_GLIDE_STEP_M,
        vel_ratio: int = 20,
        acc_ratio: int = 20,
        max_vel_deg_s: float = DEFAULT_SAFE_VEL_DEG_S,
        max_acc_deg_s2: float = DEFAULT_SAFE_ACC_DEG_S2,
        max_step_deg: float = DEFAULT_MAX_STEP_DEG,
        max_following_err_deg: float = DEFAULT_MAX_FOLLOWING_ERR_DEG,
        control_hz: float = DEFAULT_CONTROL_HZ,
        workspace_bounds: TianjiWorkspaceBounds | None = None,
        allow_nonstandard_board_orientation: bool = False,
        confirm_hardware: bool = False,
        confirm_right_arm_unverified: bool = False,
        robot_factory: Callable[[], tuple[Any, Any]] | None = None,
        kine_factory: Callable[[int, Path | None], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        if hand_side not in VALID_HAND_SIDES:
            raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
        if not confirm_hardware:
            raise TianjiSafetyAbortError(
                "Refusing to construct live TianjiMarvinArmAdapter without confirm_hardware=True."
            )
        if hand_side == "right" and not confirm_right_arm_unverified:
            raise TianjiSafetyAbortError(
                "Right-arm (Arm B) live Tianji control requires explicit confirm_right_arm_unverified=True: "
                + MOUNT_CALIBRATION_PROVENANCE["right"]["note"]
            )
        if not ip:
            raise TianjiSafetyAbortError("Tianji MARVIN controller --arm-ip is required for live hardware.")
        ipaddress.IPv4Address(ip)

        if not (1 <= int(vel_ratio) <= 100 and 1 <= int(acc_ratio) <= 100):
            raise ValueError(f"vel_ratio and acc_ratio must be in 1..100, got ({vel_ratio}, {acc_ratio})")
        if max_vel_deg_s <= 0.0 or max_vel_deg_s > float(np.min(TIANJI_M6S_MAX_VEL_DEG_S_7)):
            raise ValueError(f"max_vel_deg_s={max_vel_deg_s} outside (0, 180]")
        if max_step_deg <= 0.0 or max_step_deg > 10.0:
            raise ValueError(f"max_step_deg={max_step_deg} outside (0, 10]")
        if not math.isfinite(float(max_following_err_deg)) or float(max_following_err_deg) <= 0.0 or float(max_following_err_deg) > 30.0:
            raise ValueError(f"max_following_err_deg={max_following_err_deg} outside (0, 30]")
        if not math.isfinite(float(max_orient_rpy_deg)) or float(max_orient_rpy_deg) <= 0.0 or float(max_orient_rpy_deg) > 45.0:
            raise ValueError(f"max_orient_rpy_deg={max_orient_rpy_deg} outside (0, 45]")
        if not math.isfinite(float(max_ik_jump_deg)) or float(max_ik_jump_deg) <= 0.0 or float(max_ik_jump_deg) > 120.0:
            raise ValueError(f"max_ik_jump_deg={max_ik_jump_deg} outside (0, 120]")
        if not math.isfinite(float(max_glide_step_m)) or float(max_glide_step_m) <= 0.0 or float(max_glide_step_m) > 0.10:
            raise ValueError(f"max_glide_step_m={max_glide_step_m} outside (0, 0.10]")

        self.ip = str(ip)
        self.hand_side = hand_side
        self.hand_model = hand_model
        self.arm_code = "A" if hand_side == "left" else "B"
        self.arm_index = 0 if hand_side == "left" else 1
        self.sdk_root = resolve_tianji_sdk_root(sdk_root)

        self.max_orient_rpy_deg = float(max_orient_rpy_deg)
        self.max_ik_jump_deg = float(max_ik_jump_deg)
        self.max_glide_step_m = float(max_glide_step_m)

        def_b_xyz, def_b_rpy = default_board_pose_in_arm_base(hand_side)
        eff_b_xyz: Sequence[float] = def_b_xyz if board_origin_xyz_m is None else board_origin_xyz_m
        eff_b_rpy: Sequence[float] = def_b_rpy if board_rpy_deg is None else board_rpy_deg
        self.board_origin_xyz_m = np.asarray(eff_b_xyz, dtype=np.float64).reshape(3).copy()
        self.board_rpy_deg = np.asarray(eff_b_rpy, dtype=np.float64).reshape(3).copy()
        self.allow_nonstandard_board_orientation = bool(allow_nonstandard_board_orientation)
        self._validate_board_orientation()
        self.nominal_palm_in_knob_xyz_m = np.asarray(nominal_palm_in_knob_xyz_m, dtype=np.float64).reshape(3).copy()
        self.nominal_palm_quat_wxyz = np.asarray(nominal_palm_quat_wxyz, dtype=np.float64).reshape(4).copy()
        self.orient_rpy_deg = self._validate_orient_rpy_deg(orient_rpy_deg)
        self.T_flange_from_palm = get_flange_from_palm_transform(hand_side, hand_model=hand_model)
        self.mount_provenance = dict(MOUNT_CALIBRATION_PROVENANCE[hand_side])

        self.vel_ratio = int(vel_ratio)
        self.acc_ratio = int(acc_ratio)
        self.max_vel_deg_s = float(max_vel_deg_s)
        self.max_acc_deg_s2 = float(max_acc_deg_s2)
        self.max_step_deg = float(max_step_deg)
        self.max_following_err_deg = float(max_following_err_deg)
        self.dt = 1.0 / float(control_hz)
        self.workspace_bounds = workspace_bounds or TianjiWorkspaceBounds()
        self._sleep = sleep_fn

        self._robot_factory = robot_factory
        self._kine_factory = kine_factory
        self._robot: Any = None
        self._dcss: Any = None
        self._kine: Any = None
        self._ik_param_cls: Any = None
        self._cfg_path: Path | None = None

        self.connected = False
        self._locked = False
        self.estop_latched = False
        self.estop_reason = ""
        self.last_stop_wire_ok: bool = False
        self.last_stop_error: str = ""
        self._sdk_lock = threading.RLock()
        self._last_q_deg: np.ndarray | None = None
        self._last_cmd_q_deg: np.ndarray | None = None
        self._current_board_xyz_m = np.array([0.0, 0.0, 0.045], dtype=np.float64)
        self.transit_history: list[dict[str, Any]] = []

    def _validate_orient_rpy_deg(self, orient_rpy_deg: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(orient_rpy_deg, dtype=np.float64).reshape(3).copy()
        if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > self.max_orient_rpy_deg + 1e-9:
            raise TianjiSafetyAbortError(
                f"orient_rpy_deg={arr.tolist()} deg exceeds safe orientation cap +/-{self.max_orient_rpy_deg:.1f} deg"
            )
        return arr

    def _validate_board_orientation(self) -> np.ndarray:
        """Verify board normal +Z_board points upward (+Z_world, dot > 0.5) on the column side-mount rig."""
        T_base_board = pose_xyz_rpy_to_se3(self.board_origin_xyz_m, np.deg2rad(self.board_rpy_deg))
        if not self.allow_nonstandard_board_orientation:
            T_world_arm = get_world_from_arm_base_transform(self.hand_side)
            ez_world = T_world_arm[:3, :3] @ T_base_board[:3, 2]
            if not np.isfinite(ez_world).all() or float(ez_world[2]) <= 0.5:
                raise TianjiSafetyAbortError(
                    f"Board orientation board_rpy_deg={np.round(self.board_rpy_deg, 3).tolist()} deg produces "
                    f"non-upward world normal ez_world={np.round(ez_world, 4).tolist()} (z={float(ez_world[2]):.4f} <= 0.5) "
                    f"on column side-mounted {self.hand_side} arm; pass calibrated side-mount board_rpy_deg "
                    "(or allow_nonstandard_board_orientation=True for non-column rigs)."
                )
        return T_base_board

    def _assert_not_estopped(self) -> None:
        if self.estop_latched:
            raise TianjiSafetyAbortError(f"TIANJI E-STOP LATCHED: {self.estop_reason}")

    def trigger_estop(self, reason: str = "manual_estop") -> bool:
        """Immediately command MARVIN idle (state=0) and latch E-stop permanently until explicit clear.

        Returns True iff `clear_set()`, `set_state(arm, 0)`, and `send_cmd()` ALL succeeded on the robot wire.
        Uses a bounded RLock timeout (0.5 s) so a wedged reader thread can never deadlock E-stop!
        """
        if not self.estop_latched:
            self.estop_reason = str(reason)
        self.estop_latched = True
        self._locked = False
        ok = False
        err = ""
        if self._robot is None or not self.connected:
            err = "arm_not_connected"
        else:
            acquired = self._sdk_lock.acquire(timeout=0.5)
            if not acquired:
                err = "marvin_sdk_lock_timeout_in_estop"
            else:
                try:
                    c1 = bool(self._robot.clear_set())
                    c2 = bool(self._robot.set_state(self.arm_code, 0))
                    c3 = bool(self._robot.send_cmd())
                    ok = bool(c1 and c2 and c3)
                    if not ok:
                        err = f"marvin_state0_returned_false(clear={c1},set_state={c2},send={c3})"
                except Exception as exc:
                    ok = False
                    err = f"{type(exc).__name__}: {exc}"
                finally:
                    self._sdk_lock.release()
        self.last_stop_wire_ok = ok
        self.last_stop_error = err
        return ok

    def stop_idle(self) -> bool:
        """Command MARVIN arm to safe idle (`state=0`) without latching fault E-stop (for normal shutdown).

        Returns True iff `clear_set()`, `set_state(arm, 0)`, and `send_cmd()` ALL succeeded on the robot wire.
        """
        self._locked = False
        ok = False
        err = ""
        if self._robot is None or not self.connected:
            err = "arm_not_connected"
        else:
            acquired = self._sdk_lock.acquire(timeout=0.5)
            if not acquired:
                err = "marvin_sdk_lock_timeout_in_stop_idle"
            else:
                try:
                    c1 = bool(self._robot.clear_set())
                    c2 = bool(self._robot.set_state(self.arm_code, 0))
                    c3 = bool(self._robot.send_cmd())
                    ok = bool(c1 and c2 and c3)
                    if not ok:
                        err = f"marvin_idle_returned_false(clear={c1},set_state={c2},send={c3})"
                except Exception as exc:
                    ok = False
                    err = f"{type(exc).__name__}: {exc}"
                finally:
                    self._sdk_lock.release()
        self.last_stop_wire_ok = ok
        self.last_stop_error = err
        return ok

    def clear_estop(self) -> None:
        """Explicit operator reset after clearing physical fault."""
        self.estop_latched = False
        self.estop_reason = ""

    def connect(self) -> dict[str, Any]:
        """Connect to MARVIN controller & initialize arm kinematics (Arm A=left, Arm B=right)."""
        self._assert_not_estopped()
        if self._robot_factory is not None:
            self._robot, self._dcss = self._robot_factory()
        else:
            fx_robot, fx_kine, cfg_path = load_tianji_sdk_modules(self.sdk_root)
            self._cfg_path = cfg_path
            self._robot = fx_robot.Marvin_Robot()
            self._dcss = fx_robot.DCSS()
            self._ik_param_cls = fx_kine.FX_InvKineSolvePara
            if self._kine_factory is None:
                kine = fx_kine.Marvin_Kine()
                kine.log_switch(0)
                cfg = kine.load_config(arm_type=self.arm_index, config_path=str(cfg_path))
                if not cfg:
                    raise TianjiSafetyAbortError(f"Failed to load MARVIN kinematics config: {cfg_path}")
                if not kine.initial_kine(
                    robot_type=cfg["TYPE"][self.arm_index],
                    dh=cfg["DH"][self.arm_index],
                    pnva=cfg["PNVA"][self.arm_index],
                    j67=cfg["BD"][self.arm_index],
                ):
                    raise TianjiSafetyAbortError(f"Failed to initialize MARVIN Arm {self.arm_code} kinematics")
                self._kine = kine

        if self._kine_factory is not None:
            self._kine = self._kine_factory(self.arm_index, self._cfg_path)

        compat, order = self._robot.check_sdk_type_compat()
        if int(compat) < 0 or int(order) != 0:
            raise TianjiSafetyAbortError(f"MARVIN SDK struct compatibility failed: compat={compat}, order={order}")
        if not self._robot.connect(self.ip):
            raise TianjiSafetyAbortError(f"MARVIN controller connection failed: {self.ip}")

        try:
            ver = self._robot.get_param("int", "VERSION")
            if not ver or int(ver[0]) != 0 or int(ver[1]) // 1000 != int(self._robot.SDK_version()) // 1000:
                raise TianjiSafetyAbortError(
                    f"MARVIN protocol version mismatch: ctrl={ver}, sdk={self._robot.SDK_version()}"
                )

            self.connected = True
            state = self.read_state()
            self._last_q_deg = np.asarray(state["q_deg"], dtype=np.float64).copy()
            self._last_cmd_q_deg = self._last_q_deg.copy()
            # Sync board-relative position estimate from actual measured FK when kinematics are available
            if self._kine is not None:
                try:
                    T_base_board = pose_xyz_rpy_to_se3(self.board_origin_xyz_m, np.deg2rad(self.board_rpy_deg))
                    T_board_palm = se3_inverse(T_base_board) @ self.fk_palm_se3_m(self._last_q_deg)
                    self._current_board_xyz_m = (
                        T_board_palm[:3, 3] - self.nominal_palm_in_knob_xyz_m
                    ).astype(np.float64)
                except Exception:
                    pass
            return state
        except BaseException:
            self.connected = False
            self._locked = False
            try:
                self._robot.release_robot()
            except Exception:
                pass
            raise

    def close(self) -> None:
        """Stop arm safely and release native SDK resources (serialized via bounded `_sdk_lock` against wedged readers)."""
        if self._robot is not None and self.connected:
            acquired = self._sdk_lock.acquire(timeout=0.5)
            if acquired:
                try:
                    try:
                        self._robot.clear_set()
                        self._robot.set_state(self.arm_code, 0)
                        self._robot.send_cmd()
                    except Exception:
                        pass
                    try:
                        self._robot.release_robot()
                    except Exception:
                        pass
                finally:
                    self._sdk_lock.release()
            else:
                self.last_stop_wire_ok = False
                self.last_stop_error = "marvin_sdk_lock_timeout_in_close"
        self.connected = False
        self._locked = False

    def __enter__(self) -> TianjiMarvinArmAdapter:
        self.connect()
        return self

    def __exit__(self, exc_type: Any = None, exc_val: Any = None, exc_tb: Any = None) -> None:
        if exc_type is not None:
            self.trigger_estop(f"context_exit:{getattr(exc_type, '__name__', exc_type)}")
        self.close()

    def read_state(self) -> dict[str, Any]:
        """Read current MARVIN arm state (`cur_state`, `err_code`, `q_deg[7]`, `v_deg_s[7]`)."""
        if not self.connected or self._robot is None:
            raise TianjiSafetyAbortError("TianjiMarvinArmAdapter is not connected")
        with self._sdk_lock:
            if not self.connected or self._robot is None:
                raise TianjiSafetyAbortError("TianjiMarvinArmAdapter is not connected")
            if hasattr(self._robot, "subscribe"):
                sub = self._robot.subscribe(self._dcss)
            else:
                sub = None
            if isinstance(sub, dict) and "states" in sub and "outputs" in sub:
                s = sub["states"][self.arm_index]
                o = sub["outputs"][self.arm_index]
                cur_state = int(s["cur_state"])
                err_code = int(s["err_code"])
                q_deg = np.asarray(o["fb_joint_pos"], dtype=np.float64).reshape(7)
                v_deg_s = np.asarray(o["fb_joint_vel"], dtype=np.float64).reshape(7)
            else:
                native_buf = getattr(getattr(self._robot, "robot", None), "OnGetBuf", None)
                if native_buf is None or not native_buf(ctypes.byref(self._dcss)):
                    self.trigger_estop("marvin_telemetry_read_failed")
                    raise TianjiSafetyAbortError("MARVIN telemetry read failed")
                st = self._dcss.m_State[self.arm_index]
                out = self._dcss.m_Out[self.arm_index]
                cur_state = int(st.m_CurState)
                err_code = int(st.m_ERRCode)
                q_deg = np.asarray([float(x) for x in out.m_FB_Joint_Pos], dtype=np.float64).reshape(7)
                v_deg_s = np.asarray([float(x) for x in out.m_FB_Joint_Vel], dtype=np.float64).reshape(7)

        if not (np.isfinite(q_deg).all() and np.isfinite(v_deg_s).all()):
            self.trigger_estop("marvin_non_finite_joint_telemetry")
            raise TianjiSafetyAbortError("MARVIN returned non-finite joint telemetry")
        if err_code != 0 or cur_state == 100:
            self.trigger_estop(f"marvin_controller_fault(state={cur_state},err={err_code})")
            raise TianjiSafetyAbortError(f"MARVIN controller fault: state={cur_state}, err={err_code}")

        self._last_q_deg = q_deg.copy()
        return {
            "arm": self.arm_code,
            "hand_side": self.hand_side,
            "state": cur_state,
            "error": err_code,
            "q_deg": q_deg.tolist(),
            "v_deg_s": v_deg_s.tolist(),
        }

    def enter_position_mode(self) -> None:
        """Safely transition MARVIN arm into joint position mode holding current measured joints."""
        self._assert_not_estopped()
        st = self.read_state()
        q = st["q_deg"]
        if st["state"] not in (0, 1):
            self.trigger_estop(f"unexpected_initial_arm_state:{st['state']}")
            raise TianjiSafetyAbortError(f"MARVIN arm must be idle(0) or position(1), got state={st['state']}")
        if max(abs(v) for v in st["v_deg_s"]) > 1.0:
            self.trigger_estop("arm_moving_at_enable")
            raise TianjiSafetyAbortError("Refusing to enable position mode while arm velocity > 1 deg/s")

        if (
            not self._robot.clear_set()
            or not self._robot.set_vel_acc(self.arm_code, self.vel_ratio, self.acc_ratio)
            or not self._robot.set_state(self.arm_code, 1)
            or not self._robot.set_joint_cmd_pose(self.arm_code, list(q))
        ):
            self.trigger_estop("marvin_enter_position_mode_cmd_failed")
            raise TianjiSafetyAbortError("MARVIN enter position mode command failed")
        resp = self._robot.send_cmd_wait_response(100) if hasattr(self._robot, "send_cmd_wait_response") else (0 if self._robot.send_cmd() else -1)
        if int(resp) < 0:
            self.trigger_estop(f"marvin_enter_position_mode_rejected:{resp}")
            raise TianjiSafetyAbortError(f"MARVIN enter position mode rejected (resp={resp})")
        self._last_cmd_q_deg = np.asarray(q, dtype=np.float64).reshape(7).copy()

    def fk_flange_se3_m(self, q7_deg: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute SDK flange 4x4 SE(3) pose in meters from 7 joint angles in degrees."""
        if self._kine is None:
            raise TianjiSDKUnavailableError("Tianji kinematics solver is not initialized")
        res = self._kine.fk(joints=np.asarray(q7_deg, dtype=np.float64).reshape(7).tolist())
        if not res:
            raise TianjiSafetyAbortError("MARVIN forward kinematics failed")
        return se3_mm_to_m(np.asarray(res, dtype=np.float64).reshape(4, 4))

    def fk_palm_se3_m(self, q7_deg: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute A3.2 `palm_link` 4x4 SE(3) pose in meters from 7 joint angles in degrees."""
        return flange_pose_to_palm_pose(
            self.fk_flange_se3_m(q7_deg),
            self.hand_side,
            hand_model=self.hand_model,
            T_flange_from_palm=self.T_flange_from_palm,
        )

    def solve_ik_for_flange_se3_m(
        self,
        T_base_flange_m: np.ndarray,
        ref_q7_deg: Sequence[float] | np.ndarray,
        *,
        pos_tol_mm: float = 0.5,
        rot_tol_deg: float = 0.25,
        max_jump_deg: float | None = None,
    ) -> np.ndarray:
        """Solve MARVIN 7-DoF IK for a target SDK flange pose (m) and strictly verify limits, FK parity & branch continuity."""
        self._assert_not_estopped()
        T_m = np.asarray(T_base_flange_m, dtype=np.float64).reshape(4, 4)
        self.workspace_bounds.check_flange_xyz(T_m[:3, 3])
        T_base_board = pose_xyz_rpy_to_se3(self.board_origin_xyz_m, np.deg2rad(self.board_rpy_deg))
        self.workspace_bounds.check_flange_in_board_frame(T_m, T_base_board)
        self.workspace_bounds.check_flange_in_world_tabletop(T_m, self.hand_side)
        if self._kine is None:
            raise TianjiSDKUnavailableError("Tianji kinematics solver is not initialized")

        ref = np.asarray(ref_q7_deg, dtype=np.float64).reshape(7)
        T_mm = se3_m_to_mm(T_m)

        if hasattr(self._kine, "solve_ik_matrix"):
            solved = np.asarray(self._kine.solve_ik_matrix(T_mm, ref), dtype=np.float64).reshape(7)
        else:
            params = self._ik_param_cls()
            params.set_input_ik_target_tcp(self._kine.mat4x4_to_mat1x16(T_mm.tolist()))
            params.set_input_ik_ref_joint(ref.tolist())
            params.set_input_ik_zsp_type(0)
            result = self._kine.ik(structure_data=params)
            if not result or bool(result.m_Output_IsOutRange) or bool(result.m_Output_IsJntExd) or any(bool(x) for x in result.m_Output_IsDeg):
                raise TianjiSafetyAbortError("MARVIN IK failed (out_of_range, singular, or joint limit exceeded)")
            solved = np.asarray(result.m_Output_RetJoint.to_list(), dtype=np.float64).reshape(7)

        violations = check_tianji_joint_limits_deg(solved, check_coupling=True)
        if violations:
            raise TianjiSafetyAbortError("MARVIN IK limit/coupling violation: " + "; ".join(violations))

        rebuilt_m = self.fk_flange_se3_m(solved)
        pos_err_mm = float(np.linalg.norm(rebuilt_m[:3, 3] - T_m[:3, 3]) * 1000.0)
        rot_err_deg = rotation_error_deg(rebuilt_m[:3, :3], T_m[:3, :3])
        if pos_err_mm > pos_tol_mm or rot_err_deg > rot_tol_deg:
            raise TianjiSafetyAbortError(
                f"MARVIN IK/FK parity failed: pos_err={pos_err_mm:.3f} mm, rot_err={rot_err_deg:.3f} deg"
            )
        self.workspace_bounds.check_flange_xyz(rebuilt_m[:3, 3])
        self.workspace_bounds.check_flange_in_board_frame(rebuilt_m, T_base_board)
        self.workspace_bounds.check_flange_in_world_tabletop(rebuilt_m, self.hand_side)

        eff_max_jump = self.max_ik_jump_deg if max_jump_deg is None else float(max_jump_deg)
        if not math.isfinite(eff_max_jump) or eff_max_jump <= 0.0:
            raise ValueError(f"Invalid max_jump_deg={eff_max_jump!r}")
        jump_deg = float(np.max(np.abs(solved - ref)))
        if jump_deg > eff_max_jump + 1e-6:
            raise TianjiSafetyAbortError(
                f"MARVIN IK branch-flip guard tripped: max|q_solved - q_ref|={jump_deg:.2f} deg > {eff_max_jump:.2f} deg"
            )
        return solved

    def _validate_trajectory_deg(
        self,
        q0: np.ndarray,
        traj: np.ndarray,
        *,
        check_workspace_fk: bool = True,
    ) -> None:
        """Pre-validate ENTIRE trajectory against joint limits, J6-J7 coupling, max_step_deg, and FK workspace/floor guards."""
        prev = np.asarray(q0, dtype=np.float64).reshape(7)
        v0 = check_tianji_joint_limits_deg(prev, check_coupling=True)
        if v0:
            raise TianjiSafetyAbortError("Trajectory start violates MARVIN limits: " + "; ".join(v0))
        n_pts = int(len(traj))
        for idx, q_pt in enumerate(traj):
            q = np.asarray(q_pt, dtype=np.float64).reshape(7)
            violations = check_tianji_joint_limits_deg(q, check_coupling=True)
            if violations:
                raise TianjiSafetyAbortError(f"Trajectory step {idx} limit/coupling violation: " + "; ".join(violations))
            step_max = float(np.max(np.abs(q - prev)))
            if step_max > self.max_step_deg + 1e-6:
                raise TianjiSafetyAbortError(
                    f"Trajectory step {idx} delta {step_max:.3f} deg exceeds max_step_deg={self.max_step_deg:.3f} deg"
                )
            prev = q

        # Enforce spherical reach, board-frame tabletop floor, AND physical world tabletop floor across EVERY FK waypoint
        # (never sample/skip waypoints: even 100-300 FK evaluations take only a few milliseconds).
        if check_workspace_fk and self._kine is not None and n_pts > 0:
            T_base_board = pose_xyz_rpy_to_se3(self.board_origin_xyz_m, np.deg2rad(self.board_rpy_deg))
            for idx in range(n_pts):
                T_flange = self.fk_flange_se3_m(traj[idx])
                try:
                    self.workspace_bounds.check_flange_xyz(T_flange[:3, 3])
                    self.workspace_bounds.check_flange_in_board_frame(T_flange, T_base_board)
                    self.workspace_bounds.check_flange_in_world_tabletop(T_flange, self.hand_side)
                except TianjiSafetyAbortError as exc:
                    raise TianjiSafetyAbortError(
                        f"Trajectory step {idx}/{n_pts} FK workspace/floor violation: {exc}"
                    ) from exc

    def _send_joint_target_deg(self, q7_deg: np.ndarray) -> None:
        self._assert_not_estopped()
        if self._locked:
            raise TianjiSafetyAbortError("ARM LOCKED: refused joint command while wrist is locked for finger screwing!")
        q = np.asarray(q7_deg, dtype=np.float64).reshape(7)
        violations = check_tianji_joint_limits_deg(q, check_coupling=True)
        if violations:
            self.trigger_estop("joint_limit_violation:" + ";".join(violations))
            raise TianjiSafetyAbortError("Joint limit violation: " + "; ".join(violations))
        if self._last_cmd_q_deg is not None:
            step_max = float(np.max(np.abs(q - self._last_cmd_q_deg)))
            if step_max > self.max_step_deg + 1e-6:
                self.trigger_estop(f"max_step_exceeded:{step_max:.3f}deg>{self.max_step_deg:.3f}deg")
                raise TianjiSafetyAbortError(f"Arm step {step_max:.3f} deg exceeds safe cap {self.max_step_deg:.3f} deg")
        if self._last_q_deg is not None:
            follow_err = float(np.max(np.abs(q - self._last_q_deg)))
            if follow_err > self.max_following_err_deg + 1e-6:
                self.trigger_estop(
                    f"max_following_err_exceeded:{follow_err:.3f}deg>{self.max_following_err_deg:.3f}deg"
                )
                raise TianjiSafetyAbortError(
                    f"Arm following error {follow_err:.3f} deg exceeds safe cap {self.max_following_err_deg:.3f} deg"
                )

        if (
            not self._robot.clear_set()
            or not self._robot.set_joint_cmd_pose(self.arm_code, q.tolist())
            or not self._robot.send_cmd()
        ):
            self.trigger_estop("marvin_send_joint_cmd_failed")
            raise TianjiSafetyAbortError("MARVIN send_cmd failed")
        self._last_cmd_q_deg = q.copy()

    def _require_position_mode_state(self, st: Mapping[str, Any], *, context: str) -> Mapping[str, Any]:
        """P0-06: Strictly require MARVIN position mode (`state == 1`) on every motion-planning & execution state read."""
        if int(st.get("state", -1)) != 1:
            self.trigger_estop(f"{context}_arm_not_in_position_mode(state={st.get('state')})")
            raise TianjiSafetyAbortError(
                f"ARM STATE ABORT in {context}: expected MARVIN position mode state=1, got state={st.get('state')}!"
            )
        return st

    def _execute_validated_traj_deg(self, q0: np.ndarray, traj: np.ndarray) -> dict[str, Any]:
        """Execute a pre-validated joint trajectory while verifying MARVIN position mode (`state == 1`) on every tick."""
        self._assert_not_estopped()
        if self._locked:
            raise TianjiSafetyAbortError("ARM LOCKED: refused trajectory execution while wrist is locked!")
        self._validate_trajectory_deg(q0, traj)
        self._last_cmd_q_deg = np.asarray(q0, dtype=np.float64).reshape(7).copy()
        next_tick = time.monotonic()
        for q_pt in traj:
            self._assert_not_estopped()
            st_pt = self._require_position_mode_state(self.read_state(), context="trajectory_execution")
            _ = st_pt
            self._send_joint_target_deg(q_pt)
            if self.dt > 0.0:
                next_tick += self.dt
                rem = next_tick - time.monotonic()
                if rem > 0.0:
                    self._sleep(rem)
        return {
            "steps": int(len(traj)),
            "duration_s": round(len(traj) * self.dt, 3),
            "q_start_deg": np.round(q0, 3).tolist(),
            "q_goal_deg": np.round(traj[-1], 3).tolist(),
        }

    def move_joints_quintic_deg(self, q_goal_deg: Sequence[float] | np.ndarray) -> dict[str, Any]:
        """Execute a smooth, pre-validated, velocity/step-bounded quintic joint motion to `q_goal_deg`."""
        self._assert_not_estopped()
        if self._locked:
            raise TianjiSafetyAbortError("ARM LOCKED: call unlock_for_transit() only after verifying hand is open!")
        st = self._require_position_mode_state(self.read_state(), context="move_joints_quintic_deg")
        q0 = np.asarray(st["q_deg"], dtype=np.float64).reshape(7)
        q1 = np.asarray(q_goal_deg, dtype=np.float64).reshape(7)
        traj = plan_quintic_joint_trajectory_deg(
            q0,
            q1,
            dt=self.dt,
            max_vel_deg_s=self.max_vel_deg_s,
            max_acc_deg_s2=self.max_acc_deg_s2,
        )
        return self._execute_validated_traj_deg(q0, traj)

    def align_palm_pose(
        self,
        T_base_palm_m: np.ndarray,
        *,
        hand_verified_open: bool,
        orient_rpy_deg: Sequence[float] | None = None,
        lock_after: bool = True,
        max_ik_jump_deg: float | None = None,
    ) -> dict[str, Any]:
        """Move Tianji 7-DoF arm to place A3.2 `palm_link` at `T_base_palm_m` (+ optional bounded RPY tweak)."""
        self._assert_not_estopped()
        if not hand_verified_open:
            raise TianjiSafetyAbortError("ARM INTERLOCK: hand must be verified open before aligning wrist pose!")
        T_palm = np.asarray(T_base_palm_m, dtype=np.float64).reshape(4, 4)
        if orient_rpy_deg is not None:
            valid_rpy = self._validate_orient_rpy_deg(orient_rpy_deg)
            T_palm = apply_palm_orientation_adjustment(T_palm, valid_rpy)
        T_flange = palm_pose_to_flange_pose(
            T_palm,
            self.hand_side,
            hand_model=self.hand_model,
            T_flange_from_palm=self.T_flange_from_palm,
        )
        # Solve IK and pre-validate the ENTIRE trajectory BEFORE unlocking the arm (requiring state == 1)!
        st = self._require_position_mode_state(self.read_state(), context="align_palm_pose")
        q0 = np.asarray(st["q_deg"], dtype=np.float64).reshape(7)
        q_target = self.solve_ik_for_flange_se3_m(T_flange, q0, max_jump_deg=max_ik_jump_deg)
        traj = plan_quintic_joint_trajectory_deg(
            q0,
            q_target,
            dt=self.dt,
            max_vel_deg_s=self.max_vel_deg_s,
            max_acc_deg_s2=self.max_acc_deg_s2,
        )
        self._validate_trajectory_deg(q0, traj)

        self._locked = False
        move_rec = self._execute_validated_traj_deg(q0, traj)
        if lock_after:
            self._locked = True
        flange_xyz, flange_rpy = se3_to_xyz_rpy(T_flange)
        palm_xyz, palm_rpy = se3_to_xyz_rpy(T_palm)
        return {
            **move_rec,
            "target_palm_xyz_m": np.round(palm_xyz, 5).tolist(),
            "target_palm_rpy_deg": np.round(np.rad2deg(palm_rpy), 3).tolist(),
            "target_flange_xyz_m": np.round(flange_xyz, 5).tolist(),
            "target_flange_rpy_deg": np.round(np.rad2deg(flange_rpy), 3).tolist(),
            "arm_locked_after": bool(self._locked),
            "physical_calibration_verified": bool(self.mount_provenance["physical_calibration_verified"]),
        }

    def nudge_palm_rpy_deg(
        self,
        delta_rpy_deg: Sequence[float] | np.ndarray,
        *,
        hand_verified_open: bool,
        max_nudge_deg: float = DEFAULT_MAX_ORIENT_RPY_DEG,
    ) -> dict[str, Any]:
        """Safely nudge A3.2 `palm_link` orientation in place by bounded local `(droll, dpitch, dyaw)` deg."""
        delta = np.asarray(delta_rpy_deg, dtype=np.float64).reshape(3)
        cap = min(float(max_nudge_deg), self.max_orient_rpy_deg)
        if not np.isfinite(delta).all() or float(np.max(np.abs(delta))) > cap + 1e-9:
            raise TianjiSafetyAbortError(
                f"Orientation nudge {delta.tolist()} deg exceeds safe per-step nudge cap +/-{cap:.1f} deg"
            )
        st = self._require_position_mode_state(self.read_state(), context="nudge_palm_rpy_deg")
        T_palm_now = self.fk_palm_se3_m(st["q_deg"])
        return self.align_palm_pose(
            T_palm_now,
            hand_verified_open=hand_verified_open,
            orient_rpy_deg=delta,
            lock_after=True,
        )

    def retract_safe(
        self,
        *,
        lift_z_m: float = 0.045,
        hand_verified_open: bool = True,
    ) -> dict[str, Any]:
        """Lift palm straight UP along the board surface normal (+Z_board = world UP) after verifying hand is open.

        Critical coordinate safety: on a column side-mounted Tianji arm (`rpy = [+/-90, -90, 0] deg`), MARVIN
        arm local base `+Z` is HORIZONTAL (pointing out of the column), NOT vertically up. Lifting along
        `T_base_board[:3, 2]` guarantees true vertical retraction away from the birch board for ANY arm mount!
        """
        self._assert_not_estopped()
        if not hand_verified_open:
            raise TianjiSafetyAbortError("ARM INTERLOCK: refused retract while hand is not verified open!")
        if isinstance(lift_z_m, (bool, np.bool_)) or not math.isfinite(float(lift_z_m)) or float(lift_z_m) <= 0.0:
            raise TianjiSafetyAbortError(f"ARM INTERLOCK: retract_safe requires strictly positive lift_z_m > 0, got {lift_z_m!r}")
        st = self._require_position_mode_state(self.read_state(), context="retract_safe")
        T_palm_now = self.fk_palm_se3_m(st["q_deg"])
        T_base_board = self._validate_board_orientation()
        board_up_in_arm_base = T_base_board[:3, 2]
        T_retract = T_palm_now.copy()
        T_retract[:3, 3] = T_palm_now[:3, 3] + board_up_in_arm_base * float(lift_z_m)
        rec = self.align_palm_pose(T_retract, hand_verified_open=True, lock_after=False)
        self._current_board_xyz_m[2] += float(lift_z_m)
        return rec

    # ---- Multi-Screw ArmHandoffInterface Protocol Methods ----

    def current_xyz_m(self) -> np.ndarray:
        return self._current_board_xyz_m.copy()

    def is_locked(self) -> bool:
        return bool(self._locked)

    def lock_for_tightening(self) -> None:
        self._assert_not_estopped()
        self._locked = True

    def _plan_cartesian_stage(
        self,
        stage_name: str,
        T_base_board: np.ndarray,
        T_board_start: np.ndarray,
        T_board_goal: np.ndarray,
        q_start: np.ndarray,
        *,
        min_board_z_m: float | None,
        max_jump_deg: float,
    ) -> tuple[list[np.ndarray], np.ndarray, list[dict[str, Any]]]:
        """Discretize a board-frame Cartesian motion into clearance-checked waypoints & pre-validated joint trajectories."""
        p0 = T_board_start[:3, 3]
        p1 = T_board_goal[:3, 3]
        R0 = T_board_start[:3, :3]
        R1 = T_board_goal[:3, :3]
        dist_m = float(np.linalg.norm(p1 - p0))
        ang_deg = rotation_error_deg(R0, R1)
        n_pos = max(1, int(math.ceil(dist_m / self.max_glide_step_m)))
        n_rot = max(1, int(math.ceil(ang_deg / 5.0)))
        n_seg = max(n_pos, n_rot)

        T_board_from_base = se3_inverse(T_base_board)
        trajs: list[np.ndarray] = []
        wp_meta: list[dict[str, Any]] = []
        q_prev = np.asarray(q_start, dtype=np.float64).reshape(7).copy()

        for k in range(1, n_seg + 1):
            alpha = float(k) / float(n_seg)
            p_k = (1.0 - alpha) * p0 + alpha * p1
            if min_board_z_m is not None and float(p_k[2]) < float(min_board_z_m) - 1e-4:
                raise TianjiSafetyAbortError(
                    f"Stage {stage_name} waypoint {k}/{n_seg} board Z={p_k[2]:.4f} m below clearance {min_board_z_m:.4f} m"
                )
            T_board_k = np.eye(4, dtype=np.float64)
            T_board_k[:3, :3] = _interp_rotmat(R0, R1, alpha)
            T_board_k[:3, 3] = p_k
            T_palm_k = T_base_board @ T_board_k
            T_flange_k = palm_pose_to_flange_pose(
                T_palm_k,
                self.hand_side,
                hand_model=self.hand_model,
                T_flange_from_palm=self.T_flange_from_palm,
            )
            q_k = self.solve_ik_for_flange_se3_m(T_flange_k, q_prev, max_jump_deg=max_jump_deg)
            # Independently verify FK board Z clearance at solved joint angles
            if min_board_z_m is not None:
                T_board_fk = T_board_from_base @ self.fk_palm_se3_m(q_k)
                if float(T_board_fk[2, 3]) < float(min_board_z_m) - 1e-3:
                    raise TianjiSafetyAbortError(
                        f"Stage {stage_name} FK clearance violation at waypoint {k}/{n_seg}: "
                        f"z={T_board_fk[2, 3]:.4f} m < {min_board_z_m:.4f} m"
                    )
            seg_traj = plan_quintic_joint_trajectory_deg(
                q_prev,
                q_k,
                dt=self.dt,
                max_vel_deg_s=self.max_vel_deg_s,
                max_acc_deg_s2=self.max_acc_deg_s2,
                min_duration_s=0.06 if n_seg > 1 else 0.16,
            )
            self._validate_trajectory_deg(q_prev, seg_traj)
            trajs.append(seg_traj)
            wp_meta.append({
                "waypoint": k,
                "board_palm_xyz_m": np.round(p_k, 5).tolist(),
                "steps": int(len(seg_traj)),
            })
            q_prev = q_k
        return trajs, q_prev, wp_meta

    def move_to_waypoint(
        self,
        waypoint: Any,
        *,
        hand_verified_open: bool,
        confirm_hook: Callable[[Any], bool] | None = None,
    ) -> dict[str, Any]:
        """FK-anchored vertical lift -> discretized Cartesian Z-clearance glide -> vertical lower, then lock wrist."""
        self._assert_not_estopped()
        if not hand_verified_open:
            raise TianjiSafetyAbortError(
                "ARM INTERLOCK: refused Tianji transit because A3.2 hand is NOT verified in safe_release open pose!"
            )
        if confirm_hook is not None and not bool(confirm_hook(waypoint)):
            raise TianjiSafetyAbortError(
                f"ARM CONFIRM HOOK REJECTED Tianji transit to screw #{waypoint.screw_index} ({waypoint.col}, {waypoint.row})"
            )

        lift_z = float(getattr(waypoint, "clearance_z_m", 0.045))
        if not math.isfinite(lift_z) or lift_z <= 0.0:
            raise TianjiSafetyAbortError(f"ARM INTERLOCK: invalid transit clearance_z_m={lift_z!r}")
        tx, ty = float(waypoint.xy_m[0]), float(waypoint.xy_m[1])

        st = self._require_position_mode_state(self.read_state(), context="move_to_waypoint")
        q_cur = np.asarray(st["q_deg"], dtype=np.float64).reshape(7)
        T_base_board = pose_xyz_rpy_to_se3(self.board_origin_xyz_m, np.deg2rad(self.board_rpy_deg))
        T_board_from_base = se3_inverse(T_base_board)

        # Derive ACTUAL current palm pose from measured joint FK (never hardcoded [0, 0, 0.045])
        T_palm_now = self.fk_palm_se3_m(q_cur)
        T_board_now = T_board_from_base @ T_palm_now

        T_palm_target_clear = compute_board_hole_palm_se3(
            board_origin_xyz_m=self.board_origin_xyz_m,
            board_rpy_deg=self.board_rpy_deg,
            hole_xy_m=(tx, ty),
            z_lift_m=lift_z,
            nominal_palm_in_knob_xyz_m=self.nominal_palm_in_knob_xyz_m,
            nominal_palm_quat_wxyz=self.nominal_palm_quat_wxyz,
            orient_rpy_deg=self.orient_rpy_deg,
        )
        T_palm_target_screw = compute_board_hole_palm_se3(
            board_origin_xyz_m=self.board_origin_xyz_m,
            board_rpy_deg=self.board_rpy_deg,
            hole_xy_m=(tx, ty),
            z_lift_m=0.0,
            nominal_palm_in_knob_xyz_m=self.nominal_palm_in_knob_xyz_m,
            nominal_palm_quat_wxyz=self.nominal_palm_quat_wxyz,
            orient_rpy_deg=self.orient_rpy_deg,
        )
        T_board_target_clear = T_board_from_base @ T_palm_target_clear
        T_board_target_screw = T_board_from_base @ T_palm_target_screw

        # Stage 1 ("lift"): lift straight up in board +Z from actual measured FK XY/orientation
        z_clear_board = max(float(T_board_now[2, 3]), float(T_board_target_clear[2, 3]))
        T_board_lifted = T_board_now.copy()
        T_board_lifted[2, 3] = z_clear_board

        # Pre-plan & pre-validate ALL 3 stages (lift, discretized Cartesian glide, lower) BEFORE unlocking!
        glide_jump_cap = min(self.max_ik_jump_deg, 30.0)
        lift_trajs, q_after_lift, lift_wps = self._plan_cartesian_stage(
            "lift",
            T_base_board,
            T_board_now,
            T_board_lifted,
            q_cur,
            min_board_z_m=None,
            max_jump_deg=glide_jump_cap,
        )
        glide_trajs, q_after_glide, glide_wps = self._plan_cartesian_stage(
            "glide",
            T_base_board,
            T_board_lifted,
            T_board_target_clear,
            q_after_lift,
            min_board_z_m=float(T_board_target_clear[2, 3]),
            max_jump_deg=glide_jump_cap,
        )
        lower_trajs, _, lower_wps = self._plan_cartesian_stage(
            "lower",
            T_base_board,
            T_board_target_clear,
            T_board_target_screw,
            q_after_glide,
            min_board_z_m=None,
            max_jump_deg=glide_jump_cap,
        )

        # Execute all pre-validated segments cleanly
        self._locked = False
        stage_records: list[dict[str, Any]] = []
        total_steps = 0
        q_exec = q_cur.copy()
        for stage_name, seg_list, wp_info in (
            ("lift", lift_trajs, lift_wps),
            ("glide", glide_trajs, glide_wps),
            ("lower", lower_trajs, lower_wps),
        ):
            stage_steps = 0
            for seg_traj in seg_list:
                rec = self._execute_validated_traj_deg(q_exec, seg_traj)
                q_exec = np.asarray(rec["q_goal_deg"], dtype=np.float64)
                stage_steps += int(rec["steps"])
            stage_records.append({
                "stage": stage_name,
                "waypoints": len(wp_info),
                "steps": stage_steps,
                "duration_s": round(stage_steps * self.dt, 3),
                "waypoint_details": wp_info,
            })
            total_steps += stage_steps

        self._current_board_xyz_m = np.array([tx, ty, 0.0], dtype=np.float64)
        self._locked = True
        summary = {
            "screw_index": int(waypoint.screw_index),
            "cell": [int(waypoint.col), int(waypoint.row)],
            "target_xy_m": [round(tx, 5), round(ty, 5)],
            "steps": total_steps,
            "duration_s": round(total_steps * self.dt, 3),
            "arm_locked_after": True,
            "stages": stage_records,
        }
        self.transit_history.append(summary)
        return summary
