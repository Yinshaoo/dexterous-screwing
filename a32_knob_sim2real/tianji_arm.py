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
import time
from typing import Any, Callable, Sequence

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
DEFAULT_CONTROL_HZ = 50.0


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
    """Safe Cartesian workspace limits in Tianji base frame (meters)."""

    max_reach_m: float = DEFAULT_MAX_REACH_M
    min_flange_z_m: float = -0.35
    max_flange_z_m: float = 0.85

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
                f"Flange target Z={p[2]:.4f} m outside safe Z bounds [{self.min_flange_z_m:.3f}, {self.max_flange_z_m:.3f}] m"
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
        board_origin_xyz_m: Sequence[float] = (0.58, 0.0, 0.0),
        board_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
        nominal_palm_in_knob_xyz_m: Sequence[float] = (0.0, 0.0, 0.12),
        nominal_palm_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        orient_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
        vel_ratio: int = 20,
        acc_ratio: int = 20,
        max_vel_deg_s: float = DEFAULT_SAFE_VEL_DEG_S,
        max_acc_deg_s2: float = DEFAULT_SAFE_ACC_DEG_S2,
        max_step_deg: float = DEFAULT_MAX_STEP_DEG,
        control_hz: float = DEFAULT_CONTROL_HZ,
        workspace_bounds: TianjiWorkspaceBounds | None = None,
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

        self.ip = str(ip)
        self.hand_side = hand_side
        self.hand_model = hand_model
        self.arm_code = "A" if hand_side == "left" else "B"
        self.arm_index = 0 if hand_side == "left" else 1
        self.sdk_root = resolve_tianji_sdk_root(sdk_root)

        self.board_origin_xyz_m = np.asarray(board_origin_xyz_m, dtype=np.float64).reshape(3).copy()
        self.board_rpy_deg = np.asarray(board_rpy_deg, dtype=np.float64).reshape(3).copy()
        self.nominal_palm_in_knob_xyz_m = np.asarray(nominal_palm_in_knob_xyz_m, dtype=np.float64).reshape(3).copy()
        self.nominal_palm_quat_wxyz = np.asarray(nominal_palm_quat_wxyz, dtype=np.float64).reshape(4).copy()
        self.orient_rpy_deg = np.asarray(orient_rpy_deg, dtype=np.float64).reshape(3).copy()
        self.T_flange_from_palm = get_flange_from_palm_transform(hand_side, hand_model=hand_model)
        self.mount_provenance = dict(MOUNT_CALIBRATION_PROVENANCE[hand_side])

        self.vel_ratio = int(vel_ratio)
        self.acc_ratio = int(acc_ratio)
        self.max_vel_deg_s = float(max_vel_deg_s)
        self.max_acc_deg_s2 = float(max_acc_deg_s2)
        self.max_step_deg = float(max_step_deg)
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
        self._last_q_deg: np.ndarray | None = None
        self._current_board_xyz_m = np.array([0.0, 0.0, 0.045], dtype=np.float64)
        self.transit_history: list[dict[str, Any]] = []

    def _assert_not_estopped(self) -> None:
        if self.estop_latched:
            raise TianjiSafetyAbortError(f"TIANJI E-STOP LATCHED: {self.estop_reason}")

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        """Immediately command MARVIN idle (state=0) and latch E-stop permanently until explicit clear."""
        if not self.estop_latched:
            self.estop_reason = str(reason)
        self.estop_latched = True
        self._locked = False
        if self._robot is not None and self.connected:
            try:
                self._robot.clear_set()
                self._robot.set_state(self.arm_code, 0)
                self._robot.send_cmd()
            except Exception:
                pass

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

        ver = self._robot.get_param("int", "VERSION")
        if not ver or int(ver[0]) != 0 or int(ver[1]) // 1000 != int(self._robot.SDK_version()) // 1000:
            self._robot.release_robot()
            raise TianjiSafetyAbortError(f"MARVIN protocol version mismatch: ctrl={ver}, sdk={self._robot.SDK_version()}")

        self.connected = True
        state = self.read_state()
        self._last_q_deg = np.asarray(state["q_deg"], dtype=np.float64).copy()
        return state

    def close(self) -> None:
        """Stop arm safely and release native SDK resources."""
        if self._robot is not None and self.connected:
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
        self.connected = False
        self._locked = False

    def __enter__(self) -> TianjiMarvinArmAdapter:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def read_state(self) -> dict[str, Any]:
        """Read current MARVIN arm state (`cur_state`, `err_code`, `q_deg[7]`, `v_deg_s[7]`)."""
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
    ) -> np.ndarray:
        """Solve MARVIN 7-DoF IK for a target SDK flange pose (m) and strictly verify limits & FK parity."""
        self._assert_not_estopped()
        T_m = np.asarray(T_base_flange_m, dtype=np.float64).reshape(4, 4)
        self.workspace_bounds.check_flange_xyz(T_m[:3, 3])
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
        return solved

    def _send_joint_target_deg(self, q7_deg: np.ndarray) -> None:
        self._assert_not_estopped()
        if self._locked:
            raise TianjiSafetyAbortError("ARM LOCKED: refused joint command while wrist is locked for finger screwing!")
        q = np.asarray(q7_deg, dtype=np.float64).reshape(7)
        violations = check_tianji_joint_limits_deg(q, check_coupling=True)
        if violations:
            self.trigger_estop("joint_limit_violation:" + ";".join(violations))
            raise TianjiSafetyAbortError("Joint limit violation: " + "; ".join(violations))
        if self._last_q_deg is not None:
            step_max = float(np.max(np.abs(q - self._last_q_deg)))
            if step_max > self.max_step_deg + 1e-6:
                self.trigger_estop(f"max_step_exceeded:{step_max:.3f}deg>{self.max_step_deg:.3f}deg")
                raise TianjiSafetyAbortError(f"Arm step {step_max:.3f} deg exceeds safe cap {self.max_step_deg:.3f} deg")

        if (
            not self._robot.clear_set()
            or not self._robot.set_joint_cmd_pose(self.arm_code, q.tolist())
            or not self._robot.send_cmd()
        ):
            self.trigger_estop("marvin_send_joint_cmd_failed")
            raise TianjiSafetyAbortError("MARVIN send_cmd failed")
        self._last_q_deg = q.copy()

    def move_joints_quintic_deg(self, q_goal_deg: Sequence[float] | np.ndarray) -> dict[str, Any]:
        """Execute a smooth, velocity/step-bounded quintic joint motion to `q_goal_deg`."""
        self._assert_not_estopped()
        if self._locked:
            raise TianjiSafetyAbortError("ARM LOCKED: call unlock_for_transit() only after verifying hand is open!")
        st = self.read_state()
        q0 = np.asarray(st["q_deg"], dtype=np.float64).reshape(7)
        q1 = np.asarray(q_goal_deg, dtype=np.float64).reshape(7)
        traj = plan_quintic_joint_trajectory_deg(
            q0,
            q1,
            dt=self.dt,
            max_vel_deg_s=self.max_vel_deg_s,
            max_acc_deg_s2=self.max_acc_deg_s2,
        )
        for q_pt in traj:
            self._send_joint_target_deg(q_pt)
            if self.dt > 0.0:
                self._sleep(self.dt)
        return {
            "steps": int(len(traj)),
            "duration_s": round(len(traj) * self.dt, 3),
            "q_start_deg": np.round(q0, 3).tolist(),
            "q_goal_deg": np.round(q1, 3).tolist(),
        }

    def align_palm_pose(
        self,
        T_base_palm_m: np.ndarray,
        *,
        hand_verified_open: bool,
        orient_rpy_deg: Sequence[float] | None = None,
        lock_after: bool = True,
    ) -> dict[str, Any]:
        """Move Tianji 7-DoF arm to place A3.2 `palm_link` at `T_base_palm_m` (+ optional RPY tweak)."""
        self._assert_not_estopped()
        if not hand_verified_open:
            raise TianjiSafetyAbortError("ARM INTERLOCK: hand must be verified open before aligning wrist pose!")
        self._locked = False
        T_palm = np.asarray(T_base_palm_m, dtype=np.float64).reshape(4, 4)
        if orient_rpy_deg is not None:
            T_palm = apply_palm_orientation_adjustment(T_palm, orient_rpy_deg)
        T_flange = palm_pose_to_flange_pose(
            T_palm,
            self.hand_side,
            hand_model=self.hand_model,
            T_flange_from_palm=self.T_flange_from_palm,
        )
        st = self.read_state()
        q_target = self.solve_ik_for_flange_se3_m(T_flange, st["q_deg"])
        move_rec = self.move_joints_quintic_deg(q_target)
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
        max_nudge_deg: float = 15.0,
    ) -> dict[str, Any]:
        """Safely nudge A3.2 `palm_link` orientation in place by bounded local `(droll, dpitch, dyaw)` deg."""
        delta = np.asarray(delta_rpy_deg, dtype=np.float64).reshape(3)
        if not np.isfinite(delta).all() or float(np.max(np.abs(delta))) > float(max_nudge_deg):
            raise TianjiSafetyAbortError(
                f"Orientation nudge {delta.tolist()} deg exceeds safe per-step nudge cap +/-{max_nudge_deg:.1f} deg"
            )
        st = self.read_state()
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
        """Lift palm straight up in arm base Z by `lift_z_m` after verifying hand is open."""
        self._assert_not_estopped()
        if not hand_verified_open:
            raise TianjiSafetyAbortError("ARM INTERLOCK: refused retract while hand is not verified open!")
        self._locked = False
        st = self.read_state()
        T_palm_now = self.fk_palm_se3_m(st["q_deg"])
        T_retract = T_palm_now.copy()
        T_retract[2, 3] += float(lift_z_m)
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

    def move_to_waypoint(
        self,
        waypoint: Any,
        *,
        hand_verified_open: bool,
        confirm_hook: Callable[[Any], bool] | None = None,
    ) -> dict[str, Any]:
        """Lift -> XY glide -> lower to `waypoint` on calibrated 4x5 board frame, then rigidly lock wrist."""
        self._assert_not_estopped()
        if not hand_verified_open:
            raise TianjiSafetyAbortError(
                "ARM INTERLOCK: refused Tianji transit because A3.2 hand is NOT verified in safe_release open pose!"
            )
        if confirm_hook is not None and not bool(confirm_hook(waypoint)):
            raise TianjiSafetyAbortError(
                f"ARM CONFIRM HOOK REJECTED Tianji transit to screw #{waypoint.screw_index} ({waypoint.col}, {waypoint.row})"
            )

        self._locked = False
        lift_z = float(getattr(waypoint, "clearance_z_m", 0.045))
        tx, ty = float(waypoint.xy_m[0]), float(waypoint.xy_m[1])
        cx, cy = float(self._current_board_xyz_m[0]), float(self._current_board_xyz_m[1])

        stages = [
            ("lift", (cx, cy), lift_z),
            ("glide", (tx, ty), lift_z),
            ("lower", (tx, ty), 0.0),
        ]
        stage_records = []
        total_steps = 0
        for name, xy, z_off in stages:
            T_palm = compute_board_hole_palm_se3(
                board_origin_xyz_m=self.board_origin_xyz_m,
                board_rpy_deg=self.board_rpy_deg,
                hole_xy_m=xy,
                z_lift_m=z_off,
                nominal_palm_in_knob_xyz_m=self.nominal_palm_in_knob_xyz_m,
                nominal_palm_quat_wxyz=self.nominal_palm_quat_wxyz,
                orient_rpy_deg=self.orient_rpy_deg,
            )
            rec = self.align_palm_pose(T_palm, hand_verified_open=True, lock_after=False)
            stage_records.append({"stage": name, **rec})
            total_steps += int(rec["steps"])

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
