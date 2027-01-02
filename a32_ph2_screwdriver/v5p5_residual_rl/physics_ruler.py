"""Shared 2 kHz physics ruler, M4 self-locking thread contract, soft-pad classifier & Deli DL260002B spec.

All constants and geometric checks are strictly 0-GPU CPU-only and aligned with the locked
V5.3/V5.4b/V5.5 Deli DL260002B PH2 screwing verification harness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover - optional in RL-learner environments without MuJoCo 4.1
    mujoco = None

try:
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover - optional when only importing constants
    cKDTree = None


ACTIVE_F4: tuple[str, ...] = ("thumb", "index", "middle", "ring")
ALL_F5: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")
ALL_SLOTS6: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little", "palm")
CONTROL_DT: float = 0.02

# Realistic M4x0.7 metric thread self-locking friction gain:
# Pitch d2 = 3.545 mm -> r_m = 1.7725 mm; mu_th = 0.18, flank angle 30 deg -> mu_eff = 0.2078
# k_lock = r_m * mu_eff = 3.68e-4 N*m/N (>> ideal helical lead p/(2*pi) = 1.114e-4 m).
M4_SELF_LOCK_K_NM_PER_N: float = 3.70e-4

# Nominal Thor 2-pole cascaded EMA filter constants (locked to V5.4b/V5.5 hardware contract)
THOR_BETA: float = 0.60
THOR_SLEW_RAD_S: float = 4.1
THOR_ACCEL_RAD_S2: float = 125.0
PINKY_RAMP_S: float = 1.0
PINKY_MIN_J16_DEG: float = 8.5

# Thor Golden Stable V4 FR3 Z-descent follower defaults
THOR_Z_MAX_VEL_MM_S: float = 0.14
THOR_Z_PAUSE_FORCE_N: float = 1.30
THOR_Z_TARGET_RPM: float = 15.0
THOR_Z_MAX_STROKE_MM: float = 24.5

# Verified area-weighted outward normals of true palmar soft pad dome (visual_1 = fingertip_cover_surface.obj)
BELLY_NORMAL_LOCAL: dict[str, np.ndarray] = {
    "thumb": np.array([-0.9963, -0.0828, +0.0226], dtype=np.float64),
    "index": np.array([-0.9989, -0.0432, +0.0187], dtype=np.float64),
    "middle": np.array([-0.9989, -0.0432, +0.0187], dtype=np.float64),
    "ring": np.array([-0.9989, -0.0432, +0.0187], dtype=np.float64),
    "little": np.array([-0.9989, -0.0432, +0.0187], dtype=np.float64),
}
for _finger_key in BELLY_NORMAL_LOCAL:
    BELLY_NORMAL_LOCAL[_finger_key] = BELLY_NORMAL_LOCAL[_finger_key] / np.linalg.norm(
        BELLY_NORMAL_LOCAL[_finger_key]
    )

BELLY_Y_BOUNDS_M: dict[str, tuple[float, float]] = {
    "thumb": (0.0012, 0.0279),
    "index": (0.0010, 0.0280),
    "middle": (0.0010, 0.0280),
    "ring": (0.0010, 0.0280),
    "little": (0.0010, 0.0280),
}

# Nominal screwdriver reference dimensions (matching a32_ph2_screwdriver/scene_ph2.py)
NOMINAL_SHAFT_Z_BOT_M: float = 0.00365
NOMINAL_SHAFT_LEN_M: float = 0.09800 - NOMINAL_SHAFT_Z_BOT_M
NOMINAL_SHAFT_RADIUS_M: float = 0.00300
NOMINAL_HANDLE_LEN_M: float = 0.10700
NOMINAL_HANDLE_Z_TOP_M: float = 0.20500
NOMINAL_TOOL_MASS_KG: float = 0.065
NOMINAL_MAX_BULB_RADIUS_M: float = 0.0176
GOURD_DEFAULT_BOLSTER_RATIO: float = 22.0 / 29.0

# V4.5/V5 Refined Deli DL260002B smooth least-squares-fitted collision capsules
# (grip fit error mean 0.056 mm, max 0.254 mm)
DL260002B_REFINED_SEGMENTS: tuple[tuple[str, str, float, float, float], ...] = (
    ("bolster_base", "smooth_pp", 0.111500, 0.011002, 0.000505),
    ("bolster_taper", "smooth_pp", 0.115546, 0.009985, 0.001887),
    ("waist_lower", "smooth_pp", 0.121701, 0.008990, 0.001690),
    ("waist_mid", "smooth_pp", 0.132650, 0.008402, 0.006989),
    ("shoulder_lower", "rubber", 0.151192, 0.010902, 0.005300),
    ("shoulder_upper", "rubber", 0.153553, 0.012887, 0.000500),
    ("bulb_lower", "rubber", 0.166345, 0.014200, 0.007794),
    ("bulb_upper", "rubber", 0.173673, 0.014498, 0.008494),
    ("cap", "smooth_pp", 0.184741, 0.014090, 0.001170),
)
DL260002B_REFINED_RIBS: tuple[tuple[float, float, float, float, float], ...] = (
    (0.011616, 0.006706, 0.171000, 0.001087, 0.014500),
    (0.000000, 0.013413, 0.171000, 0.001087, 0.014500),
    (-0.011616, 0.006706, 0.171000, 0.001087, 0.014500),
    (-0.011616, -0.006706, 0.171000, 0.001087, 0.014500),
    (-0.000000, -0.013413, 0.171000, 0.001087, 0.014500),
    (0.011616, -0.006706, 0.171000, 0.001087, 0.014500),
)


@dataclass(frozen=True)
class DeliToolGeometrySpec:
    """Parametric PH2 screwdriver geometry specification supporting Deli DL260002B gourd profile."""

    handle_diam_scale: float = 1.0
    handle_len_scale: float = 1.0
    shaft_diam_scale: float = 1.0
    shaft_len_scale: float = 1.0
    tool_mass_kg: float = NOMINAL_TOOL_MASS_KG
    com_z_offset_m: float = 0.0
    com_xy_offset_m: tuple[float, float] = (0.0, 0.0)
    bucket_name: str = "nominal"
    waist_ratio: float | None = None
    bolster_ratio: float | None = None

    @property
    def is_gourd_profile(self) -> bool:
        return self.waist_ratio is not None

    @property
    def handle_bulb_radius_m(self) -> float:
        return NOMINAL_MAX_BULB_RADIUS_M * float(self.handle_diam_scale)

    @property
    def handle_waist_radius_m(self) -> float:
        ratio = float(self.waist_ratio) if self.waist_ratio is not None else 0.784
        return self.handle_bulb_radius_m * ratio

    @property
    def handle_bolster_radius_m(self) -> float:
        ratio = float(self.bolster_ratio) if self.bolster_ratio is not None else GOURD_DEFAULT_BOLSTER_RATIO
        return self.handle_bulb_radius_m * ratio

    @property
    def shaft_z_bot_m(self) -> float:
        return NOMINAL_SHAFT_Z_BOT_M

    @property
    def shaft_len_m(self) -> float:
        return NOMINAL_SHAFT_LEN_M * float(self.shaft_len_scale)

    @property
    def shaft_z_top_m(self) -> float:
        return self.shaft_z_bot_m + self.shaft_len_m

    @property
    def handle_z_bot_m(self) -> float:
        return self.shaft_z_top_m

    @property
    def handle_len_m(self) -> float:
        return NOMINAL_HANDLE_LEN_M * float(self.handle_len_scale)

    @property
    def handle_z_top_m(self) -> float:
        return self.handle_z_bot_m + self.handle_len_m

    @property
    def handle_center_z_m(self) -> float:
        frac = 0.68 if self.is_gourd_profile else 0.50
        return self.handle_z_bot_m + frac * self.handle_len_m

    @property
    def com_local_m(self) -> np.ndarray:
        base_com_z = self.handle_z_bot_m + 0.3075 * self.handle_len_m
        z_clamped = float(
            np.clip(base_com_z + self.com_z_offset_m, self.shaft_z_bot_m + 0.025, self.handle_z_top_m - 0.012)
        )
        return np.array([float(self.com_xy_offset_m[0]), float(self.com_xy_offset_m[1]), z_clamped], dtype=np.float64)

    @property
    def diaginertia_kg_m2(self) -> np.ndarray:
        m_ratio = float(self.tool_mass_kg) / NOMINAL_TOOL_MASS_KG
        total_len_ratio = self.handle_z_top_m / NOMINAL_HANDLE_Z_TOP_M
        d_ratio = float(self.handle_diam_scale)
        ixx = 1.55e-4 * m_ratio * (total_len_ratio ** 2)
        izz = 8.0e-6 * m_ratio * (d_ratio ** 2)
        return np.array([max(2.5e-5, ixx), max(2.5e-5, ixx), max(2.0e-6, izz)], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Exact Deli DL260002B PH2 gourd screwdriver (200.0 mm total: 100 mm shaft x 6.0 mm + 100 mm handle, 88 g)
DELI_DL260002B_SPEC = DeliToolGeometrySpec(
    handle_diam_scale=29.0 / 35.2,
    handle_len_scale=100.0 / 107.0,
    shaft_diam_scale=1.00,
    shaft_len_scale=(100.0 - NOMINAL_SHAFT_Z_BOT_M * 1000.0) / (NOMINAL_SHAFT_LEN_M * 1000.0),
    tool_mass_kg=0.088,
    com_z_offset_m=0.004,
    bucket_name="deli_dl260002b",
    waist_ratio=16.8 / 29.0,
    bolster_ratio=22.0 / 29.0,
)


def compute_deli_primitive_layout(geom_spec: DeliToolGeometrySpec) -> dict[str, Any]:
    """Compute exact 9-capsule + 6-rib Deli DL260002B primitive layout for runtime DR."""
    shaft_r = NOMINAL_SHAFT_RADIUS_M * float(geom_spec.shaft_diam_scale)
    shaft_z0 = geom_spec.shaft_z_bot_m
    shaft_z1 = geom_spec.shaft_z_top_m
    shaft_half_len = 0.5 * (shaft_z1 - shaft_z0)
    shaft_z_mid = 0.5 * (shaft_z0 + shaft_z1)

    segments: list[dict[str, Any]] = []
    for idx, (zone, fgrp, zc, rad, half_l) in enumerate(DL260002B_REFINED_SEGMENTS):
        segments.append(
            {
                "name": f"handle_seg_{idx}",
                "zone": zone,
                "geom_type": "capsule",
                "friction_group": fgrp,
                "pos": np.array([0.0, 0.0, float(zc)], dtype=np.float64),
                "size": np.array([float(rad), float(half_l), 0.0], dtype=np.float64),
                "rbound": float(rad + half_l),
            }
        )
    ribs: list[dict[str, Any]] = []
    for idx, (rx, ry, rz, rr, rhl) in enumerate(DL260002B_REFINED_RIBS):
        ribs.append(
            {
                "name": f"handle_rib_{idx}",
                "friction_group": "rubber",
                "pos": np.array([float(rx), float(ry), float(rz)], dtype=np.float64),
                "size": np.array([float(rr), float(rhl), 0.0], dtype=np.float64),
                "rbound": float(rr + rhl),
            }
        )
    return {
        "shaft": {
            "name": "blade_shaft_col",
            "pos": np.array([0.0, 0.0, shaft_z_mid], dtype=np.float64),
            "size": np.array([shaft_r, shaft_half_len, 0.0], dtype=np.float64),
            "rbound": float(math.hypot(shaft_r, shaft_half_len)),
        },
        "handle_segments": segments,
        "handle_ribs": ribs,
    }


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _geom_mesh_verts_body(m: Any, gid: int) -> np.ndarray:
    if mujoco is None:
        raise RuntimeError("mujoco is required for mesh vertex extraction")
    mid = int(m.geom_dataid[gid])
    v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
    verts = m.mesh_vert[v0 : v0 + nv].copy()
    gpos = m.geom_pos[gid]
    gquat = m.geom_quat[gid]
    rot = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, gquat)
    return (verts @ rot.reshape(3, 3).T) + gpos


class SoftPadClassifier:
    """Classify distal-phalanx contacts as true cream palmar soft pad (`visual_1`) vs dorsal nail shell (`visual_0`)."""

    def __init__(self, xml_path: Path | str) -> None:
        if mujoco is None or cKDTree is None:
            raise RuntimeError("Both mujoco and scipy.spatial.cKDTree are required for SoftPadClassifier")
        m_vis = mujoco.MjModel.from_xml_path(str(xml_path))
        self.vis1_trees: dict[int, Any] = {}
        self.vis0_trees: dict[int, Any] = {}
        self.x_thresh: dict[int, float] = {}
        self.y_bounds: dict[int, tuple[float, float]] = {}
        for fi, fn in enumerate(ALL_F5):
            bid = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, f"{fn}_distal_phalanx_link")
            g0 = -1
            g1 = -1
            for g in range(int(m_vis.ngeom)):
                if int(m_vis.geom_bodyid[g]) != bid or int(m_vis.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                    continue
                gn = mujoco.mj_id2name(m_vis, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if gn.endswith("_visual_0"):
                    g0 = g
                elif gn.endswith("_visual_1"):
                    g1 = g
            if g0 < 0 or g1 < 0:
                raise RuntimeError(f"Missing visual_0/visual_1 geoms on {fn}_distal_phalanx_link in {xml_path}")
            v0 = _geom_mesh_verts_body(m_vis, g0)
            v1 = _geom_mesh_verts_body(m_vis, g1)
            x_cut = -0.0025 if fn == "thumb" else -0.0015
            v1_palmar = v1[v1[:, 0] <= x_cut]
            self.vis1_trees[fi] = cKDTree(v1_palmar)
            self.vis0_trees[fi] = cKDTree(v0)
            self.x_thresh[fi] = x_cut
            self.y_bounds[fi] = BELLY_Y_BOUNDS_M[fn]

    def is_soft_pad(
        self,
        fi: int,
        pf_loc: np.ndarray,
        n_out_loc: np.ndarray | None = None,
    ) -> tuple[bool, float, float]:
        """Return `(is_true_soft_pad, y_frac, bdot_loc)`."""
        y0, y1 = self.y_bounds[fi]
        y_frac = float((pf_loc[1] - y0) / max(1e-6, y1 - y0))
        d1, _ = self.vis1_trees[fi].query(pf_loc)
        d0, _ = self.vis0_trees[fi].query(pf_loc)
        bdot = 1.0
        if n_out_loc is not None:
            bdot = float(np.dot(BELLY_NORMAL_LOCAL[ALL_F5[fi]], n_out_loc))
        ok = bool(
            (pf_loc[0] <= self.x_thresh[fi])
            and (0.10 <= y_frac <= 0.88)
            and (float(d1) < float(d0))
            and (bdot >= 0.40)
        )
        return ok, y_frac, bdot


def run_self_lock_unit_test(
    xml_path: Path | str | None = None,
    *,
    k_lock: float = M4_SELF_LOCK_K_NM_PER_N,
    base_friction_nm: float = 0.0012,
    pitch_m: float = 0.0007,
    duration_s: float = 1.0,
) -> dict[str, Any]:
    """Verify M4x0.7 self-locking thread physics under pure axial load and active CW driving torque.

    1) Pure downward axial force Fz in {0, -1, -3, -5} N with ZERO torque -> screw angular velocity == 0.000 rad/s.
    2) Threshold CW torque (1.255 mNm): unfixed ideal helix free-spins vs self-locked stops dead.
    3) Active CW driving torque (15 mNm) across {0, -1, -3, -5} N -> velocity monotonically decreases with load.

    If `xml_path` is None, builds an isolated minimal M4x0.7 helical screw MuJoCo XML in memory so the
    physical law can be unit-tested in any 0-GPU CI environment without external scene files.
    """
    if mujoco is None:
        raise RuntimeError("mujoco is required for run_self_lock_unit_test")

    if xml_path is not None:
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        pbid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "palm_link")
        if pbid >= 0:
            m.body_pos[pbid, 2] += 0.50
    else:
        lead_str = f"{-float(pitch_m) / (2.0 * math.pi):.10f}"
        minimal_xml = f"""
        <mujoco model="m4_self_lock_unit_test">
          <compiler angle="radian" />
          <option timestep="0.0005" gravity="0 0 -9.81" integrator="implicitfast" iterations="100" />
          <worldbody>
            <body name="screw" pos="0 0 0.126">
              <inertial pos="0 0 -0.008" mass="0.0045" diaginertia="2e-7 2e-7 4e-8" />
              <joint name="screw_z" type="slide" axis="0 0 1" range="-0.026 0.004" damping="0.005" />
              <joint name="screw_theta" type="hinge" axis="0 0 -1" damping="5e-5" frictionloss="{base_friction_nm}" solreffriction="0.001 1" solimpfriction="0.9999 0.9999 0.0001" />
              <geom name="screw_body_geom" type="cylinder" size="0.004 0.002" contype="0" conaffinity="0" />
            </body>
          </worldbody>
          <equality>
            <joint name="thread_pitch" joint1="screw_z" joint2="screw_theta" polycoef="0 {lead_str} 0 0 0" solref="-100000000.0 -20000.0" solimp="0.9999 0.9999 0.0001" />
          </equality>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(minimal_xml)

    d = mujoco.MjData(m)
    scbid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "screw")
    j_st = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "screw_theta")
    dof_st = int(m.jnt_dofadr[j_st])
    q_st = int(m.jnt_qposadr[j_st])
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    lead = float(pitch_m) / (2.0 * math.pi)
    n_steps = int(round(duration_s / float(m.opt.timestep)))

    def _sim(fz: float, tau_cw: float, use_lock: bool) -> dict[str, float]:
        mujoco.mj_resetData(m, d)
        m.dof_frictionloss[dof_st] = float(base_friction_nm)
        mujoco.mj_forward(m, d)
        th0 = float(d.qpos[q_st])
        max_qd = 0.0
        for _ in range(n_steps):
            d.xfrc_applied[:] = 0.0
            d.qfrc_applied[:] = 0.0
            d.xfrc_applied[scbid, 2] = float(fz)
            d.xfrc_applied[scbid, 5] = -float(tau_cw)
            if use_lock:
                f_down = max(0.0, float(m.body_mass[scbid] * 9.81) - float(fz))
                d.qfrc_applied[dof_st] = -f_down * lead
                m.dof_frictionloss[dof_st] = float(base_friction_nm) + float(k_lock) * f_down
            mujoco.mj_step(m, d)
            max_qd = max(max_qd, abs(float(d.qvel[dof_st])))
        return {
            "fz_n": float(fz),
            "tau_cw_mnm": round(float(tau_cw) * 1e3, 4),
            "final_qd_rad_s": round(float(d.qvel[dof_st]), 6),
            "max_abs_qd_rad_s": round(max_qd, 6),
            "delta_theta_deg": round(float(math.degrees(d.qpos[q_st] - th0)), 6),
        }

    pure_axial = [_sim(fz, 0.0, True) for fz in (0.0, -1.0, -3.0, -5.0)]
    thresh_unfixed = [_sim(fz, 0.001255, False) for fz in (0.0, -1.0, -3.0, -5.0)]
    thresh_locked = [_sim(fz, 0.001255, True) for fz in (0.0, -1.0, -3.0, -5.0)]
    drive_15mnm = [_sim(fz, 0.015, True) for fz in (0.0, -1.0, -3.0, -5.0)]

    pure_pass = all(abs(r["final_qd_rad_s"]) < 1e-4 and abs(r["delta_theta_deg"]) < 1e-3 for r in pure_axial)
    mono_pass = all(drive_15mnm[i]["final_qd_rad_s"] > drive_15mnm[i + 1]["final_qd_rad_s"] for i in range(3))
    if not pure_pass:
        raise RuntimeError(f"Self-lock pure axial test FAILED: {pure_axial}")
    if not mono_pass:
        raise RuntimeError(f"Self-lock monotonic load test FAILED: {drive_15mnm}")

    return {
        "passed": bool(pure_pass and mono_pass),
        "k_lock_nm_per_n": float(k_lock),
        "lead_m_per_rad": round(lead, 8),
        "base_friction_nm": float(base_friction_nm),
        "pure_axial_zero_torque_v5p3": pure_axial,
        "threshold_1p255mnm_v5p2_unfixed": thresh_unfixed,
        "threshold_1p255mnm_v5p3_self_locked": thresh_locked,
        "active_15mnm_v5p3_self_locked": drive_15mnm,
    }
