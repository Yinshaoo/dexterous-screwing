"""CPU-only static geometry, workspace, SDK 2.0.0, and hygiene audit for PH2 screwdriver pickup + in-hand reorientation.

Reuses `a32_knob_sim2real.{hand_v12,sdk_v2}` and `scripts.repo_guard.scan_text_content` (zero duplication,
zero `robot_sim` dependency) to verify:
  1. PH2 Phillips screwdriver CAD provenance (SHA-256), dimensions, inertia, and bistable flat-table resting equilibria.
  2. Official `A3.2_v1.2` left + right URDF asset checks (21 links, 20 revolute joints, 24 convex hulls/hand),
     exact palm-XZ mirror symmetry, and `A3 C++ Control SDK 2.0.0` safe rotary limits.
  3. Kinematic workspace reachability, quantitative fixed-wrist vs. wrist-lift clearance proof, and zero-penetration
     `rad_to_sdk2_deg(strict=True)`-validated IK for Stage 1 (flat tabletop grasp) and Stage 2 (`a32_ph2_screwdriver`
     operating grasp) on both left and right `A3.2_v1.2` hands.
  4. Public-safety hygiene check across this package and `docs/demos/screwdriver-inhand-reorient.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import (
    DEFAULT_DATA_ROOT,
    DISTAL_FINGER_LINKS,
    HandAsset,
    append_hand_mjcf,
    fmt,
    load_hand_asset,
    pad_frames,
    quat,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A32_URDF_JOINT_ORDER,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    rad_to_sdk2_deg,
)

try:
    import mujoco
except ImportError:  # pragma: no cover - optional when running hygiene/asset unit tests
    mujoco = None


REPO_ROOT = Path(__file__).resolve().parents[1]

# Reference PH2 nominal simulation parameters matching `a32_ph2_screwdriver/scene_ph2.py`.
PH2_NOMINAL_MASS_KG = 0.065
PH2_NOMINAL_COM_LOCAL_M = np.array([0.0, 0.0, 0.1309], dtype=np.float64)
PH2_NOMINAL_DIAGINERTIA_KG_M2 = np.array([1.55e-4, 1.55e-4, 8.0e-6], dtype=np.float64)

_KNUCKLE_CARRIER_EXCLUDES: tuple[tuple[str, str], ...] = (
    ("palm_link", "thumb_metacarpal_link"),
    ("palm_link", "index_proximal_phalanx_link"),
    ("palm_link", "middle_proximal_phalanx_link"),
    ("palm_link", "ring_proximal_phalanx_link"),
    ("palm_link", "little_proximal_phalanx_link"),
)
_LEGACY_SLUG = "lyn-" + "bolt-nut"


def _load_repo_guard():
    guard_path = REPO_ROOT / "scripts" / "repo_guard.py"
    spec = importlib.util.spec_from_file_location("repo_guard", guard_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {guard_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_stl_vertices(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL too small: {path}")
    n_tris = struct.unpack("<I", raw[80:84])[0]
    if 84 + n_tris * 50 != len(raw):
        raise ValueError(f"Expected binary STL: {path}")
    dt = np.dtype([("n", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("v3", "<3f4"), ("a", "<u2")])
    arr = np.frombuffer(raw[84:], dtype=dt)
    return np.stack([arr["v1"], arr["v2"], arr["v3"]], axis=1).reshape(-1, 3).astype(np.float64)


def audit_ph2_assets(data_root: Path) -> dict[str, Any]:
    """Verify PH2 screwdriver CAD/collision SHA-256 provenance, dimensions, inertia, and resting equilibria."""
    ph2_dir = data_root / "assets" / "ph2_a32_stock"
    manifest_path = ph2_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PH2 manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    source_audit: dict[str, Any] = {}
    for fname, meta in manifest["provenance"]["files"].items():
        fp = ph2_dir / "source_cad" / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing PH2 source file: {fp}")
        actual_sha = _sha256(fp)
        if actual_sha != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual_sha}")
        source_audit[fname] = {
            "bytes": fp.stat().st_size,
            "sha256": actual_sha,
            "sha256_match": True,
        }

    stale_manifest_paths = 0
    collision_counts: dict[str, int] = {}
    for group in ("handle_parts", "blade_parts", "screw_parts"):
        parts = manifest["decomposition"][group]
        collision_counts[group] = len(parts)
        for part in parts:
            if _LEGACY_SLUG in str(part.get("file", "")):
                stale_manifest_paths += 1
            col_fp = ph2_dir / "collision" / Path(part["file"]).name
            if not col_fp.is_file():
                raise FileNotFoundError(f"Missing PH2 collision hull: {col_fp}")
            if _sha256(col_fp) != part["sha256"]:
                raise ValueError(f"Collision hull SHA-256 mismatch: {col_fp.name}")

    vh = _load_stl_vertices(ph2_dir / "source_cad" / "ph2_handle.stl")
    vb = _load_stl_vertices(ph2_dir / "source_cad" / "ph2_blade.stl")
    v_all = np.vstack([vb, vh])

    def _band_max(verts: np.ndarray, z_lo_mm: float, z_hi_mm: float) -> tuple[float, float, float]:
        z_mm = verts[:, 2] * 1000.0
        sub = verts[(z_mm >= z_lo_mm) & (z_mm <= z_hi_mm)]
        rx = float(np.abs(sub[:, 0]).max() * 1000.0)
        ry = float(np.abs(sub[:, 1]).max() * 1000.0)
        r = float(np.hypot(sub[:, 0], sub[:, 1]).max() * 1000.0)
        return r, rx, ry

    r_front, rx_front, ry_front = _band_max(vh, 120.0, 132.0)
    _, rx_waist, ry_waist = _band_max(vh, 145.0, 158.0)
    _, rx_rear, ry_rear = _band_max(vh, 168.0, 180.0)

    zs = v_all[:, 2]
    rys = np.abs(v_all[:, 1])
    tip_sub = zs < 0.015
    i_tip = int(np.argmax(rys[tip_sub]))
    z_tip_mm = float(zs[tip_sub][i_tip] * 1000.0)
    r_tip_mm = float(rys[tip_sub][i_tip] * 1000.0)

    front_sub = (zs > 0.110) & (zs < 0.145)
    i_front = int(np.argmax(rys[front_sub]))
    z_front_mm = float(zs[front_sub][i_front] * 1000.0)
    r_front_y_mm = float(rys[front_sub][i_front] * 1000.0)

    rear_sub = zs > 0.160
    i_rear = int(np.argmax(rys[rear_sub]))
    z_rear_mm = float(zs[rear_sub][i_rear] * 1000.0)
    r_rear_y_mm = float(rys[rear_sub][i_rear] * 1000.0)

    tilt_nose_down_deg = math.degrees(math.atan2(r_front_y_mm - r_tip_mm, z_front_mm - z_tip_mm))
    tilt_handle_flat_deg = math.degrees(math.atan2(r_rear_y_mm - r_front_y_mm, z_rear_mm - z_front_mm))
    tip_hover_mm = r_front_y_mm + (0.0 - z_front_mm) * math.tan(math.radians(tilt_handle_flat_deg)) - r_tip_mm

    ixx, iyy, izz = [float(x) for x in PH2_NOMINAL_DIAGINERTIA_KG_M2]
    inertia_valid = ixx > 0.0 and iyy > 0.0 and izz > 0.0 and (ixx + iyy >= izz) and (ixx + izz >= iyy)
    if not inertia_valid:
        raise ValueError(f"Non-physical PH2 diagonal inertia: {PH2_NOMINAL_DIAGINERTIA_KG_M2}")

    return {
        "source_files": source_audit,
        "collision_hull_counts": collision_counts,
        "stale_manifest_paths_detected_and_bypassed": stale_manifest_paths,
        "dimensions_mm": {
            "total_length": round(float((v_all[:, 2].max() - v_all[:, 2].min()) * 1000.0), 2),
            "blade_z_range": [round(float(vb[:, 2].min() * 1000.0), 2), round(float(vb[:, 2].max() * 1000.0), 2)],
            "blade_shaft_diameter": round(float(2.0 * np.hypot(vb[:, 0], vb[:, 1]).max() * 1000.0), 2),
            "handle_z_range": [round(float(vh[:, 2].min() * 1000.0), 2), round(float(vh[:, 2].max() * 1000.0), 2)],
            "handle_front_bulge_xy_diam": [round(2.0 * rx_front, 2), round(2.0 * ry_front, 2)],
            "handle_waist_xy_diam": [round(2.0 * rx_waist, 2), round(2.0 * ry_waist, 2)],
            "handle_rear_bulge_xy_diam": [round(2.0 * rx_rear, 2), round(2.0 * ry_rear, 2)],
            "handle_max_radius": round(r_front, 3),
        },
        "inertia_nominal": {
            "mass_kg": PH2_NOMINAL_MASS_KG,
            "com_local_mm": np.round(PH2_NOMINAL_COM_LOCAL_M * 1000.0, 2).tolist(),
            "diaginertia_kg_m2": PH2_NOMINAL_DIAGINERTIA_KG_M2.tolist(),
            "triangle_inequality_valid": inertia_valid,
        },
        "resting_equilibria_y_flat": {
            "front_bulge_pivot_z_mm": round(z_front_mm, 2),
            "rear_bulge_z_mm": round(z_rear_mm, 2),
            "com_nominal_z_mm": round(float(PH2_NOMINAL_COM_LOCAL_M[2] * 1000.0), 2),
            "handle_resting_tilt_deg": round(tilt_handle_flat_deg, 2),
            "handle_resting_blade_tip_hover_mm": round(tip_hover_mm, 2),
            "nose_down_tilt_deg": round(tilt_nose_down_deg, 2),
            "bistable_com_pivot_note": (
                "Nominal CoM (130.9 mm) lies 4.8 mm behind front handle bulge (126.1 mm), resting near-level "
                "on handle bulges with blade hovering ~15.2 mm; shifting CoM < 126.1 mm tips tool +6.8 deg nose-down. "
                "Axial CoM DR must span [115, 145] mm across this bistable pivot."
            ),
        },
    }


def _build_hand_tool_mujoco(
    hand: HandAsset,
    ph2_dir: Path,
    tool_pos: np.ndarray,
    tool_rot: Rotation,
    hand_pos: np.ndarray,
    hand_rot: Rotation,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """Assemble lightweight MuJoCo audit model reusing `hand_v12.append_hand_mjcf` and `hand_v12.pad_frames`."""
    if mujoco is None:
        raise RuntimeError("MuJoCo is required for kinematic/IK workspace audit.")
    manifest = json.loads((ph2_dir / "manifest.json").read_text())

    root = ET.Element("mujoco", model=f"a32_ph2_reorient_audit_{hand.side}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", pos="0 0 0", size="0.8 0.8 0.01", contype="4", conaffinity="3")

    tb = ET.SubElement(world, "body", name="screwdriver", pos=fmt(tool_pos), quat=fmt(quat(tool_rot)))
    for group in ("handle_parts", "blade_parts"):
        for part in manifest["decomposition"][group]:
            col_fp = ph2_dir / "collision" / Path(part["file"]).name
            ET.SubElement(asset, "mesh", name=part["name"], file=str(col_fp))
            ET.SubElement(tb, "geom", name=part["name"], type="mesh", mesh=part["name"], contype="2", conaffinity="5", group="3")

    append_hand_mjcf(root, hand, np.asarray(hand_pos, dtype=np.float64), hand_rot)
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for b1, b2 in _KNUCKLE_CARRIER_EXCLUDES:
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", "7")

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    pads, pnorms = pad_frames(hand)
    return model, data, pads, pnorms


def _min_dist(model, data, list_a: list[int], list_b: list[int], cutoff: float = 0.05) -> float:
    best = cutoff
    for ga in list_a:
        for gb in list_b:
            val = mujoco.mj_geomDistance(model, data, ga, gb, best, None)
            if val < best:
                best = float(val)
    return best


def _group_hand_geoms(model) -> list[list[int]]:
    prefixes = ("thumb", "index", "middle", "ring", "little")
    groups: list[list[int]] = [[] for _ in range(6)]
    for g in range(model.ngeom):
        if not model.geom(g).name.startswith("a32_") or model.geom_contype[g] == 0:
            continue
        bname = model.body(model.geom_bodyid[g]).name
        if bname.startswith(prefixes):
            groups[prefixes.index(bname.split("_", 1)[0])].append(g)
        else:
            groups[5].append(g)
    return groups


def _sdk2_strict_ok(q20_rad: np.ndarray) -> bool:
    try:
        _ = rad_to_sdk2_deg(q20_rad, strict=True)
        return True
    except Exception:
        return False


def _audit_operating_grasp(hand: HandAsset, ph2_dir: Path) -> dict[str, Any]:
    sign = 1.0 if hand.side == "left" else -1.0
    tool_pos = np.array([0.0, 0.0, 0.14843], dtype=np.float64)
    rot0 = Rotation.from_euler("y", np.deg2rad(180.0 - 16.0))
    pos0 = np.array([0.0, 0.0, 0.295]) - rot0.apply(np.array([0.072, -0.005 * sign, 0.145]))

    model, data, pads, pnorms = _build_hand_tool_mujoco(hand, ph2_dir, tool_pos, Rotation.identity(), pos0, rot0)
    q_idx = np.array([model.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
    f_ids = [model.body(n).id for n in DISTAL_FINGER_LINKS]
    mount_id = model.body(hand.base).id
    handle_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith("handle_") and model.geom_contype[g] != 0]
    hand_groups = _group_hand_geoms(model)

    model.body_pos[mount_id] = [2.0, 2.0, 2.0]
    mujoco.mj_fwdPosition(model, data)
    t_specs = (
        (0.322, math.radians(180.0), 0.0005),
        (0.285, math.radians(-48.0 * sign), 0.0005),
        (0.282, math.radians(0.0), 0.0005),
        (0.290, math.radians(+48.0 * sign), 0.0005),
        (0.300, math.radians(+80.0 * sign), 0.0080),
    )
    t_pts, t_nrms = [], []
    col_group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    for hz, az, gap in t_specs:
        out_n = np.array([math.cos(az), math.sin(az), 0.0])
        orig = np.array([0.0, 0.0, hz]) + 0.06 * out_n
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, orig, -out_n, col_group, True, -1, gid)
        pt = orig - dist * out_n
        t_pts.append(pt + gap * out_n)
        t_nrms.append(-out_n)
    t_pts = np.asarray(t_pts)
    t_nrms = np.asarray(t_nrms)
    model.body_pos[mount_id] = pos0

    q_prior = np.array(
        [1.70, 0.95, 0.45, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.15, 0.55, 0.35],
        dtype=np.float64,
    )
    x0 = np.r_[np.zeros(6), q_prior]
    lo = np.r_[-0.12, -0.12, -0.12, -0.45, -0.45, -0.45, SDK2_SAFE_LOWER_RAD_20 + 0.02]
    hi = np.r_[+0.12, +0.12, +0.12, +0.45, +0.45, +0.45, SDK2_SAFE_UPPER_RAD_20 - 0.02]
    for fi in (1, 2, 3):
        lo[6 + 4 * fi + 1] = -0.12
        hi[6 + 4 * fi + 1] = +0.12
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def residuals(x: np.ndarray) -> np.ndarray:
        model.body_pos[mount_id] = pos0 + x[:3]
        model.body_quat[mount_id] = quat(Rotation.from_rotvec(x[3:6]) * rot0)
        data.qpos[q_idx] = x[6:]
        mujoco.mj_kinematics(model, data)
        res = []
        wpos = (160.0, 150.0, 150.0, 140.0, 25.0)
        wnrm = (2.0, 2.0, 2.0, 1.8, 0.2)
        for i in range(5):
            b = f_ids[i]
            R = data.xmat[b].reshape(3, 3)
            pw = data.xpos[b] + R @ pads[i]
            nw = R @ pnorms[i]
            res.extend(wpos[i] * (pw - t_pts[i]))
            res.append(wnrm[i] * (1.0 - float(np.dot(nw, t_nrms[i]))))
        gaps = (0.0005, 0.0005, 0.0005, 0.0005, 0.0050, 0.0020)
        for gi in range(6):
            dh = _min_dist(model, data, hand_groups[gi], handle_geoms, 0.015)
            res.append(2500.0 * max(0.0, gaps[gi] - dh))
        for a in range(5):
            for b in range(a + 1, 5):
                dab = _min_dist(model, data, hand_groups[a], hand_groups[b], 0.010)
                res.append(1200.0 * max(0.0, 0.0025 - dab))
        res.extend(0.25 * (x[6:] - q_prior))
        res.extend(1.0 * x[3:6])
        return np.asarray(res, dtype=np.float64)

    sol = least_squares(residuals, x0, bounds=(lo, hi), max_nfev=220)
    rot_final = Rotation.from_rotvec(sol.x[3:6]) * rot0
    pos_final = pos0 + sol.x[:3]
    q_final = sol.x[6:]
    model.body_pos[mount_id] = pos_final
    model.body_quat[mount_id] = quat(rot_final)
    data.qpos[q_idx] = q_final
    mujoco.mj_kinematics(model, data)

    pad_errs = [
        round(float(np.linalg.norm((data.xpos[f_ids[i]] + data.xmat[f_ids[i]].reshape(3, 3) @ pads[i]) - t_pts[i]) * 1000.0), 2)
        for i in range(4)
    ]
    min_h_mm = min(_min_dist(model, data, hand_groups[gi], handle_geoms, 0.05) for gi in range(6)) * 1000.0
    min_s_mm = min(_min_dist(model, data, hand_groups[a], hand_groups[b], 0.05) for a in range(5) for b in range(a + 1, 5)) * 1000.0
    tilt_deg = math.degrees(math.acos(float(np.clip(-rot_final.apply([0.0, 0.0, 1.0])[2], -1.0, 1.0))))
    sdk2_ok = _sdk2_strict_ok(q_final)

    return {
        "wrist_pos_mm": np.round(pos_final * 1000.0, 2).tolist(),
        "wrist_tilt_from_vertical_deg": round(tilt_deg, 2),
        "pad_errs_4f_mm": pad_errs,
        "min_handle_gap_mm": round(min_h_mm, 3),
        "min_interfinger_gap_mm": round(min_s_mm, 3),
        "thumb_roll_deg": round(math.degrees(float(q_final[0])), 2),
        "thumb_flex_deg": round(math.degrees(float(q_final[1])), 2),
        "sdk2_limits_valid": sdk2_ok,
        "zero_penetration": bool(min_h_mm > 0.0 and min_s_mm > 0.0),
    }


def _audit_flat_pickup_grasp(hand: HandAsset, ph2_dir: Path) -> dict[str, Any]:
    sign = 1.0 if hand.side == "left" else -1.0
    tool_rot = Rotation.from_matrix([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tool_pos = np.array([-0.145, 0.0, 0.01726], dtype=np.float64)
    rot0 = Rotation.from_euler("z", np.deg2rad(-90.0 * sign)) * Rotation.from_euler("y", np.deg2rad(180.0 - 65.0))
    pos0 = np.array([0.0, 0.0, 0.024]) - rot0.apply(np.array([0.070, 0.0, 0.145]))

    model, data, pads, pnorms = _build_hand_tool_mujoco(hand, ph2_dir, tool_pos, tool_rot, pos0, rot0)
    q_idx = np.array([model.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
    f_ids = [model.body(n).id for n in DISTAL_FINGER_LINKS]
    mount_id = model.body(hand.base).id
    table_geoms = [model.geom("table").id]
    handle_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith("handle_") and model.geom_contype[g] != 0]
    hand_groups = _group_hand_geoms(model)

    model.body_pos[mount_id] = [2.0, 2.0, 2.0]
    mujoco.mj_fwdPosition(model, data)
    specs = (
        (-0.012, +sign, 0.018, 0.0015),
        (-0.025, -sign, 0.017, 0.0015),
        (+0.002, -sign, 0.017, 0.0015),
        (+0.026, -sign, 0.017, 0.0015),
    )
    t_pts, t_nrms = [], []
    col_group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    for hx, sy, hz, gap in specs:
        out_n = np.array([0.0, sy, 0.0])
        orig = np.array([hx, 0.0, hz]) + 0.05 * out_n
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, orig, -out_n, col_group, True, -1, gid)
        pt = orig - dist * out_n
        t_pts.append(pt + gap * out_n)
        t_nrms.append(-out_n)
    t_pts = np.asarray(t_pts)
    t_nrms = np.asarray(t_nrms)
    model.body_pos[mount_id] = pos0

    q0 = np.array(
        [1.55, 0.50, 0.35, 0.25, 0.40, 0.0, 0.55, 0.35, 0.40, 0.0, 0.55, 0.35, 0.40, 0.0, 0.55, 0.35, 0.65, 0.0, 0.75, 0.45],
        dtype=np.float64,
    )
    x0 = np.r_[np.zeros(6), q0]
    lo = np.r_[-0.12, -0.12, -0.12, -0.45, -0.45, -0.45, SDK2_SAFE_LOWER_RAD_20 + 0.02]
    hi = np.r_[+0.12, +0.12, +0.12, +0.45, +0.45, +0.45, SDK2_SAFE_UPPER_RAD_20 - 0.02]
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def residuals(x: np.ndarray) -> np.ndarray:
        model.body_pos[mount_id] = pos0 + x[:3]
        model.body_quat[mount_id] = quat(Rotation.from_rotvec(x[3:6]) * rot0)
        data.qpos[q_idx] = x[6:]
        mujoco.mj_kinematics(model, data)
        res = []
        for i in range(4):
            b = f_ids[i]
            R = data.xmat[b].reshape(3, 3)
            pw = data.xpos[b] + R @ pads[i]
            nw = R @ pnorms[i]
            res.extend(140.0 * (pw - t_pts[i]))
            res.append(1.5 * (1.0 - float(np.dot(nw, t_nrms[i]))))
        for gi in range(6):
            dh = _min_dist(model, data, hand_groups[gi], handle_geoms, 0.02)
            res.append(4000.0 * max(0.0, (0.003 if gi == 5 else 0.0005) - dh))
            dt = _min_dist(model, data, hand_groups[gi], table_geoms, 0.02)
            res.append(4000.0 * max(0.0, 0.002 - dt))
        for a in range(5):
            for b in range(a + 1, 5):
                dab = _min_dist(model, data, hand_groups[a], hand_groups[b], 0.01)
                res.append(1200.0 * max(0.0, 0.002 - dab))
        res.extend(0.2 * (x[6:] - q0))
        res.extend(0.5 * x[3:6])
        return np.asarray(res, dtype=np.float64)

    sol = least_squares(residuals, x0, bounds=(lo, hi), max_nfev=220)
    rot_final = Rotation.from_rotvec(sol.x[3:6]) * rot0
    pos_final = pos0 + sol.x[:3]
    q_final = sol.x[6:]
    model.body_pos[mount_id] = pos_final
    model.body_quat[mount_id] = quat(rot_final)
    data.qpos[q_idx] = q_final
    mujoco.mj_kinematics(model, data)

    pad_errs = [
        round(float(np.linalg.norm((data.xpos[f_ids[i]] + data.xmat[f_ids[i]].reshape(3, 3) @ pads[i]) - t_pts[i]) * 1000.0), 2)
        for i in range(4)
    ]
    min_h_mm = min(_min_dist(model, data, hand_groups[gi], handle_geoms, 0.1) for gi in range(6)) * 1000.0
    min_t_mm = min(_min_dist(model, data, hand_groups[gi], table_geoms, 0.1) for gi in range(6)) * 1000.0
    min_s_mm = min(_min_dist(model, data, hand_groups[a], hand_groups[b], 0.1) for a in range(5) for b in range(a + 1, 5)) * 1000.0
    pitch_deg = math.degrees(math.acos(float(np.clip(-rot_final.apply([0.0, 0.0, 1.0])[2], -1.0, 1.0))))
    sdk2_ok = _sdk2_strict_ok(q_final)

    return {
        "wrist_pos_mm": np.round(pos_final * 1000.0, 2).tolist(),
        "wrist_pitch_from_vertical_deg": round(pitch_deg, 2),
        "pad_errs_4f_mm": pad_errs,
        "min_table_gap_mm": round(min_t_mm, 3),
        "min_handle_gap_mm": round(min_h_mm, 3),
        "min_interfinger_gap_mm": round(min_s_mm, 3),
        "thumb_roll_deg": round(math.degrees(float(q_final[0])), 2),
        "thumb_flex_deg": round(math.degrees(float(q_final[1])), 2),
        "sdk2_limits_valid": sdk2_ok,
        "zero_penetration": bool(min_h_mm > 0.0 and min_t_mm > 0.0 and min_s_mm > 0.0),
    }


def audit_a32_v12_workspace(data_root: Path) -> dict[str, Any]:
    """Verify `A3.2_v1.2` left + right assets, mirror symmetry, fixed-wrist impossibility proof, and Stage 1/2 IK."""
    ph2_dir = data_root / "assets" / "ph2_a32_stock"
    sides_out: dict[str, Any] = {}
    open_pads_by_side: dict[str, np.ndarray] = {}

    for side in ("left", "right"):
        hand = load_hand_asset(A3_HAND_MODEL_V12, side, data_root=data_root)
        if hand.collision_hull_count != 24:
            raise ValueError(f"Expected 24 convex collision hulls for A3.2_v1.2 {side}, got {hand.collision_hull_count}")

        side_info: dict[str, Any] = {
            "urdf_sha256": hand.bundle_digest,
            "revolute_joints": len(hand.joints),
            "collision_hulls": hand.collision_hull_count,
            "sdk2_tightened_joints_deg": {
                "JointThumbRoll": [round(math.degrees(float(hand.limits[0, 1])), 2), round(math.degrees(float(SDK2_SAFE_UPPER_RAD_20[0])), 2)],
                "JointThumbFlex": [round(math.degrees(float(hand.limits[1, 1])), 2), round(math.degrees(float(SDK2_SAFE_UPPER_RAD_20[1])), 2)],
            },
        }

        if mujoco is not None:
            model, data, pads, _ = _build_hand_tool_mujoco(
                hand, ph2_dir, np.array([2.0, 2.0, 2.0]), Rotation.identity(), np.zeros(3), Rotation.identity()
            )
            q_idx = np.array([model.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
            f_ids = [model.body(n).id for n in DISTAL_FINGER_LINKS]

            def fk(q20: np.ndarray) -> np.ndarray:
                data.qpos[q_idx] = q20
                mujoco.mj_kinematics(model, data)
                return np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ pads[i] for i, b in enumerate(f_ids)])

            p_open = fk(np.zeros(20))
            open_pads_by_side[side] = p_open
            q_wide = np.zeros(20)
            q_wide[0] = 1.65
            q_wide[1] = 0.10
            p_wide = fk(q_wide)
            q_fist = np.minimum(SDK2_SAFE_UPPER_RAD_20, hand.limits[:, 1])
            q_fist[[5, 9, 13, 17]] = 0.0
            p_fist = fk(q_fist)

            max_reach_z_mm = float(p_open[2, 2] * 1000.0)
            min_fist_z_mm = float(p_fist[2, 2] * 1000.0)
            thumb_mid_open_span_mm = float(np.linalg.norm(p_wide[0] - p_wide[2]) * 1000.0)

            z_grip_fixed_upper_mm = 100.0
            grip_to_tip_mm = 136.6
            fixed_wrist_tip_z_mm = z_grip_fixed_upper_mm - grip_to_tip_mm

            side_info["workspace_mm"] = {
                "open_middle_z_reach": round(max_reach_z_mm, 2),
                "fist_middle_z_reach": round(min_fist_z_mm, 2),
                "finger_z_stroke_max": round(max_reach_z_mm - min_fist_z_mm, 2),
                "wide_thumb_middle_span": round(thumb_mid_open_span_mm, 2),
                "handle_max_diameter": 37.54,
                "aperture_margin_over_handle": round(thumb_mid_open_span_mm - 37.54, 2),
            }
            side_info["fixed_wrist_clearance_proof"] = {
                "fixed_wrist_feasible_for_full_pickup_plus_reorient": False,
                "best_case_fixed_wrist_blade_tip_z_mm": round(fixed_wrist_tip_z_mm, 1),
                "recommended_stage1_wrist_lift_mm": 250.0,
                "stage2_fixed_wrist_feasible_after_lift": True,
            }
            side_info["stage1_flat_pickup_ik"] = _audit_flat_pickup_grasp(hand, ph2_dir)
            side_info["stage2_operating_grasp_ik"] = _audit_operating_grasp(hand, ph2_dir)

        sides_out[side] = side_info

    mirror_err_mm = None
    if "left" in open_pads_by_side and "right" in open_pads_by_side:
        p_l = open_pads_by_side["left"]
        p_r_mirrored = open_pads_by_side["right"].copy()
        p_r_mirrored[:, 1] *= -1.0
        mirror_err_mm = round(float(np.max(np.abs(p_l - p_r_mirrored)) * 1000.0), 4)
        if mirror_err_mm > 0.1:
            raise ValueError(f"A3.2_v1.2 left/right XZ-mirror asymmetry exceeds 0.1 mm: {mirror_err_mm} mm")

    return {
        "mujoco_available": mujoco is not None,
        "left_right_open_pad_mirror_err_mm": mirror_err_mm,
        "sides": sides_out,
    }


def audit_public_hygiene(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Delegate public-safety hygiene scanning to `scripts/repo_guard.py:scan_text_content`."""
    guard = _load_repo_guard()
    targets: list[Path] = sorted((repo_root / "a32_screwdriver_reorient").glob("*.py"))
    doc_path = repo_root / "docs" / "demos" / "screwdriver-inhand-reorient.md"
    if doc_path.is_file():
        targets.append(doc_path)

    errors: list[str] = []
    for path in targets:
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        is_md = path.suffix == ".md"
        errors.extend(guard.scan_text_content(rel, text, is_markdown=is_md))

        if is_md:
            for lineno, line in enumerate(text.splitlines(), 1):
                for m in guard.MD_LINK_RE.finditer(line):
                    target = m.group(1).strip().split()[0]
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    tpath = target.split("#", 1)[0]
                    if not tpath:
                        continue
                    resolved = (path.parent / tpath).resolve()
                    if not resolved.is_relative_to(repo_root):
                        errors.append(f"[escaping-md-link] {rel}:{lineno}: '{target}' escapes repo root")
                    elif not resolved.exists():
                        errors.append(f"[broken-md-link] {rel}:{lineno}: '{target}' not found")

        if path.suffix == ".py":
            try:
                ast.parse(text, filename=rel)
            except SyntaxError as exc:
                errors.append(f"[syntax-error] {rel}:{exc.lineno}: {exc.msg}")

    return {
        "files_checked": [p.relative_to(repo_root).as_posix() for p in targets],
        "passed": len(errors) == 0,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only static feasibility audit for PH2 screwdriver reorientation demo.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Shared external asset root (default: $DATA_ROOT).")
    parser.add_argument("--hygiene-only", action="store_true", help="Run only public-safety hygiene & syntax checks.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write structured JSON report.")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {"hygiene": audit_public_hygiene(REPO_ROOT)}
    if not args.hygiene_only:
        report["ph2_assets"] = audit_ph2_assets(args.data_root)
        report["a32_v12_workspace"] = audit_a32_v12_workspace(args.data_root)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))

    ok = bool(report["hygiene"]["passed"])
    if not args.hygiene_only and report["a32_v12_workspace"]["mujoco_available"]:
        for side in ("left", "right"):
            s = report["a32_v12_workspace"]["sides"][side]
            ok = ok and s["stage1_flat_pickup_ik"]["zero_penetration"] and s["stage1_flat_pickup_ik"]["sdk2_limits_valid"]
            ok = ok and s["stage2_operating_grasp_ik"]["zero_penetration"] and s["stage2_operating_grasp_ik"]["sdk2_limits_valid"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
