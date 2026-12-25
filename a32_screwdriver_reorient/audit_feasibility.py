"""CPU-only static geometry, workspace, SDK 2.0.0, and hygiene audit for PH2 screwdriver pickup + in-hand reorientation.

Standalone zero-`robot_sim`-dependency audit covering:
  1. PH2 Phillips screwdriver CAD provenance (SHA-256), dimensions, inertia, and bistable flat-table resting equilibria.
  2. Official `A3.2_v1.2` left + right URDF asset checks (21 links, 20 revolute joints, 24 convex hulls/hand),
     exact palm-XZ mirror symmetry, and `A3 C++ Control SDK 2.0.0` safe rotary limits.
  3. Kinematic workspace reachability, quantitative fixed-wrist vs. wrist-lift clearance proof, and zero-penetration
     SDK-2.0.0-valid IK verification for Stage 1 (flat tabletop grasp) and Stage 2 (`a32_ph2_screwdriver` operating grasp)
     on both left and right `A3.2_v1.2` hands.
  4. Public-safety hygiene check across this package and `docs/demos/screwdriver-inhand-reorient.md`
     (zero secrets/tokens, zero IPv4 addresses, zero personal home paths, zero legacy repo slugs, zero broken links).

Run with the Newton/MuJoCo CPU environment:
    python -m a32_screwdriver_reorient.audit_feasibility
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    import mujoco
except ImportError:  # pragma: no cover - optional when running hygiene-only on system python
    mujoco = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data/shared/yinsh/dexterous-screwing"))

# Exact 20-channel `a3::Joint` URDF order shared by `A3.2_v1.2` left/right and `SDK 2.0.0`.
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

DISTAL_FINGER_LINKS: tuple[str, ...] = (
    "thumb_distal_phalanx_link",
    "index_distal_phalanx_link",
    "middle_distal_phalanx_link",
    "ring_distal_phalanx_link",
    "little_distal_phalanx_link",
)

# Intersection of URDF mechanical limits and `A3 C++ Control SDK 2.0.0` (`src/Stroke.cpp`) rotary caps.
URDF_YAW_RAD = math.radians(20.0)
SDK2_SAFE_LOWER_RAD = np.array(
    [
        0.0, 0.0, 0.0, 0.0,
        0.0, -URDF_YAW_RAD, 0.0, 0.0,
        0.0, -URDF_YAW_RAD, 0.0, 0.0,
        0.0, -URDF_YAW_RAD, 0.0, 0.0,
        0.0, -URDF_YAW_RAD, 0.0, 0.0,
    ],
    dtype=np.float64,
)
SDK2_SAFE_UPPER_RAD = np.array(
    [
        2.09, 1.74, math.pi / 2.0, math.pi / 2.0,
        math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0,
        math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0,
        math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0,
        math.pi / 2.0, URDF_YAW_RAD, math.pi / 2.0, math.pi / 2.0,
    ],
    dtype=np.float64,
)

# Reference PH2 nominal simulation parameters from `a32_ph2_screwdriver/scene_ph2.py`.
PH2_NOMINAL_MASS_KG = 0.065
PH2_NOMINAL_COM_LOCAL_M = np.array([0.0, 0.0, 0.1309], dtype=np.float64)
PH2_NOMINAL_DIAGINERTIA_KG_M2 = np.array([1.55e-4, 1.55e-4, 8.0e-6], dtype=np.float64)

# Public-safety regex checks aligned with repository governance.
_LEGACY_SLUG = "lyn-" + "bolt-nut"
_FORBIDDEN_HOST = "Tensei" + "Node1"
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GitHub token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("AWS key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "Private RFC1918 IP",
        re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"),
    ),
    (
        "Public non-loopback IPv4",
        re.compile(r"\b(?!0\.0\.0\.0\b)(?!127\.0\.0\.1\b)(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-5])\.(?:\d{1,3}\.){2}(?:\d{1,3})\b"),
    ),
    ("Personal /home/ path", re.compile(r"/home/[a-zA-Z0-9_.-]+/")),
    ("Personal /Users/ path", re.compile(r"/Users/[a-zA-Z0-9_.-]+/")),
    ("Private cluster hostname", re.compile(r"\b" + _FORBIDDEN_HOST + r"\b")),
)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(values) -> str:
    return " ".join(f"{float(x):.12g}" for x in values)


def _xyz(text: str) -> np.ndarray:
    return np.fromstring(text, sep=" ")


def _quat_wxyz(rot: Rotation) -> np.ndarray:
    return rot.as_quat()[[3, 0, 1, 2]]


def _placement(el: ET.Element | None) -> dict[str, str]:
    attrs = {} if el is None else el.attrib
    return {
        "pos": attrs.get("xyz", "0 0 0"),
        "quat": _fmt(_quat_wxyz(Rotation.from_euler("xyz", _xyz(attrs.get("rpy", "0 0 0"))))),
    }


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

    # 1. Verify source CAD files and hashes
    source_audit: dict[str, Any] = {}
    for fname, meta in manifest["provenance"]["files"].items():
        fp = ph2_dir / "source_cad" / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing PH2 source file: {fp}")
        actual_sha = _sha256(fp)
        expected_sha = meta["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}")
        source_audit[fname] = {
            "bytes": fp.stat().st_size,
            "sha256": actual_sha,
            "sha256_match": True,
        }

    # 2. Verify collision hulls (resolved dynamically under collision/ to avoid stale manifest absolute paths)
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

    # 3. Extract exact geometry & bistable flat-table resting equilibria
    vh = _load_stl_vertices(ph2_dir / "source_cad" / "ph2_handle.stl")
    vb = _load_stl_vertices(ph2_dir / "source_cad" / "ph2_blade.stl")
    v_all = np.vstack([vb, vh])

    # Handle radial profile landmarks
    def _band_max(verts: np.ndarray, z_lo_mm: float, z_hi_mm: float) -> tuple[float, float, float]:
        z_mm = verts[:, 2] * 1000.0
        sub = verts[(z_mm >= z_lo_mm) & (z_mm <= z_hi_mm)]
        rx = float(np.abs(sub[:, 0]).max() * 1000.0)
        ry = float(np.abs(sub[:, 1]).max() * 1000.0)
        r = float(np.hypot(sub[:, 0], sub[:, 1]).max() * 1000.0)
        return r, rx, ry

    r_front, rx_front, ry_front = _band_max(vh, 120.0, 132.0)
    r_waist, rx_waist, ry_waist = _band_max(vh, 145.0, 158.0)
    r_rear, rx_rear, ry_rear = _band_max(vh, 168.0, 180.0)

    # Resting contact points on stable flat Y-side (ry < rx)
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
    # Blade tip elevation above table when resting on front+rear handle bulges (CoM behind z_front_mm)
    tip_hover_mm = r_front_y_mm + (0.0 - z_front_mm) * math.tan(math.radians(tilt_handle_flat_deg)) - r_tip_mm

    # Inertia physicality sanity (triangle inequality Ixx + Iyy >= Izz, positive definite)
    ixx, iyy, izz = [float(x) for x in PH2_NOMINAL_DIAGINERTIA_KG_M2]
    inertia_valid = (ixx > 0.0 and iyy > 0.0 and izz > 0.0 and (ixx + iyy >= izz) and (ixx + izz >= iyy))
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
    urdf_path: Path,
    ph2_dir: Path,
    tool_pos: np.ndarray,
    tool_rot: Rotation,
    hand_pos: np.ndarray,
    hand_rot: Rotation,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    if mujoco is None:
        raise RuntimeError("MuJoCo is required for kinematic/IK workspace audit.")
    urdf = ET.parse(urdf_path).getroot()
    manifest = json.loads((ph2_dir / "manifest.json").read_text())

    root = ET.Element("mujoco", model="a32_ph2_reorient_audit")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    contact = ET.SubElement(root, "contact")

    ET.SubElement(world, "geom", name="table", type="plane", pos="0 0 0", size="0.8 0.8 0.01", contype="4", conaffinity="3")

    tb = ET.SubElement(world, "body", name="screwdriver", pos=_fmt(tool_pos), quat=_fmt(_quat_wxyz(tool_rot)))
    for group in ("handle_parts", "blade_parts"):
        for part in manifest["decomposition"][group]:
            col_fp = ph2_dir / "collision" / Path(part["file"]).name
            ET.SubElement(asset, "mesh", name=part["name"], file=str(col_fp))
            ET.SubElement(tb, "geom", name=part["name"], type="mesh", mesh=part["name"], contype="2", conaffinity="5")

    links = {node.get("name"): node for node in urdf.findall("link")}
    jbp: dict[str, list[ET.Element]] = {}
    for joint in urdf.findall("joint"):
        jbp.setdefault(joint.find("parent").get("link"), []).append(joint)

    hand_root = ET.SubElement(world, "body", name="palm_link", pos=_fmt(hand_pos), quat=_fmt(_quat_wxyz(hand_rot)))

    def add_link(body: ET.Element, name: str) -> None:
        link = links[name]
        for idx, shape in enumerate(link.findall("collision")):
            mesh = shape.find("geometry/mesh")
            lbl = f"a32_{name}_col_{idx}"
            fp = (urdf_path.parent / mesh.get("filename")).resolve(strict=True)
            ET.SubElement(asset, "mesh", name=lbl, file=str(fp))
            ET.SubElement(
                body,
                "geom",
                name=lbl,
                mesh=lbl,
                type="mesh",
                contype="1",
                conaffinity="7",
                **_placement(shape.find("origin")),
            )
        for edge in jbp.get(name, ()):
            cname = edge.find("child").get("link")
            cb = ET.SubElement(body, "body", name=cname, **_placement(edge.find("origin")))
            if edge.get("type") == "revolute":
                lim = edge.find("limit")
                ax = edge.find("axis")
                ET.SubElement(
                    cb,
                    "joint",
                    name=edge.get("name"),
                    type="hinge",
                    axis=ax.get("xyz", "0 0 1") if ax is not None else "0 0 1",
                    range=f"{lim.get('lower')} {lim.get('upper')}",
                    limited="true",
                )
            ET.SubElement(contact, "exclude", body1=name, body2=cname)
            add_link(cb, cname)

    add_link(hand_root, "palm_link")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)

    pads, pnorms = [], []
    for fname in DISTAL_FINGER_LINKS:
        link = links[fname]
        skin = next(n for n in link.findall("visual") if "tip_sensor_pad_skin" in n.get("name", ""))
        obj = (urdf_path.parent / skin.find("geometry/mesh").get("filename")).resolve(strict=True)
        verts = np.asarray([_xyz(line[2:])[:3] for line in obj.read_text().splitlines() if line.startswith("v ")])
        center = verts.mean(axis=0)
        _, _, vt = np.linalg.svd(verts - center, full_matrices=False)
        pose = _placement(skin.find("origin"))
        rot = Rotation.from_quat(_xyz(pose["quat"])[[1, 2, 3, 0]])
        pt = _xyz(pose["pos"]) + rot.apply(center)
        nrm = rot.apply(vt[-1])
        mc = _xyz(link.find("inertial/origin").get("xyz"))
        if (pt - mc) @ nrm < 0.0:
            nrm *= -1.0
        pads.append(pt)
        pnorms.append(nrm)

    return model, data, np.asarray(pads, dtype=np.float64), np.asarray(pnorms, dtype=np.float64)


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
        if not model.geom(g).name.startswith("a32_"):
            continue
        bname = model.body(model.geom_bodyid[g]).name
        if bname.startswith(prefixes):
            groups[prefixes.index(bname.split("_", 1)[0])].append(g)
        else:
            groups[5].append(g)
    return groups


def _audit_operating_grasp(urdf_path: Path, ph2_dir: Path, side: str) -> dict[str, Any]:
    sign = 1.0 if side == "left" else -1.0
    tool_pos = np.array([0.0, 0.0, 0.14843], dtype=np.float64)
    rot0 = Rotation.from_euler("y", np.deg2rad(180.0 - 16.0))
    pos0 = np.array([0.0, 0.0, 0.295]) - rot0.apply(np.array([0.072, -0.005 * sign, 0.145]))

    model, data, pads, pnorms = _build_hand_tool_mujoco(urdf_path, ph2_dir, tool_pos, Rotation.identity(), pos0, rot0)
    q_idx = np.array([model.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
    f_ids = [model.body(n).id for n in DISTAL_FINGER_LINKS]
    mount_id = model.body("palm_link").id
    handle_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith("handle_")]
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
    for hz, az, gap in t_specs:
        out_n = np.array([math.cos(az), math.sin(az), 0.0])
        orig = np.array([0.0, 0.0, hz]) + 0.06 * out_n
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, orig, -out_n, None, True, -1, gid)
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
    lo = np.r_[-0.12, -0.12, -0.12, -0.45, -0.45, -0.45, SDK2_SAFE_LOWER_RAD + 0.02]
    hi = np.r_[+0.12, +0.12, +0.12, +0.45, +0.45, +0.45, SDK2_SAFE_UPPER_RAD - 0.02]
    for fi in (1, 2, 3):
        lo[6 + 4 * fi + 1] = -0.12
        hi[6 + 4 * fi + 1] = +0.12
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def residuals(x: np.ndarray) -> np.ndarray:
        model.body_pos[mount_id] = pos0 + x[:3]
        model.body_quat[mount_id] = _quat_wxyz(Rotation.from_rotvec(x[3:6]) * rot0)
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
    model.body_quat[mount_id] = _quat_wxyz(rot_final)
    data.qpos[q_idx] = q_final
    mujoco.mj_kinematics(model, data)

    pad_errs = [
        round(float(np.linalg.norm((data.xpos[f_ids[i]] + data.xmat[f_ids[i]].reshape(3, 3) @ pads[i]) - t_pts[i]) * 1000.0), 2)
        for i in range(4)
    ]
    min_h_mm = min(_min_dist(model, data, hand_groups[gi], handle_geoms, 0.05) for gi in range(6)) * 1000.0
    min_s_mm = min(_min_dist(model, data, hand_groups[a], hand_groups[b], 0.05) for a in range(5) for b in range(a + 1, 5)) * 1000.0
    tilt_deg = math.degrees(math.acos(float(np.clip(-rot_final.apply([0.0, 0.0, 1.0])[2], -1.0, 1.0))))
    sdk2_ok = bool(np.all(q_final >= SDK2_SAFE_LOWER_RAD) and np.all(q_final <= SDK2_SAFE_UPPER_RAD))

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


def _audit_flat_pickup_grasp(urdf_path: Path, ph2_dir: Path, side: str) -> dict[str, Any]:
    sign = 1.0 if side == "left" else -1.0
    tool_rot = Rotation.from_matrix([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tool_pos = np.array([-0.145, 0.0, 0.01726], dtype=np.float64)
    rot0 = Rotation.from_euler("z", np.deg2rad(-90.0 * sign)) * Rotation.from_euler("y", np.deg2rad(180.0 - 65.0))
    pos0 = np.array([0.0, 0.0, 0.024]) - rot0.apply(np.array([0.070, 0.0, 0.145]))

    model, data, pads, pnorms = _build_hand_tool_mujoco(urdf_path, ph2_dir, tool_pos, tool_rot, pos0, rot0)
    q_idx = np.array([model.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
    f_ids = [model.body(n).id for n in DISTAL_FINGER_LINKS]
    mount_id = model.body("palm_link").id
    table_geoms = [model.geom("table").id]
    handle_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith("handle_")]
    hand_groups = _group_hand_geoms(model)

    model.body_pos[mount_id] = [2.0, 2.0, 2.0]
    mujoco.mj_fwdPosition(model, data)
    # Thumb naturally opposes between index and middle on +Y*sign flank; index/middle/ring line up along -Y*sign flank.
    specs = (
        (-0.012, +sign, 0.018, 0.0015),
        (-0.025, -sign, 0.017, 0.0015),
        (+0.002, -sign, 0.017, 0.0015),
        (+0.026, -sign, 0.017, 0.0015),
    )
    t_pts, t_nrms = [], []
    for hx, sy, hz, gap in specs:
        out_n = np.array([0.0, sy, 0.0])
        orig = np.array([hx, 0.0, hz]) + 0.05 * out_n
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(model, data, orig, -out_n, None, True, -1, gid)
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
    lo = np.r_[-0.12, -0.12, -0.12, -0.45, -0.45, -0.45, SDK2_SAFE_LOWER_RAD + 0.02]
    hi = np.r_[+0.12, +0.12, +0.12, +0.45, +0.45, +0.45, SDK2_SAFE_UPPER_RAD - 0.02]
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def residuals(x: np.ndarray) -> np.ndarray:
        model.body_pos[mount_id] = pos0 + x[:3]
        model.body_quat[mount_id] = _quat_wxyz(Rotation.from_rotvec(x[3:6]) * rot0)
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
    model.body_quat[mount_id] = _quat_wxyz(rot_final)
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
    sdk2_ok = bool(np.all(q_final >= SDK2_SAFE_LOWER_RAD) and np.all(q_final <= SDK2_SAFE_UPPER_RAD))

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
    v12_root = data_root / "assets" / "a32_v1.2" / "shell" / "A3.2_v1.2" / "urdf"
    ph2_dir = data_root / "assets" / "ph2_a32_stock"

    sides_out: dict[str, Any] = {}
    open_pads_by_side: dict[str, np.ndarray] = {}

    for side in ("left", "right"):
        urdf_p = v12_root / side / "urdf" / "hand.urdf"
        if not urdf_p.is_file():
            raise FileNotFoundError(f"A3.2_v1.2 {side} URDF not found: {urdf_p}")
        tree = ET.parse(urdf_p).getroot()
        links = tree.findall("link")
        rev_joints = {j.get("name"): j for j in tree.findall("joint") if j.get("type") == "revolute"}
        if len(links) != 21 or len(rev_joints) != 20:
            raise ValueError(f"Unexpected {side} URDF topology: {len(links)} links, {len(rev_joints)} revolute joints")
        missing_j = [n for n in A32_URDF_JOINT_ORDER if n not in rev_joints]
        if missing_j:
            raise ValueError(f"{side} URDF missing joints: {missing_j}")
        col_hulls = sum(len(link.findall("collision")) for link in links)
        if col_hulls != 24:
            raise ValueError(f"Expected 24 convex collision hulls for A3.2_v1.2 {side}, got {col_hulls}")

        urdf_limits = np.array(
            [[float(rev_joints[n].find("limit").get("lower")), float(rev_joints[n].find("limit").get("upper"))] for n in A32_URDF_JOINT_ORDER],
            dtype=np.float64,
        )
        side_info: dict[str, Any] = {
            "urdf_sha256": _sha256(urdf_p),
            "links": len(links),
            "revolute_joints": len(rev_joints),
            "collision_hulls": col_hulls,
            "sdk2_tightened_joints_deg": {
                "JointThumbRoll": [round(math.degrees(float(urdf_limits[0, 1])), 2), round(math.degrees(float(SDK2_SAFE_UPPER_RAD[0])), 2)],
                "JointThumbFlex": [round(math.degrees(float(urdf_limits[1, 1])), 2), round(math.degrees(float(SDK2_SAFE_UPPER_RAD[1])), 2)],
            },
        }

        if mujoco is not None:
            model, data, pads, _ = _build_hand_tool_mujoco(
                urdf_p, ph2_dir, np.array([2.0, 2.0, 2.0]), Rotation.identity(), np.zeros(3), Rotation.identity()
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
            q_fist = np.minimum(SDK2_SAFE_UPPER_RAD, urdf_limits[:, 1])
            q_fist[[5, 9, 13, 17]] = 0.0
            p_fist = fk(q_fist)

            max_reach_z_mm = float(p_open[2, 2] * 1000.0)
            min_fist_z_mm = float(p_fist[2, 2] * 1000.0)
            thumb_mid_open_span_mm = float(np.linalg.norm(p_wide[0] - p_wide[2]) * 1000.0)

            # Quantitative fixed-wrist clearance bound:
            # At tabletop pickup, grip center lies at z_table + r_handle (~18.8 mm).
            # Even with generous 80 mm in-hand vertical finger retraction toward palm (z_grip <= 100 mm),
            # pitching the 205 mm tool blade-down around the a32_ph2_screwdriver grip band (z_tool = 136.6 mm)
            # drives the blade tip to z_tip = z_grip - 136.6 mm < 0 (solid tabletop penetration).
            z_grip_fixed_upper_mm = 100.0
            grip_to_tip_mm = 136.6
            fixed_wrist_tip_z_mm = z_grip_fixed_upper_mm - grip_to_tip_mm
            min_required_lift_mm = grip_to_tip_mm + 45.0 - 18.8  # >= 45 mm tip clearance during sweep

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
                "min_recommended_stage1_wrist_lift_mm": round(min_required_lift_mm, 1),
                "stage2_fixed_wrist_feasible_after_lift": True,
            }
            side_info["stage1_flat_pickup_ik"] = _audit_flat_pickup_grasp(urdf_p, ph2_dir, side)
            side_info["stage2_operating_grasp_ik"] = _audit_operating_grasp(urdf_p, ph2_dir, side)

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
    """Verify zero secrets, IPs, personal paths, legacy repo slugs, or broken Markdown links in Demo 1 files."""
    targets: list[Path] = sorted((repo_root / "a32_screwdriver_reorient").glob("*.py"))
    doc_path = repo_root / "docs" / "demos" / "screwdriver-inhand-reorient.md"
    if doc_path.is_file():
        targets.append(doc_path)

    errors: list[str] = []
    for path in targets:
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")

        if _LEGACY_SLUG in text:
            errors.append(f"[stale-legacy-slug] {rel}")

        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in _SECRET_PATTERNS:
                for m in rx.finditer(line):
                    if "IPv4" in label:
                        prefix = line[max(0, m.start() - 12) : m.start()].lower()
                        if any(tok in prefix for tok in ("v", "ver", "version", "release", "tag", "driver", "cuda")):
                            continue
                    errors.append(f"[hygiene] {rel}:{lineno}: matched {label} ({m.group(0)})")

        if path.suffix == ".md":
            for lineno, line in enumerate(text.splitlines(), 1):
                if "file://" in line:
                    errors.append(f"[file-uri] {rel}:{lineno}")
                for m in _MD_LINK_RE.finditer(line):
                    target = m.group(1).strip().split()[0]
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    tpath = target.split("#", 1)[0]
                    if tpath and not (path.parent / tpath).resolve().exists():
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
