"""Standalone zero-`robot_sim`-dependency A3.2 hand asset loader (`A3.2_v1.2` + legacy `1204`) for left & right hands.

Decouples `a32_knob_sim2real` from the removed `robot_sim.scenes.screwdriver` module in upstream
`AGIMani/robot-sim-platform`, while preserving full compatibility with both:
  - Official `A3.2_v1.2` (`AGIMani/hand-models`, tag `A3.2_v1.2`, wrist-flange origin `palm_link`,
    24 convex collision hulls per hand, first-class `left` and `right` URDFs), and
  - Legacy `tsensei_v3_2_20d_1204` (`platform-ae4adf9`, `base_link -> palm_link` fixed joint).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_HAND_MODEL_V12,
    A32_URDF_JOINT_ORDER,
    VALID_HAND_SIDES,
)


DEFAULT_DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data/shared/yinsh/dexterous-screwing"))
DEFAULT_V12_ASSET_ROOT = DEFAULT_DATA_ROOT / "assets" / "a32_v1.2"
DEFAULT_LEGACY_PLATFORM_ROOT = DEFAULT_DATA_ROOT / "platform-migration" / "platform-ae4adf9"

DISTAL_FINGER_LINKS: tuple[str, ...] = (
    "thumb_distal_phalanx_link",
    "index_distal_phalanx_link",
    "middle_distal_phalanx_link",
    "ring_distal_phalanx_link",
    "little_distal_phalanx_link",
)

# Exact rigid offset from `A3.2_v1.2` wrist-flange `palm_link` origin to the legacy `1204` palm center
# (verified numerically from URDF MCP origins: +0.0171, -/+0.0055, +0.093138 m).
V12_PALM_CENTER_OFFSET_LEFT_M = np.array([0.0171, -0.0055, 0.093138], dtype=np.float64)
V12_PALM_CENTER_OFFSET_RIGHT_M = np.array([0.0171, +0.0055, 0.093138], dtype=np.float64)


def fmt(values) -> str:
    return " ".join(f"{float(x):.12g}" for x in values)


def xyz(text: str) -> np.ndarray:
    return np.fromstring(text, sep=" ")


def quat(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()[[3, 0, 1, 2]]


def placement(element: ET.Element | None) -> dict[str, str]:
    attrs = {} if element is None else element.attrib
    return {
        "pos": attrs.get("xyz", "0 0 0"),
        "quat": fmt(quat(Rotation.from_euler("xyz", xyz(attrs.get("rpy", "0 0 0"))))),
    }


def named_index(labels, name: str) -> int:
    matches = [i for i, value in enumerate(labels) if str(value).rsplit("/", 1)[-1] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}; found {matches}")
    return matches[0]


@dataclass(frozen=True)
class HandAsset:
    model: str
    side: str
    source: Path
    base: str
    joints: tuple[str, ...]
    fingers: tuple[str, ...]
    limits: np.ndarray
    effort: np.ndarray
    velocity: np.ndarray
    servo_kd: float
    bundle_digest: str
    palm_center_offset_m: np.ndarray
    collision_hull_count: int


def _resolve_urdf_path(
    hand_model: str,
    hand_side: str,
    *,
    urdf_override: Path | str | None = None,
    data_root: Path | str | None = None,
) -> Path:
    if urdf_override is not None:
        p = Path(urdf_override).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Hand URDF override not found: {p}")
        return p
    droot = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    if hand_model in (A3_HAND_MODEL_V12, "a32_v1.2", "v1.2"):
        p = droot / "assets" / "a32_v1.2" / "shell" / "A3.2_v1.2" / "urdf" / hand_side / "urdf" / "hand.urdf"
    elif hand_model in (A3_HAND_MODEL_LEGACY, "1204"):
        p = droot / "platform-migration" / "platform-ae4adf9" / "assets" / "embodiments" / "tsensei_v3_2" / "hand_20261204" / hand_side / "hand.urdf"
    else:
        raise ValueError(f"Unsupported hand_model={hand_model!r}; expected {A3_HAND_MODEL_V12!r} or {A3_HAND_MODEL_LEGACY!r}")
    if not p.is_file():
        raise FileNotFoundError(f"Hand URDF not found for model={hand_model!r} side={hand_side!r}: {p}")
    return p


def load_hand_asset(
    hand_model: str = A3_HAND_MODEL_V12,
    hand_side: str = "left",
    *,
    urdf_override: Path | str | None = None,
    data_root: Path | str | None = None,
) -> HandAsset:
    """Load `A3.2_v1.2` or legacy `tsensei_v3_2_20d_1204` hand kinematics directly from URDF."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    canonical_model = A3_HAND_MODEL_V12 if hand_model in (A3_HAND_MODEL_V12, "a32_v1.2", "v1.2") else A3_HAND_MODEL_LEGACY
    path = _resolve_urdf_path(canonical_model, hand_side, urdf_override=urdf_override, data_root=data_root)
    tree = ET.parse(path).getroot()

    links = [node.get("name") for node in tree.findall("link")]
    child_links = {node.find("child").get("link") for node in tree.findall("joint")}
    root_links = [ln for ln in links if ln not in child_links]
    if len(root_links) != 1:
        raise ValueError(f"Expected 1 root link in {path}, found {root_links}")
    base_link = root_links[0]

    joints = {node.get("name"): node for node in tree.findall("joint")}
    names = A32_URDF_JOINT_ORDER
    if any(name not in joints or joints[name].get("type") != "revolute" for name in names):
        raise ValueError(f"URDF {path} does not match expected 20 revolute a3::Joint names")

    limit_nodes = [joints[name].find("limit") for name in names]
    limits = np.asarray([[float(n.get("lower")), float(n.get("upper"))] for n in limit_nodes], dtype=np.float64)
    effort = np.asarray([float(n.get("effort")) for n in limit_nodes], dtype=np.float64)
    velocity = np.asarray([float(n.get("velocity")) for n in limit_nodes], dtype=np.float64)
    collision_count = sum(len(link.findall("collision")) for link in tree.findall("link"))

    if canonical_model == A3_HAND_MODEL_V12:
        palm_offset = V12_PALM_CENTER_OFFSET_LEFT_M.copy() if hand_side == "left" else V12_PALM_CENTER_OFFSET_RIGHT_M.copy()
    else:
        palm_offset = np.zeros(3, dtype=np.float64)

    urdf_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return HandAsset(
        model=canonical_model,
        side=hand_side,
        source=path,
        base=base_link,
        joints=names,
        fingers=DISTAL_FINGER_LINKS,
        limits=limits,
        effort=effort,
        velocity=velocity,
        servo_kd=0.14,
        bundle_digest=urdf_sha,
        palm_center_offset_m=palm_offset,
        collision_hull_count=collision_count,
    )


def load_hand_from_scene_meta(scene_meta: dict) -> HandAsset:
    """Reconstruct the exact `HandAsset` recorded in a `scene_meta.json`."""
    hand_model = str(scene_meta.get("hand_model", A3_HAND_MODEL_LEGACY))
    hand_side = str(scene_meta.get("hand_side", "left"))
    urdf_str = scene_meta.get("hand_urdf")
    urdf_p = Path(urdf_str) if urdf_str and Path(urdf_str).is_file() else None
    return load_hand_asset(hand_model, hand_side, urdf_override=urdf_p)


def pad_frames(hand: HandAsset) -> tuple[np.ndarray, np.ndarray]:
    """Compute distal belly-pad centers and outward pad surface normals in each distal phalanx link frame."""
    root = ET.parse(hand.source).getroot()
    markers, normals = [], []
    for finger in hand.fingers:
        link = root.find(f"link[@name='{finger}']")
        skin = next(node for node in link.findall("visual") if "tip_sensor_pad_skin" in node.get("name", ""))
        filename = skin.find("geometry/mesh").get("filename")
        pad_file = (hand.source.parent / filename).resolve()
        if pad_file.suffix.lower() != ".obj":
            raise ValueError(f"Expected an authored OBJ tip pad: {pad_file}")
        v = np.asarray([xyz(line[2:])[:3] for line in pad_file.read_text().splitlines() if line.startswith("v ")])
        center = v.mean(axis=0)
        _, _, directions = np.linalg.svd(v - center, full_matrices=False)
        pose = placement(skin.find("origin"))
        rotation = Rotation.from_quat(xyz(pose["quat"])[[1, 2, 3, 0]])
        point = xyz(pose["pos"]) + rotation.apply(center)
        normal = rotation.apply(directions[-1])
        mass_center = xyz(link.find("inertial/origin").get("xyz"))
        if (point - mass_center) @ normal < 0:
            normal *= -1.0
        markers.append(point)
        normals.append(normal)
    return np.asarray(markers, dtype=np.float64), np.asarray(normals, dtype=np.float64)


def pad_belly_zones(hand: HandAsset) -> dict[str, dict]:
    """Extract exact side-aware distal belly-pad geometric bounds from authored `tip_sensor_pad_skin` OBJs.

    Crucial left/right symmetry detail:
      - On the left hand, distal pad vertices lie at `y > 0` (`+2 .. +28 mm`).
      - On the right hand (palm-XZ mirror `y -> -y`), distal pad vertices lie at `y < 0` (`-28 .. -2 mm`).
    """
    root = ET.parse(hand.source).getroot()
    zones: dict[str, dict] = {}
    for fname in hand.fingers:
        link = root.find(f"link[@name='{fname}']")
        skin = next(n for n in link.findall("visual") if "tip_sensor_pad_skin" in n.get("name", ""))
        obj_file = (hand.source.parent / skin.find("geometry/mesh").get("filename")).resolve()
        verts = np.asarray([xyz(line[2:])[:3] for line in obj_file.read_text().splitlines() if line.startswith("v ")])
        pose = placement(skin.find("origin"))
        rot = Rotation.from_quat(xyz(pose["quat"])[[1, 2, 3, 0]])
        v_link = xyz(pose["pos"]) + rot.apply(verts)
        vmin = v_link.min(axis=0)
        vmax = v_link.max(axis=0)
        if hand.side == "left":
            y_min = float(max(0.002, vmin[1] - 0.0035))
            y_max = float(min(0.0225, vmax[1] + 0.0045))
        else:
            # Exact mirror of left-hand belly zone across y = 0
            y_min = float(max(-0.0225, vmin[1] - 0.0045))
            y_max = float(min(-0.002, vmax[1] + 0.0035))
        zones[fname] = {
            "x_max_m": float(vmax[0] + 0.0020),
            "y_min_m": y_min,
            "y_max_m": y_max,
            "pad_center_local_m": v_link.mean(axis=0).tolist(),
        }
    return zones


def append_hand_mjcf(root: ET.Element, hand: HandAsset, position: np.ndarray, rotation: Rotation) -> None:
    """Append the full URDF hand (visuals, all collision hulls, inertials, and revolute joints) into a MuJoCo XML."""
    urdf = ET.parse(hand.source).getroot()
    asset, world = root.find("asset"), root.find("worldbody")
    hand_root = ET.SubElement(world, "body", name=hand.base, pos=fmt(position), quat=fmt(quat(rotation)))
    joint_by_parent: dict[str, list[ET.Element]] = {}
    for joint in urdf.findall("joint"):
        joint_by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
    links = {node.get("name"): node for node in urdf.findall("link")}
    colors = {
        node.get("name"): node.find("color").get("rgba")
        for node in urdf.findall("material")
        if node.find("color") is not None
    }
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")

    def add_link(body: ET.Element, name: str) -> None:
        link = links[name]
        inertia = link.find("inertial")
        if inertia is not None:
            tensor = inertia.find("inertia")
            matrix = np.array([
                [float(tensor.get(k)) for k in row]
                for row in (("ixx", "ixy", "ixz"), ("ixy", "iyy", "iyz"), ("ixz", "iyz", "izz"))
            ])
            pose = placement(inertia.find("origin"))
            frame = Rotation.from_quat(xyz(pose["quat"])[[1, 2, 3, 0]]).as_matrix()
            matrix = frame @ matrix @ frame.T
            full = (matrix[0, 0], matrix[1, 1], matrix[2, 2], matrix[0, 1], matrix[0, 2], matrix[1, 2])
            ET.SubElement(
                body,
                "inertial",
                pos=pose["pos"],
                fullinertia=fmt(full),
                mass=inertia.find("mass").get("value"),
            )
        for kind in ("visual", "collision"):
            for index, shape in enumerate(link.findall(kind)):
                mesh = shape.find("geometry/mesh")
                label = f"a32_{name}_{kind}_{index}"
                file = (hand.source.parent / mesh.get("filename")).resolve(strict=True)
                ET.SubElement(asset, "mesh", name=label, file=str(file), scale=mesh.get("scale", "1 1 1"))
                attrs = placement(shape.find("origin"))
                if kind == "visual":
                    material = shape.find("material")
                    color_rgba = ".7 .7 .7 1"
                    if material is not None:
                        inline_c = material.find("color")
                        if inline_c is not None and inline_c.get("rgba"):
                            color_rgba = inline_c.get("rgba")
                        else:
                            color_rgba = colors.get(material.get("name"), ".7 .7 .7 1")
                    attrs.update(contype="0", conaffinity="0", group="1", rgba=color_rgba)
                else:
                    attrs.update(
                        contype="1",
                        conaffinity="11",
                        group="3",
                        friction="1 .005 .0001",
                        solref=".004 1",
                        solimp=".95 .99 .0002",
                    )
                ET.SubElement(body, "geom", name=label, mesh=label, type="mesh", **attrs)
        for edge in joint_by_parent.get(name, ()):
            child_name = edge.find("child").get("link")
            child = ET.SubElement(body, "body", name=child_name, **placement(edge.find("origin")))
            if edge.get("type") == "revolute":
                lim = edge.find("limit")
                axis = edge.find("axis")
                ET.SubElement(
                    child,
                    "joint",
                    name=edge.get("name"),
                    type="hinge",
                    axis=axis.get("xyz", "0 0 1") if axis is not None else "0 0 1",
                    range=f"{lim.get('lower')} {lim.get('upper')}",
                    limited="true",
                    damping="0.02",
                )
            ET.SubElement(contact, "exclude", body1=name, body2=child_name)
            add_link(child, child_name)

    add_link(hand_root, hand.base)
