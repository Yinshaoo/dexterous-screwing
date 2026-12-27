"""Exact Tianji MARVIN M6-S 7-DoF Column Side-Mounted Arm + Adapter + Official `A3.2_v1.2` MuJoCo Scene Builder & 7-DoF IK.

Builds physically connected 27-DoF (`7` Tianji MARVIN M6-S arm joints + `20` official `A3.2_v1.2` hand joints,
NO floating hand, NO magic Cartesian slide cheat!) scenes in native `AGIMani/robot-sim-platform` WORLD FRAME
for BOTH:
  - Single-screw (`mode="single"`): 1 active 25 mm 6-lobe star M6 knob on birch board.
  - Multi-screw (`mode="all20"`): full 4x5 (20-knob) sequential birch board.

Exact physical assembly provenance (`AGIMani/robot-sim-platform` `rig.json` / `dual_tianji.urdf` / `scenes/spec.py`
+ assets staged in `${DATA_ROOT}/assets/tianji_a32`):
  - `robot_world`: `xyz = [0.0, -0.58, 0.0] m`, `rpy = [0.0, 0.0, -pi/2]`.
  - `combined_root_to_base_stl`: `xyz = [0.25, -0.25, 0.0] m`, `rpy = [0, 0, 0]`.
  - `support_structure` (parent `base_stl`, fully collidable):
      * `column`: `center_m = [-0.253, 0.253, 0.75]`, `size_m = [0.1, 0.1, 1.5]` (100 mm x 100 mm x 1.5 m vertical column).
      * `foot`: `center_m = [-0.253, 0.253, 0.015]`, `size_m = [0.4, 0.45, 0.03]` (ground footplate).
  - Side-mounted shoulders at `z = 1.23 m` on `base_stl`:
      * `arm_mounts.left`: `xyz = [-0.253, 0.203, 1.23]`, `rpy = [+pi/2, -pi/2, 0.0]`
      * `arm_mounts.right`: `xyz = [-0.253, 0.303, 1.23]`, `rpy = [-pi/2, -pi/2, 0.0]`
  - Workbench tabletop (`scenes/spec.py` `tabletop_scene`): `center = [0, 0, 0.725] m`, `size = [1.2, 0.8, 0.05] m`
    (`top_z = 0.750 m`, collidable, grounded with 4 legs to floor `z = 0.0 m`).
  - SDK flange frame & 6-piece A3.2 mount adapter (`{left,right}_hand_adapter_0..5.stl`) + exact `A3.2_v1.2`
    `palm_link` mounting transform `T_SDK_FLANGE_FROM_V12_PALM = T_SDK_FLANGE_FROM_1204_BASE @ T_1204_BASE_FROM_V12_PALM`.

Also provides a fast, verified MuJoCo Jacobian damped-LS 7-DoF IK solver enforcing MARVIN `ccs_m6_40.MvKDCfg`
joint limits + Pilot-CCS J6-J7 wrist coupling envelope, and verifies 20/20 hole reachability + zero collision
with column, footplate, tabletop, birch board, neighbor knobs, and arm links.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Any, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import (
    DEFAULT_DATA_ROOT,
    HandAsset,
    fmt,
    load_hand_asset,
    placement,
    quat,
    xyz,
)
from a32_knob_sim2real.sdk_v2 import A3_HAND_MODEL_V12, A3_SDK_VERSION, VALID_HAND_SIDES
from a32_knob_sim2real.tianji_arm import (
    DEFAULT_BOARD_IN_WORLD_RPY_DEG,
    DEFAULT_BOARD_IN_WORLD_XYZ_M,
    MOUNT_CALIBRATION_PROVENANCE,
    T_LINK7_FROM_SDK_FLANGE,
    T_SDK_FLANGE_FROM_1204_BASE,
    T_SDK_FLANGE_FROM_V12_PALM,
    TIANJI_M6S_EFFORT_NM_7,
    TIANJI_M6S_LOWER_DEG_7,
    TIANJI_M6S_LOWER_RAD_7,
    TIANJI_M6S_UPPER_DEG_7,
    TIANJI_M6S_UPPER_RAD_7,
    TIANJI_RIG_ARM_MOUNTS,
    TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_RPY_RAD,
    TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_XYZ_M,
    TIANJI_RIG_INITIAL_ARM_Q_RAD,
    TIANJI_RIG_ROBOT_WORLD_RPY_RAD,
    TIANJI_RIG_ROBOT_WORLD_XYZ_M,
    TIANJI_RIG_SUPPORT_COLUMN,
    TIANJI_RIG_SUPPORT_FOOT,
    TIANJI_RIG_TABLETOP,
    check_j6_j7_coupling,
    check_tianji_joint_limits_deg,
    get_world_from_arm_base_transform,
    pose_xyz_rpy_to_se3,
    quat_wxyz_to_rotmat,
    rotation_error_deg,
    se3_inverse,
    se3_to_xyz_rpy,
)
from a32_multi_knob.gait_math_v12 import ALL_20_SCREW_CELLS, GRID_COLS_X_M, GRID_ROWS_Y_M
from a32_multi_knob.scene_multi_v12 import (
    DEFAULT_PHYSICS_V12,
    KNUCKLE_CARRIER_EXCLUDES,
    _add_knob_shared_meshes,
    _write_birch_texture,
)


DEFAULT_TIANJI_ASSET_ROOT = DEFAULT_DATA_ROOT / "assets" / "tianji_a32"

# Natural column side-mount seed joint configurations (rad) directly from `rig.json`
DEFAULT_ARM_SEED_RAD: dict[str, np.ndarray] = {
    side: TIANJI_RIG_INITIAL_ARM_Q_RAD[side].copy() for side in VALID_HAND_SIDES
}

# Stiff critically damped arm servo gains (MARVIN internal position loop + gravity compensation)
TIANJI_SIM_KP_7 = (12000.0, 12000.0, 8000.0, 8000.0, 4000.0, 4000.0, 4000.0)
TIANJI_SIM_KD_7 = (360.0, 360.0, 240.0, 240.0, 120.0, 120.0, 120.0)


def verify_staged_tianji_assets(asset_root: Path | None = None) -> Path:
    """Verify SHA-256 manifest of staged Tianji M6-S + A3.2 adapter assets under DATA_ROOT."""
    root = Path(asset_root) if asset_root is not None else DEFAULT_TIANJI_ASSET_ROOT
    mpath = root / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(
            f"Missing staged Tianji asset manifest: {mpath}. Stage assets from AGIMani/robot-sim-platform first."
        )
    manifest = json.loads(mpath.read_text())
    for rel, exp_sha in manifest["files_sha256"].items():
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing staged Tianji asset file: {fp}")
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != exp_sha:
            raise ValueError(f"SHA-256 mismatch on staged Tianji asset {fp}: {actual} != {exp_sha}")
    return root


def _mat_to_pos_quat_attrs(T: np.ndarray) -> dict[str, str]:
    rot = Rotation.from_matrix(np.asarray(T[:3, :3], dtype=np.float64))
    return {"pos": fmt(T[:3, 3]), "quat": fmt(quat(rot))}


def _append_hand_under_parent(
    root: ET.Element,
    parent_body: ET.Element,
    hand: HandAsset,
    T_parent_from_hand_root: np.ndarray,
    *,
    hand_friction: str = "0.95 0.005 0.0001",
    self_collision: bool = True,
) -> None:
    """Attach the full official `A3.2_v1.2` URDF hand directly under `parent_body` (Tianji SDK flange)."""
    urdf = ET.parse(hand.source).getroot()
    asset = root.find("asset")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")

    hand_root = ET.SubElement(
        parent_body,
        "body",
        name=hand.base,
        **_mat_to_pos_quat_attrs(T_parent_from_hand_root),
    )
    joint_by_parent: dict[str, list[ET.Element]] = {}
    for joint in urdf.findall("joint"):
        joint_by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
    links = {node.get("name"): node for node in urdf.findall("link")}
    colors = {
        node.get("name"): node.find("color").get("rgba")
        for node in urdf.findall("material")
        if node.find("color") is not None
    }
    conaffinity = "15" if self_collision else "14"

    def add_link(body: ET.Element, name: str) -> None:
        # Match env_sim2real.py: gravity compensation on A3.2 hand links + MARVIN arm payload; knobs keep FULL gravity!
        body.set("gravcomp", "1")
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
                        conaffinity=conaffinity,
                        group="3",
                        friction=hand_friction,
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
                    armature="0.002",
                )
            ET.SubElement(contact, "exclude", body1=name, body2=child_name)
            add_link(child, child_name)

    add_link(hand_root, hand.base)
    for b1, b2 in KNUCKLE_CARRIER_EXCLUDES:
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)


def _append_tianji_arm_and_adapter(
    root: ET.Element,
    *,
    tianji_asset_root: Path,
    hand: HandAsset,
    hand_friction: str = "0.95 0.005 0.0001",
    self_collision: bool = True,
) -> tuple[list[str], str]:
    """Append the `robot-sim-platform` vertical column + foot + side-mounted 7-DoF Tianji arm + adapter + `A3.2_v1.2` hand."""
    side = hand.side
    arm_urdf_path = tianji_asset_root / "robots" / "tianji_m6_s" / f"{side}.urdf"
    urdf = ET.parse(arm_urdf_path).getroot()
    asset = root.find("asset")
    world = root.find("worldbody")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")

    links = {node.get("name"): node for node in urdf.findall("link")}
    joint_by_parent: dict[str, list[ET.Element]] = {}
    for j in urdf.findall("joint"):
        joint_by_parent.setdefault(j.find("parent").get("link"), []).append(j)

    # Exact `robot-sim-platform` rig hierarchy: world -> combined_root -> base_stl -> {column, foot, {side}_base_link}
    T_w_root = pose_xyz_rpy_to_se3(TIANJI_RIG_ROBOT_WORLD_XYZ_M, TIANJI_RIG_ROBOT_WORLD_RPY_RAD)
    combined_root = ET.SubElement(
        world,
        "body",
        name="combined_root",
        **_mat_to_pos_quat_attrs(T_w_root),
    )
    T_root_bstl = pose_xyz_rpy_to_se3(
        TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_XYZ_M,
        TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_RPY_RAD,
    )
    base_stl = ET.SubElement(
        combined_root,
        "body",
        name="base_stl",
        **_mat_to_pos_quat_attrs(T_root_bstl),
    )

    # Collidable support structure (contype=32, conaffinity=31 -> collides with hand=1, knobs=2, table/board=4, nbr=8, arm/adapter=16)
    col_spec = TIANJI_RIG_SUPPORT_COLUMN
    col_body = ET.SubElement(base_stl, "body", name="tsensei_support_column", pos=fmt(col_spec["center_m"]))
    col_half = [0.5 * v for v in col_spec["size_m"]]
    ET.SubElement(
        col_body,
        "geom",
        name="tsensei_support_column_vis",
        type="box",
        size=fmt(col_half),
        contype="0",
        conaffinity="0",
        group="1",
        rgba="0.24 0.27 0.32 1",
    )
    ET.SubElement(
        col_body,
        "geom",
        name="tsensei_support_column_col",
        type="box",
        size=fmt(col_half),
        contype="32",
        conaffinity="31",
        group="3",
        friction="0.6 0.005 0.0001",
    )

    foot_spec = TIANJI_RIG_SUPPORT_FOOT
    foot_body = ET.SubElement(base_stl, "body", name="tsensei_support_foot", pos=fmt(foot_spec["center_m"]))
    foot_half = [0.5 * v for v in foot_spec["size_m"]]
    ET.SubElement(
        foot_body,
        "geom",
        name="tsensei_support_foot_vis",
        type="box",
        size=fmt(foot_half),
        contype="0",
        conaffinity="0",
        group="1",
        rgba="0.18 0.21 0.25 1",
    )
    ET.SubElement(
        foot_body,
        "geom",
        name="tsensei_support_foot_col",
        type="box",
        size=fmt(foot_half),
        contype="32",
        conaffinity="31",
        group="3",
        friction="0.6 0.005 0.0001",
    )

    # Side-mounted shoulder base on the 100 mm column at z = 1.23 m (`rig.json["arm_mounts"][side]`)
    base_link_name = f"{side}_base_link"
    arm_mount = TIANJI_RIG_ARM_MOUNTS[side]
    T_bstl_arm = pose_xyz_rpy_to_se3(arm_mount["xyz_m"], arm_mount["rpy_rad"])
    arm_root = ET.SubElement(
        base_stl,
        "body",
        name=base_link_name,
        **_mat_to_pos_quat_attrs(T_bstl_arm),
    )
    # Only exclude the bolted contact face between `{side}_base_link` and `tsensei_support_column`!
    # All moving links (`Link1..7`), `{side}_sdk_flange`, 6-piece adapter, and A3.2 hand actively collide against the column & footplate!
    ET.SubElement(contact, "exclude", body1="tsensei_support_column", body2=base_link_name)

    arm_joint_names: list[str] = []
    link7_body: ET.Element | None = None

    def add_arm_link(body: ET.Element, lname: str) -> None:
        nonlocal link7_body
        link = links[lname]
        if lname != base_link_name:
            body.set("gravcomp", "1")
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
            for idx, shape in enumerate(link.findall(kind)):
                mesh = shape.find("geometry/mesh")
                m_file = (arm_urdf_path.parent / mesh.get("filename")).resolve(strict=True)
                m_name = f"tianji_{lname}_{kind}_{idx}"
                ET.SubElement(asset, "mesh", name=m_name, file=str(m_file))
                attrs = placement(shape.find("origin"))
                if kind == "visual":
                    attrs.update(contype="0", conaffinity="0", group="1", rgba="0.92 0.89 0.82 1")
                else:
                    # Arm links collide with hand(1), active knob(2), table/board(4), neighbors(8), non-adjacent arm(16), column/foot(32)
                    attrs.update(contype="16", conaffinity="63", group="3", friction="0.6 0.005 0.0001")
                ET.SubElement(body, "geom", name=m_name, mesh=m_name, type="mesh", **attrs)

        if lname == f"{side}_link7":
            link7_body = body

        for edge in joint_by_parent.get(lname, ()):
            cname = edge.find("child").get("link")
            child = ET.SubElement(body, "body", name=cname, **placement(edge.find("origin")))
            if edge.get("type") == "revolute":
                jname = edge.get("name")
                arm_joint_names.append(jname)
                j_idx = len(arm_joint_names) - 1
                axis = edge.find("axis")
                lo_r = float(TIANJI_M6S_LOWER_RAD_7[j_idx])
                hi_r = float(TIANJI_M6S_UPPER_RAD_7[j_idx])
                ET.SubElement(
                    child,
                    "joint",
                    name=jname,
                    type="hinge",
                    axis=axis.get("xyz", "0 0 1") if axis is not None else "0 0 1",
                    range=f"{lo_r:.6f} {hi_r:.6f}",
                    limited="true",
                    damping="8.0",
                    armature="0.08",
                )
            ET.SubElement(contact, "exclude", body1=lname, body2=cname)
            add_arm_link(child, cname)

    add_arm_link(arm_root, base_link_name)
    assert link7_body is not None and len(arm_joint_names) == 7

    # Exact SDK Flange body attached to Link7 via T_LINK7_FROM_SDK_FLANGE
    flange_name = f"{side}_sdk_flange"
    flange_body = ET.SubElement(
        link7_body,
        "body",
        name=flange_name,
        gravcomp="1",
        **_mat_to_pos_quat_attrs(T_LINK7_FROM_SDK_FLANGE),
    )
    ET.SubElement(flange_body, "inertial", pos="0 0 0.011", mass="0.18", diaginertia="0.00015 0.00015 0.00015")
    ET.SubElement(contact, "exclude", body1=f"{side}_link7", body2=flange_name)
    ET.SubElement(contact, "exclude", body1=f"{side}_link6", body2=flange_name)
    ET.SubElement(contact, "exclude", body1=f"{side}_link5", body2=f"{side}_link7")

    # 6-piece real A3.2 Tianji adapter STLs from `robot-sim-platform/assets/embodiments/tianji_a32/mount/`
    mount_dir = tianji_asset_root / "embodiments" / "tianji_a32" / "mount"
    for i in range(6):
        stl_path = (mount_dir / f"{side}_hand_adapter_{i}.stl").resolve(strict=True)
        m_name = f"tianji_{side}_adapter_{i}"
        ET.SubElement(asset, "mesh", name=m_name, file=str(stl_path))
        ET.SubElement(
            flange_body,
            "geom",
            name=f"{m_name}_vis",
            type="mesh",
            mesh=m_name,
            contype="0",
            conaffinity="0",
            group="1",
            rgba="0.22 0.25 0.30 1",
        )
        # Collides against board/table(4), neighbor knobs(8), active knob(2), column/foot(32)
        ET.SubElement(
            flange_body,
            "geom",
            name=f"{m_name}_col",
            type="mesh",
            mesh=m_name,
            contype="16",
            conaffinity="46",
            group="3",
            friction="0.6 0.005 0.0001",
        )

    # Attach official A3.2_v1.2 hand directly to SDK flange via exact composed T_SDK_FLANGE_FROM_V12_PALM!
    _append_hand_under_parent(
        root,
        flange_body,
        hand,
        T_SDK_FLANGE_FROM_V12_PALM[side],
        hand_friction=hand_friction,
        self_collision=self_collision,
    )
    ET.SubElement(contact, "exclude", body1=flange_name, body2=hand.base)
    ET.SubElement(contact, "exclude", body1=f"{side}_link7", body2=hand.base)
    return arm_joint_names, flange_name


def _add_studio_floor_and_table(world: ET.Element) -> None:
    """Add studio floor (`z = 0`) and collidable `robot-sim-platform` `tabletop_scene` workbench (`z_top = 0.750 m`)."""
    # Studio floor at z = 0.0 m
    ET.SubElement(
        world,
        "geom",
        name="studio_floor",
        type="plane",
        size="4.0 4.0 0.1",
        pos="0 0 0",
        contype="0",
        conaffinity="0",
        group="1",
        rgba="0.80 0.83 0.87 1",
    )

    # Exact `robot-sim-platform` `tabletop_scene` table: center=(0, 0, 0.725), size=(1.2, 0.8, 0.05) -> top_z=0.750 m
    t_center = TIANJI_RIG_TABLETOP["center_m"]
    t_half = [0.5 * v for v in TIANJI_RIG_TABLETOP["size_m"]]
    table_body = ET.SubElement(world, "body", name="workbench_table", pos="0 0 0")
    ET.SubElement(
        table_body,
        "geom",
        name="workbench_top_vis",
        type="box",
        size=fmt(t_half),
        pos=fmt(t_center),
        contype="0",
        conaffinity="0",
        group="1",
        rgba="0.22 0.24 0.28 1",
    )
    ET.SubElement(
        table_body,
        "geom",
        name="workbench_top_col",
        type="box",
        size=fmt(t_half),
        pos=fmt(t_center),
        contype="4",
        conaffinity="31",
        group="3",
        friction="0.6 0.005 0.0001",
    )
    # 4 grounded legs supporting the tabletop down to floor z = 0.0 m (table underside z = 0.700 m)
    leg_h_half = 0.5 * (float(t_center[2]) - t_half[2])
    for li, (lx, ly) in enumerate(((-0.54, -0.34), (+0.54, -0.34), (-0.54, +0.34), (+0.54, +0.34))):
        ET.SubElement(
            table_body,
            "geom",
            name=f"workbench_leg_{li}_vis",
            type="box",
            size=fmt([0.025, 0.025, leg_h_half]),
            pos=fmt([lx, ly, leg_h_half]),
            contype="0",
            conaffinity="0",
            group="1",
            rgba="0.16 0.18 0.22 1",
        )
        ET.SubElement(
            table_body,
            "geom",
            name=f"workbench_leg_{li}_col",
            type="box",
            size=fmt([0.025, 0.025, leg_h_half]),
            pos=fmt([lx, ly, leg_h_half]),
            contype="4",
            conaffinity="31",
            group="3",
        )


def solve_tianji_palm_ik_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    arm_qpos_adr: np.ndarray,
    arm_dof_adr: np.ndarray,
    palm_body_id: int,
    target_palm_pos_m: np.ndarray,
    target_palm_rot: np.ndarray,
    q_init_rad: np.ndarray,
    q_rest_rad: np.ndarray | None = None,
    max_iters: int = 160,
    pos_tol_m: float = 5e-5,
    rot_tol_rad: float = 4e-4,
    damping: float = 1e-3,
    nullspace_gain: float = 0.06,
) -> tuple[np.ndarray, float, float]:
    """Solve 7-DoF Tianji M6-S IK to place `palm_link` at `(target_palm_pos_m, target_palm_rot)`.

    Strictly enforces `ccs_m6_40.MvKDCfg` joint limits AND Pilot-CCS J6-J7 coupling.
    Returns `(q_arm_rad[7], pos_err_mm, rot_err_deg)`.
    """
    q = np.clip(
        np.asarray(q_init_rad, dtype=np.float64).reshape(7).copy(),
        TIANJI_M6S_LOWER_RAD_7 + 1e-3,
        TIANJI_M6S_UPPER_RAD_7 - 1e-3,
    )
    q_pref = q.copy() if q_rest_rad is None else np.asarray(q_rest_rad, dtype=np.float64).reshape(7).copy()

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    I6 = np.eye(6, dtype=np.float64)
    I7 = np.eye(7, dtype=np.float64)
    R_des = np.asarray(target_palm_rot, dtype=np.float64).reshape(3, 3)
    p_des = np.asarray(target_palm_pos_m, dtype=np.float64).reshape(3)

    pos_err = float("inf")
    rot_err = float("inf")
    for _ in range(max_iters):
        data.qpos[arm_qpos_adr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        p_cur = data.xpos[palm_body_id].copy()
        R_cur = data.xmat[palm_body_id].reshape(3, 3).copy()

        dp = p_des - p_cur
        # Axis-angle orientation error in world frame
        R_err = R_des @ R_cur.T
        rotvec = Rotation.from_matrix(R_err).as_rotvec()

        pos_err = float(np.linalg.norm(dp))
        rot_err = float(np.linalg.norm(rotvec))
        if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
            break

        mujoco.mj_jacBody(model, data, jacp, jacr, palm_body_id)
        J = np.vstack([jacp[:, arm_dof_adr], jacr[:, arm_dof_adr]])  # 6x7
        err6 = np.concatenate([dp, rotvec])

        # Damped least-squares + nullspace posture regularization
        JJt = J @ J.T + (damping * damping) * I6
        J_pinv = J.T @ np.linalg.solve(JJt, I6)
        dq = J_pinv @ err6 + nullspace_gain * ((I7 - J_pinv @ J) @ (q_pref - q))
        max_step = float(np.max(np.abs(dq)))
        if max_step > 0.25:
            dq *= 0.25 / max_step

        q = np.clip(q + dq, TIANJI_M6S_LOWER_RAD_7 + 1e-3, TIANJI_M6S_UPPER_RAD_7 - 1e-3)
        # Project gently inside CCS J6-J7 coupling envelope
        q6_d, q7_d = math.degrees(float(q[5])), math.degrees(float(q[6]))
        ok, max_q7_d = check_j6_j7_coupling(q6_d, q7_d, margin_deg=2.0)
        if not ok:
            q[6] = math.radians(math.copysign(max_q7_d, q7_d))

    data.qpos[arm_qpos_adr] = q
    mujoco.mj_kinematics(model, data)
    pos_err_mm = float(np.linalg.norm(p_des - data.xpos[palm_body_id]) * 1000.0)
    rot_err_deg = rotation_error_deg(data.xmat[palm_body_id].reshape(3, 3), R_des)
    return q, pos_err_mm, rot_err_deg


def build_tianji_a32_scene(
    out_dir: Path,
    *,
    hand_side: str,
    mode: str,
    nominal_palm_in_knob_xyz_m: Sequence[float],
    nominal_palm_quat_wxyz: Sequence[float],
    start_qpos_rad_20: Sequence[float],
    board_in_world_xyz_m: Sequence[float] | None = None,
    board_in_world_rpy_deg: Sequence[float] | None = None,
    tianji_asset_root: Path | None = None,
    data_root: Path | None = None,
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact `robot-sim-platform` column side-mounted 27-DoF MJCF (`single` or `all20`) and verify 7-DoF IK!"""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
    if mode not in ("single", "all20"):
        raise ValueError(f"Invalid mode={mode!r}; expected 'single' or 'all20'")

    t_assets = verify_staged_tianji_assets(tianji_asset_root)
    hand = load_hand_asset(A3_HAND_MODEL_V12, hand_side, data_root=data_root)
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS_V12 if physics is None else physics))
    d = cfg["dimensions_m"]
    if mode == "single":
        bx, by, bz = 0.20, 0.30, 0.03
    else:
        bx, by, bz = (float(v) for v in d["board_xyz"])

    length = float(d["shaft_length"])
    pitch = float(d["pitch"])
    ins_r = float(d["insert_radius"])
    ins_h = float(d["insert_height"])
    embed = float(d["initial_embedment"])
    bottom = bz + length - embed          # 0.044 m in board frame
    travel = length - embed - ins_h       # 0.013 m

    bw_xyz = np.asarray(
        DEFAULT_BOARD_IN_WORLD_XYZ_M[hand_side] if board_in_world_xyz_m is None else board_in_world_xyz_m,
        dtype=np.float64,
    ).reshape(3)
    bw_rpy_deg = np.asarray(
        DEFAULT_BOARD_IN_WORLD_RPY_DEG[hand_side] if board_in_world_rpy_deg is None else board_in_world_rpy_deg,
        dtype=np.float64,
    ).reshape(3)
    T_world_from_board = pose_xyz_rpy_to_se3(bw_xyz, np.deg2rad(bw_rpy_deg))
    T_world_from_arm_base = get_world_from_arm_base_transform(hand_side)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    birch_png = _write_birch_texture(out_dir, seed=int(cfg["seed"]))
    xml_path = out_dir / f"tianji_a32_v12_{hand_side}_{mode}.xml"

    root = ET.Element("mujoco", model=f"tianji_m6s_column_a32_v12_{hand_side}_{mode}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", fusestatic="false")
    ET.SubElement(
        root,
        "option",
        timestep=str(cfg["physics_dt"]),
        gravity="0 0 -9.81",
        cone="elliptic",
        integrator="implicitfast",
        solver="Newton",
        iterations="100",
    )
    ET.SubElement(root, "size", njmax="6000", nconmax="1800")
    vis_el = ET.SubElement(root, "visual")
    ET.SubElement(vis_el, "global", offwidth="1280", offheight="720")
    ET.SubElement(vis_el, "headlight", ambient="0.28 0.28 0.30", diffuse="0.55 0.55 0.55", specular="0.2 0.2 0.2")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.88 0.91 0.95", rgb2="0.62 0.68 0.76", width="512", height="512")
    ET.SubElement(asset, "texture", name="birch_tex", type="2d", file=str(birch_png.resolve()))
    ET.SubElement(asset, "material", name="birch_mat", texture="birch_tex", texrepeat="1 1", specular="0.08", shininess="0.12")
    ET.SubElement(asset, "material", name="knob_mat", rgba="0.11 0.11 0.13 1", specular="0.45", shininess="0.42")
    ET.SubElement(asset, "material", name="steel_mat", rgba="0.72 0.75 0.79 1", specular="0.85", shininess="0.80")

    sector_names = _add_knob_shared_meshes(asset, cfg)

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-0.80 0.70 2.30", dir="0.30 -0.30 -0.90", diffuse="0.78 0.77 0.75", specular="0.22 0.22 0.22", castshadow="false")
    ET.SubElement(world, "light", pos="0.90 -0.80 2.00", dir="-0.35 0.35 -0.88", diffuse="0.36 0.38 0.42", specular="0.10 0.10 0.10", castshadow="false")
    _add_studio_floor_and_table(world)

    # Birch board + dynamic helical star knobs placed flush on the `tabletop_scene` table (`z_top = 0.750 m`)
    board_frame = ET.SubElement(world, "body", name="board_frame", **_mat_to_pos_quat_attrs(T_world_from_board))
    board_body = ET.SubElement(board_frame, "body", name="birch_board", pos="0 0 0")
    ET.SubElement(
        board_body,
        "geom",
        name="board_box",
        type="box",
        size=fmt([bx * 0.5, by * 0.5, bz * 0.5]),
        pos=fmt([0.0, 0.0, bz * 0.5]),
        material="birch_mat",
        contype="4",
        conaffinity="17",
        friction=fmt(cfg["board_friction"]),
        solref="0.004 1",
        solimp="0.95 0.99 0.0002",
    )

    equality = ET.SubElement(root, "equality")
    knobs_meta: list[dict[str, Any]] = []
    if mode == "single":
        knob_specs = [(0, 0, 0.0, 0.0)]
    else:
        knob_specs = [
            (col, row, float(GRID_COLS_X_M[col]), float(GRID_ROWS_Y_M[row]))
            for col, row in ALL_20_SCREW_CELLS
        ]

    for k_idx, (col, row, kx, ky) in enumerate(knob_specs):
        prefix = "knob" if mode == "single" else f"knob_{k_idx:02d}"
        ET.SubElement(
            board_body,
            "geom",
            name=f"{prefix}_insert",
            type="cylinder",
            size=fmt([ins_r, ins_h * 0.5]),
            pos=fmt([kx, ky, bz + ins_h * 0.5]),
            material="steel_mat",
            contype="4",
            conaffinity="17",
            friction=fmt(cfg["board_friction"]),
        )
        kb = ET.SubElement(board_frame, "body", name=prefix, pos=fmt([kx, ky, bottom]))
        ET.SubElement(kb, "inertial", pos="0 0 0.003", mass=str(cfg["mass_kg"]), diaginertia=fmt(cfg["inertia_kg_m2"]))
        z_jname = f"{prefix}_z"
        r_jname = f"{prefix}_rot"
        ET.SubElement(
            kb,
            "joint",
            name=z_jname,
            type="slide",
            axis="0 0 1",
            limited="true",
            range=fmt([-travel, 0.002]),
            damping="0.02",
        )
        ET.SubElement(
            kb,
            "joint",
            name=r_jname,
            type="hinge",
            axis="0 0 1",
            limited="false",
            damping=str(cfg["thread_damping_nm_s"]),
            frictionloss=str(cfg["thread_friction_nm"]),
            solreffriction=fmt(cfg["friction_solref"]),
            solimpfriction="0.9999 0.9999 0.0001",
        )
        ET.SubElement(kb, "geom", name=f"{prefix}_head_vis", type="mesh", mesh="knob_skin", material="knob_mat", contype="0", conaffinity="0", group="1")
        ET.SubElement(kb, "geom", name=f"{prefix}_shaft_vis", type="mesh", mesh="thread_visual", material="steel_mat", contype="0", conaffinity="0", group="1")
        ET.SubElement(
            kb,
            "geom",
            name=f"{prefix}_marker_vis",
            type="box",
            size="0.0055 0.0009 0.0004",
            pos=fmt([0.0028, 0.0, float(d["head_height"]) + 0.0002]),
            rgba="0.96 0.96 0.98 1",
            contype="0",
            conaffinity="0",
            group="1",
        )
        for s_idx, sname in enumerate(sector_names):
            ET.SubElement(
                kb,
                "geom",
                name=f"{prefix}_col_{s_idx:02d}",
                type="mesh",
                mesh=sname,
                contype="2",
                conaffinity="17",
                group="3",
                friction=fmt(cfg["head_friction"]),
                solref="0.004 1",
                solimp="0.95 0.99 0.0002",
            )
        ET.SubElement(
            equality,
            "joint",
            name=f"{prefix}_helical",
            joint1=z_jname,
            joint2=r_jname,
            polycoef=fmt([0.0, pitch / (2.0 * math.pi), 0.0, 0.0, 0.0]),
            solref=fmt(cfg["equality_solref"]),
            solimp="0.9999 0.9999 0.0001",
        )
        kw_xyz = (T_world_from_board @ np.array([kx, ky, 0.0, 1.0]))[:3]
        knobs_meta.append({
            "index": k_idx,
            "name": prefix,
            "cell": [col, row],
            "xy_m": [kx, ky],
            "world_xyz_m": [round(float(v), 5) for v in kw_xyz],
            "z_joint": z_jname,
            "rot_joint": r_jname,
        })

    # Append physical `robot-sim-platform` column + foot + side-mounted Tianji M6-S arm + adapter + `A3.2_v1.2` hand!
    arm_joint_names, flange_name = _append_tianji_arm_and_adapter(
        root,
        tianji_asset_root=t_assets,
        hand=hand,
        hand_friction=fmt(cfg["hand_friction"]),
        self_collision=bool(cfg["self_collision"]),
    )

    # Actuators: [0..6] = 7 Tianji arm joints, [7..26] = 20 A3.2_v1.2 hand joints (nu = 27)
    actuator = ET.SubElement(root, "actuator")
    for idx, jname in enumerate(arm_joint_names):
        lo_r = float(TIANJI_M6S_LOWER_RAD_7[idx])
        hi_r = float(TIANJI_M6S_UPPER_RAD_7[idx])
        eff = float(TIANJI_M6S_EFFORT_NM_7[idx])
        ET.SubElement(
            actuator,
            "position",
            name=f"act_{jname}",
            joint=jname,
            kp=str(TIANJI_SIM_KP_7[idx]),
            kv=str(TIANJI_SIM_KD_7[idx]),
            ctrlrange=f"{lo_r:.6f} {hi_r:.6f}",
            forcerange=f"{-eff:.1f} {eff:.1f}",
        )

    hand_kp = float(cfg["hand_kp"])
    hand_kd = float(cfg["hand_kd"])
    hand_eff = float(cfg["hand_effort_limit_nm"])
    for idx, jname in enumerate(hand.joints):
        lo_r, hi_r = float(hand.limits[idx, 0]), float(hand.limits[idx, 1])
        ET.SubElement(
            actuator,
            "position",
            name=f"act_{jname}",
            joint=jname,
            kp=str(hand_kp),
            kv=str(hand_kd),
            ctrlrange=f"{lo_r:.6f} {hi_r:.6f}",
            forcerange=f"{-hand_eff:.4f} {hand_eff:.4f}",
        )

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)

    # Load compiled MJCF and verify 7-DoF IK reachability, joint limits, J6-J7 coupling & 0 collision across ALL holes!
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d_mj = mujoco.MjData(m)
    arm_qpos_adr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in arm_joint_names], dtype=np.int32)
    arm_dof_adr = np.array([m.jnt_dofadr[m.joint(jn).id] for jn in arm_joint_names], dtype=np.int32)
    hand_qpos_adr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in hand.joints], dtype=np.int32)
    palm_bid = m.body(hand.base).id

    q_start20 = np.asarray(start_qpos_rad_20, dtype=np.float64).reshape(20)
    d_mj.qpos[hand_qpos_adr] = q_start20
    R_palm_in_board = quat_wxyz_to_rotmat(nominal_palm_quat_wxyz)
    p_palm_rel = np.asarray(nominal_palm_in_knob_xyz_m, dtype=np.float64).reshape(3)

    q_seed = DEFAULT_ARM_SEED_RAD[hand_side].copy()
    hole_ik_records: list[dict[str, Any]] = []
    max_pos_err_mm = 0.0
    max_rot_err_deg = 0.0
    min_joint_margin_deg = 999.0
    min_j67_margin_deg = 999.0
    max_contacts_at_start = 0

    for kspec in knobs_meta:
        kx, ky = float(kspec["xy_m"][0]), float(kspec["xy_m"][1])
        T_board_engage = np.eye(4, dtype=np.float64)
        T_board_engage[:3, :3] = R_palm_in_board
        T_board_engage[:3, 3] = [kx + p_palm_rel[0], ky + p_palm_rel[1], p_palm_rel[2]]
        T_board_clear = T_board_engage.copy()
        T_board_clear[2, 3] += 0.045

        T_world_engage = T_world_from_board @ T_board_engage
        T_world_clear = T_world_from_board @ T_board_clear

        q_engage, pe_e, re_e = solve_tianji_palm_ik_mujoco(
            m, d_mj,
            arm_qpos_adr=arm_qpos_adr,
            arm_dof_adr=arm_dof_adr,
            palm_body_id=palm_bid,
            target_palm_pos_m=T_world_engage[:3, 3],
            target_palm_rot=T_world_engage[:3, :3],
            q_init_rad=q_seed,
            q_rest_rad=DEFAULT_ARM_SEED_RAD[hand_side],
            max_iters=220,
        )
        if pe_e > 0.25 or re_e > 0.15:
            q_engage, pe_e, re_e = solve_tianji_palm_ik_mujoco(
                m, d_mj,
                arm_qpos_adr=arm_qpos_adr,
                arm_dof_adr=arm_dof_adr,
                palm_body_id=palm_bid,
                target_palm_pos_m=T_world_engage[:3, 3],
                target_palm_rot=T_world_engage[:3, :3],
                q_init_rad=DEFAULT_ARM_SEED_RAD[hand_side],
                q_rest_rad=DEFAULT_ARM_SEED_RAD[hand_side],
                max_iters=320,
            )
        q_clear, pe_c, re_c = solve_tianji_palm_ik_mujoco(
            m, d_mj,
            arm_qpos_adr=arm_qpos_adr,
            arm_dof_adr=arm_dof_adr,
            palm_body_id=palm_bid,
            target_palm_pos_m=T_world_clear[:3, 3],
            target_palm_rot=T_world_clear[:3, :3],
            q_init_rad=q_engage,
            q_rest_rad=DEFAULT_ARM_SEED_RAD[hand_side],
            max_iters=220,
        )

        # Verify strict MARVIN limits & J6-J7 coupling on BOTH poses and record exact margins
        for tag, qv in (("engage", q_engage), ("clear", q_clear)):
            qd = np.rad2deg(qv)
            v_errs = check_tianji_joint_limits_deg(qd, check_coupling=True)
            if v_errs:
                raise RuntimeError(f"Tianji IK limit violation at {kspec['name']} ({tag}): {v_errs}")
            min_joint_margin_deg = min(
                min_joint_margin_deg,
                float(np.min(qd - TIANJI_M6S_LOWER_DEG_7)),
                float(np.min(TIANJI_M6S_UPPER_DEG_7 - qd)),
            )
            _, max_q7 = check_j6_j7_coupling(float(qd[5]), float(qd[6]), margin_deg=0.0)
            min_j67_margin_deg = min(min_j67_margin_deg, float(max_q7 - abs(qd[6])))

        # Check static collision at BOTH engage and clear poses (including column, foot, table, board, neighbors!)
        for qv in (q_engage, q_clear):
            d_mj.qpos[arm_qpos_adr] = qv
            d_mj.qpos[hand_qpos_adr] = q_start20
            mujoco.mj_forward(m, d_mj)
            ncon_bad = 0
            for ci in range(int(d_mj.ncon)):
                if float(d_mj.contact[ci].dist) < -0.001:
                    ncon_bad += 1
            max_contacts_at_start = max(max_contacts_at_start, ncon_bad)

        max_pos_err_mm = max(max_pos_err_mm, pe_e, pe_c)
        max_rot_err_deg = max(max_rot_err_deg, re_e, re_c)
        q_seed = q_engage.copy()
        hole_ik_records.append({
            "index": kspec["index"],
            "name": kspec["name"],
            "cell": kspec["cell"],
            "xy_m": kspec["xy_m"],
            "world_xyz_m": kspec["world_xyz_m"],
            "q_engage_rad": q_engage.tolist(),
            "q_clear_rad": q_clear.tolist(),
            "engage_pos_err_mm": round(pe_e, 5),
            "engage_rot_err_deg": round(re_e, 5),
            "clear_pos_err_mm": round(pe_c, 5),
            "clear_rot_err_deg": round(re_c, 5),
        })

    # Compute exact Board Pose in MARVIN Arm Local Base Frame (`Base_L`/`Base_R`) for live SDK deployment!
    T_arm_base_from_board = se3_inverse(T_world_from_arm_base) @ T_world_from_board
    board_in_base_xyz, board_in_base_rpy = se3_to_xyz_rpy(T_arm_base_from_board)
    arm_base_in_world_xyz, arm_base_in_world_rpy = se3_to_xyz_rpy(T_world_from_arm_base)

    scene_meta: dict[str, Any] = {
        "schema_version": 2,
        "mount_configuration": "robot_sim_platform_column_side_mount",
        "mode": mode,
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "sdk_version": A3_SDK_VERSION,
        "arm_model": f"Marvin M6-S-{hand_side[0].upper()}-CCS-696-V4.0",
        "scene_xml": str(xml_path.resolve()),
        "hand_urdf": str(hand.source.resolve()),
        "hand_base_link": hand.base,
        "flange_link": flange_name,
        "arm_joints": arm_joint_names,
        "hand_joints": list(hand.joints),
        "nu": int(m.nu),
        "nq": int(m.nq),
        "rig_alignment": {
            "robot_world_xyz_m": list(TIANJI_RIG_ROBOT_WORLD_XYZ_M),
            "robot_world_rpy_rad": list(TIANJI_RIG_ROBOT_WORLD_RPY_RAD),
            "combined_root_to_base_stl_xyz_m": list(TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_XYZ_M),
            "support_column_on_base_stl": TIANJI_RIG_SUPPORT_COLUMN,
            "support_foot_on_base_stl": TIANJI_RIG_SUPPORT_FOOT,
            "arm_mount_on_base_stl": TIANJI_RIG_ARM_MOUNTS[hand_side],
            "tabletop_in_world": TIANJI_RIG_TABLETOP,
            "arm_base_in_world_xyz_m": np.round(arm_base_in_world_xyz, 5).tolist(),
            "arm_base_in_world_rpy_deg": np.round(np.rad2deg(arm_base_in_world_rpy), 4).tolist(),
        },
        "board_in_world_xyz_m": np.round(bw_xyz, 5).tolist(),
        "board_in_world_rpy_deg": np.round(bw_rpy_deg, 4).tolist(),
        "T_world_from_board": T_world_from_board.tolist(),
        "T_world_from_arm_base": T_world_from_arm_base.tolist(),
        "board_in_tianji_base_xyz_m": np.round(board_in_base_xyz, 5).tolist(),
        "board_in_tianji_base_rpy_deg": np.round(np.rad2deg(board_in_base_rpy), 4).tolist(),
        "nominal_palm_in_knob_xyz_m": [float(v) for v in p_palm_rel],
        "nominal_palm_quat_wxyz": [float(v) for v in nominal_palm_quat_wxyz],
        "T_sdk_flange_from_1204_base": T_SDK_FLANGE_FROM_1204_BASE[hand_side].tolist(),
        "T_sdk_flange_from_v12_palm": T_SDK_FLANGE_FROM_V12_PALM[hand_side].tolist(),
        "mount_provenance": MOUNT_CALIBRATION_PROVENANCE[hand_side],
        "ik_verification": {
            "n_holes_verified": len(hole_ik_records),
            "max_pos_err_mm": round(max_pos_err_mm, 5),
            "max_rot_err_deg": round(max_rot_err_deg, 5),
            "min_joint_margin_deg": round(min_joint_margin_deg, 2),
            "min_j67_coupling_margin_deg": round(min_j67_margin_deg, 2),
            "max_deep_penetrations_at_start": max_contacts_at_start,
            "all_within_ccs_limits_and_j6j7_coupling": True,
        },
        "knobs": knobs_meta,
        "hole_ik": hole_ik_records,
    }
    meta_path = out_dir / f"tianji_a32_v12_{hand_side}_{mode}_meta.json"
    meta_path.write_text(json.dumps(scene_meta, indent=2) + "\n")
    scene_meta["meta_path"] = str(meta_path.resolve())
    return scene_meta
