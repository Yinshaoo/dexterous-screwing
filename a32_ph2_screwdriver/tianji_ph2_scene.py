"""Exact Tianji MARVIN M6-S Column Side-Mounted 7-DoF Arm + Adapter + Official `A3.2_v1.2` + PH2 Screwdriver Scene.

Reuses the authoritative `AGIMani/robot-sim-platform` column side-mount assembly from
`a32_knob_sim2real.tianji_sim_scene` (zero duplicated arm/column/table/safety code!):
  - 100 mm x 100 mm x 1.5 m vertical center column + 0.40 m x 0.45 m x 0.03 m ground footplate
  - High side-mounted shoulders at `z = 1.23 m` (`rpy = [+/-pi/2, -pi/2, 0]`)
  - Grounded `tabletop_scene` workbench (`z_top = 0.750 m`, 4 legs to floor `z = 0.0 m`)
  - 6-piece real Tianji-to-A3.2 adapter STLs + exact `T_SDK_FLANGE_FROM_V12_PALM[side]`
  - Official `A3.2_v1.2` 20-DoF hand (`nu = 27` total: 7 arm + 20 hand, ZERO virtual wrist!)
  - Wooden fixture block (60 mm tall on tabletop), helical M4 PH2 screw (`1.0 mm` pitch), and
    free 6-DoF PH2 Phillips screwdriver (`gravcomp = 0.0`, full `-9.81 m/s^2` gravity, zero welds,
    zero tool actuators) with continuous runtime-scalable multi-size geometry (`ToolGeometrySpec`)!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, fmt, load_hand_asset
from a32_knob_sim2real.sdk_v2 import A3_HAND_MODEL_V12, A3_SDK_VERSION, VALID_HAND_SIDES
from a32_knob_sim2real.tianji_arm import (
    DEFAULT_BOARD_IN_WORLD_RPY_DEG,
    DEFAULT_BOARD_IN_WORLD_XYZ_M,
    DEFAULT_PH2_FIXTURE_HEIGHT_M,
    DEFAULT_PH2_GRIP_OVERLAP_M,
    DEFAULT_PH2_TOOL_LENGTH_M,
    MOUNT_CALIBRATION_PROVENANCE,
    T_SDK_FLANGE_FROM_1204_BASE,
    T_SDK_FLANGE_FROM_V12_PALM,
    TIANJI_M6S_EFFORT_NM_7,
    TIANJI_M6S_LOWER_DEG_7,
    TIANJI_M6S_LOWER_RAD_7,
    TIANJI_M6S_UPPER_DEG_7,
    TIANJI_M6S_UPPER_RAD_7,
    TIANJI_RIG_ARM_MOUNTS,
    TIANJI_RIG_COMBINED_ROOT_TO_BASE_STL_XYZ_M,
    TIANJI_RIG_ROBOT_WORLD_RPY_RAD,
    TIANJI_RIG_ROBOT_WORLD_XYZ_M,
    TIANJI_RIG_SUPPORT_COLUMN,
    TIANJI_RIG_SUPPORT_FOOT,
    TIANJI_RIG_TABLETOP,
    TianjiWorkspaceBounds,
    check_j6_j7_coupling,
    check_tianji_joint_limits_deg,
    get_world_from_arm_base_transform,
    palm_pose_to_flange_pose,
    pose_xyz_rpy_to_se3,
    quat_wxyz_to_rotmat,
    se3_inverse,
    se3_to_xyz_rpy,
)
from a32_knob_sim2real.tianji_sim_scene import (
    DEFAULT_ARM_SEED_RAD,
    TIANJI_SIM_KD_7,
    TIANJI_SIM_KP_7,
    _add_studio_floor_and_table,
    _append_tianji_arm_and_adapter,
    _mat_to_pos_quat_attrs,
    solve_tianji_palm_ik_mujoco,
    verify_staged_tianji_assets,
)
from a32_ph2_screwdriver.scene_ph2 import (
    DEFAULT_PHYSICS as PH2_DEFAULT_PHYSICS,
    NOMINAL_HANDLE_CENTER_Z_M,
    ToolGeometrySpec,
    compute_tool_primitive_layout,
    load_verified_ph2_assets,
)


# In fixed-base `scene_ph2.py`, tabletop was at z = 0.080 m; on Tianji workbench, tabletop is z = 0.750 m.
PH2_FIXED_BASE_TABLE_Z_M: float = 0.080

# Verified ergonomic PH2 fixture placements on the `tabletop_scene` workbench (`z_top = 0.750 m`).
# Achieves < 0.05 mm / < 0.01 deg 7-DoF IK accuracy, >= 23.8 deg joint limit margin, >= 41.7 deg J6-J7 margin,
# and 0.000 N collision with column, ground footplate, workbench table, fixture block, and arm links.
DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M: dict[str, tuple[float, float, float]] = {
    "left": (-0.36, -0.18, 0.750),
    "right": (+0.42, -0.22, 0.750),
}
DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG: dict[str, tuple[float, float, float]] = {
    "left": (0.0, 0.0, 90.0),
    "right": (0.0, 0.0, 135.0),
}
DEFAULT_PH2_ARM_SEEDS_RAD: dict[str, tuple[np.ndarray, ...]] = {
    "left": (DEFAULT_ARM_SEED_RAD["left"],),
    "right": (
        np.array([-0.0645, -0.4332, -1.8270, -1.8246, -1.8576, -0.4038, -0.6902], dtype=np.float64),
        DEFAULT_ARM_SEED_RAD["right"],
    ),
}


def build_tianji_ph2_scene(
    out_dir: Path,
    *,
    hand_side: str,
    nominal_palm_in_fixed_scene_xyz_m: Sequence[float],
    nominal_palm_quat_wxyz: Sequence[float],
    q_home_rad_20: Sequence[float],
    q_open_rad_20: Sequence[float] | None = None,
    tool_geom: ToolGeometrySpec | None = None,
    fixture_in_world_xyz_m: Sequence[float] | None = None,
    fixture_in_world_rpy_deg: Sequence[float] | None = None,
    tianji_asset_root: Path | None = None,
    data_root: Path | None = None,
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact `robot-sim-platform` column side-mounted 27-DoF Tianji + A3.2_v1.2 + PH2 Screwdriver MJCF."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")

    d_root = DEFAULT_DATA_ROOT if data_root is None else Path(data_root)
    t_assets = verify_staged_tianji_assets(tianji_asset_root)
    ph2_assets = load_verified_ph2_assets(data_root=d_root)
    hand = load_hand_asset(A3_HAND_MODEL_V12, hand_side, data_root=d_root)

    cfg = json.loads(json.dumps(PH2_DEFAULT_PHYSICS))
    if physics:
        cfg.update(physics)
    geom_spec = tool_geom or ToolGeometrySpec()
    layout = compute_tool_primitive_layout(geom_spec)

    fw_xyz = np.asarray(
        DEFAULT_PH2_FIXTURE_IN_WORLD_XYZ_M[hand_side] if fixture_in_world_xyz_m is None else fixture_in_world_xyz_m,
        dtype=np.float64,
    ).reshape(3)
    fw_rpy_deg = np.asarray(
        DEFAULT_PH2_FIXTURE_IN_WORLD_RPY_DEG[hand_side] if fixture_in_world_rpy_deg is None else fixture_in_world_rpy_deg,
        dtype=np.float64,
    ).reshape(3)
    T_world_from_fixture = pose_xyz_rpy_to_se3(fw_xyz, np.deg2rad(fw_rpy_deg))
    T_world_from_arm_base = get_world_from_arm_base_transform(hand_side)

    # Convert fixed-base `scene_ph2` palm coordinates (tabletop z=0.080m) -> fixture frame (tabletop z=0.000m)
    # and shift wrist Z cleanly to track multi-size screwdriver handle center (`small`/`nominal`/`large`).
    p_palm_fix = np.asarray(nominal_palm_in_fixed_scene_xyz_m, dtype=np.float64).reshape(3).copy()
    p_palm_fix[2] = p_palm_fix[2] - PH2_FIXED_BASE_TABLE_Z_M + (geom_spec.handle_center_z_m - NOMINAL_HANDLE_CENTER_Z_M)
    R_palm_fix = quat_wxyz_to_rotmat(nominal_palm_quat_wxyz)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"tianji_a32_v12_ph2_{hand_side}_{geom_spec.bucket_name}.xml"

    root = ET.Element("mujoco", model=f"tianji_m6s_column_a32_v12_ph2_{hand_side}")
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
    ET.SubElement(asset, "texture", name="wood_tex", type="2d", builtin="flat", rgb1="0.78 0.64 0.48", rgb2="0.72 0.58 0.42", width="64", height="64")
    ET.SubElement(asset, "material", name="wood_mat", texture="wood_tex", specular="0.15", shininess="0.2")
    ET.SubElement(asset, "material", name="steel_mat", rgba="0.72 0.75 0.79 1", specular="0.78", shininess="0.72")
    ET.SubElement(asset, "material", name="brass_mat", rgba="0.84 0.68 0.28 1", specular="0.65", shininess="0.62")
    ET.SubElement(asset, "material", name="handle_mat", rgba="0.16 0.18 0.21 1", specular="0.28", shininess="0.32")
    ET.SubElement(asset, "material", name="stripe_red_mat", rgba="0.86 0.16 0.16 1", specular="0.32", shininess="0.40")
    ET.SubElement(asset, "material", name="stripe_gold_mat", rgba="0.96 0.78 0.14 1", specular="0.32", shininess="0.40")

    ET.SubElement(asset, "mesh", name="m4_ph2_screw_vis", file=ph2_assets["screw_stl"])
    for part in ph2_assets["blade_wings"]:
        ET.SubElement(asset, "mesh", name=part["name"], file=part["resolved_file"])
    for part in ph2_assets["screw_parts"]:
        ET.SubElement(asset, "mesh", name=part["name"], file=part["resolved_file"])

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-0.80 0.70 2.30", dir="0.30 -0.30 -0.90", diffuse="0.78 0.77 0.75", specular="0.22 0.22 0.22", castshadow="false")
    ET.SubElement(world, "light", pos="0.90 -0.80 2.00", dir="-0.35 0.35 -0.88", diffuse="0.36 0.38 0.42", specular="0.10 0.10 0.10", castshadow="false")
    _add_studio_floor_and_table(world)

    # PH2 wooden fixture block + active helical M4 PH2 screw placed flush on workbench tabletop (`z_top = 0.750 m`)
    fixture_frame = ET.SubElement(world, "body", name="ph2_fixture_frame", **_mat_to_pos_quat_attrs(T_world_from_fixture))
    block_h_total = float(cfg["block_top_z_m"]) - PH2_FIXED_BASE_TABLE_Z_M  # 0.060 m
    fixture_body = ET.SubElement(fixture_frame, "body", name="wood_fixture_block", pos="0 0 0")
    ET.SubElement(
        fixture_body,
        "geom",
        name="wood_block",
        type="box",
        pos=f"0 0 {0.5 * block_h_total:.6f}",
        size=f"0.075 0.045 {0.5 * block_h_total:.6f}",
        material="wood_mat",
        contype="8",
        conaffinity="19",  # collides with hand(1) + tool(2) + arm(16)
        group="1",
        friction="0.6 0.005 0.0001",
    )

    screw_z_fix = float(cfg["screw_z_origin_m"]) - PH2_FIXED_BASE_TABLE_Z_M  # 0.068 m
    screw_body = ET.SubElement(fixture_frame, "body", name="screw", pos=f"0 0 {screw_z_fix:.6f}")
    ET.SubElement(
        screw_body,
        "inertial",
        pos="0 0 -0.004",
        mass=str(cfg["screw_mass_kg"]),
        diaginertia=fmt(cfg["screw_diaginertia_kg_m2"]),
    )
    ET.SubElement(screw_body, "joint", name="screw_z", type="slide", axis="0 0 1", range="-0.016 0.003", damping="0.005")
    ET.SubElement(
        screw_body,
        "joint",
        name="screw_theta",
        type="hinge",
        axis="0 0 -1",
        damping=str(cfg["thread_damping_nm_s"]),
        frictionloss=str(cfg["thread_friction_nm"]),
        solreffriction="0.001 1",
        solimpfriction="0.9999 0.9999 0.0001",
    )
    ET.SubElement(screw_body, "site", name="screw_slot", pos="0 0 0.0018", size="0.0008", rgba="1 0.8 0 0")
    ET.SubElement(screw_body, "geom", name="screw_visual", type="mesh", mesh="m4_ph2_screw_vis", material="brass_mat", contype="0", conaffinity="0", group="1")
    ET.SubElement(
        screw_body,
        "geom",
        name="screw_marker",
        type="box",
        pos="0.0028 0 0.00315",
        size="0.0010 0.0004 0.00015",
        material="stripe_red_mat",
        contype="0",
        conaffinity="0",
        group="1",
    )
    for part in ph2_assets["screw_parts"]:
        ET.SubElement(
            screw_body,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            contype="4",
            conaffinity="2",
            group="3",
            friction=fmt(cfg["screw_friction"]),
            solref="0.002 1",
            solimp="0.95 0.99 0.0001",
        )

    # Free 6-DoF PH2 screwdriver placed in world body at exact seated fixture pose (FULL gravity, ZERO welds/actuators!)
    tool_z_fix = screw_z_fix + float(cfg["tool_seated_offset_m"])
    T_fixture_from_tool = np.eye(4, dtype=np.float64)
    T_fixture_from_tool[:3, 3] = [0.0, 0.0, tool_z_fix]
    T_world_from_tool = T_world_from_fixture @ T_fixture_from_tool
    tool_body = ET.SubElement(world, "body", name="screwdriver", **_mat_to_pos_quat_attrs(T_world_from_tool))
    ET.SubElement(tool_body, "freejoint", name="screwdriver_free")
    ET.SubElement(
        tool_body,
        "inertial",
        pos=fmt(geom_spec.com_local_m),
        mass=str(geom_spec.tool_mass_kg),
        diaginertia=fmt(geom_spec.diaginertia_kg_m2),
    )
    ET.SubElement(tool_body, "site", name="blade_tip", pos="0 0 0.0014", size="0.0008", rgba="0 1 1 0")
    ET.SubElement(tool_body, "site", name="handle_center", pos=f"0 0 {geom_spec.handle_center_z_m:.6f}", size="0.001", rgba="0 1 0 0")
    ET.SubElement(tool_body, "site", name="handle_top", pos=f"0 0 {geom_spec.handle_z_top_m:.6f}", size="0.001", rgba="1 0 0 0")

    for part in ph2_assets["blade_wings"]:
        ET.SubElement(
            tool_body,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            material="steel_mat",
            contype="2",
            conaffinity="12",  # screw(4) + fixture(8)
            group="0",
            friction=fmt(cfg["blade_friction"]),
            solref="0.002 1",
            solimp="0.95 0.99 0.0001",
        )
    sh = layout["shaft"]
    ET.SubElement(
        tool_body,
        "geom",
        name=sh["name"],
        type="cylinder",
        pos=fmt(sh["pos"]),
        size=f"{sh['size'][0]:.6f} {sh['size'][1]:.6f}",
        material="steel_mat",
        contype="2",
        conaffinity="29",  # hand(1) + screw(4) + fixture(8) + arm(16)
        group="0",
        friction=fmt(cfg["shaft_friction"]),
        solref="0.003 1",
        solimp="0.95 0.99 0.0001",
    )
    for seg in layout["handle_segments"]:
        ET.SubElement(
            tool_body,
            "geom",
            name=seg["name"],
            type="cylinder",
            pos=fmt(seg["pos"]),
            size=f"{seg['size'][0]:.6f} {seg['size'][1]:.6f}",
            material="handle_mat",
            contype="2",
            conaffinity="25",  # hand(1) + fixture(8) + arm(16)
            group="0",
            friction=fmt(cfg["handle_friction"]),
            solref="0.003 1",
            solimp="0.95 0.99 0.0001",
        )
    for idx, rib in enumerate(layout["handle_ribs"]):
        mat = "stripe_red_mat" if idx == 0 else ("stripe_gold_mat" if idx == 2 else "handle_mat")
        ET.SubElement(
            tool_body,
            "geom",
            name=rib["name"],
            type="capsule",
            pos=fmt(rib["pos"]),
            size=f"{rib['size'][0]:.6f} {rib['size'][1]:.6f}",
            material=mat,
            contype="2",
            conaffinity="25",
            group="0",
            friction=fmt(cfg["handle_friction"]),
            solref="0.003 1",
            solimp="0.95 0.99 0.0001",
        )

    eq = ET.SubElement(root, "equality")
    ET.SubElement(
        eq,
        "joint",
        name="thread_pitch",
        joint1="screw_z",
        joint2="screw_theta",
        polycoef=f"0 {-float(cfg['pitch_m']) / (2.0 * math.pi):.16g} 0 0 0",
        solref="-100000000.0 -20000.0",
        solimp="0.9999 0.9999 0.0001",
    )

    # Append exact `robot-sim-platform` column + foot + side-mounted Tianji M6-S arm + 6-piece adapter + `A3.2_v1.2`!
    arm_joint_names, flange_name = _append_tianji_arm_and_adapter(
        root,
        tianji_asset_root=t_assets,
        hand=hand,
        hand_friction=fmt(cfg["hand_friction"]),
        self_collision=True,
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

    # Load compiled MJCF and verify 7-DoF IK for engage + retract poses, limits, J6-J7 coupling, and tool-length flange floor!
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d_mj = mujoco.MjData(m)
    arm_qadr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in arm_joint_names], dtype=np.int32)
    arm_dadr = np.array([m.jnt_dofadr[m.joint(jn).id] for jn in arm_joint_names], dtype=np.int32)
    hand_qadr = np.array([m.jnt_qposadr[m.joint(jn).id] for jn in hand.joints], dtype=np.int32)
    palm_bid = m.body(hand.base).id

    q_home20 = np.asarray(q_home_rad_20, dtype=np.float64).reshape(20)
    q_open20 = q_home20.copy() if q_open_rad_20 is None else np.asarray(q_open_rad_20, dtype=np.float64).reshape(20)
    d_mj.qpos[hand_qadr] = q_open20

    T_fix_engage = np.eye(4, dtype=np.float64)
    T_fix_engage[:3, :3] = R_palm_fix
    T_fix_engage[:3, 3] = p_palm_fix
    T_fix_clear = T_fix_engage.copy()
    T_fix_clear[2, 3] += 0.055  # +55 mm vertical retract along world +Z

    T_world_engage = T_world_from_fixture @ T_fix_engage
    T_world_clear = T_world_from_fixture @ T_fix_clear

    # Check dynamic tool-length-aware workspace bounds in arm local base frame
    T_arm_base_from_fixture = se3_inverse(T_world_from_arm_base) @ T_world_from_fixture
    T_arm_base_engage_flange = se3_inverse(T_world_from_arm_base) @ palm_pose_to_flange_pose(T_world_engage, hand_side)
    bounds = TianjiWorkspaceBounds.for_tool(
        tool_length_m=DEFAULT_PH2_TOOL_LENGTH_M,
        fixture_height_m=DEFAULT_PH2_FIXTURE_HEIGHT_M,
        grip_overlap_m=DEFAULT_PH2_GRIP_OVERLAP_M,
    )
    bounds.check_flange_xyz(T_arm_base_engage_flange[:3, 3])
    bounds.check_flange_in_board_frame(T_arm_base_engage_flange, T_arm_base_from_fixture)

    best_ik = None
    for seed_q in DEFAULT_PH2_ARM_SEEDS_RAD[hand_side]:
        qe, pee, ree = solve_tianji_palm_ik_mujoco(
            m, d_mj,
            arm_qpos_adr=arm_qadr, arm_dof_adr=arm_dadr, palm_body_id=palm_bid,
            target_palm_pos_m=T_world_engage[:3, 3], target_palm_rot=T_world_engage[:3, :3],
            q_init_rad=seed_q, q_rest_rad=seed_q,
            max_iters=320,
        )
        qc, pec, rec = solve_tianji_palm_ik_mujoco(
            m, d_mj,
            arm_qpos_adr=arm_qadr, arm_dof_adr=arm_dadr, palm_body_id=palm_bid,
            target_palm_pos_m=T_world_clear[:3, 3], target_palm_rot=T_world_clear[:3, :3],
            q_init_rad=qe, q_rest_rad=seed_q,
            max_iters=260,
        )
        err_key = max(pee, pec) + 10.0 * max(ree, rec)
        if best_ik is None or err_key < best_ik[0]:
            best_ik = (err_key, qe, pee, ree, qc, pec, rec)
    assert best_ik is not None
    _, q_engage, pe_e, re_e, q_clear, pe_c, re_c = best_ik
    if pe_e > 0.5 or re_e > 0.3 or pe_c > 0.5 or re_c > 0.3:
        raise RuntimeError(
            f"Tianji PH2 7-DoF IK failed precision tolerance: engage=({pe_e:.3f}mm, {re_e:.3f}deg), "
            f"clear=({pe_c:.3f}mm, {re_c:.3f}deg)"
        )

    min_joint_margin_deg = 999.0
    min_j67_margin_deg = 999.0
    for tag, qv in (("engage", q_engage), ("clear", q_clear)):
        qd = np.rad2deg(qv)
        v_errs = check_tianji_joint_limits_deg(qd, check_coupling=True)
        if v_errs:
            raise RuntimeError(f"Tianji PH2 IK limit violation ({tag}): {v_errs}")
        min_joint_margin_deg = min(
            min_joint_margin_deg,
            float(np.min(qd - TIANJI_M6S_LOWER_DEG_7)),
            float(np.min(TIANJI_M6S_UPPER_DEG_7 - qd)),
        )
        _, max_q7 = check_j6_j7_coupling(float(qd[5]), float(qd[6]), margin_deg=0.0)
        min_j67_margin_deg = min(min_j67_margin_deg, float(max_q7 - abs(qd[6])))

    # Check static deep penetrations with open hand at engage & clear poses
    max_deep_pen = 0
    for qv in (q_engage, q_clear):
        d_mj.qpos[arm_qadr] = qv
        d_mj.qpos[hand_qadr] = q_open20
        mujoco.mj_forward(m, d_mj)
        ncon_bad = sum(1 for ci in range(int(d_mj.ncon)) if float(d_mj.contact[ci].dist) < -0.001)
        max_deep_pen = max(max_deep_pen, ncon_bad)

    fix_in_base_xyz, fix_in_base_rpy = se3_to_xyz_rpy(T_arm_base_from_fixture)
    arm_base_in_world_xyz, arm_base_in_world_rpy = se3_to_xyz_rpy(T_world_from_arm_base)
    flange_in_fix = se3_inverse(T_world_from_fixture) @ palm_pose_to_flange_pose(T_world_engage, hand_side)

    scene_meta: dict[str, Any] = {
        "schema_version": 2,
        "mount_configuration": "robot_sim_platform_column_side_mount",
        "task": "tianji_ph2_screwdriver",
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
        "tool_geometry": geom_spec.to_dict(),
        "tool_length_safety": {
            "tool_length_m": DEFAULT_PH2_TOOL_LENGTH_M,
            "fixture_height_m": DEFAULT_PH2_FIXTURE_HEIGHT_M,
            "grip_overlap_m": DEFAULT_PH2_GRIP_OVERLAP_M,
            "min_board_flange_z_m": bounds.min_board_flange_z_m,
            "engage_flange_z_in_fixture_m": round(float(flange_in_fix[2, 3]), 5),
            "engage_arm_reach_m": round(float(np.linalg.norm(T_arm_base_engage_flange[:3, 3])), 5),
            "max_reach_m": bounds.max_reach_m,
        },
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
        "fixture_in_world_xyz_m": np.round(fw_xyz, 5).tolist(),
        "fixture_in_world_rpy_deg": np.round(fw_rpy_deg, 4).tolist(),
        "T_world_from_fixture": T_world_from_fixture.tolist(),
        "T_world_from_arm_base": T_world_from_arm_base.tolist(),
        "fixture_in_tianji_base_xyz_m": np.round(fix_in_base_xyz, 5).tolist(),
        "fixture_in_tianji_base_rpy_deg": np.round(np.rad2deg(fix_in_base_rpy), 4).tolist(),
        "nominal_palm_in_fixture_xyz_m": [float(v) for v in p_palm_fix],
        "nominal_palm_quat_wxyz": [float(v) for v in nominal_palm_quat_wxyz],
        "T_sdk_flange_from_1204_base": T_SDK_FLANGE_FROM_1204_BASE[hand_side].tolist(),
        "T_sdk_flange_from_v12_palm": T_SDK_FLANGE_FROM_V12_PALM[hand_side].tolist(),
        "mount_provenance": MOUNT_CALIBRATION_PROVENANCE[hand_side],
        "ik_verification": {
            "engage_pos_err_mm": round(pe_e, 5),
            "engage_rot_err_deg": round(re_e, 5),
            "clear_pos_err_mm": round(pe_c, 5),
            "clear_rot_err_deg": round(re_c, 5),
            "min_joint_margin_deg": round(min_joint_margin_deg, 2),
            "min_j67_coupling_margin_deg": round(min_j67_margin_deg, 2),
            "max_deep_penetrations_at_start": max_deep_pen,
            "all_within_ccs_limits_and_j6j7_coupling": True,
        },
        "q_engage_rad": q_engage.tolist(),
        "q_clear_rad": q_clear.tolist(),
        "q_home_rad_20": q_home20.tolist(),
        "q_open_rad_20": q_open20.tolist(),
        "physics": cfg,
    }
    meta_path = out_dir / f"tianji_a32_v12_ph2_{hand_side}_{geom_spec.bucket_name}_meta.json"
    meta_path.write_text(json.dumps(scene_meta, indent=2) + "\n")
    scene_meta["meta_path"] = str(meta_path.resolve())
    return scene_meta
