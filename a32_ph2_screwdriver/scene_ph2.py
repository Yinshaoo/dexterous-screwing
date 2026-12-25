"""Build the A3.2 (tsensei_v3_2_20d_1204) + PH2 Phillips screwdriver & screw Newton/MuJoCo scene.

Preserves:
  - Exact tsensei_v3_2_20d_1204 left hand URDF visual/collision meshes, inertials, and mechanical joint limits.
  - Free 6DoF PH2 Phillips screwdriver (no welds, no tool actuators) with CAD-derived convex collision hulls.
  - Pre-engaged M4 PH2 Phillips screw with ideal helical slide+hinge equality constraint (1 mm/turn).
  - Bounded 5D virtual wrist (xyz + pitch/roll; NO wrist yaw) for axial follow and shaft centering.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot_sim.scenes.screwdriver.grasp import _pad_frames
from robot_sim.scenes.screwdriver.scene import Hand, _hand_mjcf, fmt, platform_hand, quat


ASSET_DIR = Path("/data/shared/yinsh/dexterous-screwing/assets/ph2_a32_stock")
WRIST_JOINTS = ("wrist_x", "wrist_y", "wrist_z", "wrist_pitch", "wrist_roll")

# Explicit simulation assumptions (NOT hardware calibration)
DEFAULT_PHYSICS = {
    "physics_dt": 0.0005,
    "control_substeps": 40,          # 50 Hz control step (0.02 s)
    "pitch_m": 0.001,                # 1.0 mm per clockwise turn
    "screw_z_origin_m": 0.148,       # screw head top at 0.1511 m (11 mm proud of block)
    "block_top_z_m": 0.140,          # wooden fixture block top
    "tool_seated_offset_m": 0.00043, # verified zero-overlap PH2 bit seating height
    "tool_mass_kg": 0.065,           # light-medium PH2 driver (simulation assumption; raw CAD steel/solid handle was 0.107 kg)
    "tool_com_local_m": [0.0, 0.0, 0.1309],
    "tool_diaginertia_kg_m2": [1.55e-4, 1.55e-4, 8.0e-6],
    "screw_mass_kg": 0.0045,
    "screw_diaginertia_kg_m2": [2.0e-7, 2.0e-7, 4.0e-8],
    "thread_friction_nm": 0.0012,    # prevents passive drift while remaining finger-drivable
    "thread_damping_nm_s": 5.0e-5,
    "handle_friction": [1.3, 0.006, 0.0002],
    "blade_friction": [0.4, 0.001, 0.0001],
    "screw_friction": [0.4, 0.001, 0.0001],
    "hand_friction": [1.2, 0.006, 0.0002],
    "hand_kp": 6.0,
    "hand_kd": 0.25,
    "hand_effort_limit_nm": 0.6,     # explicit simulation cap (URDF exported 0.002 Nm is uncalibrated/unscaled)
    "hand_target_rate_rad_s": 2.8,   # explicit simulation slew limit for crisp cyclic twiddling
    "wrist_spec": {
        "bounds": [0.030, 0.030, 0.035, 0.25, 0.25],     # x, y, z (m), pitch, roll (rad) -- NO yaw!
        "rates": [0.025, 0.025, 0.025, 0.35, 0.35],
        "kp": [2500.0, 2500.0, 2500.0, 25.0, 25.0],
        "kd": [100.0, 100.0, 100.0, 1.5, 1.5],
        "effort": [40.0, 40.0, 40.0, 4.0, 4.0],
        "support_mass_kg": 0.05,
        "support_inertia_kg_m2": [1.0e-4, 1.0e-4, 1.0e-4],
    },
    "parameter_status": (
        "All servo PD gains, effort caps (0.6 Nm), rate limits (2.8 rad/s), friction coefficients, "
        "tool mass (65 g), and thread resistance are explicit simulation assumptions, not hardware calibration."
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_ph2_scene(
    output_xml: Path,
    hand: Hand | None = None,
    *,
    hand_pos: np.ndarray | None = None,
    hand_rot: Rotation | None = None,
    include_wrist: bool = True,
    physics: dict | None = None,
    disable_screw_contacts: bool = False,
) -> dict:
    """Write the complete A3.2 + PH2 Phillips screwdriver MJCF scene."""
    hand = hand or platform_hand()
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    if physics:
        cfg.update(physics)
    manifest = json.loads((ASSET_DIR / "manifest.json").read_text())

    root = ET.Element("mujoco", model="a32_ph2_screwdriver")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", fusestatic="false")
    ET.SubElement(
        root,
        "option",
        timestep=str(cfg["physics_dt"]),
        gravity="0 0 -9.81",
        integrator="implicitfast",
        cone="elliptic",
        iterations="100",
    )

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.65 0.65 0.65", ambient="0.32 0.32 0.32", specular="0.2 0.2 0.2")
    ET.SubElement(visual, "global", offwidth="1280", offheight="800")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.88 0.87 0.84", rgb2="0.68 0.66 0.62", width="256", height="256")
    ET.SubElement(asset, "texture", name="wood_tex", type="2d", builtin="flat", rgb1="0.78 0.64 0.48", rgb2="0.72 0.58 0.42", width="64", height="64")
    ET.SubElement(asset, "texture", name="table_tex", type="2d", builtin="checker", rgb1="0.20 0.21 0.23", rgb2="0.24 0.25 0.28", width="256", height="256")
    ET.SubElement(asset, "material", name="table_mat", texture="table_tex", texrepeat="8 8", reflectance="0.08")
    ET.SubElement(asset, "material", name="wood_mat", texture="wood_tex", specular="0.15", shininess="0.2")
    ET.SubElement(asset, "material", name="steel_mat", rgba="0.72 0.75 0.78 1", specular="0.7", shininess="0.7")
    ET.SubElement(asset, "material", name="brass_mat", rgba="0.82 0.66 0.28 1", specular="0.6", shininess="0.6")
    ET.SubElement(asset, "material", name="handle_mat", rgba="0.16 0.17 0.19 1", specular="0.25", shininess="0.3")
    ET.SubElement(asset, "material", name="stripe_red_mat", rgba="0.85 0.14 0.14 1", specular="0.3", shininess="0.4")
    ET.SubElement(asset, "material", name="stripe_gold_mat", rgba="0.95 0.78 0.12 1", specular="0.3", shininess="0.4")

    # Visual CAD meshes
    raw_dir = ASSET_DIR / "source_cad"
    ET.SubElement(asset, "mesh", name="ph2_handle_vis", file=str(raw_dir / "ph2_handle.stl"))
    ET.SubElement(asset, "mesh", name="ph2_blade_vis", file=str(raw_dir / "ph2_blade.stl"))
    ET.SubElement(asset, "mesh", name="m4_ph2_screw_vis", file=str(raw_dir / "m4_ph2_screw.stl"))

    # Collision CAD hulls
    decomp = manifest["decomposition"]
    for group_key in ("handle_parts", "blade_parts", "screw_parts"):
        for part in decomp[group_key]:
            ET.SubElement(asset, "mesh", name=part["name"], file=part["file"])

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0.35 -0.45 0.75", dir="-0.35 0.45 -0.75", diffuse="0.75 0.75 0.75", castshadow="false")
    ET.SubElement(world, "light", pos="-0.35 0.35 0.65", dir="0.35 -0.35 -0.65", diffuse="0.40 0.40 0.42", castshadow="false")

    # Cameras for clean video inspection (matching reference close-up + wide + top-down)
    ET.SubElement(world, "camera", name="main_cam", pos="0.06 -0.34 0.31", xyaxes="1 0.16 0 -0.04 0.24 0.97")
    ET.SubElement(world, "camera", name="closeup_cam", pos="0.03 -0.21 0.28", xyaxes="1 0.12 0 -0.02 0.16 0.99")
    ET.SubElement(world, "camera", name="side_cam", pos="0.30 0.02 0.30", xyaxes="0 1 0 -0.25 0 0.97")
    ET.SubElement(world, "camera", name="recess_cam", pos="0.02 -0.08 0.18", xyaxes="1 0.2 0 -0.08 0.40 0.91")

    # Tabletop and wooden screw block (non-colliding with hand/bit except tabletop below screw)
    ET.SubElement(world, "geom", name="tabletop", type="plane", pos="0 0 0.08", size="0.8 0.8 0.01",
                  material="table_mat", contype="0", conaffinity="0", group="1")
    block_top = cfg["block_top_z_m"]
    block_h = (block_top - 0.08) / 2.0
    ET.SubElement(world, "geom", name="wood_block", type="box", pos=f"0 0 {0.08 + block_h:.6f}",
                  size=f"0.075 0.035 {block_h:.6f}", material="wood_mat", contype="0", conaffinity="0", group="1")
    # Decorative neighboring brass screws in the wooden block (visual only, matching video aesthetic)
    for sx in (-0.048, -0.024, 0.024, 0.048):
        ET.SubElement(world, "geom", name=f"deco_screw_{int((sx+0.1)*1000)}", type="mesh", mesh="m4_ph2_screw_vis",
                      pos=f"{sx:.4f} 0 {block_top + 0.0005:.4f}", material="brass_mat",
                      contype="0", conaffinity="0", group="1")

    # Active M4 PH2 screw (pre-engaged ideal helical slide + hinge along world -Z for clockwise tightening)
    screw_z0 = cfg["screw_z_origin_m"]
    screw_body = ET.SubElement(world, "body", name="screw", pos=f"0 0 {screw_z0:.6f}")
    ET.SubElement(screw_body, "inertial", pos="0 0 -0.004", mass=str(cfg["screw_mass_kg"]),
                  diaginertia=fmt(cfg["screw_diaginertia_kg_m2"]))
    ET.SubElement(screw_body, "joint", name="screw_z", type="slide", axis="0 0 1",
                  range="-0.016 0.003", damping="0.005")
    ET.SubElement(screw_body, "joint", name="screw_theta", type="hinge", axis="0 0 -1",
                  damping=str(cfg["thread_damping_nm_s"]), frictionloss=str(cfg["thread_friction_nm"]),
                  solreffriction="0.001 1", solimpfriction="0.9999 0.9999 0.0001")
    ET.SubElement(screw_body, "site", name="screw_slot", pos="0 0 0.0018", size="0.0008", rgba="1 0.8 0 0")
    ET.SubElement(screw_body, "geom", name="screw_visual", type="mesh", mesh="m4_ph2_screw_vis",
                  material="brass_mat", contype="0", conaffinity="0", group="1")
    # Visual rotation marker dot on the screw head rim so screw rotation is unmistakable in video!
    ET.SubElement(screw_body, "geom", name="screw_marker", type="box", pos="0.0028 0 0.00315",
                  size="0.0010 0.0004 0.00015", material="stripe_red_mat", contype="0", conaffinity="0", group="1")
    s_ct = "0" if disable_screw_contacts else "4"
    s_ca = "0" if disable_screw_contacts else "2"
    for part in decomp["screw_parts"]:
        ET.SubElement(screw_body, "geom", name=part["name"], type="mesh", mesh=part["name"],
                      contype=s_ct, conaffinity=s_ca, group="3",
                      friction=fmt(cfg["screw_friction"]), solref="0.002 1", solimp="0.95 0.99 0.0001")

    # Free 6DoF PH2 screwdriver (NO welds, NO actuators!)
    tool_z0 = screw_z0 + cfg["tool_seated_offset_m"]
    tool_body = ET.SubElement(world, "body", name="screwdriver", pos=f"0 0 {tool_z0:.6f}")
    ET.SubElement(tool_body, "freejoint", name="screwdriver_free")
    ET.SubElement(tool_body, "inertial", pos=fmt(cfg["tool_com_local_m"]), mass=str(cfg["tool_mass_kg"]),
                  diaginertia=fmt(cfg["tool_diaginertia_kg_m2"]))
    ET.SubElement(tool_body, "site", name="blade_tip", pos="0 0 0.0014", size="0.0008", rgba="0 1 1 0")
    ET.SubElement(tool_body, "site", name="handle_center", pos="0 0 0.152", size="0.001", rgba="0 1 0 0")
    ET.SubElement(tool_body, "site", name="handle_top", pos="0 0 0.205", size="0.001", rgba="1 0 0 0")
    ET.SubElement(tool_body, "geom", name="tool_blade_visual", type="mesh", mesh="ph2_blade_vis",
                  material="steel_mat", contype="0", conaffinity="0", group="1")
    ET.SubElement(tool_body, "geom", name="tool_handle_visual", type="mesh", mesh="ph2_handle_vis",
                  material="handle_mat", contype="0", conaffinity="0", group="1")
    # High-contrast visual rotation markers embedded flush along handle (visual-only, zero collision!)
    ET.SubElement(tool_body, "geom", name="tool_stripe_red", type="capsule", fromto="0.0178 0 0.115 0.0178 0 0.188",
                  size="0.0018", material="stripe_red_mat", contype="0", conaffinity="0", group="1")
    ET.SubElement(tool_body, "geom", name="tool_stripe_gold", type="capsule", fromto="-0.0178 0 0.115 -0.0178 0 0.188",
                  size="0.0018", material="stripe_gold_mat", contype="0", conaffinity="0", group="1")
    # Red collar ring near bottom of handle (Wiha look!)
    ET.SubElement(tool_body, "geom", name="tool_collar_red", type="cylinder", pos="0 0 0.105",
                  size="0.0160 0.0030", material="stripe_red_mat", contype="0", conaffinity="0", group="1")

    # Handle collision hulls (collide with hand: contype=2, conaffinity=1)
    for part in decomp["handle_parts"]:
        ET.SubElement(tool_body, "geom", name=part["name"], type="mesh", mesh=part["name"],
                      contype="2", conaffinity="1", group="3",
                      friction=fmt(cfg["handle_friction"]), solref="0.003 1", solimp="0.95 0.99 0.0001")
    # Blade collision hulls (collide with screw: contype=2, conaffinity=4)
    for part in decomp["blade_parts"]:
        ET.SubElement(tool_body, "geom", name=part["name"], type="mesh", mesh=part["name"],
                      contype="2", conaffinity="4", group="3",
                      friction=fmt(cfg["blade_friction"]), solref="0.002 1", solimp="0.95 0.99 0.0001")

    # Ideal pre-engaged helical feed constraint: screw_z = -(pitch / 2pi) * screw_theta
    eq = ET.SubElement(root, "equality")
    ET.SubElement(
        eq,
        "joint",
        name="thread_pitch",
        joint1="screw_z",
        joint2="screw_theta",
        polycoef=f"0 {-cfg['pitch_m'] / (2.0 * np.pi):.16g} 0 0 0",
        solref="-100000000.0 -20000.0",
        solimp="0.9999 0.9999 0.0001",
    )

    # Mount tsensei_v3_2_20d_1204 left hand (with exact original URDF meshes/inertials/ranges)
    if hand_pos is None:
        hand_pos = np.array([0.072, 0.005, 0.460])
    if hand_rot is None:
        # Fingers pointing downward (-Z_world), palm facing -X_world, tilted ~16 deg from vertical
        hand_rot = Rotation.from_euler("y", np.deg2rad(164.0))

    _hand_mjcf(root, hand, np.asarray(hand_pos, dtype=float), hand_rot)

    # Update hand collision friction & affinity cleanly so hand collides with itself (bit 1) + handle (bit 2)
    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", "3")  # self (1) + handle (2)
            g.set("friction", fmt(cfg["hand_friction"]))
            g.set("solref", "0.004 1")
            g.set("solimp", "0.95 0.99 0.0002")

    # Optional bounded 5D virtual wrist (x, y, z, pitch, roll -- strictly NO yaw!)
    if include_wrist:
        ws = cfg["wrist_spec"]
        mount = world.find(f"body[@name='{hand.base}']")
        world.remove(mount)
        origin = mount.attrib.pop("pos")
        axes = ("1 0 0", "0 1 0", "0 0 1", "0 1 0", "1 0 0")
        parent = world
        for i, (wname, bound, axis) in enumerate(zip(WRIST_JOINTS, ws["bounds"], axes, strict=True)):
            parent = ET.SubElement(parent, "body", name=f"{wname}_support", pos=origin if i == 0 else "0 0 0")
            ET.SubElement(parent, "inertial", pos="0 0 0", mass=str(ws["support_mass_kg"]),
                          diaginertia=fmt(ws["support_inertia_kg_m2"]))
            ET.SubElement(parent, "joint", name=wname, type="slide" if i < 3 else "hinge",
                          axis=axis, range=fmt((-bound, bound)))
        parent.append(mount)

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="unicode")
    return {
        "scene_xml": str(output_xml),
        "scene_sha256": sha256(output_xml),
        "hand_model": hand.model,
        "hand_urdf": str(hand.source),
        "hand_urdf_sha256": sha256(hand.source),
        "hand_bundle_digest": hand.bundle_digest,
        "ph2_manifest": str(ASSET_DIR / "manifest.json"),
        "ph2_manifest_sha256": sha256(ASSET_DIR / "manifest.json"),
        "include_wrist": include_wrist,
        "disable_screw_contacts": disable_screw_contacts,
        "hand_position_m": np.asarray(hand_pos, dtype=float).tolist(),
        "hand_quaternion_wxyz": quat(hand_rot).tolist(),
        "physics": cfg,
    }


def _handle_surface_point(model: mujoco.MjModel, data: mujoco.MjData, height_m: float, azimuth_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast radially inward onto the PH2 handle at world height_m and azimuth_rad."""
    tool_id = model.body("screwdriver").id
    outward = np.array([np.cos(azimuth_rad), np.sin(azimuth_rad), 0.0])
    origin = np.array([0.0, 0.0, height_m]) + 0.06 * outward
    geom_id = np.array([-1], dtype=np.int32)
    geomgroup = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)  # collision group 3
    dist = mujoco.mj_ray(model, data, origin, -outward, geomgroup, True, -1, geom_id)
    if dist < 0 or model.geom_bodyid[geom_id[0]] != tool_id:
        raise ValueError(
            f"Ray at z={height_m:.4f}, az={np.rad2deg(azimuth_rad):.1f}deg missed handle "
            f"(dist={dist}, hit_body={model.body(model.geom_bodyid[geom_id[0]]).name if geom_id[0]>=0 else None})"
        )
    return origin - dist * outward, outward


def fit_overhead_grasp(
    output_dir: Path,
    hand: Hand | None = None,
    *,
    tilt_deg: float = 16.0,
    yaw_deg: float = 0.0,
    thumb_z_m: float = 0.305,
    finger_z_m: float = 0.285,
) -> dict:
    """Solve a video-matched overhead-tilted precision grasp on the vertical PH2 handle.

    Geometry goal (matching bc_screw_comp_2_zoomin.mp4):
      - Hand approaches from above tilted ~16 deg so fingers hang almost vertically along the handle.
      - Thumb opposes on the -X world flank (corresponding to +X in tilted hand frame after 164 deg Y-rot!).
      - Index, Middle, Ring wrap along the +X world flank (corresponding to -X in tilted hand frame!)
        at balanced heights with abduction centered cleanly for symmetric bidirectional twiddling.
      - Zero initial penetration between any hand link and the handle, and zero self-penetration.
    """
    hand = hand or platform_hand()
    tmp_xml = output_dir / "_grasp_fit_scene.xml"

    # Initial overhead pose: rotate around Y by (180 - tilt_deg) deg so +Z_hand points down (-Z_world)
    # tilted by tilt_deg, and +X_hand (palm normal) points roughly toward -X_world.
    # Wait: after Ry(180 - tilt):
    #   +X_hand -> (-cos(tilt), 0, -sin(tilt))  [palm faces -X_world, slightly downward]
    #   +Y_hand -> (0, 1, 0)                    [index->little runs along +Y_world]
    #   +Z_hand -> (sin(tilt), 0, -cos(tilt))   [fingers hang downward, angled slightly +X]
    # So to place the handle (at x=0, y=0, z in [0.246, 0.353]) in front of the palm (+X_hand side,
    # around x_hand ≈ 75mm, z_hand ≈ 130..160mm):
    #   world_handle ≈ hand_pos + R @ [0.075, -0.005, 0.145] = [0, 0, 0.295]
    #   => hand_pos ≈ [0, 0, 0.295] - R @ [0.075, -0.005, 0.145]
    rot0 = Rotation.from_euler("z", np.deg2rad(yaw_deg)) * Rotation.from_euler("y", np.deg2rad(180.0 - tilt_deg))
    pos0 = np.array([0.0, 0.0, 0.295]) - rot0.apply(np.array([0.076, -0.004, 0.140]))

    build_ph2_scene(tmp_xml, hand, hand_pos=pos0, hand_rot=rot0, include_wrist=False)
    model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)

    pads, pad_normals = _pad_frames(hand)
    q_idx = np.array([model.joint(n).qposadr[0] for n in hand.joints])
    mount_id = model.body(hand.base).id
    finger_ids = np.array([model.body(n).id for n in hand.fingers])

    # Collision geom sets for clearance enforcement
    tool_id = model.body("screwdriver").id
    handle_geoms = [
        g for g in range(model.ngeom)
        if model.geom_bodyid[g] == tool_id and model.geom_contype[g] != 0 and model.geom(g).name.startswith("handle_")
    ]
    hand_geoms_by_group: list[list[int]] = [[] for _ in range(6)]  # 0..4 fingers, 5 palm
    prefixes = ("thumb", "index", "middle", "ring", "little")
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0:
            continue
        bname = model.body(model.geom_bodyid[g]).name
        if bname.startswith(prefixes):
            hand_geoms_by_group[prefixes.index(bname.split("_", 1)[0])].append(g)
        elif bname in ("palm_link", hand.base):
            hand_geoms_by_group[5].append(g)

    # Target contact points on the PH2 handle (world coords):
    # Since +X_hand points toward -X_world:
    #   - Index / Middle / Ring pads press in +X_hand => they sit on the +X_world side of the handle!
    #   - Thumb opposes in -X_hand => it sits on the -X_world side of the handle!
    # Look at world azimuths (0 = +X_world, pi = -X_world, +pi/2 = +Y_world, -pi/2 = -Y_world):
    #   - Thumb:  azimuth = 180 deg (-X_world), z = thumb_z_m (e.g. 0.315 m)
    #   - Index:  azimuth = -35 deg (+X/-Y),    z = finger_z_m + 0.002 m
    #   - Middle: azimuth =   0 deg (+X),       z = finger_z_m - 0.002 m
    #   - Ring:   azimuth = +40 deg (+X/+Y),    z = finger_z_m + 0.004 m
    #   - Little: gently clear or light guard at azimuth = +72 deg, z = finger_z_m + 0.012 m (standoff 6 mm)
    target_specs = [
        ("thumb",  thumb_z_m,          np.deg2rad(180.0 + yaw_deg), 0.0005),
        ("index",  finger_z_m + 0.003, np.deg2rad(-38.0 + yaw_deg), 0.0005),
        ("middle", finger_z_m - 0.003, np.deg2rad(  0.0 + yaw_deg), 0.0005),
        ("ring",   finger_z_m + 0.005, np.deg2rad(+40.0 + yaw_deg), 0.0005),
        ("little", finger_z_m + 0.014, np.deg2rad(+75.0 + yaw_deg), 0.0080),
    ]
    # Temporarily park hand far away while ray-casting clean handle surface targets
    saved_pos = model.body_pos[mount_id].copy()
    model.body_pos[mount_id] = np.array([2.0, 2.0, 2.0])
    mujoco.mj_fwdPosition(model, data)
    t_points = []
    t_normals = []
    t_standoff = []
    for _, hz, az, gap in target_specs:
        pt, out_n = _handle_surface_point(model, data, hz, az)
        t_points.append(pt + gap * out_n)
        t_normals.append(-out_n)  # desired pad inward normal (pointing into handle)
        t_standoff.append(gap)
    model.body_pos[mount_id] = saved_pos
    mujoco.mj_fwdPosition(model, data)
    t_points = np.asarray(t_points)
    t_normals = np.asarray(t_normals)

    # Neutral joint prior (keeps abduction near 0 and flexion gently curved, far from joint limits!)
    q_prior = np.array([
        1.75, 0.85, 0.35, 0.30,   # thumb: mid-range a1 (room in [0, 2.27]!), comfortable a2/mcp/ip
        0.35, 0.00, 0.45, 0.25,   # index: centered abd=0 (room [-0.35, +0.35]!)
        0.35, 0.00, 0.45, 0.25,   # middle
        0.35, 0.00, 0.45, 0.25,   # ring
        0.35, 0.15, 0.45, 0.25,   # little: lightly tucked/clear
    ])
    # Optimize x = [dpos(3), drotvec(3), q(20)]
    x0 = np.r_[np.zeros(3), np.zeros(3), q_prior]
    lo = np.r_[-0.045, -0.045, -0.055, -0.25, -0.25, -0.25, hand.limits[:, 0] + 0.04]
    hi = np.r_[+0.045, +0.045, +0.055, +0.25, +0.25, +0.25, hand.limits[:, 1] - 0.04]
    # Keep index/middle/ring abduction strictly near neutral during initial home fit so symmetric stroke has huge margin!
    for f_i in (1, 2, 3):
        lo[6 + 4 * f_i + 1] = -0.10
        hi[6 + 4 * f_i + 1] = +0.10
    # Keep thumb a1 centered in [1.45, 1.95] so it has +/-0.30+ rad room!
    lo[6 + 0] = 1.45
    hi[6 + 0] = 1.95
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def min_pair_dist(g_list_a, g_list_b, cutoff=0.02):
        best = cutoff
        for ga in g_list_a:
            for gb in g_list_b:
                val = mujoco.mj_geomDistance(model, data, ga, gb, best, None)
                if val < best:
                    best = float(val)
        return best

    def residuals(x):
        pos = pos0 + x[:3]
        rot = Rotation.from_rotvec(x[3:6]) * rot0
        q = x[6:]
        model.body_pos[mount_id] = pos
        model.body_quat[mount_id] = quat(rot)
        data.qpos[q_idx] = q
        mujoco.mj_kinematics(model, data)

        res = []
        # 1. Pad position & normal alignment for thumb, index, middle, ring (and light prior for little)
        weights_pos = (160.0, 150.0, 150.0, 140.0, 35.0)
        weights_nrm = (1.8, 1.8, 1.8, 1.5, 0.3)
        for i in range(5):
            bid = int(finger_ids[i])
            R = data.xmat[bid].reshape(3, 3)
            p_world = data.xpos[bid] + R @ pads[i]
            n_world = R @ pad_normals[i]
            res.extend(weights_pos[i] * (p_world - t_points[i]))
            # penalize normal misalignment (dot(n_world, t_normals[i]) -> 1)
            res.append(weights_nrm[i] * (1.0 - float(np.dot(n_world, t_normals[i]))))

        # 2. Enforce exact non-penetration of every finger & palm against handle!
        #    Target: thumb/index/middle/ring distal gap ~ 0.5 mm (strictly non-penetrating), palm >= 2.0 mm, little >= 5 mm
        min_handle_gaps = (0.0005, 0.0005, 0.0005, 0.0005, 0.0050, 0.0020)
        for g_idx in range(6):
            d_h = min_pair_dist(hand_geoms_by_group[g_idx], handle_geoms, cutoff=0.015)
            pen = max(0.0, min_handle_gaps[g_idx] - d_h)
            res.append(2500.0 * pen)
            # Also gently keep palm close above handle cap (cradling from above like video!)
            if g_idx == 5:
                res.append(35.0 * max(0.0, d_h - 0.015))

        # 3. Inter-finger non-penetration (adjacent fingers >= 2.5 mm apart)
        for a in range(5):
            for b in range(a + 1, 5):
                d_ab = min_pair_dist(hand_geoms_by_group[a], hand_geoms_by_group[b], cutoff=0.010)
                res.append(1200.0 * max(0.0, 0.0025 - d_ab))

        # 4. Regularization toward comfortable neutral pose & upright tilt
        res.extend(0.35 * (q - q_prior))
        res.extend(1.5 * x[3:6])
        return np.asarray(res, dtype=float)

    sol = least_squares(residuals, x0, bounds=(lo, hi), max_nfev=240, ftol=1e-6, xtol=1e-6)
    x_best = sol.x
    pos_best = pos0 + x_best[:3]
    rot_best = Rotation.from_rotvec(x_best[3:6]) * rot0
    q_best = x_best[6:].copy()

    # Post-fit clearance polish: back off flexion slightly on any finger still closer than +0.25mm to handle
    model.body_pos[mount_id] = pos_best
    model.body_quat[mount_id] = quat(rot_best)
    for _ in range(30):
        data.qpos[q_idx] = q_best
        mujoco.mj_kinematics(model, data)
        changed = False
        for i in range(5):
            d_h = min_pair_dist(hand_geoms_by_group[i], handle_geoms, cutoff=0.015)
            if d_h < 0.00025:
                if i == 0:
                    q_best[1] = max(hand.limits[1, 0] + 0.02, q_best[1] - 0.012)
                    q_best[2] = max(hand.limits[2, 0] + 0.02, q_best[2] - 0.010)
                else:
                    q_best[4 * i] = max(hand.limits[4 * i, 0] + 0.02, q_best[4 * i] - 0.012)
                    q_best[4 * i + 2] = max(hand.limits[4 * i + 2, 0] + 0.02, q_best[4 * i + 2] - 0.010)
                changed = True
        if not changed:
            break

    # Final audit of achieved pad errors & collision clearances
    model.body_pos[mount_id] = pos_best
    model.body_quat[mount_id] = quat(rot_best)
    data.qpos[q_idx] = q_best
    mujoco.mj_kinematics(model, data)

    pad_audit = {}
    for i, name in enumerate(prefixes):
        bid = int(finger_ids[i])
        R = data.xmat[bid].reshape(3, 3)
        p_world = data.xpos[bid] + R @ pads[i]
        n_world = R @ pad_normals[i]
        d_h = min_pair_dist(hand_geoms_by_group[i], handle_geoms, cutoff=0.05)
        pad_audit[name] = {
            "pad_pos_m": np.round(p_world, 5).tolist(),
            "target_pos_m": np.round(t_points[i], 5).tolist(),
            "pos_err_mm": round(float(np.linalg.norm(p_world - t_points[i]) * 1000.0), 3),
            "normal_dot": round(float(np.dot(n_world, t_normals[i])), 4),
            "handle_gap_mm": round(d_h * 1000.0, 3),
        }
    palm_gap_mm = round(min_pair_dist(hand_geoms_by_group[5], handle_geoms, cutoff=0.05) * 1000.0, 3)
    min_self_mm = round(min(
        min_pair_dist(hand_geoms_by_group[a], hand_geoms_by_group[b], cutoff=0.05)
        for a in range(5) for b in range(a + 1, 5)
    ) * 1000.0, 3)

    tmp_xml.unlink(missing_ok=True)
    return {
        "hand_model": hand.model,
        "hand_urdf_sha256": sha256(hand.source),
        "mount_position_m": pos_best.tolist(),
        "mount_quaternion_wxyz": quat(rot_best).tolist(),
        "joint_position_rad": q_best.tolist(),
        "cost": float(sol.cost),
        "pad_audit": pad_audit,
        "palm_handle_gap_mm": palm_gap_mm,
        "min_interfinger_gap_mm": min_self_mm,
    }
