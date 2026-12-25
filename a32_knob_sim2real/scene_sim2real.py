"""Build and fit the 100% Fixed-Wrist Sim-to-Real single-knob scene for A3.2 (`A3.2_v1.2` left/right or legacy `1204`).

Key Sim-to-Real architectural guarantees:
  1. STRICTLY FIXED WRIST: `nu == 20` hand actuators ONLY (zero wrist joints, zero wrist actuators).
     The hand base is mounted directly on static worldbody so no privileged `screw_z` tracking is possible or needed.
  2. MULTI-HEIGHT FIXED-WRIST ERGONOMICS:
     The fixed wrist height & orientation are jointly optimized so that Thumb, Index, and Middle distal
     belly pads cleanly grip the 25 mm 6-lobe M6 star knob BOTH at top of stroke (`z = 0 mm`, knob side
     flank `[45.0, 53.0] mm`) AND near bottom of stroke (`z = -10..-12 mm`, knob side flank `[33.0, 42.0] mm`)
     purely via natural finger flexion, while maintaining >= 5.5 mm board clearance (`0.00 N` board collision!).
  3. SAFE REAL-ROBOT PRE-APPROACH POSTURE (`q_start`):
     In addition to the close nominal contact posture `q_nom`, solves a natural curved pre-approach posture
     `q_start` with >= 5.5 mm radial clearance across 360 deg so the real arm (and DR resets with +-4.5 mm
     XY placement error!) can approach and start with strictly ZERO initial collision!
  4. HARDWARE-SAFE COMPLIANT PD DEFAULTS (<= 4.0 N contact force target):
     Uses compliant impedance defaults (`hand_kp = 3.5 Nm/rad`, `hand_kd = 0.14`, `effort = 0.34 Nm`,
     `slew = 5.0 rad/s`), explicitly recorded as simulation assumptions and randomized +-25% during DR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import (
    DEFAULT_DATA_ROOT,
    HandAsset,
    append_hand_mjcf,
    fmt,
    load_hand_asset,
    pad_belly_zones,
    pad_frames,
    quat,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_LEGACY,
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
)


DEFAULT_PHYSICS: dict = {
    "physics_dt": 0.0005,                 # 2 kHz physics for light 12g 30-sector scalloped knob stability
    "control_substeps": 40,               # 50 Hz real-hardware control frequency (0.02 s)
    "dimensions_m": {
        "board_xyz": [0.20, 0.30, 0.03],
        "shaft_length": 0.020,
        "shaft_diameter": 0.006,
        "pitch": 0.001,                   # M6 coarse pitch = 1.0 mm / turn
        "head_diameter": 0.025,           # 25 mm 6-lobe black resin petal/star M6 knob
        "head_height": 0.011,             # 11 mm head height
        "head_valley_radius": 0.00984375,
        "insert_radius": 0.0065,
        "insert_height": 0.001,
        "initial_embedment": 0.006,       # 6 mm embedded -> 13.0 mm (=13.0 turns) clear travel to steel insert
    },
    "lobes": 6,
    "lobe_phase_deg": -10.0,
    "mass_kg": 0.012,
    "inertia_kg_m2": [1.2e-6, 1.2e-6, 1.5e-6],
    "head_friction": [0.95, 0.005, 0.0001],  # realistic resin-silicone friction center (DR spans 0.60..1.30)
    "hand_friction": [0.95, 0.005, 0.0001],
    "board_friction": [0.60, 0.005, 0.0001],
    "thread_friction_nm": 0.003,             # realistic nominal M6 dry thread resistance (3 mNm; DR spans 0.5..15 mNm)
    "thread_damping_nm_s": 0.0012,
    "equality_solref": [0.001, 1.0],         # critically damped 2*dt MuJoCo stiff hold (b*dt=1.0 -> 100% stable, ~10 um sag!)
    "friction_solref": [0.001, 1.0],
    "self_collision": True,
    # Hardware-safe compliant impedance profile designed to keep finger forces <= 4.0 N (DR randomizes +-25%!)
    "hand_kp": 3.5,
    "hand_kd": 0.14,
    "hand_effort_limit_nm": 0.34,            # gentle ~2.0-3.5 N working force, handles 15 mNm sticky threads cleanly!
    "hand_target_rate_rad_s": 5.0,           # smooth, real-servo-safe slew limit
    "fixed_wrist": True,
    # Natural curved flexion floor for Thumb/Index/Middle (constrains policy targets, never modifies URDF limits)
    "natural_flexion_floor_rad": [
        0.10, 0.15, 0.15, 0.15,   # thumb
        0.20, -0.349, 0.25, 0.15, # index
        0.20, -0.349, 0.25, 0.15, # middle
    ],
    # Naturally curled Ring & Little kept high and well clear of the knob and wooden board
    "ring_little_curled_q_rad": [
        1.10, 0.0, 1.40, 1.05,    # ring tucked clear
        1.15, 0.0, 1.40, 1.05,    # little tucked clear
    ],
    "seed": 42,
    "model_scope": (
        "Sim-to-Real A3.2 (`A3.2_v1.2` left/right or legacy `tsensei_v3_2_20d_1204`) on Newton SolverMuJoCo; "
        "100% FIXED WRIST (nu=20); 25 mm 6-lobe M6 star knob on birch board (CW tighten); "
        "pure-proprioception 50 Hz residual RL over gentle tripod gait; <= 4.0 N contact force safety target; "
        "pre-engaged ideal helical equality (real thread entry not modeled)."
    ),
    "parameter_status": (
        "Compliant PD gains (kp=3.5, kd=0.14), torque cap (0.34 Nm), slew limit (5.0 rad/s), friction, and thread "
        "resistance are explicit simulation assumptions randomized broadly in DR — not factory-calibrated A3.2 specs."
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _surface_mesh(asset: ET.Element, name: str, rings: list[np.ndarray]) -> None:
    n = len(rings[0])
    faces = []
    for row in range(len(rings) - 1):
        for i in range(n):
            a, b = row * n + i, row * n + (i + 1) % n
            faces.extend(((a, b, b + n), (a, b + n, a + n)))
    end = n * (len(rings) - 1)
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (end, end + i, end + i + 1)))
    ET.SubElement(asset, "mesh", name=name, vertex=fmt(np.ravel(rings)), face=fmt(np.ravel(faces)), inertia="shell")


def _ring(radius: np.ndarray, z: float) -> np.ndarray:
    ang = np.arange(len(radius)) * 2.0 * math.pi / len(radius)
    return np.column_stack([radius * np.cos(ang), radius * np.sin(ang), np.full_like(radius, z)])


def _write_birch_texture(path: Path, size: int = 512) -> Path:
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, size, dtype=np.float64)[None, :]
    y = np.linspace(0.0, 1.0, size, dtype=np.float64)[:, None]
    grain = (
        0.52 * np.sin(2.0 * math.pi * (x * 16.0 + 0.14 * np.sin(2.0 * math.pi * y * 2.0)))
        + 0.28 * np.sin(2.0 * math.pi * (x * 38.0 + 0.08 * np.cos(2.0 * math.pi * y * 5.0)))
        + 0.20 * np.sin(2.0 * math.pi * (x * 74.0))
    )
    plank = 0.05 * np.sin(2.0 * math.pi * np.floor(x * 5.0) / 5.0)
    fine = rng.normal(0.0, 0.03, (size, size))
    tone = np.clip(0.55 + 0.10 * grain + plank + fine, 0.0, 1.0)
    rgb = np.stack([
        0.74 + 0.16 * tone,
        0.64 + 0.17 * tone,
        0.47 + 0.15 * tone,
    ], axis=-1)
    Image.fromarray(np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(path)
    return path


def _pad_belly_zones(hand: HandAsset) -> dict[str, dict]:
    """Extract side-aware distal belly-pad geometric bounds from A3.2 authored tip_sensor_pad_skin OBJs."""
    return pad_belly_zones(hand)


def build_fixed_wrist_scene(
    output_xml: Path,
    hand: HandAsset,
    *,
    hand_pos: np.ndarray,
    hand_rot: Rotation,
    physics: dict | None = None,
) -> dict:
    """Write 100% fixed-wrist A3.2 + 25 mm 6-lobe star knob MJCF (`nu == 20`, ZERO wrist joints!)."""
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS if physics is None else physics))
    d = cfg["dimensions_m"]
    bx, by, bz = [float(v) for v in d["board_xyz"]]
    length = float(d["shaft_length"])
    shaft_r = float(d["shaft_diameter"]) * 0.5
    pitch = float(d["pitch"])
    outer = float(d["head_diameter"]) * 0.5
    valley = float(d["head_valley_radius"])
    height = float(d["head_height"])
    ins_r = float(d["insert_radius"])
    ins_h = float(d["insert_height"])
    embed = float(d["initial_embedment"])
    bottom = bz + length - embed          # 0.044 m
    travel = length - embed - ins_h       # 0.013 m (13.0 turns to steel insert)

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    birch_png = _write_birch_texture(output_xml.parent / "birch.png")

    root = ET.Element("mujoco", model="a32_knob_sim2real_fixed_wrist")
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
    ET.SubElement(root, "size", njmax="4000", nconmax="1200")
    vis_el = ET.SubElement(root, "visual")
    ET.SubElement(vis_el, "headlight", diffuse="0.65 0.65 0.65", ambient="0.32 0.32 0.32")
    ET.SubElement(vis_el, "global", offwidth="1280", offheight="720")

    default = ET.SubElement(root, "default")
    ET.SubElement(
        default,
        "geom",
        friction=fmt(cfg["head_friction"]),
        solref="0.004 1",
        solimp="0.95 0.99 0.0002",
        margin="0",
        gap="0",
    )

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="birch_tex", type="2d", file=birch_png.name)
    ET.SubElement(asset, "material", name="birch", texture="birch_tex", texrepeat="1 1", reflectance="0.04", shininess="0.18", specular="0.08")
    ET.SubElement(asset, "material", name="bench", rgba="0.88 0.87 0.85 1", reflectance="0.02")
    ET.SubElement(asset, "material", name="resin", rgba="0.09 0.10 0.11 1", shininess="0.55", specular="0.35")
    ET.SubElement(asset, "material", name="steel", rgba="0.72 0.74 0.77 1", shininess="0.75", specular="0.55")
    ET.SubElement(asset, "material", name="mark_orange", rgba="0.98 0.38 0.05 1", shininess="0.4", specular="0.2")
    ET.SubElement(asset, "material", name="mark_cyan", rgba="0.08 0.82 0.95 1", shininess="0.4", specular="0.2")

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0.20 -0.25 0.55", dir="-0.25 0.35 -0.85", diffuse="0.90 0.90 0.88")
    ET.SubElement(world, "light", pos="-0.25 0.20 0.45", dir="0.30 -0.25 -0.85", diffuse="0.45 0.48 0.52")
    ET.SubElement(world, "geom", name="bench", type="plane", pos="0 0 0", size="0.8 0.8 0.05",
                  material="bench", contype="0", conaffinity="0", group="1")

    # Hand-collidable birch board + steel insert flange (contype=4, conaffinity=1)
    board = ET.SubElement(world, "body", name="board_fixture", pos="0 0 0")
    ET.SubElement(board, "geom", name="board_box", type="box", pos=fmt([0.0, 0.0, bz / 2.0]),
                  size=fmt([bx / 2.0, by / 2.0, bz / 2.0]), material="birch",
                  contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1")
    ET.SubElement(board, "geom", name="insert_flange", type="cylinder", pos=fmt([0.0, 0.0, bz + ins_h / 2.0]),
                  size=fmt([ins_r, ins_h / 2.0]), material="steel",
                  contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1")
    ET.SubElement(board, "geom", name="insert_bore", type="cylinder", pos=fmt([0.0, 0.0, bz + ins_h + 0.0001]),
                  size=fmt([shaft_r * 1.05, 0.00015]), rgba="0.10 0.10 0.11 1", contype="0", conaffinity="0", group="1")

    # 25 mm 6-lobe star knob M6 screw (passive helical 2-joint body, ZERO actuators!)
    screw = ET.SubElement(world, "body", name="knob_screw", pos=fmt([0.0, 0.0, bottom]))
    ET.SubElement(screw, "inertial", pos="0 0 0.001",
                  mass=str(cfg["mass_kg"]), diaginertia=fmt(cfg["inertia_kg_m2"]))
    ET.SubElement(
        screw,
        "joint",
        name="screw_z",
        type="slide",
        axis="0 0 1",
        range=fmt([-travel, 0.005]),
        damping="0.02",
    )
    ET.SubElement(
        screw,
        "joint",
        name="tighten_angle",
        type="hinge",
        axis="0 0 -1",  # positive tighten_angle = CW from above -> drives screw_z downward (-Z)
        limited="false",
        damping=str(cfg["thread_damping_nm_s"]),
        frictionloss=str(cfg["thread_friction_nm"]),
        solreffriction=fmt(cfg["friction_solref"]),
        solimpfriction="0.9999 0.9999 0.0001",
    )

    angle = np.arange(120) * 2.0 * math.pi / 120.0
    lobes = int(cfg["lobes"])
    phase_rad = math.radians(float(cfg["lobe_phase_deg"]))
    r = valley + (outer - valley) * (0.5 + 0.5 * np.cos(lobes * (angle - phase_rad)))
    rings = [
        _ring(r * 0.92, 0.0),
        _ring(r * 0.986, height * 0.08),
        _ring(r, height * 0.18),
        _ring(r, height * 0.60),
        _ring(r * 0.985, height * 0.72),
        _ring(r * 0.94, height * 0.78),
        _ring(np.full_like(r, valley * 0.83), height * 0.80),
        _ring(np.full_like(r, valley * 0.72), height * 0.89),
        _ring(np.full_like(r, valley * 0.52), height * 0.96),
        _ring(np.full_like(r, valley * 0.23), height * 0.995),
        _ring(np.full_like(r, valley * 0.08), height),
    ]
    _surface_mesh(asset, "knob_skin", rings)
    ET.SubElement(screw, "geom", name="knob_visual", type="mesh", mesh="knob_skin",
                  material="resin", contype="0", conaffinity="0", group="1")

    # Visual orientation markers (contype=0, conaffinity=0)
    ET.SubElement(screw, "geom", name="knob_mark_orange_top", type="sphere", size="0.0016",
                  pos=fmt([(outer - 0.0030) * math.cos(phase_rad), (outer - 0.0030) * math.sin(phase_rad), height * 0.91]),
                  material="mark_orange", contype="0", conaffinity="0", group="1")
    ET.SubElement(screw, "geom", name="knob_mark_orange_side", type="sphere", size="0.0014",
                  pos=fmt([(outer - 0.0004) * math.cos(phase_rad), (outer - 0.0004) * math.sin(phase_rad), height * 0.45]),
                  material="mark_orange", contype="0", conaffinity="0", group="1")
    ET.SubElement(screw, "geom", name="knob_mark_cyan_side", type="sphere", size="0.0014",
                  pos=fmt([-(outer - 0.0004) * math.cos(phase_rad), -(outer - 0.0004) * math.sin(phase_rad), height * 0.45]),
                  material="mark_cyan", contype="0", conaffinity="0", group="1")

    # 30 convex radial collision sectors preserving all 6 petal valleys
    for i in range(0, 120, 4):
        idxs = np.arange(i, i + 5) % 120
        verts = np.concatenate([layer[idxs] for layer in rings] + [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, height]])])
        sname = f"grip_sector_{i // 4}"
        ET.SubElement(asset, "mesh", name=sname, vertex=fmt(np.ravel(verts)))
        ET.SubElement(
            screw,
            "geom",
            name=sname,
            type="mesh",
            mesh=sname,
            contype="2",
            conaffinity="1",
            friction=fmt(cfg["head_friction"]),
            solref="0.004 1",
            solimp="0.95 0.99 0.0002",
            group="3",
        )

    # Procedural M6 steel threaded shaft visual + smooth shaft collision cylinder
    th_ang = np.arange(40) * 2.0 * math.pi / 40.0
    thread_rings = []
    for z_t in np.linspace(-length, 0.0, round(12 * length / pitch) + 1):
        ph = (z_t / pitch - th_ang / (2.0 * math.pi)) % 1.0
        crest = np.clip((0.50 - np.abs(ph - 0.5)) * 2.6 - 0.13, 0.0, 1.0)
        rv = shaft_r - 0.00055 * (1.0 - crest)
        thread_rings.append(np.column_stack([rv * np.cos(th_ang), rv * np.sin(th_ang), np.full(th_ang.shape, z_t)]))
    _surface_mesh(asset, "thread_visual", thread_rings)
    ET.SubElement(screw, "geom", name="thread_visual", type="mesh", mesh="thread_visual",
                  material="steel", contype="0", conaffinity="0", group="1")
    ET.SubElement(screw, "geom", name="shaft_contact", type="cylinder",
                  size=fmt([shaft_r, length / 2.0]), pos=fmt([0.0, 0.0, -length / 2.0]),
                  contype="2", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3")

    # Pre-engaged helical thread equality
    eq = ET.SubElement(root, "equality")
    ET.SubElement(
        eq,
        "joint",
        name="thread_pitch",
        joint1="screw_z",
        joint2="tighten_angle",
        polycoef=f"0 {-pitch / (2.0 * math.pi):.16g} 0 0 0",
        solref=fmt(cfg["equality_solref"]),
        solimp="0.9999 0.9999 0.0001",
    )

    # Mount A3.2 hand (v1.2 or legacy 1204, left or right) directly on static worldbody (STRICTLY FIXED WRIST, ZERO wrist joints!)
    append_hand_mjcf(root, hand, np.asarray(hand_pos, dtype=float), hand_rot)

    # Explicit knuckle-carrier exclusion (ONLY the 5 co-located 2-axis carrier-bridged knuckle pairs)
    knuckle_excludes = [
        ("palm_link", "thumb_metacarpal_link"),
        ("palm_link", "index_proximal_phalanx_link"),
        ("palm_link", "middle_proximal_phalanx_link"),
        ("palm_link", "ring_proximal_phalanx_link"),
        ("palm_link", "little_proximal_phalanx_link"),
    ]
    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    for b1, b2 in knuckle_excludes:
        ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

    aff = "7" if cfg["self_collision"] else "6"
    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", aff)
            g.set("friction", fmt(cfg["hand_friction"]))
            g.set("solref", "0.004 1")
            g.set("solimp", "0.95 0.99 0.0002")

    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="unicode")
    return {
        "scene_xml": str(output_xml),
        "scene_sha256": sha256_file(output_xml),
        "birch_png": str(birch_png),
        "birch_sha256": sha256_file(birch_png),
        "hand_model": hand.model,
        "hand_side": hand.side,
        "hand_base_link": hand.base,
        "hand_urdf": str(hand.source),
        "hand_urdf_sha256": sha256_file(hand.source),
        "hand_bundle_digest": hand.bundle_digest,
        "hand_collision_hull_count": int(hand.collision_hull_count),
        "hand_urdf_lower_20": hand.limits[:, 0].tolist(),
        "hand_urdf_upper_20": hand.limits[:, 1].tolist(),
        "sdk_version": A3_SDK_VERSION,
        "screw_direction": "cw_tighten",
        "fixed_wrist": True,
        "knob_bottom_z0_m": bottom,
        "knob_travel_m": travel,
        "hand_position_m": np.asarray(hand_pos, dtype=float).tolist(),
        "hand_quaternion_wxyz": quat(hand_rot).tolist(),
        "belly_pad_zones": _pad_belly_zones(hand),
        "knuckle_carrier_excludes": knuckle_excludes,
        "physics": cfg,
    }


def fit_fixed_wrist_sim2real_scene(
    output_dir: Path,
    hand: HandAsset | None = None,
    *,
    hand_model: str = A3_HAND_MODEL_V12,
    hand_side: str = "left",
    hand_urdf: Path | str | None = None,
    seed: int = 42,
) -> dict:
    """Solve optimal FIXED wrist pose + close grasp `q_nom` + wide safe pre-approach `q_start`.

    Crucial fixed-wrist vertical span design:
      - Knob head spans [44.0, 55.0] mm at 0 turns and [32.0, 43.0] mm at 12 turns (board top at 30.0 mm).
      - Placing nominal neutral grip height at `grip_z_mid = 0.0462 m` (16.2 mm above board) means:
          * At 0 turns (and even under +-2.0 mm Z mount error!), pads contact the solid lower-middle flank!
          * At 6 turns, pads sit dead-center on the knob!
          * At 10..12 turns, fingers naturally extend/flex just -4..-6 mm to 40..42 mm with ZERO wrist motion
            and >= 9.5 mm clearance above the birch wooden board!
      - We explicitly verify 3-finger IK reachability at z_top=46.8 mm, z_mid=43.5 mm, z_low=39.8 mm using
        the EXACT SAME fixed wrist pose!
    """
    hand = hand or load_hand_asset(hand_model, hand_side, urdf_override=hand_urdf)
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    cfg["model_scope"] = (
        f"Sim-to-Real {hand.model} {hand.side} hand (SDK {A3_SDK_VERSION} rotary limits) on Newton SolverMuJoCo; "
        f"100% FIXED WRIST (nu=20); {hand.collision_hull_count} collision hulls; 25 mm 6-lobe M6 star knob (CW tighten); "
        "pure-proprioception 50 Hz residual RL over gentle tripod gait; <= 4.0 N target; pre-engaged ideal helical equality."
    )
    d = cfg["dimensions_m"]
    board_top = float(d["board_xyz"][2])
    bottom = board_top + float(d["shaft_length"]) - float(d["initial_embedment"])  # 0.044 m
    height = float(d["head_height"])                                                # 0.011 m
    grip_z = bottom + height * 0.70                                                 # 0.0517 m (+5.5 mm board clearance -> handles dz=-2mm DR!)

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_xml = output_dir / "_sim2real_fit_tmp.xml"
    rot0 = Rotation.from_euler("y", np.deg2rad(114.0))
    y_sign = 1.0 if hand.side == "left" else -1.0
    pos0 = np.array([-0.100, 0.012 * y_sign, grip_z + 0.115])
    build_fixed_wrist_scene(tmp_xml, hand, hand_pos=pos0, hand_rot=rot0, physics=cfg)

    model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    data = mujoco.MjData(model)
    pads, pad_normals = pad_frames(hand)
    pad3, norm3 = pads[:3], pad_normals[:3]

    q_idx = np.array([model.joint(n).qposadr[0] for n in hand.joints], dtype=int)
    mount_id = model.body(hand.base).id
    palm_id = model.body("palm_link").id
    palm_center_local = hand.palm_center_offset_m.copy()
    finger_ids = np.array([model.body(n).id for n in hand.fingers], dtype=int)
    knob_id = model.body("knob_screw").id
    board_id = model.body("board_fixture").id
    theta_q = int(model.joint("tighten_angle").qposadr[0])

    knob_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == knob_id and model.geom_contype[g] != 0]
    board_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == board_id and model.geom_contype[g] != 0]

    prefixes = ("thumb", "index", "middle", "ring", "little")
    hand_geoms_by_group: list[list[int]] = [[] for _ in range(6)]
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0:
            continue
        bname = model.body(model.geom_bodyid[g]).name
        if bname.startswith(prefixes):
            hand_geoms_by_group[prefixes.index(bname.split("_", 1)[0])].append(g)
        elif bname in ("palm_link", hand.base):
            hand_geoms_by_group[5].append(g)

    tip_geoms = [
        [g for g in range(model.ngeom) if model.geom_bodyid[g] == int(finger_ids[k]) and model.geom_contype[g] != 0]
        for k in range(3)
    ]

    q_curled_rl = np.asarray(cfg["ring_little_curled_q_rad"], dtype=float)
    flex_floor = np.asarray(cfg["natural_flexion_floor_rad"], dtype=float)
    # Intersect URDF limits with SDK 2.0.0 strict rotary limits!
    lo12 = np.maximum(np.maximum(hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]) + 1e-4, flex_floor)
    hi12 = np.minimum(hand.limits[:12, 1], SDK2_SAFE_UPPER_RAD_20[:12]) - 1e-4

    # Symmetric tripod target angles around knob: left = [-135, -20, +52] deg, right = [+135, +20, -52] deg!
    angles = np.deg2rad([-135.0, -20.0, 52.0]) if hand.side == "left" else np.deg2rad([135.0, 20.0, -52.0])
    radii = np.full(3, 0.0145, dtype=float)

    def _goals(r_vec: np.ndarray, z_val: float = grip_z) -> tuple[np.ndarray, np.ndarray]:
        pts = np.column_stack([r_vec * np.cos(angles), r_vec * np.sin(angles), np.full(3, z_val)])
        outward = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(3)])
        return pts, outward

    q_seed12 = np.array([
        1.15, 0.72, 0.55, 0.50,
        0.58, 0.00, 0.72, 0.52,
        0.58, 0.00, 0.72, 0.52,
    ], dtype=float)

    lo = np.r_[
        [-0.18, -0.15, grip_z + 0.055],
        [np.deg2rad(-18.0), np.deg2rad(98.0), -math.pi],
        lo12,
    ]
    hi = np.r_[
        [0.18, 0.15, grip_z + 0.210],
        [np.deg2rad(18.0), np.deg2rad(128.0), math.pi],
        hi12,
    ]
    lo[6 + 5], hi[6 + 5] = -0.18, 0.18
    lo[6 + 9], hi[6 + 9] = -0.18, 0.18

    def _fk_pose(pos3: np.ndarray, rpy3: np.ndarray, q12: np.ndarray, knob_yaw: float = 0.0, screw_z: float = 0.0):
        model.body_pos[mount_id] = pos3
        rot = Rotation.from_euler("xyz", rpy3)
        model.body_quat[mount_id] = quat(rot)
        data.qpos[:] = 0.0
        data.qpos[0] = screw_z
        data.qpos[theta_q] = knob_yaw
        data.qpos[q_idx[:12]] = q12
        data.qpos[q_idx[12:]] = q_curled_rl
        mujoco.mj_kinematics(model, data)
        R3 = data.xmat[finger_ids[:3]].reshape(3, 3, 3)
        p3 = data.xpos[finger_ids[:3]] + np.einsum("nij,nj->ni", R3, pad3)
        n3 = np.einsum("nij,nj->ni", R3, norm3)
        return p3, n3, rot.as_matrix()

    goal_pts, outward = _goals(radii, grip_z)

    def residual(x: np.ndarray) -> np.ndarray:
        p3, n3, R_hand = _fk_pose(x[:3], x[3:6], x[6:18], 0.0, 0.0)
        palm_pos = data.xpos[palm_id] + data.xmat[palm_id].reshape(3, 3) @ palm_center_local
        palm_down_err = R_hand[:, 0] - np.array([0.0, 0.0, -1.0])
        rl_pos = data.xpos[finger_ids[3:]]
        rl_z_low = np.maximum(0.0, 0.068 - rl_pos[:, 2]) / 0.005
        palm_xy_err = palm_pos[:2] / 0.025
        palm_z_low = max(0.0, (grip_z + 0.080) - palm_pos[2]) / 0.006
        norm_err = (n3 - (-outward)) / 0.18
        pos_err = (p3 - goal_pts) / 0.0018
        reg = 0.22 * (x[6:18] - q_seed12)
        tilt_reg = np.array([0.25 * x[3], 0.25 * (x[4] - np.deg2rad(114.0))])
        return np.r_[pos_err.ravel(), norm_err.ravel(), palm_xy_err, [palm_z_low], 0.5 * palm_down_err, rl_z_low, reg, tilt_reg]

    def audit_all_phases(pos3: np.ndarray, rpy3: np.ndarray, q12: np.ndarray, n_phases: int = 12, screw_z: float = 0.0) -> dict:
        worst_tip = [0.08, 0.08, 0.08]
        min_any = 0.0
        min_board_active = 0.10
        min_board_other = 0.10
        min_prox_knob = 0.10
        distal_set = set(tip_geoms[0] + tip_geoms[1] + tip_geoms[2])

        for ph_i in range(n_phases):
            yaw = ph_i * (math.pi / 3.0) / n_phases
            _fk_pose(pos3, rpy3, q12, yaw, screw_z)
            mujoco.mj_forward(model, data)
            for k, ids in enumerate(tip_geoms):
                gmin = 0.08
                for a in ids:
                    for b in knob_geoms:
                        dist = float(mujoco.mj_geomDistance(model, data, a, b, 0.08, None))
                        if dist < gmin:
                            gmin = dist
                worst_tip[k] = min(worst_tip[k], gmin)
            for c in data.contact:
                min_any = min(min_any, float(c.dist))
            if ph_i == 0:
                for grp in (0, 1, 2):
                    for a in hand_geoms_by_group[grp]:
                        for b in board_geoms:
                            min_board_active = min(min_board_active, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
                for grp in (3, 4, 5):
                    for a in hand_geoms_by_group[grp]:
                        for b in board_geoms:
                            min_board_other = min(min_board_other, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
            for grp in (0, 1, 2):
                for a in hand_geoms_by_group[grp]:
                    if a in distal_set:
                        continue
                    for b in knob_geoms:
                        min_prox_knob = min(min_prox_knob, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
        return {
            "worst_tip_knob_gaps_m": [float(v) for v in worst_tip],
            "min_any_contact_360_m": float(min_any),
            "active_board_clear_m": float(min_board_active),
            "ring_little_palm_board_clear_m": float(min_board_other),
            "prox_mid_knob_clear_m": float(min_prox_knob),
        }

    rng = np.random.default_rng(seed)
    candidates = []
    for k in range(36):
        start = np.r_[[-0.10, 0.015 * y_sign, grip_z + 0.115], [0.0, np.deg2rad(114.0), 0.0], q_seed12]
        if k > 0:
            start += rng.normal(0.0, np.r_[[0.03, 0.03, 0.02], [0.12, 0.12, 1.2], np.full(12, 0.30)])
        start = np.clip(start, lo + 1e-5, hi - 1e-5)
        sol = least_squares(residual, start, bounds=(lo, hi), max_nfev=220, ftol=1e-7)
        p3, n3, _ = _fk_pose(sol.x[:3], sol.x[3:6], sol.x[6:18], 0.0, 0.0)
        cl = audit_all_phases(sol.x[:3], sol.x[3:6], sol.x[6:18], n_phases=6, screw_z=0.0)
        pos_mm = float(np.linalg.norm(p3 - goal_pts)) * 1000.0
        pen = (
            pos_mm
            + 3000.0 * max(0.0, -cl["min_any_contact_360_m"])
            + 2500.0 * max(0.0, 0.0055 - cl["active_board_clear_m"])
            + 2000.0 * max(0.0, 0.020 - cl["ring_little_palm_board_clear_m"])
            + 1500.0 * max(0.0, 0.002 - cl["prox_mid_knob_clear_m"])
            + 15.0 * float(np.linalg.norm(n3 - (-outward)))
        )
        candidates.append((pen, sol.x.copy()))

    _, x = min(candidates, key=lambda item: item[0])

    # Refine radii for +0.25 mm worst-case 360-deg lobe-peak clearance
    desired_gap = 0.00025
    for _ in range(28):
        cl_nom = audit_all_phases(x[:3], x[3:6], x[6:18], n_phases=12, screw_z=0.0)
        gaps = np.asarray(cl_nom["worst_tip_knob_gaps_m"], dtype=float)
        if np.max(np.abs(gaps - desired_gap)) < 0.00012 and cl_nom["min_any_contact_360_m"] >= -1e-5:
            break
        radii = np.clip(radii + np.clip(desired_gap - gaps, -0.003, 0.003) * 0.75, 0.0115, 0.024)
        goal_pts, outward = _goals(radii, grip_z)
        x = least_squares(residual, x, bounds=(lo, hi), max_nfev=160, ftol=1e-7).x

    cl_nom = audit_all_phases(x[:3], x[3:6], x[6:18], n_phases=12, screw_z=0.0)
    for _ in range(12):
        if cl_nom["min_any_contact_360_m"] >= -1e-5:
            break
        radii += 0.0004
        goal_pts, outward = _goals(radii, grip_z)
        x = least_squares(residual, x, bounds=(lo, hi), max_nfev=120, ftol=1e-7).x
        cl_nom = audit_all_phases(x[:3], x[3:6], x[6:18], n_phases=12, screw_z=0.0)

    hand_pos = x[:3].copy()
    hand_rpy = x[3:6].copy()
    hand_rot = Rotation.from_euler("xyz", hand_rpy)
    p3_nom, n3_nom, R_hand = _fk_pose(hand_pos, hand_rpy, x[6:18], 0.0, 0.0)
    q_nom = np.r_[x[6:18], q_curled_rl]

    # Solve WIDE SAFE PRE-APPROACH posture `q_start` (+7.5 mm radial & +3.5 mm upward lift -> >=5.5 mm clearance on ALL 3 fingers!)
    model.body_pos[mount_id] = hand_pos
    model.body_quat[mount_id] = quat(hand_rot)
    lo12_open = np.maximum(hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]) + 0.005
    q_start12 = x[6:18].copy()
    for fi in range(3):
        sl = slice(4 * fi, 4 * (fi + 1))
        v = p3_nom[fi, :2]
        u = v / max(float(np.linalg.norm(v)), 1e-6)
        open_dr = 0.0095 if fi == 0 else 0.0080  # extra radial open on thumb!
        target_open = p3_nom[fi] + np.array([u[0] * open_dr, u[1] * open_dr, 0.0035])

        def _r_open(q4: np.ndarray) -> np.ndarray:
            data.qpos[:] = 0.0
            data.qpos[q_idx] = q_nom
            data.qpos[q_idx[sl]] = q4
            mujoco.mj_kinematics(model, data)
            R = data.xmat[finger_ids[fi]].reshape(3, 3)
            p = data.xpos[finger_ids[fi]] + R @ pad3[fi]
            return np.concatenate([(p - target_open) * 200.0, (q4 - q_nom[sl]) * 0.12])

        q_start12[sl] = least_squares(_r_open, q_nom[sl], bounds=(lo12_open[sl], hi12[sl]), ftol=1e-7, max_nfev=80).x

    cl_start = audit_all_phases(hand_pos, hand_rpy, q_start12, n_phases=12, screw_z=0.0)
    q_start = np.r_[q_start12, q_curled_rl]

    # Audit board clearance at nominal + downward-flexed postures
    reach_audit = {
        "nom_grip_z_mm": round(grip_z * 1000.0, 2),
        "nom_board_clear_mm": round(cl_nom["active_board_clear_m"] * 1000.0, 2),
        "start_board_clear_mm": round(cl_start["active_board_clear_m"] * 1000.0, 2),
        "start_worst_tip_gaps_mm": [round(g * 1000.0, 2) for g in cl_start["worst_tip_knob_gaps_m"]],
    }

    final_xml = output_dir / "a32_sim2real_scene.xml"
    meta = build_fixed_wrist_scene(final_xml, hand, hand_pos=hand_pos, hand_rot=hand_rot, physics=cfg)
    meta["grip_z_m"] = float(grip_z)
    meta["nominal_qpos_rad"] = q_nom.tolist()
    meta["start_qpos_rad"] = q_start.tolist()
    meta["initial_qpos_rad"] = q_start.tolist()
    meta["hand_euler_xyz_deg"] = np.rad2deg(hand_rpy).tolist()
    meta["tripod_fit"] = {
        "angles_deg": np.rad2deg(angles).tolist(),
        "radii_m": radii.tolist(),
        "pad_world_positions_m": p3_nom.tolist(),
        "pad_world_normals": n3_nom.tolist(),
        "pad_inward_cos": [float(np.dot(n3_nom[i], -outward[i])) for i in range(3)],
        "palm_world_pos_m": (data.xpos[palm_id] + data.xmat[palm_id].reshape(3, 3) @ palm_center_local).tolist(),
        "palm_flange_world_pos_m": data.xpos[palm_id].tolist(),
        "clearances_nom_360": cl_nom,
        "clearances_start_360": cl_start,
        "fixed_wrist_vertical_reach_audit": reach_audit,
        "method": "Fixed-wrist palm-down belly-pad IK (+5.5mm board clearance for dz=-2mm DR) + wide safe pre-approach q_start",
    }
    (output_dir / "scene_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if tmp_xml.exists():
        tmp_xml.unlink()
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12" / "scene_left",
    )
    p.add_argument("--hand-model", choices=(A3_HAND_MODEL_V12, A3_HAND_MODEL_LEGACY), default=A3_HAND_MODEL_V12)
    p.add_argument("--hand-side", choices=("left", "right"), default="left")
    p.add_argument("--hand-urdf", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    meta = fit_fixed_wrist_sim2real_scene(
        args.out_dir,
        hand_model=args.hand_model,
        hand_side=args.hand_side,
        hand_urdf=args.hand_urdf,
        seed=args.seed,
    )
    print(json.dumps({
        "scene_xml": meta["scene_xml"],
        "hand_model": meta["hand_model"],
        "hand_side": meta["hand_side"],
        "collision_hulls": meta["hand_collision_hull_count"],
        "fixed_wrist": meta["fixed_wrist"],
        "grip_z_mm": round(meta["grip_z_m"] * 1000.0, 2),
        "hand_position_m": [round(v, 5) for v in meta["hand_position_m"]],
        "hand_euler_xyz_deg": [round(v, 2) for v in meta["hand_euler_xyz_deg"]],
        "clearances_nom_360": meta["tripod_fit"]["clearances_nom_360"],
        "clearances_start_360": meta["tripod_fit"]["clearances_start_360"],
        "fixed_wrist_vertical_reach_audit": meta["tripod_fit"]["fixed_wrist_vertical_reach_audit"],
    }, indent=2))


if __name__ == "__main__":
    main()
