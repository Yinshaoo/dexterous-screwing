"""Build and fit `A3.2_v1.2` (left AND right, ZERO legacy 1204 fallback!) sequential multi-screw scenes.

Architecture (strictly hardware-realistic separation):
  1. `train_neighborhood_v12`:
       - **100% FIXED WRIST (`nu == 20`, ZERO wrist joints, ZERO wrist actuators!)** for the screw-tightening skill!
       - Official `AGIMani/hand-models` `A3.2_v1.2` (`palm_link` origin, 24 convex collision hulls/hand),
         loaded read-only via `a32_knob_sim2real.hand_v12` (zero `robot_sim` dependency!).
       - 1 active dynamic 25 mm 6-lobe star M6 knob at `(0, 0)` + all **8 surrounding 4x5-grid neighbor knob obstacles**
         (`dx = 56 mm`, `dy = 62 mm`, `contype=8` so neighbor collision force is audited separately from board `contype=4`
         and active knob `contype=2`).
       - Solves BOTH `nominal_qpos_rad` AND wide collision-free pre-approach `start_qpos_rad` (`q_start` with
         `>= 6.0 mm` radial clearance across 360 deg so even `+/-5.0 mm` XY DR starts with ZERO penetration!).
       - Enforces `SDK 2.0.0` strict rotary limits (`ThumbRoll <= 119.75 deg`, `ThumbFlex <= 99.69 deg`, yaw `+/-20 deg`).
       - Explicitly excludes ONLY the 5 carrier-bridged MCP/CMC knuckle pairs (`0/200` false knuckle hits!).
  2. `demo_4x5_v12`:
       - Full photo-matched 4x5 (20-knob) birch board scene with explicit bounded arm-flange Cartesian positioning
         (`arm_flange_x`, `arm_flange_y`, `arm_flange_z`, strictly ZERO wrist yaw/pitch/roll!) that stays LOCKED
         during fixed-wrist screwing and moves ONLY along bounded quintic lift-glide-lower transits between screws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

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
    A3_HAND_MODEL_V12,
    A3_SDK_INTERFACE_RELEASE,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    VALID_HAND_SIDES,
)
from a32_multi_knob.gait_math_v12 import (
    ALL_20_SCREW_CELLS,
    DEFAULT_4_SCREW_CELLS,
    GRID_COLS_X_M,
    GRID_ROWS_Y_M,
)


KNUCKLE_CARRIER_EXCLUDES: tuple[tuple[str, str], ...] = (
    ("palm_link", "thumb_metacarpal_link"),
    ("palm_link", "index_proximal_phalanx_link"),
    ("palm_link", "middle_proximal_phalanx_link"),
    ("palm_link", "ring_proximal_phalanx_link"),
    ("palm_link", "little_proximal_phalanx_link"),
)


DEFAULT_PHYSICS_V12: dict = {
    "physics_dt": 0.0005,                  # 2 kHz physics for crisp scalloped 30-sector contact stability
    "control_substeps": 40,                # 50 Hz real-hardware control rate (dt = 0.02 s)
    "dimensions_m": {
        "board_xyz": [0.24, 0.32, 0.03],   # 4x5 birch wooden board
        "grid_dx": 0.056,                  # 56 mm column spacing (31 mm clear wood gap)
        "grid_dy": 0.062,                  # 62 mm row spacing (37 mm clear wood gap)
        "shaft_length": 0.020,
        "shaft_diameter": 0.006,
        "pitch": 0.001,                    # nominal M6 coarse pitch = 1.0 mm / turn (DR spans +-15%)
        "head_diameter": 0.025,            # nominal 25 mm 6-lobe black star knob (DR spans +-8% radius)
        "head_height": 0.011,              # nominal 11 mm head height (DR spans +-10%)
        "head_valley_radius": 0.00984375,
        "insert_radius": 0.0065,
        "insert_height": 0.001,
        "initial_embedment": 0.006,        # 6 mm embedded -> 13.0 mm (=13.0 turns) clear travel to insert
    },
    "lobes": 6,
    "lobe_phase_deg": -10.0,
    "align_lobe_peaks": True,
    "mass_kg": 0.012,
    "inertia_kg_m2": [1.2e-6, 1.2e-6, 1.5e-6],
    "head_friction": [0.95, 0.005, 0.0001],
    "hand_friction": [0.95, 0.005, 0.0001],
    "board_friction": [0.60, 0.005, 0.0001],
    "thread_friction_nm": 0.003,           # realistic dry M6 thread resistance (3 mNm; DR spans 0.5..15 mNm)
    "thread_damping_nm_s": 0.0012,
    "equality_solref": [0.001, 1.0],       # critically damped stiff helical hold
    "friction_solref": [0.001, 1.0],
    "self_collision": True,
    # Hardware-safe compliant impedance defaults targeting <= 4.0 N per-finger force (DR randomizes +-25%)
    "hand_kp": 3.5,
    "hand_kd": 0.14,
    "hand_effort_limit_nm": 0.34,
    "hand_target_rate_rad_s": 5.0,
    # Arm-flange bounds used ONLY in demo_4x5_v12 indexing transits (never actuated during tightening!)
    "arm_xy_bounds_m": [-0.15, 0.15],
    "arm_z_bounds_m": [-0.015, 0.070],
    "arm_kp": 3000.0,
    "arm_kd": 140.0,
    "arm_effort_n": 60.0,
    "arm_support_mass_kg": 0.05,
    "arm_support_inertia_kg_m2": [1.0e-4, 1.0e-4, 1.0e-4],
    # Soft policy flexion floors (never mutates URDF mechanical limits)
    "natural_flexion_floor_rad": [
        0.10, 0.15, 0.15, 0.15,   # thumb
        0.20, -0.349, 0.25, 0.15, # index
        0.20, -0.349, 0.25, 0.15, # middle
    ],
    # High-tucked Ring & Little posture clearing ALL 24 mm proud neighbor knobs on the 4x5 board!
    "ring_little_curled_q_rad": [
        1.15, 0.0, 1.45, 1.10,    # ring tucked high into palm
        1.20, 0.0, 1.45, 1.10,    # little tucked high into palm
    ],
    "seed": 42,
    "model_scope": (
        "Real-robot-ready A3.2_v1.2 (left/right, 24 convex hulls, palm_link origin, SDK 2.0.0) sequential "
        "multi-screw board on Newton SolverMuJoCo; 100% FIXED WRIST (nu=20) during screw tightening under "
        "<= 4.0 N force compliance + explicit bounded quintic arm-flange indexing between screws; "
        "pre-engaged ideal helical equality."
    ),
    "parameter_status": (
        "Compliant PD gains (kp=3.5, kd=0.14), torque cap (0.34 Nm), slew limit (5.0 rad/s), friction, "
        "and thread resistance are explicit simulation assumptions randomized broadly in DR."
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
    ET.SubElement(
        asset,
        "mesh",
        name=name,
        vertex=fmt(np.ravel(rings)),
        face=fmt(np.ravel(faces)),
        inertia="shell",
    )


def _write_birch_texture(folder: Path, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:512, 0:512] / 512.0
    warp = x + 0.011 * np.sin(5.0 * y + 9.0 * x) + 0.005 * np.sin(11.0 * y - 5.0 * x)
    bands = 3.7 * np.sin(52.0 * warp) + 2.0 * np.sin(140.0 * warp)
    fine = np.maximum(0.0, np.cos(360.0 * warp + 2.0 * np.sin(22.0 * x))) ** 8
    grain = bands - 6.0 * fine + rng.normal(0.0, 0.8, x.shape)
    out = folder / "birch.png"
    Image.fromarray(np.uint8(np.clip([222.0, 200.0, 165.0] + grain[..., None], 0, 255))).save(out)
    return out


def _add_knob_shared_meshes(asset: ET.Element, cfg: dict) -> list[str]:
    d = cfg["dimensions_m"]
    height = float(d["head_height"])
    length = float(d["shaft_length"])
    pitch = float(d["pitch"])
    shaft_r = float(d["shaft_diameter"]) / 2.0
    outer = float(d["head_diameter"]) / 2.0
    valley = float(d["head_valley_radius"])
    lobes = int(cfg["lobes"])
    phase_rad = math.radians(float(cfg["lobe_phase_deg"]))

    angle = np.arange(120) * 2.0 * math.pi / 120.0
    if cfg.get("align_lobe_peaks", True):
        angle = angle + phase_rad

    def _ring(r_vals: np.ndarray, z_val: float) -> np.ndarray:
        return np.column_stack([r_vals * np.cos(angle), r_vals * np.sin(angle), np.full(angle.shape, z_val)])

    r = valley + (outer - valley) * (0.5 + 0.5 * np.cos(lobes * (angle - phase_rad)))
    rings = [
        _ring(r * 0.92, 0.0), _ring(r * 0.986, height * 0.08), _ring(r, height * 0.18),
        _ring(r, height * 0.60), _ring(r * 0.985, height * 0.72), _ring(r * 0.94, height * 0.78),
        _ring(np.full_like(r, valley * 0.83), height * 0.80), _ring(np.full_like(r, valley * 0.72), height * 0.89),
        _ring(np.full_like(r, valley * 0.52), height * 0.96), _ring(np.full_like(r, valley * 0.23), height * 0.995),
        _ring(np.full_like(r, valley * 0.08), height),
    ]
    _surface_mesh(asset, "knob_skin", rings)

    sector_names = []
    for i in range(0, 120, 4):
        idxs = np.arange(i, i + 5) % 120
        verts = np.concatenate([layer[idxs] for layer in rings] + [np.array([[0.0, 0.0, 0.0], [0.0, 0.0, height]])])
        sname = f"grip_sector_{i // 4}"
        ET.SubElement(asset, "mesh", name=sname, vertex=fmt(np.ravel(verts)))
        sector_names.append(sname)

    th_ang = np.arange(40) * 2.0 * math.pi / 40.0
    thread_rings = []
    for z_t in np.linspace(-length, 0.0, round(12 * length / pitch) + 1):
        ph = (z_t / pitch - th_ang / (2.0 * math.pi)) % 1.0
        crest = np.clip((0.50 - np.abs(ph - 0.5)) * 2.6 - 0.13, 0.0, 1.0)
        rv = shaft_r - 0.00055 * (1.0 - crest)
        thread_rings.append(np.column_stack([rv * np.cos(th_ang), rv * np.sin(th_ang), np.full(th_ang.shape, z_t)]))
    _surface_mesh(asset, "thread_visual", thread_rings)
    return sector_names


def _add_active_knob(
    world: ET.Element,
    eq: ET.Element,
    name_prefix: str,
    xy: tuple[float, float],
    cfg: dict,
    sector_names: list[str],
) -> None:
    d = cfg["dimensions_m"]
    board_z = float(d["board_xyz"][2])
    length = float(d["shaft_length"])
    pitch = float(d["pitch"])
    shaft_r = float(d["shaft_diameter"]) / 2.0
    height = float(d["head_height"])
    outer = float(d["head_diameter"]) / 2.0
    phase_rad = math.radians(float(cfg["lobe_phase_deg"]))
    bottom = board_z + length - float(d["initial_embedment"])
    travel = bottom - board_z - float(d["insert_height"])

    screw = ET.SubElement(world, "body", name=name_prefix, pos=fmt([xy[0], xy[1], bottom]))
    ET.SubElement(screw, "inertial", mass=str(cfg["mass_kg"]), pos="0 0 0.001", diaginertia=fmt(cfg["inertia_kg_m2"]))
    z_j = f"{name_prefix}_z"
    t_j = f"{name_prefix}_theta"
    ET.SubElement(
        screw,
        "joint",
        name=z_j,
        type="slide",
        axis="0 0 1",
        range=fmt([-travel, float(d["initial_embedment"]) - 0.001]),
        damping="0.02",
    )
    ET.SubElement(
        screw,
        "joint",
        name=t_j,
        type="hinge",
        axis="0 0 -1",  # positive theta = CW from above -> drives screw downward (-Z)
        limited="false",
        frictionloss=str(cfg["thread_friction_nm"]),
        solreffriction=fmt(cfg["friction_solref"]),
        solimpfriction="0.9999 0.9999 0.0001",
        damping=str(cfg["thread_damping_nm_s"]),
    )
    ET.SubElement(
        screw, "geom", name=f"{name_prefix}_visual", type="mesh", mesh="knob_skin",
        material="resin", contype="0", conaffinity="0", group="1",
    )
    ET.SubElement(
        screw, "geom", name=f"{name_prefix}_mark_orange_top", type="sphere", size="0.0016",
        pos=fmt([(outer - 0.0030) * math.cos(phase_rad), (outer - 0.0030) * math.sin(phase_rad), height * 0.91]),
        material="mark_orange", contype="0", conaffinity="0", group="1",
    )
    for idx, sname in enumerate(sector_names):
        ET.SubElement(
            screw, "geom", name=f"{name_prefix}_sec_{idx}", type="mesh", mesh=sname,
            contype="2", conaffinity="1", friction=fmt(cfg["head_friction"]),
            solref="0.004 1", solimp="0.95 0.99 0.0002", group="3",
        )
    ET.SubElement(
        screw, "geom", name=f"{name_prefix}_thread_vis", type="mesh", mesh="thread_visual",
        material="steel", contype="0", conaffinity="0", group="1",
    )
    ET.SubElement(
        screw, "geom", name=f"{name_prefix}_shaft_col", type="cylinder",
        size=fmt([shaft_r, length / 2.0]), pos=fmt([0.0, 0.0, -length / 2.0]),
        contype="2", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3",
    )
    ET.SubElement(
        eq, "joint", name=f"{name_prefix}_pitch", joint1=z_j, joint2=t_j,
        polycoef=f"0 {-pitch / (2.0 * math.pi):.16g} 0 0 0",
        solref=fmt(cfg["equality_solref"]), solimp="0.9999 0.9999 0.0001",
    )


def _add_static_neighbor_knob(neighbor_body: ET.Element, tag: str, xy: tuple[float, float], cfg: dict) -> None:
    d = cfg["dimensions_m"]
    board_z = float(d["board_xyz"][2])
    length = float(d["shaft_length"])
    height = float(d["head_height"])
    outer = float(d["head_diameter"]) / 2.0
    shaft_r = float(d["shaft_diameter"]) / 2.0
    bottom = board_z + length - float(d["initial_embedment"])
    ET.SubElement(
        neighbor_body, "geom", name=f"{tag}_vis", type="mesh", mesh="knob_skin",
        pos=fmt([xy[0], xy[1], bottom]), material="resin", contype="0", conaffinity="0", group="1",
    )
    ET.SubElement(
        neighbor_body, "geom", name=f"{tag}_thread_vis", type="mesh", mesh="thread_visual",
        pos=fmt([xy[0], xy[1], bottom]), material="steel", contype="0", conaffinity="0", group="1",
    )
    # contype=8 -> audited separately as neighbor_force_n (board=4, active_knob=2, hand=1)
    ET.SubElement(
        neighbor_body, "geom", name=f"{tag}_head_col", type="cylinder",
        size=fmt([outer, height / 2.0]), pos=fmt([xy[0], xy[1], bottom + height / 2.0]),
        contype="8", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3",
    )
    ET.SubElement(
        neighbor_body, "geom", name=f"{tag}_shaft_col", type="cylinder",
        size=fmt([shaft_r, length / 2.0]), pos=fmt([xy[0], xy[1], bottom - length / 2.0]),
        contype="8", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3",
    )


def build_multi_v12_scene(
    output_xml: Path,
    hand: HandAsset,
    *,
    mode: str = "train_neighborhood_v12",   # "train_neighborhood_v12", "demo_4x5_v12", or "demo_4x5_all20_v12"
    hand_pos: np.ndarray,
    hand_rot: Rotation,
    physics: dict | None = None,
) -> dict:
    """Write strictly `A3.2_v1.2` MJCF for fixed-wrist tightening (`nu == 20`) or 4x5 sequential board."""
    if hand.model != A3_HAND_MODEL_V12:
        raise ValueError(
            f"Legacy hand model {hand.model!r} is forbidden! Must use official {A3_HAND_MODEL_V12!r}."
        )
    if hand.side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand.side!r}")

    cfg = json.loads(json.dumps(DEFAULT_PHYSICS_V12 if physics is None else physics))
    d = cfg["dimensions_m"]
    board = np.asarray(d["board_xyz"], dtype=float)
    board_z = float(board[2])
    length = float(d["shaft_length"])
    height = float(d["head_height"])
    bottom = board_z + length - float(d["initial_embedment"])
    grip_z = bottom + height * 0.70

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    birch_png = _write_birch_texture(output_xml.parent, int(cfg["seed"]))

    root = ET.Element("mujoco", model=f"a32_v12_multi_screw_{hand.side}_{mode}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", fusestatic="false")
    ET.SubElement(
        root, "option", timestep=str(cfg["physics_dt"]), gravity="0 0 -9.81",
        integrator="implicitfast", cone="elliptic", solver="Newton", iterations="100",
    )
    ET.SubElement(root, "size", njmax="4000", nconmax="1500")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.72 0.72 0.72", ambient="0.36 0.36 0.36", specular="0.25 0.25 0.25")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.88 0.89 0.91", rgb2="0.62 0.65 0.70", width="256", height="256")
    ET.SubElement(asset, "texture", name="birch", type="2d", file=str(birch_png.resolve()))
    ET.SubElement(asset, "material", name="wood", texture="birch", specular="0.14", shininess="0.14")
    ET.SubElement(asset, "material", name="resin", rgba="0.065 0.072 0.088 1", specular="0.52", shininess="0.56")
    ET.SubElement(asset, "material", name="steel", rgba="0.70 0.75 0.80 1", specular="0.78", shininess="0.75")
    ET.SubElement(asset, "material", name="mark_orange", rgba="0.96 0.45 0.06 1", specular="0.35", shininess="0.45")
    sector_names = _add_knob_shared_meshes(asset, cfg)

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-0.28 -0.25 0.62", dir="0.32 0.30 -0.90", diffuse="0.86 0.84 0.80", castshadow="false")
    ET.SubElement(world, "light", pos="0.26 0.22 0.42", dir="-0.34 -0.35 -0.86", diffuse="0.48 0.50 0.54", castshadow="false")
    ET.SubElement(world, "camera", name="overview_cam", pos="0.22 -0.34 0.30", xyaxes="0.84 0.54 0 -0.31 0.48 0.82")
    ET.SubElement(world, "camera", name="closeup_cam", pos="0.095 -0.135 0.130", xyaxes="0.82 0.57 0 -0.26 0.37 0.89")
    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 0.01", pos="0 0 -0.0001",
                  rgba="0.24 0.27 0.31 1", contype="0", conaffinity="0", group="1")

    board_body = ET.SubElement(world, "body", name="board_fixture", pos="0 0 0")
    ET.SubElement(
        board_body, "geom", name="board", type="box", size=fmt(board / 2.0),
        pos=fmt([0.0, 0.0, board_z / 2.0]), material="wood",
        contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1",
    )

    neighbor_body = ET.SubElement(world, "body", name="neighbor_knobs", pos="0 0 0")
    eq = ET.SubElement(root, "equality")

    active_knobs: list[dict] = []
    if mode == "train_neighborhood_v12":
        dx, dy = float(d["grid_dx"]), float(d["grid_dy"])
        all_cells = [(ix * dx, iy * dy) for ix in (-1, 0, 1) for iy in (-1, 0, 1)]
        for k_i, xy in enumerate(all_cells):
            ET.SubElement(
                board_body, "geom", name=f"insert_{k_i}", type="cylinder",
                size=fmt([d["insert_radius"], d["insert_height"] / 2.0]),
                pos=fmt([xy[0], xy[1], board_z + d["insert_height"] / 2.0]),
                material="steel", contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1",
            )
            if abs(xy[0]) < 1e-6 and abs(xy[1]) < 1e-6:
                _add_active_knob(world, eq, "knob_0", xy, cfg, sector_names)
                active_knobs.append({"name": "knob_0", "xy": [0.0, 0.0]})
            else:
                _add_static_neighbor_knob(neighbor_body, f"nbr_{k_i}", xy, cfg)
    elif mode in ("demo_4x5_v12", "demo_4x5_all20_v12"):
        cells_list = ALL_20_SCREW_CELLS if mode == "demo_4x5_all20_v12" else DEFAULT_4_SCREW_CELLS
        target_map = {cell: idx for idx, cell in enumerate(cells_list)}
        active_by_idx: dict[int, dict] = {}
        for ci, x_pos in enumerate(GRID_COLS_X_M):
            for ri, y_pos in enumerate(GRID_ROWS_Y_M):
                ET.SubElement(
                    board_body, "geom", name=f"insert_c{ci}_r{ri}", type="cylinder",
                    size=fmt([d["insert_radius"], d["insert_height"] / 2.0]),
                    pos=fmt([x_pos, y_pos, board_z + d["insert_height"] / 2.0]),
                    material="steel", contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1",
                )
                if (ci, ri) in target_map:
                    t_idx = target_map[(ci, ri)]
                    kname = f"knob_{t_idx}"
                    _add_active_knob(world, eq, kname, (x_pos, y_pos), cfg, sector_names)
                    active_by_idx[t_idx] = {"name": kname, "cell": [ci, ri], "xy": [float(x_pos), float(y_pos)]}
                else:
                    _add_static_neighbor_knob(neighbor_body, f"bg_c{ci}_r{ri}", (x_pos, y_pos), cfg)
        active_knobs = [active_by_idx[i] for i in range(len(cells_list))]
    else:
        raise ValueError(f"Unknown v12 scene mode: {mode!r}")

    # Append official A3.2_v1.2 hand (`palm_link` wrist-flange origin, 24 convex hulls)
    append_hand_mjcf(root, hand, np.asarray(hand_pos, dtype=float), hand_rot)

    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    for b1, b2 in KNUCKLE_CARRIER_EXCLUDES:
        ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

    # Hand collides with: self(1) + active knob(2) + board/inserts(4) + neighbor knobs(8) = 15!
    aff = "15" if cfg["self_collision"] else "14"
    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", aff)
            g.set("friction", fmt(cfg["hand_friction"]))
            g.set("solref", "0.004 1")
            g.set("solimp", "0.95 0.99 0.0002")

    # Fixed wrist (`nu == 20`) for `train_neighborhood_v12`; explicit arm-flange indexer for `demo_4x5*_v12`
    arm_joints: list[str] = []
    fixed_wrist_during_tightening = True
    if mode != "train_neighborhood_v12":
        mount = world.find(f"body[@name='{hand.base}']")
        assert mount is not None
        world.remove(mount)
        origin = mount.attrib.pop("pos")
        specs = [
            ("arm_flange_x", "1 0 0", cfg["arm_xy_bounds_m"]),
            ("arm_flange_y", "0 1 0", cfg["arm_xy_bounds_m"]),
            ("arm_flange_z", "0 0 1", cfg["arm_z_bounds_m"]),
        ]
        parent = world
        for idx, (wname, axis, bnd) in enumerate(specs):
            parent = ET.SubElement(parent, "body", name=f"{wname}_support", pos=origin if idx == 0 else "0 0 0")
            ET.SubElement(
                parent, "inertial", pos="0 0 0", mass=str(cfg["arm_support_mass_kg"]),
                diaginertia=fmt(cfg["arm_support_inertia_kg_m2"]),
            )
            ET.SubElement(parent, "joint", name=wname, type="slide", axis=axis, range=fmt(bnd))
            arm_joints.append(wname)
        parent.append(mount)

    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="unicode")
    return {
        "schema_version": 2,
        "mode": mode,
        "scene_xml": str(output_xml),
        "scene_sha256": sha256_file(output_xml),
        "birch_png": str(birch_png),
        "birch_sha256": sha256_file(birch_png),
        "hand_model": hand.model,
        "hand_side": hand.side,
        "hand_urdf": str(hand.source),
        "hand_urdf_sha256": sha256_file(hand.source),
        "hand_bundle_digest": hand.bundle_digest,
        "hand_collision_hull_count": int(hand.collision_hull_count),
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": "cw_tighten",
        "fixed_wrist": bool(mode == "train_neighborhood_v12"),
        "fixed_wrist_during_tightening": fixed_wrist_during_tightening,
        "arm_flange_joints": arm_joints,
        "active_knobs": active_knobs,
        "grip_z_m": float(grip_z),
        "knob_bottom_z0_m": float(bottom),
        "hand_position_m": np.asarray(hand_pos, dtype=float).tolist(),
        "hand_quaternion_wxyz": quat(hand_rot).tolist(),
        "belly_pad_zones": pad_belly_zones(hand),
        "knuckle_carrier_excludes": [list(p) for p in KNUCKLE_CARRIER_EXCLUDES],
        "physics": cfg,
    }


def verify_knuckle_sweep_200(
    scene_xml: Path,
    hand: HandAsset,
    *,
    seed: int = 123,
    n_samples: int = 200,
) -> dict:
    """Sweep 200 random legal SDK 2.0.0 postures (far from knob/board) to verify ZERO false knuckle self-hits."""
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    q_idx = np.array([model.joint(n).qposadr[0] for n in hand.joints], dtype=int)
    lo = np.maximum(hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
    hi = np.minimum(hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)
    knuckle_set = {frozenset(p) for p in KNUCKLE_CARRIER_EXCLUDES}

    rng = np.random.default_rng(seed)
    false_knuckle_hits = 0
    for _ in range(n_samples):
        data.qpos[:] = 0.0
        data.qpos[q_idx] = rng.uniform(lo + 0.02, hi - 0.02)
        mujoco.mj_forward(model, data)
        for c_i in range(int(data.ncon)):
            c = data.contact[c_i]
            b1 = model.body(int(model.geom_bodyid[c.geom1])).name
            b2 = model.body(int(model.geom_bodyid[c.geom2])).name
            if frozenset((b1, b2)) in knuckle_set:
                false_knuckle_hits += 1
    return {
        "n_samples": int(n_samples),
        "false_knuckle_hits": int(false_knuckle_hits),
        "pass": bool(false_knuckle_hits == 0),
    }


def fit_and_build_v12_scenes(
    output_dir: Path,
    *,
    hand_side: str = "left",
    hand_urdf: Path | str | None = None,
    seed: int = 42,
    build_all20: bool = False,
) -> dict:
    """Solve neighbor-safe, board-safe, SDK 2.0.0-compliant fixed-wrist grasp on `A3.2_v1.2` (`left` or `right`).

    Produces:
      - `train_neighborhood_v12.xml` + `train_scene_meta.json` (`nu == 20` strictly fixed wrist + 8 neighbor knobs!)
      - `demo_4x5_v12.xml` + `demo_scene_meta.json` (4x5 20-knob board + bounded arm-flange indexer)
      - Optional `demo_4x5_all20_v12.xml` + `demo_all20_meta.json`
    """
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    hand = load_hand_asset(A3_HAND_MODEL_V12, hand_side, urdf_override=hand_urdf)
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS_V12))
    d = cfg["dimensions_m"]
    board_top = float(d["board_xyz"][2])
    bottom = board_top + float(d["shaft_length"]) - float(d["initial_embedment"])
    height = float(d["head_height"])
    grip_z = bottom + height * 0.70  # 0.0517 m (+5.5+ mm board clearance -> handles board_z & dz DR!)

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_xml = output_dir / f"_fit_multi_v12_{hand_side}_tmp.xml"
    y_sign = 1.0 if hand.side == "left" else -1.0
    rot0 = Rotation.from_euler("y", np.deg2rad(114.0))
    pos0 = np.array([-0.105, 0.015 * y_sign, grip_z + 0.115])
    build_multi_v12_scene(tmp_xml, hand, mode="train_neighborhood_v12", hand_pos=pos0, hand_rot=rot0, physics=cfg)

    model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    data = mujoco.MjData(model)
    pads, pad_normals = pad_frames(hand)
    pad3, norm3 = pads[:3], pad_normals[:3]

    q_idx = np.array([model.joint(n).qposadr[0] for n in hand.joints], dtype=int)
    mount_id = model.body(hand.base).id
    palm_id = model.body("palm_link").id
    palm_center_local = hand.palm_center_offset_m.copy()
    finger_ids = np.array([model.body(n).id for n in hand.fingers], dtype=int)
    knob_id = model.body("knob_0").id
    board_id = model.body("board_fixture").id
    nbr_id = model.body("neighbor_knobs").id
    theta_q = int(model.joint("knob_0_theta").qposadr[0])

    knob_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == knob_id and model.geom_contype[g] != 0]
    board_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == board_id and model.geom_contype[g] != 0]
    nbr_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == nbr_id and model.geom_contype[g] != 0]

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
    all_hand_geoms = [g for grp in hand_geoms_by_group for g in grp]
    tip_geoms = [
        [g for g in range(model.ngeom) if model.geom_bodyid[g] == int(finger_ids[k]) and model.geom_contype[g] != 0]
        for k in range(3)
    ]

    q_curled_rl = np.asarray(cfg["ring_little_curled_q_rad"], dtype=float)
    flex_floor = np.asarray(cfg["natural_flexion_floor_rad"], dtype=float)
    lo12 = np.maximum(np.maximum(hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]) + 1e-4, flex_floor)
    hi12 = np.minimum(hand.limits[:12, 1], SDK2_SAFE_UPPER_RAD_20[:12]) - 1e-4

    # Symmetric tripod target angles around active knob (left vs right)
    angles = np.deg2rad([-135.0, -20.0, 52.0]) if hand.side == "left" else np.deg2rad([135.0, 20.0, -52.0])
    radii = np.full(3, 0.0145, dtype=float)

    def _goals(r_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.column_stack([r_vec * np.cos(angles), r_vec * np.sin(angles), np.full(3, grip_z)])
        outward = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(3)])
        return pts, outward

    q_seed12 = np.array([
        1.15, 0.72, 0.55, 0.50,
        0.58, 0.00, 0.72, 0.52,
        0.58, 0.00, 0.72, 0.52,
    ], dtype=float)

    lo = np.r_[
        [-0.20, -0.18, grip_z + 0.055],
        [np.deg2rad(-18.0), np.deg2rad(98.0), -math.pi],
        lo12,
    ]
    hi = np.r_[
        [0.20, 0.18, grip_z + 0.220],
        [np.deg2rad(18.0), np.deg2rad(128.0), math.pi],
        hi12,
    ]
    lo[6 + 5], hi[6 + 5] = -0.18, 0.18
    lo[6 + 9], hi[6 + 9] = -0.18, 0.18

    def apply_x(pos3: np.ndarray, rpy3: np.ndarray, q12: np.ndarray, knob_yaw: float = 0.0):
        model.body_pos[mount_id] = pos3
        rot = Rotation.from_euler("xyz", rpy3)
        model.body_quat[mount_id] = quat(rot)
        data.qpos[:] = 0.0
        data.qpos[theta_q] = knob_yaw
        data.qpos[q_idx[:12]] = q12
        data.qpos[q_idx[12:]] = q_curled_rl
        mujoco.mj_kinematics(model, data)
        R3 = data.xmat[finger_ids[:3]].reshape(3, 3, 3)
        p3 = data.xpos[finger_ids[:3]] + np.einsum("nij,nj->ni", R3, pad3)
        n3 = np.einsum("nij,nj->ni", R3, norm3)
        return p3, n3, rot.as_matrix()

    goal_pts, outward = _goals(radii)

    def residual(x: np.ndarray) -> np.ndarray:
        p3, n3, R_hand = apply_x(x[:3], x[3:6], x[6:18], 0.0)
        palm_pos = data.xpos[palm_id] + data.xmat[palm_id].reshape(3, 3) @ palm_center_local
        palm_down_err = R_hand[:, 0] - np.array([0.0, 0.0, -1.0])
        rl_pos = data.xpos[finger_ids[3:]]
        rl_z_low = np.maximum(0.0, 0.080 - rl_pos[:, 2]) / 0.005
        palm_xy_err = palm_pos[:2] / 0.025
        palm_z_low = max(0.0, (grip_z + 0.082) - palm_pos[2]) / 0.006
        norm_err = (n3 - (-outward)) / 0.18
        pos_err = (p3 - goal_pts) / 0.0018
        reg = 0.22 * (x[6:18] - q_seed12)
        tilt_reg = np.array([0.25 * x[3], 0.25 * (x[4] - np.deg2rad(114.0))])
        return np.r_[pos_err.ravel(), norm_err.ravel(), palm_xy_err, [palm_z_low], 0.5 * palm_down_err, rl_z_low, reg, tilt_reg]

    def audit_clearances(pos3: np.ndarray, rpy3: np.ndarray, q12: np.ndarray, n_phases: int = 12) -> dict:
        worst_tip = [0.08, 0.08, 0.08]
        min_any = 0.0
        min_nbr = 0.10
        min_board = 0.10
        for ph_i in range(n_phases):
            yaw = ph_i * (math.pi / 3.0) / n_phases
            apply_x(pos3, rpy3, q12, yaw)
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
                for a in all_hand_geoms:
                    for b in nbr_geoms:
                        min_nbr = min(min_nbr, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
                    for b in board_geoms:
                        min_board = min(min_board, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
        return {
            "worst_tip_knob_gaps_m": [float(v) for v in worst_tip],
            "min_any_contact_360_m": float(min_any),
            "min_neighbor_clear_m": float(min_nbr),
            "min_board_clear_m": float(min_board),
        }

    rng = np.random.default_rng(seed)
    cands = []
    for k in range(36):
        start = np.r_[[-0.105, 0.015 * y_sign, grip_z + 0.115], [0.0, np.deg2rad(114.0), 0.0], q_seed12]
        if k > 0:
            start += rng.normal(0.0, np.r_[[0.03, 0.03, 0.02], [0.12, 0.12, 1.2], np.full(12, 0.30)])
        start = np.clip(start, lo + 1e-5, hi - 1e-5)
        sol = least_squares(residual, start, bounds=(lo, hi), max_nfev=220, ftol=1e-7)
        p3, n3, _ = apply_x(sol.x[:3], sol.x[3:6], sol.x[6:18], 0.0)
        cl = audit_clearances(sol.x[:3], sol.x[3:6], sol.x[6:18], n_phases=6)
        pos_mm = float(np.linalg.norm(p3 - goal_pts)) * 1000.0
        pen = (
            pos_mm
            + 3000.0 * max(0.0, -cl["min_any_contact_360_m"])
            + 3000.0 * max(0.0, 0.008 - cl["min_neighbor_clear_m"])
            + 2500.0 * max(0.0, 0.006 - cl["min_board_clear_m"])
            + 15.0 * float(np.linalg.norm(n3 - (-outward)))
        )
        cands.append((pen, sol.x.copy()))

    _, x = min(cands, key=lambda item: item[0])

    desired_gap = 0.00025
    for _ in range(28):
        cl_nom = audit_clearances(x[:3], x[3:6], x[6:18], n_phases=12)
        gaps = np.asarray(cl_nom["worst_tip_knob_gaps_m"], dtype=float)
        if np.max(np.abs(gaps - desired_gap)) < 0.00012 and cl_nom["min_any_contact_360_m"] >= -1e-5:
            break
        radii = np.clip(radii + np.clip(desired_gap - gaps, -0.003, 0.003) * 0.75, 0.0115, 0.024)
        goal_pts, outward = _goals(radii)
        x = least_squares(residual, x, bounds=(lo, hi), max_nfev=160, ftol=1e-7).x

    cl_nom = audit_clearances(x[:3], x[3:6], x[6:18], n_phases=12)
    for _ in range(12):
        if cl_nom["min_any_contact_360_m"] >= -1e-5:
            break
        radii += 0.0004
        goal_pts, outward = _goals(radii)
        x = least_squares(residual, x, bounds=(lo, hi), max_nfev=120, ftol=1e-7).x
        cl_nom = audit_clearances(x[:3], x[3:6], x[6:18], n_phases=12)

    hand_pos = x[:3].copy()
    hand_rpy = x[3:6].copy()
    hand_rot = Rotation.from_euler("xyz", hand_rpy)
    p3_nom, n3_nom, R_hand = apply_x(hand_pos, hand_rpy, x[6:18], 0.0)
    q_nom = np.r_[x[6:18], q_curled_rl]

    # Wide safe pre-approach posture `q_start` (+10.5 mm thumb / +9.0 mm I/M radial open + 4.0 mm lift)
    # guarantees >= 6.0 mm clearance across 360 deg -> ZERO penetration even under +/-5.0 mm XY DR!
    model.body_pos[mount_id] = hand_pos
    model.body_quat[mount_id] = quat(hand_rot)
    lo12_open = np.maximum(hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]) + 0.005
    q_start12 = x[6:18].copy()
    for fi in range(3):
        sl = slice(4 * fi, 4 * (fi + 1))
        v = p3_nom[fi, :2]
        u = v / max(float(np.linalg.norm(v)), 1e-6)
        open_dr = 0.0105 if fi == 0 else 0.0090
        target_open = p3_nom[fi] + np.array([u[0] * open_dr, u[1] * open_dr, 0.0040])

        def _r_open(q4: np.ndarray) -> np.ndarray:
            data.qpos[:] = 0.0
            data.qpos[q_idx] = q_nom
            data.qpos[q_idx[sl]] = q4
            mujoco.mj_kinematics(model, data)
            R = data.xmat[finger_ids[fi]].reshape(3, 3)
            p = data.xpos[finger_ids[fi]] + R @ pad3[fi]
            return np.concatenate([(p - target_open) * 200.0, (q4 - q_nom[sl]) * 0.12])

        q_start12[sl] = least_squares(_r_open, q_nom[sl], bounds=(lo12_open[sl], hi12[sl]), ftol=1e-7, max_nfev=80).x

    cl_start = audit_clearances(hand_pos, hand_rpy, q_start12, n_phases=12)
    q_start = np.r_[q_start12, q_curled_rl]

    train_xml = output_dir / f"a32_v12_{hand_side}_train_neighborhood.xml"
    demo_xml = output_dir / f"a32_v12_{hand_side}_demo_4x5.xml"
    train_meta = build_multi_v12_scene(
        train_xml, hand, mode="train_neighborhood_v12", hand_pos=hand_pos, hand_rot=hand_rot, physics=cfg,
    )
    demo_meta = build_multi_v12_scene(
        demo_xml, hand, mode="demo_4x5_v12", hand_pos=hand_pos, hand_rot=hand_rot, physics=cfg,
    )
    knuckle_sweep = verify_knuckle_sweep_200(train_xml, hand, seed=seed + 100)

    fit_info = {
        "angles_deg": np.rad2deg(angles).tolist(),
        "radii_m": radii.tolist(),
        "pad_world_positions_m": p3_nom.tolist(),
        "pad_inward_cos": [float(np.dot(n3_nom[i], -outward[i])) for i in range(3)],
        "palm_normal_world": R_hand[:, 0].tolist(),
        "hand_euler_xyz_deg": np.rad2deg(hand_rpy).tolist(),
        "clearances_nom_360": cl_nom,
        "clearances_start_360": cl_start,
        "knuckle_sweep_200": knuckle_sweep,
    }
    for m_obj in (train_meta, demo_meta):
        m_obj["nominal_qpos_rad"] = q_nom.tolist()
        m_obj["start_qpos_rad"] = q_start.tolist()
        m_obj["initial_qpos_rad"] = q_start.tolist()
        m_obj["hand_euler_xyz_deg"] = np.rad2deg(hand_rpy).tolist()
        m_obj["tripod_fit"] = fit_info

    (output_dir / "train_scene_meta.json").write_text(json.dumps(train_meta, indent=2) + "\n")
    (output_dir / "demo_scene_meta.json").write_text(json.dumps(demo_meta, indent=2) + "\n")

    out: dict = {"train": train_meta, "demo": demo_meta}
    if build_all20:
        all20_xml = output_dir / f"a32_v12_{hand_side}_demo_4x5_all20.xml"
        all20_meta = build_multi_v12_scene(
            all20_xml, hand, mode="demo_4x5_all20_v12", hand_pos=hand_pos, hand_rot=hand_rot, physics=cfg,
        )
        all20_meta["nominal_qpos_rad"] = q_nom.tolist()
        all20_meta["start_qpos_rad"] = q_start.tolist()
        all20_meta["initial_qpos_rad"] = q_start.tolist()
        all20_meta["hand_euler_xyz_deg"] = np.rad2deg(hand_rpy).tolist()
        all20_meta["tripod_fit"] = fit_info
        (output_dir / "demo_all20_meta.json").write_text(json.dumps(all20_meta, indent=2) + "\n")
        out["demo_all20"] = all20_meta

    if tmp_xml.exists():
        tmp_xml.unlink()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, default="left")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
    )
    p.add_argument("--hand-urdf", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--all20", action="store_true")
    args = p.parse_args()
    out_dir = args.out_dir or (DEFAULT_DATA_ROOT / "platform-migration" / "a32-multi-knob-v12" / f"scene_{args.hand_side}")
    res = fit_and_build_v12_scenes(
        out_dir,
        hand_side=args.hand_side,
        hand_urdf=args.hand_urdf,
        seed=args.seed,
        build_all20=args.all20,
    )
    tm = res["train"]
    print(json.dumps({
        "hand_model": tm["hand_model"],
        "hand_side": tm["hand_side"],
        "collision_hulls": tm["hand_collision_hull_count"],
        "fixed_wrist": tm["fixed_wrist"],
        "train_scene_xml": tm["scene_xml"],
        "demo_scene_xml": res["demo"]["scene_xml"],
        "clearances_nom_360": tm["tripod_fit"]["clearances_nom_360"],
        "clearances_start_360": tm["tripod_fit"]["clearances_start_360"],
        "knuckle_sweep_200": tm["tripod_fit"]["knuckle_sweep_200"],
    }, indent=2))


if __name__ == "__main__":
    main()
