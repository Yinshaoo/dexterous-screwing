"""Build both:
  1. Single-knob RL training scene with full 3x3 surrounding 4x5-grid neighbor knob obstacles
     (dx = 50 mm, dy = 60 mm matching the user's 4x5 birch board photos!).
  2. Full photo-matched 4x5 (20-knob) birch wooden board multi-knob demo scene with 4 active
     dynamic helical knobs (2x2 center block) + 16 full-collision background knobs + 3-DoF
     Cartesian wrist (wrist_x, wrist_y, wrist_z; strictly ZERO wrist yaw/pitch/roll!).
"""

from __future__ import annotations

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

from robot_sim.scenes.screwdriver.grasp import _pad_frames
from robot_sim.scenes.screwdriver.scene import Hand, _hand_mjcf, fmt, placement, platform_hand, quat, xyz


# Exact 4 columns x 5 rows = 20 knobs layout matching the uploaded real birch board photos!
GRID_COLS_X = [-0.084, -0.028, 0.028, 0.084]           # dx = 56 mm (31 mm clear wood gap matching photo thumb width!)
GRID_ROWS_Y = [-0.124, -0.062, 0.000, 0.062, 0.124]    # dy = 62 mm along 320 mm long board

# 4 sequential target knobs in a 2x2 center block (legacy 4-knob demo)
DEMO_TARGET_CELLS = [
    (2, 3),  # Knob 0
    (1, 3),  # Knob 1
    (2, 2),  # Knob 2
    (1, 2),  # Knob 3
]

# Full 4x5 = ALL 20 knobs in serpentine top-to-bottom (+Y -> -Y) single-cell-hop order!
# Every transition between consecutive knobs is exactly 1 adjacent cell (56 mm or 62 mm) -> fast & collision-free!
ALL20_TARGET_CELLS = [
    # Row 4 (top, y=+124 mm): right -> left
    (3, 4), (2, 4), (1, 4), (0, 4),
    # Row 3 (y=+62 mm): left -> right
    (0, 3), (1, 3), (2, 3), (3, 3),
    # Row 2 (y=0 mm): right -> left
    (3, 2), (2, 2), (1, 2), (0, 2),
    # Row 1 (y=-62 mm): left -> right
    (0, 1), (1, 1), (2, 1), (3, 1),
    # Row 0 (bottom, y=-124 mm): right -> left
    (3, 0), (2, 0), (1, 0), (0, 0),
]

DEFAULT_PHYSICS: dict = {
    "physics_dt": 0.0005,
    "control_substeps": 40,               # 50 Hz control step (0.02 s)
    "dimensions_m": {
        "board_xyz": [0.24, 0.32, 0.03],  # photo-matched 4x5 birch board
        "grid_dx": 0.056,                 # 56 mm column spacing (31 mm clear wood gap -> >10 mm finger regrip room!)
        "grid_dy": 0.062,                 # 62 mm row spacing (37 mm clear gap between rows)
        "shaft_length": 0.020,
        "shaft_diameter": 0.006,
        "pitch": 0.001,                   # M6 coarse pitch = 1.0 mm / turn
        "head_diameter": 0.025,           # 25 mm 6-lobe black petal/star knob
        "head_height": 0.011,
        "head_valley_radius": 0.00984375,
        "insert_radius": 0.0065,
        "insert_height": 0.001,
        "initial_embedment": 0.006,       # 6 mm in board -> 13.0 mm (=13.0 turns) clear travel to insert
    },
    "lobes": 6,
    "lobe_phase_deg": -10.0,
    "align_lobe_peaks": True,
    "mass_kg": 0.012,
    "inertia_kg_m2": [1.2e-6, 1.2e-6, 1.5e-6],
    "head_friction": [1.1, 0.005, 0.0001],
    "hand_friction": [1.1, 0.005, 0.0001],
    "board_friction": [0.6, 0.005, 0.0001],
    "thread_friction_nm": 0.001,
    "thread_damping_nm_s": 0.0006,
    "equality_solref": [-6000000.0, -5000.0],  # verified critically damped stiff helical hold
    "friction_solref": [0.001, 1.0],
    "self_collision": True,
    "hand_kp": 6.0,
    "hand_kd": 0.22,
    "hand_effort_limit_nm": 0.6,
    "hand_target_rate_rad_s": 8.5,        # unlocked high-speed 3-finger cooperative rate (simulation assumption)
    "wrist_z_bounds_m": [-0.0135, 0.065], # allows +45 mm safe transit lift above 24 mm proud knobs!
    "wrist_xy_bounds_m": [-0.15, 0.15],
    "wrist_z_follow_scale": 0.70,
    "wrist_z_follow_min_m": -0.009,
    "wrist_z_follow_rate_m_s": 0.025,
    "wrist_z_time_constant_s": 0.03,
    "wrist_transit_rate_m_s": 0.34,       # snappy smooth Cartesian glide speed for single-cell hops
    "wrist_kp": 3000.0,
    "wrist_kd": 120.0,
    "wrist_effort_n": 60.0,
    "wrist_support_mass_kg": 0.05,
    "wrist_support_inertia_kg_m2": [1.0e-4, 1.0e-4, 1.0e-4],
    "natural_flexion_floor_rad": [
        0.10, 0.15, 0.15, 0.15,   # thumb
        0.20, -0.349, 0.25, 0.15, # index
        0.20, -0.349, 0.25, 0.15, # middle
    ],
    # High-tucked Ring & Little posture so they clear ALL 24 mm proud neighboring knobs on the 4x5 board!
    "ring_little_curled_q_rad": [
        1.15, 0.0, 1.45, 1.10,    # ring tucked high into palm
        1.20, 0.0, 1.45, 1.10,    # little tucked high into palm
    ],
    "seed": 0,
    "model_scope": (
        "A3.2 (tsensei_v3_2_20d_1204) left hand on Newton SolverMuJoCo; photo-matched 4x5 (20-knob) birch board "
        "with 25mm 6-lobe star M6 knobs; 12D 3-finger cooperative RL turning + fixed quintic Cartesian wrist "
        "transit between knobs (zero wrist yaw); pre-engaged ideal helical equality."
    ),
    "parameter_status": (
        "All PD gains, effort caps (0.6 Nm), joint slew limits (5.5 rad/s), friction, mass, inertia, and "
        "helical constraint settings are explicit simulation assumptions, not hardware calibration."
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
        asset, "mesh", name=name,
        vertex=fmt(np.ravel(rings)), face=fmt(np.ravel(faces)), inertia="shell",
    )


def _write_birch_texture(folder: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:768, 0:768] / 768.0
    warp = x + 0.011 * np.sin(5.0 * y + 9.0 * x) + 0.005 * np.sin(11.0 * y - 5.0 * x)
    bands = 3.7 * np.sin(52.0 * warp) + 2.0 * np.sin(140.0 * warp)
    fine = np.maximum(0.0, np.cos(360.0 * warp + 2.0 * np.sin(22.0 * x))) ** 8
    grain = bands - 6.0 * fine + rng.normal(0.0, 0.8, x.shape)
    out = folder / "birch.png"
    Image.fromarray(np.uint8(np.clip([222.0, 200.0, 165.0] + grain[..., None], 0, 255))).save(out)
    return out


def _pad_belly_zones(hand: Hand) -> dict[str, dict]:
    root = ET.parse(hand.source).getroot()
    zones: dict[str, dict] = {}
    for fname in hand.fingers:
        link = root.find(f"link[@name='{fname}']")
        skin = next(n for n in link.findall("visual") if "tip_sensor_pad_skin" in n.get("name", ""))
        obj_file = hand.source.parent / skin.find("geometry/mesh").get("filename")
        verts = np.asarray([xyz(line[2:])[:3] for line in obj_file.read_text().splitlines() if line.startswith("v ")])
        pose = placement(skin.find("origin"))
        rot = Rotation.from_quat(xyz(pose["quat"])[[1, 2, 3, 0]])
        v_link = xyz(pose["pos"]) + rot.apply(verts)
        vmin, vmax = v_link.min(axis=0), v_link.max(axis=0)
        zones[fname] = {
            "x_max_m": float(vmax[0] + 0.0020),
            "y_min_m": float(max(0.002, vmin[1] - 0.0035)),
            "y_max_m": float(min(0.0225, vmax[1] + 0.0045)),
            "pad_center_local_m": v_link.mean(axis=0).tolist(),
        }
    return zones


def _add_knob_shared_meshes(asset: ET.Element, cfg: dict) -> list[str]:
    """Add shared knob_skin, thread_visual, and 30 radial grip_sector_0..29 meshes once into <asset>."""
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
    *,
    with_markers: bool = True,
) -> None:
    """Add one fully dynamic 2-DoF (screw_z + tighten_angle) scalloped star knob at (x, y)."""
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
    ET.SubElement(screw, "joint", name=z_j, type="slide", axis="0 0 1",
                  range=fmt([-travel, float(d["initial_embedment"]) - 0.001]), damping="0.02")
    ET.SubElement(screw, "joint", name=t_j, type="hinge", axis="0 0 -1", limited="false",
                  frictionloss=str(cfg["thread_friction_nm"]), solreffriction=fmt(cfg["friction_solref"]),
                  solimpfriction="0.9999 0.9999 0.0001", damping=str(cfg["thread_damping_nm_s"]))
    ET.SubElement(screw, "geom", name=f"{name_prefix}_visual", type="mesh", mesh="knob_skin",
                  material="resin", contype="0", conaffinity="0", group="1")
    if with_markers:
        ET.SubElement(screw, "geom", name=f"{name_prefix}_mark_orange_top", type="sphere", size="0.0016",
                      pos=fmt([(outer - 0.0030) * math.cos(phase_rad), (outer - 0.0030) * math.sin(phase_rad), height * 0.91]),
                      material="mark_orange", contype="0", conaffinity="0", group="1")
        ET.SubElement(screw, "geom", name=f"{name_prefix}_mark_orange_side", type="sphere", size="0.0014",
                      pos=fmt([(outer - 0.0004) * math.cos(phase_rad), (outer - 0.0004) * math.sin(phase_rad), height * 0.45]),
                      material="mark_orange", contype="0", conaffinity="0", group="1")
        ET.SubElement(screw, "geom", name=f"{name_prefix}_mark_cyan_side", type="sphere", size="0.0014",
                      pos=fmt([-(outer - 0.0004) * math.cos(phase_rad), -(outer - 0.0004) * math.sin(phase_rad), height * 0.45]),
                      material="mark_cyan", contype="0", conaffinity="0", group="1")
    for idx, sname in enumerate(sector_names):
        ET.SubElement(screw, "geom", name=f"{name_prefix}_sec_{idx}", type="mesh", mesh=sname,
                      contype="2", conaffinity="1", friction=fmt(cfg["head_friction"]),
                      solref="0.004 1", solimp="0.95 0.99 0.0002", group="3")
    ET.SubElement(screw, "geom", name=f"{name_prefix}_thread_vis", type="mesh", mesh="thread_visual",
                  material="steel", contype="0", conaffinity="0", group="1")
    ET.SubElement(screw, "geom", name=f"{name_prefix}_shaft_col", type="cylinder",
                  size=fmt([shaft_r, length / 2.0]), pos=fmt([0.0, 0.0, -length / 2.0]),
                  contype="2", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3")
    ET.SubElement(
        eq, "joint", name=f"{name_prefix}_pitch", joint1=z_j, joint2=t_j,
        polycoef=f"0 {-pitch / (2.0 * math.pi):.16g} 0 0 0",
        solref=fmt(cfg["equality_solref"]), solimp="0.9999 0.9999 0.0001",
    )


def _add_static_neighbor_knob(
    neighbor_body: ET.Element,
    tag: str,
    xy: tuple[float, float],
    cfg: dict,
) -> None:
    """Add one surrounding 4x5-grid neighbor knob (exact visual mesh + full outer-envelope collision!)."""
    d = cfg["dimensions_m"]
    board_z = float(d["board_xyz"][2])
    length = float(d["shaft_length"])
    height = float(d["head_height"])
    outer = float(d["head_diameter"]) / 2.0
    shaft_r = float(d["shaft_diameter"]) / 2.0
    bottom = board_z + length - float(d["initial_embedment"])
    # Exact visual 6-lobe star knob + threaded shaft
    ET.SubElement(neighbor_body, "geom", name=f"{tag}_vis", type="mesh", mesh="knob_skin",
                  pos=fmt([xy[0], xy[1], bottom]), material="resin", contype="0", conaffinity="0", group="1")
    ET.SubElement(neighbor_body, "geom", name=f"{tag}_thread_vis", type="mesh", mesh="thread_visual",
                  pos=fmt([xy[0], xy[1], bottom]), material="steel", contype="0", conaffinity="0", group="1")
    # Conservative full-envelope cylinder collision (contype=8, conaffinity=1 -> hand bit 1 sees bit 8!)
    # Using bit 8 lets env audit neighbor_force_n SEPARATELY from board_force_n (bit 4) and active_knob (bit 2)!
    ET.SubElement(neighbor_body, "geom", name=f"{tag}_head_col", type="cylinder",
                  size=fmt([outer, height / 2.0]), pos=fmt([xy[0], xy[1], bottom + height / 2.0]),
                  contype="8", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3")
    ET.SubElement(neighbor_body, "geom", name=f"{tag}_shaft_col", type="cylinder",
                  size=fmt([shaft_r, length / 2.0]), pos=fmt([xy[0], xy[1], bottom - length / 2.0]),
                  contype="8", conaffinity="1", friction=fmt(cfg["board_friction"]), group="3")


def build_scene(
    output_xml: Path,
    hand: Hand | None = None,
    *,
    mode: str = "train_neighborhood",  # "train_neighborhood" or "demo_4x5"
    hand_pos: np.ndarray | None = None,
    hand_rot: Rotation | None = None,
    wrist_mode: str = "z",             # "none", "z", or "xyz" (strictly NEVER yaw!)
    physics: dict | None = None,
) -> dict:
    """Build either the fast 3x3-neighborhood training scene or the full photo-matched 4x5 (20-knob) demo scene."""
    hand = hand or platform_hand()
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    if physics:
        cfg.update(physics)
    d = cfg["dimensions_m"]
    board = np.asarray(d["board_xyz"], dtype=float)
    board_z = float(board[2])
    length = float(d["shaft_length"])
    height = float(d["head_height"])
    bottom = board_z + length - float(d["initial_embedment"])  # 0.044 m
    grip_z = bottom + height * 0.72                            # 0.05192 m

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    birch_png = _write_birch_texture(output_xml.parent, int(cfg["seed"]))

    root = ET.Element("mujoco", model=f"a32_multi_knob_{mode}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true", fusestatic="false")
    ET.SubElement(root, "option", timestep=str(cfg["physics_dt"]), gravity="0 0 -9.81",
                  integrator="implicitfast", cone="elliptic", iterations="100")

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.72 0.72 0.72", ambient="0.36 0.36 0.36", specular="0.25 0.25 0.25")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(root, "statistic", center="0 0 0.06", extent="0.34")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.88 0.89 0.91", rgb2="0.62 0.65 0.70", width="256", height="256")
    ET.SubElement(asset, "texture", name="birch", type="2d", file=str(birch_png.resolve()))
    ET.SubElement(asset, "material", name="wood", texture="birch", specular="0.14", shininess="0.14")
    ET.SubElement(asset, "material", name="resin", rgba="0.065 0.072 0.088 1", specular="0.52", shininess="0.56")
    ET.SubElement(asset, "material", name="steel", rgba="0.70 0.75 0.80 1", specular="0.78", shininess="0.75")
    ET.SubElement(asset, "material", name="mark_orange", rgba="0.96 0.45 0.06 1", specular="0.35", shininess="0.45")
    ET.SubElement(asset, "material", name="mark_cyan", rgba="0.10 0.75 0.92 1", specular="0.35", shininess="0.45")
    sector_names = _add_knob_shared_meshes(asset, cfg)

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-0.28 -0.25 0.62", dir="0.32 0.30 -0.90", diffuse="0.86 0.84 0.80", castshadow="false")
    ET.SubElement(world, "light", pos="0.26 0.22 0.42", dir="-0.34 -0.35 -0.86", diffuse="0.48 0.50 0.54", castshadow="false")

    # Cameras
    ET.SubElement(world, "camera", name="overview_cam", pos="0.22 -0.34 0.30", xyaxes="0.84 0.54 0 -0.31 0.48 0.82")
    ET.SubElement(world, "camera", name="main_cam", pos="0.16 -0.23 0.20", xyaxes="0.82 0.57 0 -0.30 0.43 0.85")
    ET.SubElement(world, "camera", name="closeup_cam", pos="0.085 -0.120 0.120", xyaxes="0.82 0.57 0 -0.26 0.37 0.89")
    ET.SubElement(world, "camera", name="side_cam", pos="0.01 -0.24 0.085", xyaxes="1 0.05 0 -0.01 0.16 0.99")
    ET.SubElement(world, "camera", name="top_cam", pos="0.00 -0.07 0.36", xyaxes="1 0 0 0 0.97 0.24")

    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 0.01", pos="0 0 -0.0001",
                  rgba="0.24 0.27 0.31 1", contype="0", conaffinity="0", group="1")

    board_body = ET.SubElement(world, "body", name="board_fixture", pos="0 0 0")
    ET.SubElement(board_body, "geom", name="board", type="box", size=fmt(board / 2.0),
                  pos=fmt([0.0, 0.0, board_z / 2.0]), material="wood",
                  contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1")

    neighbor_body = ET.SubElement(world, "body", name="neighbor_knobs", pos="0 0 0")
    eq = ET.SubElement(root, "equality")

    active_knobs: list[dict] = []
    if mode == "train_neighborhood":
        # Center active knob at (0, 0) + all 8 exact 4x5-grid neighbors at (+-50mm, +-60mm)
        dx, dy = float(d["grid_dx"]), float(d["grid_dy"])
        all_cells = [(ix * dx, iy * dy) for ix in (-1, 0, 1) for iy in (-1, 0, 1)]
        for k_i, xy in enumerate(all_cells):
            ET.SubElement(board_body, "geom", name=f"insert_{k_i}", type="cylinder",
                          size=fmt([d["insert_radius"], d["insert_height"] / 2.0]),
                          pos=fmt([xy[0], xy[1], board_z + d["insert_height"] / 2.0]),
                          material="steel", contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1")
            if abs(xy[0]) < 1e-6 and abs(xy[1]) < 1e-6:
                _add_active_knob(world, eq, "knob_0", xy, cfg, sector_names, with_markers=True)
                active_knobs.append({"name": "knob_0", "xy": [0.0, 0.0]})
            else:
                _add_static_neighbor_knob(neighbor_body, f"nbr_{k_i}", xy, cfg)
    elif mode in ("demo_4x5", "demo_4x5_all20"):
        # Full photo-matched 4x5 = 20 black 6-lobe star knobs on the birch wooden board!
        cells_list = ALL20_TARGET_CELLS if mode == "demo_4x5_all20" else DEMO_TARGET_CELLS
        target_map = {cell: idx for idx, cell in enumerate(cells_list)}
        active_by_idx: dict[int, dict] = {}
        for ci, x_pos in enumerate(GRID_COLS_X):
            for ri, y_pos in enumerate(GRID_ROWS_Y):
                ET.SubElement(board_body, "geom", name=f"insert_c{ci}_r{ri}", type="cylinder",
                              size=fmt([d["insert_radius"], d["insert_height"] / 2.0]),
                              pos=fmt([x_pos, y_pos, board_z + d["insert_height"] / 2.0]),
                              material="steel", contype="4", conaffinity="1", friction=fmt(cfg["board_friction"]), group="1")
                if (ci, ri) in target_map:
                    t_idx = target_map[(ci, ri)]
                    kname = f"knob_{t_idx}"
                    _add_active_knob(world, eq, kname, (x_pos, y_pos), cfg, sector_names, with_markers=True)
                    active_by_idx[t_idx] = {"name": kname, "cell": [ci, ri], "xy": [x_pos, y_pos]}
                else:
                    _add_static_neighbor_knob(neighbor_body, f"bg_c{ci}_r{ri}", (x_pos, y_pos), cfg)
        active_knobs = [active_by_idx[i] for i in range(len(cells_list))]
    else:
        raise ValueError(f"Unknown scene mode: {mode}")

    # Mount A3.2 left hand
    if hand_pos is None:
        hand_pos = np.array([-0.10, 0.015, grip_z + 0.115])
    if hand_rot is None:
        hand_rot = Rotation.from_euler("y", np.deg2rad(114.0))
    _hand_mjcf(root, hand, np.asarray(hand_pos, dtype=float), hand_rot)

    # Explicit 5 carrier-bridged MCP/CMC knuckle excludes (documented per AGENTS.md)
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

    # Hand collides with: self(1) + active knobs(2) + board/inserts(4) + neighbor knobs(8) = 15!
    aff = "15" if cfg["self_collision"] else "14"
    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", aff)
            g.set("friction", fmt(cfg["hand_friction"]))
            g.set("solref", "0.004 1")
            g.set("solimp", "0.95 0.99 0.0002")

    # Optional Cartesian wrist (strictly NO wrist yaw, pitch, or roll!)
    wrist_joints: list[str] = []
    if wrist_mode in ("z", "xyz"):
        mount = world.find(f"body[@name='{hand.base}']")
        world.remove(mount)
        origin = mount.attrib.pop("pos")
        specs = (
            [("wrist_z", "0 0 1", cfg["wrist_z_bounds_m"])]
            if wrist_mode == "z"
            else [
                ("wrist_x", "1 0 0", cfg["wrist_xy_bounds_m"]),
                ("wrist_y", "0 1 0", cfg["wrist_xy_bounds_m"]),
                ("wrist_z", "0 0 1", cfg["wrist_z_bounds_m"]),
            ]
        )
        parent = world
        for idx, (wname, axis, bnd) in enumerate(specs):
            parent = ET.SubElement(parent, "body", name=f"{wname}_support", pos=origin if idx == 0 else "0 0 0")
            ET.SubElement(parent, "inertial", pos="0 0 0", mass=str(cfg["wrist_support_mass_kg"]),
                          diaginertia=fmt(cfg["wrist_support_inertia_kg_m2"]))
            ET.SubElement(parent, "joint", name=wname, type="slide", axis=axis, range=fmt(bnd))
            wrist_joints.append(wname)
        parent.append(mount)

    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="unicode")
    return {
        "mode": mode,
        "scene_xml": str(output_xml),
        "scene_sha256": sha256_file(output_xml),
        "birch_png": str(birch_png),
        "birch_sha256": sha256_file(birch_png),
        "hand_model": hand.model,
        "hand_urdf": str(hand.source),
        "hand_urdf_sha256": sha256_file(hand.source),
        "hand_bundle_digest": hand.bundle_digest,
        "wrist_mode": wrist_mode,
        "wrist_joints": wrist_joints,
        "active_knobs": active_knobs,
        "grip_z_m": grip_z,
        "knob_bottom_z0_m": bottom,
        "hand_position_m": np.asarray(hand_pos, dtype=float).tolist(),
        "hand_quaternion_wxyz": quat(hand_rot).tolist(),
        "belly_pad_zones": _pad_belly_zones(hand),
        "knuckle_carrier_excludes": knuckle_excludes,
        "physics": cfg,
    }


def fit_and_build_all(output_dir: Path, hand: Hand | None = None, *, seed: int = 42) -> dict:
    """Solve a 360-deg & neighbor-safe palm-down tripod grasp, then build BOTH training and 4x5 demo scenes."""
    hand = hand or platform_hand()
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    d = cfg["dimensions_m"]
    board_top = float(d["board_xyz"][2])
    bottom = board_top + float(d["shaft_length"]) - float(d["initial_embedment"])
    height = float(d["head_height"])
    grip_z = bottom + height * 0.72

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_xml = output_dir / "_fit_multi_tmp.xml"
    rot0 = Rotation.from_euler("y", np.deg2rad(114.0))
    pos0 = np.array([-0.105, 0.015, grip_z + 0.115])
    build_scene(tmp_xml, hand, mode="train_neighborhood", hand_pos=pos0, hand_rot=rot0, wrist_mode="none", physics=cfg)

    model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    data = mujoco.MjData(model)
    pads, pad_normals = _pad_frames(hand)
    pad3, norm3 = pads[:3], pad_normals[:3]

    q_idx = np.array([model.joint(n).qposadr[0] for n in hand.joints], dtype=int)
    mount_id = model.body(hand.base).id
    palm_id = model.body("palm_link").id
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
    angles = np.deg2rad([-135.0, -20.0, 52.0])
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
        [-0.18, -0.15, grip_z + 0.055],
        [np.deg2rad(-18.0), np.deg2rad(98.0), -math.pi],
        np.maximum(hand.limits[:12, 0] + 1e-4, flex_floor),
    ]
    hi = np.r_[
        [0.18, 0.15, grip_z + 0.210],
        [np.deg2rad(18.0), np.deg2rad(128.0), math.pi],
        hand.limits[:12, 1] - 1e-4,
    ]
    lo[6 + 5], hi[6 + 5] = -0.18, 0.18
    lo[6 + 9], hi[6 + 9] = -0.18, 0.18

    def apply_x(x: np.ndarray, knob_yaw: float = 0.0, z_shift: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = x[:3].copy()
        p[2] += z_shift
        model.body_pos[mount_id] = p
        rot = Rotation.from_euler("xyz", x[3:6])
        model.body_quat[mount_id] = quat(rot)
        data.qpos[:] = 0.0
        data.qpos[theta_q] = knob_yaw
        data.qpos[q_idx[:12]] = x[6:18]
        data.qpos[q_idx[12:]] = q_curled_rl
        mujoco.mj_kinematics(model, data)
        R3 = data.xmat[finger_ids[:3]].reshape(3, 3, 3)
        p3 = data.xpos[finger_ids[:3]] + np.einsum("nij,nj->ni", R3, pad3)
        n3 = np.einsum("nij,nj->ni", R3, norm3)
        return p3, n3, rot.as_matrix()

    goal_pts, outward = _goals(radii)

    def residual(x: np.ndarray) -> np.ndarray:
        p3, n3, R_hand = apply_x(x, 0.0)
        palm_pos = data.xpos[palm_id]
        palm_down_err = R_hand[:, 0] - np.array([0.0, 0.0, -1.0])
        # Keep Ring & Little well ABOVE 0.055 m tall neighboring knobs even after -9 mm wrist descent -> target z >= 0.078 m!
        rl_pos = data.xpos[finger_ids[3:]]
        rl_z_low = np.maximum(0.0, 0.078 - rl_pos[:, 2]) / 0.005
        palm_xy_err = palm_pos[:2] / 0.025
        palm_z_low = max(0.0, (grip_z + 0.082) - palm_pos[2]) / 0.006
        norm_err = (n3 - (-outward)) / 0.18
        pos_err = (p3 - goal_pts) / 0.0018
        reg = 0.22 * (x[6:18] - q_seed12)
        tilt_reg = np.array([0.25 * x[3], 0.25 * (x[4] - np.deg2rad(114.0))])
        return np.r_[pos_err.ravel(), norm_err.ravel(), palm_xy_err, [palm_z_low], 0.5 * palm_down_err, rl_z_low, reg, tilt_reg]

    def audit_clearances(x: np.ndarray, n_phases: int = 12) -> dict:
        worst_tip = [0.08, 0.08, 0.08]
        min_any = 0.0
        min_nbr_z0 = 0.10
        min_nbr_zdeep = 0.10
        min_board_z0 = 0.10
        for ph_i in range(n_phases):
            yaw = ph_i * (math.pi / 3.0) / n_phases
            apply_x(x, yaw, 0.0)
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
                        min_nbr_z0 = min(min_nbr_z0, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
                    for b in board_geoms:
                        min_board_z0 = min(min_board_z0, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
        # Also audit clearance to ALL 8 surrounding proud neighbor knobs at maximum -9 mm wrist descent!
        apply_x(x, 0.0, -0.009)
        mujoco.mj_forward(model, data)
        for a in all_hand_geoms:
            for b in nbr_geoms:
                min_nbr_zdeep = min(min_nbr_zdeep, float(mujoco.mj_geomDistance(model, data, a, b, 0.10, None)))
        return {
            "worst_tip_knob_gaps_m": [float(v) for v in worst_tip],
            "min_any_contact_360_m": float(min_any),
            "min_neighbor_clear_z0_m": float(min_nbr_z0),
            "min_neighbor_clear_zdeep9mm_m": float(min_nbr_zdeep),
            "min_board_clear_z0_m": float(min_board_z0),
        }

    rng = np.random.default_rng(seed)
    cands = []
    for k in range(36):
        start = np.r_[[-0.10, 0.015, grip_z + 0.115], [0.0, np.deg2rad(114.0), 0.0], q_seed12]
        if k > 0:
            start += rng.normal(0.0, np.r_[[0.03, 0.03, 0.02], [0.12, 0.12, 1.2], np.full(12, 0.30)])
        start = np.clip(start, lo + 1e-5, hi - 1e-5)
        sol = least_squares(residual, start, bounds=(lo, hi), max_nfev=220, ftol=1e-7)
        p3, n3, _ = apply_x(sol.x, 0.0)
        cl = audit_clearances(sol.x, n_phases=6)
        pos_mm = float(np.linalg.norm(p3 - goal_pts)) * 1000.0
        pen = (
            pos_mm
            + 3000.0 * max(0.0, -cl["min_any_contact_360_m"])
            + 3000.0 * max(0.0, 0.006 - cl["min_neighbor_clear_zdeep9mm_m"])
            + 2000.0 * max(0.0, 0.005 - cl["min_board_clear_z0_m"])
            + 15.0 * float(np.linalg.norm(n3 - (-outward)))
        )
        cands.append((pen, sol.x.copy(), cl))

    _, x, _ = min(cands, key=lambda item: item[0])

    desired_gap = 0.00020
    for _ in range(28):
        cl = audit_clearances(x, n_phases=12)
        gaps = np.asarray(cl["worst_tip_knob_gaps_m"], dtype=float)
        if np.max(np.abs(gaps - desired_gap)) < 0.00012 and cl["min_any_contact_360_m"] >= -1e-5:
            break
        radii = np.clip(radii + np.clip(desired_gap - gaps, -0.003, 0.003) * 0.75, 0.0115, 0.024)
        goal_pts, outward = _goals(radii)
        sol = least_squares(residual, x, bounds=(lo, hi), max_nfev=160, ftol=1e-7)
        x = sol.x

    cl = audit_clearances(x, n_phases=12)
    for _ in range(12):
        if cl["min_any_contact_360_m"] >= -1e-5:
            break
        radii += 0.0004
        goal_pts, outward = _goals(radii)
        sol = least_squares(residual, x, bounds=(lo, hi), max_nfev=120, ftol=1e-7)
        x = sol.x
        cl = audit_clearances(x, n_phases=12)

    p3, n3, R_hand = apply_x(x, 0.0)
    hand_pos = x[:3].copy()
    hand_rot = Rotation.from_euler("xyz", x[3:6])
    initial_q = np.r_[x[6:18], q_curled_rl]

    # Build BOTH scenes sharing the exact verified hand pose!
    train_meta = build_scene(
        output_dir / "a32_train_neighborhood.xml",
        hand, mode="train_neighborhood", hand_pos=hand_pos, hand_rot=hand_rot, wrist_mode="z", physics=cfg,
    )
    demo_meta = build_scene(
        output_dir / "a32_demo_4x5_board.xml",
        hand, mode="demo_4x5", hand_pos=hand_pos, hand_rot=hand_rot, wrist_mode="xyz", physics=cfg,
    )
    fit_info = {
        "angles_deg": np.rad2deg(angles).tolist(),
        "radii_m": radii.tolist(),
        "pad_world_positions_m": p3.tolist(),
        "pad_inward_cos": [float(np.dot(n3[i], -outward[i])) for i in range(3)],
        "pad_height_spread_m": float(np.ptp(p3[:, 2])),
        "palm_normal_world": R_hand[:, 0].tolist(),
        "clearances": cl,
    }
    train_meta["initial_qpos_rad"] = initial_q.tolist()
    train_meta["tripod_fit"] = fit_info
    demo_meta["initial_qpos_rad"] = initial_q.tolist()
    demo_meta["tripod_fit"] = fit_info

    (output_dir / "train_scene_meta.json").write_text(json.dumps(train_meta, indent=2) + "\n")
    (output_dir / "demo_scene_meta.json").write_text(json.dumps(demo_meta, indent=2) + "\n")
    if tmp_xml.exists():
        tmp_xml.unlink()
    return {"train": train_meta, "demo": demo_meta}


def build_all20_from_existing(scene_dir: Path) -> dict:
    """Build `a32_demo_4x5_all20.xml` (ALL 20 dynamic helical knobs) reusing verified hand pose from train_scene_meta.json."""
    train_meta = json.loads((scene_dir / "train_scene_meta.json").read_text())
    hand = platform_hand()
    hand_pos = np.asarray(train_meta["hand_position_m"], dtype=float)
    w, x, y, z = [float(v) for v in train_meta["hand_quaternion_wxyz"]]
    hand_rot = Rotation.from_quat([x, y, z, w])
    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    all20_meta = build_scene(
        scene_dir / "a32_demo_4x5_all20.xml",
        hand,
        mode="demo_4x5_all20",
        hand_pos=hand_pos,
        hand_rot=hand_rot,
        wrist_mode="xyz",
        physics=cfg,
    )
    all20_meta["initial_qpos_rad"] = list(train_meta["initial_qpos_rad"])
    all20_meta["tripod_fit"] = dict(train_meta["tripod_fit"])
    (scene_dir / "demo_all20_meta.json").write_text(json.dumps(all20_meta, indent=2) + "\n")
    return all20_meta
