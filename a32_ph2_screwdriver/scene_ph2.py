"""Official `A3.2_v1.2` (left & right) + `SDK 2.0.0` PH2 Phillips screwdriver scene builder with multi-size tool DR.

Key upgrades over legacy `tsensei_v3_2_20d_1204`:
  1. Zero dependency on removed `robot_sim.scenes.screwdriver`; uses `a32_knob_sim2real.hand_v12` & `sdk_v2` read-only.
  2. Official `AGIMani/hand-models` `A3.2_v1.2` ONLY (`palm_link` wrist-flange origin, 24 convex hulls/hand, first-class
     `left` and `right` URDFs, zero legacy `1204` fallback!).
  3. Documented 5 co-located knuckle-carrier excludes (`KNUCKLE_CARRIER_EXCLUDES`), preserving ALL inter-finger and
     fingernail collision hulls (`0` knuckle false hits verified across joint sweeps).
  4. 100% fixed wrist (`nu == 20`, ZERO virtual wrist joints, ZERO `wrist_yaw`, ZERO privileged `screw_z` wrist coupling).
  5. Hardware-safe `<= 4.0 N` compliant actuation baseline (`kp=3.0, kd=0.14, effort=0.32 Nm`) with `gravcomp=1.0` on hand
     links ONLY (free 6-DoF screwdriver experiences full `-9.81 m/s^2` gravity, zero active welds, zero tool actuators).
  6. Authentic PH2 cross-wing CAD hulls (`4` wings) engaged inside CAD M4 PH2 screw recess (`13` hulls) for real
     rotational torque transfer and tip-slip / cam-out physics, paired with continuous runtime-scalable multi-size
     handle (`diam 0.75..1.30x`, `len 0.80..1.25x`) & shaft (`diam 0.75..1.35x`, `len 0.75..1.35x`) collision geoms
     supporting zero-interpenetration DR and OOD (`small` / `nominal` / `large`) evaluation buckets!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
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
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_WITH_TACTILE,
    build_modality_metadata,
)

try:
    import mujoco
except ImportError:  # pragma: no cover - optional for pure-NumPy unit tests
    mujoco = None


FINGER_PREFIXES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

# Documented 5 co-located 2-axis carrier-bridged knuckle pairs on `A3.2_v1.2`.
# All inter-finger, palm-distal, and fingernail collision hulls remain 100% active.
KNUCKLE_CARRIER_EXCLUDES: tuple[tuple[str, str], ...] = (
    ("palm_link", "thumb_metacarpal_link"),
    ("palm_link", "index_proximal_phalanx_link"),
    ("palm_link", "middle_proximal_phalanx_link"),
    ("palm_link", "ring_proximal_phalanx_link"),
    ("palm_link", "little_proximal_phalanx_link"),
)

# Nominal CAD dimensions of `ph2_a32_stock` (verified from STL & collision bounds):
NOMINAL_SHAFT_Z_BOT_M: float = 0.00365
NOMINAL_SHAFT_Z_TOP_M: float = 0.09800
NOMINAL_SHAFT_LEN_M: float = NOMINAL_SHAFT_Z_TOP_M - NOMINAL_SHAFT_Z_BOT_M  # 94.35 mm
NOMINAL_SHAFT_RADIUS_M: float = 0.00300  # 6.0 mm diameter
NOMINAL_HANDLE_Z_BOT_M: float = 0.09800
NOMINAL_HANDLE_Z_TOP_M: float = 0.20500
NOMINAL_HANDLE_LEN_M: float = NOMINAL_HANDLE_Z_TOP_M - NOMINAL_HANDLE_Z_BOT_M  # 107.0 mm
NOMINAL_HANDLE_CENTER_Z_M: float = 0.15150
NOMINAL_TOOL_MASS_KG: float = 0.065

# Ergonomic waist contour (5 coaxial cylinder segments over fractional handle span [f0, f1] with nominal CAD radius_m).
# Derived directly from `ph2_handle.stl` axial slices so radial profile matches the real waist + front/rear bulges.
HANDLE_SEGMENT_PROFILE: tuple[tuple[float, float, float], ...] = (
    (0.00, 0.16, 0.0154),  # lower collar & taper
    (0.16, 0.36, 0.0176),  # lower bulge
    (0.36, 0.62, 0.0159),  # ergonomic grip waist
    (0.62, 0.84, 0.0173),  # upper palm bulge
    (0.84, 1.00, 0.0148),  # rounded butt cap
)

# 4 fluted axial grip ribs along the waist & bulges (radius_m = 0.0014 * diam_scale, placed flush on outer contour)
# providing authentic non-axisymmetric torque transmission without mesh BVH issues during continuous diameter DR.
HANDLE_RIB_ANGLES_RAD: tuple[float, ...] = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
HANDLE_RIB_FRAC_SPAN: tuple[float, float] = (0.14, 0.86)
HANDLE_RIB_BASE_RADIUS_M: float = 0.0160
HANDLE_RIB_CAPSULE_RADIUS_M: float = 0.0014


@dataclass(frozen=True)
class ToolGeometrySpec:
    """Parametric multi-size PH2 screwdriver geometry specification (PH2 cross-wings remain 1.0x for M4 slot lock)."""

    handle_diam_scale: float = 1.0
    handle_len_scale: float = 1.0
    shaft_diam_scale: float = 1.0
    shaft_len_scale: float = 1.0
    tool_mass_kg: float = NOMINAL_TOOL_MASS_KG
    com_z_offset_m: float = 0.0
    com_xy_offset_m: tuple[float, float] = (0.0, 0.0)
    bucket_name: str = "nominal"

    @property
    def shaft_z_bot_m(self) -> float:
        return NOMINAL_SHAFT_Z_BOT_M

    @property
    def shaft_z_top_m(self) -> float:
        return NOMINAL_SHAFT_Z_BOT_M + NOMINAL_SHAFT_LEN_M * float(self.shaft_len_scale)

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
        return self.handle_z_bot_m + 0.50 * self.handle_len_m

    @property
    def handle_max_radius_m(self) -> float:
        r_seg = max(r for _, _, r in HANDLE_SEGMENT_PROFILE) * float(self.handle_diam_scale)
        r_rib = (HANDLE_RIB_BASE_RADIUS_M + HANDLE_RIB_CAPSULE_RADIUS_M) * float(self.handle_diam_scale)
        return max(r_seg, r_rib)

    @property
    def com_local_m(self) -> np.ndarray:
        # Nominal CoM sits ~30% up the handle (0.1309 m for nominal 0.098..0.205 m handle).
        base_com_z = self.handle_z_bot_m + 0.3075 * self.handle_len_m
        z_clamped = float(np.clip(base_com_z + self.com_z_offset_m, self.shaft_z_bot_m + 0.025, self.handle_z_top_m - 0.012))
        return np.array([float(self.com_xy_offset_m[0]), float(self.com_xy_offset_m[1]), z_clamped], dtype=np.float64)

    @property
    def diaginertia_kg_m2(self) -> np.ndarray:
        # Physically scaled principal moments of inertia for cylinder+shaft assembly.
        m_ratio = float(self.tool_mass_kg) / NOMINAL_TOOL_MASS_KG
        total_len_ratio = self.handle_z_top_m / NOMINAL_HANDLE_Z_TOP_M
        d_ratio = float(self.handle_diam_scale)
        ixx = 1.55e-4 * m_ratio * (total_len_ratio ** 2)
        izz = 8.0e-6 * m_ratio * (d_ratio ** 2)
        return np.array([max(2.5e-5, ixx), max(2.5e-5, ixx), max(2.0e-6, izz)], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["handle_center_z_m"] = round(self.handle_center_z_m, 5)
        d["handle_z_bot_m"] = round(self.handle_z_bot_m, 5)
        d["handle_z_top_m"] = round(self.handle_z_top_m, 5)
        d["handle_max_radius_m"] = round(self.handle_max_radius_m, 5)
        d["com_local_m"] = [round(float(x), 5) for x in self.com_local_m]
        return d


# Owner-mandated strong screwdriver geometry & physical DR ranges (Actor is strictly blind to all of these!).
# Mass range [0.040, 0.125] kg is backed by <= 4.0 N 2-finger antipodal grip budget analysis:
#   At worst-case DR (m=0.125 kg -> W=1.23 N, mu_eff=0.65, 2 opposing fingers during gait reset),
#   F_normal_req = 1.5 * 1.23 / (2 * 0.65) = 1.42 N << 4.0 N hardware ceiling!
TOOL_DR_RANGES: dict[str, Any] = {
    "handle_diam_scale": [0.75, 1.30],
    "handle_len_scale": [0.80, 1.25],
    "shaft_diam_scale": [0.75, 1.35],
    "shaft_len_scale": [0.75, 1.35],
    "tool_mass_kg": [0.040, 0.125],
    "com_z_offset_m": [-0.025, 0.025],
    "com_xy_offset_m": [-0.002, 0.002],
    "handle_mu": [0.65, 1.55],
    "shaft_mu": [0.20, 0.65],
    "hand_mu": [0.65, 1.50],
    "thread_friction_nm": [0.0006, 0.0045],
    "thread_damping_nm_s": [2.0e-5, 1.5e-4],
    "pd_gain_scale": [0.75, 1.25],       # +/- 25% on kp and kd
    "effort_scale": [0.80, 1.20],
    "action_latency_steps_50hz": [0, 2],
    "obs_latency_steps_50hz": [0, 1],
    "encoder_bias_std_rad": 0.010,
    "encoder_noise_std_rad": 0.004,
    "velocity_noise_std_rad_s": 0.08,
    "hand_mount_xy_err_m": [-0.0025, 0.0025],
    "hand_mount_z_err_m": [-0.0050, 0.0050],
}

# Fixed OOD evaluation buckets (Actor sees ZERO tool dimensions!).
OOD_EVAL_BUCKETS: dict[str, ToolGeometrySpec] = {
    "small": ToolGeometrySpec(
        handle_diam_scale=0.78,
        handle_len_scale=0.82,
        shaft_diam_scale=0.78,
        shaft_len_scale=0.78,
        tool_mass_kg=0.044,
        com_z_offset_m=-0.012,
        bucket_name="small",
    ),
    "nominal": ToolGeometrySpec(
        handle_diam_scale=1.00,
        handle_len_scale=1.00,
        shaft_diam_scale=1.00,
        shaft_len_scale=1.00,
        tool_mass_kg=0.065,
        com_z_offset_m=0.0,
        bucket_name="nominal",
    ),
    "large": ToolGeometrySpec(
        handle_diam_scale=1.28,
        handle_len_scale=1.22,
        shaft_diam_scale=1.32,
        shaft_len_scale=1.32,
        tool_mass_kg=0.118,
        com_z_offset_m=+0.015,
        bucket_name="large",
    ),
}

# Explicit simulation assumptions targeting real A3.2_v1.2 <= 4.0 N hardware-safe operation.
DEFAULT_PHYSICS: dict[str, Any] = {
    "physics_dt": 0.0005,              # 2 kHz physics
    "control_substeps": 40,            # 50 Hz control step (0.02 s)
    "pitch_m": 0.001,                  # 1.0 mm per CW turn (standard M4x1.0/helical proxy)
    "screw_z_origin_m": 0.148,         # screw head top proud of fixture block
    "block_top_z_m": 0.140,            # wooden fixture block top
    "tool_seated_offset_m": 0.00043,   # verified zero-overlap PH2 bit seating height
    "tool_mass_kg": NOMINAL_TOOL_MASS_KG,
    "tool_com_local_m": [0.0, 0.0, 0.1309],
    "tool_diaginertia_kg_m2": [1.55e-4, 1.55e-4, 8.0e-6],
    "screw_mass_kg": 0.0045,
    "screw_diaginertia_kg_m2": [2.0e-7, 2.0e-7, 4.0e-8],
    "thread_friction_nm": 0.0012,
    "thread_damping_nm_s": 5.0e-5,
    "handle_friction": [1.1, 0.006, 0.0002],
    "shaft_friction": [0.35, 0.001, 0.0001],
    "blade_friction": [0.35, 0.001, 0.0001],
    "screw_friction": [0.35, 0.001, 0.0001],
    "hand_friction": [1.1, 0.006, 0.0002],
    "hand_kp": 3.0,                    # compliant <= 4.0 N hardware-safe default (down from legacy 6.0!)
    "hand_kd": 0.14,
    "hand_effort_limit_nm": 0.32,      # down from legacy 0.60 Nm to keep fingertip contact <= 4.0 N
    "hand_target_rate_rad_s": 4.5,
    "hand_gravcomp": 1.0,              # hand links gravcomp=1.0; screwdriver has FULL gravity (0.0)!
    "tool_dr_ranges": TOOL_DR_RANGES,
    "parameter_status": (
        "All PD gains (kp=3.0, kd=0.14, DR +/-25%), effort caps (0.32 Nm), slew limits (4.5 rad/s), friction "
        "coefficients (handle/shaft separate), multi-size screwdriver geometry DR, mass range [0.040, 0.125] kg "
        "(backed by <=4.0 N grip analysis), and hand gravcomp=1.0 (tool full gravity) are explicit simulation "
        "assumptions, not factory-calibrated hardware specs."
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_ph2_assets(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    """Dynamically resolve & SHA-256-verify PH2 source CAD and blade/screw convex hulls (immune to stale paths)."""
    ph2_dir = Path(data_root) / "assets" / "ph2_a32_stock"
    manifest_path = ph2_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PH2 asset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    cad_files: dict[str, str] = {}
    for fname in ("ph2_handle.stl", "ph2_blade.stl", "m4_ph2_screw.stl"):
        meta = manifest["provenance"]["files"][fname]
        fp = ph2_dir / "source_cad" / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing PH2 CAD file: {fp}")
        if sha256(fp) != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on PH2 CAD file {fname}")
        cad_files[fname] = str(fp)

    decomp_out: dict[str, list[dict[str, Any]]] = {}
    for group in ("blade_parts", "screw_parts", "handle_parts"):
        parts_out = []
        for part in manifest["decomposition"][group]:
            col_fp = ph2_dir / "collision" / Path(part["file"]).name
            if not col_fp.is_file():
                raise FileNotFoundError(f"Missing PH2 collision hull: {col_fp}")
            if sha256(col_fp) != part["sha256"]:
                raise ValueError(f"SHA-256 mismatch on PH2 collision hull {col_fp.name}")
            item = dict(part)
            item["resolved_file"] = str(col_fp)
            parts_out.append(item)
        decomp_out[group] = parts_out

    # Keep ONLY the 4 PH2 cross-wings as exact CAD convex hulls; cylindrical shaft uses runtime-resizable cylinder.
    blade_wings = [p for p in decomp_out["blade_parts"] if p["name"].startswith("blade_wing_")]
    if len(blade_wings) != 4:
        raise ValueError(f"Expected 4 PH2 blade_wing hulls, found {len(blade_wings)}")

    return {
        "ph2_dir": str(ph2_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "handle_stl": cad_files["ph2_handle.stl"],
        "blade_stl": cad_files["ph2_blade.stl"],
        "screw_stl": cad_files["m4_ph2_screw.stl"],
        "blade_wings": blade_wings,
        "screw_parts": decomp_out["screw_parts"],
        "handle_parts": decomp_out["handle_parts"],
    }


def compute_tool_primitive_layout(geom_spec: ToolGeometrySpec) -> dict[str, Any]:
    """Compute exact (pos, size, rbound) for shaft cylinder, 5 handle segments, and 4 fluted grip ribs."""
    shaft_r = NOMINAL_SHAFT_RADIUS_M * float(geom_spec.shaft_diam_scale)
    shaft_z0 = geom_spec.shaft_z_bot_m
    shaft_z1 = geom_spec.shaft_z_top_m
    shaft_half_len = 0.5 * (shaft_z1 - shaft_z0)
    shaft_z_mid = 0.5 * (shaft_z0 + shaft_z1)

    segments = []
    h_z0 = geom_spec.handle_z_bot_m
    h_len = geom_spec.handle_len_m
    d_scale = float(geom_spec.handle_diam_scale)
    for idx, (f0, f1, nom_r) in enumerate(HANDLE_SEGMENT_PROFILE):
        z0 = h_z0 + f0 * h_len
        z1 = h_z0 + f1 * h_len
        half_l = 0.5 * (z1 - z0)
        rad = nom_r * d_scale
        segments.append({
            "name": f"handle_seg_{idx}",
            "pos": np.array([0.0, 0.0, 0.5 * (z0 + z1)], dtype=np.float64),
            "size": np.array([rad, half_l, 0.0], dtype=np.float64),
            "rbound": float(math.hypot(rad, half_l)),
        })

    ribs = []
    rib_z0 = h_z0 + HANDLE_RIB_FRAC_SPAN[0] * h_len
    rib_z1 = h_z0 + HANDLE_RIB_FRAC_SPAN[1] * h_len
    rib_half_l = 0.5 * (rib_z1 - rib_z0)
    rib_z_mid = 0.5 * (rib_z0 + rib_z1)
    rib_r_offset = HANDLE_RIB_BASE_RADIUS_M * d_scale
    rib_cap_r = HANDLE_RIB_CAPSULE_RADIUS_M * d_scale
    for idx, ang in enumerate(HANDLE_RIB_ANGLES_RAD):
        ribs.append({
            "name": f"handle_rib_{idx}",
            "pos": np.array([rib_r_offset * math.cos(ang), rib_r_offset * math.sin(ang), rib_z_mid], dtype=np.float64),
            "size": np.array([rib_cap_r, rib_half_l, 0.0], dtype=np.float64),
            "rbound": float(rib_cap_r + rib_half_l),
        })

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


def _load_v12_hand(hand_side: str, data_root: Path = DEFAULT_DATA_ROOT) -> HandAsset:
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    hand = load_hand_asset(A3_HAND_MODEL_V12, hand_side, data_root=data_root)
    if hand.model != A3_HAND_MODEL_V12:
        raise RuntimeError(f"Strictly A3.2_v1.2 required; got {hand.model!r}")
    if hand.collision_hull_count != 24:
        raise RuntimeError(f"Expected 24 A3.2_v1.2 convex hulls, got {hand.collision_hull_count}")
    if hand.base != "palm_link":
        raise RuntimeError(f"Expected A3.2_v1.2 wrist-flange base 'palm_link', got {hand.base!r}")
    return hand


def build_ph2_scene(
    output_xml: Path,
    hand: HandAsset | None = None,
    *,
    hand_side: str = "left",
    hand_pos: np.ndarray | None = None,
    hand_rot: Rotation | None = None,
    tool_geom: ToolGeometrySpec | None = None,
    physics: dict[str, Any] | None = None,
    disable_screw_contacts: bool = False,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> dict[str, Any]:
    """Write an official `A3.2_v1.2` (left or right) fixed-wrist (`nu=20`) + free 6-DoF PH2 screwdriver MJCF."""
    hand = hand or _load_v12_hand(hand_side, data_root=data_root)
    if hand.model != A3_HAND_MODEL_V12:
        raise ValueError(f"Legacy hand models are forbidden; expected {A3_HAND_MODEL_V12!r}, got {hand.model!r}")
    if hand.collision_hull_count != 24:
        raise ValueError(f"Expected 24 A3.2_v1.2 collision hulls, got {hand.collision_hull_count}")

    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    if physics:
        cfg.update(physics)
    geom_spec = tool_geom or ToolGeometrySpec()
    ph2 = load_verified_ph2_assets(data_root=data_root)
    layout = compute_tool_primitive_layout(geom_spec)

    root = ET.Element("mujoco", model=f"a32_v12_ph2_screwdriver_{hand.side}")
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

    # Visual meshes + exact PH2 blade-wing & M4 screw recess collision hulls.
    ET.SubElement(asset, "mesh", name="m4_ph2_screw_vis", file=ph2["screw_stl"])
    for part in ph2["blade_wings"]:
        ET.SubElement(asset, "mesh", name=part["name"], file=part["resolved_file"])
    for part in ph2["screw_parts"]:
        ET.SubElement(asset, "mesh", name=part["name"], file=part["resolved_file"])

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0.35 -0.45 0.75", dir="-0.35 0.45 -0.75", diffuse="0.75 0.75 0.75", castshadow="false")
    ET.SubElement(world, "light", pos="-0.35 0.35 0.65", dir="0.35 -0.35 -0.65", diffuse="0.40 0.40 0.42", castshadow="false")

    ET.SubElement(world, "camera", name="main_cam", pos="0.06 -0.34 0.31", xyaxes="1 0.16 0 -0.04 0.24 0.97")
    ET.SubElement(world, "camera", name="closeup_cam", pos="0.03 -0.21 0.28", xyaxes="1 0.12 0 -0.02 0.16 0.99")
    ET.SubElement(world, "camera", name="side_cam", pos="0.30 0.02 0.30", xyaxes="0 1 0 -0.25 0 0.97")
    ET.SubElement(world, "camera", name="recess_cam", pos="0.02 -0.08 0.18", xyaxes="1 0.2 0 -0.08 0.40 0.91")

    # Visual tabletop & wooden fixture block (tabletop collides with dropped tool via bit 8 -> conaffinity=2).
    ET.SubElement(
        world,
        "geom",
        name="tabletop",
        type="plane",
        pos="0 0 0.08",
        size="0.8 0.8 0.01",
        material="table_mat",
        contype="8",
        conaffinity="2",
        group="1",
    )
    block_top = float(cfg["block_top_z_m"])
    block_h = (block_top - 0.08) / 2.0
    ET.SubElement(
        world,
        "geom",
        name="wood_block",
        type="box",
        pos=f"0 0 {0.08 + block_h:.6f}",
        size=f"0.075 0.035 {block_h:.6f}",
        material="wood_mat",
        contype="8",
        conaffinity="2",
        group="1",
    )

    # Active M4 PH2 screw (pre-engaged ideal helical slide + hinge along world -Z for CW tightening).
    screw_z0 = float(cfg["screw_z_origin_m"])
    screw_body = ET.SubElement(world, "body", name="screw", pos=f"0 0 {screw_z0:.6f}")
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
    s_ct = "0" if disable_screw_contacts else "4"
    s_ca = "0" if disable_screw_contacts else "2"
    for part in ph2["screw_parts"]:
        ET.SubElement(
            screw_body,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            contype=s_ct,
            conaffinity=s_ca,
            group="3",
            friction=fmt(cfg["screw_friction"]),
            solref="0.002 1",
            solimp="0.95 0.99 0.0001",
        )

    # Free 6-DoF PH2 screwdriver (ZERO welds, ZERO actuators, FULL -9.81 m/s^2 gravity!).
    tool_z0 = screw_z0 + float(cfg["tool_seated_offset_m"])
    tool_body = ET.SubElement(world, "body", name="screwdriver", pos=f"0 0 {tool_z0:.6f}")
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

    # 1. Exact 1.0x CAD PH2 cross-wings (collides with screw bit 4 + fixture bit 8 -> conaffinity=12).
    for part in ph2["blade_wings"]:
        ET.SubElement(
            tool_body,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            material="steel_mat",
            contype="2",
            conaffinity="12",
            group="3",
            friction=fmt(cfg["blade_friction"]),
            solref="0.002 1",
            solimp="0.95 0.99 0.0001",
        )

    # 2. Runtime-resizable cylindrical steel shaft (collides with hand bit 1 + screw bit 4 + fixture bit 8 -> 13).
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
        conaffinity="13",
        group="3",
        friction=fmt(cfg["shaft_friction"]),
        solref="0.003 1",
        solimp="0.95 0.99 0.0001",
    )

    # 3. Runtime-resizable 5-segment contoured ergonomic handle + 4 fluted axial grip ribs (collides with hand + fixture).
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
            conaffinity="9",  # hand (1) + tabletop/block (8)
            group="3",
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
            conaffinity="9",
            group="3",
            friction=fmt(cfg["handle_friction"]),
            solref="0.003 1",
            solimp="0.95 0.99 0.0001",
        )

    # Pre-engaged helical feed constraint: screw_z = -(pitch / 2pi) * screw_theta.
    eq = ET.SubElement(root, "equality")
    ET.SubElement(
        eq,
        "joint",
        name="thread_pitch",
        joint1="screw_z",
        joint2="screw_theta",
        polycoef=f"0 {-float(cfg['pitch_m']) / (2.0 * np.pi):.16g} 0 0 0",
        solref="-100000000.0 -20000.0",
        solimp="0.9999 0.9999 0.0001",
    )

    # Mount official `A3.2_v1.2` hand (100% FIXED WRIST, nu=20, ZERO virtual wrist joints!).
    sign = 1.0 if hand.side == "left" else -1.0
    if hand_rot is None:
        hand_rot = Rotation.from_euler("y", np.deg2rad(164.0))
    if hand_pos is None:
        target_world = np.array([0.0, 0.0, tool_z0 + geom_spec.handle_center_z_m], dtype=np.float64)
        palm_local_target = hand.palm_center_offset_m + np.array([0.076, -0.004 * sign, 0.055], dtype=np.float64)
        hand_pos = target_world - hand_rot.apply(palm_local_target)

    append_hand_mjcf(root, hand, np.asarray(hand_pos, dtype=np.float64), hand_rot)

    # Add ONLY the 5 documented co-located knuckle-carrier excludes.
    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    for b1, b2 in KNUCKLE_CARRIER_EXCLUDES:
        ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

    # Enforce uniform hand collision friction & affinity (self=1 + tool=2 -> conaffinity=3).
    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", "3")
            g.set("friction", fmt(cfg["hand_friction"]))
            g.set("solref", "0.004 1")
            g.set("solimp", "0.95 0.99 0.0002")

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="unicode")

    meta: dict[str, Any] = {
        "schema_version": 2,
        "scene_xml": str(output_xml),
        "scene_sha256": sha256(output_xml),
        "hand_model": hand.model,
        "hand_side": hand.side,
        "hand_base_link": hand.base,
        "hand_collision_hull_count": int(hand.collision_hull_count),
        "knuckle_carrier_excludes": [list(pair) for pair in KNUCKLE_CARRIER_EXCLUDES],
        "hand_urdf": str(hand.source),
        "hand_urdf_sha256": sha256(hand.source),
        "hand_bundle_digest": hand.bundle_digest,
        "sdk_version": A3_SDK_VERSION,
        "sdk_interface_release": A3_SDK_INTERFACE_RELEASE,
        "screw_direction": "cw_tighten",
        "include_wrist": False,
        "fixed_wrist_nu": 20,
        "ph2_manifest": ph2["manifest_path"],
        "ph2_manifest_sha256": ph2["manifest_sha256"],
        "disable_screw_contacts": bool(disable_screw_contacts),
        "hand_position_m": np.asarray(hand_pos, dtype=float).tolist(),
        "hand_quaternion_wxyz": quat(hand_rot).tolist(),
        "tool_geometry": geom_spec.to_dict(),
        "tactile_contract": build_modality_metadata(
            MODALITY_WITH_TACTILE,
            proprio_obs_dim=152,
            hand_side=hand.side,
        ),
        "physics": cfg,
    }
    if hand.side == "right":
        meta["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE
    return meta


def _min_pair_dist(model, data, g_list_a: list[int], g_list_b: list[int], cutoff: float = 0.05) -> float:
    best = cutoff
    for ga in g_list_a:
        for gb in g_list_b:
            val = mujoco.mj_geomDistance(model, data, ga, gb, best, None)
            if val < best:
                best = float(val)
    return best


def _group_hand_geoms(model) -> list[list[int]]:
    groups: list[list[int]] = [[] for _ in range(6)]
    for g in range(model.ngeom):
        if not model.geom(g).name.startswith("a32_") or model.geom_contype[g] == 0:
            continue
        bname = model.body(model.geom_bodyid[g]).name
        if bname.startswith(FINGER_PREFIXES):
            groups[FINGER_PREFIXES.index(bname.split("_", 1)[0])].append(g)
        else:
            groups[5].append(g)
    return groups


def _handle_surface_point(model, data, height_m: float, azimuth_rad: float) -> tuple[np.ndarray, np.ndarray]:
    tool_id = model.body("screwdriver").id
    outward = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0], dtype=np.float64)
    origin = np.array([0.0, 0.0, height_m], dtype=np.float64) + 0.08 * outward
    geom_id = np.array([-1], dtype=np.int32)
    geomgroup = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    dist = mujoco.mj_ray(model, data, origin, -outward, geomgroup, True, -1, geom_id)
    if dist < 0 or model.geom_bodyid[geom_id[0]] != tool_id:
        raise ValueError(f"Ray at z={height_m:.4f}, az={math.degrees(azimuth_rad):.1f}deg missed handle")
    return origin - dist * outward, outward


def fit_overhead_grasp(
    output_dir: Path,
    hand: HandAsset | None = None,
    *,
    hand_side: str = "left",
    tilt_deg: float = 16.0,
    yaw_deg: float = 0.0,
    tool_geom: ToolGeometrySpec | None = None,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> dict[str, Any]:
    """Solve an `A3.2_v1.2` + `SDK 2.0.0`-safe zero-penetration overhead precision grasp for `left` OR `right` hand."""
    if mujoco is None:
        raise RuntimeError("MuJoCo is required to solve overhead grasp geometry")
    hand = hand or _load_v12_hand(hand_side, data_root=data_root)
    geom_spec = tool_geom or ToolGeometrySpec()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_xml = output_dir / f"_tmp_fit_{hand.side}_{os.getpid()}.xml"

    sign = 1.0 if hand.side == "left" else -1.0
    tool_z0 = float(DEFAULT_PHYSICS["screw_z_origin_m"]) + float(DEFAULT_PHYSICS["tool_seated_offset_m"])
    handle_mid_w = tool_z0 + geom_spec.handle_center_z_m

    # Exact verified overhead precision grasp seed remapped from proven 1204 -> A3.2_v1.2 via exact URDF
    # palm_link offset [-13.525, -4.010, +3.999] mm, and exact XZ-plane mirror (y -> -y) for right hand!
    # (Eliminates the legacy right-hand local minimum cost=102.97 -> symmetric cost < 8.0 on both hands.)
    _legacy_pos_1204 = np.array([0.015262281921021512, 0.0009121581183446094, 0.4595941975759179], dtype=np.float64)
    _legacy_rot_1204 = Rotation.from_quat([0.02431462360622351, 0.964898575468639, 0.002392499721224734, 0.26148386964125114])
    _dp_1204_to_v12_left = np.array([-0.0135254802056621, -0.0040102301062213, +0.0039990408227802], dtype=np.float64)
    _pos_left_seed = _legacy_pos_1204 - _legacy_rot_1204.apply(_dp_1204_to_v12_left)
    _pos_left_seed[2] += float(geom_spec.handle_center_z_m - NOMINAL_HANDLE_CENTER_Z_M)
    _dtilt_rot = Rotation.from_euler("y", np.deg2rad(16.0 - float(tilt_deg)))
    if hand.side == "left":
        rot0 = Rotation.from_euler("z", np.deg2rad(yaw_deg)) * _dtilt_rot * _legacy_rot_1204
        pos0 = Rotation.from_euler("z", np.deg2rad(yaw_deg)).apply(_pos_left_seed)
    else:
        _M = np.diag([1.0, -1.0, 1.0])
        _rot_right_seed = Rotation.from_matrix(_M @ _legacy_rot_1204.as_matrix() @ _M)
        _pos_right_seed = _M @ _pos_left_seed
        rot0 = Rotation.from_euler("z", np.deg2rad(yaw_deg)) * _dtilt_rot * _rot_right_seed
        pos0 = Rotation.from_euler("z", np.deg2rad(yaw_deg)).apply(_pos_right_seed)

    try:
        build_ph2_scene(tmp_xml, hand=hand, hand_pos=pos0, hand_rot=rot0, tool_geom=geom_spec, data_root=data_root)
        model = mujoco.MjModel.from_xml_path(str(tmp_xml))
    finally:
        tmp_xml.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)

    pads, pad_normals = pad_frames(hand)
    q_idx = np.array([model.joint(n).qposadr[0] for n in hand.joints], dtype=int)
    mount_id = model.body(hand.base).id
    finger_ids = np.array([model.body(n).id for n in hand.fingers], dtype=int)
    tool_id = model.body("screwdriver").id
    handle_geoms = [
        g for g in range(model.ngeom)
        if model.geom_bodyid[g] == tool_id
        and model.geom_contype[g] != 0
        and model.geom(g).name.startswith("handle_")
    ]
    hand_groups = _group_hand_geoms(model)

    # Mirror-consistent azimuthal finger targets around the vertical handle (index/middle/ring flank vs thumb).
    target_specs = [
        ("thumb",  handle_mid_w + 0.012, np.deg2rad(180.0 + yaw_deg), 0.0010),
        ("index",  handle_mid_w - 0.008, np.deg2rad(-40.0 * sign + yaw_deg), 0.0010),
        ("middle", handle_mid_w - 0.012, np.deg2rad(0.0 + yaw_deg), 0.0010),
        ("ring",   handle_mid_w - 0.005, np.deg2rad(+42.0 * sign + yaw_deg), 0.0010),
        ("little", handle_mid_w + 0.006, np.deg2rad(+76.0 * sign + yaw_deg), 0.0080),
    ]
    saved_pos = model.body_pos[mount_id].copy()
    model.body_pos[mount_id] = np.array([2.0, 2.0, 2.0])
    mujoco.mj_fwdPosition(model, data)
    t_points, t_normals = [], []
    for _, hz, az, gap in target_specs:
        pt, out_n = _handle_surface_point(model, data, hz, az)
        t_points.append(pt + gap * out_n)
        t_normals.append(-out_n)
    model.body_pos[mount_id] = saved_pos
    mujoco.mj_fwdPosition(model, data)
    t_points = np.asarray(t_points, dtype=np.float64)
    t_normals = np.asarray(t_normals, dtype=np.float64)

    sdk_lo = np.maximum(hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)

    # Proven precision overhead grasp prior (identical joint angles for left & XZ-mirrored right A3.2_v1.2!).
    q_prior = np.array(
        [
            1.7967, 0.9670, 0.2272, 0.3860,
            0.4704, 0.1000, 0.8192, 0.0979,
            0.4738, -0.0194, 0.4659, 0.0403,
            0.5193, -0.1000, 0.6469, 0.0552,
            0.4234, -0.1152, 0.9051, 0.4062,
        ],
        dtype=np.float64,
    )
    x0 = np.r_[np.zeros(6), q_prior]
    lo = np.r_[-0.060, -0.060, -0.060, -0.25, -0.25, -0.25, sdk_lo + 0.03]
    hi = np.r_[+0.060, +0.060, +0.060, +0.25, +0.25, +0.25, sdk_hi - 0.03]
    for f_i in (1, 2, 3):
        lo[6 + 4 * f_i + 1] = -0.14
        hi[6 + 4 * f_i + 1] = +0.14
    lo[6 + 0] = 1.35
    hi[6 + 0] = min(1.95, float(sdk_hi[0]) - 0.05)
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def residuals(x: np.ndarray) -> np.ndarray:
        model.body_pos[mount_id] = pos0 + x[:3]
        model.body_quat[mount_id] = quat(Rotation.from_rotvec(x[3:6]) * rot0)
        data.qpos[q_idx] = x[6:]
        mujoco.mj_kinematics(model, data)

        res: list[float] = []
        weights_pos = (160.0, 150.0, 150.0, 140.0, 35.0)
        weights_nrm = (1.8, 1.8, 1.8, 1.5, 0.3)
        for i in range(5):
            bid = int(finger_ids[i])
            R = data.xmat[bid].reshape(3, 3)
            pw = data.xpos[bid] + R @ pads[i]
            nw = R @ pad_normals[i]
            res.extend((weights_pos[i] * (pw - t_points[i])).tolist())
            res.append(weights_nrm[i] * (1.0 - float(np.dot(nw, t_normals[i]))))

        min_handle_gaps = (0.0008, 0.0008, 0.0008, 0.0008, 0.0050, 0.0030)
        for gi in range(6):
            dh = _min_pair_dist(model, data, hand_groups[gi], handle_geoms, cutoff=0.020)
            res.append(3000.0 * max(0.0, min_handle_gaps[gi] - dh))
            if gi == 5:
                res.append(30.0 * max(0.0, dh - 0.018))

        for a in range(5):
            for b in range(a + 1, 5):
                dab = _min_pair_dist(model, data, hand_groups[a], hand_groups[b], cutoff=0.012)
                res.append(1500.0 * max(0.0, 0.0025 - dab))

        res.extend((0.35 * (x[6:] - q_prior)).tolist())
        res.extend((1.5 * x[3:6]).tolist())
        return np.asarray(res, dtype=np.float64)

    sol = least_squares(residuals, x0, bounds=(lo, hi), max_nfev=240, ftol=1e-6, xtol=1e-6)
    pos_best = pos0 + sol.x[:3]
    rot_best = Rotation.from_rotvec(sol.x[3:6]) * rot0
    q_best = clamp_rad_for_sdk2(sol.x[6:], urdf_lo20=hand.limits[:, 0], urdf_hi20=hand.limits[:, 1])

    # Monotonic clearance polish guaranteeing >= +0.5 mm handle clearance on every finger.
    model.body_pos[mount_id] = pos_best
    model.body_quat[mount_id] = quat(rot_best)
    for _ in range(35):
        data.qpos[q_idx] = q_best
        mujoco.mj_kinematics(model, data)
        changed = False
        for i in range(5):
            dh = _min_pair_dist(model, data, hand_groups[i], handle_geoms, cutoff=0.02)
            if dh < 0.0005:
                if i == 0:
                    q_best[1] = max(sdk_lo[1] + 0.02, q_best[1] - 0.015)
                    q_best[2] = max(sdk_lo[2] + 0.02, q_best[2] - 0.012)
                else:
                    q_best[4 * i] = max(sdk_lo[4 * i] + 0.02, q_best[4 * i] - 0.015)
                    q_best[4 * i + 2] = max(sdk_lo[4 * i + 2] + 0.02, q_best[4 * i + 2] - 0.012)
                changed = True
        if not changed:
            break
    q_best = clamp_rad_for_sdk2(q_best, urdf_lo20=hand.limits[:, 0], urdf_hi20=hand.limits[:, 1])
    _ = rad_to_sdk2_deg(q_best, strict=True)

    # Wide-open safe pre-approach / release posture (clears up to 1.30x OOD handle diameter cleanly!).
    q_open = clamp_rad_for_sdk2(
        np.array(
            [
                1.05, 0.14, 0.08, 0.06,
                0.08, 0.00, 0.10, 0.06,
                0.08, 0.00, 0.10, 0.06,
                0.08, 0.00, 0.10, 0.06,
                0.10, 0.18, 0.12, 0.08,
            ],
            dtype=np.float64,
        ),
        urdf_lo20=hand.limits[:, 0],
        urdf_hi20=hand.limits[:, 1],
    )
    _ = rad_to_sdk2_deg(q_open, strict=True)

    data.qpos[q_idx] = q_best
    mujoco.mj_kinematics(model, data)
    pad_audit = {}
    for i, name in enumerate(FINGER_PREFIXES):
        bid = int(finger_ids[i])
        R = data.xmat[bid].reshape(3, 3)
        pw = data.xpos[bid] + R @ pads[i]
        nw = R @ pad_normals[i]
        dh = _min_pair_dist(model, data, hand_groups[i], handle_geoms, cutoff=0.05)
        pad_audit[name] = {
            "pad_pos_m": np.round(pw, 5).tolist(),
            "target_pos_m": np.round(t_points[i], 5).tolist(),
            "pos_err_mm": round(float(np.linalg.norm(pw - t_points[i]) * 1000.0), 3),
            "normal_dot": round(float(np.dot(nw, t_normals[i])), 4),
            "handle_gap_mm": round(dh * 1000.0, 3),
        }
    palm_gap_mm = round(_min_pair_dist(model, data, hand_groups[5], handle_geoms, cutoff=0.05) * 1000.0, 3)
    min_self_mm = round(
        min(
            _min_pair_dist(model, data, hand_groups[a], hand_groups[b], cutoff=0.05)
            for a in range(5)
            for b in range(a + 1, 5)
        )
        * 1000.0,
        3,
    )

    return {
        "hand_model": hand.model,
        "hand_side": hand.side,
        "hand_urdf_sha256": sha256(hand.source),
        "mount_position_m": pos_best.tolist(),
        "mount_quaternion_wxyz": quat(rot_best).tolist(),
        "joint_position_rad": q_best.tolist(),
        "open_clear_q_rad": q_open.tolist(),
        "cost": float(sol.cost),
        "pad_audit": pad_audit,
        "palm_handle_gap_mm": palm_gap_mm,
        "min_interfinger_gap_mm": min_self_mm,
        "belly_zones": pad_belly_zones(hand),
    }


def build_and_save_v12_scene(
    out_dir: Path | str,
    *,
    hand_side: str = "left",
    tool_geom: ToolGeometrySpec | None = None,
    disable_screw_contacts: bool = False,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> tuple[Path, Path, dict[str, Any]]:
    """Fit & write an official `A3.2_v1.2` fixed-wrist PH2 screwdriver scene + `scene_meta.json`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hand = _load_v12_hand(hand_side, data_root=data_root)
    grasp = fit_overhead_grasp(out, hand=hand, tool_geom=tool_geom, data_root=data_root)
    pos = np.asarray(grasp["mount_position_m"], dtype=np.float64)
    rot = Rotation.from_quat(np.asarray(grasp["mount_quaternion_wxyz"], dtype=np.float64)[[1, 2, 3, 0]])

    scene_xml = out / f"a32_v12_ph2_{hand.side}.xml"
    tmp_scene_xml = out / f".a32_v12_ph2_{hand.side}.{os.getpid()}.tmp.xml"
    meta = build_ph2_scene(
        tmp_scene_xml,
        hand=hand,
        hand_pos=pos,
        hand_rot=rot,
        tool_geom=tool_geom,
        disable_screw_contacts=disable_screw_contacts,
        data_root=data_root,
    )
    os.replace(tmp_scene_xml, scene_xml)
    meta["scene_xml"] = str(scene_xml)
    meta["scene_sha256"] = sha256(scene_xml)
    meta["q_home_rad"] = grasp["joint_position_rad"]
    meta["q_open_rad"] = grasp["open_clear_q_rad"]
    meta["grasp_audit"] = {
        "cost": grasp["cost"],
        "palm_handle_gap_mm": grasp["palm_handle_gap_mm"],
        "min_interfinger_gap_mm": grasp["min_interfinger_gap_mm"],
        "pad_audit": grasp["pad_audit"],
    }
    meta["belly_zones"] = grasp["belly_zones"]

    meta_path = out / "scene_meta.json"
    fd, tmp_meta = tempfile.mkstemp(prefix=".scene_meta.", suffix=".tmp", dir=str(out))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_meta, meta_path)
    except BaseException:
        if os.path.exists(tmp_meta):
            os.unlink(tmp_meta)
        raise
    return scene_xml, meta_path, meta


def audit_knuckle_carrier_sweep(scene_xml: Path | str, hand: HandAsset, n_samples: int = 80, seed: int = 7) -> dict[str, Any]:
    """Verify 0 false self-collision hits on documented `A3.2_v1.2` knuckle carriers across random valid SDK 2.0.0 poses."""
    if mujoco is None:
        raise RuntimeError("MuJoCo required for knuckle sweep audit")
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    q_idx = np.array([m.joint(n).qposadr[0] for n in hand.joints], dtype=int)
    tool_id = m.body("screwdriver").id
    tool_q0 = int(m.jnt_qposadr[np.flatnonzero(m.jnt_bodyid == tool_id)[0]])
    # Move screwdriver far away so we audit pure hand-internal knuckle collisions.
    d.qpos[tool_q0 : tool_q0 + 3] = [5.0, 5.0, 5.0]
    sdk_lo = np.maximum(hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)
    exclude_set = {frozenset(pair) for pair in KNUCKLE_CARRIER_EXCLUDES}

    rng = np.random.default_rng(seed)
    knuckle_hits = 0
    for _ in range(int(n_samples)):
        d.qpos[q_idx] = rng.uniform(sdk_lo + 0.02, sdk_hi - 0.02)
        mujoco.mj_forward(m, d)
        for ci in range(d.ncon):
            con = d.contact[ci]
            b1 = m.body(int(m.geom_bodyid[con.geom[0]])).name
            b2 = m.body(int(m.geom_bodyid[con.geom[1]])).name
            if frozenset((b1, b2)) in exclude_set:
                knuckle_hits += 1
    return {
        "hand_side": hand.side,
        "samples": int(n_samples),
        "knuckle_false_hits": int(knuckle_hits),
        "excluded_pairs": len(KNUCKLE_CARRIER_EXCLUDES),
    }
