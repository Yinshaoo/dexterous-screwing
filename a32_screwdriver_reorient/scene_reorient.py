"""Newton 1.9 / SolverMuJoCo scene builder & physics environment for Demo 1 (PH2 screwdriver pickup -> in-hand reorientation).

Directly integrates:
  - Official `A3.2_v1.2` (`left` & `right`, wrist-flange `palm_link`, 24 convex hulls/hand) via `a32_knob_sim2real.hand_v12`
    (zero dependency on `robot_sim`).
  - `A3 C++ Control SDK 2.0.0` strict rotary limits, degree conversion, and dual-hand chirality contract via
    `a32_knob_sim2real.sdk_v2`.
  - Verified free 6-DoF PH2 Phillips screwdriver CAD & 12 convex hulls (7 handle + 5 blade) resolved dynamically
    under `${DATA_ROOT}/assets/ph2_a32_stock/collision/` with SHA-256 verification.

Strict physical anti-cheat contracts enforced at build and runtime:
  - Free 6-DoF screwdriver (`freejoint`): ZERO hand-tool welds, ZERO tool actuators, `qfrc_applied == 0`, `xfrc_applied == 0`.
  - Hand self-collision and all 24 `A3.2_v1.2` convex collision hulls (including fingernails/dorsal shells) kept intact,
    `rigid_gap = 0.0`.
  - Zero `wrist_yaw` anywhere in the MJCF:
      * Stage 1 (`include_stage1_wrist=True`): `nu == 22` (`20` hand joints + bounded `wrist_z` lift & `wrist_pitch`).
      * Stage 2 (`include_stage1_wrist=False` or Stage 2 wrist-lock): `nu == 20` (100% fixed-wrist fingers-only pivot).
  - Runtime CoM DR `[115, 145] mm` spans the bistable `126.09 mm` front-bulge resting pivot cleanly via `mj_model.body_ipos`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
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
    load_hand_from_scene_meta,
    named_index,
    pad_belly_zones,
    pad_frames,
    quat,
)
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    VALID_HAND_SIDES,
    assert_no_chiral_mirror_fabrication,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)

try:
    import mujoco
except ImportError:  # pragma: no cover - optional for pure-NumPy unit tests
    mujoco = None

try:
    import newton
except ImportError:  # pragma: no cover - optional for pure-NumPy unit tests
    newton = None


STAGE1_WRIST_JOINTS: tuple[str, ...] = ("wrist_z", "wrist_pitch")
FINGER_PREFIXES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

# Explicit knuckle-carrier exclusion (ONLY the 5 co-located 2-axis carrier-bridged knuckle pairs,
# matching `a32_knob_sim2real/scene_sim2real.py`). All finger-to-finger and fingernail collisions remain intact.
KNUCKLE_CARRIER_EXCLUDES: tuple[tuple[str, str], ...] = (
    ("palm_link", "thumb_metacarpal_link"),
    ("palm_link", "index_proximal_phalanx_link"),
    ("palm_link", "middle_proximal_phalanx_link"),
    ("palm_link", "ring_proximal_phalanx_link"),
    ("palm_link", "little_proximal_phalanx_link"),
)

# Nominal PH2 geometric anchors (verified from `ph2_a32_stock/manifest.json` CAD decomposition).
PH2_NOM_COLLAR_Z_M: float = 0.0980
PH2_NOM_HANDLE_LEN_M: float = 0.1070
PH2_NOM_BLADE_LEN_M: float = 0.0999
PH2_NOM_WAIST_Z_M: float = 0.1460
PH2_NOM_BUTT_Z_M: float = 0.2050
PH2_NOM_BLADE_TIP_Z_M: float = 0.0014
PH2_NOM_FRONT_BULGE_PIVOT_Z_M: float = 0.12609
PH2_NOM_COM_Z_M: float = 0.1309
PH2_NOM_FLAT_REST_RY_M: float = 0.017263
PH2_NOM_MASS_KG: float = 0.065
PH2_NOM_DIAGINERTIA_KG_M2: tuple[float, float, float] = (1.55e-4, 1.55e-4, 8.0e-6)

# CoM DR range spanning the verified 126.09 mm bistable front-bulge resting pivot (widened & scaled per tool variant).
COM_Z_DR_RANGE_M: tuple[float, float] = (0.110, 0.150)
COM_OFFSET_FROM_PIVOT_DR_RANGE_M: tuple[float, float] = (-0.016, 0.024)

# Bounded Stage 1 lift (+265 mm within 300 mm bound) ensures >= 46 mm blade-tip clearance even on OOD 1.38x long blades.
STAGE1_LIFT_Z_M: float = 0.265
STAGE1_PITCH_DELTA_RAD: float = math.radians(36.0)  # 66 deg tabletop approach -> 30 deg operating tilt

# Comprehensive screwdriver geometry & physical DR bounds (verified collision-free on left & right A3.2_v1.2 hands).
TOOL_GEOMETRY_DR_RANGES: dict[str, tuple[float, float]] = {
    "handle_diam_scale": (0.75, 1.30),
    "handle_len_scale": (0.80, 1.25),
    "blade_diam_scale": (0.75, 1.35),
    "blade_len_scale": (0.75, 1.35),
    "mass_kg": (0.040, 0.140),
    "com_offset_from_pivot_m": COM_OFFSET_FROM_PIVOT_DR_RANGE_M,
    "inertia_jitter": (0.85, 1.15),
    "handle_friction_scale": (0.55, 1.45),
    "blade_friction_scale": (0.55, 1.90),
    "hand_friction_scale": (0.65, 1.35),
    "table_friction_scale": (0.55, 1.65),
}


@dataclass(frozen=True)
class ToolGeometrySpec:
    """Continuous 4-axis screwdriver geometry parameterization anchored at blade tip z=0 and seamless collar join."""

    handle_diam_scale: float = 1.0
    handle_len_scale: float = 1.0
    blade_diam_scale: float = 1.0
    blade_len_scale: float = 1.0

    def __post_init__(self) -> None:
        for fname in ("handle_diam_scale", "handle_len_scale", "blade_diam_scale", "blade_len_scale"):
            raw = getattr(self, fname)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise TypeError(f"Invalid {fname}={raw!r} ({type(raw).__name__}); expected finite non-bool number")
            val = float(raw)
            if not math.isfinite(val) or val <= 0.1 or val > 3.0:
                raise ValueError(f"Invalid {fname}={val!r}; must be finite in (0.1, 3.0]")

    @property
    def is_nominal(self) -> bool:
        return (
            abs(self.handle_diam_scale - 1.0) < 1e-12
            and abs(self.handle_len_scale - 1.0) < 1e-12
            and abs(self.blade_diam_scale - 1.0) < 1e-12
            and abs(self.blade_len_scale - 1.0) < 1e-12
        )

    @property
    def collar_z_m(self) -> float:
        return PH2_NOM_COLLAR_Z_M * self.blade_len_scale

    @property
    def blade_tip_z_local_m(self) -> float:
        return PH2_NOM_BLADE_TIP_Z_M * self.blade_len_scale

    @property
    def waist_z_m(self) -> float:
        return self.collar_z_m + (PH2_NOM_WAIST_Z_M - PH2_NOM_COLLAR_Z_M) * self.handle_len_scale

    @property
    def butt_z_m(self) -> float:
        return self.collar_z_m + PH2_NOM_HANDLE_LEN_M * self.handle_len_scale

    @property
    def total_length_m(self) -> float:
        return self.butt_z_m

    @property
    def front_bulge_pivot_z_m(self) -> float:
        return self.collar_z_m + (PH2_NOM_FRONT_BULGE_PIVOT_Z_M - PH2_NOM_COLLAR_Z_M) * self.handle_len_scale

    @property
    def nominal_com_z_m(self) -> float:
        return self.collar_z_m + (PH2_NOM_COM_Z_M - PH2_NOM_COLLAR_Z_M) * self.handle_len_scale

    @property
    def com_z_dr_range_m(self) -> tuple[float, float]:
        piv = self.front_bulge_pivot_z_m
        lo = piv + COM_OFFSET_FROM_PIVOT_DR_RANGE_M[0] * self.handle_len_scale
        hi = piv + COM_OFFSET_FROM_PIVOT_DR_RANGE_M[1] * self.handle_len_scale
        return (lo, hi)

    @property
    def flat_rest_ry_m(self) -> float:
        return PH2_NOM_FLAT_REST_RY_M * self.handle_diam_scale

    @property
    def grip_band_mm(self) -> tuple[float, float]:
        z_lo = (self.collar_z_m + (0.132 - PH2_NOM_COLLAR_Z_M) * self.handle_len_scale) * 1000.0
        z_hi = (self.collar_z_m + (0.160 - PH2_NOM_COLLAR_Z_M) * self.handle_len_scale) * 1000.0
        return (z_lo, z_hi)

    def scaled_diaginertia(self, mass_kg: float, *, inertia_jitter: float = 1.0) -> np.ndarray:
        """Compute physically consistent diagonal inertia tensor coupled to mass and 4-axis geometry scales."""
        m_ratio = float(mass_kg) / PH2_NOM_MASS_KG
        len_ratio = self.total_length_m / PH2_NOM_BUTT_Z_M
        rad_ratio = self.handle_diam_scale
        jit = float(inertia_jitter)
        ixx0, iyy0, izz0 = PH2_NOM_DIAGINERTIA_KG_M2
        trans_scale = m_ratio * (0.85 * (len_ratio ** 2) + 0.15 * (rad_ratio ** 2)) * jit
        axial_scale = m_ratio * (rad_ratio ** 2) * jit
        diag = np.array([ixx0 * trans_scale, iyy0 * trans_scale, izz0 * axial_scale], dtype=np.float64)
        # Preserve rigid-body triangle inequality (I_xx + I_yy >= I_zz) strictly.
        if diag[2] > diag[0] + diag[1] - 1e-9:
            diag[2] = 0.95 * (diag[0] + diag[1])
        return np.maximum(diag, 1e-7)

    def to_dict(self) -> dict[str, float]:
        return {
            "handle_diam_scale": round(float(self.handle_diam_scale), 4),
            "handle_len_scale": round(float(self.handle_len_scale), 4),
            "blade_diam_scale": round(float(self.blade_diam_scale), 4),
            "blade_len_scale": round(float(self.blade_len_scale), 4),
            "total_length_mm": round(self.total_length_m * 1000.0, 2),
            "waist_z_mm": round(self.waist_z_m * 1000.0, 2),
            "front_bulge_pivot_z_mm": round(self.front_bulge_pivot_z_m * 1000.0, 2),
            "flat_rest_ry_mm": round(self.flat_rest_ry_m * 1000.0, 2),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolGeometrySpec":
        return cls(
            handle_diam_scale=float(d.get("handle_diam_scale", 1.0)),
            handle_len_scale=float(d.get("handle_len_scale", 1.0)),
            blade_diam_scale=float(d.get("blade_diam_scale", 1.0)),
            blade_len_scale=float(d.get("blade_len_scale", 1.0)),
        )


NOMINAL_TOOL_GEOMETRY = ToolGeometrySpec()

# Canonical OOD & in-distribution evaluation buckets (small / nominal / large + unseen extreme aspect ratios).
TOOL_SIZE_EVAL_BUCKETS: dict[str, dict[str, Any]] = {
    "ood_small": {
        "category": "ood",
        "geom": ToolGeometrySpec(0.72, 0.78, 0.72, 0.72),
        "mass_kg": 0.038,
        "com_offset_from_pivot_m": 0.004,
        "handle_mu_scale": 0.85,
        "blade_mu_scale": 0.90,
        "description": "Unseen OOD compact/precision screwdriver below training lower DR edge",
    },
    "small": {
        "category": "in_dist_edge",
        "geom": ToolGeometrySpec(0.78, 0.82, 0.80, 0.80),
        "mass_kg": 0.045,
        "com_offset_from_pivot_m": 0.004,
        "handle_mu_scale": 0.85,
        "blade_mu_scale": 0.95,
        "description": "Small PH1/precision-class screwdriver inside lower DR envelope",
    },
    "nominal": {
        "category": "nominal",
        "geom": NOMINAL_TOOL_GEOMETRY,
        "mass_kg": PH2_NOM_MASS_KG,
        "com_offset_from_pivot_m": PH2_NOM_COM_Z_M - PH2_NOM_FRONT_BULGE_PIVOT_Z_M,
        "handle_mu_scale": 1.0,
        "blade_mu_scale": 1.0,
        "description": "Nominal PH2x100mm CAD reference screwdriver",
    },
    "large": {
        "category": "in_dist_edge",
        "geom": ToolGeometrySpec(1.25, 1.20, 1.30, 1.30),
        "mass_kg": 0.125,
        "com_offset_from_pivot_m": 0.006,
        "handle_mu_scale": 1.05,
        "blade_mu_scale": 1.10,
        "description": "Large heavy-duty PH3-class screwdriver inside upper DR envelope",
    },
    "ood_large": {
        "category": "ood",
        "geom": ToolGeometrySpec(1.32, 1.28, 1.38, 1.38),
        "mass_kg": 0.142,
        "com_offset_from_pivot_m": -0.006,
        "handle_mu_scale": 0.80,
        "blade_mu_scale": 0.85,
        "description": "Unseen OOD oversized blade-heavy screwdriver above training upper DR edge",
    },
    "slim_long": {
        "category": "ood_aspect",
        "geom": ToolGeometrySpec(0.76, 1.22, 0.78, 1.32),
        "mass_kg": 0.075,
        "com_offset_from_pivot_m": -0.010,
        "handle_mu_scale": 0.75,
        "blade_mu_scale": 0.80,
        "description": "Slim-handle long-shaft blade-heavy driver (unseen aspect ratio)",
    },
    "stubby_thick": {
        "category": "ood_aspect",
        "geom": ToolGeometrySpec(1.28, 0.82, 1.30, 0.78),
        "mass_kg": 0.095,
        "com_offset_from_pivot_m": 0.014,
        "handle_mu_scale": 1.15,
        "blade_mu_scale": 1.00,
        "description": "Thick-grip stubby handle-heavy driver (unseen aspect ratio)",
    },
}

# Handoff gate thresholds matching `a32_ph2_screwdriver` operating grasp & `<= 4.0 N` hardware safety.
HANDOFF_THRESHOLDS: dict[str, float] = {
    "max_axis_err_deg": 5.0,
    "grip_z_tool_min_mm": 132.0,
    "grip_z_tool_max_mm": 160.0,
    "min_belly_pad_digits": 3.0,
    "max_hold_finger_force_n": 4.0,
    "min_blade_tip_z_mm": 40.0,
    "max_tool_lin_speed_mps": 0.015,
    "max_tool_ang_speed_rps": 0.25,
}

# Explicit simulation assumptions (NOT factory-calibrated hardware parameters).
DEFAULT_PHYSICS: dict[str, Any] = {
    "physics_dt": 0.0005,              # 2 kHz physics
    "control_substeps": 40,            # 50 Hz control step (0.02 s)
    "tool_mass_kg": 0.065,             # nominal simulation assumption (DR spans 0.040..0.140 kg)
    "tool_com_local_m": [0.0, 0.0, 0.1309],
    "tool_com_z_dr_range_m": list(COM_Z_DR_RANGE_M),
    "tool_geometry_dr_ranges": {k: list(v) for k, v in TOOL_GEOMETRY_DR_RANGES.items()},
    "tool_diaginertia_kg_m2": [1.55e-4, 1.55e-4, 8.0e-6],
    "handle_friction": [1.0, 0.006, 0.0002],
    "blade_friction": [0.35, 0.001, 0.0001],
    "hand_friction": [1.0, 0.006, 0.0002],
    "table_friction": [0.55, 0.005, 0.0001],
    "hand_kp": 3.0,                    # hardware-safe compliant default targeting <= 4.0 N contact force
    "hand_kd": 0.14,
    "hand_effort_limit_nm": 0.32,
    "hand_target_rate_rad_s": 4.5,
    "stage1_wrist": {
        "joints": list(STAGE1_WRIST_JOINTS),
        "bounds_lo": [-0.020, -0.200],  # wrist_z (m), wrist_pitch (rad); strictly NO wrist_yaw!
        "bounds_hi": [0.300, 0.800],
        "rates": [0.22, 1.20],
        "kp": [2500.0, 45.0],
        "kd": [100.0, 2.5],
        "effort": [45.0, 6.0],
        "support_mass_kg": 0.05,
        "support_inertia_kg_m2": [1.0e-4, 1.0e-4, 1.0e-4],
        "lift_z_target_m": STAGE1_LIFT_Z_M,
        "pitch_target_rad": STAGE1_PITCH_DELTA_RAD,
    },
    "hand_wrist_gravcomp": 1.0,
    "parameter_status": (
        "All PD gains (kp=3.0, kd=0.14), effort caps (0.32 Nm), slew limits (4.5 rad/s), friction coefficients "
        "(handle & blade randomized independently), tool geometry DR (handle diam 0.75..1.30x, handle len 0.80..1.25x, "
        "blade diam/len 0.75..1.35x), mass DR (0.040..0.140 kg), scaled CoM DR around bistable pivot, and hand/wrist "
        "gravcomp=1.0 (while screwdriver experiences full -9.81 m/s^2 gravity) are explicit simulation assumptions, "
        "not factory-calibrated hardware specs."
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_ph2_manifest(data_root: Path = DEFAULT_DATA_ROOT) -> tuple[Path, dict[str, Any]]:
    """Load PH2 screwdriver manifest, resolving all collision OBJs dynamically and verifying SHA-256 checksums."""
    ph2_dir = Path(data_root) / "assets" / "ph2_a32_stock"
    manifest_path = ph2_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PH2 manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    for fname in ("ph2_handle.stl", "ph2_blade.stl"):
        meta = manifest["provenance"]["files"][fname]
        fp = ph2_dir / "source_cad" / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing PH2 CAD file: {fp}")
        if sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on PH2 CAD file {fname}")

    resolved_decomp: dict[str, list[dict[str, Any]]] = {}
    for group in ("handle_parts", "blade_parts"):
        parts_out = []
        for part in manifest["decomposition"][group]:
            col_fp = ph2_dir / "collision" / Path(part["file"]).name
            if not col_fp.is_file():
                raise FileNotFoundError(f"Missing PH2 collision hull: {col_fp}")
            if sha256_file(col_fp) != part["sha256"]:
                raise ValueError(f"SHA-256 mismatch on PH2 collision hull {col_fp.name}")
            item = dict(part)
            item["resolved_file"] = str(col_fp)
            parts_out.append(item)
        resolved_decomp[group] = parts_out

    return ph2_dir, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "handle_stl": str(ph2_dir / "source_cad" / "ph2_handle.stl"),
        "blade_stl": str(ph2_dir / "source_cad" / "ph2_blade.stl"),
        "handle_parts": resolved_decomp["handle_parts"],
        "blade_parts": resolved_decomp["blade_parts"],
    }


def _flat_tool_pose(
    z_offset_m: float = 0.0,
    tool_geom: ToolGeometrySpec | None = None,
) -> tuple[np.ndarray, Rotation]:
    """PH2 screwdriver lying flat on Y-side along +X with handle waist centered at x=0."""
    geom = NOMINAL_TOOL_GEOMETRY if tool_geom is None else tool_geom
    tool_rot = Rotation.from_matrix([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    x_origin = -0.145 if geom.is_nominal else -geom.waist_z_m
    z_origin = (0.01726 if geom.is_nominal else geom.flat_rest_ry_m) + float(z_offset_m)
    tool_pos = np.array([x_origin, 0.0, z_origin], dtype=np.float64)
    return tool_pos, tool_rot


def _operating_tool_pose(blade_tip_z_m: float = 0.099) -> tuple[np.ndarray, Rotation]:
    """Vertical blade-down PH2 screwdriver matching `a32_ph2_screwdriver` operating axis (local +Z -> world +Z)."""
    return np.array([0.0, 0.0, float(blade_tip_z_m)], dtype=np.float64), Rotation.identity()


def _write_scene_xml(
    output_xml: Path,
    hand: HandAsset,
    ph2_info: dict[str, Any],
    *,
    hand_pos: np.ndarray,
    hand_rot: Rotation,
    tool_pos: np.ndarray,
    tool_rot: Rotation,
    include_stage1_wrist: bool,
    cfg: dict[str, Any],
) -> None:
    """Emit complete `A3.2_v1.2` + free 6-DoF PH2 screwdriver + flat tabletop MJCF."""
    root = ET.Element("mujoco", model=f"a32_reorient_{hand.side}_{'s12' if include_stage1_wrist else 's2fixed'}")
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
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.88 0.88 0.86", rgb2="0.68 0.69 0.72", width="256", height="256")
    ET.SubElement(asset, "texture", name="table_tex", type="2d", builtin="checker", rgb1="0.22 0.23 0.25", rgb2="0.26 0.27 0.30", width="256", height="256")
    ET.SubElement(asset, "material", name="table_mat", texture="table_tex", texrepeat="8 8", reflectance="0.06")
    ET.SubElement(asset, "material", name="steel_mat", rgba="0.72 0.75 0.78 1", specular="0.7", shininess="0.7")
    ET.SubElement(asset, "material", name="handle_mat", rgba="0.16 0.17 0.19 1", specular="0.25", shininess="0.3")
    ET.SubElement(asset, "material", name="stripe_red_mat", rgba="0.85 0.14 0.14 1", specular="0.3", shininess="0.4")

    ET.SubElement(asset, "mesh", name="ph2_handle_vis", file=ph2_info["handle_stl"])
    ET.SubElement(asset, "mesh", name="ph2_blade_vis", file=ph2_info["blade_stl"])
    for group_key in ("handle_parts", "blade_parts"):
        for part in ph2_info[group_key]:
            ET.SubElement(asset, "mesh", name=part["name"], file=part["resolved_file"])

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0.35 -0.45 0.75", dir="-0.35 0.45 -0.75", diffuse="0.75 0.75 0.75", castshadow="false")
    ET.SubElement(world, "light", pos="-0.35 0.35 0.65", dir="0.35 -0.35 -0.65", diffuse="0.40 0.40 0.42", castshadow="false")

    # Flat solid tabletop at z = 0 (bit 4; collides with hand bit 1 & tool bit 2 -> conaffinity=3)
    ET.SubElement(
        world,
        "geom",
        name="tabletop",
        type="plane",
        pos="0 0 0",
        size="0.8 0.8 0.01",
        material="table_mat",
        contype="4",
        conaffinity="3",
        friction=fmt(cfg["table_friction"]),
        solref="0.003 1",
        solimp="0.95 0.99 0.0001",
    )

    # Free 6-DoF PH2 screwdriver (NO welds, NO actuators!)
    tb = ET.SubElement(world, "body", name="screwdriver", pos=fmt(tool_pos), quat=fmt(quat(tool_rot)))
    ET.SubElement(tb, "freejoint", name="screwdriver_free")
    ET.SubElement(
        tb,
        "inertial",
        pos=fmt(cfg["tool_com_local_m"]),
        mass=str(cfg["tool_mass_kg"]),
        diaginertia=fmt(cfg["tool_diaginertia_kg_m2"]),
    )
    ET.SubElement(tb, "site", name="blade_tip", pos="0 0 0.0014", size="0.001", rgba="0 1 1 0")
    ET.SubElement(tb, "site", name="handle_waist", pos="0 0 0.146", size="0.001", rgba="0 1 0 0")
    ET.SubElement(tb, "site", name="handle_butt", pos="0 0 0.205", size="0.001", rgba="1 0 0 0")
    ET.SubElement(tb, "geom", name="tool_blade_visual", type="mesh", mesh="ph2_blade_vis", material="steel_mat", contype="0", conaffinity="0", group="1")
    ET.SubElement(tb, "geom", name="tool_handle_visual", type="mesh", mesh="ph2_handle_vis", material="handle_mat", contype="0", conaffinity="0", group="1")
    ET.SubElement(tb, "geom", name="tool_collar_red", type="cylinder", pos="0 0 0.105", size="0.0160 0.0030", material="stripe_red_mat", contype="0", conaffinity="0", group="1")

    # Screwdriver collision hulls: contype=2, conaffinity=5 (collides with hand bit 1 + table bit 4)
    for part in ph2_info["handle_parts"]:
        ET.SubElement(
            tb,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            contype="2",
            conaffinity="5",
            group="3",
            friction=fmt(cfg["handle_friction"]),
            solref="0.003 1",
            solimp="0.95 0.99 0.0001",
        )
    for part in ph2_info["blade_parts"]:
        ET.SubElement(
            tb,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            contype="2",
            conaffinity="5",
            group="3",
            friction=fmt(cfg["blade_friction"]),
            solref="0.002 1",
            solimp="0.95 0.99 0.0001",
        )

    # Mount `A3.2_v1.2` hand with ALL 24 convex collision hulls and self-collision intact.
    append_hand_mjcf(root, hand, np.asarray(hand_pos, dtype=np.float64), hand_rot)
    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    for b1, b2 in KNUCKLE_CARRIER_EXCLUDES:
        ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

    for g in root.findall(".//geom"):
        if g.get("name", "").startswith("a32_") and g.get("group") == "3":
            g.set("contype", "1")
            g.set("conaffinity", "7")  # self (1) + screwdriver (2) + tabletop (4)
            g.set("friction", fmt(cfg["hand_friction"]))
            g.set("solref", "0.004 1")
            g.set("solimp", "0.95 0.99 0.0002")

    # Optional Stage 1 bounded 2-DoF wrist (wrist_z lift + pure horizontal wrist_pitch; strictly NO wrist_yaw!).
    if include_stage1_wrist:
        ws = cfg["stage1_wrist"]
        mount = world.find(f"body[@name='{hand.base}']")
        if mount is None:
            raise RuntimeError(f"Hand base body {hand.base!r} missing from MJCF worldbody")
        world.remove(mount)
        origin = mount.attrib.pop("pos")
        # Project local Y-axis into horizontal XY plane (`z = 0`) so wrist_pitch has strictly zero world-Z yaw coupling.
        pitch_axis = hand_rot.apply(np.array([0.0, 1.0, 0.0], dtype=np.float64))
        pitch_axis[2] = 0.0
        pa_norm = float(np.linalg.norm(pitch_axis))
        if pa_norm < 1e-9:
            raise ValueError("Degenerate horizontal wrist_pitch axis")
        pitch_axis /= pa_norm

        z_body = ET.SubElement(world, "body", name="wrist_z_support", pos=origin)
        ET.SubElement(
            z_body,
            "inertial",
            pos="0 0 0",
            mass=str(ws["support_mass_kg"]),
            diaginertia=fmt(ws["support_inertia_kg_m2"]),
        )
        ET.SubElement(
            z_body,
            "joint",
            name="wrist_z",
            type="slide",
            axis="0 0 1",
            range=f"{ws['bounds_lo'][0]} {ws['bounds_hi'][0]}",
            limited="true",
        )

        p_body = ET.SubElement(z_body, "body", name="wrist_pitch_support", pos="0 0 0")
        ET.SubElement(
            p_body,
            "inertial",
            pos="0 0 0",
            mass=str(ws["support_mass_kg"]),
            diaginertia=fmt(ws["support_inertia_kg_m2"]),
        )
        ET.SubElement(
            p_body,
            "joint",
            name="wrist_pitch",
            type="hinge",
            axis=fmt(pitch_axis),
            range=f"{ws['bounds_lo'][1]} {ws['bounds_hi'][1]}",
            limited="true",
        )
        p_body.append(mount)

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output_xml, encoding="unicode")


def _min_dist(model, data, list_a: list[int], list_b: list[int], cutoff: float = 0.05) -> float:
    best = cutoff
    for ga in list_a:
        for gb in list_b:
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


def _fit_stage_poses(
    out_dir: Path,
    hand: HandAsset,
    ph2_info: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Solve SDK-2.0.0-valid, zero-penetration Stage 1 flat tabletop & Stage 2 operating grasp key poses."""
    if mujoco is None:
        raise RuntimeError("MuJoCo is required to build and fit reorientation scenes.")

    sign = 1.0 if hand.side == "left" else -1.0
    pads, pnorms = pad_frames(hand)
    tmp_xml = out_dir / "_tmp_fit.xml"

    # 1. Fit Stage 1 flat tabletop pickup pose (handle waist centered at (0, 0, 17.26 mm), pitch ~66 deg)
    t1_pos, t1_rot = _flat_tool_pose(0.0)
    rot1_0 = Rotation.from_euler("z", np.deg2rad(-90.0 * sign)) * Rotation.from_euler("y", np.deg2rad(180.0 - 65.0))
    pos1_0 = np.array([0.0, 0.0, 0.024]) - rot1_0.apply(np.array([0.070, 0.0, 0.145]))
    _write_scene_xml(tmp_xml, hand, ph2_info, hand_pos=pos1_0, hand_rot=rot1_0, tool_pos=t1_pos, tool_rot=t1_rot, include_stage1_wrist=False, cfg=cfg)

    m = mujoco.MjModel.from_xml_path(str(tmp_xml))
    d = mujoco.MjData(m)
    q_idx = np.array([m.joint(n).qposadr[0] for n in hand.joints])
    f_ids = [m.body(n).id for n in hand.fingers]
    mount_id = m.body(hand.base).id
    table_geoms = [m.geom("tabletop").id]
    handle_geoms = [g for g in range(m.ngeom) if m.geom(g).name.startswith("handle_") and m.geom_contype[g] != 0]
    hand_groups = _group_hand_geoms(m)

    m.body_pos[mount_id] = [2.0, 2.0, 2.0]
    mujoco.mj_fwdPosition(m, d)
    specs1 = (
        (-0.012, +sign, 0.018, 0.0015),
        (-0.025, -sign, 0.017, 0.0015),
        (+0.002, -sign, 0.017, 0.0015),
        (+0.026, -sign, 0.017, 0.0015),
    )
    t_pts1, t_nrms1 = [], []
    for hx, sy, hz, gap in specs1:
        out_n = np.array([0.0, sy, 0.0])
        orig = np.array([hx, 0.0, hz]) + 0.05 * out_n
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(m, d, orig, -out_n, np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8), True, -1, gid)
        pt = orig - dist * out_n
        t_pts1.append(pt + gap * out_n)
        t_nrms1.append(-out_n)
    t_pts1, t_nrms1 = np.asarray(t_pts1), np.asarray(t_nrms1)
    m.body_pos[mount_id] = pos1_0

    q1_0 = np.array([1.55, 0.50, 0.35, 0.25, 0.40, 0.0, 0.55, 0.35, 0.40, 0.0, 0.55, 0.35, 0.40, 0.0, 0.55, 0.35, 0.65, 0.0, 0.75, 0.45])
    x0 = np.r_[np.zeros(6), q1_0]
    lo = np.r_[-0.12, -0.12, -0.12, -0.45, -0.45, -0.45, SDK2_SAFE_LOWER_RAD_20 + 0.02]
    hi = np.r_[+0.12, +0.12, +0.12, +0.45, +0.45, +0.45, SDK2_SAFE_UPPER_RAD_20 - 0.02]
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def res1(x: np.ndarray) -> np.ndarray:
        m.body_pos[mount_id] = pos1_0 + x[:3]
        m.body_quat[mount_id] = quat(Rotation.from_rotvec(x[3:6]) * rot1_0)
        d.qpos[q_idx] = x[6:]
        mujoco.mj_kinematics(m, d)
        r = []
        for i in range(4):
            b = f_ids[i]
            R = d.xmat[b].reshape(3, 3)
            pw = d.xpos[b] + R @ pads[i]
            nw = R @ pnorms[i]
            r.extend(140.0 * (pw - t_pts1[i]))
            r.append(1.5 * (1.0 - float(np.dot(nw, t_nrms1[i]))))
        for gi in range(6):
            dh = _min_dist(m, d, hand_groups[gi], handle_geoms, 0.02)
            r.append(4000.0 * max(0.0, (0.003 if gi == 5 else 0.0005) - dh))
            dt = _min_dist(m, d, hand_groups[gi], table_geoms, 0.02)
            r.append(4000.0 * max(0.0, 0.002 - dt))
        for a in range(5):
            for b in range(a + 1, 5):
                dab = _min_dist(m, d, hand_groups[a], hand_groups[b], 0.01)
                r.append(1200.0 * max(0.0, 0.002 - dab))
        r.extend(0.2 * (x[6:] - q1_0))
        r.extend(0.5 * x[3:6])
        return np.asarray(r, dtype=np.float64)

    sol1 = least_squares(res1, x0, bounds=(lo, hi), max_nfev=220)
    s1_pos = pos1_0 + sol1.x[:3]
    s1_rot = Rotation.from_rotvec(sol1.x[3:6]) * rot1_0
    s1_q = clamp_rad_for_sdk2(sol1.x[6:], urdf_lo20=hand.limits[:, 0], urdf_hi20=hand.limits[:, 1])

    # Safe wide-open pre-approach posture (zero collision across CoM & pose DR resets!)
    q_open = clamp_rad_for_sdk2(
        np.array([0.85, 0.12, 0.08, 0.06, 0.08, 0.0, 0.10, 0.06, 0.08, 0.0, 0.10, 0.06, 0.08, 0.0, 0.10, 0.06, 0.18, 0.0, 0.22, 0.12]),
        urdf_lo20=hand.limits[:, 0],
        urdf_hi20=hand.limits[:, 1],
    )

    # 2. Fit Stage 2 vertical blade-down operating grasp matching `a32_ph2_screwdriver`
    # Derive blade_tip_z directly from Stage 1 lifted palm height (`s1_pos[2] + STAGE1_LIFT_Z_M`) so Stage 1->2
    # palm_z continuity holds cleanly (< 5 mm) across MuJoCo versions while guaranteeing blade_tip_z >= 60 mm.
    stage2_blade_tip_z_m = max(0.060, float(s1_pos[2]) + STAGE1_LIFT_Z_M - 0.310)
    t2_pos, t2_rot = _operating_tool_pose(blade_tip_z_m=stage2_blade_tip_z_m)
    # Keep world yaw consistent with Stage 1 (Rz(-90*sign)) so wrist_yaw == 0.0 deg across the entire Stage 1 -> Stage 2 lift!
    rot2_0 = Rotation.from_euler("z", np.deg2rad(-90.0 * sign)) * Rotation.from_euler("y", np.deg2rad(180.0 - 30.0))
    pos2_0 = np.array([0.0, 0.0, stage2_blade_tip_z_m + 0.146]) - rot2_0.apply(np.array([0.072, -0.005 * sign, 0.145]))
    _write_scene_xml(tmp_xml, hand, ph2_info, hand_pos=pos2_0, hand_rot=rot2_0, tool_pos=t2_pos, tool_rot=t2_rot, include_stage1_wrist=False, cfg=cfg)

    m2 = mujoco.MjModel.from_xml_path(str(tmp_xml))
    d2 = mujoco.MjData(m2)
    q_idx2 = np.array([m2.joint(n).qposadr[0] for n in hand.joints])
    f_ids2 = [m2.body(n).id for n in hand.fingers]
    mount_id2 = m2.body(hand.base).id
    handle_geoms2 = [g for g in range(m2.ngeom) if m2.geom(g).name.startswith("handle_") and m2.geom_contype[g] != 0]
    hand_groups2 = _group_hand_geoms(m2)

    m2.body_pos[mount_id2] = [2.0, 2.0, 2.0]
    mujoco.mj_fwdPosition(m2, d2)
    # Rotate operating azimuths by -90*sign around world Z so targets align with Stage 1 palm orientation (zero yaw!).
    az_base = math.radians(-90.0 * sign)
    specs2 = (
        (stage2_blade_tip_z_m + 0.174, az_base + math.radians(180.0), 0.0005),
        (stage2_blade_tip_z_m + 0.137, az_base + math.radians(-48.0 * sign), 0.0005),
        (stage2_blade_tip_z_m + 0.134, az_base + math.radians(0.0), 0.0005),
        (stage2_blade_tip_z_m + 0.142, az_base + math.radians(+48.0 * sign), 0.0005),
        (stage2_blade_tip_z_m + 0.152, az_base + math.radians(+80.0 * sign), 0.0080),
    )
    t_pts2, t_nrms2 = [], []
    for hz, az, gap in specs2:
        out_n = np.array([math.cos(az), math.sin(az), 0.0])
        orig = np.array([0.0, 0.0, hz]) + 0.06 * out_n
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(m2, d2, orig, -out_n, np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8), True, -1, gid)
        pt = orig - dist * out_n
        t_pts2.append(pt + gap * out_n)
        t_nrms2.append(-out_n)
    t_pts2, t_nrms2 = np.asarray(t_pts2), np.asarray(t_nrms2)
    m2.body_pos[mount_id2] = pos2_0

    q2_0 = np.array([1.70, 0.95, 0.45, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.15, 0.55, 0.35])
    x2_0 = np.r_[np.zeros(6), q2_0]
    lo2 = np.r_[-0.12, -0.12, -0.12, -0.35, -0.35, -0.35, SDK2_SAFE_LOWER_RAD_20 + 0.02]
    hi2 = np.r_[+0.12, +0.12, +0.12, +0.35, +0.35, +0.35, SDK2_SAFE_UPPER_RAD_20 - 0.02]
    for fi in (1, 2, 3):
        lo2[6 + 4 * fi + 1] = -0.12
        hi2[6 + 4 * fi + 1] = +0.12
    x2_0 = np.clip(x2_0, lo2 + 1e-4, hi2 - 1e-4)

    def res2(x: np.ndarray) -> np.ndarray:
        m2.body_pos[mount_id2] = pos2_0 + x[:3]
        m2.body_quat[mount_id2] = quat(Rotation.from_rotvec(x[3:6]) * rot2_0)
        d2.qpos[q_idx2] = x[6:]
        mujoco.mj_kinematics(m2, d2)
        r = []
        wpos = (160.0, 150.0, 150.0, 140.0, 25.0)
        wnrm = (2.0, 2.0, 2.0, 1.8, 0.2)
        for i in range(5):
            b = f_ids2[i]
            R = d2.xmat[b].reshape(3, 3)
            pw = d2.xpos[b] + R @ pads[i]
            nw = R @ pnorms[i]
            r.extend(wpos[i] * (pw - t_pts2[i]))
            r.append(wnrm[i] * (1.0 - float(np.dot(nw, t_nrms2[i]))))
        gaps = (0.0005, 0.0005, 0.0005, 0.0005, 0.0050, 0.0020)
        for gi in range(6):
            dh = _min_dist(m2, d2, hand_groups2[gi], handle_geoms2, 0.015)
            r.append(2500.0 * max(0.0, gaps[gi] - dh))
        for a in range(5):
            for b in range(a + 1, 5):
                dab = _min_dist(m2, d2, hand_groups2[a], hand_groups2[b], 0.010)
                r.append(1200.0 * max(0.0, 0.0025 - dab))
        r.extend(0.25 * (x[6:] - q2_0))
        r.extend(1.0 * x[3:6])
        return np.asarray(r, dtype=np.float64)

    sol2 = least_squares(res2, x2_0, bounds=(lo2, hi2), max_nfev=220)
    s2_pos = pos2_0 + sol2.x[:3]
    s2_rot = Rotation.from_rotvec(sol2.x[3:6]) * rot2_0
    s2_q = clamp_rad_for_sdk2(sol2.x[6:], urdf_lo20=hand.limits[:, 0], urdf_hi20=hand.limits[:, 1])

    tmp_xml.unlink(missing_ok=True)
    return {
        "stage1_hand_pos_m": s1_pos,
        "stage1_hand_rot": s1_rot,
        "stage1_q_rad": s1_q,
        "open_clear_q_rad": q_open,
        "stage2_hand_pos_m": s2_pos,
        "stage2_hand_rot": s2_rot,
        "stage2_q_rad": s2_q,
        "stage2_tool_pos_m": t2_pos,
        "stage2_tool_rot": t2_rot,
    }


def build_reorient_scene(
    out_dir: Path,
    *,
    hand_side: str = "left",
    include_stage1_wrist: bool = True,
    data_root: Path = DEFAULT_DATA_ROOT,
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and verify the `A3.2_v1.2` + free 6-DoF PH2 screwdriver reorientation MJCF scene & metadata."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(json.dumps(DEFAULT_PHYSICS))
    if physics:
        cfg.update(physics)

    hand = load_hand_asset(A3_HAND_MODEL_V12, hand_side, data_root=data_root)
    ph2_info = load_verified_ph2_manifest(data_root)[1]
    poses = _fit_stage_poses(out_dir, hand, ph2_info, cfg)

    if include_stage1_wrist:
        xml_path = out_dir / "scene_reorient.xml"
        tool_pos, tool_rot = _flat_tool_pose(0.0)
        hand_pos, hand_rot = poses["stage1_hand_pos_m"], poses["stage1_hand_rot"]
        meta_name = "scene_meta.json"
    else:
        xml_path = out_dir / "scene_stage2_fixed.xml"
        tool_pos, tool_rot = poses["stage2_tool_pos_m"], poses["stage2_tool_rot"]
        hand_pos, hand_rot = poses["stage2_hand_pos_m"], poses["stage2_hand_rot"]
        meta_name = "scene_stage2_meta.json"

    _write_scene_xml(
        xml_path,
        hand,
        ph2_info,
        hand_pos=hand_pos,
        hand_rot=hand_rot,
        tool_pos=tool_pos,
        tool_rot=tool_rot,
        include_stage1_wrist=include_stage1_wrist,
        cfg=cfg,
    )

    # Validate SDK 2.0.0 strict degree conversion on all fitted key poses.
    for key_q in ("open_clear_q_rad", "stage1_q_rad", "stage2_q_rad"):
        _ = rad_to_sdk2_deg(poses[key_q], strict=True)

    meta: dict[str, Any] = {
        "schema_version": 1,
        "scene_xml": str(xml_path),
        "scene_sha256": sha256_file(xml_path),
        "hand_model": hand.model,
        "hand_side": hand.side,
        "hand_urdf": str(hand.source),
        "hand_urdf_sha256": hand.bundle_digest,
        "hand_collision_hulls": hand.collision_hull_count,
        "sdk_version": A3_SDK_VERSION,
        "handoff_target_screw_direction": "cw_tighten",
        "chirality_note": (
            "Separate left and right policies are required for chiral CW screwdriving handoff into "
            "a32_ph2_screwdriver; mirroring a left-hand CW policy yields right-hand CCW unscrewing."
        ),
        "include_stage1_wrist": include_stage1_wrist,
        "wrist_joints": list(STAGE1_WRIST_JOINTS) if include_stage1_wrist else [],
        "wrist_yaw_present": False,
        "knuckle_carrier_excludes": [list(p) for p in KNUCKLE_CARRIER_EXCLUDES],
        "ph2_manifest_sha256": ph2_info["manifest_sha256"],
        "hand_pos_m": np.asarray(hand_pos, dtype=np.float64).tolist(),
        "hand_quat_wxyz": quat(hand_rot).tolist(),
        "tool_init_pos_m": np.asarray(tool_pos, dtype=np.float64).tolist(),
        "tool_init_quat_wxyz": quat(tool_rot).tolist(),
        "open_clear_q_rad": poses["open_clear_q_rad"].tolist(),
        "stage1_q_rad": poses["stage1_q_rad"].tolist(),
        "stage2_q_rad": poses["stage2_q_rad"].tolist(),
        "stage2_hand_pos_m": np.asarray(poses["stage2_hand_pos_m"], dtype=np.float64).tolist(),
        "stage2_hand_quat_wxyz": quat(poses["stage2_hand_rot"]).tolist(),
        "tool_geometry_dr_ranges": {k: list(v) for k, v in TOOL_GEOMETRY_DR_RANGES.items()},
        "tool_size_eval_buckets": {
            name: {
                "category": spec["category"],
                "geom": spec["geom"].to_dict(),
                "mass_kg": spec["mass_kg"],
                "com_offset_from_pivot_m": spec["com_offset_from_pivot_m"],
                "handle_mu_scale": spec["handle_mu_scale"],
                "blade_mu_scale": spec["blade_mu_scale"],
                "description": spec["description"],
            }
            for name, spec in TOOL_SIZE_EVAL_BUCKETS.items()
        },
        "tactile_readiness": {
            "urdf_builtin_tactile_sensors": 0,
            "supported_obs_modalities": ["no_tactile", "with_tactile"],
            "sdk2_touch_slot_num": 6,
            "sdk2_touch_slot_names": ["thumb", "index", "middle", "ring", "little", "palm"],
            "sdk2_skin_tactile_protocol": {
                "fun_touch_data": "0x04",
                "fun_touch_ack": "0x05",
                "fun_touch_cmd": "0x30",
                "mode_force": "0x21",
                "mode_combined": "0x22",
                "host_api": ["touch()", "telemetrySnapshot()", "sendTouch()", "zeroTouch()"],
                "non_skin_note": "setTouchIqFeed (FUN 0x12 / CAN 0x212) is motor touch-key IQ feedforward, NOT skin tactile.",
            },
        },
        "belly_pad_zones": pad_belly_zones(hand),
        "handoff_thresholds": dict(HANDOFF_THRESHOLDS),
        "physics": cfg,
    }
    if hand.side == "right":
        meta["right_hand_linkage_note"] = RIGHT_HAND_SDK2_LINKAGE_NOTE

    meta_path = out_dir / meta_name
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def evaluate_handoff_to_ph2(
    *,
    tool_quat_wxyz: np.ndarray,
    blade_tip_z_m: float,
    tool_lin_vel_mps: np.ndarray,
    tool_ang_vel_rps: np.ndarray,
    finger_forces_n: np.ndarray,
    belly_pad_contact_mask: np.ndarray,
    contact_z_tool_m: np.ndarray | None,
    q20_cmd_rad: np.ndarray,
    hand_side: str,
    source_side: str | None = None,
    is_mirrored_copy: bool = False,
    source_screw_direction: str = "cw_tighten",
    target_screw_direction: str = "cw_tighten",
    require_contact: bool = True,
    tool_geom: ToolGeometrySpec | None = None,
) -> dict[str, Any]:
    """Evaluate quantitative handoff readiness into `a32_ph2_screwdriver` operating grasp.

    `contact_z_tool_m` must contain ONLY distal belly-pad contact Z heights in tool frame (never palm/dorsal contacts).
    """
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}")
    src_side = hand_side if source_side is None else source_side
    # Enforce chirality contract using caller-provided policy provenance (never a self-pass no-op).
    assert_no_chiral_mirror_fabrication(
        source_side=src_side,
        target_side=hand_side,
        source_screw_direction=source_screw_direction,
        target_screw_direction=target_screw_direction,
        is_mirrored_copy=is_mirrored_copy,
    )

    q_wxyz = np.asarray(tool_quat_wxyz, dtype=np.float64).reshape(4)
    rot_tool = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    # Screwdriver local -Z is the blade pointing direction; target operating pose aligns blade with world -Z.
    blade_dir_world = rot_tool.apply(np.array([0.0, 0.0, -1.0], dtype=np.float64))
    axis_err_deg = math.degrees(math.acos(float(np.clip(np.dot(blade_dir_world, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))))

    blade_tip_z_mm = float(blade_tip_z_m) * 1000.0
    lin_speed = float(np.linalg.norm(np.asarray(tool_lin_vel_mps, dtype=np.float64)))
    ang_speed = float(np.linalg.norm(np.asarray(tool_ang_vel_rps, dtype=np.float64)))
    forces = np.asarray(finger_forces_n, dtype=np.float64).reshape(5)
    max_force_n = float(np.max(forces))
    belly_mask = np.asarray(belly_pad_contact_mask, dtype=bool).reshape(5)
    n_belly_digits = int(np.sum(belly_mask))
    thumb_opposed = bool(belly_mask[0] and np.sum(belly_mask[1:4]) >= 2)

    if contact_z_tool_m is not None and len(contact_z_tool_m) > 0:
        grip_z_tool_mm = float(np.mean(contact_z_tool_m) * 1000.0)
    else:
        grip_z_tool_mm = float("nan")

    sdk2_valid = True
    try:
        _ = rad_to_sdk2_deg(q20_cmd_rad, strict=True)
    except Exception:
        sdk2_valid = False

    thr = HANDOFF_THRESHOLDS
    geom = NOMINAL_TOOL_GEOMETRY if tool_geom is None else tool_geom
    grip_z_min_mm, grip_z_max_mm = (
        (thr["grip_z_tool_min_mm"], thr["grip_z_tool_max_mm"]) if geom.is_nominal else geom.grip_band_mm
    )
    checks = {
        "axis_aligned": bool(axis_err_deg <= thr["max_axis_err_deg"]),
        "grip_band_valid": bool(
            (not require_contact and math.isnan(grip_z_tool_mm))
            or (grip_z_min_mm <= grip_z_tool_mm <= grip_z_max_mm)
        ),
        "belly_pad_opposing": bool((not require_contact) or (n_belly_digits >= int(thr["min_belly_pad_digits"]) and thumb_opposed)),
        "force_le_4n": bool(max_force_n <= thr["max_hold_finger_force_n"]),
        "blade_clearance_ok": bool(blade_tip_z_mm >= thr["min_blade_tip_z_mm"]),
        "quiescent": bool(lin_speed <= thr["max_tool_lin_speed_mps"] and ang_speed <= thr["max_tool_ang_speed_rps"]),
        "sdk2_valid": sdk2_valid,
    }
    return {
        "hand_side": hand_side,
        "handoff_target_screw_direction": "cw_tighten",
        "axis_err_deg": round(axis_err_deg, 3),
        "grip_z_tool_mm": None if math.isnan(grip_z_tool_mm) else round(grip_z_tool_mm, 2),
        "grip_band_mm": [round(grip_z_min_mm, 2), round(grip_z_max_mm, 2)],
        "belly_pad_digits": n_belly_digits,
        "thumb_opposed": thumb_opposed,
        "max_finger_force_n": round(max_force_n, 4),
        "blade_tip_z_mm": round(blade_tip_z_mm, 2),
        "tool_lin_speed_mps": round(lin_speed, 5),
        "tool_ang_speed_rps": round(ang_speed, 5),
        "sdk2_valid": sdk2_valid,
        "checks": checks,
        "handoff_ready": bool(all(checks.values())),
    }


class ReorientPhysicsEnv:
    """Native Newton 1.9 / SolverMuJoCo CPU environment for Stage 1+2 screwdriver reorientation."""

    def __init__(self, scene_meta: dict[str, Any], *, hand: HandAsset | None = None):
        if newton is None or mujoco is None:
            raise RuntimeError("Newton 1.9 and MuJoCo are required to instantiate ReorientPhysicsEnv.")
        self.meta = scene_meta
        self.hand = hand or load_hand_from_scene_meta(scene_meta)
        self.physics = scene_meta["physics"]
        self.include_stage1_wrist = bool(scene_meta["include_stage1_wrist"])
        self.belly_zones = scene_meta["belly_pad_zones"]
        self.sim_dt = float(self.physics["physics_dt"])
        self.substeps = int(self.physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.open_q = np.asarray(scene_meta["open_clear_q_rad"], dtype=np.float64).copy()
        self.stage1_q = np.asarray(scene_meta["stage1_q_rad"], dtype=np.float64).copy()
        self.stage2_q = np.asarray(scene_meta["stage2_q_rad"], dtype=np.float64).copy()

        newton.use_coord_layout_targets = True
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(str(scene_meta["scene_xml"]), parse_visuals=False, enable_self_collisions=True, mesh_maxhullvert=64)

        hand_j = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in hand_j], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in hand_j], dtype=int)

        kp = float(self.physics["hand_kp"])
        kd = float(self.physics["hand_kd"])
        eff = float(self.physics["hand_effort_limit_nm"])
        self.hand_rate = np.full(20, float(self.physics["hand_target_rate_rad_s"]), dtype=np.float64)

        for i, (qi, di) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[qi] = self.open_q[i]
            builder.joint_target_q[qi] = self.open_q[i]
            builder.joint_target_ke[di] = kp
            builder.joint_target_kd[di] = kd
            builder.joint_effort_limit[di] = eff
            builder.joint_armature[di] = 0.002
            builder.joint_target_mode[di] = int(newton.JointTargetMode.POSITION)

        self.wrist_q_indices = np.empty(0, dtype=int)
        self.wrist_dof_indices = np.empty(0, dtype=int)
        if self.include_stage1_wrist:
            ws = self.physics["stage1_wrist"]
            wj = [named_index(builder.joint_label, name) for name in STAGE1_WRIST_JOINTS]
            self.wrist_q_indices = np.array([builder.joint_q_start[j] for j in wj], dtype=int)
            self.wrist_dof_indices = np.array([builder.joint_qd_start[j] for j in wj], dtype=int)
            self.wrist_lo = np.asarray(ws["bounds_lo"], dtype=np.float64)
            self.wrist_hi = np.asarray(ws["bounds_hi"], dtype=np.float64)
            self.wrist_rates = np.asarray(ws["rates"], dtype=np.float64)
            for i, di in enumerate(self.wrist_dof_indices):
                builder.joint_target_ke[di] = float(ws["kp"][i])
                builder.joint_target_kd[di] = float(ws["kd"][i])
                builder.joint_effort_limit[di] = float(ws["effort"][i])
                builder.joint_target_mode[di] = int(newton.JointTargetMode.POSITION)

        # Gravity compensation on hand + wrist support links ONLY; screwdriver experiences full -9.81 m/s^2 gravity!
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        wrist_links = {"wrist_z_support", "wrist_pitch_support"} if self.include_stage1_wrist else set()
        grav_bodies = hand_links | wrist_links
        builder.custom_attributes["mujoco:gravcomp"].values = {
            i: 1.0 for i, name in enumerate(builder.body_label) if str(name).rsplit("/", 1)[-1] in grav_bodies
        }

        self.model = builder.finalize(device="cpu")
        self.state_in, self.state_out = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=True,
            use_mujoco_contacts=True,
            integrator="implicitfast",
            solver="newton",
            iterations=100,
            update_data_interval=0,
        )
        self.native, self.data = self.solver.mj_model, self.solver.mj_data
        self.initial_state_q = self.state_in.joint_q.numpy().copy()
        self.initial_targets = self.model.joint_target_q.numpy().copy()
        self.pads_local, self.pad_normals_local = pad_frames(self.hand)
        self._resolve_and_verify()
        self._snapshot_nominal_model()
        self.reset()

    def _resolve_and_verify(self) -> None:
        m = self.native
        self.body_mapping = self.solver.mjc_body_to_newton.numpy()[0]

        def mjc_body(name: str) -> int:
            idx = named_index(self.model.body_label, name)
            hits = np.flatnonzero(self.body_mapping == idx)
            if len(hits) != 1:
                raise ValueError(f"Expected 1 native body for {name}, got {hits}")
            return int(hits[0])

        self.tool_body = mjc_body("screwdriver")
        self.base_body = mjc_body(self.hand.base)
        self.finger_body_ids = np.array([mjc_body(n) for n in self.hand.fingers], dtype=int)

        # Verify free 6-DoF screwdriver
        owned = np.flatnonzero(m.jnt_bodyid == self.tool_body)
        if len(owned) != 1 or m.jnt_type[owned[0]] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Screwdriver must be a free 6-DoF rigid body")
        self.tool_q = int(m.jnt_qposadr[owned[0]])
        self.tool_dof = int(m.jnt_dofadr[owned[0]])

        # Verify zero wrist_yaw joint anywhere in model
        for j in range(m.njnt):
            jname = str(m.joint(j).name).lower()
            if "wrist_yaw" in jname:
                raise ValueError(f"Forbidden wrist_yaw joint detected: {jname}")

        dof_map = self.solver.mjc_jnt_to_newton_dof.numpy()[0]
        driven_dofs = np.r_[self.dof_indices, self.wrist_dof_indices]
        driven_joints = []
        for d_idx in driven_dofs:
            hits = np.flatnonzero(dof_map == d_idx)
            if len(hits) != 1:
                raise ValueError(f"Lost native joint mapping for dof {d_idx}")
            driven_joints.append(int(hits[0]))
        driven_joints = np.asarray(driven_joints, dtype=int)
        self.native_hand_joints = driven_joints[:20]
        self.native_hand_q = m.jnt_qposadr[self.native_hand_joints]
        self.native_hand_dof = m.jnt_dofadr[self.native_hand_joints]
        self.native_wrist_joints = driven_joints[20:]
        self.native_wrist_q = m.jnt_qposadr[self.native_wrist_joints]

        self.wrist_pitch_axis_z: float | None = None
        if self.include_stage1_wrist:
            wp_jid = int(self.native_wrist_joints[1])
            self.wrist_pitch_axis_z = float(m.jnt_axis[wp_jid, 2])
            if abs(self.wrist_pitch_axis_z) >= 1e-9:
                raise ValueError(
                    f"wrist_pitch axis has non-zero world-Z yaw component: {m.jnt_axis[wp_jid].tolist()}"
                )

        expected_nu = 22 if self.include_stage1_wrist else 20
        allowed = set(driven_joints.tolist())
        if m.nu != expected_nu or any(int(j) not in allowed for j in m.actuator_trnid[:, 0]):
            raise ValueError(f"Actuator contract violation: expected nu={expected_nu} on hand(+Stage1 wrist), got nu={m.nu}")
        if np.any(np.abs(m.geom_gap) > 1e-9):
            raise ValueError("Non-zero geom_gap detected; must remain 0.0")
        if m.neq != 0 and any(int(m.eq_active0[i]) != 0 for i in range(m.neq)):
            raise ValueError("Forbidden active equality/weld constraint detected in reorientation scene")

        # Hand body set & 24 collision hull integrity check
        self.hand_bodies = set()
        for b in range(1, m.nbody):
            cur = b
            while cur > 0:
                if cur == self.base_body:
                    self.hand_bodies.add(b)
                    break
                cur = int(m.body_parentid[cur])
        def _is_collidable(g: int) -> bool:
            return int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0

        self.hand_collision_geoms = [
            g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.hand_bodies and _is_collidable(g)
        ]
        if len(self.hand_collision_geoms) != 24:
            raise ValueError(f"Expected 24 A3.2_v1.2 hand collision hulls, found {len(self.hand_collision_geoms)}")

        self.tool_geoms = [
            g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.tool_body and _is_collidable(g)
        ]
        if len(self.tool_geoms) != 12:
            raise ValueError(f"Expected 12 PH2 screwdriver collision hulls (7 handle + 5 blade), found {len(self.tool_geoms)}")
        self.handle_tool_geoms = [g for g in self.tool_geoms if "handle_" in str(m.geom(g).name)]
        self.blade_tool_geoms = [g for g in self.tool_geoms if "blade_" in str(m.geom(g).name)]
        if len(self.handle_tool_geoms) != 7 or len(self.blade_tool_geoms) != 5:
            raise ValueError(
                f"Expected 7 handle + 5 blade tool geoms, got {len(self.handle_tool_geoms)} + {len(self.blade_tool_geoms)}"
            )
        self.table_geoms = [
            g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0 and _is_collidable(g)
        ]

        # Enforce explicit actuator torque caps matching physics assumptions
        jnt_to_act = {int(m.actuator_trnid[ai, 0]): ai for ai in range(m.nu)}
        self.hand_act_ids = np.array([jnt_to_act[int(j)] for j in self.native_hand_joints], dtype=int)
        eff = float(self.physics["hand_effort_limit_nm"])
        for ai in self.hand_act_ids:
            m.actuator_forcelimited[ai] = 1
            m.actuator_forcerange[ai] = [-eff, eff]

        # Precompute Newton freejoint start for clean resets
        q_starts = self.model.joint_q_start.numpy()
        tool_nj = next(i for i, lbl in enumerate(self.model.joint_label) if "screwdriver_free" in str(lbl))
        self.newton_tool_q0 = int(q_starts[tool_nj])

        self.body_link_names = [
            str(self.model.body_label[self.body_mapping[b]]).rsplit("/", 1)[-1]
            if b < len(self.body_mapping) and self.body_mapping[b] >= 0
            else ""
            for b in range(m.nbody)
        ]
        self.body_finger_idx = [
            FINGER_PREFIXES.index(nm.split("_", 1)[0]) if nm.split("_", 1)[0] in FINGER_PREFIXES else -1
            for nm in self.body_link_names
        ]

    def _snapshot_nominal_model(self) -> None:
        m = self.native
        self.nom_body_ipos = m.body_ipos.copy()
        self.nom_body_mass = m.body_mass.copy()
        self.nom_body_inertia = m.body_inertia.copy()
        self.nom_geom_friction = m.geom_friction.copy()
        self.nom_act_forcerange = m.actuator_forcerange.copy()
        self.nom_act_gainprm = m.actuator_gainprm.copy()
        self.nom_act_biasprm = m.actuator_biasprm.copy()
        self.nom_hand_rate = self.hand_rate.copy()
        # Exact mesh/geom geometry snapshots for continuous reset-time screwdriver geometry DR.
        self.nom_geom_pos = m.geom_pos.copy()
        self.nom_mesh_vert = m.mesh_vert.copy()
        self.nom_mesh_normal = m.mesh_normal.copy()
        self.nom_mesh_polynormal = m.mesh_polynormal.copy()
        self.nom_bvh_aabb = m.bvh_aabb.copy()
        self.nom_geom_aabb = m.geom_aabb.copy()
        self.nom_geom_rbound = m.geom_rbound.copy()
        self._tool_geom_rot_mats: dict[int, np.ndarray] = {}
        for g in self.tool_geoms:
            gq = m.geom_quat[g]
            self._tool_geom_rot_mats[g] = Rotation.from_quat([gq[1], gq[2], gq[3], gq[0]]).as_matrix()
        self.active_tool_geom: ToolGeometrySpec = NOMINAL_TOOL_GEOMETRY

    def _apply_tool_geometry_scale(self, geom_spec: ToolGeometrySpec) -> None:
        """Apply exact orientation-preserving affine rescale to all 12 screwdriver convex hulls (zero stale cache)."""
        m = self.native
        m.geom_pos[:] = self.nom_geom_pos
        m.mesh_vert[:] = self.nom_mesh_vert
        m.mesh_normal[:] = self.nom_mesh_normal
        m.mesh_polynormal[:] = self.nom_mesh_polynormal
        m.bvh_aabb[:] = self.nom_bvh_aabb
        m.geom_aabb[:] = self.nom_geom_aabb
        m.geom_rbound[:] = self.nom_geom_rbound
        self.active_tool_geom = geom_spec
        if geom_spec.is_nominal:
            return

        s_hd = float(geom_spec.handle_diam_scale)
        s_hl = float(geom_spec.handle_len_scale)
        s_bd = float(geom_spec.blade_diam_scale)
        s_bl = float(geom_spec.blade_len_scale)
        handle_set = set(self.handle_tool_geoms)

        for g in self.tool_geoms:
            mid = int(m.geom_dataid[g])
            is_handle = g in handle_set
            sx = s_hd if is_handle else s_bd
            sy = sx
            sz = s_hl if is_handle else s_bl
            dz_off = (PH2_NOM_COLLAR_Z_M * s_bl - PH2_NOM_COLLAR_Z_M * s_hl) if is_handle else 0.0

            R = self._tool_geom_rot_mats[g]
            A = R.T @ np.diag([sx, sy, sz]) @ R
            A_invT = R.T @ np.diag([1.0 / sx, 1.0 / sy, 1.0 / sz]) @ R

            m.geom_pos[g] = self.nom_geom_pos[g] * np.array([sx, sy, sz]) + np.array([0.0, 0.0, dz_off])

            v0, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            v_new = self.nom_mesh_vert[v0 : v0 + nv] @ A.T
            m.mesh_vert[v0 : v0 + nv] = v_new

            n0, nn = int(m.mesh_normaladr[mid]), int(m.mesh_normalnum[mid])
            if nn > 0:
                n_new = self.nom_mesh_normal[n0 : n0 + nn] @ A_invT.T
                m.mesh_normal[n0 : n0 + nn] = n_new / np.maximum(np.linalg.norm(n_new, axis=1, keepdims=True), 1e-12)

            p0, npoly = int(m.mesh_polyadr[mid]), int(m.mesh_polynum[mid])
            if npoly > 0:
                pn_new = self.nom_mesh_polynormal[p0 : p0 + npoly] @ A_invT.T
                m.mesh_polynormal[p0 : p0 + npoly] = pn_new / np.maximum(
                    np.linalg.norm(pn_new, axis=1, keepdims=True), 1e-12
                )

            b0, nb = int(m.mesh_bvhadr[mid]), int(m.mesh_bvhnum[mid])
            if nb > 0:
                m.bvh_aabb[b0 : b0 + nb, :3] = self.nom_bvh_aabb[b0 : b0 + nb, :3] @ A.T
                m.bvh_aabb[b0 : b0 + nb, 3:] = self.nom_bvh_aabb[b0 : b0 + nb, 3:] @ np.abs(A).T

            vmin = v_new.min(axis=0)
            vmax = v_new.max(axis=0)
            m.geom_aabb[g, :3] = 0.5 * (vmin + vmax)
            m.geom_aabb[g, 3:] = 0.5 * (vmax - vmin)
            m.geom_rbound[g] = float(np.linalg.norm(v_new, axis=1).max())

    def contract_summary(self) -> dict[str, Any]:
        m = self.native
        return {
            "hand_model": self.hand.model,
            "hand_side": self.hand.side,
            "sdk_version": A3_SDK_VERSION,
            "include_stage1_wrist": self.include_stage1_wrist,
            "nu": int(m.nu),
            "wrist_yaw_present": False,
            "wrist_pitch_axis_z": self.wrist_pitch_axis_z,
            "hand_collision_hulls": len(self.hand_collision_geoms),
            "tool_collision_hulls": len(self.tool_geoms),
            "handle_collision_hulls": len(self.handle_tool_geoms),
            "blade_collision_hulls": len(self.blade_tool_geoms),
            "knuckle_carrier_excludes": [list(p) for p in KNUCKLE_CARRIER_EXCLUDES],
            "active_welds": int(sum(int(m.eq_active0[i]) != 0 for i in range(m.neq))),
            "max_abs_geom_gap": float(np.max(np.abs(m.geom_gap))),
        }

    def reset(
        self,
        *,
        hand_q: np.ndarray | None = None,
        wrist_q: np.ndarray | None = None,
        tool_pos_m: np.ndarray | None = None,
        tool_quat_wxyz: np.ndarray | None = None,
        tool_geom: ToolGeometrySpec | None = None,
        com_z_m: float | None = None,
        mass_kg: float | None = None,
        inertia_jitter: float = 1.0,
        handle_mu_scale: float = 1.0,
        blade_mu_scale: float = 1.0,
        hand_mu_scale: float = 1.0,
        table_mu_scale: float = 1.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        effort_scale: float = 1.0,
        slew_scale: float = 1.0,
        zero_hand_torque: bool = False,
    ) -> dict[str, Any]:
        m, d = self.native, self.data
        m.body_ipos[:] = self.nom_body_ipos
        m.body_mass[:] = self.nom_body_mass
        m.body_inertia[:] = self.nom_body_inertia
        m.geom_friction[:] = self.nom_geom_friction
        m.actuator_forcerange[:] = self.nom_act_forcerange
        m.actuator_gainprm[:] = self.nom_act_gainprm
        m.actuator_biasprm[:] = self.nom_act_biasprm
        self.hand_rate[:] = self.nom_hand_rate * float(slew_scale)

        geom_spec = NOMINAL_TOOL_GEOMETRY if tool_geom is None else tool_geom
        self._apply_tool_geometry_scale(geom_spec)

        if kp_scale != 1.0 or kd_scale != 1.0 or effort_scale != 1.0:
            for ai in self.hand_act_ids:
                m.actuator_gainprm[ai, 0] = self.nom_act_gainprm[ai, 0] * float(kp_scale)
                m.actuator_biasprm[ai, 1] = self.nom_act_biasprm[ai, 1] * float(kp_scale)
                m.actuator_biasprm[ai, 2] = self.nom_act_biasprm[ai, 2] * float(kd_scale)
                m.actuator_forcerange[ai] = self.nom_act_forcerange[ai] * float(effort_scale)

        if handle_mu_scale != 1.0:
            for g in self.handle_tool_geoms:
                m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * float(handle_mu_scale)
        if blade_mu_scale != 1.0:
            for g in self.blade_tool_geoms:
                m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * float(blade_mu_scale)
        if hand_mu_scale != 1.0:
            for g in self.hand_collision_geoms:
                m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * float(hand_mu_scale)
        if table_mu_scale != 1.0:
            for g in self.table_geoms:
                m.geom_friction[g, 0] = self.nom_geom_friction[g, 0] * float(table_mu_scale)

        resolved_com_z = geom_spec.nominal_com_z_m if com_z_m is None else float(com_z_m)
        m.body_ipos[self.tool_body, 2] = resolved_com_z
        resolved_mass = float(self.nom_body_mass[self.tool_body]) if mass_kg is None else float(mass_kg)
        m.body_mass[self.tool_body] = resolved_mass
        if (not geom_spec.is_nominal) or mass_kg is not None or abs(float(inertia_jitter) - 1.0) > 1e-12:
            m.body_inertia[self.tool_body] = geom_spec.scaled_diaginertia(resolved_mass, inertia_jitter=inertia_jitter)
        if zero_hand_torque:
            for ai in self.hand_act_ids:
                m.actuator_forcerange[ai] = [0.0, 0.0]

        self.state_in.clear_forces()
        mujoco.mj_setConst(m, d)
        self.solver.reset(self.state_in)

        q_init = self.initial_state_q.copy()
        q_hand = self.open_q.copy() if hand_q is None else clamp_rad_for_sdk2(hand_q, urdf_lo20=self.hand.limits[:, 0], urdf_hi20=self.hand.limits[:, 1])
        q_init[self.q_indices] = q_hand
        if self.include_stage1_wrist:
            w_val = np.zeros(2, dtype=np.float64) if wrist_q is None else np.clip(np.asarray(wrist_q, dtype=np.float64), self.wrist_lo, self.wrist_hi)
            q_init[self.wrist_q_indices] = w_val
            self.current_wrist_cmd = w_val.copy()
        else:
            self.current_wrist_cmd = np.empty(0, dtype=np.float64)

        if tool_pos_m is not None:
            q_init[self.newton_tool_q0 : self.newton_tool_q0 + 3] = np.asarray(tool_pos_m, dtype=np.float64)
        if tool_quat_wxyz is not None:
            # Newton freejoint quaternion layout is xyzw!
            qw = np.asarray(tool_quat_wxyz, dtype=np.float64)
            q_init[self.newton_tool_q0 + 3 : self.newton_tool_q0 + 7] = [qw[1], qw[2], qw[3], qw[0]]

        self.state_in.joint_q.assign(q_init)
        self.state_in.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)
        self.state_out.assign(self.state_in)

        self.targets = self.initial_targets.copy()
        self.targets[self.q_indices] = q_hand
        if self.include_stage1_wrist:
            self.targets[self.wrist_q_indices] = self.current_wrist_cmd
        self.control.joint_target_q.assign(self.targets)
        self.current_hand_cmd = q_hand.copy()
        self.time_s = 0.0

        self.solver._update_mjc_data(d, self.model, self.state_in)
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(m, d)
        return self.observe()

    def step(
        self,
        q20_rad: np.ndarray,
        *,
        wrist_target_2d: np.ndarray | None = None,
        stage: int = 1,
    ) -> dict[str, Any]:
        if isinstance(stage, bool) or stage not in (1, 2):
            raise ValueError(f"Invalid stage={stage!r}; expected integer 1 or 2")
        # Strictly enforce SDK 2.0.0 safe rotary clamping before actuation.
        q_safe = clamp_rad_for_sdk2(q20_rad, urdf_lo20=self.hand.limits[:, 0], urdf_hi20=self.hand.limits[:, 1])
        _ = rad_to_sdk2_deg(q_safe, strict=True)
        delta_h = np.clip(q_safe - self.current_hand_cmd, -self.hand_rate * self.dt, self.hand_rate * self.dt)
        self.current_hand_cmd = clamp_rad_for_sdk2(self.current_hand_cmd + delta_h, urdf_lo20=self.hand.limits[:, 0], urdf_hi20=self.hand.limits[:, 1])

        self.targets[self.q_indices] = self.current_hand_cmd

        if self.include_stage1_wrist:
            if stage == 2:
                # Stage 2 freezes wrist targets strictly (fingers-only in-hand reorientation).
                self.targets[self.wrist_q_indices] = self.current_wrist_cmd
            elif wrist_target_2d is not None:
                wt = np.clip(np.asarray(wrist_target_2d, dtype=np.float64).reshape(2), self.wrist_lo, self.wrist_hi)
                dw = np.clip(wt - self.current_wrist_cmd, -self.wrist_rates * self.dt, self.wrist_rates * self.dt)
                self.current_wrist_cmd = np.clip(self.current_wrist_cmd + dw, self.wrist_lo, self.wrist_hi)
                self.targets[self.wrist_q_indices] = self.current_wrist_cmd

        self.control.joint_target_q.assign(self.targets)

        # Anti-cheat assertion: zero external force/torque injection.
        if np.any(self.data.qfrc_applied != 0.0) or np.any(self.data.xfrc_applied != 0.0):
            raise RuntimeError("Anti-cheat violation: non-zero qfrc_applied or xfrc_applied detected!")

        for _ in range(self.substeps):
            self.state_in.clear_forces()
            self.solver.step(self.state_in, self.state_out, self.control, None, self.sim_dt)
            self.state_in, self.state_out = self.state_out, self.state_in
            self.time_s += self.sim_dt

        return self.observe()

    def observe(self) -> dict[str, Any]:
        m, d = self.native, self.data
        tool_pos = d.qpos[self.tool_q : self.tool_q + 3].copy()
        tool_quat = d.qpos[self.tool_q + 3 : self.tool_q + 7].copy()  # MuJoCo wxyz
        tool_lin_vel = d.qvel[self.tool_dof : self.tool_dof + 3].copy()
        tool_ang_vel = d.qvel[self.tool_dof + 3 : self.tool_dof + 6].copy()

        rot_t = Rotation.from_quat([tool_quat[1], tool_quat[2], tool_quat[3], tool_quat[0]])
        tool_z_world = rot_t.apply(np.array([0.0, 0.0, 1.0]))
        # Pitch angle of tool axis relative to horizontal plane (+deg = nose/blade down, -deg = blade up)
        horiz_tilt_deg = math.degrees(math.asin(float(np.clip(tool_z_world[2], -1.0, 1.0))))
        geom = self.active_tool_geom
        blade_tip_world = tool_pos + rot_t.apply(np.array([0.0, 0.0, geom.blade_tip_z_local_m]))
        handle_waist_world = tool_pos + rot_t.apply(np.array([0.0, 0.0, geom.waist_z_m]))
        handle_butt_world = tool_pos + rot_t.apply(np.array([0.0, 0.0, geom.butt_z_m]))

        # Contact accounting (separate belly-pad-only contact Z heights + 6-slot SDK 2.0.0 TouchSlot proxy!)
        hand_tool_contacts = 0
        hand_table_contacts = 0
        tool_table_contacts = 0
        finger_forces = np.zeros(5, dtype=np.float64)
        # 6-slot skin tactile proxy aligned to SDK 2.0.0 kTouchSlotNum=6: [thumb, index, middle, ring, little, palm]
        touch_slot_normal_n = np.zeros(6, dtype=np.float64)
        touch_slot_shear_n = np.zeros(6, dtype=np.float64)
        belly_mask = np.zeros(5, dtype=bool)
        belly_pad_z_tool_list: list[float] = []
        all_contact_z_tool_list: list[float] = []
        cf = np.zeros(6, dtype=np.float64)

        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
            if (b1 in self.hand_bodies and b2 == self.tool_body) or (b2 in self.hand_bodies and b1 == self.tool_body):
                hand_tool_contacts += 1
                mujoco.mj_contactForce(m, d, ci, cf)
                f_norm = float(abs(cf[0]))
                f_shear = float(math.hypot(float(cf[1]), float(cf[2])))
                f_mag = float(np.linalg.norm(cf[:3]))
                hb = b1 if b1 in self.hand_bodies else b2
                fi = self.body_finger_idx[hb]
                p_tool_local = rot_t.inv().apply(con.pos - tool_pos)
                all_contact_z_tool_list.append(float(p_tool_local[2]))
                if fi >= 0:
                    finger_forces[fi] += f_mag
                    # Check belly pad zone for distal phalanx
                    if hb == int(self.finger_body_ids[fi]):
                        R_hb = d.xmat[hb].reshape(3, 3)
                        p_local = R_hb.T @ (con.pos - d.xpos[hb])
                        zone = self.belly_zones[self.hand.fingers[fi]]
                        if p_local[0] <= zone["x_max_m"] and zone["y_min_m"] <= p_local[1] <= zone["y_max_m"]:
                            belly_mask[fi] = True
                            belly_pad_z_tool_list.append(float(p_tool_local[2]))
                            touch_slot_normal_n[fi] += f_norm
                            touch_slot_shear_n[fi] += f_shear
                elif hb == self.base_body:
                    # Slot 5 (index 5 / slot 6): palm skin contact proxy
                    touch_slot_normal_n[5] += f_norm
                    touch_slot_shear_n[5] += f_shear
            elif (b1 in self.hand_bodies and b2 == 0) or (b2 in self.hand_bodies and b1 == 0):
                hand_table_contacts += 1
                mujoco.mj_contactForce(m, d, ci, cf)
                hb = b1 if b1 in self.hand_bodies else b2
                fi = self.body_finger_idx[hb]
                if fi >= 0 and hb == int(self.finger_body_ids[fi]):
                    R_hb = d.xmat[hb].reshape(3, 3)
                    p_local = R_hb.T @ (con.pos - d.xpos[hb])
                    zone = self.belly_zones[self.hand.fingers[fi]]
                    if p_local[0] <= zone["x_max_m"] and zone["y_min_m"] <= p_local[1] <= zone["y_max_m"]:
                        touch_slot_normal_n[fi] += float(abs(cf[0]))
                        touch_slot_shear_n[fi] += float(math.hypot(float(cf[1]), float(cf[2])))
                elif hb == self.base_body:
                    touch_slot_normal_n[5] += float(abs(cf[0]))
                    touch_slot_shear_n[5] += float(math.hypot(float(cf[1]), float(cf[2])))
            elif (b1 == self.tool_body and b2 == 0) or (b2 == self.tool_body and b1 == 0):
                tool_table_contacts += 1

        q_hand = d.qpos[self.native_hand_q].copy()
        finite_ok = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.qacc).all())

        # True CoM kinetic energy of screwdriver using MuJoCo spatial velocity `d.cvel` at CoM (`xipos`)
        mujoco.mj_comVel(m, d)
        mass_t = float(m.body_mass[self.tool_body])
        cvel_t = d.cvel[self.tool_body]  # [omega_world(3), v_com_world(3)]
        omega_w = cvel_t[:3]
        v_com_w = cvel_t[3:]
        R_i = d.ximat[self.tool_body].reshape(3, 3)
        omega_i = R_i.T @ omega_w
        ke_t = 0.5 * mass_t * float(np.dot(v_com_w, v_com_w)) + 0.5 * float(np.dot(omega_i, m.body_inertia[self.tool_body] * omega_i))

        # Distal belly-pad world positions (for Stage 1 lift clearance & Stage 2 handoff telemetry)
        pad_world_m = np.array(
            [d.xpos[int(self.finger_body_ids[i])] + d.xmat[int(self.finger_body_ids[i])].reshape(3, 3) @ self.pads_local[i] for i in range(5)],
            dtype=np.float64,
        )

        return {
            "time_s": float(self.time_s),
            "q_hand_rad": q_hand,
            "q_hand_cmd_rad": self.current_hand_cmd.copy(),
            "wrist_q": d.qpos[self.native_wrist_q].copy() if self.include_stage1_wrist else np.empty(0, dtype=np.float64),
            "palm_pos_m": d.xpos[self.base_body].copy(),
            "pad_world_m": pad_world_m,
            "tool_pos_m": tool_pos,
            "tool_quat_wxyz": tool_quat,
            "tool_lin_vel_mps": v_com_w.copy(),
            "tool_ang_vel_rps": omega_w.copy(),
            "tool_com_z_actual_m": float(m.body_ipos[self.tool_body, 2]),
            "tool_mass_actual_kg": float(m.body_mass[self.tool_body]),
            "tool_geom": geom.to_dict(),
            "horiz_tilt_deg": float(horiz_tilt_deg),
            "blade_tip_z_m": float(blade_tip_world[2]),
            "handle_waist_world_m": handle_waist_world.copy(),
            "handle_butt_z_m": float(handle_butt_world[2]),
            "hand_tool_contacts": hand_tool_contacts,
            "hand_table_contacts": hand_table_contacts,
            "tool_table_contacts": tool_table_contacts,
            "finger_forces_n": finger_forces,
            "touch_slot_normal_n": touch_slot_normal_n,
            "touch_slot_shear_n": touch_slot_shear_n,
            "belly_pad_contact_mask": belly_mask,
            "belly_pad_contact_z_tool_m": np.asarray(belly_pad_z_tool_list, dtype=np.float64),
            "contact_z_tool_m": np.asarray(all_contact_z_tool_list, dtype=np.float64),
            "tool_kinetic_energy_j": float(ke_t),
            "all_finite": finite_ok,
        }
