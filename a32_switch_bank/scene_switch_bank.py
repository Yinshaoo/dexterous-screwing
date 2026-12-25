"""Newton 1.9 / SolverMuJoCo scene builder & physics environment for Demo 2 (5-Switch Mechanical Bank).

Directly reuses:
  - Official `A3.2_v1.2` (`left` & `right`, wrist-flange `palm_link`, 24 convex hulls/hand) via
    `a32_knob_sim2real.hand_v12` (zero dependency on `robot_sim`).
  - `A3 C++ Control SDK 2.0.0` strict rotary limits, degree conversion, and dual-hand contract via
    `a32_knob_sim2real.sdk_v2`.

Strict physical anti-cheat & provenance contracts enforced at build and runtime:
  - 100% FIXED WRIST (`nu == 20`, zero wrist joints, zero switch actuators).
  - Native MJCF `<tendon><spatial>` conservative over-center bistable detents on `S0-S3` (`1.5-3.2 N`
    peak force, strictly `<= 4.0 N`) and monostable coaxial return spring + transverse snap-dome +
    hysteresis electrical push-on/push-off flip-flop latch on `S4` (both ON and OFF triggered purely
    by downward pressing; spring returns plunger up upon release), ZERO hand-switch welds (`neq == 0`),
    `qfrc_applied == 0`, `xfrc_applied == 0`, and ZERO `qpos` teleporting during `step()`.
  - Hand self-collision and all 24 `A3.2_v1.2` convex collision hulls (including fingernails) kept intact,
    `rigid_gap = 0.0`, with ONLY the 5 documented co-located knuckle-carrier excludes verified directly
    in compiled `m.exclude_signature` and recorded in `scene_meta.json`.
  - Switch actuator/housing meshes are explicitly flagged as parametric pre-STEP CAD proxy geometry matching
    vendor datasheet envelopes (`NKK M2012` / `C&K 7101`, `KCD11`, `PBS-11A` / `Kailh Box`) on `24.0 mm` pitch
    (`72.0 mm` 4-finger span matching `A3.2_v1.2`'s `72.01 mm` MCP span) — NOT manufacturer-certified STEP yet.
  - High-frequency multi-finger cadence claims require a physical `0.5-5.0 Hz` SDK `2.0.0` servo bandwidth and
    rate-limit sweep on real `A3.2_v1.2` hardware before claiming real-robot speed.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import (
    DEFAULT_DATA_ROOT,
    DISTAL_FINGER_LINKS,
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
    A32_URDF_JOINT_ORDER,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)

try:
    import mujoco
except ImportError:  # pragma: no cover - optional for pure-NumPy environments
    mujoco = None

try:
    import newton
except ImportError:  # pragma: no cover - optional outside Newton 1.9 sim env
    newton = None


FINGER_PREFIXES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

# ONLY the 5 co-located 2-axis carrier-bridged knuckle pairs (matching `a32_knob_sim2real` & `a32_screwdriver_reorient`).
# All finger-to-finger and fingernail collisions remain intact.
KNUCKLE_CARRIER_EXCLUDES: tuple[tuple[str, str], ...] = (
    ("palm_link", "thumb_metacarpal_link"),
    ("palm_link", "index_proximal_phalanx_link"),
    ("palm_link", "middle_proximal_phalanx_link"),
    ("palm_link", "ring_proximal_phalanx_link"),
    ("palm_link", "little_proximal_phalanx_link"),
)

# Canonical 5-switch bank specification (left-hand nominal Y; right hand mirrors Y -> -Y with 0.0 mm error).
# Top row pitch = 24.0 mm (-32, -8, +16, +40 mm => 72.0 mm S0..S3 span matching A3.2_v1.2 72.01 mm MCP span).
TOP_ROW_PITCH_M: float = 0.024
TOP_ROW_X_M: float = 0.150
PANEL_TOP_Z_M: float = 0.022
THUMB_PANEL_TOP_Z_M: float = 0.020

SWITCH_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "S0",
        "name": "toggle_s0",
        "joint": "toggle_s0_j",
        "tendon": "toggle_s0_detent",
        "modality": "toggle",
        "mechanics_mode": "bistable_overcenter",
        "assigned_finger": "index",
        "vendor_reference": "NKK M2012SS1W01 / C&K 7101SYZQE / MTS-102 (pre-STEP CAD proxy)",
        "pos_left_m": [TOP_ROW_X_M, -0.032, PANEL_TOP_Z_M + 0.003],
        "joint_type": "hinge",
        "joint_axis": [0.0, 1.0, 0.0],
        "range": [-math.radians(15.0), math.radians(15.0)],
        "off_pos": -math.radians(15.0),
        "on_pos": math.radians(15.0),
        "latch_threshold": math.radians(10.0),
        "contact_lever_arm_m": 0.010,
        "joint_stiffness": 0.0,
        "joint_springref": 0.0,
        "tendon_stiffness": 17000.0,
        "tendon_springlength": 0.00870,
        "tail_local_m": [0.0, 0.0, -0.008],
        "anchor_local_m": [0.0, 0.0, -0.016],
        "damping": 0.0006,
        "frictionloss": 0.0008,
        "armature": 5.0e-6,
        "mass_kg": 0.004,
        "diaginertia": [2.0e-7, 2.0e-7, 2.0e-7],
    },
    {
        "id": "S1",
        "name": "toggle_s1",
        "joint": "toggle_s1_j",
        "tendon": "toggle_s1_detent",
        "modality": "toggle",
        "mechanics_mode": "bistable_overcenter",
        "assigned_finger": "middle",
        "vendor_reference": "NKK M2012SS1W01 / C&K 7101SYZQE / MTS-102 (pre-STEP CAD proxy)",
        "pos_left_m": [TOP_ROW_X_M, -0.008, PANEL_TOP_Z_M + 0.003],
        "joint_type": "hinge",
        "joint_axis": [0.0, 1.0, 0.0],
        "range": [-math.radians(15.0), math.radians(15.0)],
        "off_pos": -math.radians(15.0),
        "on_pos": math.radians(15.0),
        "latch_threshold": math.radians(10.0),
        "contact_lever_arm_m": 0.010,
        "joint_stiffness": 0.0,
        "joint_springref": 0.0,
        "tendon_stiffness": 17000.0,
        "tendon_springlength": 0.00870,
        "tail_local_m": [0.0, 0.0, -0.008],
        "anchor_local_m": [0.0, 0.0, -0.016],
        "damping": 0.0006,
        "frictionloss": 0.0008,
        "armature": 5.0e-6,
        "mass_kg": 0.004,
        "diaginertia": [2.0e-7, 2.0e-7, 2.0e-7],
    },
    {
        "id": "S2",
        "name": "toggle_s2",
        "joint": "toggle_s2_j",
        "tendon": "toggle_s2_detent",
        "modality": "toggle",
        "mechanics_mode": "bistable_overcenter",
        "assigned_finger": "ring",
        "vendor_reference": "NKK M2012SS1W01 / C&K 7101SYZQE / MTS-102 (pre-STEP CAD proxy)",
        "pos_left_m": [TOP_ROW_X_M, 0.016, PANEL_TOP_Z_M + 0.003],
        "joint_type": "hinge",
        "joint_axis": [0.0, 1.0, 0.0],
        "range": [-math.radians(15.0), math.radians(15.0)],
        "off_pos": -math.radians(15.0),
        "on_pos": math.radians(15.0),
        "latch_threshold": math.radians(10.0),
        "contact_lever_arm_m": 0.010,
        "joint_stiffness": 0.0,
        "joint_springref": 0.0,
        "tendon_stiffness": 17000.0,
        "tendon_springlength": 0.00870,
        "tail_local_m": [0.0, 0.0, -0.008],
        "anchor_local_m": [0.0, 0.0, -0.016],
        "damping": 0.0006,
        "frictionloss": 0.0008,
        "armature": 5.0e-6,
        "mass_kg": 0.004,
        "diaginertia": [2.0e-7, 2.0e-7, 2.0e-7],
    },
    {
        "id": "S3",
        "name": "rocker_s3",
        "joint": "rocker_s3_j",
        "tendon": "rocker_s3_detent",
        "modality": "rocker",
        "mechanics_mode": "bistable_overcenter",
        "assigned_finger": "little",
        "vendor_reference": "KCD11 15x10 mm snap-in mini rocker (pre-STEP CAD proxy)",
        "pos_left_m": [TOP_ROW_X_M, 0.040, PANEL_TOP_Z_M + 0.002],
        "joint_type": "hinge",
        "joint_axis": [0.0, 1.0, 0.0],
        "range": [-math.radians(12.0), math.radians(12.0)],
        "off_pos": -math.radians(12.0),
        "on_pos": math.radians(12.0),
        "latch_threshold": math.radians(8.0),
        "contact_lever_arm_m": 0.006,
        "joint_stiffness": 0.0,
        "joint_springref": 0.0,
        "tendon_stiffness": 21000.0,
        "tendon_springlength": 0.00845,
        "tail_local_m": [0.0, 0.0, -0.008],
        "anchor_local_m": [0.0, 0.0, -0.016],
        "damping": 0.0008,
        "frictionloss": 0.0008,
        "armature": 6.0e-6,
        "mass_kg": 0.005,
        "diaginertia": [3.0e-7, 3.0e-7, 3.0e-7],
    },
    {
        "id": "S4",
        "name": "button_s4",
        "joint": "button_s4_j",
        "tendon": "button_s4_detent",
        "modality": "push_button",
        "mechanics_mode": "monostable_tactile_flipflop",
        "assigned_finger": "thumb",
        "vendor_reference": "Kailh Box Jade / Cherry MX Blue + MCU flip-flop latch (or PBS-11A push-push proxy)",
        "pos_left_m": [0.112, -0.056, THUMB_PANEL_TOP_Z_M + 0.004],
        "joint_type": "slide",
        "joint_axis": [0.0, 0.0, 1.0],
        "range": [-0.0038, 0.0],
        "off_pos": 0.0,
        "on_pos": -0.0038,
        "latch_threshold": -0.0030,       # downward click <= -3.0 mm toggles electrical flip-flop latch
        "release_rearm_threshold": -0.0008,  # plunger return >= -0.8 mm re-arms for next downward click
        "contact_lever_arm_m": 1.0,
        "joint_stiffness": 350.0,         # coaxial return spring ensures self-return to z = 0.0 mm on release
        "joint_springref": 0.0024,
        "tendon_stiffness": 12800.0,      # transverse snap-dome creates crisp ~2.12 N peak -> ~1.05 N trough
        "tendon_springlength": 0.00650,
        "tail_local_m": [0.0, 0.0, 0.0],
        "anchor_local_m": [0.006, 0.0, -0.0021],
        "damping": 0.80,
        "frictionloss": 0.05,
        "armature": 0.025,
        "mass_kg": 0.005,
        "diaginertia": [2.0e-7, 2.0e-7, 2.0e-7],
    },
)

# Fixed palm-down hover wrist pose (local +X_palm -> -Z_world, +Z_palm -> +X_world, +Y_palm -> +Y_world).
# Identical for left and right because A3.2_v1.2 right hand is the exact palm-XZ (y -> -y) mirror of left.
FIXED_WRIST_POS_M: tuple[float, float, float] = (0.0, 0.0, 0.105)
FIXED_WRIST_EULER_Y_DEG: float = 90.0

# Safe open-hover pre-approach posture (`>= 15 mm` above all switches & bezel, strictly inside SDK 2.0.0 bounds).
SAFE_HOVER_Q_RAD_20: tuple[float, ...] = (
    0.70, 0.45, 0.25, 0.20,   # thumb (well clear above S4 thumb button)
    0.25, 0.00, 0.30, 0.20,   # index (above S0 toggle)
    0.25, 0.00, 0.30, 0.20,   # middle (above S1 toggle)
    0.25, 0.00, 0.30, 0.20,   # ring (above S2 toggle)
    0.25, 0.00, 0.30, 0.20,   # little (above S3 rocker)
)

DEFAULT_PHYSICS: dict[str, Any] = {
    "physics_dt": 0.0005,              # 2 kHz physics for light switch levers & crisp snap-through
    "control_substeps": 40,            # 50 Hz real-hardware control rate (0.02 s)
    "fixed_wrist": True,
    "hand_kp": 3.2,                    # hardware-safe compliant PD targeting <= 4.0 N contact force
    "hand_kd": 0.14,
    "hand_effort_limit_nm": 0.34,
    "hand_target_rate_rad_s": 5.0,     # nominal slew; must be clamped to measured SDK 2.0.0 hardware bandwidth
    "hand_armature": 0.002,
    "hand_wrist_gravcomp": 1.0,        # gravity compensation on hand links ONLY; all 5 switches have full gravity!
    "switch_friction": [0.85, 0.005, 0.0001],
    "bezel_friction": [0.60, 0.005, 0.0001],
    "hand_friction": [0.95, 0.005, 0.0001],
    "switch_solref": [0.0015, 1.0],    # stiff hard-stop limits (< 0.5 deg sag under 2-3 N detent hold)
    "switch_solimp": [0.98, 0.995, 0.0002, 0.5, 2.0],
    "detent_peak_force_target_n": [1.5, 3.2],
    "hardware_force_redline_n": 4.0,
    "mount_dr_xy_m": 0.0035,
    "mount_dr_z_m": 0.0020,
    "geometry_provenance": {
        "is_manufacturer_certified_step": False,
        "status": "parametric_pre_step_cad_proxy",
        "note": (
            "Switch housings, toggle bats, rocker paddle, and push-button cap use parametric pre-STEP CAD proxy "
            "primitives matched to vendor datasheet envelopes (NKK M2012 / C&K 7101, KCD11, PBS-11A / Kailh Box) "
            "on 24.0 mm top-row pitch (72.0 mm 4-finger span). Swap in convex-decomposed vendor/KiCad STEP meshes "
            "under ${DATA_ROOT}/assets/switch_bank/ (with SHA-256 manifest) prior to sim-to-real RL training."
        ),
    },
    "parameter_status": (
        "All switch detent stiffnesses/pre-compressions (1.5-3.2 N peak force), S4 coaxial return spring + "
        "electrical push-on/push-off flip-flop latch hysteresis, damping, Coulomb frictionloss, contact friction, "
        "hand PD gains (kp=3.2, kd=0.14, effort=0.34 Nm, slew=5.0 rad/s), and hand gravcomp=1.0 (switches experience "
        "full -9.81 m/s^2 gravity) are explicit simulation assumptions — NOT factory-calibrated hardware specs. "
        "High-frequency cadence execution requires a real-robot 0.5-5.0 Hz SDK 2.0.0 servo bandwidth and rate-limit "
        "sweep before claiming hardware speed."
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def side_sign(hand_side: str) -> float:
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    return 1.0 if hand_side == "left" else -1.0


def switch_pos_for_side(spec: dict[str, Any], hand_side: str) -> np.ndarray:
    """Return exact mirror-symmetric world position for a switch on `left` (+y) or `right` (-y)."""
    s = side_sign(hand_side)
    p = np.asarray(spec["pos_left_m"], dtype=np.float64).copy()
    p[1] *= s
    return p


def switch_binary_state(spec: dict[str, Any], q_val: float, *, latched_state: int | None = None) -> int:
    """Decode binary state (`0` = OFF, `1` = ON, `-1` = mid-transition for bistable hinges).

    For `monostable_tactile_flipflop` (`S4`), returns `latched_state` if supplied, otherwise returns
    instantaneous contact-closure state (`1` if depressed past `latch_threshold`, `0` if above release threshold,
    `-1` in hysteresis band).
    """
    if spec.get("mechanics_mode") == "monostable_tactile_flipflop":
        if latched_state is not None:
            return int(latched_state)
        on_thr = float(spec["latch_threshold"])
        off_thr = float(spec.get("release_rearm_threshold", float(spec["off_pos"]) - 0.0008))
        if q_val <= on_thr:
            return 1
        if q_val >= off_thr:
            return 0
        return -1

    thr = float(spec["latch_threshold"])
    if q_val >= thr:
        return 1
    if q_val <= -thr:
        return 0
    return -1


def _append_switch_bank_mjcf(
    root: ET.Element,
    hand_side: str,
    physics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Append desktop panel bezel + 5 articulated pre-STEP proxy switches with passive over-center/snap-dome tendons."""
    s = side_sign(hand_side)
    world = root.find("worldbody")
    tendon = root.find("tendon")
    if tendon is None:
        tendon = ET.SubElement(root, "tendon")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")

    sw_fric = fmt(physics["switch_friction"])
    bz_fric = fmt(physics["bezel_friction"])
    sw_solref = fmt(physics["switch_solref"])
    sw_solimp = fmt(physics["switch_solimp"])

    # Static panel bezel mounted to desktop worldbody (non-moving rigid fixture).
    panel_body = ET.SubElement(world, "body", name="switch_bank_panel", pos="0 0 0")
    # Main top-row bezel plate (X: 128..172 mm, Y: mirrored around s*+4 mm, Z: 0..22 mm)
    ET.SubElement(
        panel_body,
        "geom",
        name="panel_top_row_bezel",
        type="box",
        pos=fmt([TOP_ROW_X_M, s * 0.004, PANEL_TOP_Z_M * 0.5]),
        size=fmt([0.022, 0.056, PANEL_TOP_Z_M * 0.5]),
        rgba="0.16 0.18 0.21 1",
        contype="2",
        conaffinity="1",
        friction=bz_fric,
        solref="0.003 1",
        solimp="0.95 0.99 0.0002",
    )
    # Stepped thumb-row bezel pocket (X: 97..127 mm, Y: centered on s*-56 mm, Z: 0..20 mm)
    ET.SubElement(
        panel_body,
        "geom",
        name="panel_thumb_bezel",
        type="box",
        pos=fmt([0.112, s * -0.056, THUMB_PANEL_TOP_Z_M * 0.5]),
        size=fmt([0.015, 0.016, THUMB_PANEL_TOP_Z_M * 0.5]),
        rgba="0.14 0.16 0.19 1",
        contype="2",
        conaffinity="1",
        friction=bz_fric,
        solref="0.003 1",
        solimp="0.95 0.99 0.0002",
    )

    placed_specs: list[dict[str, Any]] = []
    for spec in SWITCH_SPECS:
        pos = switch_pos_for_side(spec, hand_side)
        sname = spec["name"]
        jname = spec["joint"]
        tname = spec["tendon"]
        housing_name = f"{sname}_housing"
        moving_name = f"{sname}_actuator"
        anc_name = f"{sname}_anchor"
        tail_name = f"{sname}_tail"

        housing = ET.SubElement(panel_body, "body", name=housing_name, pos=fmt(pos))
        ET.SubElement(housing, "site", name=anc_name, pos=fmt(spec["anchor_local_m"]), size="0.0008", rgba="0.9 0.3 0.1 0.5")

        # Visual-only LED status bead next to each switch (zero collision).
        led_offset = [0.014, 0.0, 0.0005] if spec["modality"] != "push_button" else [0.011, 0.0, -0.002]
        ET.SubElement(
            housing,
            "geom",
            name=f"{sname}_led_visual",
            type="sphere",
            pos=fmt(led_offset),
            size="0.0022",
            rgba="0.95 0.22 0.18 1",
            contype="0",
            conaffinity="0",
            group="1",
        )

        # Static bushing / bezel collar (contype=4, collides with hand contype=1, never with own moving lever).
        if spec["modality"] == "toggle":
            ET.SubElement(
                housing,
                "geom",
                name=f"{sname}_bushing",
                type="cylinder",
                pos="0 0 -0.0015",
                size="0.0032 0.0015",
                rgba="0.72 0.74 0.78 1",
                contype="4",
                conaffinity="1",
                friction=bz_fric,
            )
        elif spec["modality"] == "rocker":
            ET.SubElement(
                housing,
                "geom",
                name=f"{sname}_frame",
                type="box",
                pos="0 0 -0.001",
                size="0.0085 0.0058 0.001",
                rgba="0.10 0.10 0.11 1",
                contype="4",
                conaffinity="1",
                friction=bz_fric,
            )
        else:
            ET.SubElement(
                housing,
                "geom",
                name=f"{sname}_collar",
                type="cylinder",
                pos="0 0 -0.002",
                size="0.0072 0.002",
                rgba="0.22 0.24 0.28 1",
                contype="4",
                conaffinity="1",
                friction=bz_fric,
            )

        moving = ET.SubElement(housing, "body", name=moving_name, pos="0 0 0")
        ET.SubElement(
            moving,
            "inertial",
            pos="0 0 0.003" if spec["modality"] == "toggle" else "0 0 0.001",
            mass=fmt([spec["mass_kg"]]),
            diaginertia=fmt(spec["diaginertia"]),
        )
        j_attrs: dict[str, str] = {
            "name": jname,
            "type": spec["joint_type"],
            "axis": fmt(spec["joint_axis"]),
            "range": fmt(spec["range"]),
            "limited": "true",
            "solreflimit": sw_solref,
            "solimplimit": sw_solimp,
            "damping": fmt([spec["damping"]]),
            "frictionloss": fmt([spec["frictionloss"]]),
            "armature": fmt([spec["armature"]]),
        }
        if float(spec.get("joint_stiffness", 0.0)) > 0.0:
            j_attrs["stiffness"] = fmt([spec["joint_stiffness"]])
            j_attrs["springref"] = fmt([spec["joint_springref"]])
        ET.SubElement(moving, "joint", **j_attrs)
        ET.SubElement(moving, "site", name=tail_name, pos=fmt(spec["tail_local_m"]), size="0.0008", rgba="0.1 0.8 0.2 0.5")

        # Parametric pre-STEP CAD proxy actuator geometry (contype=8, conaffinity=1 -> contacts hand only).
        if spec["modality"] == "toggle":
            ET.SubElement(
                moving,
                "geom",
                name=f"{sname}_bat_proxy",
                type="capsule",
                fromto="0 0 0.0005 0 0 0.0105",
                size="0.0016",
                rgba="0.82 0.84 0.88 1",
                contype="8",
                conaffinity="1",
                friction=sw_fric,
                solref="0.003 1",
                solimp="0.95 0.99 0.0002",
            )
        elif spec["modality"] == "rocker":
            ET.SubElement(
                moving,
                "geom",
                name=f"{sname}_paddle_proxy",
                type="box",
                pos="0 0 0.0025",
                size="0.0075 0.0050 0.0025",
                rgba="0.85 0.24 0.16 1",
                contype="8",
                conaffinity="1",
                friction=sw_fric,
                solref="0.003 1",
                solimp="0.95 0.99 0.0002",
            )
        else:
            ET.SubElement(
                moving,
                "geom",
                name=f"{sname}_cap_proxy",
                type="cylinder",
                pos="0 0 0.0025",
                size="0.0062 0.0025",
                rgba="0.18 0.52 0.86 1",
                contype="8",
                conaffinity="1",
                friction=sw_fric,
                solref="0.003 1",
                solimp="0.95 0.99 0.0002",
            )

        # Exclude moving actuator vs static housing & panel so hinge/slide travels freely to hard stops.
        ET.SubElement(contact, "exclude", body1=housing_name, body2=moving_name)
        ET.SubElement(contact, "exclude", body1="switch_bank_panel", body2=moving_name)

        # Passive over-center / snap-dome spatial tendon (nu == 0!).
        sp = ET.SubElement(
            tendon,
            "spatial",
            name=tname,
            stiffness=fmt([spec["tendon_stiffness"]]),
            springlength=fmt([spec["tendon_springlength"]]),
        )
        ET.SubElement(sp, "site", site=anc_name)
        ET.SubElement(sp, "site", site=tail_name)

        placed_specs.append({
            **spec,
            "pos_world_m": pos.tolist(),
            "housing_body": housing_name,
            "moving_body": moving_name,
        })

    return placed_specs


def build_switch_bank_scene(
    out_dir: Path | str,
    *,
    hand_side: str = "left",
    data_root: Path | str = DEFAULT_DATA_ROOT,
    physics_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the 100% fixed-wrist (`nu == 20`) A3.2_v1.2 + 5-Switch Mechanical Bank MJCF & metadata."""
    if hand_side not in VALID_HAND_SIDES:
        raise ValueError(f"Invalid hand_side={hand_side!r}; expected one of {VALID_HAND_SIDES}")
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    droot = Path(data_root).resolve()

    physics = json.loads(json.dumps(DEFAULT_PHYSICS))
    if physics_overrides:
        physics.update(physics_overrides)

    hand: HandAsset = load_hand_asset(A3_HAND_MODEL_V12, hand_side, data_root=droot)
    wrist_pos = np.asarray(FIXED_WRIST_POS_M, dtype=np.float64)
    wrist_rot = Rotation.from_euler("y", math.radians(FIXED_WRIST_EULER_Y_DEG))

    q_hover = clamp_rad_for_sdk2(
        np.asarray(SAFE_HOVER_Q_RAD_20, dtype=np.float64),
        urdf_lo20=hand.limits[:, 0],
        urdf_hi20=hand.limits[:, 1],
    )
    # Verify strict SDK 2.0.0 validity at build time!
    _ = rad_to_sdk2_deg(q_hover, strict=True)

    root = ET.Element("mujoco", model=f"a32_v12_{hand_side}_switch_bank")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(
        root,
        "option",
        timestep=fmt([physics["physics_dt"]]),
        integrator="implicitfast",
        cone="elliptic",
        iterations="100",
        gravity="0 0 -9.81",
    )
    ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(root, "contact")
    ET.SubElement(root, "tendon")

    # Visual ground plane (non-colliding reference surface; panel bezel sits flush at z = 0).
    ET.SubElement(
        world,
        "geom",
        name="bench_floor_visual",
        type="plane",
        pos="0 0 0",
        size="0.5 0.5 0.01",
        rgba="0.28 0.30 0.33 1",
        contype="0",
        conaffinity="0",
        group="1",
    )

    # Append official A3.2_v1.2 hand (24 intact convex hulls, wrist-flange origin palm_link).
    append_hand_mjcf(root, hand, wrist_pos, wrist_rot)

    # Apply configured hand_friction directly onto hand collision geoms in the emitted MJCF as well.
    hand_fric_str = fmt(physics["hand_friction"])
    for geom_el in root.iter("geom"):
        if geom_el.get("name", "").startswith("a32_") and geom_el.get("contype") == "1":
            geom_el.set("friction", hand_fric_str)

    # Explicitly add ONLY the 5 documented co-located knuckle-carrier excludes.
    contact = root.find("contact")
    for b1, b2 in KNUCKLE_CARRIER_EXCLUDES:
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    # Append 5-switch heterogeneous bank (pre-STEP CAD proxy) + passive spatial-tendon detents.
    placed_switches = _append_switch_bank_mjcf(root, hand_side, physics)

    scene_xml = out_path / f"scene_switch_bank_{hand_side}.xml"
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(scene_xml, encoding="utf-8", xml_declaration=True)

    scene_meta: dict[str, Any] = {
        "schema_version": 1,
        "task": "a32_switch_bank_sim2real",
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "hand_urdf": str(hand.source),
        "hand_bundle_digest": hand.bundle_digest,
        "hand_collision_hull_count": int(hand.collision_hull_count),
        "sdk_version": A3_SDK_VERSION,
        "right_hand_linkage_note": RIGHT_HAND_SDK2_LINKAGE_NOTE if hand_side == "right" else "",
        "fixed_wrist": True,
        "expected_nu": 20,
        "wrist_pos_m": wrist_pos.tolist(),
        "wrist_quat_wxyz": quat(wrist_rot).tolist(),
        "hover_qpos_rad": q_hover.tolist(),
        "knuckle_carrier_excludes": [list(p) for p in KNUCKLE_CARRIER_EXCLUDES],
        "belly_pad_zones": pad_belly_zones(hand),
        "top_row_pitch_m": TOP_ROW_PITCH_M,
        "top_row_span_m": TOP_ROW_PITCH_M * 3.0,
        "switches": placed_switches,
        "physics": physics,
        "scene_xml": str(scene_xml),
        "scene_xml_sha256": sha256_file(scene_xml),
        "dual_hand_note": (
            "Left and right bank scenes are exact 0.0 mm Y-mirrors for geometric symmetry verification. "
            "For deployment on a fixed physical board, left/ and right/ policies must still be trained independently "
            "and tracked in dual_hand_manifest.json without weight copying."
        ),
        "high_frequency_hardware_gate": (
            "High-frequency multi-finger cadence claims (e.g., 2-4 flips/s) require an empirical 0.5-5.0 Hz "
            "A3HandApi::setJointAnglesDeg servo bandwidth and rate-limit sweep on real A3.2_v1.2 hardware first."
        ),
    }
    meta_path = out_path / f"scene_meta_{hand_side}.json"
    meta_path.write_text(json.dumps(scene_meta, indent=2) + "\n", encoding="utf-8")
    return scene_meta


class SwitchBankPhysicsEnv:
    """Fixed-wrist (`nu == 20`) Newton 1.9 / SolverMuJoCo CPU physics core for the 5-switch mechanical bank."""

    def __init__(self, scene_meta: dict[str, Any], *, hand: HandAsset | None = None):
        if newton is None or mujoco is None:
            raise RuntimeError("SwitchBankPhysicsEnv requires both `newton` (1.9+) and `mujoco` installed.")
        self.meta = scene_meta
        self.hand = hand or load_hand_from_scene_meta(scene_meta)
        self.physics = scene_meta["physics"]
        self.switches: list[dict[str, Any]] = list(scene_meta["switches"])
        self.sim_dt = float(self.physics["physics_dt"])
        self.substeps = int(self.physics["control_substeps"])
        self.dt = self.sim_dt * self.substeps
        self.hover_q = np.asarray(scene_meta["hover_qpos_rad"], dtype=np.float64).copy()
        self.hand_rate = float(self.physics["hand_target_rate_rad_s"])

        newton.use_coord_layout_targets = True
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.0
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(
            str(scene_meta["scene_xml"]),
            parse_visuals=False,
            enable_self_collisions=True,
            mesh_maxhullvert=64,
        )

        hand_j = [named_index(builder.joint_label, name) for name in self.hand.joints]
        self.q_indices = np.array([builder.joint_q_start[j] for j in hand_j], dtype=int)
        self.dof_indices = np.array([builder.joint_qd_start[j] for j in hand_j], dtype=int)

        kp = float(self.physics["hand_kp"])
        kd = float(self.physics["hand_kd"])
        eff = float(self.physics["hand_effort_limit_nm"])
        arm = float(self.physics["hand_armature"])

        for i, (q_i, dof_i) in enumerate(zip(self.q_indices, self.dof_indices, strict=True)):
            builder.joint_q[q_i] = self.hover_q[i]
            builder.joint_target_q[q_i] = self.hover_q[i]
            builder.joint_target_ke[dof_i] = kp
            builder.joint_target_kd[dof_i] = kd
            builder.joint_effort_limit[dof_i] = eff
            builder.joint_armature[dof_i] = arm
            builder.joint_target_mode[dof_i] = int(newton.JointTargetMode.POSITION)

        # Gravity compensation on A3.2 hand links ONLY; all 5 switch actuators experience FULL gravity!
        hand_links = {node.get("name") for node in ET.parse(self.hand.source).getroot().findall("link")}
        grav_val = float(self.physics["hand_wrist_gravcomp"])
        builder.custom_attributes["mujoco:gravcomp"].values = {
            i: grav_val
            for i, name in enumerate(builder.body_label)
            if str(name).rsplit("/", 1)[-1] in hand_links
        }

        self.model = builder.finalize(device="cpu")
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
        self.pads_local, self.pad_normals_local = pad_frames(self.hand)
        self.s4_latched_state: int = 0
        self.s4_armed: bool = True
        self._resolve_and_verify()
        self.reset()

    def _resolve_and_verify(self) -> None:
        m = self.native
        if int(m.nu) != 20:
            raise AssertionError(f"Expected strictly fixed-wrist nu == 20, got nu={m.nu}")
        if int(m.neq) != 0:
            raise AssertionError(f"Expected zero welds/equality constraints (neq == 0), got neq={m.neq}")
        if int(m.ntendon) != len(self.switches):
            raise AssertionError(f"Expected {len(self.switches)} passive detent tendons, got {m.ntendon}")
        if np.any(np.abs(m.geom_gap) > 1e-9):
            raise AssertionError("Non-zero geom_gap detected; must remain 0.0")

        self.body_mapping = self.solver.mjc_body_to_newton.numpy()[0]

        def mjc_body(name: str) -> int:
            idx = named_index(self.model.body_label, name)
            hits = np.flatnonzero(self.body_mapping == idx)
            if len(hits) != 1:
                raise ValueError(f"Expected 1 native body for {name}, got {hits}")
            return int(hits[0])

        dof_map = self.solver.mjc_jnt_to_newton_dof.numpy()[0]

        def mjc_joint_for_dof(dof_idx: int) -> int:
            hits = np.flatnonzero(dof_map == dof_idx)
            if len(hits) != 1:
                raise ValueError(f"Expected 1 native joint for newton dof {dof_idx}, got {hits}")
            return int(hits[0])

        self.native_hand_jids = np.array([mjc_joint_for_dof(int(d_i)) for d_i in self.dof_indices], dtype=int)
        self.native_hand_q = np.array([int(m.jnt_qposadr[j]) for j in self.native_hand_jids], dtype=int)
        self.native_hand_dof = np.array([int(m.jnt_dofadr[j]) for j in self.native_hand_jids], dtype=int)

        # Map each hand joint to its exact MuJoCo actuator (Newton reorders joints alphabetically).
        jnt_to_act = {int(m.actuator_trnid[ai, 0]): ai for ai in range(int(m.nu))}
        allowed_hand_j = set(self.native_hand_jids.tolist())
        if any(int(j) not in allowed_hand_j for j in m.actuator_trnid[:, 0]):
            raise AssertionError("Actuator contract violation: non-hand actuator detected (must be hand-only nu == 20)")
        self.native_hand_acts = np.array([jnt_to_act[int(j)] for j in self.native_hand_jids], dtype=int)

        eff = float(self.physics["hand_effort_limit_nm"])
        for ai in self.native_hand_acts:
            m.actuator_forcelimited[ai] = 1
            m.actuator_forcerange[ai] = [-eff, eff]

        sw_nj = [named_index(self.model.joint_label, sw["joint"]) for sw in self.switches]
        sw_dofs = [int(self.model.joint_qd_start.numpy()[j]) for j in sw_nj]
        self.switch_jids = np.array([mjc_joint_for_dof(d_i) for d_i in sw_dofs], dtype=int)
        self.switch_q = np.array([int(m.jnt_qposadr[j]) for j in self.switch_jids], dtype=int)
        self.switch_dof = np.array([int(m.jnt_dofadr[j]) for j in self.switch_jids], dtype=int)

        # Ensure compiled switch hard-stop solref/solimp match configured values (also emitted in MJCF XML).
        solref = np.asarray(self.physics["switch_solref"], dtype=np.float64)
        solimp = np.asarray(self.physics["switch_solimp"], dtype=np.float64)
        for jid in self.switch_jids:
            m.jnt_solref[jid] = solref
            m.jnt_solimp[jid] = solimp

        self.nom_actuator_gainprm = m.actuator_gainprm.copy()
        self.nom_actuator_biasprm = m.actuator_biasprm.copy()
        self.nom_actuator_forcerange = m.actuator_forcerange.copy()

        self.base_body = mjc_body(self.hand.base)
        self.panel_body_id = mjc_body("switch_bank_panel")
        self.nom_panel_pos = m.body_pos[self.panel_body_id].copy()
        self.distal_body_ids = np.array([mjc_body(n) for n in DISTAL_FINGER_LINKS], dtype=int)

        self.body_link_names: dict[int, str] = {}
        self.hand_body_ids: set[int] = set()
        self.switch_body_ids: set[int] = {mjc_body(sw["moving_body"]) for sw in self.switches}
        self.panel_all_body_ids: set[int] = {self.panel_body_id} | {mjc_body(sw["housing_body"]) for sw in self.switches}
        self.body_finger_idx: dict[int, int] = {}

        for bid in range(int(m.nbody)):
            short = (
                str(self.model.body_label[self.body_mapping[bid]]).rsplit("/", 1)[-1]
                if bid < len(self.body_mapping) and self.body_mapping[bid] >= 0
                else ""
            )
            self.body_link_names[bid] = short
            cur = bid
            while cur > 0:
                if cur == self.base_body:
                    self.hand_body_ids.add(bid)
                    break
                cur = int(m.body_parentid[cur])
            if bid in self.hand_body_ids:
                for fi, pref in enumerate(FINGER_PREFIXES):
                    if short.startswith(pref):
                        self.body_finger_idx[bid] = fi
                        break

        self.hand_collision_geoms = [
            g for g in range(int(m.ngeom))
            if int(m.geom_bodyid[g]) in self.hand_body_ids
            and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
        ]
        if len(self.hand_collision_geoms) != 24:
            raise AssertionError(
                f"Expected 24 intact A3.2_v1.2 hand collision hulls, got {len(self.hand_collision_geoms)}"
            )

        # P1-3: Apply configured hand_friction directly onto compiled hand collision geoms and verify.
        hand_fric = np.asarray(self.physics["hand_friction"], dtype=np.float64)
        for g in self.hand_collision_geoms:
            m.geom_friction[g] = hand_fric
        if not np.allclose(m.geom_friction[self.hand_collision_geoms], hand_fric, atol=1e-9):
            raise AssertionError("Failed to apply configured hand_friction onto compiled hand collision geoms")

        # P1-3: Assert compiled m.body_gravcomp directly (21 hand links == hand_wrist_gravcomp, 5 switches == 0.0).
        expected_gc = float(self.physics["hand_wrist_gravcomp"])
        if len(self.hand_body_ids) != 21:
            raise AssertionError(f"Expected 21 A3.2_v1.2 hand bodies, found {len(self.hand_body_ids)}")
        for bid in self.hand_body_ids:
            if abs(float(m.body_gravcomp[bid]) - expected_gc) > 1e-6:
                raise AssertionError(
                    f"Hand body {self.body_link_names[bid]} has gravcomp={m.body_gravcomp[bid]} != {expected_gc}"
                )
        for bid in self.switch_body_ids:
            if abs(float(m.body_gravcomp[bid])) > 1e-6:
                raise AssertionError(
                    f"Switch body {self.body_link_names[bid]} has non-zero gravcomp={m.body_gravcomp[bid]} (must be 0.0)"
                )

        # P1-3: Assert all 5 KNUCKLE_CARRIER_EXCLUDES are genuinely active in compiled m.exclude_signature.
        compiled_excludes: set[frozenset[str]] = set()
        for sig in m.exclude_signature:
            b1, b2 = int(sig) >> 16, int(sig) & 0xFFFF
            compiled_excludes.add(frozenset((self.body_link_names.get(b1, ""), self.body_link_names.get(b2, ""))))
        missing_excludes = [pair for pair in KNUCKLE_CARRIER_EXCLUDES if frozenset(pair) not in compiled_excludes]
        if missing_excludes:
            raise AssertionError(f"Missing compiled knuckle-carrier excludes in m.exclude_signature: {missing_excludes}")
        self.compiled_knuckle_exclude_count = len(KNUCKLE_CARRIER_EXCLUDES)

        self.q_cmd = self.hover_q.copy()

    def _update_s4_flipflop(self) -> None:
        """Update S4 monostable push-on/push-off electrical flip-flop latch from physical plunger depth."""
        sw = self.switches[4]
        q_s4 = float(self.data.qpos[self.switch_q[4]])
        if self.s4_armed and q_s4 <= float(sw["latch_threshold"]):
            self.s4_latched_state ^= 1
            self.s4_armed = False
        elif not self.s4_armed and q_s4 >= float(sw["release_rearm_threshold"]):
            self.s4_armed = True

    def contract_summary(self) -> dict[str, Any]:
        m = self.native
        return {
            "hand_model": self.meta["hand_model"],
            "hand_side": self.meta["hand_side"],
            "sdk_version": self.meta["sdk_version"],
            "fixed_wrist": True,
            "nu": int(m.nu),
            "nq": int(m.nq),
            "nv": int(m.nv),
            "neq": int(m.neq),
            "ntendon": int(m.ntendon),
            "n_switches": len(self.switches),
            "hand_collision_hull_count": len(self.hand_collision_geoms),
            "compiled_hand_body_count": len(self.hand_body_ids),
            "compiled_hand_gravcomp": float(np.mean([m.body_gravcomp[b] for b in self.hand_body_ids])),
            "compiled_switch_max_gravcomp": float(np.max([abs(m.body_gravcomp[b]) for b in self.switch_body_ids])),
            "compiled_hand_friction": m.geom_friction[self.hand_collision_geoms[0]].tolist(),
            "compiled_knuckle_exclude_count": int(self.compiled_knuckle_exclude_count),
            "compiled_nexclude_total": int(m.nexclude),
            "s4_mechanics_mode": self.switches[4]["mechanics_mode"],
            "is_manufacturer_certified_step": bool(self.physics["geometry_provenance"]["is_manufacturer_certified_step"]),
            "geometry_provenance_status": self.physics["geometry_provenance"]["status"],
        }

    def reset(
        self,
        *,
        hand_q: np.ndarray | None = None,
        switch_states: tuple[int, ...] | list[int] | None = None,
        zero_hand_torque: bool = False,
        panel_offset_xyz: np.ndarray | None = None,
    ) -> dict[str, Any]:
        m, d = self.native, self.data

        # Apply model-level overrides BEFORE mj_resetData + mj_setConst so derived model constants & BVH stay exact.
        if zero_hand_torque:
            m.actuator_gainprm[:] = 0.0
            m.actuator_biasprm[:] = 0.0
            m.actuator_forcerange[:] = 0.0
        else:
            m.actuator_gainprm[:] = self.nom_actuator_gainprm
            m.actuator_biasprm[:] = self.nom_actuator_biasprm
            m.actuator_forcerange[:] = self.nom_actuator_forcerange

        target_panel_pos = (
            self.nom_panel_pos + np.asarray(panel_offset_xyz, dtype=np.float64)
            if panel_offset_xyz is not None
            else self.nom_panel_pos
        )
        panel_changed = bool(np.any(m.body_pos[self.panel_body_id] != target_panel_pos))
        if panel_changed:
            m.body_pos[self.panel_body_id] = target_panel_pos

        mujoco.mj_resetData(m, d)
        if panel_changed:
            mujoco.mj_setConst(m, d)
            mujoco.mj_resetData(m, d)
        d.qfrc_applied[:] = 0.0
        d.xfrc_applied[:] = 0.0

        q0 = self.hover_q.copy() if hand_q is None else clamp_rad_for_sdk2(
            np.asarray(hand_q, dtype=np.float64),
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        d.qpos[self.native_hand_q] = q0
        d.qvel[self.native_hand_dof] = 0.0
        self.q_cmd = q0.copy()
        d.ctrl[self.native_hand_acts] = self.q_cmd

        states = (0,) * len(self.switches) if switch_states is None else tuple(int(v) for v in switch_states)
        if len(states) != len(self.switches):
            raise ValueError(f"Expected {len(self.switches)} switch states, got {len(states)}")
        for sw, q_adr, st in zip(self.switches, self.switch_q, states, strict=True):
            if sw["mechanics_mode"] == "monostable_tactile_flipflop":
                # Monostable plunger always rests UP at 0.0 mm; logical ON/OFF lives in the electrical flip-flop latch.
                d.qpos[q_adr] = float(sw["off_pos"])
                self.s4_latched_state = int(st)
                self.s4_armed = True
            else:
                d.qpos[q_adr] = float(sw["on_pos"] if st == 1 else sw["off_pos"])
        d.qvel[self.switch_dof] = 0.0

        mujoco.mj_forward(m, d)
        return self.observe()

    def step(self, q20_target_rad: np.ndarray) -> dict[str, Any]:
        """Advance one 50 Hz control step (`40 x 0.5 ms`) with strictly zero external force/torque injection."""
        m, d = self.native, self.data
        target = clamp_rad_for_sdk2(
            np.asarray(q20_target_rad, dtype=np.float64),
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        max_dq = self.hand_rate * self.dt
        delta = np.clip(target - self.q_cmd, -max_dq, max_dq)
        self.q_cmd = clamp_rad_for_sdk2(
            self.q_cmd + delta,
            urdf_lo20=self.hand.limits[:, 0],
            urdf_hi20=self.hand.limits[:, 1],
        )
        d.ctrl[self.native_hand_acts] = self.q_cmd
        d.qfrc_applied[:] = 0.0
        d.xfrc_applied[:] = 0.0

        for _ in range(self.substeps):
            mujoco.mj_step(m, d)
            self._update_s4_flipflop()
        return self.observe()

    def measure_switch_detent_curve(self, switch_idx: int, *, n_samples: int = 61) -> dict[str, Any]:
        """Scan exact passive quasi-static detent resistance force `F(q)` with strictly zero `qfrc_applied`."""
        m, d = self.native, self.data
        sw = self.switches[switch_idx]
        q_adr = int(self.switch_q[switch_idx])
        dof_adr = int(self.switch_dof[switch_idx])
        lo, hi = float(sw["range"][0]), float(sw["range"][1])
        arm = float(sw["contact_lever_arm_m"])

        self.reset()
        qs = np.linspace(lo, hi, n_samples)
        forces_n = np.zeros(n_samples, dtype=np.float64)
        for i, qv in enumerate(qs):
            d.qpos[q_adr] = float(qv)
            d.qvel[dof_adr] = 0.0
            d.qfrc_applied[:] = 0.0
            mujoco.mj_forward(m, d)
            forces_n[i] = float(d.qfrc_passive[dof_adr]) / arm

        peak_n = float(np.max(np.abs(forces_n)))
        mode = sw["mechanics_mode"]
        if mode == "bistable_overcenter":
            mid = 0.5 * (lo + hi)
            neg_side = forces_n[qs < mid]
            pos_side = forces_n[qs > mid]
            # P2-1: Strictly require over-center bistable push-outward sign reversal (reject monostable centering springs!).
            bistable_sign_rev = bool(float(np.min(neg_side)) < 0.0 and float(np.max(pos_side)) > 0.0)
            return {
                "id": sw["id"],
                "modality": sw["modality"],
                "mechanics_mode": mode,
                "peak_force_n": round(peak_n, 4),
                "off_hold_force_n": round(abs(float(forces_n[0])), 4),
                "on_hold_force_n": round(abs(float(forces_n[-1])), 4),
                "midpoint_force_n": round(abs(float(forces_n[n_samples // 2])), 4),
                "has_bistable_sign_reversal": bistable_sign_rev,
                "within_target_1p5_to_3p2_n": bool(1.5 <= peak_n <= 3.2),
                "below_4n_redline": bool(peak_n <= 4.0),
                "curve_valid": bool(bistable_sign_rev and 1.5 <= peak_n <= 3.2 and peak_n <= 4.0),
            }

        # Monostable tactile push-button (S4): positive upward return force everywhere + crisp tactile breakover drop.
        i_peak = int(np.argmax(forces_n))
        z_peak_mm = float(qs[i_peak] * 1000.0)
        f_trough_n = float(np.min(forces_n[qs < float(qs[i_peak])])) if np.any(qs < float(qs[i_peak])) else float(forces_n[0])
        f_min_all_n = float(np.min(forces_n))
        is_monostable_return = bool(f_min_all_n > 0.5)
        has_tactile_drop = bool(z_peak_mm > -2.2 and (peak_n - f_trough_n) >= 0.5)
        return {
            "id": sw["id"],
            "modality": sw["modality"],
            "mechanics_mode": mode,
            "peak_force_n": round(peak_n, 4),
            "peak_depth_mm": round(z_peak_mm, 3),
            "trough_force_n": round(f_trough_n, 4),
            "top_preload_force_n": round(float(forces_n[-1]), 4),
            "min_return_force_n": round(f_min_all_n, 4),
            "is_monostable_return_spring": is_monostable_return,
            "has_tactile_breakover_drop": has_tactile_drop,
            "within_target_1p5_to_3p2_n": bool(1.5 <= peak_n <= 3.2),
            "below_4n_redline": bool(peak_n <= 4.0),
            "curve_valid": bool(is_monostable_return and has_tactile_drop and 1.5 <= peak_n <= 3.2 and peak_n <= 4.0),
        }

    def observe(self) -> dict[str, Any]:
        m, d = self.native, self.data
        q_hand = d.qpos[self.native_hand_q].copy()
        qd_hand = d.qvel[self.native_hand_dof].copy()
        q_sw = d.qpos[self.switch_q].copy()
        qd_sw = d.qvel[self.switch_dof].copy()
        sw_states = [
            switch_binary_state(
                sw,
                float(qv),
                latched_state=self.s4_latched_state if sw["mechanics_mode"] == "monostable_tactile_flipflop" else None,
            )
            for sw, qv in zip(self.switches, q_sw, strict=True)
        ]

        pad_world = np.zeros((5, 3), dtype=np.float64)
        for i, bid in enumerate(self.distal_body_ids):
            pad_world[i] = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ self.pads_local[i]

        hand_switch_contacts = 0
        hand_panel_contacts = 0
        finger_forces_n = np.zeros(5, dtype=np.float64)
        cf6 = np.zeros(6, dtype=np.float64)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            h1, h2 = b1 in self.hand_body_ids, b2 in self.hand_body_ids
            if not (h1 ^ h2):
                continue
            hb = b1 if h1 else b2
            ob = b2 if h1 else b1
            if ob in self.switch_body_ids:
                hand_switch_contacts += 1
            elif ob in self.panel_all_body_ids:
                hand_panel_contacts += 1
            mujoco.mj_contactForce(m, d, ci, cf6)
            fmag = float(np.linalg.norm(cf6[:3]))
            fi = self.body_finger_idx.get(hb)
            if fi is not None:
                finger_forces_n[fi] += fmag

        all_finite = bool(
            np.isfinite(d.qpos).all()
            and np.isfinite(d.qvel).all()
            and np.isfinite(d.qacc).all()
            and np.max(np.abs(d.qfrc_applied)) == 0.0
            and np.max(np.abs(d.xfrc_applied)) == 0.0
        )
        return {
            "q_hand_rad": q_hand,
            "qd_hand_rps": qd_hand,
            "q_cmd_rad": self.q_cmd.copy(),
            "q_err_rad": self.q_cmd - q_hand,
            "q_switch": q_sw,
            "qd_switch": qd_sw,
            "switch_states": sw_states,
            "s4_latched_state": int(self.s4_latched_state),
            "s4_armed": bool(self.s4_armed),
            "pad_world_m": pad_world,
            "hand_switch_contacts": hand_switch_contacts,
            "hand_panel_contacts": hand_panel_contacts,
            "finger_forces_n": finger_forces_n,
            "all_finite": all_finite,
        }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build A3.2_v1.2 5-switch mechanical bank MJCF scene.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hand-side", choices=VALID_HAND_SIDES, default="left")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    meta = build_switch_bank_scene(args.out_dir, hand_side=args.hand_side, data_root=args.data_root)
    print(json.dumps({k: meta[k] for k in ("task", "hand_model", "hand_side", "scene_xml", "expected_nu")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
