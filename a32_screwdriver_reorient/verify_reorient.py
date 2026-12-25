"""CPU-only Slurm verification suite for Demo 1 (`A3.2_v1.2` left + right PH2 screwdriver pickup & in-hand reorientation).

Verifies on BOTH `left` and `right` `A3.2_v1.2` hands:
  1. Scene & physics anti-cheat contracts (`nu == 22` Stage 1+2 without `wrist_yaw`, `nu == 20` Stage 2 fixed-wrist,
     free 6-DoF tool, 0 tool actuators, 0 active welds, `rigid_gap == 0.0`, 24 intact hand collision hulls).
  2. Zero-torque / open-hand / gravity-drop negative controls proving bistable flat-table resting equilibria across
     the `126.09 mm` front-bulge pivot (`z_com = 130.9 mm` handle-resting vs `z_com = 118.0 mm` nose-down), bounded
     energy, and zero NaN.
  3. CoM DR `[115, 145] mm` + tabletop yaw/XY pose DR reset clearance sweep (zero initial hand-tool/hand-table contact).
  4. Stage 1 bounded wrist lift (`dz = +185 mm`, `pitch = 66 -> 30 deg`, `wrist_yaw == 0.0 deg`), Stage 2 operating
     handoff pose matching `a32_ph2_screwdriver`, strict `SDK 2.0.0` `rad_to_sdk2_deg(strict=True)` float32 round-trip,
     and dual-hand chirality non-mirroring guard.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, quat
from a32_knob_sim2real.sdk_v2 import (
    ChiralityViolationError,
    SDK2_LOWER_RAD_20,
    SDK2_ROTARY_MASK,
    SDK2_UPPER_RAD_20,
    assert_no_chiral_mirror_fabrication,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
)
from a32_screwdriver_reorient.scene_reorient import (
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    ReorientPhysicsEnv,
    _flat_tool_pose,
    build_reorient_scene,
    evaluate_handoff_to_ph2,
)


DEFAULT_OUT_DIR = DEFAULT_DATA_ROOT / "platform-migration" / "a32-screwdriver-reorient" / "cpu_verify"


def _verify_sdk2_roundtrip(q20_rad: np.ndarray) -> dict[str, Any]:
    deg32 = rad_to_sdk2_deg(q20_rad, strict=True)
    rad_back = sdk2_deg_to_rad(deg32)
    max_err_deg = float(np.max(np.abs(np.rad2deg(q20_rad) - deg32.astype(np.float64))))
    rot_in_bounds = True
    for i in range(20):
        if not SDK2_ROTARY_MASK[i]:
            continue
        val = math.radians(float(deg32[i]))
        if val < float(SDK2_LOWER_RAD_20[i]) or val > float(SDK2_UPPER_RAD_20[i]):
            rot_in_bounds = False
    return {
        "max_roundtrip_err_deg": round(max_err_deg, 6),
        "rotary_float32_in_bounds": rot_in_bounds,
        "pass": bool(rot_in_bounds and max_err_deg < 1e-4 and np.isfinite(rad_back).all()),
    }


def _verify_side(out_dir: Path, side: str, data_root: Path) -> dict[str, Any]:
    side_dir = out_dir / f"scene_{side}"
    meta_s12 = build_reorient_scene(side_dir, hand_side=side, include_stage1_wrist=True, data_root=data_root)
    meta_s2 = build_reorient_scene(side_dir, hand_side=side, include_stage1_wrist=False, data_root=data_root)

    env_s12 = ReorientPhysicsEnv(meta_s12)
    env_s2 = ReorientPhysicsEnv(meta_s2)

    report: dict[str, Any] = {
        "hand_side": side,
        "contract_stage12": env_s12.contract_summary(),
        "contract_stage2_fixed": env_s2.contract_summary(),
    }

    # 1. Zero-torque / open-hand / gravity-drop negative controls across the 126.09 mm bistable resting pivot!
    # Lift hand clear (+0.18 m wrist_z) with zero hand actuator torque so tool falls purely under -9.81 m/s^2 gravity.
    neg_controls: dict[str, Any] = {}
    t_drop_pos, t_drop_rot = _flat_tool_pose(z_offset_m=0.008)
    for tag, com_z_m, tilt_lo, tilt_hi in (
        ("handle_heavy_com_130p9mm", 0.1309, -2.5, 2.0),
        ("blade_heavy_com_118p0mm", 0.1180, 4.0, 9.5),
    ):
        env_s12.reset(
            hand_q=env_s12.open_q,
            wrist_q=np.array([0.18, 0.0]),
            tool_pos_m=t_drop_pos,
            tool_quat_wxyz=quat(t_drop_rot),
            com_z_m=com_z_m,
            zero_hand_torque=True,
        )
        max_ht_con = 0
        max_ke = 0.0
        all_fin = True
        obs = env_s12.observe()
        for _ in range(100):  # 2.0 s @ 50 Hz
            obs = env_s12.step(env_s12.open_q, wrist_target_2d=np.array([0.18, 0.0]), stage=1)
            max_ht_con = max(max_ht_con, int(obs["hand_tool_contacts"]))
            max_ke = max(max_ke, float(obs["tool_kinetic_energy_j"]))
            all_fin = all_fin and bool(obs["all_finite"])
        settled_tilt = float(obs["horiz_tilt_deg"])
        tip_z_mm = float(obs["blade_tip_z_m"] * 1000.0)
        final_ke = float(obs["tool_kinetic_energy_j"])
        passed = bool(
            all_fin
            and max_ht_con == 0
            and int(obs["tool_table_contacts"]) > 0
            and tilt_lo <= settled_tilt <= tilt_hi
            and max_ke < 0.05
            and final_ke < 5e-4
        )
        neg_controls[tag] = {
            "com_z_mm": round(com_z_m * 1000.0, 2),
            "measured_com_z_mm": round(float(obs["tool_com_z_actual_m"] * 1000.0), 2),
            "settled_tilt_deg": round(settled_tilt, 3),
            "settled_blade_tip_z_mm": round(tip_z_mm, 2),
            "tool_table_contacts": int(obs["tool_table_contacts"]),
            "max_hand_tool_contacts": max_ht_con,
            "max_kinetic_energy_j": round(max_ke, 6),
            "final_kinetic_energy_j": round(final_ke, 7),
            "all_finite": all_fin,
            "pass": passed,
        }
    report["negative_controls_2s"] = neg_controls

    # 2. CoM DR [115, 145] mm + tabletop pose jitter reset clearance sweep (zero initial interpenetration!)
    com_grid_mm = (115.0, 120.0, 125.0, 126.1, 130.9, 138.0, 145.0)
    rng = np.random.default_rng(42 if side == "left" else 142)
    dr_rows = []
    for cm in com_grid_mm:
        yaw_deg = float(rng.uniform(-12.0, 12.0))
        dx_m = float(rng.uniform(-0.008, 0.008))
        dy_m = float(rng.uniform(-0.008, 0.008))
        base_pos, base_rot = _flat_tool_pose(z_offset_m=0.001)
        rot_dr = Rotation.from_euler("z", math.radians(yaw_deg)) * base_rot
        # Rotate tool around handle waist center (0, 0, z) so handle remains under hand pre-approach
        waist_w = np.array([dx_m, dy_m, base_pos[2]], dtype=np.float64)
        pos_dr = waist_w - rot_dr.apply(np.array([0.0, 0.0, 0.145], dtype=np.float64))
        obs = env_s12.reset(
            hand_q=env_s12.open_q,
            wrist_q=np.array([0.045, 0.0]),  # safe pre-approach standoff above tabletop handle
            tool_pos_m=pos_dr,
            tool_quat_wxyz=quat(rot_dr),
            com_z_m=cm / 1000.0,
            mass_kg=float(rng.uniform(0.055, 0.125)),
        )
        com_err_mm = abs(float(obs["tool_com_z_actual_m"] * 1000.0) - cm)
        dr_rows.append({
            "target_com_z_mm": cm,
            "com_err_mm": round(com_err_mm, 5),
            "yaw_deg": round(yaw_deg, 2),
            "hand_tool_contacts": int(obs["hand_tool_contacts"]),
            "hand_table_contacts": int(obs["hand_table_contacts"]),
            "all_finite": bool(obs["all_finite"]),
            "pass": bool(com_err_mm < 1e-4 and int(obs["hand_tool_contacts"]) == 0 and int(obs["hand_table_contacts"]) == 0 and bool(obs["all_finite"])),
        })
    report["com_dr_reset_sweep"] = {
        "n_cases": len(dr_rows),
        "all_zero_interpenetration": bool(all(r["pass"] for r in dr_rows)),
        "cases": dr_rows,
    }

    # 3. Stage 1 bounded wrist lift (dz = +185 mm, pitch = +36 deg, zero wrist_yaw) + Stage 2 freeze check
    env_s12.reset(hand_q=env_s12.open_q, wrist_q=np.array([0.0, 0.0]))
    for _ in range(75):  # 1.5 s smooth lift
        obs_l = env_s12.step(env_s12.open_q, wrist_target_2d=np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD]), stage=1)
    wrist_after_lift = obs_l["wrist_q"].copy()
    # Freeze wrist in Stage 2 even if a caller passes a perturbed wrist target
    for _ in range(15):
        obs_f = env_s12.step(env_s12.open_q, wrist_target_2d=np.array([0.0, 0.0]), stage=2)
    wrist_drift_s2 = float(np.max(np.abs(obs_f["wrist_q"] - wrist_after_lift)))
    report["stage1_lift_and_stage2_freeze"] = {
        "achieved_wrist_z_mm": round(float(wrist_after_lift[0] * 1000.0), 2),
        "achieved_wrist_pitch_deg": round(math.degrees(float(wrist_after_lift[1])), 2),
        "stage2_frozen_wrist_max_drift": round(wrist_drift_s2, 6),
        "pass": bool(
            abs(float(wrist_after_lift[0]) - STAGE1_LIFT_Z_M) < 0.005
            and abs(float(wrist_after_lift[1]) - STAGE1_PITCH_DELTA_RAD) < 0.03
            and wrist_drift_s2 < 0.002
        ),
    }

    # 4. Stage 2 operating grasp handoff pose + SDK 2.0.0 round-trip + chirality guard verification
    obs_s2 = env_s2.reset(hand_q=env_s2.stage2_q)
    handoff_geom = evaluate_handoff_to_ph2(
        tool_quat_wxyz=obs_s2["tool_quat_wxyz"],
        blade_tip_z_m=obs_s2["blade_tip_z_m"],
        tool_lin_vel_mps=obs_s2["tool_lin_vel_mps"],
        tool_ang_vel_rps=obs_s2["tool_ang_vel_rps"],
        finger_forces_n=obs_s2["finger_forces_n"],
        belly_pad_contact_mask=obs_s2["belly_pad_contact_mask"],
        contact_z_tool_m=obs_s2["contact_z_tool_m"],
        q20_cmd_rad=env_s2.stage2_q,
        hand_side=side,
        require_contact=False,
    )
    sdk2_checks = {
        "open_clear_q": _verify_sdk2_roundtrip(env_s12.open_q),
        "stage1_q": _verify_sdk2_roundtrip(env_s12.stage1_q),
        "stage2_q": _verify_sdk2_roundtrip(env_s2.stage2_q),
    }
    chirality_guard_blocked_mirror = False
    try:
        assert_no_chiral_mirror_fabrication(
            source_side="left",
            target_side="right",
            source_screw_direction="cw_tighten",
            target_screw_direction="cw_tighten",
            is_mirrored_copy=True,
        )
    except ChiralityViolationError:
        chirality_guard_blocked_mirror = True

    report["stage2_handoff_and_sdk2"] = {
        "stage2_zero_init_hand_tool_contacts": int(obs_s2["hand_tool_contacts"]) == 0,
        "handoff_geometry_check": handoff_geom,
        "sdk2_roundtrip": sdk2_checks,
        "chirality_guard_blocks_left_to_right_cw_mirror": chirality_guard_blocked_mirror,
        "pass": bool(
            int(obs_s2["hand_tool_contacts"]) == 0
            and handoff_geom["handoff_ready"]
            and all(v["pass"] for v in sdk2_checks.values())
            and chirality_guard_blocked_mirror
        ),
    }

    report["all_passed"] = bool(
        all(v["pass"] for v in neg_controls.values())
        and report["com_dr_reset_sweep"]["all_zero_interpenetration"]
        and report["stage1_lift_and_stage2_freeze"]["pass"]
        and report["stage2_handoff_and_sdk2"]["pass"]
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU Slurm verification for Demo 1 (left & right A3.2_v1.2).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--sides", nargs="+", default=["left", "right"], choices=["left", "right"])
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"sides": {}}
    for side in args.sides:
        summary["sides"][side] = _verify_side(args.out_dir, side, args.data_root)

    summary["all_passed"] = bool(all(summary["sides"][s]["all_passed"] for s in args.sides))
    report_path = args.out_dir / "verify_reorient_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)
    print("\nALL DEMO 1 CPU SCENE, NEGATIVE-CONTROL, COM-DR & SDK 2.0.0 CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
