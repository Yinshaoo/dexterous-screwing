"""Step 3 verification: overhead grasp + Jacobian radial clamp + negative controls + single stroke."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from a32_ph2_screwdriver.cyclic_gait import CylindricalGaitController
from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv
from a32_ph2_screwdriver.scene_ph2 import build_ph2_scene, fit_overhead_grasp


def main() -> None:
    out_dir = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-verify")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit zero-penetration overhead grasp
    grasp = fit_overhead_grasp(out_dir, tilt_deg=16.0, yaw_deg=0.0, thumb_z_m=0.315, finger_z_m=0.285)
    (out_dir / "grasp.json").write_text(json.dumps(grasp, indent=2) + "\n")
    print("=== Fitted Overhead Grasp Audit ===")
    print("  cost:", round(grasp["cost"], 4), "palm_gap_mm:", grasp["palm_handle_gap_mm"], "min_self_mm:", grasp["min_interfinger_gap_mm"])
    for f, info in grasp["pad_audit"].items():
        print(f"  {f:7s}: err={info['pos_err_mm']:5.2f}mm  ndot={info['normal_dot']:+.3f}  gap={info['handle_gap_mm']:+5.2f}mm")

    pos = np.asarray(grasp["mount_position_m"])
    rot = Rotation.from_quat(np.asarray(grasp["mount_quaternion_wxyz"])[[1, 2, 3, 0]])
    q_home = np.asarray(grasp["joint_position_rad"])

    scene_xml = out_dir / "a32_ph2_scene.xml"
    meta = build_ph2_scene(scene_xml, hand_pos=pos, hand_rot=rot, include_wrist=True)
    (out_dir / "scene_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    env = A32PH2ScrewdriverEnv(scene_xml, q_home, meta["physics"], include_wrist=True)
    contract = env.contract_summary()
    print("\n=== Physics Contract ===")
    print(json.dumps(contract, indent=2))

    # 2. NEGATIVE CONTROL A: 3.0s static radial clamp (zero tangential drive -> zero drift!)
    ctrl = CylindricalGaitController(env, q_home)
    static_rows = []
    row = env.reset()
    dr_clamp = np.array([-0.0045, -0.0045, -0.0045, -0.0045, 0.0])
    daz_zero = np.zeros(5)
    for k in range(150):  # 3.0 s
        a = min(1.0, (k + 1) / 5.0)  # crisp 0.10s seat before gravity can tilt free tool
        q_cmd = ctrl.solve_finger_targets(a * dr_clamp, daz_zero, use_upright_axis=True)
        w_cmd = ctrl.wrist_stabilize(row, z_preload_m=-0.0005, xy_gain=0.4)
        row = env.step(q_cmd, wrist=w_cmd)
        static_rows.append(row)

    static_summary = {
        "seconds": static_rows[-1]["time_s"],
        "screw_turns": static_rows[-1]["screw_turns"],
        "tool_turns": static_rows[-1]["tool_turns"],
        "max_tilt_deg": max(r["tool_tilt_deg"] for r in static_rows),
        "max_tip_xy_mm": max(float(np.linalg.norm(r["tip_slot_error_m"][:2])) * 1000.0 for r in static_rows),
        "end_bit_force_n": static_rows[-1]["bit_normal_force_n"],
        "end_finger_loads": static_rows[-1]["finger_normal_load_n"],
        "end_thumb_opp_cos": static_rows[-1]["thumb_opposition_cosine"],
        "warnings": static_rows[-1]["numerical_warnings"],
    }
    print("\n=== Negative Control A: 3s Static Hold ===")
    print(json.dumps(static_summary, indent=2))

    # 3. MECHANISM_TEST_ONLY: light radial guide + 0.015 Nm external test torque on free tool
    ctrl_m = CylindricalGaitController(env, q_home)
    row = env.reset()
    mech_rows = []
    dr_guide = np.array([-0.0010, -0.0010, -0.0010, -0.0010, 0.0])
    for k in range(50):  # 1.0 s
        q_cmd = ctrl_m.solve_finger_targets(dr_guide, np.zeros(5), use_upright_axis=True)
        w_cmd = ctrl_m.wrist_stabilize(row, z_preload_m=-0.0003, xy_gain=0.2)
        row = env.step(q_cmd, wrist=w_cmd, mechanism_test_torque_nm=0.015)
        mech_rows.append(row)
    mech_summary = {
        "scope": "MECHANISM_TEST_ONLY (external tool torque, never used in controller/RL)",
        "screw_turns": mech_rows[-1]["screw_turns"],
        "tool_turns": mech_rows[-1]["tool_turns"],
        "screw_depth_mm": mech_rows[-1]["screw_depth_m"] * 1000.0,
        "max_pitch_error_mm": max(abs(r["pitch_error_m"]) for r in mech_rows) * 1000.0,
        "max_tilt_deg": max(r["tool_tilt_deg"] for r in mech_rows),
        "bit_contacts_end": mech_rows[-1]["bit_slot_contacts"],
    }
    print("\n=== Mechanism Test (PH2 Bit -> Screw Helical Coupling) ===")
    print(json.dumps(mech_summary, indent=2))

    # 4. SINGLE PURE-COUPLE CYLINDRICAL FINGER STROKE (0.2s seat + 0.8s 36-deg CW drive + 0.2s hold)
    def run_stroke(scene_path: Path):
        e = A32PH2ScrewdriverEnv(scene_path, q_home, meta["physics"], include_wrist=True)
        c = CylindricalGaitController(e, q_home)
        r = e.reset()
        rows = []
        stroke_rad = np.deg2rad(36.0)
        for k in range(60):  # 1.2 s
            if k < 10:
                a = (k + 1) / 10.0
                daz = np.zeros(5)
                dr = a * dr_clamp
            elif k < 50:
                a = (k - 9) / 40.0
                daz = np.array([-a * stroke_rad] * 4 + [0.0])  # ALL 4 fingers sweep CW together!
                dr = dr_clamp
            else:
                daz = np.array([-stroke_rad] * 4 + [0.0])
                dr = dr_clamp
            q_c = c.solve_finger_targets(dr, daz, use_upright_axis=True)
            w_c = c.wrist_stabilize(r, z_preload_m=-0.0005, xy_gain=0.4)
            r = e.step(q_c, wrist=w_c)
            rows.append(r)
        return rows

    stroke_rows = run_stroke(scene_xml)
    stroke_summary = {
        "seconds": stroke_rows[-1]["time_s"],
        "screw_turns": stroke_rows[-1]["screw_turns"],
        "screw_deg": stroke_rows[-1]["screw_turns"] * 360.0,
        "tool_deg": stroke_rows[-1]["tool_turns"] * 360.0,
        "supported_deg": sum(r["supported_forward_turns"] for r in stroke_rows) * 360.0,
        "max_tilt_deg": max(r["tool_tilt_deg"] for r in stroke_rows),
        "max_tip_xy_mm": max(float(np.linalg.norm(r["tip_slot_error_m"][:2])) * 1000.0 for r in stroke_rows),
        "max_hand_force_n": max(r["hand_tool_normal_force_n"] for r in stroke_rows),
        "min_bit_contacts_after_seat": min(r["bit_slot_contacts"] for r in stroke_rows[5:]),
        "end_finger_loads": stroke_rows[-1]["finger_normal_load_n"],
        "warnings": stroke_rows[-1]["numerical_warnings"],
    }
    print("\n=== Single Cylindrical Pure-Couple Finger Stroke ===")
    print(json.dumps(stroke_summary, indent=2))

    # 5. NEGATIVE CONTROL B: Identical stroke with bit-screw contact disabled (must give ~0.0000 turns!)
    off_xml = out_dir / "a32_ph2_bit_off.xml"
    build_ph2_scene(off_xml, hand_pos=pos, hand_rot=rot, include_wrist=True, disable_screw_contacts=True)
    off_rows = run_stroke(off_xml)
    off_summary = {
        "screw_turns": off_rows[-1]["screw_turns"],
        "screw_deg": off_rows[-1]["screw_turns"] * 360.0,
        "tool_deg": off_rows[-1]["tool_turns"] * 360.0,
        "max_bit_contacts": max(r["bit_slot_contacts"] for r in off_rows),
    }
    print("\n=== Negative Control B: Bit Contact Disabled ===")
    print(json.dumps(off_summary, indent=2))

    report = {
        "contract": contract,
        "grasp": grasp,
        "static_hold_control": static_summary,
        "mechanism_test": mech_summary,
        "single_stroke": stroke_summary,
        "bit_off_control": off_summary,
    }
    (out_dir / "verify_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
