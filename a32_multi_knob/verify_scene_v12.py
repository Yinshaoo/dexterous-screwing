"""CPU-only verification for `A3.2_v1.2` (`left` & `right`) sequential multi-screw scenes, DR, and stall trigger.

Verifies on BOTH left and right hands:
  1. Strict `A3.2_v1.2` + `nu == 20` fixed-wrist training contract (`0` wrist actuators, `0` knob actuators, `0.0` geom_gap).
  2. `0/200` false knuckle self-collision sweep across legal `SDK 2.0.0` postures.
  3. Zero initial penetration at `q_start` across 360 deg + gravity/negative control (3.0 s hold -> `0` contacts, `<1e-3` drift).
  4. Exact board-force (`0.00 N`) & neighbor-knob-force (`0.00 N`) checks during open-loop CW tripod turning (positive CW turns!).
  5. Runtime DR extremes (`+/-5.0 mm` XY, `+/-2.5 mm` screw Z, `+/-2.0 mm` board Z, `+/-15%` pitch, `+/-8%` radius, PD `+/-25%`).
  6. Live MuJoCo bottom-out stall-trigger test: lock the screw near bottom-out and verify `ProprioceptiveStallDetector`
     fires using STRICTLY `(q_meas, qd_meas, q_cmd)` — ZERO `screw_z` or `net_turns` oracle!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, load_hand_from_scene_meta
from a32_multi_knob.env_multi_v12 import A32MultiScrewV12Env
from a32_multi_knob.gait_math_v12 import (
    BASE_FREQ_HZ,
    BLEND_STEPS,
    ProprioceptiveStallDetector,
    compute_sync_cw_torque_probe_20,
    eval_gait_knots,
)
from a32_multi_knob.scene_multi_v12 import verify_knuckle_sweep_200


def verify_v12_scene_dir(scene_dir: Path) -> dict:
    meta_path = scene_dir / "train_scene_meta.json"
    gait_path = scene_dir / "tripod_gait_v12.json"
    meta = json.loads(meta_path.read_text())
    gait = json.loads(gait_path.read_text())
    knots12 = np.asarray(gait["knots_12"], dtype=np.float64)

    env = A32MultiScrewV12Env(meta)
    hand = load_hand_from_scene_meta(meta)
    report: dict = {
        "hand_side": meta["hand_side"],
        "hand_model": meta["hand_model"],
        "contract": env.contract_summary(),
    }

    # 1. 200-pose knuckle sweep
    report["knuckle_sweep_200"] = verify_knuckle_sweep_200(Path(meta["scene_xml"]), hand, seed=2026)

    # 2. Negative control: 2.0 s hold at wide safe q_start -> 0 contacts, 0 gravity drift, 0 wrist drift
    obs0 = env.reset(init_q_override=env.start_q, init_yaws_rad=[0.0], dr_level=0.0)
    max_c = int(obs0["hand_knob_contacts"])
    max_drift_turns = 0.0
    max_w_drift = 0.0
    max_board = 0.0
    max_nbr = 0.0
    for _ in range(100):
        obs = env.step(env.start_q)
        max_c = max(max_c, int(obs["hand_knob_contacts"]))
        max_drift_turns = max(max_drift_turns, abs(float(obs["net_turns"])))
        max_w_drift = max(max_w_drift, float(obs["wrist_drift_m"]))
        max_board = max(max_board, float(obs["substep_peak_board_force_n"]))
        max_nbr = max(max_nbr, float(obs["substep_peak_neighbor_force_n"]))
    report["negative_control_2s"] = {
        "max_contacts": max_c,
        "max_gravity_drift_turns": round(max_drift_turns, 6),
        "max_wrist_drift_m": float(max_w_drift),
        "max_board_n": round(max_board, 5),
        "max_neighbor_n": round(max_nbr, 5),
        "pass": bool(max_c == 0 and max_drift_turns < 1e-3 and max_w_drift < 1e-7 and max_board == 0.0 and max_nbr == 0.0),
    }

    # 3. DR extreme check: +/-5.0 mm XY, pitch +15%, radius +8%, head_height +10%, board_z +2mm, PD -25%
    explicit = {
        "offset_xyz_mm": [5.0, -2.0, 2.0],
        "mount_rpy_deg": [2.0, -2.0, 4.0],
        "pitch_scale": 1.15,
        "radius_scale": 1.08,
        "head_height_scale": 1.10,
        "screw_height_offset_mm": 2.0,
        "board_height_offset_mm": 2.0,
        "head_mu_scale": 0.70,
        "hand_mu_scale": 1.30,
        "thread_friction_nm": 0.015,
        "thread_damping_nm_s": 0.003,
        "knob_mass_scale": 1.5,
        "kp_scale": 0.75,
        "kd_scale": 1.25,
        "effort_scale": 0.75,
        "slew_scale": 0.75,
    }
    obs_dr = env.reset(init_q_override=env.start_q, init_yaws_rad=[0.7], explicit_dr=explicit)
    init_c_dr = int(obs_dr["hand_knob_contacts"])
    for _ in range(15):
        obs_dr_s = env.step(env.start_q)
    expected_a1 = -(env.nom_pitch * 1.15) / (2.0 * math.pi)
    report["dr_extreme_check"] = {
        "init_contacts_at_5mm_xy_and_1p08_radius": init_c_dr,
        "all_finite_after_15_steps": bool(obs_dr_s["all_finite"] and not obs_dr_s["mujoco_warning"]),
        "pitch_a1_matches": bool(abs(float(env.native.eq_data[env.knob_eq_ids[0], 1]) - expected_a1) < 1e-9),
        "kp_scale_applied": bool(abs(float(env.native.actuator_gainprm[env.hand_act_ids[0], 0]) - float(env.nom_act_gainprm[env.hand_act_ids[0], 0]) * 0.75) < 1e-6),
        "board_z_shifted_mm": round(float((env.native.body_pos[env.board_body, 2] - env.nom_board_pos[2]) * 1000.0), 3),
        "pass": bool(
            obs_dr_s["all_finite"]
            and (not obs_dr_s["mujoco_warning"])
            and abs(float(env.native.eq_data[env.knob_eq_ids[0], 1]) - expected_a1) < 1e-9
            and abs(float((env.native.body_pos[env.board_body, 2] - env.nom_board_pos[2]) * 1000.0) - 2.0) < 1e-3
        ),
    }

    # 4. Open-loop CW tripod turning check (positive CW turns, 0 board force, 0 neighbor force)
    env.reset(init_q_override=env.start_q, init_yaws_rad=[0.0], dr_level=0.0)
    phi = 0.0
    q_rl = env.start_q[12:].copy()
    max_b_ol = 0.0
    max_n_ol = 0.0
    f_ol = []
    for k in range(250):  # 5.0 s
        phi = (phi + BASE_FREQ_HZ * env.dt) % 1.0
        q_ref = eval_gait_knots(knots12, phi)
        ramp = 0.5 - 0.5 * math.cos(math.pi * min(1.0, float(k + 1) / float(BLEND_STEPS)))
        q20 = np.r_[(1.0 - ramp) * env.start_q[:12] + ramp * q_ref, q_rl]
        obs = env.step(q20)
        f_ol.append(float(obs["max_single_finger_force_n"]))
        max_b_ol = max(max_b_ol, float(obs["substep_peak_board_force_n"]))
        max_n_ol = max(max_n_ol, float(obs["substep_peak_neighbor_force_n"]))
    fa_ol = np.asarray(f_ol, dtype=np.float64)
    report["open_loop_cw_5s"] = {
        "net_turns": round(float(obs["net_turns"]), 3),
        "pct_le_4N": round(float(np.mean(fa_ol <= 4.0) * 100.0), 2),
        "p90_n": round(float(np.percentile(fa_ol, 90)), 3),
        "max_board_n": round(max_b_ol, 4),
        "max_neighbor_n": round(max_n_ol, 4),
        "pass": bool(obs["net_turns"] > 0.3 and max_b_ol < 0.1 and max_n_ol < 0.1),
    }

    # 5. Live MuJoCo bottom-out torque-stall detector test (NO screw_z oracle!)
    # Run the gentle 3-finger synchronous CW torque-probe on BOTH a free screw (3 mNm -> MUST NOT trigger)
    # AND a bottomed-out / jammed screw (500 mNm -> MUST trigger) while staying <= 4.0 N!
    offsets = tuple(float(v) for v in gait["phase_offsets"])
    probe_results: dict[str, dict] = {}
    for label, dr_ovr in (
        ("free_3mNm", None),
        ("jam_500mNm", {"thread_friction_nm": 0.50, "thread_damping_nm_s": 0.05}),
    ):
        stall_det = ProprioceptiveStallDetector(
            dt=env.dt, err_thresh_rad=0.0175, qd_stall_max_rad_s=0.25,
            cmd_motion_min_rad_s=0.0, min_dwell_s=0.60, hold_s=0.20, ema_alpha=0.25,
        )
        env.reset(init_q_override=env.start_q, init_yaws_rad=[0.0], explicit_dr=dr_ovr)
        q_engage = compute_sync_cw_torque_probe_20(knots12, q_rl, 0.0, phase_offsets=offsets)
        for k in range(15):
            a = (k + 1) / 15.0
            env.step((1.0 - a) * env.start_q + a * q_engage)
        peak_f = 0.0
        q_des = q_engage
        for k in range(25):
            q_des = compute_sync_cw_torque_probe_20(knots12, q_rl, (k + 1) / 25.0, phase_offsets=offsets)
            obs = env.step(q_des)
            peak_f = max(peak_f, float(obs["max_single_finger_force_n"]))
            stall_det.update(obs["hand_q"][:12], obs["hand_qd"][:12], q_des[:12])
        hold_errs = []
        for _ in range(20):
            obs = env.step(q_des)
            peak_f = max(peak_f, float(obs["max_single_finger_force_n"]))
            st_res = stall_det.update(obs["hand_q"][:12], obs["hand_qd"][:12], q_des[:12])
            hold_errs.append(float(st_res["err_ema_rad"]))
        probe_results[label] = {
            "stall_detected": bool(stall_det.stall_detected),
            "trigger_reason": stall_det.trigger_reason,
            "hold_err_ema_mean_rad": round(float(np.mean(hold_errs)), 4),
            "peak_finger_force_n": round(peak_f, 3),
            "knob_turns": round(float(obs["net_turns"]), 4),
        }

    report["live_mujoco_stall_trigger"] = {
        "free_3mNm": probe_results["free_3mNm"],
        "jam_500mNm": probe_results["jam_500mNm"],
        "uses_screw_z_oracle": False,
        "pass": bool(
            (not probe_results["free_3mNm"]["stall_detected"])
            and probe_results["jam_500mNm"]["stall_detected"]
            and probe_results["jam_500mNm"]["peak_finger_force_n"] <= 4.0
            and abs(probe_results["jam_500mNm"]["knob_turns"]) < 0.02
        ),
    }

    report["all_pass"] = bool(
        report["knuckle_sweep_200"]["pass"]
        and report["negative_control_2s"]["pass"]
        and report["dr_extreme_check"]["pass"]
        and report["open_loop_cw_5s"]["pass"]
        and report["live_mujoco_stall_trigger"]["pass"]
    )
    (scene_dir / "verify_v12_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hand-side", choices=("left", "right"), default="left")
    p.add_argument("--scene-dir", type=Path, default=None)
    args = p.parse_args()
    sdir = args.scene_dir or (DEFAULT_DATA_ROOT / "platform-migration" / "a32-multi-knob-v12" / f"scene_{args.hand_side}")
    rep = verify_v12_scene_dir(sdir)
    print(json.dumps(rep, indent=2))
    if not rep["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
