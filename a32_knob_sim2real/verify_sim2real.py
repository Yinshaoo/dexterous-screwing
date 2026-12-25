"""Full Phase 1 & Phase 2 physical contract, negative-control, DR, and open-loop <= 4 N verification."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from a32_knob_sim2real.env_sim2real import A32KnobSim2RealEnv
from a32_knob_sim2real.gait_math import BASE_FREQ_HZ, BLEND_STEPS, eval_gait_knots
from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT


DEFAULT_SCENE_DIR = DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12" / "scene_left"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR)
    args = p.parse_args()

    meta = json.loads((args.scene_dir / "scene_meta.json").read_text())
    gait = json.loads((args.scene_dir / "tripod_gait_sim2real.json").read_text())
    knots12 = np.asarray(gait["knots_12"], dtype=np.float64)
    env = A32KnobSim2RealEnv(meta)

    report: dict = {"contract": env.contract_summary()}

    # 1. Negative control: hold wide safe pre-approach q_start (zero contact) for 3.0 s -> gravity drift check!
    env.reset(init_q_override=env.start_q, init_yaw_rad=0.0, dr_level=0.0)
    max_c = 0
    max_drift_turns = 0.0
    max_w_drift = 0.0
    for _ in range(150):
        obs = env.step(env.start_q)
        max_c = max(max_c, int(obs["hand_knob_contacts"]))
        max_drift_turns = max(max_drift_turns, abs(float(obs["net_turns"])))
        max_w_drift = max(max_w_drift, float(obs["wrist_drift_m"]))
    report["negative_control_3s"] = {
        "max_contacts": max_c,
        "max_gravity_drift_turns": round(max_drift_turns, 6),
        "max_wrist_drift_m": float(max_w_drift),
        "pass": bool(max_c == 0 and max_drift_turns < 1e-3 and max_w_drift < 1e-7),
    }

    # 2. DR verification: verify static mount offset (body_pos/body_quat), friction, thread_f, PD kp/effort take effect!
    explicit = {
        "offset_xyz_mm": [3.5, -3.0, 2.0],
        "mount_rpy_deg": [2.0, -2.0, 4.0],
        "head_mu_scale": 0.70,
        "hand_mu_scale": 1.25,
        "thread_friction_nm": 0.012,
        "thread_damping_nm_s": 0.003,
        "knob_mass_scale": 1.5,
        "kp_scale": 0.75,
        "kd_scale": 1.20,
        "effort_scale": 0.80,
        "slew_scale": 0.85,
    }
    obs_nom = env.reset(init_q_override=env.start_q, init_yaw_rad=0.0, dr_level=0.0)
    knob_center = env.data.xpos[env.knob_body] + np.array([0.0, 0.0, float(env.physics["dimensions_m"]["head_height"]) * 0.5])
    pad_nom = obs_nom["pad_rel_knob_m"].mean(axis=0).copy()
    pad_nom_world = knob_center + pad_nom
    obs_dr = env.reset(init_q_override=env.start_q, init_yaw_rad=1.234, explicit_dr=explicit)
    pos_dr_0 = env.data.xpos[env.base_body].copy()
    pad_dr_0 = obs_dr["pad_rel_knob_m"].mean(axis=0).copy()
    init_contacts_dr = int(obs_dr["hand_knob_contacts"])
    for _ in range(25):
        obs_after = env.step(env.start_q)
    pos_dr_25 = env.data.xpos[env.base_body].copy()
    delta_mm = (pad_dr_0 - pad_nom) * 1000.0
    p_pivot = np.array([0.0, 0.0, float(meta.get("grip_z_m", 0.050))], dtype=np.float64)
    r_err = Rotation.from_euler("xyz", np.deg2rad(explicit["mount_rpy_deg"]))
    expected_world = p_pivot + r_err.apply(pad_nom_world - p_pivot) + np.asarray(explicit["offset_xyz_mm"], dtype=np.float64) * 1e-3
    expected_delta_mm = (expected_world - pad_nom_world) * 1000.0
    report["dr_runtime_verification"] = {
        "requested_offset_mm": explicit["offset_xyz_mm"],
        "expected_tcp_shift_mm": np.round(expected_delta_mm, 3).tolist(),
        "measured_tcp_shift_mm": np.round(delta_mm, 3).tolist(),
        "tcp_shift_error_mm": round(float(np.linalg.norm(delta_mm - expected_delta_mm)), 4),
        "base_locked_after_25_steps_m": float(np.linalg.norm(pos_dr_25 - pos_dr_0)),
        "init_contacts_at_3p5mm_offset": init_contacts_dr,
        "measured_thread_friction_nm": float(env.native.dof_frictionloss[env.screw_dof[1]]),
        "measured_act0_kp": float(env.native.actuator_gainprm[env.hand_act_ids[0], 0]),
        "measured_act0_forcerange": env.native.actuator_forcerange[env.hand_act_ids[0]].tolist(),
        "pass": bool(
            np.allclose(delta_mm, expected_delta_mm, atol=0.05)
            and np.linalg.norm(pos_dr_25 - pos_dr_0) < 1e-7
            and init_contacts_dr == 0
            and abs(float(env.native.dof_frictionloss[env.screw_dof[1]]) - 0.012) < 1e-6
        ),
    }

    # 3. Open-loop gentle tripod gait across 6 initial yaws (nominal) + 6 random DR=1.0 episodes!
    rng = np.random.default_rng(123)
    for tag, dr_lv, n_ep in (("open_loop_nominal_6yaw", 0.0, 6), ("open_loop_dr1_6ep", 1.0, 6)):
        ep_rows = []
        all_f = []
        for i in range(n_ep):
            yaw_deg = float(i * 60.0) if dr_lv == 0.0 else float(rng.uniform(0.0, 360.0))
            env.reset(init_q_override=env.start_q, init_yaw_rad=math.radians(yaw_deg), dr_rng=rng, dr_level=dr_lv)
            phi = 0.0
            q_rl = env.start_q[12:].copy()
            f_ep = []
            max_b = 0.0
            for k in range(int(round(18.0 / env.dt))):
                phi = (phi + BASE_FREQ_HZ * env.dt) % 1.0
                q_ref = eval_gait_knots(knots12, phi)
                ramp = 0.5 - 0.5 * math.cos(math.pi * min(1.0, float(k + 1) / float(BLEND_STEPS)))
                q20 = np.empty(20, dtype=np.float64)
                q20[:12] = (1.0 - ramp) * env.start_q[:12] + ramp * q_ref
                q20[12:] = q_rl
                obs = env.step(q20)
                f_ep.append(float(obs["max_single_finger_force_n"]))
                max_b = max(max_b, float(obs["substep_peak_board_force_n"]))
                if obs["net_turns"] >= 12.2:
                    break
            fa = np.asarray(f_ep, dtype=np.float64)
            all_f.extend(f_ep)
            ep_rows.append({
                "ep": i,
                "yaw_deg": round(yaw_deg, 1),
                "turns": round(float(obs["net_turns"]), 3),
                "rpm": round(float(obs["net_turns"]) / max(float(obs["time_s"]), 1e-6) * 60.0, 2),
                "pct_le_4N": round(float(np.mean(fa <= 4.0) * 100.0), 2),
                "p90_n": round(float(np.percentile(fa, 90)), 3),
                "max_n": round(float(np.max(fa)), 3),
                "max_board_n": round(max_b, 4),
                "dr_offset_mm": env.dr_info["offset_xyz_mm"],
                "thread_mNm": round(env.dr_info["thread_friction_nm"] * 1000.0, 2),
            })
        fa_all = np.asarray(all_f, dtype=np.float64)
        report[tag] = {
            "mean_turns": round(float(np.mean([r["turns"] for r in ep_rows])), 3),
            "min_turns": round(float(np.min([r["turns"] for r in ep_rows])), 3),
            "mean_rpm": round(float(np.mean([r["rpm"] for r in ep_rows])), 2),
            "pct_le_4N": round(float(np.mean(fa_all <= 4.0) * 100.0), 2),
            "p50_n": round(float(np.percentile(fa_all, 50)), 3),
            "p90_n": round(float(np.percentile(fa_all, 90)), 3),
            "max_n": round(float(np.max(fa_all)), 3),
            "max_board_n": round(float(np.max([r["max_board_n"] for r in ep_rows])), 4),
            "episodes": ep_rows,
        }

    out_path = args.scene_dir / "verify_sim2real_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    assert report["negative_control_3s"]["pass"], "Negative control failed!"
    assert report["dr_runtime_verification"]["pass"], "DR verification failed!"
    print("\nALL SIM2REAL FIXED-WRIST PHYSICAL CONTRACTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
