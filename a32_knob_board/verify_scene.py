"""Step 1+2 remote Slurm verification for A3.2 + 25 mm 6-Lobe Star Knob Board on Newton/MuJoCo."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from a32_knob_board.env_knob import A32KnobBoardEnv
from a32_knob_board.scene_knob import fit_knob_tripod_grasp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-knob-board/scene"),
    )
    args = p.parse_args()
    if os.uname().nodename != "TenseiNode1" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside a Slurm job on TenseiNode1")

    t0 = time.monotonic()
    print("=== 1. Fitting A3.2 palm-down tripod grasp on 25 mm 6-lobe star knob (360-deg peak safe) ===", flush=True)
    meta = fit_knob_tripod_grasp(args.out_dir)
    fit = meta["tripod_fit"]
    print("360-deg clearances:", json.dumps(fit["clearances_360"], indent=2), flush=True)
    print("Pad inward cosines:", [round(v, 3) for v in fit["pad_inward_cos"]],
          "height_spread_mm:", round(fit["pad_height_spread_m"] * 1000.0, 2), flush=True)

    print("=== 2. Compiling Newton SolverMuJoCo env & verifying contracts ===", flush=True)
    q0 = np.asarray(meta["initial_qpos_rad"], dtype=np.float64)
    env = A32KnobBoardEnv(Path(meta["scene_xml"]), q0, meta["physics"], meta["belly_pad_zones"])
    contract = env.contract_summary()
    print("Contract:", json.dumps(contract, indent=2), flush=True)

    # 3a. 6 s static hold negative control across 3 distinct yaw phases (0, 20, 40 deg)
    print("=== 3a. 6 s Static Hold Negative Control ===", flush=True)
    max_drift = 0.0
    max_pitch_err = 0.0
    any_warn = False
    for yaw_deg in (0.0, 20.0, 40.0):
        env.reset(init_yaw_rad=math.radians(yaw_deg))
        for _ in range(100):  # 2 s per phase = 6 s total
            obs = env.step(q0, auto_wrist_follow=True)
            max_drift = max(max_drift, abs(obs["net_turns"]))
            max_pitch_err = max(max_pitch_err, abs(obs["pitch_residual_m"]))
            any_warn = any_warn or obs["mujoco_warning"]
    static_ctrl = {
        "duration_s": 6.0,
        "tested_yaws_deg": [0.0, 20.0, 40.0],
        "max_abs_drift_turns": float(max_drift),
        "max_pitch_error_m": float(max_pitch_err),
        "mujoco_warning": bool(any_warn),
        "max_wrist_yaw_deg": float(abs(obs["wrist_yaw_deg"])),
        "passed": bool(max_drift < 0.002 and max_pitch_err < 0.0002 and not any_warn),
    }
    print("Static hold:", json.dumps(static_ctrl), flush=True)

    # 3b. 3 s open-finger no-contact negative control
    print("=== 3b. 3 s Open-Finger No-Contact Negative Control ===", flush=True)
    env.reset(init_yaw_rad=math.radians(17.5))
    q_open = q0.copy()
    q_open[:12] = np.maximum(env.hand.limits[:12, 0] + 0.02, q0[:12] - 0.35)
    max_open_con = 0
    max_open_turns = 0.0
    for step_i in range(150):
        obs = env.step(q_open, auto_wrist_follow=True)
        if step_i >= 15:
            max_open_con = max(max_open_con, obs["hand_knob_contacts"])
        max_open_turns = max(max_open_turns, abs(obs["net_turns"]))
    nocontact_ctrl = {
        "duration_s": 3.0,
        "post_open_max_contacts": int(max_open_con),
        "max_abs_turns": float(max_open_turns),
        "passed": bool(max_open_con == 0 and max_open_turns < 0.002),
    }
    print("No-contact hold:", json.dumps(nocontact_ctrl), flush=True)

    # 4. Isolated Mechanism Helical Verification Test (explicitly labeled mechanism-only, NOT RL)
    print("=== 4. Mechanism Helical Verification Test (External Torque on Isolated MjData, NOT RL) ===", flush=True)
    env.reset(init_yaw_rad=0.0)
    mech_data = mujoco.MjData(env.native)
    mech_data.qpos[:] = env.data.qpos[:]
    mech_data.qpos[env.native_hand_q] = q_open
    mech_data.qvel[:] = 0.0
    mujoco.mj_forward(env.native, mech_data)
    start_theta = float(mech_data.qpos[env.screw_q[1]])
    start_z = float(mech_data.qpos[env.screw_q[0]])
    mech_max_pitch = 0.0
    for _ in range(1600):  # 0.8 s at dt=0.0005 s
        mech_data.qfrc_applied[:] = 0.0
        mech_data.qfrc_applied[env.screw_dof[1]] = 0.006  # 6 mNm tightening torque (mechanism test only)
        mech_data.ctrl[:20] = q_open
        mech_data.ctrl[20] = float(np.clip(mech_data.qpos[env.screw_q[0]], *env.wrist_z_bounds))
        mujoco.mj_step(env.native, mech_data)
        pr = float(mech_data.qpos[env.screw_q[0]] + env.pitch * mech_data.qpos[env.screw_q[1]] / (2.0 * math.pi))
        mech_max_pitch = max(mech_max_pitch, abs(pr))
        if mech_data.qpos[env.screw_q[0]] <= -0.011:
            break
    d_turns = float((mech_data.qpos[env.screw_q[1]] - start_theta) / (2.0 * math.pi))
    d_z = float(mech_data.qpos[env.screw_q[0]] - start_z)
    expected_dz = -env.pitch * d_turns
    mech_test = {
        "label": "MECHANISM_TEST_ONLY_NOT_RL",
        "applied_hinge_torque_nm": 0.006,
        "delta_turns": float(d_turns),
        "delta_z_m": float(d_z),
        "expected_delta_z_m": float(expected_dz),
        "helical_advance_err_m": float(abs(d_z - expected_dz)),
        "max_pitch_residual_m": float(mech_max_pitch),
        "passed": bool(d_turns > 1.0 and abs(d_z - expected_dz) < 0.0001 and mech_max_pitch < 0.0002),
    }
    print("Mechanism test:", json.dumps(mech_test), flush=True)

    # 5. Rapid 6.5 rad/s random finger motion numerical stability & throughput benchmark
    print("=== 5. 5 s High-Speed (6.5 rad/s) Stability & Throughput Benchmark ===", flush=True)
    env.reset(init_yaw_rad=math.radians(23.0))
    rng = np.random.default_rng(123)
    lo12 = np.maximum(env.hand.limits[:12, 0], np.asarray(meta["physics"]["natural_flexion_floor_rad"]))
    hi12 = env.hand.limits[:12, 1]
    t_b0 = time.monotonic()
    stab_warn = False
    stab_finite = True
    stab_max_pitch = 0.0
    stab_max_force = 0.0
    stab_max_board = 0.0
    stab_con = 0
    stab_pad = 0
    cmd = q0.copy()
    n_bench = 250
    for _ in range(n_bench):
        act = rng.uniform(-1.0, 1.0, size=12)
        cmd[:12] = np.clip(cmd[:12] + act * 6.5 * env.dt, lo12, hi12)
        obs = env.step(cmd, auto_wrist_follow=True)
        stab_warn = stab_warn or obs["mujoco_warning"]
        stab_finite = stab_finite and obs["all_finite"]
        stab_max_pitch = max(stab_max_pitch, abs(obs["pitch_residual_m"]))
        stab_max_force = max(stab_max_force, obs["normal_force_n"])
        stab_max_board = max(stab_max_board, obs["board_force_n"])
        stab_con += obs["hand_knob_contacts"]
        stab_pad += obs["pad_contacts"]
    t_b = time.monotonic() - t_b0
    stability = {
        "steps": n_bench,
        "wall_s": round(t_b, 3),
        "single_worker_steps_per_sec": round(n_bench / max(t_b, 1e-6), 1),
        "projected_32_workers_steps_per_sec": round(32.0 * n_bench / max(t_b, 1e-6), 1),
        "mujoco_warning": bool(stab_warn),
        "all_finite": bool(stab_finite),
        "max_pitch_error_m": float(stab_max_pitch),
        "max_normal_force_n": float(stab_max_force),
        "max_board_force_n": float(stab_max_board),
        "total_contacts": int(stab_con),
        "pad_contacts": int(stab_pad),
        "passed": bool(stab_finite and not stab_warn and stab_max_pitch < 0.0005),
    }
    print("Stability & benchmark:", json.dumps(stability, indent=2), flush=True)

    report = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "scene_xml": meta["scene_xml"],
        "scene_sha256": meta["scene_sha256"],
        "contract": contract,
        "tripod_fit": fit,
        "static_hold_negative_control": static_ctrl,
        "no_contact_negative_control": nocontact_ctrl,
        "mechanism_helical_test": mech_test,
        "stability_benchmark": stability,
        "all_passed": bool(
            static_ctrl["passed"]
            and nocontact_ctrl["passed"]
            and mech_test["passed"]
            and stability["passed"]
            and fit["clearances_360"]["min_any_contact_360_m"] >= -0.0001
        ),
    }
    out_rep = args.out_dir / "verify_scene_report.json"
    out_rep.write_text(json.dumps(report, indent=2) + "\n")
    print("ALL_PASSED:", report["all_passed"], "Report:", out_rep, flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
