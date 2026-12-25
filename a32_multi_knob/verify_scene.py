"""Step 1+2 Slurm verification for A3.2 + Photo-Matched 4x5 Multi-Knob Board on Newton/MuJoCo.

Verifies:
  1. 360-deg zero-penetration tripod fit + neighbor clearance across all 8 surrounding 4x5 neighbors
     both at z=0 and at maximum -9 mm axial wrist descent.
  2. Training neighborhood scene (1 active knob + 8 neighbor obstacles): contract, 360-deg exact reset,
     static hold, open-finger no-contact, isolated mechanism helical test, 5 s random stability.
  3. Full 4x5 (20-knob) demo scene (4 active dynamic knobs + 16 background knobs + 3-DoF Cartesian wrist):
     contract + fixed quintic transit dry-run across all 4 sequential target knobs verifying ZERO collisions
     with any neighbor knob or the birch wooden board!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from a32_multi_knob.env_multi import A32MultiKnobEnv
from a32_multi_knob.scene_multi import fit_and_build_all


def quintic(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-multi-knob/scene"),
    )
    args = p.parse_args()
    if os.uname().nodename != "TenseiNode1" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside a Slurm job on TenseiNode1")

    t0 = time.monotonic()
    print("=== 1. Fitting 360-deg & neighbor-safe A3.2 tripod grasp & building train + 4x5 demo scenes ===", flush=True)
    metas = fit_and_build_all(args.out_dir)
    train_meta, demo_meta = metas["train"], metas["demo"]
    fit = train_meta["tripod_fit"]
    print("Clearances:", json.dumps(fit["clearances"], indent=2), flush=True)
    print("Pad cosines:", [round(v, 3) for v in fit["pad_inward_cos"]],
          "height_spread_mm:", round(fit["pad_height_spread_m"] * 1000.0, 2), flush=True)

    print("=== 2. Verifying 3x3-neighborhood Training Scene ===", flush=True)
    q0 = np.asarray(train_meta["initial_qpos_rad"], dtype=np.float64)
    env_tr = A32MultiKnobEnv(train_meta)
    c_tr = env_tr.contract_summary()
    print("Train contract:", json.dumps(c_tr), flush=True)

    # 2a. 360-deg exact reset + 6 s static hold across 4 phases
    max_drift = 0.0
    max_pitch = 0.0
    any_warn = False
    for deg in (0.0, 97.5, 217.5, 337.5):
        env_tr.reset(init_yaws_rad=[math.radians(deg)])
        for _ in range(75):  # 1.5 s each = 6.0 s total
            obs = env_tr.step(q0, auto_wrist_follow=True)
            max_drift = max(max_drift, abs(obs["net_turns"]))
            max_pitch = max(max_pitch, abs(obs["pitch_residual_m"]))
            any_warn = any_warn or obs["mujoco_warning"]
    static_ctrl = {
        "max_abs_drift_turns": float(max_drift),
        "max_pitch_error_m": float(max_pitch),
        "mujoco_warning": bool(any_warn),
        "max_wrist_yaw_deg": float(abs(obs["wrist_yaw_deg"])),
        "passed": bool(max_drift < 0.002 and max_pitch < 0.0002 and not any_warn),
    }
    print("Static hold:", json.dumps(static_ctrl), flush=True)

    # 2b. Isolated mechanism helical test (mechanism-only, NOT RL)
    env_tr.reset(init_yaws_rad=[0.0])
    q_open = q0.copy()
    q_open[:12] = np.maximum(env_tr.hand.limits[:12, 0] + 0.02, q0[:12] - 0.30)
    md = mujoco.MjData(env_tr.native)
    md.qpos[:] = env_tr.data.qpos[:]
    md.qpos[env_tr.native_hand_q] = q_open
    md.qvel[:] = 0.0
    mujoco.mj_forward(env_tr.native, md)
    s0_th = float(md.qpos[env_tr.knob_q[0][1]])
    s0_z = float(md.qpos[env_tr.knob_q[0][0]])
    for _ in range(1600):
        md.qfrc_applied[:] = 0.0
        md.qfrc_applied[env_tr.knob_dof[0][1]] = 0.006
        md.ctrl[:20] = q_open
        md.ctrl[20] = 0.0
        mujoco.mj_step(env_tr.native, md)
    d_turns = float((md.qpos[env_tr.knob_q[0][1]] - s0_th) / (2.0 * math.pi))
    d_z = float(md.qpos[env_tr.knob_q[0][0]] - s0_z)
    mech_test = {
        "label": "MECHANISM_TEST_ONLY_NOT_RL",
        "delta_turns": d_turns,
        "helical_err_m": float(abs(d_z - (-env_tr.pitch * d_turns))),
        "passed": bool(d_turns > 1.0 and abs(d_z - (-env_tr.pitch * d_turns)) < 0.0001),
    }
    print("Mechanism test:", json.dumps(mech_test), flush=True)

    # 2c. 5 s random 5.5 rad/s stability & throughput benchmark
    env_tr.reset(init_yaws_rad=[math.radians(23.0)])
    rng = np.random.default_rng(123)
    lo12 = np.maximum(env_tr.hand.limits[:12, 0], np.asarray(train_meta["physics"]["natural_flexion_floor_rad"]))
    hi12 = env_tr.hand.limits[:12, 1]
    cmd = q0.copy()
    t_b0 = time.monotonic()
    s_warn, s_fin, s_pitch, s_nbr = False, True, 0.0, 0.0
    for _ in range(250):
        act = rng.uniform(-1.0, 1.0, size=12)
        cmd[:12] = np.clip(cmd[:12] + act * 5.5 * env_tr.dt, lo12, hi12)
        obs = env_tr.step(cmd, auto_wrist_follow=True)
        s_warn = s_warn or obs["mujoco_warning"]
        s_fin = s_fin and obs["all_finite"]
        s_pitch = max(s_pitch, abs(obs["pitch_residual_m"]))
        s_nbr = max(s_nbr, obs["neighbor_force_n"])
    t_b = time.monotonic() - t_b0
    bench = {
        "single_worker_fps": round(250.0 / max(t_b, 1e-6), 1),
        "projected_20_workers_fps": round(20.0 * 250.0 / max(t_b, 1e-6), 1),
        "mujoco_warning": bool(s_warn),
        "all_finite": bool(s_fin),
        "max_pitch_error_m": float(s_pitch),
        "max_neighbor_force_n": float(s_nbr),
        "passed": bool(s_fin and not s_warn and s_pitch < 0.0004),
    }
    print("Train stability & benchmark:", json.dumps(bench), flush=True)

    print("=== 3. Verifying Full 4x5 (20-Knob) Demo Scene & Fixed Quintic Transit Collision-Free Dry-Run ===", flush=True)
    env_demo = A32MultiKnobEnv(demo_meta)
    c_demo = env_demo.contract_summary()
    print("Demo contract:", json.dumps(c_demo), flush=True)
    env_demo.reset(init_yaws_rad=[math.radians(a) for a in (15.0, 128.0, 245.0, 310.0)], active_knob_idx=0)
    # Dry-run fixed quintic lift -> glide -> lower across ALL 4 sequential target knobs!
    # Keep fingers at neighbor-safe q0 while lifting cleanly straight UP (+42 mm), then glide XY, then lower!
    transit_max_board = 0.0
    transit_max_nbr = 0.0
    transit_warn = False
    first_nbr_hit = None
    lift_z = 0.042  # +42 mm clear above 24 mm proud knobs

    def _audit_step(o: dict, stage: str, k_from: int) -> None:
        nonlocal transit_max_board, transit_max_nbr, transit_warn, first_nbr_hit
        transit_max_board = max(transit_max_board, o["board_force_n"])
        if o["neighbor_force_n"] > transit_max_nbr:
            transit_max_nbr = o["neighbor_force_n"]
            if first_nbr_hit is None and o["neighbor_force_n"] > 0.01:
                m, d = env_demo.native, env_demo.data
                pairs = []
                for ci in range(int(d.ncon)):
                    c = d.contact[ci]
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    if b1 == env_demo.neighbor_body or b2 == env_demo.neighbor_body or (
                        (b1 in env_demo.knob_body_set or b2 in env_demo.knob_body_set)
                    ):
                        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
                        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
                        pairs.append((g1, g2, round(float(c.dist) * 1000.0, 2)))
                first_nbr_hit = {
                    "stage": stage,
                    "from_knob": k_from,
                    "wrist_q": [round(float(v), 4) for v in o["wrist_q_all"]],
                    "neighbor_force_n": round(float(o["neighbor_force_n"]), 3),
                    "pairs": pairs[:6],
                }
        transit_warn = transit_warn or o["mujoco_warning"]

    for k in range(3):
        xy0 = demo_meta["active_knobs"][k]["xy"]
        xy1 = demo_meta["active_knobs"][k + 1]["xy"]
        # 1. Lift straight up holding neighbor-safe q0 (0.60 s = 30 steps + 4 settle)
        for i in range(1, 31):
            u = quintic(i / 30.0)
            o = env_demo.step(q0, active_knob_idx=k, auto_wrist_follow=False,
                              wrist_target_override=np.array([xy0[0], xy0[1], lift_z * u]))
            _audit_step(o, "lift", k)
        for _ in range(4):
            o = env_demo.step(q0, active_knob_idx=k, auto_wrist_follow=False,
                              wrist_target_override=np.array([xy0[0], xy0[1], lift_z]))
            _audit_step(o, "lift_hold", k)
        # 2. Glide XY at +42 mm clear above all 20 knobs (0.84 s = 42 steps + 4 settle)
        for i in range(1, 43):
            u = quintic(i / 42.0)
            wx = xy0[0] + (xy1[0] - xy0[0]) * u
            wy = xy0[1] + (xy1[1] - xy0[1]) * u
            o = env_demo.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                              wrist_target_override=np.array([wx, wy, lift_z]))
            _audit_step(o, "glide", k)
        for _ in range(4):
            o = env_demo.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                              wrist_target_override=np.array([xy1[0], xy1[1], lift_z]))
            _audit_step(o, "glide_hold", k)
        # 3. Lower vertically straight down onto knob k+1 holding exact q0 (0.60 s = 30 steps + 4 settle)
        for i in range(1, 31):
            u = quintic(i / 30.0)
            o = env_demo.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                              wrist_target_override=np.array([xy1[0], xy1[1], lift_z * (1.0 - u)]))
            _audit_step(o, "lower", k)
        for _ in range(4):
            o = env_demo.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                              wrist_target_override=np.array([xy1[0], xy1[1], 0.0]))
            _audit_step(o, "lower_hold", k)
    transit_check = {
        "knobs_visited": 4,
        "max_board_force_n": float(transit_max_board),
        "max_neighbor_force_n": float(transit_max_nbr),
        "first_neighbor_hit": first_nbr_hit,
        "max_wrist_yaw_deg": float(abs(o["wrist_yaw_deg"])),
        "mujoco_warning": bool(transit_warn),
        "passed": bool(transit_max_board < 0.01 and transit_max_nbr < 0.01 and not transit_warn),
    }
    print("4-knob fixed transit dry-run:", json.dumps(transit_check), flush=True)

    rep = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "tripod_fit": fit,
        "train_contract": c_tr,
        "demo_contract": c_demo,
        "static_hold": static_ctrl,
        "mechanism_test": mech_test,
        "train_benchmark": bench,
        "demo_transit_dry_run": transit_check,
        "all_passed": bool(
            static_ctrl["passed"]
            and mech_test["passed"]
            and bench["passed"]
            and transit_check["passed"]
            and fit["clearances"]["min_any_contact_360_m"] >= -0.0001
            and fit["clearances"]["min_neighbor_clear_zdeep9mm_m"] >= 0.002
        ),
    }
    (args.out_dir / "verify_scene_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("ALL_PASSED:", rep["all_passed"], flush=True)
    if not rep["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
