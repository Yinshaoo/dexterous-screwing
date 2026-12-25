"""Build & verify `a32_demo_4x5_all20.xml` (ALL 20 dynamic helical knobs on the 4x5 birch board)
and verify a collision-free 19-hop serpentine single-cell fixed quintic transit across ALL 20 knobs!
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from a32_multi_knob.env_multi import A32MultiKnobEnv
from a32_multi_knob.scene_multi import build_all20_from_existing


def quintic(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def main() -> None:
    if os.uname().nodename != "TenseiNode1" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside Slurm job on TenseiNode1")

    t0 = time.monotonic()
    scene_dir = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-multi-knob/scene")
    meta = build_all20_from_existing(scene_dir)
    env = A32MultiKnobEnv(meta)
    c = env.contract_summary()
    print("All-20 contract:", json.dumps(c), flush=True)
    assert c["n_active_knobs"] == 20 and c["knob_actuators"] == 0 and (not c["wrist_has_yaw"])

    q0 = np.asarray(meta["initial_qpos_rad"], dtype=np.float64)
    yaws = [math.radians((i * 73.5 + 15.0) % 360.0) for i in range(20)]
    env.reset(init_yaws_rad=yaws, active_knob_idx=0)

    # Snappy single-cell serpentine transit dry-run across ALL 19 hops (knob 0 -> knob 19)!
    lift_z = 0.042
    max_bd, max_nbr, max_yaw, any_warn = 0.0, 0.0, 0.0, False
    for k in range(19):
        xy0 = meta["active_knobs"][k]["xy"]
        xy1 = meta["active_knobs"][k + 1]["xy"]
        # Lift straight UP (0.40 s = 20 steps + 3 hold)
        for i in range(1, 21):
            u = quintic(i / 20.0)
            o = env.step(q0, active_knob_idx=k, auto_wrist_follow=False,
                         wrist_target_override=np.array([xy0[0], xy0[1], lift_z * u]))
            max_bd = max(max_bd, o["board_force_n"])
            max_nbr = max(max_nbr, o["neighbor_force_n"])
            max_yaw = max(max_yaw, abs(o["wrist_yaw_deg"]))
            any_warn = any_warn or o["mujoco_warning"]
        for _ in range(3):
            o = env.step(q0, active_knob_idx=k, auto_wrist_follow=False,
                         wrist_target_override=np.array([xy0[0], xy0[1], lift_z]))
            max_bd, max_nbr = max(max_bd, o["board_force_n"]), max(max_nbr, o["neighbor_force_n"])
        # Single-cell XY glide (0.46 s = 23 steps + 3 hold)
        for i in range(1, 24):
            u = quintic(i / 23.0)
            wx = xy0[0] + (xy1[0] - xy0[0]) * u
            wy = xy0[1] + (xy1[1] - xy0[1]) * u
            o = env.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                         wrist_target_override=np.array([wx, wy, lift_z]))
            max_bd, max_nbr = max(max_bd, o["board_force_n"]), max(max_nbr, o["neighbor_force_n"])
            any_warn = any_warn or o["mujoco_warning"]
        for _ in range(3):
            o = env.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                         wrist_target_override=np.array([xy1[0], xy1[1], lift_z]))
            max_bd, max_nbr = max(max_bd, o["board_force_n"]), max(max_nbr, o["neighbor_force_n"])
        # Vertical descent onto knob k+1 (0.40 s = 20 steps + 4 settle)
        for i in range(1, 21):
            u = quintic(i / 20.0)
            o = env.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                         wrist_target_override=np.array([xy1[0], xy1[1], lift_z * (1.0 - u)]))
            max_bd, max_nbr = max(max_bd, o["board_force_n"]), max(max_nbr, o["neighbor_force_n"])
            any_warn = any_warn or o["mujoco_warning"]
        for _ in range(4):
            o = env.step(q0, active_knob_idx=k + 1, auto_wrist_follow=False,
                         wrist_target_override=np.array([xy1[0], xy1[1], 0.0]))
            max_bd, max_nbr = max(max_bd, o["board_force_n"]), max(max_nbr, o["neighbor_force_n"])

    rep = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "contract": c,
        "hops_verified": 19,
        "knobs_visited": 20,
        "max_board_force_n": float(max_bd),
        "max_neighbor_force_n": float(max_nbr),
        "max_wrist_yaw_deg": float(max_yaw),
        "mujoco_warning": bool(any_warn),
        "all_passed": bool(max_bd < 0.01 and max_nbr < 0.01 and not any_warn),
    }
    (scene_dir / "verify_all20_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("ALL20_VERIFY:", json.dumps(rep, indent=2), flush=True)
    if not rep["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
