"""Contract verification for the 132D full-episode Newton/MuJoCo residual RL worker."""

from __future__ import annotations

import json
from pathlib import Path
import time

import mujoco
import numpy as np

from a32_ph2_screwdriver.extract_reference import main as extract_ref_main
from a32_ph2_screwdriver.residual_worker import PH2ResidualWorker

SRC_DIR = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-continuous-55c")
OUT_DIR = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl")


def main() -> None:
    t0 = time.time()
    print("=== 1. Extracting canonical periodic reference from 24846 ===")
    extract_ref_main()

    scene_xml = SRC_DIR / "a32_ph2_scene.xml"
    scene_meta = SRC_DIR / "scene_meta.json"
    ref_npz = OUT_DIR / "reference_cycle.npz"

    print("\n=== 2. Instantiating 132D PH2ResidualWorker & checking Newton contracts ===")
    w = PH2ResidualWorker(scene_xml, scene_meta, ref_npz, horizon_steps=750, dr_level=0.0)
    obs0, _ = w.reset(seed=0, dr_level=0.0, horizon=750)
    assert len(obs0) == 132 and np.all(np.isfinite(obs0)), f"Bad obs: len={len(obs0)}"
    print(f"obs_dim={len(obs0)}, geoms: handle={len(w.handle_geoms)}, hand={len(w.hand_geoms)}, screw={len(w.screw_geoms)}")

    # 15s nominal rollout (20 seat + 750 turning steps)
    zero = np.zeros(20, dtype=np.float64)
    ep_ret = 0.0
    while True:
        _, rew, failed, trunc, info = w.step(zero)
        ep_ret += rew
        if failed or trunc:
            break
    nom_summary = {
        "dr_level": 0.0,
        "return": round(ep_ret, 3),
        "net_turns": info["net_turns"],
        "supported_forward_turns": info["supported_forward_turns"],
        "backward_turns": info["backward_turns"],
        "max_tilt_deg": info["max_tilt_deg"],
        "max_tip_xy_mm": info["max_tip_xy_mm"],
        "failed": info["failed"],
        "elapsed_s": info["elapsed_s"],
    }
    print("\n=== 3. Nominal (dr=0.0, a_res=0) 15s rollout ===")
    print(json.dumps(nom_summary, indent=2))
    assert not info["failed"] and info["net_turns"] > 0.70

    # Zero-penetration & DR persistence checks across tough offset/yaw seeds
    print("\n=== 4. Zero-penetration reset, yaw alignment & DR persistence checks ===")
    m, d = w.env.native, w.env.data
    dr_checks = []
    for s, dr in [(101, 1.0), (1013, 1.0), (1014, 1.0), (2015, 1.3)]:
        _, dr_info = w.reset(seed=s, dr_level=dr, horizon=100)
        min_hh = min(mujoco.mj_geomDistance(m, d, hg, tg, 0.05, None) for hg in w.hand_geoms for tg in w.handle_geoms)
        for _ in range(20):
            _, _, failed, _, info = w.step(zero)
            assert not failed, f"Seed {s} failed during seating: {info['fail_reason']}"
        chk = {
            "seed": s,
            "dr": dr,
            "t0_min_hand_handle_mm": round(float(min_hh) * 1000.0, 3),
            "actual_yaw_deg": round(float(np.rad2deg(w.env.zero_screw[1])), 2),
            "target_yaw_deg": dr_info["init_yaw_deg"],
            "post_seat_tilt_deg": round(float(w.row["tool_tilt_deg"]), 3),
            "post_seat_pitch_err_mm": round(float(w.row["pitch_error_m"]) * 1000.0, 4),
            "post_seat_bit_contacts": int(w.row["bit_slot_contacts"]),
        }
        assert min_hh > 0.0, f"Seed {s} penetrated at t=0: {min_hh}"
        assert abs(chk["actual_yaw_deg"] - chk["target_yaw_deg"]) < 0.5
        assert abs(chk["post_seat_pitch_err_mm"]) < 0.08
        assert chk["post_seat_tilt_deg"] < 6.0 and chk["post_seat_bit_contacts"] > 0
        dr_checks.append(chk)
    print(json.dumps(dr_checks, indent=2))

    # Explicit lateral push check via Newton body_f
    w.reset(seed=0, dr_level=0.0, horizon=30)
    for _ in range(30):
        w.step(zero)
    tilt_nopush = float(w.row["tool_tilt_deg"])
    w.reset(seed=0, dr_level=0.0, horizon=30)
    w.push_events = [{"start_k": 22, "end_k": 28, "fx": 1.50, "fy": 0.0, "mag_n": 1.50}]
    for _ in range(30):
        w.step(zero)
    tilt_push = float(w.row["tool_tilt_deg"])
    assert abs(tilt_push - tilt_nopush) > 0.15, "Lateral push had no physical effect!"
    print(f"Push check passed: no_push={tilt_nopush:.3f} deg vs 1.5N_push={tilt_push:.3f} deg")

    out = {"nominal": nom_summary, "dr_checks": dr_checks, "wall_s": round(time.time() - t0, 2)}
    (OUT_DIR / "verify_residual_env.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"ALL CHECKS PASSED in {out['wall_s']} s")


if __name__ == "__main__":
    main()
