"""Run and independently verify a multi-turn closed-loop cyclic screwdriver gait on A3.2 + PH2.

Force-Balanced Limit-Cycle Gait:
  At the overhead grasp, the 4 active fingers sit at:
    thumb ≈ -180 deg, index ≈ -62 deg, middle ≈ 0 deg, ring ≈ +62 deg
  giving BOTH an exact 180-deg antipodal pair (thumb <-> middle) AND a 120-deg equilateral
  three-jaw chuck (thumb + index + ring)!

  Every phase maintains near-zero net lateral force (ΣFx ≈ 0, ΣFy ≈ 0):
    - Drive:        all 4 fingers clamped & sweeping CW synchronously (pure torque couple!)
    - Reset ring:   thumb + middle hold antipodal vise; index softens to feather-touch (no +Y shove!)
    - Reset middle: thumb + index + ring hold 120-deg equilateral chuck!
    - Reset index:  thumb + middle hold antipodal vise; ring softens to feather-touch (no -Y shove!)
    - Reset thumb:  middle backs off +0.5 mm (no -X shove); index + ring hold balanced Y-cradle for 0.24 s!
  Reset order (ring -> middle -> index -> thumb) moves each finger strictly into vacated +Y space.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from a32_ph2_screwdriver.cyclic_gait import CylindricalGaitController
from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv
from a32_ph2_screwdriver.scene_ph2 import build_ph2_scene, fit_overhead_grasp


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 * (1.0 - np.cos(np.pi * u))


def reset_finger_profile(u: float, az_from: float, az_to: float, dr_clamp: float, dr_lift: float) -> tuple[float, float]:
    """Brisk radial lift -> open-air tangential swing -> pure vertical gentle soft-landing (zero drag/slap)."""
    u = float(np.clip(u, 0.0, 1.0))
    if u < 0.22:
        lift_s = smoothstep(u / 0.22)
    elif u <= 0.66:
        lift_s = 1.0
    else:
        # Gentle 34% landing window slows touchdown velocity smoothly to zero
        lift_s = smoothstep((1.0 - u) / 0.34)
    dr = dr_clamp + (dr_lift - dr_clamp) * lift_s
    # Finish tangential swing cleanly at u=0.64 BEFORE touchdown starts at u=0.66 (zero landing drag!)
    if u <= 0.20:
        az_s = 0.0
    elif u >= 0.64:
        az_s = 1.0
    else:
        az_s = smoothstep((u - 0.20) / 0.44)
    az = az_from + (az_to - az_from) * az_s
    return dr, az


def run_cyclic_gait(
    scene_xml: Path,
    q_home: np.ndarray,
    physics: dict,
    *,
    num_cycles: int = 36,
    half_stroke_deg: float = 18.0,
    drive_steps: int = 20,
    finger_reset_steps: int = 14,
    thumb_reset_steps: int = 13,
    settle_steps: int = 4,
    dr_lift: float = 0.0058,
    dr_lift_thumb: float = 0.0068,
) -> dict:
    env = A32PH2ScrewdriverEnv(scene_xml, q_home, physics, include_wrist=True)
    ctrl = CylindricalGaitController(env, q_home)
    row = env.reset()

    rows = [row]
    hand_cmds = []
    wrist_cmds = []
    cycle_metrics = []

    half_rad = np.deg2rad(half_stroke_deg)
    az_state = np.zeros(5, dtype=np.float64)
    # Balanced 4-finger drive clamp (uniform over rotating oval handle via live radius compensation!)
    dr_drive = np.array([-0.0066, -0.0028, -0.0028, -0.0028, 0.0], dtype=np.float64)
    stop_reason = "completed_cycles"

    # Force-balanced holding radial targets while each single finger resets:
    hold_dr_during_reset = {
        3: np.array([-0.0062, -0.0012, -0.0046,  0.0000, 0.0]),  # ring resets: thumb + middle antipodal vise
        2: np.array([-0.0064, -0.0032,  0.0000, -0.0032, 0.0]),  # middle resets: 120-deg equilateral chuck
        1: np.array([-0.0062,  0.0000, -0.0046, -0.0014, 0.0]),  # index resets: thumb + middle antipodal vise
        0: np.array([ 0.0000, -0.0018, +0.0006, -0.0018, 0.0]),  # thumb resets: symmetric index+ring Y-cradle
    }
    reset_order = ((3, "ring"), (2, "middle"), (1, "index"), (0, "thumb"))

    def do_step(dr: np.ndarray, daz: np.ndarray, label: str, **_) -> dict:
        nonlocal row
        q_c = ctrl.solve_finger_targets(dr, daz)
        w_c = ctrl.wrist_stabilize(row, z_preload_m=-0.0005)
        row = env.step(q_c, wrist=w_c)
        row["phase"] = label
        rows.append(row)
        hand_cmds.append(q_c.copy())
        wrist_cmds.append(w_c.copy())
        return row

    def check_health(r: dict) -> str | None:
        if not r["finite"] or any(r["numerical_warnings"]):
            return "numerical_warning"
        if r["tool_tilt_deg"] > 20.0:
            return f"excessive_tilt_{r['tool_tilt_deg']:.1f}deg"
        if float(np.linalg.norm(r["tip_slot_error_m"][:2])) > 0.006:
            return "slot_disengaged"
        if r["hand_tool_normal_force_n"] > 25.0:
            return f"over_force_{r['hand_tool_normal_force_n']:.1f}N"
        return None

    # 0. Initial seating (0.40s = 20 steps): let ALL 4 fingers (especially thumb!) reach firm balanced contact!
    hold_steps = 20
    for k in range(hold_steps):
        a = smoothstep((k + 1) / 10.0)
        r = do_step(a * dr_drive, az_state, "initial_seat")
        err = check_health(r)
        if err:
            stop_reason = err
            break

    origin_idx = len(rows) - 1
    origin_turns = rows[origin_idx]["screw_turns"]

    # Main closed-loop limit cycles
    # Cycle 0 drives from 0 -> -half_rad; Cycles 1..N-1 drive full +half_rad -> -half_rad!
    for cyc in range(num_cycles):
        if stop_reason != "completed_cycles":
            break
        cyc_start_idx = len(rows) - 1
        cyc_start_turns = rows[-1]["screw_turns"]
        cyc_start_tool = rows[-1]["tool_turns"]
        cyc_start_t = rows[-1]["time_s"]

        az_from_drive = 0.0 if cyc == 0 else +half_rad
        n_drive = max(12, drive_steps // 2) if cyc == 0 else drive_steps

        # Stage 1: Synchronized pure-couple CW power drive
        for k in range(n_drive):
            s = smoothstep((k + 1) / n_drive)
            az_now = az_from_drive + (-half_rad - az_from_drive) * s
            az_state[:4] = az_now
            r = do_step(dr_drive, az_state, f"c{cyc:02d}_drive")
            err = check_health(r)
            if err:
                stop_reason = err
                break
        if stop_reason != "completed_cycles":
            break

        # Stages 2-5: Force-balanced, collision-free sequential resets (ring -> middle -> index -> thumb)
        for f_idx, fname in reset_order:
            # Closed-loop upright settle gate before lifting thumb: wait up to 8 steps until shaft is < 1.5 deg!
            if f_idx == 0:
                for _ in range(8):
                    if row["tool_tilt_deg"] <= 1.5:
                        break
                    r = do_step(dr_drive, az_state, f"c{cyc:02d}_prethumb_align")
                    err = check_health(r)
                    if err:
                        stop_reason = err
                        break
                if stop_reason != "completed_cycles":
                    break
            n_st = thumb_reset_steps if f_idx == 0 else finger_reset_steps
            dr_hold = hold_dr_during_reset[f_idx]
            base_dr = float(dr_drive[f_idx])
            lift_h = dr_lift_thumb if f_idx == 0 else dr_lift
            for k in range(n_st):
                u = (k + 1) / n_st
                blend = smoothstep(min(1.0, u / 0.20)) if u < 0.80 else smoothstep(max(0.0, (1.0 - u) / 0.20))
                dr_c = dr_drive + blend * (dr_hold - dr_drive)
                dr_f, az_f = reset_finger_profile(u, -half_rad, +half_rad, base_dr, lift_h)
                dr_c[f_idx] = dr_f
                az_c = az_state.copy()
                az_c[f_idx] = az_f
                r = do_step(
                    dr_c,
                    az_c,
                    f"c{cyc:02d}_reset_{fname}",
                )
                err = check_health(r)
                if err:
                    stop_reason = err
                    break
            az_state[f_idx] = +half_rad
            if stop_reason != "completed_cycles":
                break
        if stop_reason != "completed_cycles":
            break

        # Brief 4-step balanced clamp settle (lets thumb + all 3 fingers re-equalize before next power drive!)
        for _ in range(settle_steps):
            r = do_step(dr_drive, az_state, f"c{cyc:02d}_settle")
            err = check_health(r)
            if err:
                stop_reason = err
                break

        cyc_rows = rows[cyc_start_idx + 1:]
        cyc_turns = rows[-1]["screw_turns"] - cyc_start_turns
        cyc_tool = rows[-1]["tool_turns"] - cyc_start_tool
        cyc_supp = sum(x["supported_forward_turns"] for x in cyc_rows)
        cyc_max_tilt = max(x["tool_tilt_deg"] for x in cyc_rows)
        cyc_max_tip_mm = max(float(np.linalg.norm(x["tip_slot_error_m"][:2])) * 1000.0 for x in cyc_rows)
        cycle_metrics.append({
            "cycle": cyc,
            "t_end_s": round(rows[-1]["time_s"], 2),
            "dt_s": round(rows[-1]["time_s"] - cyc_start_t, 2),
            "delta_screw_deg": round(cyc_turns * 360.0, 2),
            "delta_tool_deg": round(cyc_tool * 360.0, 2),
            "delta_supported_deg": round(cyc_supp * 360.0, 2),
            "cum_screw_turns": round(rows[-1]["screw_turns"] - origin_turns, 4),
            "max_tilt_deg": round(cyc_max_tilt, 2),
            "max_tip_xy_mm": round(cyc_max_tip_mm, 3),
        })
        if (cyc + 1) % 3 == 0 or cyc == 0 or cyc == num_cycles - 1:
            cm = cycle_metrics[-1]
            print(
                f"  Cycle {cyc+1:2d}/{num_cycles} (t={cm['t_end_s']:5.2f}s): "
                f"+{cm['delta_screw_deg']:5.1f}deg (supp +{cm['delta_supported_deg']:5.1f}deg) | "
                f"cum={cm['cum_screw_turns']:.4f} turns | tilt<={cm['max_tilt_deg']:.2f}deg | "
                f"tip_xy<={cm['max_tip_xy_mm']:.3f}mm",
                flush=True,
            )

    return {
        "env": env,
        "rows": rows,
        "hand_cmds": np.asarray(hand_cmds, dtype=np.float64),
        "wrist_cmds": np.asarray(wrist_cmds, dtype=np.float64),
        "origin_idx": origin_idx,
        "hold_steps": hold_steps,
        "stop_reason": stop_reason,
        "cycle_metrics": cycle_metrics,
    }


def replay_tape(scene_xml: Path, q_home: np.ndarray, physics: dict, hand_cmds: np.ndarray, wrist_cmds: np.ndarray):
    env = A32PH2ScrewdriverEnv(scene_xml, q_home, physics, include_wrist=True)
    rows = [env.reset()]
    for q_c, w_c in zip(hand_cmds, wrist_cmds, strict=True):
        rows.append(env.step(q_c, wrist=w_c))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=18)
    parser.add_argument("--half-stroke-deg", type=float, default=18.0)
    parser.add_argument("--drive-steps", type=int, default=20)
    parser.add_argument("--reset-steps", type=int, default=14)
    parser.add_argument("--output", type=Path, default=Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-continuous"))
    args = parser.parse_args()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    grasp = fit_overhead_grasp(out_dir, tilt_deg=16.0, yaw_deg=0.0, thumb_z_m=0.315, finger_z_m=0.285)
    (out_dir / "grasp.json").write_text(json.dumps(grasp, indent=2) + "\n")
    pos = np.asarray(grasp["mount_position_m"])
    rot = Rotation.from_quat(np.asarray(grasp["mount_quaternion_wxyz"])[[1, 2, 3, 0]])
    q_home = np.asarray(grasp["joint_position_rad"])

    scene_xml = out_dir / "a32_ph2_scene.xml"
    meta = build_ph2_scene(scene_xml, hand_pos=pos, hand_rot=rot, include_wrist=True)
    (out_dir / "scene_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"=== Running {args.cycles}-cycle Force-Balanced PH2 Gait (half_stroke={args.half_stroke_deg} deg) ===", flush=True)
    res = run_cyclic_gait(
        scene_xml,
        q_home,
        meta["physics"],
        num_cycles=args.cycles,
        half_stroke_deg=args.half_stroke_deg,
        drive_steps=args.drive_steps,
        finger_reset_steps=args.reset_steps,
        thumb_reset_steps=max(12, args.reset_steps - 1),
    )
    rows = res["rows"]
    hand_cmds = res["hand_cmds"]
    wrist_cmds = res["wrist_cmds"]
    origin_idx = res["origin_idx"]

    turns_arr = np.array([r["screw_turns"] for r in rows])
    tool_arr = np.array([r["tool_turns"] for r in rows])
    net_screw = float(turns_arr[-1] - turns_arr[origin_idx])
    net_tool = float(tool_arr[-1] - tool_arr[origin_idx])
    total_screw_from_reset = float(turns_arr[-1])
    total_supported = float(sum(r["supported_forward_turns"] for r in rows[origin_idx + 1:]))
    backward_turns = float(np.maximum(0.0, -np.diff(turns_arr[origin_idx:])).sum())
    active_dur = float(rows[-1]["time_s"] - rows[origin_idx]["time_s"])
    rate_turns_s = net_screw / max(active_dur, 1e-6)

    tape_path = out_dir / "commands.npz"
    np.savez_compressed(
        tape_path,
        q_home=q_home,
        hand_cmds=hand_cmds,
        wrist_cmds=wrist_cmds,
        origin_idx=origin_idx,
        scene_sha256=sha256(scene_xml),
    )
    (out_dir / "trace.json").write_text(json.dumps(rows) + "\n")

    # Audit 1: Independent Open-Loop Command Tape Replay
    print("\n=== Audit 1: Independent Open-Loop Command Tape Replay ===", flush=True)
    rep_rows = replay_tape(scene_xml, q_home, meta["physics"], hand_cmds, wrist_cmds)
    max_q_err = max(float(np.max(np.abs(np.asarray(a["joint_position_rad"]) - np.asarray(b["joint_position_rad"])))) for a, b in zip(rows, rep_rows, strict=True))
    max_tool_err = max(float(np.max(np.abs(np.asarray(a["tool_pose_wxyz"]) - np.asarray(b["tool_pose_wxyz"])))) for a, b in zip(rows, rep_rows, strict=True))
    max_turn_err = max(abs(a["screw_turns"] - b["screw_turns"]) for a, b in zip(rows, rep_rows, strict=True))
    print(f"  replay max_q_err={max_q_err:.2e}, max_tool_err={max_tool_err:.2e}, max_turn_err={max_turn_err:.2e}", flush=True)

    # Audit 2: Negative Control A (6s Static Hold after initial seat)
    print("=== Audit 2: Negative Control A (6s Static Hold) ===", flush=True)
    hs = res["hold_steps"]
    static_len = min(len(hand_cmds), hs + 300)
    static_hand = np.vstack([hand_cmds[:hs], np.repeat(hand_cmds[hs - 1:hs], static_len - hs, axis=0)])
    static_wrist = np.vstack([wrist_cmds[:hs], np.repeat(wrist_cmds[hs - 1:hs], static_len - hs, axis=0)])
    static_rows = replay_tape(scene_xml, q_home, meta["physics"], static_hand, static_wrist)
    static_post_drift = float(static_rows[-1]["screw_turns"] - static_rows[hs]["screw_turns"])
    print(f"  static post-seat 6s drift: {static_post_drift:+.6f} turns (max tilt {max(r['tool_tilt_deg'] for r in static_rows):.2f} deg)", flush=True)

    # Audit 3: Negative Control B (10s Bit Contact Disabled on exact same turning commands)
    print("=== Audit 3: Negative Control B (10s Bit Contact Disabled) ===", flush=True)
    off_xml = out_dir / "a32_ph2_bit_off.xml"
    build_ph2_scene(off_xml, hand_pos=pos, hand_rot=rot, include_wrist=True, disable_screw_contacts=True)
    off_len = min(len(hand_cmds), 500)
    off_rows = replay_tape(off_xml, q_home, meta["physics"], hand_cmds[:off_len], wrist_cmds[:off_len])
    off_turns = float(off_rows[-1]["screw_turns"])
    off_max_bit = max(r["bit_slot_contacts"] for r in off_rows)
    print(f"  bit-off 10s screw_turns={off_turns:+.6e}, max_bit_contacts={off_max_bit}", flush=True)

    summary = {
        "hand_model": meta["hand_model"],
        "scene_sha256": sha256(scene_xml),
        "commands_sha256": sha256(tape_path),
        "contract": res["env"].contract_summary(),
        "gait_params": {
            "num_cycles_requested": args.cycles,
            "num_cycles_completed": len(res["cycle_metrics"]),
            "half_stroke_deg": args.half_stroke_deg,
            "drive_steps": args.drive_steps,
            "reset_steps": args.reset_steps,
        },
        "results": {
            "stop_reason": res["stop_reason"],
            "total_seconds": round(float(rows[-1]["time_s"]), 2),
            "active_turning_seconds": round(active_dur, 2),
            "net_screw_turns": round(net_screw, 4),
            "net_screw_deg": round(net_screw * 360.0, 2),
            "total_screw_turns_from_reset": round(total_screw_from_reset, 4),
            "net_tool_turns": round(net_tool, 4),
            "supported_forward_turns": round(total_supported, 4),
            "backward_turns": round(backward_turns, 5),
            "screw_depth_mm": round(float(rows[-1]["screw_depth_m"]) * 1000.0, 3),
            "max_pitch_error_mm": round(max(abs(r["pitch_error_m"]) for r in rows) * 1000.0, 4),
            "mean_rate_turns_per_s": round(rate_turns_s, 4),
            "max_tilt_deg": round(max(r["tool_tilt_deg"] for r in rows), 2),
            "median_tilt_deg": round(float(np.median([r["tool_tilt_deg"] for r in rows[origin_idx:]])), 2),
            "max_tip_xy_mm": round(max(float(np.linalg.norm(r["tip_slot_error_m"][:2])) * 1000.0 for r in rows), 3),
            "max_hand_force_n": round(max(r["hand_tool_normal_force_n"] for r in rows), 2),
            "min_bit_contacts_after_seat": int(min(r["bit_slot_contacts"] for r in rows[hs:])),
            "hand_contact_fraction": round(float(np.mean([r["hand_tool_contacts"] > 0 for r in rows[hs:]])), 4),
            "bit_contact_fraction": round(float(np.mean([r["bit_slot_contacts"] > 0 for r in rows[hs:]])), 4),
            "two_plus_finger_fraction": round(float(np.mean([
                sum(v >= 0.05 for v in r["finger_normal_load_n"].values()) >= 2 for r in rows[origin_idx:]
            ])), 4),
            "warnings_any": bool(any(any(r["numerical_warnings"]) for r in rows)),
            "all_finite": bool(all(r["finite"] for r in rows)),
        },
        "audits": {
            "replay_max_q_err": max_q_err,
            "replay_max_tool_err": max_tool_err,
            "replay_max_turn_err": max_turn_err,
            "replay_faithful": bool(max_q_err == 0.0 and max_tool_err == 0.0 and max_turn_err == 0.0),
            "static_hold_6s_post_seat_drift_turns": static_post_drift,
            "bit_off_10s_screw_turns": off_turns,
            "bit_off_max_contacts": off_max_bit,
        },
        "cycle_metrics": res["cycle_metrics"],
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary["results"], indent=2))
    print(json.dumps(summary["audits"], indent=2))


if __name__ == "__main__":
    main()
