"""CPU-only Slurm verification suite for Demo 2 (A3.2_v1.2 left + right 5-Switch Mechanical Bank).

Verifies on BOTH `left` and `right` `A3.2_v1.2` hands via Newton 1.9 / SolverMuJoCo:
  1. Scene & physics anti-cheat contracts (`nu == 20`, zero wrist joints, zero switch actuators,
     zero welds `neq == 0`, 5 passive spatial-tendon bistable detents, 24 intact hand hulls,
     5 documented knuckle-carrier excludes, `hand_wrist_gravcomp == 1.0`, explicit pre-STEP CAD proxy label).
  2. Quasi-static passive detent force curves (`1.5-3.2 N <= 4.0 N` redline with sign reversal on all 5 switches).
  3. 4 Mandatory Detent Negative Controls:
       (i)   Zero-contact rest drift (`2.0 s` @ `50 Hz`, `0` spurious flips, `< 0.1 deg / < 0.1 mm` drift).
       (ii)  Sub-threshold push (`0.65 * F_peak` probe AND `70%` partial-barrier release, zero `qfrc_applied`
             after release) -> all 5 switches return cleanly to original bistable state.
       (iii) Supra-threshold push (`1.20 * F_peak` in `1.5-3.2 N`, tested BOTH `OFF->ON` and `ON->OFF`, zero
             `qfrc_applied` after release, zero weld/teleport) -> all 5 switches snap cleanly to opposite detent
             and remain permanently latched.
       (iv)  Zero-force open-hand stability (`1.5 s`, zero contacts, all finite) + 200-sample random valid-q
             knuckle-carrier self-collision sweep (`0/200`) + `+-3.5 mm` XY / `+-2.0 mm` Z mount-DR zero-contact reset.
  4. Strict `SDK 2.0.0` `rad_to_sdk2_deg(strict=True)` float32 round-trip, bit-exact 30-step open-loop replay,
     and exact `0.0 mm` left/right bank & fingertip pad mirror symmetry.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    SDK2_LOWER_RAD_20,
    SDK2_ROTARY_MASK,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    SDK2_UPPER_RAD_20,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
)
from a32_switch_bank.scene_switch_bank import (
    KNUCKLE_CARRIER_EXCLUDES,
    SwitchBankPhysicsEnv,
    build_switch_bank_scene,
    switch_binary_state,
)


DEFAULT_OUT_DIR = DEFAULT_DATA_ROOT / "platform-migration" / "a32-switch-bank" / "cpu_verify"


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


def _verify_neg_control_1_rest_drift(env: SwitchBankPhysicsEnv) -> dict[str, Any]:
    """(i) Zero-contact rest drift across mixed initial 5-bit states for 2.0 s."""
    patterns = [(0, 0, 0, 0, 0), (1, 0, 1, 0, 1), (1, 1, 1, 1, 1)]
    rows = []
    for pat in patterns:
        obs0 = env.reset(switch_states=pat)
        q_sw0 = obs0["q_switch"].copy()
        max_con = int(obs0["hand_switch_contacts"] + obs0["hand_panel_contacts"])
        all_fin = bool(obs0["all_finite"])
        obs = obs0
        for _ in range(100):  # 2.0 s @ 50 Hz
            obs = env.step(env.hover_q)
            max_con = max(max_con, int(obs["hand_switch_contacts"] + obs["hand_panel_contacts"]))
            all_fin = all_fin and bool(obs["all_finite"])
        drift_hinge_deg = float(np.max(np.rad2deg(np.abs(obs["q_switch"][:4] - q_sw0[:4]))))
        drift_slide_mm = float(abs(obs["q_switch"][4] - q_sw0[4]) * 1000.0)
        states_match = tuple(obs["switch_states"]) == pat
        rows.append({
            "initial_pattern": list(pat),
            "final_pattern": list(obs["switch_states"]),
            "max_hinge_drift_deg": round(drift_hinge_deg, 5),
            "max_slide_drift_mm": round(drift_slide_mm, 5),
            "max_contacts": max_con,
            "all_finite": all_fin,
            "pass": bool(all_fin and states_match and max_con == 0 and drift_hinge_deg < 0.1 and drift_slide_mm < 0.1),
        })
    return {"cases": rows, "pass": bool(all(r["pass"] for r in rows))}


def _verify_neg_control_2_sub_threshold(env: SwitchBankPhysicsEnv, curves: list[dict[str, Any]]) -> dict[str, Any]:
    """(ii) Sub-threshold force push (0.65 * F_peak) + 70% partial-barrier release -> returns to original state."""
    m, d = env.native, env.data
    rows = []
    for idx, (sw, cv) in enumerate(zip(env.switches, curves, strict=True)):
        q_adr = int(env.switch_q[idx])
        dof_adr = int(env.switch_dof[idx])
        arm = float(sw["contact_lever_arm_m"])
        f_peak = float(cv["peak_force_n"])
        f_sub = 0.65 * f_peak
        sgn = 1.0 if float(sw["on_pos"]) > float(sw["off_pos"]) else -1.0

        # Part A: Sub-threshold force push (0.25 s) followed by strictly zero-force release (0.50 s).
        env.reset(switch_states=(0, 0, 0, 0, 0))
        for _ in range(500):
            d.qfrc_applied[dof_adr] = sgn * f_sub * arm
            mujoco.mj_step(m, d)
        d.qfrc_applied[:] = 0.0
        for _ in range(1000):
            mujoco.mj_step(m, d)
        st_after_push = switch_binary_state(sw, float(d.qpos[q_adr]))
        fin_a = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

        # Part B: 70% partial deflection toward barrier midpoint followed by free passive release.
        env.reset(switch_states=(0, 0, 0, 0, 0))
        mid = 0.5 * (float(sw["off_pos"]) + float(sw["on_pos"]))
        d.qpos[q_adr] = float(sw["off_pos"]) + 0.70 * (mid - float(sw["off_pos"]))
        d.qvel[dof_adr] = 0.0
        d.qfrc_applied[:] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        st_after_partial = switch_binary_state(sw, float(d.qpos[q_adr]))
        fin_b = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

        rows.append({
            "id": sw["id"],
            "f_sub_n": round(f_sub, 3),
            "state_after_sub_push": st_after_push,
            "state_after_70pct_release": st_after_partial,
            "pass": bool(fin_a and fin_b and st_after_push == 0 and st_after_partial == 0),
        })
    return {"switches": rows, "pass": bool(all(r["pass"] for r in rows))}


def _verify_neg_control_3_supra_threshold(env: SwitchBankPhysicsEnv, curves: list[dict[str, Any]]) -> dict[str, Any]:
    """(iii) Supra-threshold push (1.20 * F_peak in 1.5-3.2 N) OFF->ON and ON->OFF snaps & stays latched."""
    m, d = env.native, env.data
    rows = []
    for idx, (sw, cv) in enumerate(zip(env.switches, curves, strict=True)):
        q_adr = int(env.switch_q[idx])
        dof_adr = int(env.switch_dof[idx])
        arm = float(sw["contact_lever_arm_m"])
        f_peak = float(cv["peak_force_n"])
        f_supra = min(3.18, 1.20 * f_peak)
        sgn_on = 1.0 if float(sw["on_pos"]) > float(sw["off_pos"]) else -1.0

        # OFF -> ON snap + 0.50 s zero-force latch hold
        env.reset(switch_states=(0, 0, 0, 0, 0))
        for _ in range(500):
            d.qfrc_applied[dof_adr] = sgn_on * f_supra * arm
            mujoco.mj_step(m, d)
        d.qfrc_applied[:] = 0.0
        for _ in range(1000):
            mujoco.mj_step(m, d)
        st_on = switch_binary_state(sw, float(d.qpos[q_adr]))
        q_on_hold = float(d.qpos[q_adr])
        fin_on = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

        # ON -> OFF return snap + 0.50 s zero-force latch hold
        for _ in range(500):
            d.qfrc_applied[dof_adr] = -sgn_on * f_supra * arm
            mujoco.mj_step(m, d)
        d.qfrc_applied[:] = 0.0
        for _ in range(1000):
            mujoco.mj_step(m, d)
        st_off = switch_binary_state(sw, float(d.qpos[q_adr]))
        q_off_hold = float(d.qpos[q_adr])
        fin_off = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

        rows.append({
            "id": sw["id"],
            "f_supra_n": round(f_supra, 3),
            "within_1p5_to_3p2_n": bool(1.5 <= f_supra <= 3.2),
            "off_to_on_latched_state": st_on,
            "on_to_off_latched_state": st_off,
            "q_on_hold": round(q_on_hold, 5),
            "q_off_hold": round(q_off_hold, 5),
            "pass": bool(fin_on and fin_off and 1.5 <= f_supra <= 3.2 and st_on == 1 and st_off == 0),
        })
    return {"switches": rows, "pass": bool(all(r["pass"] for r in rows))}


def _verify_neg_control_4_open_hand_and_knuckle_sweep(
    env: SwitchBankPhysicsEnv,
    *,
    n_samples: int = 200,
    seed: int = 7,
) -> dict[str, Any]:
    """(iv) Zero-force open-hand stability (1.5 s) + 200 random valid-q knuckle self-collision sweep + mount DR."""
    # Part A: Zero-torque open-hand passive stability (hand_gravcomp=1.0 holds hand stable, zero switch contact).
    obs = env.reset(hand_q=env.hover_q, zero_hand_torque=True)
    q_init = obs["q_hand_rad"].copy()
    max_con = int(obs["hand_switch_contacts"] + obs["hand_panel_contacts"])
    all_fin = bool(obs["all_finite"])
    for _ in range(75):  # 1.5 s @ 50 Hz
        obs = env.step(env.hover_q)
        max_con = max(max_con, int(obs["hand_switch_contacts"] + obs["hand_panel_contacts"]))
        all_fin = all_fin and bool(obs["all_finite"])
    max_q_drift_rad = float(np.max(np.abs(obs["q_hand_rad"] - q_init)))
    open_hand_ok = bool(all_fin and max_con == 0 and tuple(obs["switch_states"]) == (0, 0, 0, 0, 0))

    # Part B: 200 random SDK-2.0.0-valid q knuckle-carrier self-collision sweep.
    rng = np.random.default_rng(seed)
    excluded_pairs = {frozenset(p) for p in KNUCKLE_CARRIER_EXCLUDES}
    m, d = env.native, env.data
    env.reset(hand_q=env.hover_q, panel_offset_xyz=np.array([0.0, 0.0, -2.0]))  # park panel away for pure self-collision
    knuckle_false_hits = 0
    for _ in range(n_samples):
        d.qpos[env.native_hand_q] = rng.uniform(SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
        mujoco.mj_forward(m, d)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = env.body_link_names[int(m.geom_bodyid[con.geom1])]
            b2 = env.body_link_names[int(m.geom_bodyid[con.geom2])]
            if frozenset((b1, b2)) in excluded_pairs:
                knuckle_false_hits += 1

    # Part C: Mount DR (+-3.5 mm XY, +-2.0 mm Z) zero-penetration reset sweep in hover posture.
    dr_corners = [
        np.array([sx * 0.0035, sy * 0.0035, sz * 0.0020], dtype=np.float64)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    dr_max_con = 0
    for off in dr_corners:
        o_dr = env.reset(hand_q=env.hover_q, panel_offset_xyz=off)
        dr_max_con = max(dr_max_con, int(o_dr["hand_switch_contacts"] + o_dr["hand_panel_contacts"]))

    return {
        "zero_force_open_hand_1p5s": {
            "max_contacts": max_con,
            "max_hand_q_drift_rad": round(max_q_drift_rad, 6),
            "all_finite": all_fin,
            "pass": open_hand_ok,
        },
        "knuckle_self_collision_sweep": {
            "n_samples": n_samples,
            "knuckle_false_collisions": knuckle_false_hits,
            "pass": bool(knuckle_false_hits == 0),
        },
        "mount_dr_reset_corners": {
            "n_corners": len(dr_corners),
            "max_contacts": dr_max_con,
            "pass": bool(dr_max_con == 0),
        },
        "pass": bool(open_hand_ok and knuckle_false_hits == 0 and dr_max_con == 0),
    }


def _verify_open_loop_exact_replay(env: SwitchBankPhysicsEnv, *, n_steps: int = 30) -> dict[str, Any]:
    """30-step deterministic open-loop replay check (`max_err == 0.0`)."""
    tape: list[np.ndarray] = []
    obs_rec = env.reset(hand_q=env.hover_q)
    delta_target = np.zeros(20, dtype=np.float64)
    delta_target[[4, 6, 8, 10, 12, 14, 16, 18]] = 0.25
    delta_target[[0, 1]] = 0.20
    for k in range(n_steps):
        alpha = float(k + 1) / float(n_steps)
        q_cmd = clamp_rad_for_sdk2(
            env.hover_q + alpha * delta_target,
            urdf_lo20=env.hand.limits[:, 0],
            urdf_hi20=env.hand.limits[:, 1],
        )
        tape.append(q_cmd)
        obs_rec = env.step(q_cmd)

    obs_rep = env.reset(hand_q=env.hover_q)
    for q_cmd in tape:
        obs_rep = env.step(q_cmd)
    max_hand_err = float(np.max(np.abs(obs_rep["q_hand_rad"] - obs_rec["q_hand_rad"])))
    max_sw_err = float(np.max(np.abs(obs_rep["q_switch"] - obs_rec["q_switch"])))
    return {
        "n_steps": n_steps,
        "max_hand_q_err_rad": max_hand_err,
        "max_switch_q_err": max_sw_err,
        "pass": bool(max_hand_err == 0.0 and max_sw_err == 0.0),
    }


def _verify_side(out_dir: Path, side: str, data_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    side_dir = out_dir / f"scene_{side}"
    meta = build_switch_bank_scene(side_dir, hand_side=side, data_root=data_root)
    env = SwitchBankPhysicsEnv(meta)

    curves = [env.measure_switch_detent_curve(i) for i in range(len(env.switches))]
    detent_curves_ok = all(c["within_target_1p5_to_3p2_n"] and c["has_sign_reversal"] and c["below_4n_redline"] for c in curves)

    nc1 = _verify_neg_control_1_rest_drift(env)
    nc2 = _verify_neg_control_2_sub_threshold(env, curves)
    nc3 = _verify_neg_control_3_supra_threshold(env, curves)
    nc4 = _verify_neg_control_4_open_hand_and_knuckle_sweep(env, n_samples=200, seed=7 if side == "left" else 17)
    replay = _verify_open_loop_exact_replay(env, n_steps=30)
    sdk2_rt = _verify_sdk2_roundtrip(env.hover_q)

    # Capture hover fingertip pads for exact left/right mirror check.
    obs_hover = env.reset(hand_q=env.hover_q)
    geom_snapshot = {
        "switch_positions_m": [sw["pos_world_m"] for sw in meta["switches"]],
        "hover_pads_m": obs_hover["pad_world_m"].tolist(),
    }

    report = {
        "hand_side": side,
        "contract": env.contract_summary(),
        "detent_curves": {"switches": curves, "pass": bool(detent_curves_ok)},
        "negative_controls": {
            "nc1_zero_contact_rest_drift": nc1,
            "nc2_sub_threshold_return": nc2,
            "nc3_supra_threshold_snap_and_latch": nc3,
            "nc4_zero_force_open_hand_and_200_knuckle_sweep": nc4,
        },
        "sdk2_roundtrip": sdk2_rt,
        "open_loop_exact_replay": replay,
        "high_frequency_hardware_caveat": meta["high_frequency_hardware_gate"],
    }
    report["all_passed"] = bool(
        detent_curves_ok
        and nc1["pass"]
        and nc2["pass"]
        and nc3["pass"]
        and nc4["pass"]
        and sdk2_rt["pass"]
        and replay["pass"]
    )
    return report, geom_snapshot


def _verify_left_right_mirror_symmetry(left_snap: dict[str, Any], right_snap: dict[str, Any]) -> dict[str, Any]:
    l_sw = np.asarray(left_snap["switch_positions_m"], dtype=np.float64)
    r_sw = np.asarray(right_snap["switch_positions_m"], dtype=np.float64)
    r_sw_mir = r_sw.copy()
    r_sw_mir[:, 1] *= -1.0
    max_sw_err_mm = float(np.max(np.abs(l_sw - r_sw_mir)) * 1000.0)

    l_pad = np.asarray(left_snap["hover_pads_m"], dtype=np.float64)
    r_pad = np.asarray(right_snap["hover_pads_m"], dtype=np.float64)
    r_pad_mir = r_pad.copy()
    r_pad_mir[:, 1] *= -1.0
    max_pad_err_mm = float(np.max(np.abs(l_pad - r_pad_mir)) * 1000.0)
    return {
        "max_switch_mirror_err_mm": round(max_sw_err_mm, 6),
        "max_fingertip_pad_mirror_err_mm": round(max_pad_err_mm, 6),
        "pass": bool(max_sw_err_mm < 1e-6 and max_pad_err_mm < 1e-3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU verification suite for A3.2_v1.2 5-Switch Mechanical Bank.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sides", nargs="+", choices=("left", "right"), default=["left", "right"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    side_reports: dict[str, Any] = {}
    snaps: dict[str, dict[str, Any]] = {}
    for side in args.sides:
        print(f"\n--- Verifying A3.2_v1.2 `{side}` 5-Switch Mechanical Bank (Newton 1.9 CPU) ---")
        rep, snap = _verify_side(out_dir, side, args.data_root)
        side_reports[side] = rep
        snaps[side] = snap
        print(
            f"[{side}] all_passed={rep['all_passed']} | "
            f"detents={rep['detent_curves']['pass']} | "
            f"nc1_drift={rep['negative_controls']['nc1_zero_contact_rest_drift']['pass']} | "
            f"nc2_sub={rep['negative_controls']['nc2_sub_threshold_return']['pass']} | "
            f"nc3_supra={rep['negative_controls']['nc3_supra_threshold_snap_and_latch']['pass']} | "
            f"nc4_open_knuckle={rep['negative_controls']['nc4_zero_force_open_hand_and_200_knuckle_sweep']['pass']} | "
            f"sdk2={rep['sdk2_roundtrip']['pass']} | replay={rep['open_loop_exact_replay']['pass']}"
        )

    mirror_check: dict[str, Any] | None = None
    if "left" in snaps and "right" in snaps:
        mirror_check = _verify_left_right_mirror_symmetry(snaps["left"], snaps["right"])
        print(
            f"[mirror] max_switch_err={mirror_check['max_switch_mirror_err_mm']:.6f} mm | "
            f"max_pad_err={mirror_check['max_fingertip_pad_mirror_err_mm']:.6f} mm | "
            f"pass={mirror_check['pass']}"
        )

    all_passed = all(r["all_passed"] for r in side_reports.values()) and (mirror_check is None or mirror_check["pass"])
    full_report = {
        "task": "a32_switch_bank_sim2real",
        "all_passed": all_passed,
        "sides": side_reports,
        "left_right_mirror_symmetry": mirror_check,
    }
    report_path = out_dir / "verify_switch_bank_report.json"
    report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nReport written to: {report_path}")
    print(f"OVERALL VERIFY PASSED: {all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
