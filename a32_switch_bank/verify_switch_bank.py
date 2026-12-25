"""CPU-only Slurm verification suite for Demo 2 (A3.2_v1.2 left + right 5-Switch Mechanical Bank).

Verifies on BOTH `left` and `right` `A3.2_v1.2` hands via Newton 1.9 / SolverMuJoCo:
  1. Compiled scene & physics anti-cheat contracts (`nu == 20`, zero wrist joints, zero switch actuators,
     zero welds `neq == 0`, 5 passive spatial tendons, 24 intact hand hulls, compiled `m.body_gravcomp`
     `== 1.0` on all 21 hand links & `0.0` on all 5 switches, compiled `hand_friction` applied, all 5
     knuckle-carrier excludes verified in `m.exclude_signature`, explicit pre-STEP CAD proxy label).
  2. Quasi-static passive detent curves (`1.5-3.2 N <= 4.0 N`): strict over-center bistable sign reversal
     on `S0-S3`, and monostable coaxial return spring + crisp tactile breakover drop on `S4`.
  3. 4 Mandatory Detent Negative Controls:
       (i)   Zero-contact rest drift (`2.0 s` @ `50 Hz`, `0` spurious flips, `< 0.1 deg / < 0.1 mm` drift).
       (ii)  Sub-threshold push (`0.90 * F_peak` achieving `>= 15%` measurable mid-stroke deflection before
             release) + **bidirectional 70% partial-barrier release** (OFF & ON wells for `S0-S3`; partial
             `-2.1 mm` press release from both latched=0 and latched=1 for `S4`) -> 100% return to original state.
       (iii) Supra-threshold actuation (`1.5-3.2 N`): bidirectional (`OFF->ON` and `ON->OFF`) snap+latch for
             bistable `S0-S3`; two consecutive **downward-only** push+release cycles (`0->1->0`, zero upward ghost
             pull!) for `S4`, PLUS **real A3.2_v1.2 thumb finger-contact** `0->1->0` downward push-on/push-off
             verification (`qfrc_applied == 0.0`).
       (iv)  Zero-force open-hand stability (`1.5 s`, `max_hand_q_drift_rad < 1e-4`, zero contacts, all finite)
             + 200-sample random valid-q knuckle self-collision sweep (`0/200` knuckle false hits AND positive
             liveness `non_excluded_self_contacts > 0`) + `+-3.5 mm` XY / `+-2.0 mm` Z mount-DR zero-contact reset.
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
from scipy.optimize import least_squares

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
    """(ii) Sub-threshold force push with >=15% mid-stroke deflection + bidirectional 70% release -> returns to start."""
    m, d = env.native, env.data
    rows = []
    for idx, (sw, cv) in enumerate(zip(env.switches, curves, strict=True)):
        q_adr = int(env.switch_q[idx])
        dof_adr = int(env.switch_dof[idx])
        arm = float(sw["contact_lever_arm_m"])
        f_peak = float(cv["peak_force_n"])
        mode = sw["mechanics_mode"]

        if mode == "bistable_overcenter":
            f_sub = 0.90 * f_peak
            half_travel = 0.5 * abs(float(sw["on_pos"]) - float(sw["off_pos"]))
            mid = 0.5 * (float(sw["off_pos"]) + float(sw["on_pos"]))

            # Part A: Smoothly ramped sub-threshold push from OFF side lifts genuinely off stop (>= 15% toward 0) & returns.
            env.reset(switch_states=(0, 0, 0, 0, 0))
            for _ in range(100):
                mujoco.mj_step(m, d)
            q_start = float(d.qpos[q_adr])
            max_defl_a = 0.0
            for k in range(500):
                ramp = min(1.0, float(k + 1) / 250.0)
                d.qfrc_applied[dof_adr] = +ramp * f_sub * arm
                mujoco.mj_step(m, d)
                max_defl_a = max(max_defl_a, abs(float(d.qpos[q_adr]) - q_start))
            d.qfrc_applied[:] = 0.0
            for _ in range(1000):
                mujoco.mj_step(m, d)
            st_a = switch_binary_state(sw, float(d.qpos[q_adr]))
            fin_a = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
            defl_pct_a = (max_defl_a / half_travel) * 100.0

            # Part B (Bidirectional): 70% partial-barrier release from BOTH OFF (0) AND ON (1) bistable wells!
            part_b = {}
            for well_name, well_st, well_q in (("off_well", 0, float(sw["off_pos"])), ("on_well", 1, float(sw["on_pos"]))):
                init_pat = [0, 0, 0, 0, 0]
                init_pat[idx] = well_st
                env.reset(switch_states=init_pat)
                q_part = well_q + 0.70 * (mid - well_q)
                d.qpos[q_adr] = q_part
                d.qvel[dof_adr] = 0.0
                d.qfrc_applied[:] = 0.0
                mujoco.mj_forward(m, d)
                for _ in range(1000):
                    mujoco.mj_step(m, d)
                st_b = switch_binary_state(sw, float(d.qpos[q_adr]))
                fin_b = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
                part_b[well_name] = {
                    "release_q": round(q_part, 5),
                    "final_q": round(float(d.qpos[q_adr]), 5),
                    "returned_state": st_b,
                    "pass": bool(fin_b and st_b == well_st),
                }

            rows.append({
                "id": sw["id"],
                "mechanics_mode": mode,
                "f_sub_n": round(f_sub, 3),
                "sub_push_deflection_pct": round(defl_pct_a, 1),
                "state_after_sub_push": st_a,
                "bidirectional_70pct_release": part_b,
                "pass": bool(
                    fin_a
                    and defl_pct_a >= 15.0
                    and st_a == 0
                    and part_b["off_well"]["pass"]
                    and part_b["on_well"]["pass"]
                ),
            })
        else:
            # S4 monostable tactile clicky push-button: sub-threshold downward push (< F_peak) achieves >= 15%
            # of click depth without tripping -3.0 mm latch, and partial -2.1 mm release from both latched=0 and latched=1
            # returns cleanly to 0.0 mm with zero spurious latch flip!
            f_sub = 0.90 * f_peak
            click_depth = abs(float(sw["latch_threshold"]))

            env.reset(switch_states=(0, 0, 0, 0, 0))
            for _ in range(100):
                mujoco.mj_step(m, d)
            q_start = float(d.qpos[q_adr])
            max_defl_a = 0.0
            for k in range(500):
                ramp = min(1.0, float(k + 1) / 250.0)
                d.qfrc_applied[dof_adr] = -ramp * f_sub * arm
                mujoco.mj_step(m, d)
                env._update_s4_flipflop()
                max_defl_a = max(max_defl_a, abs(float(d.qpos[q_adr]) - q_start))
            d.qfrc_applied[:] = 0.0
            for _ in range(1000):
                mujoco.mj_step(m, d)
                env._update_s4_flipflop()
            defl_pct_a = (max_defl_a / click_depth) * 100.0
            z_ret_a_mm = float(d.qpos[q_adr] * 1000.0)
            st_a = int(env.s4_latched_state)
            fin_a = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

            part_b = {}
            for well_name, init_latch in (("latched_off", 0), ("latched_on", 1)):
                env.reset(switch_states=(0, 0, 0, 0, init_latch))
                q_part = 0.70 * float(sw["latch_threshold"])  # -2.1 mm (70% of -3.0 mm click depth)
                d.qpos[q_adr] = q_part
                d.qvel[dof_adr] = 0.0
                d.qfrc_applied[:] = 0.0
                mujoco.mj_forward(m, d)
                for _ in range(1000):
                    mujoco.mj_step(m, d)
                    env._update_s4_flipflop()
                fin_b = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
                z_ret_b_mm = float(d.qpos[q_adr] * 1000.0)
                part_b[well_name] = {
                    "release_z_mm": round(q_part * 1000.0, 2),
                    "final_z_mm": round(z_ret_b_mm, 3),
                    "latched_state_unchanged": bool(env.s4_latched_state == init_latch),
                    "pass": bool(fin_b and env.s4_latched_state == init_latch and abs(z_ret_b_mm) < 0.15),
                }

            rows.append({
                "id": sw["id"],
                "mechanics_mode": mode,
                "f_sub_n": round(f_sub, 3),
                "sub_push_deflection_pct": round(defl_pct_a, 1),
                "final_z_after_sub_mm": round(z_ret_a_mm, 3),
                "latched_after_sub_push": st_a,
                "bidirectional_70pct_release": part_b,
                "pass": bool(
                    fin_a
                    and defl_pct_a >= 15.0
                    and st_a == 0
                    and abs(z_ret_a_mm) < 0.15
                    and part_b["latched_off"]["pass"]
                    and part_b["latched_on"]["pass"]
                ),
            })
    return {"switches": rows, "pass": bool(all(r["pass"] for r in rows))}


def _verify_s4_real_thumb_contact(env: SwitchBankPhysicsEnv) -> dict[str, Any]:
    """Verify real A3.2_v1.2 thumb downward finger-contact actuation of S4 (`0 -> 1 -> 0`, `qfrc_applied == 0`)."""
    m, d = env.native, env.data
    s4_pos = np.asarray(env.switches[4]["pos_world_m"], dtype=np.float64)
    lo = SDK2_SAFE_LOWER_RAD_20[:4] + 0.05
    hi = SDK2_SAFE_UPPER_RAD_20[:4] - 0.05

    def _solve_thumb_waypoint(target: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
        def res(x: np.ndarray) -> np.ndarray:
            q = env.hover_q.copy()
            q[:4] = x
            d.qpos[env.native_hand_q] = q
            mujoco.mj_kinematics(m, d)
            bid = int(env.distal_body_ids[0])
            pw = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ env.pads_local[0]
            nw = d.xmat[bid].reshape(3, 3) @ env.pad_normals_local[0]
            return np.r_[pw - target, 0.008 * (nw - np.array([0.0, 0.0, -1.0])), 0.005 * (x - q_seed)]

        sol = least_squares(res, q_seed, bounds=(lo, hi))
        q = env.hover_q.copy()
        q[:4] = sol.x
        return clamp_rad_for_sdk2(q, urdf_lo20=env.hand.limits[:, 0], urdf_hi20=env.hand.limits[:, 1])

    # Solve a smooth vertical Cartesian ramp from +16.0 mm (0-contact hover above S4 cap) down to 0.0 mm in 0.5 mm steps.
    # Sequential warm-starting avoids joint-space jumps, tangential cap-rim scraping, and single-step force spikes.
    env.reset(switch_states=(0, 0, 0, 0, 0))
    waypoints: list[np.ndarray] = []
    q_seed = env.hover_q[:4].copy()
    for dz_mm in np.linspace(16.0, 0.0, 33):
        qw = _solve_thumb_waypoint(s4_pos + np.array([0.0, 0.0, float(dz_mm) * 1e-3], dtype=np.float64), q_seed)
        waypoints.append(qw)
        q_seed = qw[:4].copy()
    q_above = waypoints[0]

    # Run TWO pure-contact press-and-release cycles using env.step() (strictly qfrc_applied == 0.0!).
    obs = env.reset(switch_states=(0, 0, 0, 0, 0))
    cycle_logs = []
    for cycle in range(2):
        for _ in range(25):
            obs = env.step(q_above)
        clear_start = bool(obs["hand_switch_contacts"] == 0 and obs["hand_panel_contacts"] == 0)
        min_z_mm = 0.0
        max_thumb_f = 0.0
        last_idx = 0
        for idx_w, qw in enumerate(waypoints):
            obs = env.step(qw)
            last_idx = idx_w
            min_z_mm = min(min_z_mm, float(obs["q_switch"][4] * 1000.0))
            max_thumb_f = max(max_thumb_f, float(obs["finger_forces_n"][0]))
            if obs["q_switch"][4] <= -0.0032:
                break
        # Smoothly retract thumb back along the Cartesian ramp and let coaxial return spring lift plunger to 0.0 mm.
        for qw in reversed(waypoints[: last_idx + 1 : 2]):
            obs = env.step(qw)
        for _ in range(25):
            obs = env.step(q_above)
        cycle_logs.append({
            "cycle": cycle + 1,
            "clear_start_no_contact": clear_start,
            "min_plunger_z_mm": round(min_z_mm, 3),
            "released_plunger_z_mm": round(float(obs["q_switch"][4] * 1000.0), 3),
            "latched_state_after_release": int(obs["s4_latched_state"]),
            "rearmed_after_release": bool(obs["s4_armed"]),
            "max_thumb_force_n": round(max_thumb_f, 3),
            "all_finite": bool(obs["all_finite"]),
        })

    c1, c2 = cycle_logs
    passed = bool(
        c1["all_finite"]
        and c2["all_finite"]
        and c1["clear_start_no_contact"]
        and c2["clear_start_no_contact"]
        and c1["latched_state_after_release"] == 1
        and c1["rearmed_after_release"]
        and abs(c1["released_plunger_z_mm"]) < 0.15
        and c2["latched_state_after_release"] == 0
        and c2["rearmed_after_release"]
        and abs(c2["released_plunger_z_mm"]) < 0.15
        and 0.5 <= c1["max_thumb_force_n"] <= 4.0
        and 0.5 <= c2["max_thumb_force_n"] <= 4.0
    )
    return {"cycles": cycle_logs, "pass": passed}


def _verify_neg_control_3_supra_threshold(env: SwitchBankPhysicsEnv, curves: list[dict[str, Any]]) -> dict[str, Any]:
    """(iii) Supra-threshold actuation (1.5-3.2 N): bidirectional bistable S0-S3 + downward-only S4 flip-flop + real thumb."""
    m, d = env.native, env.data
    rows = []
    for idx, (sw, cv) in enumerate(zip(env.switches, curves, strict=True)):
        q_adr = int(env.switch_q[idx])
        dof_adr = int(env.switch_dof[idx])
        arm = float(sw["contact_lever_arm_m"])
        f_peak = float(cv["peak_force_n"])
        f_supra = min(3.18, 1.20 * f_peak)
        mode = sw["mechanics_mode"]

        if mode == "bistable_overcenter":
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
                "mechanics_mode": mode,
                "f_supra_n": round(f_supra, 3),
                "within_1p5_to_3p2_n": bool(1.5 <= f_supra <= 3.2),
                "off_to_on_latched_state": st_on,
                "on_to_off_latched_state": st_off,
                "q_on_hold": round(q_on_hold, 5),
                "q_off_hold": round(q_off_hold, 5),
                "pass": bool(fin_on and fin_off and 1.5 <= f_supra <= 3.2 and st_on == 1 and st_off == 0),
            })
        else:
            # S4: TWO consecutive DOWNWARD-ONLY presses (zero upward ghost pull!).
            env.reset(switch_states=(0, 0, 0, 0, 0))
            # Downward press 1: OFF -> ON, then release -> coaxial spring returns plunger to 0.0 mm, latch stays 1.
            for _ in range(500):
                d.qfrc_applied[dof_adr] = -f_supra * arm
                mujoco.mj_step(m, d)
                env._update_s4_flipflop()
            d.qfrc_applied[:] = 0.0
            for _ in range(1000):
                mujoco.mj_step(m, d)
                env._update_s4_flipflop()
            st_on = int(env.s4_latched_state)
            z_after_p1_mm = float(d.qpos[q_adr] * 1000.0)
            rearmed_p1 = bool(env.s4_armed)
            fin_on = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

            # Downward press 2: ON -> OFF, then release -> coaxial spring returns plunger to 0.0 mm, latch stays 0.
            for _ in range(500):
                d.qfrc_applied[dof_adr] = -f_supra * arm
                mujoco.mj_step(m, d)
                env._update_s4_flipflop()
            d.qfrc_applied[:] = 0.0
            for _ in range(1000):
                mujoco.mj_step(m, d)
                env._update_s4_flipflop()
            st_off = int(env.s4_latched_state)
            z_after_p2_mm = float(d.qpos[q_adr] * 1000.0)
            rearmed_p2 = bool(env.s4_armed)
            fin_off = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())

            rows.append({
                "id": sw["id"],
                "mechanics_mode": mode,
                "f_supra_downward_n": round(f_supra, 3),
                "within_1p5_to_3p2_n": bool(1.5 <= f_supra <= 3.2),
                "downward_press1_latched_state": st_on,
                "downward_press1_return_z_mm": round(z_after_p1_mm, 3),
                "downward_press2_latched_state": st_off,
                "downward_press2_return_z_mm": round(z_after_p2_mm, 3),
                "upward_ghost_pull_used": False,
                "pass": bool(
                    fin_on
                    and fin_off
                    and 1.5 <= f_supra <= 3.2
                    and st_on == 1
                    and rearmed_p1
                    and abs(z_after_p1_mm) < 0.15
                    and st_off == 0
                    and rearmed_p2
                    and abs(z_after_p2_mm) < 0.15
                ),
            })

    thumb_contact = _verify_s4_real_thumb_contact(env)
    return {
        "switches": rows,
        "s4_real_thumb_contact_flipflop": thumb_contact,
        "pass": bool(all(r["pass"] for r in rows) and thumb_contact["pass"]),
    }


def _verify_neg_control_4_open_hand_and_knuckle_sweep(
    env: SwitchBankPhysicsEnv,
    *,
    n_samples: int = 200,
    seed: int = 7,
) -> dict[str, Any]:
    """(iv) Zero-force open-hand stability (`max_drift < 1e-4`) + 200 valid-q knuckle sweep (with liveness) + DR."""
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
    # P1-3: Gate open_hand_ok strictly on max_q_drift_rad < 1e-4 so broken gravcomp cannot pass silently!
    open_hand_ok = bool(
        all_fin and max_con == 0 and max_q_drift_rad < 1e-4 and tuple(obs["switch_states"]) == (0, 0, 0, 0, 0)
    )

    # Part B: 200 random SDK-2.0.0-valid q knuckle-carrier self-collision sweep + positive liveness check (P2-2).
    rng = np.random.default_rng(seed)
    excluded_pairs = {frozenset(p) for p in KNUCKLE_CARRIER_EXCLUDES}
    m, d = env.native, env.data
    env.reset(hand_q=env.hover_q, panel_offset_xyz=np.array([0.0, 0.0, -2.0]))  # park panel away for pure self-collision
    knuckle_false_hits = 0
    non_excluded_self_contacts = 0
    for _ in range(n_samples):
        d.qpos[env.native_hand_q] = rng.uniform(SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
        mujoco.mj_forward(m, d)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            bid1 = int(m.geom_bodyid[con.geom1])
            bid2 = int(m.geom_bodyid[con.geom2])
            if bid1 not in env.hand_body_ids or bid2 not in env.hand_body_ids:
                continue
            b1 = env.body_link_names[bid1]
            b2 = env.body_link_names[bid2]
            if frozenset((b1, b2)) in excluded_pairs:
                knuckle_false_hits += 1
            else:
                non_excluded_self_contacts += 1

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
            "drift_lt_1e4": bool(max_q_drift_rad < 1e-4),
            "all_finite": all_fin,
            "pass": open_hand_ok,
        },
        "knuckle_self_collision_sweep": {
            "n_samples": n_samples,
            "knuckle_false_collisions": knuckle_false_hits,
            "non_excluded_self_contacts": non_excluded_self_contacts,
            "pass": bool(knuckle_false_hits == 0 and non_excluded_self_contacts > 0),
        },
        "mount_dr_reset_corners": {
            "n_corners": len(dr_corners),
            "max_contacts": dr_max_con,
            "pass": bool(dr_max_con == 0),
        },
        "pass": bool(open_hand_ok and knuckle_false_hits == 0 and non_excluded_self_contacts > 0 and dr_max_con == 0),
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
    detent_curves_ok = all(c["curve_valid"] for c in curves)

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
            "nc3_supra_threshold_and_s4_thumb_contact": nc3,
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
            f"nc3_supra_thumb={rep['negative_controls']['nc3_supra_threshold_and_s4_thumb_contact']['pass']} | "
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
