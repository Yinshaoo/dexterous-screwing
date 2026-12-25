"""Build and physically verify a smooth, staggered 3-finger (Thumb + Index + Middle) cooperative tripod
reference gait `q_ref(phi)` on `a32_train_neighborhood.xml` via exact MuJoCo pad-frame IK.

Each of the 3 active fingers executes an identical smooth closed elliptical trajectory in the knob's
local (radial_in, tangent_cw) plane, staggered in phase so >= 2 fingers continuously drive the 6-lobe
star knob CW while the 3rd finger smoothly lifts radially clear (~5 mm, well inside the 10.2 mm neighbor
clearance!) and resets back CCW to catch the next petal lobe.

Verified directly inside Newton SolverMuJoCo (ZERO knob actuators, ZERO external forces, ZERO wrist yaw)
across multiple 360-deg initial knob phases before launching 1-GPU Residual PPO!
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
from scipy.optimize import least_squares

from a32_multi_knob.env_multi import A32MultiKnobEnv
from robot_sim.scenes.screwdriver.grasp import _pad_frames
from robot_sim.scenes.screwdriver.scene import platform_hand


DEFAULT_TRAIN_META = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-multi-knob/scene/train_scene_meta.json")


def _finger_ellipse(u: float, *, r_drive_in: float, r_lift_out: float, tang_amp: float, duty: float = 0.66) -> tuple[float, float, float]:
    """Smooth C1 periodic pad offset (dr_inward, dtang_cw, dz) for local finger phase u in [0, 1).

    - u in [0, duty): DRIVE stroke -> pressed inward (+r_drive_in), sweeping smoothly from -tang_amp to +tang_amp CW.
    - u in [duty, 1): RETURN stroke -> lifted outward (-r_lift_out) and slightly up (+2.5 mm), sweeping +tang_amp -> -tang_amp.
    """
    u = u % 1.0
    if u < duty:
        s = u / duty  # 0 -> 1
        # Smooth ease-in/out radial press (stays at full press across middle 70% of drive stroke)
        if s < 0.14:
            p = s / 0.14
            dr = -r_lift_out * 0.25 + (r_drive_in + r_lift_out * 0.25) * (0.5 - 0.5 * math.cos(math.pi * p))
            dz = 0.0010 * (0.5 + 0.5 * math.cos(math.pi * p))
        elif s > 0.86:
            p = (s - 0.86) / 0.14
            dr = r_drive_in - (r_drive_in + r_lift_out * 0.25) * (0.5 - 0.5 * math.cos(math.pi * p))
            dz = 0.0010 * (0.5 - 0.5 * math.cos(math.pi * p))
        else:
            dr = r_drive_in
            dz = 0.0
        # Constant-velocity-like smooth CW tangential sweep from -tang_amp to +tang_amp
        dtang = tang_amp * (2.0 * s - 1.0)
    else:
        s = (u - duty) / (1.0 - duty)  # 0 -> 1
        bell = math.sin(math.pi * s)
        dr = -r_lift_out * (0.25 + 0.75 * bell)
        dz = 0.0010 + 0.0025 * bell
        dtang = tang_amp * math.cos(math.pi * s)
    return dr, dtang, dz


def solve_tripod_gait_knots(
    train_meta: dict,
    *,
    n_knots: int = 64,
    phase_offsets: tuple[float, float, float] = (0.0, 1.0 / 3.0, 2.0 / 3.0),
    r_drive_in: float = 0.0042,
    r_lift_out: float = 0.0048,
    tang_amp: float = 0.0072,
    duty: float = 0.66,
) -> dict:
    """Solve periodic 12D joint knots q_ref[k] (k=0..n_knots-1) tracking the staggered 3-finger ellipse."""
    hand = platform_hand()
    m = mujoco.MjModel.from_xml_path(train_meta["scene_xml"])
    d = mujoco.MjData(m)
    q0 = np.asarray(train_meta["initial_qpos_rad"], dtype=np.float64)
    q_adrs = np.array([int(m.joint(jn).qposadr[0]) for jn in hand.joints], dtype=int)
    f_bids = np.array([int(m.body(fn).id) for fn in hand.fingers[:3]], dtype=int)
    pads_local, pad_norms_local = _pad_frames(hand)

    flex_floor = np.asarray(train_meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
    lo12 = np.maximum(hand.limits[:12, 0], flex_floor)
    hi12 = hand.limits[:12, 1].copy()

    # Baseline pad world positions at q0
    d.qpos[:] = 0.0
    d.qpos[q_adrs] = q0
    mujoco.mj_forward(m, d)
    base_pads = np.array([
        d.xpos[f_bids[i]] + d.xmat[f_bids[i]].reshape(3, 3) @ pads_local[i]
        for i in range(3)
    ], dtype=np.float64)

    # Radial inward and CW tangential unit vectors for each finger around knob axis (0, 0)
    n_in = np.zeros((3, 3), dtype=np.float64)
    t_cw = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        v = base_pads[i, :2]
        v_norm = max(float(np.linalg.norm(v)), 1e-6)
        ux, uy = v[0] / v_norm, v[1] / v_norm
        n_in[i] = [-ux, -uy, 0.0]
        t_cw[i] = [uy, -ux, 0.0]  # r x t_cw = [0, 0, -1] -> exact CW tightening!

    # Solve per-finger independent 4-DoF IK at each knot (smooth warm-started around the cycle!)
    knots = np.zeros((n_knots, 12), dtype=np.float64)
    max_pos_err_mm = 0.0
    for fi in range(3):
        sl = slice(4 * fi, 4 * (fi + 1))
        q_prev = q0[sl].copy()
        # Do 2 passes around the periodic loop so knot 0 matches knot n_knots-1 smoothly!
        for _pass in range(2):
            for k in range(n_knots):
                phi = (k / n_knots + phase_offsets[fi]) % 1.0
                dr, dtang, dz = _finger_ellipse(
                    phi, r_drive_in=r_drive_in, r_lift_out=r_lift_out, tang_amp=tang_amp, duty=duty
                )
                target = base_pads[fi] + dr * n_in[fi] + dtang * t_cw[fi] + np.array([0.0, 0.0, dz])

                def _res(q4: np.ndarray) -> np.ndarray:
                    d.qpos[:] = 0.0
                    d.qpos[q_adrs] = q0
                    d.qpos[q_adrs[sl]] = q4
                    mujoco.mj_kinematics(m, d)
                    R = d.xmat[f_bids[fi]].reshape(3, 3)
                    p = d.xpos[f_bids[fi]] + R @ pads_local[fi]
                    n_w = R @ pad_norms_local[fi]
                    pos_err = (p - target) * 180.0
                    # Keep belly pad facing inward toward knob center!
                    ori_err = np.array([max(0.0, 0.72 - float(np.dot(n_w, n_in[fi]))) * 2.5])
                    reg_q0 = (q4 - q0[sl]) * 0.25
                    reg_sm = (q4 - q_prev) * 0.45
                    return np.concatenate([pos_err, ori_err, reg_q0, reg_sm])

                sol = least_squares(_res, q_prev, bounds=(lo12[sl], hi12[sl]), ftol=1e-7, xtol=1e-7, max_nfev=60)
                q_prev = sol.x.copy()
                knots[k, sl] = q_prev

        # Audit final tracking error on pass 2
        for k in range(n_knots):
            phi = (k / n_knots + phase_offsets[fi]) % 1.0
            dr, dtang, dz = _finger_ellipse(
                phi, r_drive_in=r_drive_in, r_lift_out=r_lift_out, tang_amp=tang_amp, duty=duty
            )
            target = base_pads[fi] + dr * n_in[fi] + dtang * t_cw[fi] + np.array([0.0, 0.0, dz])
            d.qpos[:] = 0.0
            d.qpos[q_adrs] = q0
            d.qpos[q_adrs[sl]] = knots[k, sl]
            mujoco.mj_kinematics(m, d)
            p = d.xpos[f_bids[fi]] + d.xmat[f_bids[fi]].reshape(3, 3) @ pads_local[fi]
            max_pos_err_mm = max(max_pos_err_mm, float(np.linalg.norm(p - target) * 1000.0))

    # Light periodic Fourier smoothing to guarantee ultra-clean C-infinity joint velocity continuity
    fft = np.fft.rfft(knots, axis=0)
    fft[8:] = 0.0  # keep harmonics 0..7 (captures exact ellipse + staggered timing smoothly)
    knots_smooth = np.clip(np.fft.irfft(fft, n=n_knots, axis=0), lo12[None, :], hi12[None, :])

    # Verify neighbor clearances across ALL 64 knots at BOTH z=0 and z=-9mm!
    nbr_b = int(m.body("neighbor_knobs").id)
    nbr_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == nbr_b and int(m.geom_contype[g]) != 0]
    hand_geoms = [g for g in range(m.ngeom) if int(m.geom_contype[g]) == 1]
    wz_adr = int(m.joint("wrist_z").qposadr[0])
    min_nbr_z0 = 1e9
    min_nbr_z9 = 1e9
    for k in range(n_knots):
        d.qpos[:] = 0.0
        d.qpos[q_adrs] = q0
        d.qpos[q_adrs[:12]] = knots_smooth[k]
        d.qpos[wz_adr] = 0.0
        mujoco.mj_forward(m, d)
        for hg in hand_geoms:
            for ng in nbr_geoms:
                min_nbr_z0 = min(min_nbr_z0, float(mujoco.mj_geomDistance(m, d, hg, ng, 0.05, None)))
        d.qpos[wz_adr] = -0.009
        mujoco.mj_forward(m, d)
        for hg in hand_geoms:
            for ng in nbr_geoms:
                min_nbr_z9 = min(min_nbr_z9, float(mujoco.mj_geomDistance(m, d, hg, ng, 0.05, None)))

    return {
        "n_knots": n_knots,
        "phase_offsets": list(phase_offsets),
        "r_drive_in_m": r_drive_in,
        "r_lift_out_m": r_lift_out,
        "tang_amp_m": tang_amp,
        "duty": duty,
        "max_ik_pos_err_mm": round(max_pos_err_mm, 3),
        "min_neighbor_clear_z0_mm": round(min_nbr_z0 * 1000.0, 2),
        "min_neighbor_clear_zdeep9mm_mm": round(min_nbr_z9 * 1000.0, 2),
        "knots_12": knots_smooth.tolist(),
    }


def eval_gait_knots(knots_12: np.ndarray, phi: float) -> np.ndarray:
    """Periodic linear interpolation of 12D joint knots at phase phi in [0, 1)."""
    n = len(knots_12)
    x = (phi % 1.0) * n
    i0 = int(math.floor(x)) % n
    i1 = (i0 + 1) % n
    a = x - math.floor(x)
    return (1.0 - a) * knots_12[i0] + a * knots_12[i1]


def verify_open_loop_gait(train_meta: dict, gait: dict, freq_hz: float = 1.4, seconds: float = 10.0) -> dict:
    """Verify the pure open-loop 3-finger tripod gait in Newton SolverMuJoCo (ZERO knob torque!)."""
    env = A32MultiKnobEnv(train_meta)
    q0 = np.asarray(train_meta["initial_qpos_rad"], dtype=np.float64)
    knots = np.asarray(gait["knots_12"], dtype=np.float64)
    n_steps = int(round(seconds / env.dt))
    trials = []

    for yaw_deg in (7.5, 97.5, 187.5, 277.5):
        env.reset(init_yaws_rad=[math.radians(yaw_deg)], active_knob_idx=0)
        phi = 0.0
        imp = np.zeros(3, dtype=np.float64)
        multi_steps = 0
        three_steps = 0
        contacts = 0
        pad_contacts = 0
        max_bd = 0.0
        max_nbr = 0.0
        max_pitch = 0.0
        cmd = q0.copy()
        for step_i in range(n_steps):
            # Smoothly blend from q0 into gait over first 0.20 s (10 steps)
            blend = min(1.0, (step_i + 1) / 10.0)
            q_ref = eval_gait_knots(knots, phi)
            cmd[:12] = (1.0 - blend) * q0[:12] + blend * q_ref
            cmd[12:] = q0[12:]
            raw = env.step(cmd, active_knob_idx=0, auto_wrist_follow=True)
            phi = (phi + freq_hz * env.dt) % 1.0

            contacts += int(raw["hand_knob_contacts"])
            pad_contacts += int(raw["pad_contacts"])
            if int(raw["n_pad_fingers"]) >= 2:
                multi_steps += 1
            if int(raw["n_pad_fingers"]) >= 3:
                three_steps += 1
            f_tau_pos = np.where(raw["finger_pad"] > 0, np.maximum(0.0, raw["finger_torque_nm"]), 0.0)
            imp += f_tau_pos * env.dt
            max_bd = max(max_bd, float(raw["board_force_n"]))
            max_nbr = max(max_nbr, float(raw["neighbor_force_n"]))
            max_pitch = max(max_pitch, abs(float(raw["pitch_residual_m"])))
            if raw["net_turns"] >= 12.0:
                break

        el = (step_i + 1) * env.dt
        tot_imp = float(np.sum(imp))
        shares = (imp / tot_imp).tolist() if tot_imp > 1e-9 else [0.0, 0.0, 0.0]
        trials.append({
            "yaw_deg": yaw_deg,
            "time_s": round(el, 2),
            "net_turns": round(float(raw["net_turns"]), 3),
            "turns_per_sec": round(float(raw["net_turns"] / max(el, 1e-6)), 4),
            "rpm": round(float(raw["net_turns"] / max(el, 1e-6) * 60.0), 1),
            "multi_finger_frac": round(multi_steps / (step_i + 1), 3),
            "three_finger_frac": round(three_steps / (step_i + 1), 3),
            "finger_torque_shares": [round(x, 3) for x in shares],
            "min_finger_torque_share": round(min(shares), 3),
            "pad_fraction": round(pad_contacts / max(contacts, 1), 3),
            "max_board_force_n": round(max_bd, 3),
            "max_neighbor_force_n": round(max_nbr, 3),
            "max_pitch_error_m": max_pitch,
            "mujoco_warning": bool(raw["mujoco_warning"]),
        })
    return {
        "freq_hz": freq_hz,
        "mean_net_turns": round(float(np.mean([t["net_turns"] for t in trials])), 3),
        "mean_rpm": round(float(np.mean([t["rpm"] for t in trials])), 1),
        "mean_multi_finger_frac": round(float(np.mean([t["multi_finger_frac"] for t in trials])), 3),
        "mean_finger_torque_shares": [
            round(float(np.mean([t["finger_torque_shares"][i] for t in trials])), 3) for i in range(3)
        ],
        "min_finger_torque_share": round(float(min(t["min_finger_torque_share"] for t in trials)), 3),
        "mean_pad_fraction": round(float(np.mean([t["pad_fraction"] for t in trials])), 3),
        "max_board_force_n": round(float(max(t["max_board_force_n"] for t in trials)), 3),
        "max_neighbor_force_n": round(float(max(t["max_neighbor_force_n"] for t in trials)), 3),
        "trials": trials,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-meta", type=Path, default=DEFAULT_TRAIN_META)
    p.add_argument("--out-path", type=Path, default=DEFAULT_TRAIN_META.parent / "tripod_gait_ref.json")
    args = p.parse_args()
    if os.uname().nodename != "TenseiNode1" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside Slurm job on TenseiNode1")

    t0 = time.monotonic()
    train_meta = json.loads(args.train_meta.read_text())

    # Sweep a tiny grid of (r_drive_in, tang_amp, phase_offsets) to pick the cleanest, strongest 3-finger tripod base gait!
    candidates = [
        ("stagger_120_med", (0.0, 1.0 / 3.0, 2.0 / 3.0), 0.0040, 0.0045, 0.0070, 0.68),
        ("stagger_120_firm", (0.0, 1.0 / 3.0, 2.0 / 3.0), 0.0052, 0.0045, 0.0080, 0.68),
        ("couple_relay", (0.0, 0.50, 0.15), 0.0048, 0.0045, 0.0078, 0.66),
    ]
    best_score = -1e9
    best_bundle = None
    for name, offsets, r_in, r_out, t_amp, duty in candidates:
        gait = solve_tripod_gait_knots(
            train_meta,
            n_knots=64,
            phase_offsets=offsets,
            r_drive_in=r_in,
            r_lift_out=r_out,
            tang_amp=t_amp,
            duty=duty,
        )
        ver = verify_open_loop_gait(train_meta, gait, freq_hz=1.4, seconds=8.0)
        sh = ver["mean_finger_torque_shares"]
        print(
            f"CANDIDATE {name}: turns={ver['mean_net_turns']:.2f} ({ver['mean_rpm']:.1f} RPM) "
            f"multi={ver['mean_multi_finger_frac']*100:.1f}% T/I/M={sh[0]*100:.0f}/{sh[1]*100:.0f}/{sh[2]*100:.0f}% "
            f"(min={ver['min_finger_torque_share']*100:.1f}%) pad={ver['mean_pad_fraction']*100:.1f}% "
            f"bdF={ver['max_board_force_n']:.2f}N nbrF={ver['max_neighbor_force_n']:.2f}N "
            f"clear_z9={gait['min_neighbor_clear_zdeep9mm_mm']:.2f}mm",
            flush=True,
        )
        score = (
            ver["mean_net_turns"]
            + 8.0 * ver["min_finger_torque_share"]
            + 3.0 * ver["mean_multi_finger_frac"]
            - 0.5 * ver["max_neighbor_force_n"]
            - 0.5 * ver["max_board_force_n"]
        )
        if score > best_score:
            best_score = score
            best_bundle = {"name": name, "gait": gait, "open_loop_verify": ver}

    assert best_bundle is not None
    out_doc = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "selected_name": best_bundle["name"],
        **best_bundle["gait"],
        "open_loop_verify": best_bundle["open_loop_verify"],
    }
    args.out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print("SAVED BEST GAIT:", args.out_path, "selected=", best_bundle["name"], flush=True)


if __name__ == "__main__":
    main()
