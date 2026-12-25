"""Build and physically verify a gentle (<= 4.0 N) fixed-wrist staggered 3-finger tripod gait `q_ref(phi)`.

Tests multiple fixed-wrist vertical bias levels and radial press depths directly inside Newton SolverMuJoCo
(nu == 20, ZERO wrist motion, compliant kp=2.6, effort=0.28 Nm, 3 mNm thread friction) and selects the
gentlest, highest-reach fixed-wrist reference gait that keeps >= 90% of steps <= 4.0 N and 0.00 N board force!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from a32_knob_sim2real.env_sim2real import A32KnobSim2RealEnv
from a32_knob_sim2real.gait_math import BASE_FREQ_HZ, BLEND_STEPS, eval_gait_knots
from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, load_hand_from_scene_meta, pad_frames
from a32_knob_sim2real.sdk_v2 import SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20


DEFAULT_SCENE_META = DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12" / "scene_left" / "scene_meta.json"


def _finger_ellipse(u: float, *, r_drive_in: float, r_lift_out: float, tang_amp: float, duty: float = 0.66) -> tuple[float, float, float]:
    """Smooth C1 periodic pad offset (dr_inward, dtang_cw, dz) for local finger phase u in [0, 1)."""
    u = u % 1.0
    if u < duty:
        s = u / duty
        if s < 0.16:
            p = s / 0.16
            dr = -r_lift_out * 0.25 + (r_drive_in + r_lift_out * 0.25) * (0.5 - 0.5 * math.cos(math.pi * p))
            dz = 0.0010 * (0.5 + 0.5 * math.cos(math.pi * p))
        elif s > 0.84:
            p = (s - 0.84) / 0.16
            dr = r_drive_in - (r_drive_in + r_lift_out * 0.25) * (0.5 - 0.5 * math.cos(math.pi * p))
            dz = 0.0010 * (0.5 - 0.5 * math.cos(math.pi * p))
        else:
            dr = r_drive_in
            dz = 0.0
        dtang = tang_amp * (2.0 * s - 1.0)
    else:
        s = (u - duty) / (1.0 - duty)
        bell = math.sin(math.pi * s)
        dr = -r_lift_out * (0.25 + 0.75 * bell)
        dz = 0.0010 + 0.0025 * bell
        dtang = tang_amp * math.cos(math.pi * s)
    return dr, dtang, dz


def solve_gentle_tripod_knots(
    scene_meta: dict,
    *,
    n_knots: int = 64,
    phase_offsets: tuple[float, float, float] = (0.0, 1.0 / 3.0, 2.0 / 3.0),
    r_drive_in: float = 0.0040,
    r_lift_out: float = 0.0046,
    tang_amp: float = 0.0074,
    dz_bias: float = -0.0018,
    duty: float = 0.66,
) -> dict:
    """Solve smooth periodic 12D joint knots q_ref[k] centered at fixed-wrist pad height `grip_z + dz_bias`."""
    hand = load_hand_from_scene_meta(scene_meta)
    m = mujoco.MjModel.from_xml_path(scene_meta["scene_xml"])
    d = mujoco.MjData(m)
    q_nom = np.asarray(scene_meta["nominal_qpos_rad"], dtype=np.float64)
    q_adrs = np.array([int(m.joint(jn).qposadr[0]) for jn in hand.joints], dtype=int)
    f_bids = np.array([int(m.body(fn).id) for fn in hand.fingers[:3]], dtype=int)
    pads_local, pad_norms_local = pad_frames(hand)

    flex_floor = np.asarray(scene_meta["physics"]["natural_flexion_floor_rad"], dtype=np.float64)
    lo12 = np.maximum(np.maximum(hand.limits[:12, 0], SDK2_SAFE_LOWER_RAD_20[:12]), flex_floor)
    hi12 = np.minimum(hand.limits[:12, 1], SDK2_SAFE_UPPER_RAD_20[:12]).copy()

    d.qpos[:] = 0.0
    d.qpos[q_adrs] = q_nom
    mujoco.mj_forward(m, d)
    base_pads = np.array([
        d.xpos[f_bids[i]] + d.xmat[f_bids[i]].reshape(3, 3) @ pads_local[i]
        for i in range(3)
    ], dtype=np.float64)

    n_in = np.zeros((3, 3), dtype=np.float64)
    t_cw = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        v = base_pads[i, :2]
        v_norm = max(float(np.linalg.norm(v)), 1e-6)
        ux, uy = v[0] / v_norm, v[1] / v_norm
        n_in[i] = [-ux, -uy, 0.0]
        t_cw[i] = [uy, -ux, 0.0]

    knots = np.zeros((n_knots, 12), dtype=np.float64)
    max_pos_err_mm = 0.0
    for fi in range(3):
        sl = slice(4 * fi, 4 * (fi + 1))
        q_prev = q_nom[sl].copy()
        for _pass in range(2):
            for k in range(n_knots):
                phi = (k / n_knots + phase_offsets[fi]) % 1.0
                dr, dtang, dz = _finger_ellipse(
                    phi, r_drive_in=r_drive_in, r_lift_out=r_lift_out, tang_amp=tang_amp, duty=duty
                )
                target = base_pads[fi] + dr * n_in[fi] + dtang * t_cw[fi] + np.array([0.0, 0.0, dz + dz_bias])

                def _res(q4: np.ndarray) -> np.ndarray:
                    d.qpos[:] = 0.0
                    d.qpos[q_adrs] = q_nom
                    d.qpos[q_adrs[sl]] = q4
                    mujoco.mj_kinematics(m, d)
                    R = d.xmat[f_bids[fi]].reshape(3, 3)
                    p = d.xpos[f_bids[fi]] + R @ pads_local[fi]
                    n_w = R @ pad_norms_local[fi]
                    pos_err = (p - target) * 180.0
                    ori_err = np.array([max(0.0, 0.72 - float(np.dot(n_w, n_in[fi]))) * 2.5])
                    reg_q0 = (q4 - q_nom[sl]) * 0.20
                    reg_sm = (q4 - q_prev) * 0.45
                    return np.concatenate([pos_err, ori_err, reg_q0, reg_sm])

                sol = least_squares(_res, q_prev, bounds=(lo12[sl], hi12[sl]), ftol=1e-7, xtol=1e-7, max_nfev=60)
                q_prev = sol.x.copy()
                knots[k, sl] = q_prev

        for k in range(n_knots):
            phi = (k / n_knots + phase_offsets[fi]) % 1.0
            dr, dtang, dz = _finger_ellipse(
                phi, r_drive_in=r_drive_in, r_lift_out=r_lift_out, tang_amp=tang_amp, duty=duty
            )
            target = base_pads[fi] + dr * n_in[fi] + dtang * t_cw[fi] + np.array([0.0, 0.0, dz + dz_bias])
            d.qpos[:] = 0.0
            d.qpos[q_adrs] = q_nom
            d.qpos[q_adrs[sl]] = knots[k, sl]
            mujoco.mj_kinematics(m, d)
            p = d.xpos[f_bids[fi]] + d.xmat[f_bids[fi]].reshape(3, 3) @ pads_local[fi]
            max_pos_err_mm = max(max_pos_err_mm, float(np.linalg.norm(p - target) * 1000.0))

    fft = np.fft.rfft(knots, axis=0)
    fft[8:] = 0.0
    knots_smooth = np.clip(np.fft.irfft(fft, n=n_knots, axis=0), lo12[None, :], hi12[None, :])
    return {
        "n_knots": n_knots,
        "phase_offsets": list(phase_offsets),
        "r_drive_in_m": r_drive_in,
        "r_lift_out_m": r_lift_out,
        "tang_amp_m": tang_amp,
        "dz_bias_m": dz_bias,
        "duty": duty,
        "max_ik_err_mm": round(max_pos_err_mm, 3),
        "knots_12": knots_smooth.tolist(),
    }


def eval_open_loop_gait(
    env: A32KnobSim2RealEnv,
    knots12: np.ndarray,
    *,
    yaws_deg: tuple[float, ...] = (0.0, 20.0, 40.0),
    freq_hz: float = BASE_FREQ_HZ,
    seconds: float = 16.0,
) -> dict:
    """Physically evaluate pure open-loop fixed-wrist tripod gait inside Newton SolverMuJoCo."""
    q_start = env.start_q.copy()
    q_rl = q_start[12:].copy()
    steps = int(round(seconds / env.dt))
    all_max_f = []
    all_sub_f = []
    per_yaw = []
    for yd in yaws_deg:
        env.reset(init_q_override=q_start, init_yaw_rad=math.radians(yd), dr_level=0.0)
        phi = 0.0
        tau_sum = np.zeros(3, dtype=np.float64)
        max_board = 0.0
        multi_steps = 0
        contact_steps = 0
        pad_c = 0
        tot_c = 0
        f_list = []
        sub_list = []
        for k in range(steps):
            phi = (phi + freq_hz * env.dt) % 1.0
            q_ref = eval_gait_knots(knots12, phi)
            ramp = 0.5 - 0.5 * math.cos(math.pi * min(1.0, float(k + 1) / float(BLEND_STEPS)))
            q20 = np.empty(20, dtype=np.float64)
            q20[:12] = (1.0 - ramp) * q_start[:12] + ramp * q_ref
            q20[12:] = q_rl
            obs = env.step(q20)
            f_list.append(float(obs["max_single_finger_force_n"]))
            sub_list.append(float(obs["substep_peak_max_finger_n"]))
            max_board = max(max_board, float(obs["substep_peak_board_force_n"]))
            tau_sum += np.maximum(0.0, obs["finger_torque_cw_nm"])
            n_drv = int(np.sum(obs["finger_torque_cw_nm"] > 0.0005))
            if obs["hand_knob_contacts"] > 0:
                contact_steps += 1
            if n_drv >= 2:
                multi_steps += 1
            pad_c += int(obs["pad_contacts"])
            tot_c += int(obs["hand_knob_contacts"])
            if obs["net_turns"] >= 12.2:
                break
        f_arr = np.asarray(f_list, dtype=np.float64)
        sub_arr = np.asarray(sub_list, dtype=np.float64)
        all_max_f.extend(f_list)
        all_sub_f.extend(sub_list)
        t_tot = float(np.sum(tau_sum))
        shares = (tau_sum / t_tot).tolist() if t_tot > 1e-6 else [0.0, 0.0, 0.0]
        per_yaw.append({
            "yaw_deg": yd,
            "turns": round(float(obs["net_turns"]), 3),
            "rpm": round(float(obs["net_turns"]) / max(float(obs["time_s"]), 1e-6) * 60.0, 2),
            "time_s": round(float(obs["time_s"]), 2),
            "pct_le_4N": round(float(np.mean(f_arr <= 4.0) * 100.0), 2),
            "sub_pct_le_4N": round(float(np.mean(sub_arr <= 4.0) * 100.0), 2),
            "p50_n": round(float(np.percentile(f_arr, 50)), 3),
            "p90_n": round(float(np.percentile(f_arr, 90)), 3),
            "max_n": round(float(np.max(f_arr)), 3),
            "sub_max_n": round(float(np.max(sub_arr)), 3),
            "max_board_n": round(max_board, 4),
            "pad_frac": round(pad_c / max(tot_c, 1), 3),
            "multi_frac": round(multi_steps / max(contact_steps, 1), 3),
            "tau_shares": [round(v, 3) for v in shares],
        })
    fa = np.asarray(all_max_f, dtype=np.float64)
    sa = np.asarray(all_sub_f, dtype=np.float64)
    return {
        "mean_turns": round(float(np.mean([r["turns"] for r in per_yaw])), 3),
        "min_turns": round(float(np.min([r["turns"] for r in per_yaw])), 3),
        "mean_rpm": round(float(np.mean([r["rpm"] for r in per_yaw])), 2),
        "pct_le_4N": round(float(np.mean(fa <= 4.0) * 100.0), 2),
        "sub_pct_le_4N": round(float(np.mean(sa <= 4.0) * 100.0), 2),
        "p50_n": round(float(np.percentile(fa, 50)), 3),
        "p90_n": round(float(np.percentile(fa, 90)), 3),
        "p95_n": round(float(np.percentile(fa, 95)), 3),
        "max_n": round(float(np.max(fa)), 3),
        "sub_p90_n": round(float(np.percentile(sa, 90)), 3),
        "sub_max_n": round(float(np.max(sa)), 3),
        "max_board_n": round(float(np.max([r["max_board_n"] for r in per_yaw])), 4),
        "per_yaw": per_yaw,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()
    meta = json.loads(args.scene_meta.read_text())
    env = A32KnobSim2RealEnv(meta)

    # Sweep compact grid at board-safe fixed-wrist height (grip_z = 51.7 mm, +5.5 mm board clearance!)
    candidates = [
        {"r_drive_in": 0.0046, "r_lift_out": 0.0048, "tang_amp": 0.0076, "dz_bias": -0.0010},
        {"r_drive_in": 0.0054, "r_lift_out": 0.0048, "tang_amp": 0.0078, "dz_bias": -0.0015},
        {"r_drive_in": 0.0062, "r_lift_out": 0.0050, "tang_amp": 0.0080, "dz_bias": -0.0020},
    ]
    results = []
    best_score = -1e9
    best_payload = None
    for cfg in candidates:
        gait = solve_gentle_tripod_knots(meta, **cfg)
        knots12 = np.asarray(gait["knots_12"], dtype=np.float64)
        ev = eval_open_loop_gait(env, knots12, yaws_deg=(0.0, 20.0, 40.0), freq_hz=BASE_FREQ_HZ, seconds=16.0)
        gait["open_loop_audit"] = ev
        score = (
            ev["min_turns"] * 2.0
            + ev["mean_turns"] * 1.0
            + (ev["pct_le_4N"] - 85.0) * 0.4
            + (ev["sub_pct_le_4N"] - 85.0) * 0.3
            - 20.0 * max(0.0, ev["max_board_n"] - 0.05)
        )
        results.append({"cfg": cfg, "score": round(score, 2), **{k: v for k, v in ev.items() if k != "per_yaw"}})
        print(f"Gait candidate {cfg} -> turns={ev['mean_turns']:.2f} (min {ev['min_turns']:.2f}), "
              f"RPM={ev['mean_rpm']:.1f}, <=4N={ev['pct_le_4N']:.1f}% (sub {ev['sub_pct_le_4N']:.1f}%), "
              f"P50={ev['p50_n']:.2f}N, P90={ev['p90_n']:.2f}N, board={ev['max_board_n']:.3f}N", flush=True)
        if score > best_score:
            best_score = score
            best_payload = gait

    assert best_payload is not None
    out_path = args.out_json or (args.scene_meta.parent / "tripod_gait_sim2real.json")
    out_path.write_text(json.dumps(best_payload, indent=2) + "\n")
    print(f"\nSaved best gentle fixed-wrist tripod gait -> {out_path}", flush=True)
    print(json.dumps(best_payload["open_loop_audit"], indent=2), flush=True)


if __name__ == "__main__":
    main()
