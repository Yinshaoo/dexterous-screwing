"""Build and verify side-specific (`left` OR `right`) gentle (<= 4.0 N) CW tripod reference gaits on `A3.2_v1.2`.

Chirality guarantee:
  - Both left and right hands solve IK directly against their own `A3.2_v1.2` URDF with world CW tangent
    `t_cw = [uy, -ux, 0.0]`, producing genuine CW tightening on BOTH hands (NEVER mirrored left->right!).
  - Every knot strictly obeys `SDK 2.0.0` safe rotary limits (`SDK2_SAFE_LOWER_RAD_20..SDK2_SAFE_UPPER_RAD_20`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, load_hand_from_scene_meta, pad_frames
from a32_knob_sim2real.sdk_v2 import A3_HAND_MODEL_V12, SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20
from a32_multi_knob.env_multi_v12 import A32MultiScrewV12Env
from a32_multi_knob.gait_math_v12 import BASE_FREQ_HZ, BLEND_STEPS, eval_gait_knots


def _finger_ellipse(
    u: float,
    *,
    r_drive_in: float,
    r_lift_out: float,
    tang_amp: float,
    duty: float = 0.66,
) -> tuple[float, float, float]:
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


def solve_gentle_tripod_knots_v12(
    scene_meta: dict,
    *,
    n_knots: int = 64,
    phase_offsets: tuple[float, float, float] = (0.0, 1.0 / 3.0, 2.0 / 3.0),
    r_drive_in: float = 0.0048,
    r_lift_out: float = 0.0048,
    tang_amp: float = 0.0076,
    dz_bias: float = -0.0014,
    duty: float = 0.66,
) -> dict:
    hand = load_hand_from_scene_meta(scene_meta)
    if hand.model != A3_HAND_MODEL_V12:
        raise ValueError(f"Expected {A3_HAND_MODEL_V12}, got {hand.model}")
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
        # World CW tangent (looking from +Z downward): (uy, -ux) -> drives CW tightening for BOTH left & right!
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
        "hand_model": hand.model,
        "hand_side": hand.side,
        "screw_direction": "cw_tighten",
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


def eval_open_loop_gait_v12(
    env: A32MultiScrewV12Env,
    knots12: np.ndarray,
    *,
    yaws_deg: tuple[float, ...] = (0.0, 20.0, 40.0),
    freq_hz: float = BASE_FREQ_HZ,
    seconds: float = 10.0,
) -> dict:
    q_start = env.start_q.copy()
    q_rl = q_start[12:].copy()
    steps = int(round(seconds / env.dt))
    all_f: list[float] = []
    per_yaw: list[dict] = []
    for yd in yaws_deg:
        env.reset(init_q_override=q_start, init_yaws_rad=[math.radians(yd)], dr_level=0.0)
        phi = 0.0
        max_board = 0.0
        max_nbr = 0.0
        f_list = []
        for k in range(steps):
            phi = (phi + freq_hz * env.dt) % 1.0
            q_ref = eval_gait_knots(knots12, phi)
            ramp = 0.5 - 0.5 * math.cos(math.pi * min(1.0, float(k + 1) / float(BLEND_STEPS)))
            q20 = np.empty(20, dtype=np.float64)
            q20[:12] = (1.0 - ramp) * q_start[:12] + ramp * q_ref
            q20[12:] = q_rl
            obs = env.step(q20)
            f_list.append(float(obs["max_single_finger_force_n"]))
            max_board = max(max_board, float(obs["substep_peak_board_force_n"]))
            max_nbr = max(max_nbr, float(obs["substep_peak_neighbor_force_n"]))
            if obs["net_turns"] >= 10.0:
                break
        fa = np.asarray(f_list, dtype=np.float64)
        all_f.extend(f_list)
        per_yaw.append({
            "yaw_deg": yd,
            "turns": round(float(obs["net_turns"]), 3),
            "rpm": round(float(obs["net_turns"]) / max(float(obs["time_s"]), 1e-6) * 60.0, 2),
            "pct_le_4N": round(float(np.mean(fa <= 4.0) * 100.0), 2),
            "p90_n": round(float(np.percentile(fa, 90)), 3),
            "max_n": round(float(np.max(fa)), 3),
            "max_board_n": round(max_board, 4),
            "max_neighbor_n": round(max_nbr, 4),
        })
    fa_all = np.asarray(all_f, dtype=np.float64)
    return {
        "mean_turns": round(float(np.mean([r["turns"] for r in per_yaw])), 3),
        "min_turns": round(float(np.min([r["turns"] for r in per_yaw])), 3),
        "mean_rpm": round(float(np.mean([r["rpm"] for r in per_yaw])), 2),
        "pct_le_4N": round(float(np.mean(fa_all <= 4.0) * 100.0), 2),
        "p90_n": round(float(np.percentile(fa_all, 90)), 3),
        "max_n": round(float(np.max(fa_all)), 3),
        "max_board_n": round(float(np.max([r["max_board_n"] for r in per_yaw])), 4),
        "max_neighbor_n": round(float(np.max([r["max_neighbor_n"] for r in per_yaw])), 4),
        "per_yaw": per_yaw,
    }


def build_and_save_gait_v12(scene_meta_path: Path, out_json: Path | None = None) -> dict:
    meta = json.loads(scene_meta_path.read_text())
    env = A32MultiScrewV12Env(meta)
    candidates = [
        {"r_drive_in": 0.0046, "r_lift_out": 0.0048, "tang_amp": 0.0076, "dz_bias": -0.0010},
        {"r_drive_in": 0.0054, "r_lift_out": 0.0048, "tang_amp": 0.0078, "dz_bias": -0.0015},
    ]
    best_score = -1e9
    best_payload = None
    for cfg in candidates:
        gait = solve_gentle_tripod_knots_v12(meta, **cfg)
        ev = eval_open_loop_gait_v12(env, np.asarray(gait["knots_12"], dtype=np.float64))
        score = (
            15.0 * ev["mean_turns"]
            + 0.4 * ev["pct_le_4N"]
            - 20.0 * ev["max_board_n"]
            - 20.0 * ev["max_neighbor_n"]
        )
        gait["open_loop_eval"] = ev
        if score > best_score:
            best_score = score
            best_payload = gait
    assert best_payload is not None
    dest = out_json or (scene_meta_path.parent / "tripod_gait_v12.json")
    dest.write_text(json.dumps(best_payload, indent=2) + "\n")
    return best_payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hand-side", choices=("left", "right"), default="left")
    p.add_argument("--scene-meta", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()
    meta_p = args.scene_meta or (
        DEFAULT_DATA_ROOT / "platform-migration" / "a32-multi-knob-v12" / f"scene_{args.hand_side}" / "train_scene_meta.json"
    )
    payload = build_and_save_gait_v12(meta_p, out_json=args.out_json)
    print(json.dumps({
        "hand_side": payload["hand_side"],
        "max_ik_err_mm": payload["max_ik_err_mm"],
        "open_loop_eval": payload["open_loop_eval"],
    }, indent=2))


if __name__ == "__main__":
    main()
