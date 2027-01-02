#!/usr/bin/env python3
"""V5.5 Phase 2 Full Same-Ruler 2 kHz Harvest Evaluation Suite (Strictly 0-GPU Pure CPU).

Evaluates all 10 policies on the EXACT same V5.3/V5.4b 2 kHz honest physics ruler:
  - 2 Open-Loop Baselines: V5.4b_Mid_OL, V5.4b_Calm_OL
  - 8 V5.5 Pure-NumPy Deterministic RL Checkpoints: A0/A1/A2/A3 x (best_actor.npz, final_actor.npz)

Suite per policy (58 episodes/policy => 580 total episodes, parallelized on 32 CPUs):
  1. Nominal 8s & 30s Zfol at mu_pad=1.6 and mu_pad=1.1 (4 eps)
  2. High-Difficulty 20-Seed Comprehensive DR (dr_level=1.0, 10s, fixed seeds 50000..50019) (20 eps)
  3. Dedicated 10-Scenario Sudden Push / Jam Stress (10s, F_xy in [1.2,2.5]N, F_z in [-1.5,+1.2]N, jam +15..25mNm) (10 eps)
  4. Real Fluted Handle Stress (0.8 & 1.2 mm x 4 phases 0/15/30/45 deg, 8s) (8 eps)
  5. Variable Thread Torque Load (1.2 / 5 / 15 / 30 mNm, 8s) (4 eps)
  6. 12 Mounting Eccentricity & Tilt Cases (xy +/-1.5/2.5 mm, z +/-3.0 mm, tilt +/-1.5 deg, 8s) (12 eps)

Plus:
  - M4 Self-Locking Thread unit test (0 / -1 / -3 / -5 N == 0.000 rad/s)
  - Zero-Privilege-Leakage verification on every NumPy actor NPZ (strictly policy_obs_dim)
  - Per-finger R_pad geometric deviation diagnosis (why & which finger when R_pad < 99%)
  - Full 4-arm training progress curves extracted from progress.jsonl
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np

import argparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a32_ph2_screwdriver.v5p5_residual_rl.actor_numpy import NumpyActorPolicy
from a32_ph2_screwdriver.v5p5_residual_rl.physics_ruler import (
    ACTIVE_F4,
    ALL_SLOTS6,
    CONTROL_DT,
    DELI_DL260002B_SPEC,
    M4_SELF_LOCK_K_NM_PER_N,
    THOR_ACCEL_RAD_S2,
    THOR_BETA,
    THOR_SLEW_RAD_S,
    run_self_lock_unit_test,
    sha256_file,
)
from a32_ph2_screwdriver.v5p5_residual_rl.v5p5_env import V5p5ResidualScrewEnv


def _default_data_root() -> Path:
    return Path(os.environ.get("DEX_DATA_ROOT") or os.environ.get("DATA_ROOT") or ".")

ECC_CASES = [
    ("xy_+1.5_0mm",  (0.0015, 0.0, 0.0),  (0.0, 0.0, 0.0)),
    ("xy_-1.5_0mm",  (-0.0015, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("xy_0_+1.5mm",  (0.0, 0.0015, 0.0),  (0.0, 0.0, 0.0)),
    ("xy_0_-1.5mm",  (0.0, -0.0015, 0.0), (0.0, 0.0, 0.0)),
    ("xy_+2.5_0mm",  (0.0025, 0.0, 0.0),  (0.0, 0.0, 0.0)),
    ("xy_-2.5_0mm",  (-0.0025, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("z_+3.0mm",     (0.0, 0.0, 0.003),   (0.0, 0.0, 0.0)),
    ("z_-3.0mm",     (0.0, 0.0, -0.003),  (0.0, 0.0, 0.0)),
    ("tilt_r+1.5d",  (0.0, 0.0, 0.0),     (1.5, 0.0, 0.0)),
    ("tilt_r-1.5d",  (0.0, 0.0, 0.0),     (-1.5, 0.0, 0.0)),
    ("tilt_p+1.5d",  (0.0, 0.0, 0.0),     (0.0, 1.5, 0.0)),
    ("tilt_p-1.5d",  (0.0, 0.0, 0.0),     (0.0, -1.5, 0.0)),
]

ARM_SPECS = [
    ("A0", "v5p5_a0_mid_dq_dr"),
    ("A1", "v5p5_a1_mid_dq_dphi_dr"),
    ("A2", "v5p5_a2_mid_dq_dphi_fast_dr"),
    ("A3", "v5p5_a3_calm_dq_dphi_dr"),
]




def make_nominal_cfg(
    *,
    mu_pad: float = 1.6,
    nd_mu: float = 1.1,
    groove_depth_mm: float = 0.0,
    init_yaw_rad: float = 0.0,
    tau_base_nm: float = 0.0012,
    mount_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ecc_xy_m: tuple[float, float] = (0.0, 0.0),
    kp_scale: float = 1.0,
    kd_scale: float = 1.0,
    effort_cap_nm: float = 0.32,
    delay_steps: int = 0,
) -> dict[str, Any]:
    return {
        "groove_depth_mm": float(groove_depth_mm),
        "init_yaw_rad": float(init_yaw_rad),
        "tau_base_nm": float(tau_base_nm),
        "tau_ramp_nm_per_rev": 0.0,
        "tau_ripple_frac": 0.0,
        "tau_ripple_phase": 0.0,
        "mount_xyz_m": tuple(float(v) for v in mount_xyz_m),
        "mount_rpy_deg": tuple(float(v) for v in mount_rpy_deg),
        "ecc_xy_m": tuple(float(v) for v in ecc_xy_m),
        "mu_pad": float(mu_pad),
        "nd_mu": float(nd_mu),
        "kp_scale": float(kp_scale),
        "kd_scale": float(kd_scale),
        "effort_cap_nm": float(effort_cap_nm),
        "delay_steps": int(delay_steps),
        "q_bias_rad": np.zeros(20, dtype=np.float64),
        "q_noise_std": 0.0,
        "qd_noise_std": 0.0,
    }


def build_push_jam_scenarios() -> list[tuple[str, dict[str, Any], list[dict[str, float]]]]:
    """10 deterministic Sudden Push / Jam stress scenarios (10 s each, 2-3 events every 2-4 s).
    F_xy in [1.2, 2.5] N, F_z in [-1.5, +1.2] N, jam in [+15, +25] mNm.
    """
    scenarios: list[tuple[str, dict[str, Any], list[dict[str, float]]]] = []

    # Scenario 0: Canonical push_jam from V5.5 training eval (extended to 10s with 3rd event at 7.8s? Keep 2 canonical events + 3rd at 8.0s? Let us keep exact 2 canonical events + 3rd event at 7.9s for full 10s stress)
    cfg0 = {
        "groove_depth_mm": 0.8,
        "init_yaw_rad": math.radians(20.0),
        "tau_base_nm": 0.005,
        "tau_ramp_nm_per_rev": 0.0008,
        "tau_ripple_frac": 0.08,
        "tau_ripple_phase": 0.0,
        "mount_xyz_m": (0.0008, 0.0005, -0.0008),
        "mount_rpy_deg": (0.5, 0.0, 0.0),
        "ecc_xy_m": (0.0003, 0.0),
        "mu_pad": 1.40,
        "nd_mu": 0.95,
        "kp_scale": 0.95,
        "kd_scale": 1.00,
        "effort_cap_nm": 0.30,
        "delay_steps": 0,
        "q_bias_rad": np.zeros(20, dtype=np.float64),
        "q_noise_std": 0.0,
        "qd_noise_std": 0.0,
    }
    ev0 = [
        {"t_start": 2.20, "t_end_xy": 2.38, "t_end_z": 2.34, "t_end_jam": 2.55,
         "fx": 2.0 * math.cos(math.radians(35.0)), "fy": 2.0 * math.sin(math.radians(35.0)), "fz": 1.0, "jam_nm": 0.018},
        {"t_start": 5.20, "t_end_xy": 5.40, "t_end_z": 5.35, "t_end_jam": 5.60,
         "fx": 2.2 * math.cos(math.radians(220.0)), "fy": 2.2 * math.sin(math.radians(220.0)), "fz": -1.2, "jam_nm": 0.022},
    ]
    scenarios.append(("pj_00_canonical", cfg0, ev0))

    # Scenarios 1..9: 9 varied random push/jam scenarios across directions, grooves, loads & 2-3 events
    for idx in range(1, 10):
        rng = np.random.default_rng(60000 + idx)
        cfg = {
            "groove_depth_mm": float(rng.choice([0.0, 0.8, 1.0, 1.2])),
            "init_yaw_rad": float(rng.uniform(0.0, math.pi / 3.0)),
            "tau_base_nm": float(rng.choice([0.0012, 0.005, 0.010, 0.015])),
            "tau_ramp_nm_per_rev": float(rng.uniform(0.0, 0.0015)),
            "tau_ripple_frac": float(rng.uniform(0.0, 0.12)),
            "tau_ripple_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "mount_xyz_m": (float(rng.uniform(-0.0012, 0.0012)), float(rng.uniform(-0.0012, 0.0012)), float(rng.uniform(-0.0015, 0.0015))),
            "mount_rpy_deg": (float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)), 0.0),
            "ecc_xy_m": (float(rng.uniform(-0.0005, 0.0005)), float(rng.uniform(-0.0005, 0.0005))),
            "mu_pad": float(rng.uniform(1.15, 1.65)),
            "nd_mu": float(rng.uniform(0.85, 1.00)),
            "kp_scale": float(rng.uniform(0.85, 1.10)),
            "kd_scale": float(rng.uniform(0.90, 1.10)),
            "effort_cap_nm": float(rng.uniform(0.28, 0.34)),
            "delay_steps": int(rng.choice([0, 1])),
            "q_bias_rad": np.zeros(20, dtype=np.float64),
            "q_noise_std": 0.0,
            "qd_noise_std": 0.0,
        }
        events = []
        t_cur = float(rng.uniform(1.8, 2.4))
        for _ev_i in range(3):
            if t_cur > 7.8:
                break
            fxy_mag = float(rng.uniform(1.2, 2.5))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dur_xy = float(rng.uniform(0.12, 0.22))
            fz_val = float(rng.uniform(-1.5, 1.2))
            dur_z = float(rng.uniform(0.10, 0.18))
            jam_nm = float(rng.uniform(0.015, 0.025))
            dur_jam = float(rng.uniform(0.25, 0.45))
            events.append({
                "t_start": round(t_cur, 3),
                "t_end_xy": round(t_cur + dur_xy, 3),
                "t_end_z": round(t_cur + dur_z, 3),
                "t_end_jam": round(t_cur + dur_jam, 3),
                "fx": round(fxy_mag * math.cos(ang), 4),
                "fy": round(fxy_mag * math.sin(ang), 4),
                "fz": round(fz_val, 4),
                "jam_nm": round(jam_nm, 5),
            })
            t_cur += float(rng.uniform(2.3, 3.2))
        scenarios.append((f"pj_{idx:02d}", cfg, events))
    return scenarios


def build_dr20_scenarios(mid_meta: Path) -> list[tuple[str, int, dict[str, Any], list[dict[str, float]]]]:
    """Pre-sample 20 fixed comprehensive DR scenarios (dr_level=1.0, 10s) identical for every policy."""
    tmp_env = V5p5ResidualScrewEnv(mid_meta, enable_phase_rate=False, episode_seconds=10.0, dr_level=1.0, eval_mode="train_dr", seed=50000)
    out = []
    for i in range(20):
        sd = 50000 + i
        tmp_env.rng = np.random.default_rng(sd)
        cfg, events = tmp_env._sample_dr_and_perturbations()
        # Ensure JSON-serializable copy of cfg
        cfg_copy = dict(cfg)
        cfg_copy["q_bias_rad"] = np.asarray(cfg["q_bias_rad"], dtype=np.float64).copy()
        out.append((f"dr_{i:02d}_s{sd}", sd, cfg_copy, events))
    return out


# Process-local env & actor caches so each worker compiles MuJoCo XML at most twice (Mid & Calm)
_ENV_CACHE: dict[tuple[str, bool, float, float, float, float, float], V5p5ResidualScrewEnv] = {}
_ACTOR_CACHE: dict[str, NumpyActorPolicy] = {}


def _get_env(
    scene_meta: str,
    enable_phase_rate: bool,
    phase_rate_min: float,
    phase_rate_max: float,
    residual_max_rad: float,
    residual_alpha: float,
    episode_seconds: float,
    ref_npz: str | None = None,
) -> V5p5ResidualScrewEnv:
    key = (
        scene_meta,
        ref_npz,
        enable_phase_rate,
        phase_rate_min,
        phase_rate_max,
        residual_max_rad,
        residual_alpha,
        episode_seconds,
    )
    env = _ENV_CACHE.get(key)
    if env is None:
        env = V5p5ResidualScrewEnv(
            scene_meta,
            ref_npz_path=ref_npz,
            enable_phase_rate=enable_phase_rate,
            phase_rate_min=phase_rate_min,
            phase_rate_max=phase_rate_max,
            residual_max_rad=residual_max_rad,
            residual_alpha=residual_alpha,
            episode_seconds=episode_seconds,
            dr_level=0.0,
            eval_mode="nom",
            seed=1,
        )
        _ENV_CACHE[key] = env
    return env


def _get_actor(actor_npz: str | None) -> NumpyActorPolicy | None:
    if not actor_npz:
        return None
    pol = _ACTOR_CACHE.get(actor_npz)
    if pol is None:
        pol = NumpyActorPolicy(Path(actor_npz))
        _ACTOR_CACHE[actor_npz] = pol
    return pol


def run_single_2khz_audit(job: dict[str, Any]) -> dict[str, Any]:
    """Run ONE episode with full V5.3/V5.4b 2 kHz substep audit + exact R_pad/clearance/push diagnostics."""
    env = _get_env(
        job["scene_meta"],
        bool(job["enable_phase_rate"]),
        float(job["phase_rate_min"]),
        float(job["phase_rate_max"]),
        float(job["residual_max_rad"]),
        float(job["residual_alpha"]),
        float(job["seconds"]),
        ref_npz=job.get("ref_npz"),
    )
    actor = _get_actor(job.get("actor_npz"))
    cfg = dict(job["cfg"])
    cfg["q_bias_rad"] = np.asarray(cfg["q_bias_rad"], dtype=np.float64)
    events = list(job["events"])
    seconds = float(job["seconds"])
    seed = int(job.get("seed", 202700))

    # Reset environment deterministically with the EXACT given cfg & events
    env.rng = np.random.default_rng(seed)
    env._reset_internal_state()
    env.dr_cfg = cfg
    env.perturb_events = events

    env.sim.reset(geom_spec=DELI_DL260002B_SPEC)
    env.sim.apply_tool_geometry_and_physics(
        DELI_DL260002B_SPEC,
        thread_friction_nm=float(cfg["tau_base_nm"]),
        pd_kp_scale=float(cfg["kp_scale"]),
        pd_kd_scale=float(cfg["kd_scale"]),
        effort_scale=float(cfg["effort_cap_nm"]) / 0.32,
        init_yaw_rad=float(cfg["init_yaw_rad"]),
        mount_offset_xyz_m=cfg["mount_xyz_m"],
        mount_rpy_deg=cfg["mount_rpy_deg"],
    )
    env._apply_flute_and_eccentricity_inplace(float(cfg["groove_depth_mm"]), cfg["ecc_xy_m"])

    # Strict decoupling: priority=0 everywhere, nd_mu set on all finger & palm geoms
    m, d = env.m, env.d
    m.geom_priority[:] = 0
    nd_mu = float(cfg["nd_mu"])
    for fi in range(5):
        for g in env.sim.finger_geoms[fi]:
            m.geom_friction[int(g), 0] = nd_mu
    for g in env.palm_col_geoms:
        m.geom_friction[int(g), 0] = nd_mu

    env.sim.set_z_descent_active(True)
    env.sim.set_thor_command_filter(enabled=True, beta=THOR_BETA, slew_rad_s=THOR_SLEW_RAD_S, accel_rad_s2=THOR_ACCEL_RAD_S2)

    # Exact smooth seating (zero residual)
    env.q_pinky_init = env.sim.command[16:20].copy()
    seat_blend = env.ref.make_seat_blend(env.sim.command, ramp_steps=12, power=1.0)
    for k_seat in range(len(seat_blend)):
        env._apply_thor_filter_and_zfol(seat_blend[k_seat], k_seat)
        env._run_40_substeps(is_seat=True)
        env.ctrl_step += 1

    # Initialize active state
    env.phi = 0.0
    env.phase_rate = 1.0
    env.q_ref_cur = env.ref.query_cycle_continuous(0.0)
    q_m0, qd_m0 = env._noisy_proprio()
    env.q_hist.clear()
    for _ in range(3):
        env.q_hist.append(q_m0.copy())
    # Mirrors `v5p5_env.py`: `delay_steps + 1` zeros with append-then-popleft imposes 1-tick (20 ms)
    # queued-action delay at delay_steps=0; verify alignment with `deploy_real_screwdriver.py` before deployment.
    env.act_queue.clear()
    for _ in range(int(cfg["delay_steps"]) + 1):
        env.act_queue.append(np.zeros(env.act_dim, dtype=np.float64))

    pbid = env.pbid
    tbid = env.tbid
    scbid = env.scbid
    dof_st = env.dof_st
    q_st = env.q_st
    q_sz = env.q_sz
    lead = env.lead
    screw_w = env.screw_weight_n
    k_lock = M4_SELF_LOCK_K_NM_PER_N
    n_sub = env.n_sub
    sim_dt = env.sim_dt
    dist_map = env.dist_geom_to_fi
    nd_map = env.nd_geom_to_slot
    slot_map = env.geom_to_slot
    all_hand = env.all_hand_geoms
    rubber_set = env.rubber_handle_geoms
    pad_clf = env.pad_clf
    f_body_ids = env.sim.finger_body_ids
    cf6 = env._cf6

    mu_pad = float(cfg["mu_pad"])
    tau_base = float(cfg["tau_base_nm"])
    tau_ramp = float(cfg["tau_ramp_nm_per_rev"])
    tau_ripple = float(cfg["tau_ripple_frac"])
    tau_rphase = float(cfg["tau_ripple_phase"])
    use_region_mu = abs(mu_pad - nd_mu) > 1e-4

    palm_z0 = float(d.xpos[pbid][2])
    screw_z0 = float(d.qpos[q_sz])
    origin_theta = float(d.qpos[q_st])
    prev_theta_sub = origin_theta

    n_ctrl_active = int(round(seconds / CONTROL_DT))
    max_subs = n_ctrl_active * n_sub + 40

    # 2 kHz full arrays
    fxy_arr = np.empty(max_subs, dtype=np.float64)
    fz_up_arr = np.empty(max_subs, dtype=np.float64)
    tilt_arr = np.empty(max_subs, dtype=np.float64)
    lift_arr = np.empty(max_subs, dtype=np.float64)
    drift_arr = np.empty(max_subs, dtype=np.float64)
    slot_f_arr = np.empty((max_subs, 6), dtype=np.float64)

    active_subs = 0
    active_ctrl = 0
    fwd_rad = 0.0
    backspin_rad = 0.0
    nd_max = 0.0
    nd_max_by_slot = np.zeros(6, dtype=np.float64)
    dist_fn_tot = 0.0
    dist_fn_pad = 0.0
    dist_fn_by_f = np.zeros(4, dtype=np.float64)
    dist_fn_pad_by_f = np.zeros(4, dtype=np.float64)
    nonpad_loc_sum = np.zeros((4, 3), dtype=np.float64)
    nonpad_fn_sum = np.zeros(4, dtype=np.float64)
    nonpad_dorsal_fn = np.zeros(4, dtype=np.float64)
    nonpad_bdot_fail_fn = np.zeros(4, dtype=np.float64)
    nonpad_y_fail_fn = np.zeros(4, dtype=np.float64)
    nonpad_bdot_sum = np.zeros(4, dtype=np.float64)
    nonpad_yfrac_sum = np.zeros(4, dtype=np.float64)

    self_clear_min_mm = 999.0
    self_clear_min_pair = ""
    dip_min = [999.0] * 4
    dip_max = [-999.0] * 4
    min_j16_deg = 999.0
    slew_clips = 0
    accel_clips = 0
    track_err_sq_sum = 0.0
    track_err_n = 0
    max_track_err_rad = 0.0
    phase_rate_sum = 0.0
    res_q_abs_max = 0.0
    res_q_rms_sum = 0.0

    drop_strict = False
    drop_2mm = False
    drop_legacy = False
    drop_reason = ""

    # 3 windows for 30s (or general 3-part) stability check
    w_edges = [0, n_ctrl_active // 3, (2 * n_ctrl_active) // 3, n_ctrl_active]
    w_acc = [
        {"theta0": None, "theta1": origin_theta, "t0": None, "t1": 0.0, "max_tilt": 0.0,
         "f4_sum": np.zeros(4), "subs": 0, "palm_z0": None, "palm_z1": palm_z0, "screw_z0": None, "screw_z1": screw_z0}
        for _ in range(3)
    ]

    # Sudden Push / Jam detailed tracking
    push_max_tilt = 0.0
    push_max_lift = 0.0
    push_recoveries: list[float] = []
    push_unrecovered = 0
    last_push_end_t = -1.0
    recovering = False
    stable_cnt = 0
    # Steady post-push RPM intervals: substeps strictly >0.5s after a push ended and before next push starts
    in_post_push_steady_s = 0.0
    post_push_dth = 0.0
    seen_any_push = False
    theta_at_ctrl = np.zeros(n_ctrl_active + 1, dtype=np.float64)
    theta_at_ctrl[0] = origin_theta

    # Pre-cache geom names for self-clearance diagnosis
    def _gname(gid: int) -> str:
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"g{gid}"

    for k in range(n_ctrl_active):
        q_m, qd_m = env._noisy_proprio()
        env.q_hist.append(q_m.copy())
        actor_obs = env.build_actor_obs(q_m, qd_m, env.q_hist[0])

        if actor is not None:
            act_in = actor.act(actor_obs).astype(np.float64)
        else:
            act_in = np.zeros(env.act_dim, dtype=np.float64)

        # 1-tick queued-action FIFO (20 ms at delay_steps=0; see v5p5_env.py vs deploy_real_screwdriver.py).
        env.act_queue.append(act_in.copy())
        act_exec = env.act_queue.popleft()

        dq_act = act_exec[:20].copy()
        dq_act[16:20] *= env.pinky_residual_scale
        env.res_q = env.residual_alpha * env.res_q + env.residual_gain * dq_act
        env.res_q = np.clip(env.res_q, -env.residual_max_rad, env.residual_max_rad)
        if env.pinky_residual_scale == 0.0:
            env.res_q[16:20] = 0.0

        res_q_abs_max = max(res_q_abs_max, float(np.max(np.abs(env.res_q[:16]))))
        res_q_rms_sum += float(np.mean(env.res_q[:16] ** 2))

        q_ref = env.ref.query_cycle_continuous(env.phi)
        env.q_ref_cur = q_ref

        if env.enable_phase_rate:
            u_phi = float(act_exec[20])
            if u_phi >= 0.0:
                target_rate = 1.0 + u_phi * (env.phase_rate_max - 1.0)
            else:
                target_rate = 1.0 + u_phi * (1.0 - env.phase_rate_min)
            env.phase_rate = (1.0 - env.phase_rate_ema) * env.phase_rate + env.phase_rate_ema * target_rate
            env.phase_rate = float(np.clip(env.phase_rate, env.phase_rate_min, env.phase_rate_max))
        else:
            env.phase_rate = 1.0

        q_cmd_raw = q_ref + env.res_q
        s_clip, a_clip, err_max = env._apply_thor_filter_and_zfol(q_cmd_raw, env.ctrl_step)
        slew_clips += int(s_clip)
        accel_clips += int(a_clip)
        err_vec = env.sim.command[:16] - env.q_cmd_pre_filt[:16]
        track_err_sq_sum += float(np.dot(err_vec, err_vec))
        track_err_n += 16
        if err_max > max_track_err_rad:
            max_track_err_rad = err_max

        # Window index
        w_idx = 0 if k < w_edges[1] else (1 if k < w_edges[2] else 2)
        wa = w_acc[w_idx]
        if wa["theta0"] is None:
            wa["theta0"] = float(d.qpos[q_st])
            wa["t0"] = float(k) * CONTROL_DT
            wa["palm_z0"] = float(d.xpos[pbid][2])
            wa["screw_z0"] = float(d.qpos[q_sz])

        # 40 x 2 kHz substeps with full V5.3/V5.4b instrumentation
        d.ctrl[:] = env.sim.command[env.sim._act_to_hand_idx]
        z_force_accum = 0.0
        t_active_base = float(k) * CONTROL_DT
        step_push_active = False
        step_tilt_max = 0.0
        step_lift_max = 0.0
        step_f_max = 0.0

        for s_idx in range(n_sub):
            d.xfrc_applied[:] = 0.0
            d.qfrc_applied[:] = 0.0
            t_sub = t_active_base + s_idx * sim_dt

            pjam = 0.0
            if events:
                pfx, pfy, pfz, pjam, pact = env._active_perturbation_at(t_sub)
                if pact > 0.5:
                    d.xfrc_applied[tbid, 0] = pfx
                    d.xfrc_applied[tbid, 1] = pfy
                    d.xfrc_applied[tbid, 2] = pfz
                    step_push_active = True

            theta_now = float(d.qpos[q_st])
            turns_now = max(0.0, (theta_now - origin_theta) / (2.0 * math.pi))
            tau_var = tau_base + tau_ramp * turns_now
            if tau_ripple > 1e-9:
                tau_var *= max(0.5, 1.0 + tau_ripple * math.sin(6.0 * theta_now + tau_rphase))
            tau_eff = tau_var + pjam
            f_down_eff = screw_w + env.f_bit_down_prev
            d.qfrc_applied[dof_st] = -f_down_eff * lead
            m.dof_frictionloss[dof_st] = tau_eff + k_lock * f_down_eff

            if use_region_mu:
                mujoco.mj_step1(m, d)
                patched = False
                for ci in range(int(d.ncon)):
                    g1, g2 = int(d.contact.geom[ci, 0]), int(d.contact.geom[ci, 1])
                    fi_d = -1
                    other_g = -1
                    if g1 in dist_map and dist_map[g1] < 4:
                        fi_d = dist_map[g1]; other_g = g2
                    elif g2 in dist_map and dist_map[g2] < 4:
                        fi_d = dist_map[g2]; other_g = g1
                    if fi_d >= 0 and other_g in rubber_set:
                        bid_f = int(f_body_ids[fi_d])
                        R_f = d.xmat[bid_f].reshape(3, 3)
                        pf_loc = R_f.T @ (d.contact.pos[ci] - d.xpos[bid_f])
                        if pf_loc[0] <= pad_clf.x_thresh[fi_d]:
                            ok_pad, _, _ = pad_clf.is_soft_pad(fi_d, pf_loc)
                            if ok_pad:
                                d.contact.friction[ci, 0] = mu_pad
                                d.contact.friction[ci, 1] = mu_pad
                                patched = True
                if patched:
                    mujoco.mj_makeConstraint(m, d)
                    mujoco.mj_projectConstraint(m, d)
                mujoco.mj_step2(m, d)
            else:
                mujoco.mj_step(m, d)

            env.sim._update_tool_spin()

            f_bit_down_cur = 0.0
            fz_hand_on_tool = 0.0
            fxy_x = 0.0
            fxy_y = 0.0
            slot_fn = np.zeros(6, dtype=np.float64)

            for ci in range(int(d.ncon)):
                g1, g2 = int(d.contact.geom[ci, 0]), int(d.contact.geom[ci, 1])
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])

                # 2 kHz self-collision penetration check
                if g1 in all_hand and g2 in all_hand:
                    if slot_map[g1] != slot_map[g2]:
                        cd_mm = float(d.contact.dist[ci]) * 1000.0
                        if cd_mm < self_clear_min_mm:
                            self_clear_min_mm = cd_mm
                            self_clear_min_pair = f"{_gname(g1)} <-> {_gname(g2)}"

                # Bit-slot downward axial load on screw
                if (b1 == scbid and b2 == tbid) or (b2 == scbid and b1 == tbid):
                    mujoco.mj_contactForce(m, d, ci, cf6)
                    R_c = d.contact.frame[ci].reshape(3, 3)
                    f_w_1on2 = R_c.T @ cf6[:3]
                    f_on_screw_z = float(f_w_1on2[2] if b2 == scbid else -f_w_1on2[2])
                    if f_on_screw_z < 0.0:
                        f_bit_down_cur += -f_on_screw_z
                    continue

                if b1 != tbid and b2 != tbid:
                    continue
                other_g = g2 if b1 == tbid else g1
                if other_g not in slot_map:
                    continue
                slot = slot_map[other_g]
                mujoco.mj_contactForce(m, d, ci, cf6)
                fn_c = float(max(0.0, cf6[0]))
                R_c = d.contact.frame[ci].reshape(3, 3)
                f_w_1on2 = R_c.T @ cf6[:3]
                if b2 == tbid:
                    f_on_tool_x, f_on_tool_y, f_on_tool_z = float(f_w_1on2[0]), float(f_w_1on2[1]), float(f_w_1on2[2])
                else:
                    f_on_tool_x, f_on_tool_y, f_on_tool_z = float(-f_w_1on2[0]), float(-f_w_1on2[1]), float(-f_w_1on2[2])
                fz_hand_on_tool += f_on_tool_z
                fxy_x += f_on_tool_x
                fxy_y += f_on_tool_y
                slot_fn[slot] += fn_c

                if other_g in nd_map or slot >= 4:
                    if fn_c > nd_max:
                        nd_max = fn_c
                    if fn_c > nd_max_by_slot[slot]:
                        nd_max_by_slot[slot] = fn_c

                if other_g in dist_map and slot < 4 and fn_c > 0.05:
                    bid_f = int(f_body_ids[slot])
                    R_f = d.xmat[bid_f].reshape(3, 3)
                    pf_loc = R_f.T @ (d.contact.pos[ci] - d.xpos[bid_f])
                    n_1to2_w = R_c[0]
                    n_finger_out_w = n_1to2_w if b2 == tbid else -n_1to2_w
                    n_finger_out_loc = R_f.T @ n_finger_out_w
                    ok_pad, y_frac, bdot_loc = pad_clf.is_soft_pad(slot, pf_loc, n_finger_out_loc)
                    dist_fn_tot += fn_c
                    dist_fn_by_f[slot] += fn_c
                    if ok_pad:
                        dist_fn_pad += fn_c
                        dist_fn_pad_by_f[slot] += fn_c
                    else:
                        nonpad_loc_sum[slot] += pf_loc * fn_c
                        nonpad_fn_sum[slot] += fn_c
                        nonpad_bdot_sum[slot] += bdot_loc * fn_c
                        nonpad_yfrac_sum[slot] += y_frac * fn_c
                        if pf_loc[0] > pad_clf.x_thresh[slot]:
                            nonpad_dorsal_fn[slot] += fn_c
                        if bdot_loc < 0.40:
                            nonpad_bdot_fail_fn[slot] += fn_c
                        if not (0.10 <= y_frac <= 0.88):
                            nonpad_y_fail_fn[slot] += fn_c

            env.f_bit_down_prev = f_bit_down_cur
            z_force_accum += -fz_hand_on_tool

            theta_cur = float(d.qpos[q_st])
            dth = theta_cur - prev_theta_sub
            prev_theta_sub = theta_cur
            if dth < 0.0:
                backspin_rad += -dth
            else:
                fwd_rad += dth

            fxy_n = math.hypot(fxy_x, fxy_y)
            fz_up = max(0.0, fz_hand_on_tool)
            t_axis = d.xmat[tbid].reshape(3, 3)[:, 2]
            tilt_deg = math.degrees(math.acos(float(np.clip(t_axis[2], -1.0, 1.0))))
            tip_err = env.sim.tip_slot_error_m()
            lift_mm = float(max(0.0, tip_err[2] * 1000.0))
            drift_mm = float(math.hypot(tip_err[0], tip_err[1]) * 1000.0)

            fxy_arr[active_subs] = fxy_n
            fz_up_arr[active_subs] = fz_up
            tilt_arr[active_subs] = tilt_deg
            lift_arr[active_subs] = lift_mm
            drift_arr[active_subs] = drift_mm
            slot_f_arr[active_subs] = slot_fn
            active_subs += 1

            if tilt_deg > step_tilt_max:
                step_tilt_max = tilt_deg
            if lift_mm > step_lift_max:
                step_lift_max = lift_mm
            mf = float(np.max(slot_fn))
            if mf > step_f_max:
                step_f_max = mf

            # Window stats
            wa["subs"] += 1
            wa["f4_sum"] += slot_fn[:4]
            if tilt_deg > wa["max_tilt"]:
                wa["max_tilt"] = tilt_deg
            wa["theta1"] = theta_cur
            wa["t1"] = t_sub + sim_dt
            wa["palm_z1"] = float(d.xpos[pbid][2])
            wa["screw_z1"] = float(d.qpos[q_sz])

            # 250 Hz exact positive geometric clearance audit (every 8 substeps = 4 ms, matching V5.3/V5.4b!)
            if (s_idx % 8) == 0:
                for ga, gb in env.self_pairs:
                    sd_mm = float(mujoco.mj_geomDistance(m, d, ga, gb, 0.012, None)) * 1000.0
                    if sd_mm < self_clear_min_mm:
                        self_clear_min_mm = sd_mm
                        self_clear_min_pair = f"{_gname(ga)} <-> {_gname(gb)}"

            # Drop criteria at 2 kHz (exact V5.3/V5.4b!)
            if lift_mm > 1.5 or tilt_deg > 10.0 or drift_mm > 4.5:
                if not drop_strict:
                    drop_strict = True
                    drop_reason = f"strict@t={t_sub:.2f}s(lift={lift_mm:.2f}mm,tilt={tilt_deg:.2f}d,drift={drift_mm:.2f}mm)"
            if lift_mm > 2.0 or tilt_deg > 10.0 or drift_mm > 4.5:
                drop_2mm = True
            if lift_mm > 4.0 or tilt_deg > 18.0 or drift_mm > 6.0:
                drop_legacy = True
                if not drop_reason:
                    drop_reason = f"legacy@t={t_sub:.2f}s(lift={lift_mm:.2f}mm,tilt={tilt_deg:.2f}d,drift={drift_mm:.2f}mm)"

        env.sim._z_axial_force_n = z_force_accum / max(1, n_sub)
        env.sim.time += CONTROL_DT
        env.ctrl_step += 1
        env.active_step += 1
        active_ctrl += 1
        phase_rate_sum += env.phase_rate
        env.phi = (env.phi + env.phase_rate / float(env.ref.n_cyc)) % 1.0
        env.prev_prev_act = env.prev_act.copy()
        env.prev_act = act_in.copy()
        theta_at_ctrl[active_ctrl] = float(d.qpos[q_st])

        # Joint angles audit
        q_now_deg = np.rad2deg(d.qpos[env.sim.native_hand_q])
        min_j16_deg = min(min_j16_deg, float(q_now_deg[16]))
        for fi, j_idx in enumerate((3, 7, 11, 15)):
            ang = float(q_now_deg[j_idx])
            if ang < dip_min[fi]: dip_min[fi] = ang
            if ang > dip_max[fi]: dip_max[fi] = ang

        # Push recovery & post-push steady RPM tracking
        t_act = float(active_ctrl) * CONTROL_DT
        if step_push_active:
            seen_any_push = True
            last_push_end_t = t_act
            recovering = True
            stable_cnt = 0
            push_max_tilt = max(push_max_tilt, step_tilt_max)
            push_max_lift = max(push_max_lift, step_lift_max)
        elif recovering:
            push_max_tilt = max(push_max_tilt, step_tilt_max)
            push_max_lift = max(push_max_lift, step_lift_max)
            if step_tilt_max < 3.0 and step_lift_max < 0.35:
                stable_cnt += 1
                if stable_cnt >= 5:
                    rec_s = max(0.0, t_act - last_push_end_t - 4 * CONTROL_DT)
                    push_recoveries.append(rec_s)
                    recovering = False
            else:
                stable_cnt = 0
        elif seen_any_push and (t_act - last_push_end_t) >= 0.50:
            in_post_push_steady_s += CONTROL_DT
            post_push_dth += float(theta_at_ctrl[active_ctrl] - theta_at_ctrl[active_ctrl - 1])

        if step_f_max > 22.0 or (not np.isfinite(d.qpos).all()) or (not np.isfinite(d.qvel).all()):
            drop_strict = True
            drop_2mm = True
            drop_legacy = True
            if not drop_reason:
                drop_reason = f"force_or_nan@t={t_act:.2f}s(f={step_f_max:.1f}N)"
        if drop_legacy:
            break

    if recovering:
        push_unrecovered += 1
        push_recoveries.append(max(0.0, float(active_ctrl) * CONTROL_DT - last_push_end_t))

    # Aggregate 2 kHz metrics
    fxy_v = fxy_arr[:active_subs]
    fzu_v = fz_up_arr[:active_subs]
    tlt_v = tilt_arr[:active_subs]
    lft_v = lift_arr[:active_subs]
    drf_v = drift_arr[:active_subs]
    sf_v = slot_f_arr[:active_subs]

    act_s = max(sim_dt, active_subs * sim_dt)
    net_rad = float(prev_theta_sub - origin_theta)
    net_turns = net_rad / (2.0 * math.pi)
    eff_rpm = (net_turns / act_s) * 60.0
    mean_pr = phase_rate_sum / max(1, active_ctrl)
    n_cyc = max(1e-6, act_s * float(env.ref.cadence_hz) * mean_pr)
    deg_per_cyc = math.degrees(net_rad) / n_cyc
    bk_total_deg = math.degrees(backspin_rad)
    bk_per_cyc_deg = bk_total_deg / n_cyc

    palm_z_desc_mm = float((palm_z0 - float(d.xpos[pbid][2])) * 1000.0)
    screw_z_adv_mm = float(max(0.0, (screw_z0 - float(d.qpos[q_sz])) * 1000.0))
    over_z_mm = palm_z_desc_mm - screw_z_adv_mm

    per_finger_forces: dict[str, Any] = {}
    act4_means = []
    for si, sname in enumerate(ALL_SLOTS6):
        arr = sf_v[:, si] if active_subs > 0 else np.zeros(1)
        mask = arr > 0.05
        duty = float(100.0 * np.mean(mask))
        m_act = float(np.mean(arr[mask])) if np.any(mask) else 0.0
        p95_act = float(np.percentile(arr[mask], 95)) if np.any(mask) else 0.0
        m_all = float(np.mean(arr))
        p95_all = float(np.percentile(arr, 95))
        pk = float(np.max(arr))
        per_finger_forces[sname] = {
            "mean_active_n": round(m_act, 3),
            "mean_all_n": round(m_all, 3),
            "p95_active_n": round(p95_act, 3),
            "p95_all_n": round(p95_all, 3),
            "peak_n": round(pk, 3),
            "duty_pct": round(duty, 1),
        }
        if si < 4 and np.any(mask):
            act4_means.append(m_act)

    f4_mean = float(np.mean(act4_means)) if act4_means else 0.0
    f4_peak = float(max(per_finger_forces[f]["peak_n"] for f in ACTIVE_F4))
    rpm_per_n = eff_rpm / max(0.15, f4_mean) if f4_mean > 0 else 0.0

    r_pad = round(100.0 * dist_fn_pad / dist_fn_tot, 2) if dist_fn_tot > 1e-6 else 100.0
    r_pad_by_f = {
        ACTIVE_F4[i]: (round(100.0 * dist_fn_pad_by_f[i] / dist_fn_by_f[i], 2) if dist_fn_by_f[i] > 1e-6 else 100.0)
        for i in range(4)
    }
    r_pad_diag: dict[str, Any] = {}
    for i, fn in enumerate(ACTIVE_F4):
        if nonpad_fn_sum[i] > 1e-6:
            mean_loc_mm = (nonpad_loc_sum[i] / nonpad_fn_sum[i]) * 1000.0
            dorsal_pct = 100.0 * nonpad_dorsal_fn[i] / nonpad_fn_sum[i]
            r_pad_diag[fn] = {
                "off_pad_share_of_finger_pct": round(100.0 - r_pad_by_f[fn], 2),
                "off_pad_share_of_total_pct": round(100.0 * nonpad_fn_sum[i] / max(1e-6, dist_fn_tot), 2),
                "mean_local_xyz_mm": [round(float(v), 2) for v in mean_loc_mm],
                "x_thresh_mm": round(float(pad_clf.x_thresh[i] * 1000.0), 2),
                "mean_bdot": round(float(nonpad_bdot_sum[i] / nonpad_fn_sum[i]), 3),
                "mean_y_frac": round(float(nonpad_yfrac_sum[i] / nonpad_fn_sum[i]), 3),
                "dorsal_x_fail_pct": round(float(dorsal_pct), 1),
                "bdot_lt0p4_fail_pct": round(float(100.0 * nonpad_bdot_fail_fn[i] / nonpad_fn_sum[i]), 1),
                "y_edge_fail_pct": round(float(100.0 * nonpad_y_fail_fn[i] / nonpad_fn_sum[i]), 1),
            }

    windows_out = []
    for wi, wa in enumerate(w_acc):
        if wa["subs"] > 0 and wa["t0"] is not None:
            dt_w = max(sim_dt, wa["t1"] - wa["t0"])
            w_turns = (wa["theta1"] - wa["theta0"]) / (2.0 * math.pi)
            w_rpm = (w_turns / dt_w) * 60.0
            windows_out.append({
                "win": wi,
                "t_range_s": [round(wa["t0"], 2), round(wa["t1"], 2)],
                "rpm": round(w_rpm, 3),
                "max_tilt_deg": round(wa["max_tilt"], 2),
                "palm_z_desc_mm": round((wa["palm_z0"] - wa["palm_z1"]) * 1000.0, 3),
                "screw_z_adv_mm": round(max(0.0, (wa["screw_z0"] - wa["screw_z1"]) * 1000.0), 3),
            })

    post_push_rpm = (
        ((post_push_dth / (2.0 * math.pi)) / in_post_push_steady_s) * 60.0
        if in_post_push_steady_s >= 0.4
        else None
    )

    return {
        "policy": job["policy"],
        "category": job["category"],
        "label": job["label"],
        "active_s": round(act_s, 3),
        "effective_rpm": round(eff_rpm, 3),
        "net_turns": round(net_turns, 4),
        "per_cycle_twist_deg": round(deg_per_cyc, 2),
        "backspin_deg_per_cyc": round(bk_per_cyc_deg, 3),
        "backspin_deg_total": round(bk_total_deg, 2),
        "mean_phase_rate": round(mean_pr, 3),
        "effective_cadence_hz": round(float(env.ref.cadence_hz) * mean_pr, 3),
        "fz_up_mean_n": round(float(np.mean(fzu_v)) if active_subs else 0.0, 4),
        "fz_up_peak_n": round(float(np.max(fzu_v)) if active_subs else 0.0, 3),
        "max_axial_lift_mm": round(float(np.max(lft_v)) if active_subs else 0.0, 3),
        "mean_tilt_deg": round(float(np.mean(tlt_v)) if active_subs else 0.0, 2),
        "max_tilt_deg": round(float(np.max(tlt_v)) if active_subs else 0.0, 2),
        "mean_lateral_drift_mm": round(float(np.mean(drf_v)) if active_subs else 0.0, 3),
        "max_lateral_drift_mm": round(float(np.max(drf_v)) if active_subs else 0.0, 3),
        "fxy_mean_n": round(float(np.mean(fxy_v)) if active_subs else 0.0, 3),
        "fxy_p95_n": round(float(np.percentile(fxy_v, 95)) if active_subs else 0.0, 3),
        "fxy_peak_n": round(float(np.max(fxy_v)) if active_subs else 0.0, 3),
        "per_finger_forces": per_finger_forces,
        "f4_active_mean_n": round(f4_mean, 3),
        "f4_peak_n": round(f4_peak, 3),
        "rpm_per_n": round(rpm_per_n, 2),
        "non_distal_max_n": round(nd_max, 4),
        "non_distal_max_by_slot_n": {ALL_SLOTS6[i]: round(float(nd_max_by_slot[i]), 4) for i in range(6)},
        "R_pad_pct": r_pad,
        "R_pad_by_finger_pct": r_pad_by_f,
        "R_pad_offpad_diag": r_pad_diag,
        "self_min_clear_mm": round(float(self_clear_min_mm), 3) if self_clear_min_mm < 900.0 else None,
        "self_min_clear_pair": self_clear_min_pair,
        "dip_max_deg": round(float(max(dip_max)), 2) if active_ctrl > 0 else None,
        "dip_range_by_finger_deg": {ACTIVE_F4[i]: [round(dip_min[i], 2), round(dip_max[i], 2)] for i in range(4)},
        "min_j16_deg": round(float(min_j16_deg), 2) if min_j16_deg < 900.0 else None,
        "slew_clip_pct": round(100.0 * slew_clips / max(1, active_ctrl), 2),
        "accel_clip_pct": round(100.0 * accel_clips / max(1, active_ctrl), 2),
        "filter_max_track_err_deg": round(math.degrees(max_track_err_rad), 2),
        "filter_rms_track_err_deg": round(math.degrees(math.sqrt(track_err_sq_sum / max(1, track_err_n))), 2),
        "res_q_max_deg": round(math.degrees(res_q_abs_max), 2),
        "res_q_rms_deg": round(math.degrees(math.sqrt(res_q_rms_sum / max(1, active_ctrl))), 2),
        "palm_z_desc_mm": round(palm_z_desc_mm, 3),
        "screw_z_adv_mm": round(screw_z_adv_mm, 3),
        "over_z_mm": round(over_z_mm, 3),
        "drop_strict_1p5mm_10deg": bool(drop_strict),
        "drop_2p0mm_10deg": bool(drop_2mm),
        "drop_legacy_4mm_18deg": bool(drop_legacy),
        "drop_reason": drop_reason,
        "windows": windows_out,
        "push_max_tilt_deg": round(push_max_tilt, 2),
        "push_max_lift_mm": round(push_max_lift, 3),
        "push_recovery_s": round(float(max(push_recoveries)), 3) if push_recoveries else 0.0,
        "push_recovery_mean_s": round(float(np.mean(push_recoveries)), 3) if push_recoveries else 0.0,
        "push_unrecovered": int(push_unrecovered),
        "post_push_steady_rpm": round(post_push_rpm, 3) if post_push_rpm is not None else None,
    }


def load_training_curves(runs_dir: Path) -> dict[str, Any]:
    curves: dict[str, Any] = {}
    for short, arm_dir in ARM_SPECS:
        rdir = runs_dir / arm_dir
        acfg = json.loads((rdir / "arm_config.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (rdir / "progress.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        pts = []
        best_step = 0
        for r in rows:
            if r.get("is_best"):
                best_step = int(r["step"])
            n, s, pj = r["nom"], r["stress_dr"], r["push_jam"]
            pts.append({
                "step": int(r["step"]),
                "wall_s": float(r["wall_s"]),
                "dr_level": float(r["dr_level"]),
                "score": float(r["score"]),
                "is_best": bool(r.get("is_best", False)),
                "nom_rpm": float(n["eff_rpm"]),
                "nom_f4": float(n["f4_active_mean_n"]),
                "nom_tilt": float(n["max_tilt_deg"]),
                "nom_drop": bool(n["dropped"]),
                "stress_rpm": float(s["eff_rpm"]),
                "stress_f4": float(s["f4_active_mean_n"]),
                "stress_tilt": float(s["max_tilt_deg"]),
                "stress_drop": bool(s["dropped"]),
                "push_rpm": float(pj["eff_rpm"]),
                "push_tilt": float(pj["push_max_tilt_deg"]),
                "push_drop": bool(pj["dropped"]),
            })
        curves[short] = {
            "arm_name": arm_dir,
            "arm_config": acfg,
            "best_step": best_step,
            "final_step": int(rows[-1]["step"]),
            "points": pts,
        }
    return curves


def main() -> None:
    p = argparse.ArgumentParser(description="V5.5 0-GPU Pure-CPU 2 kHz Same-Ruler Evaluator & Stress Benchmark")
    p.add_argument("--data-root", type=Path, default=_default_data_root(), help="External data root (or $DEX_DATA_ROOT)")
    p.add_argument("--mid-meta", type=Path, default=None, help="Path to V5.4b Mid scene_meta.json")
    p.add_argument("--calm-meta", type=Path, default=None, help="Path to V5.4b Calm scene_meta.json")
    p.add_argument("--runs-dir", type=Path, default=None, help="Directory containing V5.5 trained arm subdirectories")
    p.add_argument("--out-json", type=Path, default=None, help="Output JSON path for full harvest metrics")
    p.add_argument("--n-workers", type=int, default=28, help="Parallel CPU worker processes")
    args = p.parse_args()

    v5_base = args.data_root / "tmp_dl260002b_v5_egg_grasp"
    mid_meta = args.mid_meta or (v5_base / "v5p4b_lowfreq_bigstroke/V5p4b_Mid_BigStroke/scene_meta.json")
    calm_meta = args.calm_meta or (v5_base / "v5p4b_lowfreq_bigstroke/V5p4b_Calm_BigStroke/scene_meta.json")
    runs_dir = args.runs_dir or (v5_base / "v5p5_residual_rl/runs")
    out_path = args.out_json or (v5_base / "v5p5_residual_rl/v5p5_harvest_full_raw.json")

    t0 = time.perf_counter()
    print("=== V5.5 PHASE 2 FULL SAME-RULER 2 kHz HARVEST SUITE (0-GPU CPU-ONLY) ===", flush=True)

    # 1. M4 Self-Locking Thread Unit Test (strict self-proof!)
    meta_mid = json.loads(mid_meta.read_text(encoding="utf-8"))
    sl_res = run_self_lock_unit_test(meta_mid["scene_xml"])
    if not sl_res["passed"]:
        raise RuntimeError(f"M4 self-lock unit test failed: {sl_res}")
    print("[1/5] M4 self-lock unit test PASS:", {r["fz_n"]: r["final_qd_rad_s"] for r in sl_res["pure_axial_zero_torque_v5p3"]}, flush=True)

    # 2. Load policy list (2 open-loop + 8 V5.5 NumPy actors) & verify pure-NumPy zero-privilege interface
    policies: list[dict[str, Any]] = [
        {
            "name": "V5.4b_Mid_OL", "kind": "open_loop", "base": "Mid",
            "scene_meta": str(mid_meta), "ref_npz": None, "actor_npz": None,
            "enable_phase_rate": False, "phase_rate_min": 1.0, "phase_rate_max": 1.0,
            "residual_max_rad": 0.0, "residual_alpha": 0.55, "policy_obs_dim": 0, "act_dim": 20,
            "thor_8790_direct_compat": True,
        },
        {
            "name": "V5.4b_Calm_OL", "kind": "open_loop", "base": "Calm",
            "scene_meta": str(calm_meta), "ref_npz": None, "actor_npz": None,
            "enable_phase_rate": False, "phase_rate_min": 1.0, "phase_rate_max": 1.0,
            "residual_max_rad": 0.0, "residual_alpha": 0.55, "policy_obs_dim": 0, "act_dim": 20,
            "thor_8790_direct_compat": True,
        },
    ]
    actor_audit: dict[str, Any] = {}
    for short, arm_dir in ARM_SPECS:
        rdir = runs_dir / arm_dir
        acfg = json.loads((rdir / "arm_config.json").read_text(encoding="utf-8"))
        for ck in ("best", "final"):
            npz_p = rdir / f"{ck}_actor.npz"
            pol = NumpyActorPolicy(npz_p)
            if pol.policy_obs_dim != int(acfg["policy_obs_dim"]):
                raise ValueError(
                    f"{npz_p}: policy_obs_dim {pol.policy_obs_dim} != arm_config {int(acfg['policy_obs_dim'])}"
                )
            if pol.act_dim != int(acfg["act_dim"]):
                raise ValueError(f"{npz_p}: act_dim {pol.act_dim} != arm_config {int(acfg['act_dim'])}")
            # Smoke deterministic inference with dummy policy_obs_dim vector
            a_test = pol.act(np.zeros(pol.policy_obs_dim, dtype=np.float32))
            if (not np.isfinite(a_test).all()) or a_test.shape != (pol.act_dim,):
                raise RuntimeError(f"{npz_p}: invalid smoke action output shape={a_test.shape}")
            pname = f"{short}_{ck}"
            policies.append({
                "name": pname, "kind": "v5p5_rl", "arm": short, "arm_dir": arm_dir, "ckpt": ck,
                "base": "Calm" if "calm" in arm_dir else "Mid",
                "scene_meta": acfg["scene_meta"], "ref_npz": acfg.get("ref_npz"), "actor_npz": str(npz_p),
                "enable_phase_rate": bool(acfg["enable_phase_rate"]),
                "phase_rate_min": float(acfg["phase_rate_min"]),
                "phase_rate_max": float(acfg["phase_rate_max"]),
                "residual_max_rad": float(acfg["residual_max_rad"]),
                "residual_alpha": float(acfg["residual_alpha"]),
                "policy_obs_dim": pol.policy_obs_dim, "act_dim": pol.act_dim,
                "thor_8790_direct_compat": (not bool(acfg["enable_phase_rate"])) and (pol.policy_obs_dim == 152) and (pol.act_dim == 20),
            })
            actor_audit[pname] = {
                "actor_npz": str(npz_p),
                "sha256": sha256_file(npz_p),
                "policy_obs_dim": pol.policy_obs_dim,
                "act_dim": pol.act_dim,
                "zero_priv_leakage_from_train": float(acfg.get("zero_priv_leakage", 0.0)),
                "thor_8790_direct_compat": (not bool(acfg["enable_phase_rate"])) and (pol.policy_obs_dim == 152) and (pol.act_dim == 20),
            }
    print(f"[2/5] Verified {len(policies)} policies (2 OL + 8 pure-NumPy actors).", flush=True)

    # 3. Pre-sample shared 20-seed DR & 10-scenario Push/Jam benchmarks
    dr20 = build_dr20_scenarios(mid_meta)
    pj10 = build_push_jam_scenarios()
    print("[3/5] Prepared 20-seed DR & 10-scenario Push/Jam shared scenarios.", flush=True)

    # Build all 580 jobs
    jobs: list[dict[str, Any]] = []
    for p in policies:
        base_j = {
            "policy": p["name"],
            "scene_meta": p["scene_meta"],
            "ref_npz": p.get("ref_npz"),
            "actor_npz": p["actor_npz"],
            "enable_phase_rate": p["enable_phase_rate"],
            "phase_rate_min": p["phase_rate_min"],
            "phase_rate_max": p["phase_rate_max"],
            "residual_max_rad": p["residual_max_rad"],
            "residual_alpha": p["residual_alpha"],
        }
        # 1) 8s & 30s Nominal Zfol (mu=1.6 & mu=1.1, nd_mu=1.1 exact V5.4b ruler!)
        for sec, cat in ((8.0, "nom_8s"), (30.0, "nom_30s")):
            for mu, lbl in ((1.6, f"mu1p6_Zfol_{int(sec)}s"), (1.1, f"mu1p1_Zfol_{int(sec)}s")):
                jobs.append({**base_j, "category": cat, "label": lbl, "seconds": sec,
                             "cfg": make_nominal_cfg(mu_pad=mu, nd_mu=1.1), "events": [], "seed": 1001})

        # 2) 20-seed comprehensive DR (10s each)
        for dlbl, dseed, dcfg, devts in dr20:
            jobs.append({**base_j, "category": "dr_20", "label": dlbl, "seconds": 10.0,
                         "cfg": dcfg, "events": devts, "seed": dseed})

        # 3) 10-scenario Sudden Push / Jam (10s each)
        for plbl, pcfg, pevts in pj10:
            jobs.append({**base_j, "category": "push_jam_10", "label": plbl, "seconds": 10.0,
                         "cfg": pcfg, "events": pevts, "seed": 2001})

        # 4) Fluted handle (0.8 & 1.2 mm x 4 phases = 8 cases, 8s)
        for gd in (0.8, 1.2):
            for ph_deg in (0, 15, 30, 45):
                jobs.append({**base_j, "category": "fluted_8", "label": f"flute_{gd}mm_ph{ph_deg}d", "seconds": 8.0,
                             "cfg": make_nominal_cfg(mu_pad=1.6, nd_mu=1.1, groove_depth_mm=gd, init_yaw_rad=math.radians(ph_deg)),
                             "events": [], "seed": 3001})

        # 5) Torque load ramp (1.2 / 5 / 15 / 30 mNm, 8s)
        for tq_nm, tq_lbl in ((0.0012, "tq_1.2mNm"), (0.005, "tq_5mNm"), (0.015, "tq_15mNm"), (0.030, "tq_30mNm")):
            jobs.append({**base_j, "category": "torque_4", "label": tq_lbl, "seconds": 8.0,
                         "cfg": make_nominal_cfg(mu_pad=1.6, nd_mu=1.1, tau_base_nm=tq_nm),
                         "events": [], "seed": 4001})

        # 6) 12 Mounting eccentricity & tilt cases (8s)
        for elbl, dxyz, drpy in ECC_CASES:
            jobs.append({**base_j, "category": "ecc_12", "label": elbl, "seconds": 8.0,
                         "cfg": make_nominal_cfg(mu_pad=1.6, nd_mu=1.1, mount_xyz_m=dxyz, mount_rpy_deg=drpy),
                         "events": [], "seed": 5001})

    # Sort longest jobs first (30s first) for optimal load balancing across 32 workers
    jobs_sorted = sorted(jobs, key=lambda j: -float(j["seconds"]))
    n_workers = min(32, os.cpu_count() or 16)
    print(f"[4/5] Launching {len(jobs_sorted)} 2 kHz full-substep audit episodes across {n_workers} CPU workers (0-GPU)...", flush=True)
    t_eval = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(run_single_2khz_audit, jobs_sorted), 1):
            results.append(res)
            if i % 100 == 0 or i == len(jobs_sorted):
                print(f"  progress: {i}/{len(jobs_sorted)} done ({time.perf_counter()-t_eval:.1f}s)", flush=True)

    # Organize results by policy -> category -> label
    by_pol: dict[str, dict[str, dict[str, Any]]] = {}
    for r in results:
        by_pol.setdefault(r["policy"], {}).setdefault(r["category"], {})[r["label"]] = r

    # Compute clean aggregated scorecards for all 10 policies
    scorecards: dict[str, Any] = {}
    for p in policies:
        pname = p["name"]
        dpol = by_pol[pname]
        n8_16 = dpol["nom_8s"]["mu1p6_Zfol_8s"]
        n8_11 = dpol["nom_8s"]["mu1p1_Zfol_8s"]
        n30_16 = dpol["nom_30s"]["mu1p6_Zfol_30s"]
        n30_11 = dpol["nom_30s"]["mu1p1_Zfol_30s"]

        # DR 20 summary
        dr_vals = list(dpol["dr_20"].values())
        dr_strict_pass = [v for v in dr_vals if not v["drop_strict_1p5mm_10deg"]]
        dr_leg_pass = [v for v in dr_vals if not v["drop_legacy_4mm_18deg"]]
        dr_sum = {
            "n_total": len(dr_vals),
            "strict_pass": len(dr_strict_pass),
            "strict_pass_pct": round(100.0 * len(dr_strict_pass) / len(dr_vals), 1),
            "legacy_pass": len(dr_leg_pass),
            "legacy_pass_pct": round(100.0 * len(dr_leg_pass) / len(dr_vals), 1),
            "mean_rpm_all": round(float(np.mean([v["effective_rpm"] for v in dr_vals])), 2),
            "mean_rpm_strict_pass": round(float(np.mean([v["effective_rpm"] for v in dr_strict_pass])), 2) if dr_strict_pass else 0.0,
            "mean_fz_up_n": round(float(np.mean([v["fz_up_mean_n"] for v in dr_vals])), 4),
            "max_lift_mm": round(float(max(v["max_axial_lift_mm"] for v in dr_vals)), 3),
            "mean_max_tilt_deg": round(float(np.mean([v["max_tilt_deg"] for v in dr_vals])), 2),
            "worst_max_tilt_deg": round(float(max(v["max_tilt_deg"] for v in dr_vals)), 2),
            "mean_f4_n": round(float(np.mean([v["f4_active_mean_n"] for v in dr_vals])), 3),
            "worst_f4_peak_n": round(float(max(v["f4_peak_n"] for v in dr_vals)), 2),
            "worst_nd_n": round(float(max(v["non_distal_max_n"] for v in dr_vals)), 3),
            "failed_strict_labels": [k for k, v in sorted(dpol["dr_20"].items()) if v["drop_strict_1p5mm_10deg"]],
        }

        # Push/Jam 10 summary
        pj_vals = list(dpol["push_jam_10"].values())
        pj_strict_pass = [v for v in pj_vals if not v["drop_strict_1p5mm_10deg"]]
        pj_leg_pass = [v for v in pj_vals if not v["drop_legacy_4mm_18deg"]]
        pj_post_rpms = [v["post_push_steady_rpm"] for v in pj_strict_pass if v["post_push_steady_rpm"] is not None]
        pj_sum = {
            "n_total": len(pj_vals),
            "strict_pass": len(pj_strict_pass),
            "strict_pass_pct": round(100.0 * len(pj_strict_pass) / len(pj_vals), 1),
            "legacy_pass": len(pj_leg_pass),
            "legacy_pass_pct": round(100.0 * len(pj_leg_pass) / len(pj_vals), 1),
            "mean_rpm_all": round(float(np.mean([v["effective_rpm"] for v in pj_vals])), 2),
            "mean_rpm_strict_pass": round(float(np.mean([v["effective_rpm"] for v in pj_strict_pass])), 2) if pj_strict_pass else 0.0,
            "post_push_steady_rpm_mean": round(float(np.mean(pj_post_rpms)), 2) if pj_post_rpms else 0.0,
            "mean_push_max_tilt_deg": round(float(np.mean([v["push_max_tilt_deg"] for v in pj_vals])), 2),
            "worst_push_max_tilt_deg": round(float(max(v["push_max_tilt_deg"] for v in pj_vals)), 2),
            "worst_push_lift_mm": round(float(max(v["push_max_lift_mm"] for v in pj_vals)), 3),
            "mean_recovery_s": round(float(np.mean([v["push_recovery_mean_s"] for v in pj_strict_pass])), 3) if pj_strict_pass else None,
            "worst_recovery_s": round(float(max(v["push_recovery_s"] for v in pj_strict_pass)), 3) if pj_strict_pass else None,
            "worst_nd_n": round(float(max(v["non_distal_max_n"] for v in pj_vals)), 3),
            "failed_strict_labels": [k for k, v in sorted(dpol["push_jam_10"].items()) if v["drop_strict_1p5mm_10deg"]],
        }

        # Fluted 8 summary
        fl_vals = list(dpol["fluted_8"].values())
        fl_pass = [v for v in fl_vals if not v["drop_strict_1p5mm_10deg"]]
        fl_sum = {
            "n_total": len(fl_vals),
            "strict_pass": len(fl_pass),
            "drops": len(fl_vals) - len(fl_pass),
            "rpm_min": round(float(min(v["effective_rpm"] for v in fl_vals)), 2),
            "rpm_mean": round(float(np.mean([v["effective_rpm"] for v in fl_vals])), 2),
            "rpm_max": round(float(max(v["effective_rpm"] for v in fl_vals)), 2),
        }

        # Torque 4 summary
        tq_d = dpol["torque_4"]
        tq_sum = {
            k: {
                "rpm": v["effective_rpm"],
                "drop_strict": v["drop_strict_1p5mm_10deg"],
                "f4_mean_n": v["f4_active_mean_n"],
                "f4_peak_n": v["f4_peak_n"],
                "max_tilt_deg": v["max_tilt_deg"],
            }
            for k, v in tq_d.items()
        }

        # Ecc 12 summary
        ec_d = dpol["ecc_12"]
        ec_pass = [k for k, v in ec_d.items() if not v["drop_strict_1p5mm_10deg"]]
        ec_fail = [k for k, v in sorted(ec_d.items()) if v["drop_strict_1p5mm_10deg"]]
        ec_sum = {
            "n_total": len(ec_d),
            "strict_pass": len(ec_pass),
            "failed": ec_fail,
            "mean_rpm_pass": round(float(np.mean([ec_d[k]["effective_rpm"] for k in ec_pass])), 2) if ec_pass else 0.0,
        }

        scorecards[pname] = {
            "meta": {k: p[k] for k in ("name", "kind", "base", "enable_phase_rate", "policy_obs_dim", "act_dim", "thor_8790_direct_compat")},
            "nom_8s_mu1p6": n8_16,
            "nom_8s_mu1p1": n8_11,
            "nom_30s_mu1p6": n30_16,
            "nom_30s_mu1p1": n30_11,
            "dr_20_summary": dr_sum,
            "push_jam_10_summary": pj_sum,
            "fluted_8_summary": fl_sum,
            "torque_4_summary": tq_sum,
            "ecc_12_summary": ec_sum,
        }

    # Serialize scenario metadata (convert numpy arrays in cfg to lists)
    def _clean_cfg(c: dict[str, Any]) -> dict[str, Any]:
        out_c = {}
        for k, v in c.items():
            if isinstance(v, np.ndarray):
                out_c[k] = [round(float(x), 5) for x in v.tolist()]
            elif isinstance(v, tuple):
                out_c[k] = [round(float(x), 5) for x in v]
            else:
                out_c[k] = v
        return out_c

    out_bundle = {
        "title": "V5.5 0-GPU Pure-CPU Residual RL Phase 2 Full Same-Ruler 2 kHz Harvest Results",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "self_lock_unit_test": sl_res,
        "actor_audit": actor_audit,
        "training_curves": load_training_curves(runs_dir),
        "dr_20_scenarios": [{"label": l, "seed": s, "cfg": _clean_cfg(c), "events": e} for l, s, c, e in dr20],
        "push_jam_10_scenarios": [{"label": l, "cfg": _clean_cfg(c), "events": e} for l, c, e in pj10],
        "scorecards": scorecards,
        "detailed_results": by_pol,
    }

    out_path.write_text(json.dumps(out_bundle, indent=2), encoding="utf-8")
    print(f"\n[5/5] Saved full harvest JSON -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s\n", flush=True)

    # Print crisp leaderboard table
    print("=" * 145)
    print(f"{'Policy':15s} | {'30s(1.6/1.1)':13s} | {'Win3 (1.6)':18s} | {'bk/c':6s} | {'f4/pk(N)':10s} | {'RPM/N':6s} | {'fzUp':6s} | {'tlt':5s} | {'nd':5s} | {'Rpad':6s} | {'clr':6s} | {'DR20':7s} | {'PJ10':7s} | {'Fl8':5s} | {'15/30mNm':11s} | {'Ecc12':6s}")
    print("-" * 145)
    for p in policies:
        n = p["name"]
        sc = scorecards[n]
        e30 = sc["nom_30s_mu1p6"]
        e30_11 = sc["nom_30s_mu1p1"]
        ws = "/".join(f"{w['rpm']:.1f}" for w in e30["windows"])
        dr = sc["dr_20_summary"]
        pj = sc["push_jam_10_summary"]
        fl = sc["fluted_8_summary"]
        tq = sc["torque_4_summary"]
        ec = sc["ecc_12_summary"]
        t15 = tq["tq_15mNm"]; t30 = tq["tq_30mNm"]
        t15s = f"{t15['rpm']:.1f}" + ("!" if t15["drop_strict"] else "")
        t30s = f"{t30['rpm']:.1f}" + ("!" if t30["drop_strict"] else "")
        d30 = "!" if e30["drop_strict_1p5mm_10deg"] else ""
        print(
            f"{n:15s} | {e30['effective_rpm']:5.2f}{d30}/{e30_11['effective_rpm']:5.2f} | {ws:18s} | {e30['backspin_deg_per_cyc']:5.2f}d | "
            f"{e30['f4_active_mean_n']:4.2f}/{e30['f4_peak_n']:4.2f} | {e30['rpm_per_n']:5.1f} | {e30['fz_up_mean_n']:5.3f} | "
            f"{e30['max_tilt_deg']:4.2f}d | {e30['non_distal_max_n']:5.2f} | {e30['R_pad_pct']:5.1f}% | {e30['self_min_clear_mm']:+5.2f} | "
            f"{dr['strict_pass']:2d}/20  | {pj['strict_pass']:2d}/10  | {fl['strict_pass']}/8   | {t15s:>5s}/{t30s:<5s} | {ec['strict_pass']:2d}/12"
        )
    print("=" * 145)


if __name__ == "__main__":
    main()
