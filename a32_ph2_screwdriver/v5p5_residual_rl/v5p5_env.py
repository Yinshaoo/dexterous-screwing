#!/usr/bin/env python3
"""V5.5 0-GPU Pure-CPU Residual RL Environment on Locked V5.4b Low-Grip Big-Stroke Reference.

Strict physics invariants (100% aligned with V5.3/V5.4b 2 kHz honest physics ruler):
  - M4 self-locking thread at every 2 kHz substep (k_lock = 3.70e-4 N*m/N, pure axial push => 0.000 rad/s!)
  - Thor 2-pole cascaded EMA filter (beta=0.60, slew=4.1 rad/s, accel=125.0 rad/s^2, pinky 1.0s ease-in, j16>=8.5 deg)
  - Thor Golden Stable V4 FR3 Z-descent follower (max_vel=0.14 mm/s, f_pause=1.30 N, max_stroke=24.5 mm)
  - geom_priority = 0 everywhere; region-selective mu_pad ONLY on true palmar visual_1 soft pad; non-distal mu <= 1.0
  - Full Sim-to-Real DR: continuous flute depth [0, 1.5] mm + groove phase [0, 60 deg), torque load [1.2, 30] mNm +
    tightening ramp + ripple, mounting xy +/-2.5 mm / z [-2.5, +4.0] mm / rp +/-2.0 deg, handle ecc 0..1.0 mm,
    mu_pad [0.85, 1.80], kp [0.75, 1.15], kd [0.80, 1.20], effort [0.24, 0.36] Nm, latency 0..1 step, encoder bias/noise
  - Mid-episode Sudden Push / Jam Perturbations: lateral F_xy [0.8, 2.5] N, axial F_z [-1.5, +1.2] N, jam +10..25 mNm
  - Strict Gentle Force Control: anchor per-finger active mean force at 0.8-1.5 N, penalize >1.5/1.8 N mean & >4.5/5.0 N peak
  - Strict Asymmetric Actor-Critic: ZERO privileged info (screw, tilt, force, DR, push/jam) EVER enters Actor obs!
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from a32_knob_sim2real.sdk_v2 import clamp_rad_for_sdk2
from a32_ph2_screwdriver.rl_env_ph2 import (
    POLICY_PROPRIO_DIM,
    build_pure_proprio_obs,
    normalize_q20,
)
from a32_ph2_screwdriver.v5p5_residual_rl.physics_ruler import (
    DELI_DL260002B_SPEC,
    M4_SELF_LOCK_K_NM_PER_N,
    PINKY_MIN_J16_DEG,
    PINKY_RAMP_S,
    THOR_ACCEL_RAD_S2,
    THOR_BETA,
    THOR_SLEW_RAD_S,
    THOR_Z_MAX_STROKE_MM,
    THOR_Z_MAX_VEL_MM_S,
    THOR_Z_PAUSE_FORCE_N,
    THOR_Z_TARGET_RPM,
    SoftPadClassifier,
)
from a32_ph2_screwdriver.v5p5_residual_rl.sim_backend import V5p5ScrewdriverSim


PRIV_DIM: int = 64
EXTRA_DPHI_ACTOR_DIM: int = 43  # q_ref_norm(20) + q_minus_qref(20) + [phase_rate_cur, prev_dphi, prev_prev_dphi](3)
CONTROL_DT: float = 0.02


class ContinuousPhaseRefTrajectory:
    """Periodic V5.4b reference trajectory supporting exact discrete & smooth continuous phase modulation."""

    def __init__(self, ref_npz_path: Path | str, q_home: np.ndarray) -> None:
        z = np.load(ref_npz_path, allow_pickle=False)
        self.q_home = np.asarray(q_home, dtype=np.float64).reshape(20).copy()
        self.seat_cmds = np.asarray(z["seat_cmds"], dtype=np.float64).reshape(-1, 20)
        self.c0_cmds = np.asarray(z["c0_cmds"], dtype=np.float64).reshape(-1, 20)
        self.cycle_cmds = np.asarray(z["cycle_cmds"], dtype=np.float64).reshape(-1, 20)
        self.n_seat = int(len(self.seat_cmds))
        self.n_cyc = int(len(self.cycle_cmds))
        self.cadence_hz = 1.0 / (self.n_cyc * CONTROL_DT)

    def make_seat_blend(self, q_init: np.ndarray, ramp_steps: int = 12, power: float = 1.0) -> np.ndarray:
        """Exact match to PH2ReferenceTrajectory.make_seat_blend (length == n_seat == 16)."""
        if self.n_seat == 0:
            return np.zeros((0, 20), dtype=np.float64)
        q0 = np.asarray(q_init, dtype=np.float64).reshape(20)
        denom = float(max(1, min(int(ramp_steps), self.n_seat)))
        pwr = max(0.25, float(power))
        out = np.empty_like(self.seat_cmds)
        for k in range(self.n_seat):
            u = min(1.0, float(k + 1) / denom)
            a = (0.5 - 0.5 * math.cos(math.pi * u)) ** pwr
            out[k] = (1.0 - a) * q0 + a * self.seat_cmds[k]
        return out

    def query_cycle_continuous(self, phi: float) -> np.ndarray:
        """Periodic linear interpolation on cycle_cmds; bit-exact at integer ticks when phase_rate == 1.0."""
        u = (float(phi) % 1.0) * self.n_cyc
        i0 = int(math.floor(u)) % self.n_cyc
        frac = u - math.floor(u)
        if frac < 1e-12:
            return self.cycle_cmds[i0].copy()
        i1 = (i0 + 1) % self.n_cyc
        return (1.0 - frac) * self.cycle_cmds[i0] + frac * self.cycle_cmds[i1]


def default_reward_config(preset: str = "standard") -> dict[str, float]:
    """Reward weights calibrated for V5.5: max CW RPM under gentle force (0.8-1.5N), anti-fzUp, upright neutral, push-resilient."""
    cfg = {
        "w_cw": 40.0,              # dominant CW screw advance reward (rad/step)
        "w_hwm_frac": 0.75,        # fraction of CW reward tied to monotonic high-water-mark
        "w_backspin": 64.0,        # heavy penalty on 2 kHz backspin (rad/step)
        "w_fz_up_mean": 1.60,      # strong upward force mean penalty
        "w_fz_up_peak": 0.75,      # strong upward force peak penalty (> 0.15 N)
        "w_fz_up_sq": 1.20,        # quadratic penalty on upward force
        "w_lift": 3.00,            # strong axial lift penalty (mm)
        "w_lift_sq": 4.00,         # quadratic wall above 0.30 mm lift
        "w_tilt": 0.085,           # keep screwdriver upright/neutral (deg above 0.3 deg)
        "w_tilt_sq": 0.014,        # quadratic tilt penalty
        "w_drift": 0.35,           # keep screwdriver centered (lateral drift mm)
        "w_fxy": 0.11,             # penalize net lateral wrench ||Sum F_xy|| (N)
        "w_f_mean": 0.28,          # gentle force: per-finger active mean > 1.50 N
        "w_f_mean_sq": 0.55,       # escalating penalty > 1.80 N
        "w_f_peak": 0.18,          # gentle force: 2 kHz per-finger peak > 4.50 N
        "w_f_peak_sq": 0.32,       # steep wall > 5.00 N (forbids 8-12 N death-grip!)
        "w_nd": 3.50,              # non-distal / little / palm contact force (N)
        "w_nd_touch": 0.45,        # discrete bonus penalty for any non-distal > 0.05 N
        "w_pad": 1.80,             # soft-pad ratio R_pad < 0.99 penalty
        "w_clear": 1.50,           # inter-finger min clearance < +0.40 mm
        "w_pen": 5.00,             # inter-finger penetration (< 0 mm)
        "w_dip_soft": 0.045,       # open distal phalanx DIP/IP > 15.0 deg
        "w_dip_hard": 0.30,        # quadratic DIP/IP > 16.5 deg
        "w_act_rate": 0.016,       # action delta smoothness
        "w_act_l2": 0.004,         # action L2 regularization
        "w_filter_clip": 0.07,     # Thor slew/accel clip penalty
        "w_alive": 0.05,           # upright seated survival bonus
        "drop_penalty": 20.0,      # strict termination drop / pull-out penalty
    }
    if preset == "fast":
        cfg["w_cw"] = 52.0
        cfg["w_backspin"] = 80.0
    return cfg


class V5p5ResidualScrewEnv:
    """Core V5.5 0-GPU Residual RL Environment (runs inside env-ae4adf9-mjcf worker)."""

    def __init__(
        self,
        scene_meta_path: Path | str,
        *,
        ref_npz_path: Path | str | None = None,
        enable_phase_rate: bool = False,
        phase_rate_min: float = 0.75,
        phase_rate_max: float = 1.35,
        phase_rate_ema: float = 0.35,
        residual_max_rad: float = 0.24,
        residual_alpha: float = 0.55,
        pinky_residual_scale: float = 0.0,
        episode_seconds: float = 10.0,
        dr_level: float = 0.0,
        eval_mode: str = "train_dr",
        reward_preset: str = "standard",
        seed: int = 2027,
    ) -> None:
        self.meta_path = Path(scene_meta_path)
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.q_home = np.asarray(self.meta["q_home_rad"], dtype=np.float64).reshape(20)
        npz_p = Path(ref_npz_path) if ref_npz_path is not None else Path(self.meta["reference_cycle_npz"])
        self.ref = ContinuousPhaseRefTrajectory(npz_p, self.q_home)
        self.xml_path = Path(self.meta["scene_xml"])

        self.enable_phase_rate = bool(enable_phase_rate)
        self.phase_rate_min = float(phase_rate_min)
        self.phase_rate_max = float(phase_rate_max)
        self.phase_rate_ema = float(phase_rate_ema)
        self.residual_max_rad = float(residual_max_rad)
        self.residual_alpha = float(residual_alpha)
        self.residual_gain = self.residual_max_rad * (1.0 - self.residual_alpha)
        self.pinky_residual_scale = float(pinky_residual_scale)

        self.act_dim = 21 if self.enable_phase_rate else 20
        self.policy_obs_dim = (POLICY_PROPRIO_DIM + EXTRA_DPHI_ACTOR_DIM) if self.enable_phase_rate else POLICY_PROPRIO_DIM
        self.priv_obs_dim = PRIV_DIM
        self.critic_obs_dim = self.policy_obs_dim + self.priv_obs_dim

        self.episode_seconds = float(episode_seconds)
        self.max_active_steps = max(50, int(round(self.episode_seconds / CONTROL_DT)))
        self.dr_level = float(dr_level)
        self.eval_mode = str(eval_mode)  # "train_dr" | "nom" | "stress_dr" | "push_jam"
        self.rw = default_reward_config(reward_preset)
        self.rng = np.random.default_rng(int(seed))

        # Build exact V5.4b/V5.5 Deli DL260002B CPU simulation backend
        self.sim = V5p5ScrewdriverSim(
            str(self.xml_path),
            self.q_home,
            self.meta["physics"],
            scene_meta=self.meta,
            fast_native_step=True,
            z_descent_enabled=True,
            z_descent_target_rpm=float(THOR_Z_TARGET_RPM),
            z_descent_max_vel_mm_s=float(THOR_Z_MAX_VEL_MM_S),
            z_descent_max_stroke_mm=float(THOR_Z_MAX_STROKE_MM),
            z_descent_pause_force_n=float(THOR_Z_PAUSE_FORCE_N),
            compliant_hand_kp_scale=1.0,
            compliant_hand_effort_cap_nm=0.32,
        )
        self.sim.reset(geom_spec=DELI_DL260002B_SPEC)
        self.sim.set_z_descent_active(True)
        self.sim.set_thor_command_filter(
            enabled=True,
            beta=THOR_BETA,
            slew_rad_s=THOR_SLEW_RAD_S,
            accel_rad_s2=THOR_ACCEL_RAD_S2,
        )

        self.m = self.sim.native
        self.d = self.sim.data
        self.lo20 = self.sim.hand.limits[:, 0].astype(np.float64).copy()
        self.hi20 = self.sim.hand.limits[:, 1].astype(np.float64).copy()

        self.pad_clf = SoftPadClassifier(self.xml_path)
        self.tbid = int(self.sim.tool_body)
        self.scbid = int(self.sim.screw_body)
        self.pbid = int(self.sim.palm_body)
        self.dof_st = int(self.sim.screw_dof[1])
        self.q_st = int(self.sim.screw_q[1])
        self.q_sz = int(self.sim.screw_q[0])
        self.lead = float(self.sim.active_pitch_m) / (2.0 * math.pi)
        self.screw_weight_n = float(self.m.body_mass[self.scbid] * 9.81)
        self.n_sub = int(self.sim.substeps)
        self.sim_dt = float(self.sim.sim_dt)
        self.pinky_ramp_steps = max(1, int(round(PINKY_RAMP_S / CONTROL_DT)))
        self.j16_floor = math.radians(PINKY_MIN_J16_DEG)

        # Cache nominal handle geom sizes/positions for fast continuous fluted & eccentricity DR
        self.handle_geoms = [int(g) for g in self.sim.handle_geoms]
        self.nom_handle_pos = {g: self.m.geom_pos[g].copy() for g in self.handle_geoms}
        self.nom_handle_size = {g: self.m.geom_size[g].copy() for g in self.handle_geoms}
        self.gid_seg6 = -1
        self.gid_seg7 = -1
        self.gid_ribs = [-1] * 6
        self.rubber_handle_geoms: set[int] = set()
        for g in self.handle_geoms:
            gn = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if "handle_seg_6" in gn:
                self.gid_seg6 = g
            elif "handle_seg_7" in gn:
                self.gid_seg7 = g
            for ri in range(6):
                if f"handle_rib_{ri}" in gn:
                    self.gid_ribs[ri] = g
            if any(tok in gn for tok in ("handle_rib", "handle_seg_4", "handle_seg_5", "handle_seg_6", "handle_seg_7")):
                self.rubber_handle_geoms.add(g)
        assert self.gid_seg6 >= 0 and self.gid_seg7 >= 0 and all(g >= 0 for g in self.gid_ribs), (
            f"Missing handle geoms: seg6={self.gid_seg6}, seg7={self.gid_seg7}, ribs={self.gid_ribs}"
        )

        self.dist_geom_to_fi: dict[int, int] = {}
        self.nd_geom_to_slot: dict[int, int] = {}
        self.geom_to_slot: dict[int, int] = {}
        for fi in range(5):
            dist_bid = int(self.sim.finger_body_ids[fi])
            for g in self.sim.finger_geoms[fi]:
                gi = int(g)
                self.geom_to_slot[gi] = fi
                if int(self.m.geom_bodyid[gi]) == dist_bid:
                    self.dist_geom_to_fi[gi] = fi
                else:
                    self.nd_geom_to_slot[gi] = fi
        self.palm_col_geoms = [
            int(g)
            for g in range(int(self.m.ngeom))
            if int(self.m.geom_bodyid[g]) == self.pbid and int(self.m.geom_contype[g]) != 0
        ]
        for g in self.palm_col_geoms:
            self.geom_to_slot[g] = 5
            self.nd_geom_to_slot[g] = 5
        self.all_hand_geoms = set(self.geom_to_slot.keys())

        # All inter-finger pairs (0..4) + distal-to-palm pairs for clearance checks
        self.self_pairs: list[tuple[int, int]] = []
        for a in range(5):
            for b in range(a + 1, 5):
                for ga in self.sim.finger_geoms[a]:
                    for gb in self.sim.finger_geoms[b]:
                        self.self_pairs.append((int(ga), int(gb)))
        for fi in range(5):
            dist_bid = int(self.sim.finger_body_ids[fi])
            for ga in self.sim.finger_geoms[fi]:
                if int(self.m.geom_bodyid[ga]) == dist_bid:
                    for gp in self.palm_col_geoms:
                        self.self_pairs.append((int(ga), int(gp)))

        # Pre-allocate reusable buffers
        self._cf6 = np.zeros(6, dtype=np.float64)
        self._z_wrench_ref_local = np.array([0.0, 0.0, 0.163], dtype=np.float64)

        # Episode state placeholders
        self.dr_cfg: dict[str, Any] = {}
        self.perturb_events: list[dict[str, float]] = []
        self._reset_internal_state()

    def _reset_internal_state(self) -> None:
        self.ctrl_step = 0
        self.active_step = 0
        self.phi = 0.0
        self.phase_rate = 1.0
        self.res_q = np.zeros(20, dtype=np.float64)
        self.q_ref_cur = self.q_home.copy()
        self.q_cmd_pre_filt = self.q_home.copy()
        self.q_pinky_init = self.q_home[16:20].copy()
        self.prev_act = np.zeros(self.act_dim, dtype=np.float64)
        self.prev_prev_act = np.zeros(self.act_dim, dtype=np.float64)
        self.act_queue: deque[np.ndarray] = deque()
        self.q_hist: deque[np.ndarray] = deque(maxlen=3)
        self.f_bit_down_prev = 0.0
        self.origin_theta = 0.0
        self.prev_theta_sub = 0.0
        self.theta_hwm = 0.0
        self.ep_fwd_rad = 0.0
        self.ep_backspin_rad = 0.0
        self.ep_fz_up_sum = 0.0
        self.ep_fz_up_max = 0.0
        self.ep_lift_max_mm = 0.0
        self.ep_tilt_sum = 0.0
        self.ep_tilt_max_deg = 0.0
        self.ep_drift_max_mm = 0.0
        self.ep_fxy_sum = 0.0
        self.ep_nd_max = 0.0
        self.ep_dist_fn_total = 0.0
        self.ep_dist_fn_pad = 0.0
        self.ep_self_clear_min_mm = 20.0
        self.ep_dip_max_deg = 0.0
        self.ep_slew_clips = 0
        self.ep_accel_clips = 0
        self.ep_active_subs = 0
        self.ep_phase_rate_sum = 0.0
        self.ep_f4_sub_samples: list[np.ndarray] = []
        self.ep_f4_active_sum = np.zeros(4, dtype=np.float64)
        self.ep_f4_active_cnt = np.zeros(4, dtype=np.int64)
        self.ep_f4_max = np.zeros(4, dtype=np.float64)
        self.ep_dropped = False
        self.ep_drop_reason = ""
        self.ep_last_push_end_t = -1.0
        self.ep_push_max_tilt_deg = 0.0
        self.ep_push_recovery_s = 0.0
        self._push_recovering = False
        self._push_stable_cnt = 0
        self._last_priv_metrics: dict[str, Any] = {}

    def _sample_dr_and_perturbations(self) -> tuple[dict[str, Any], list[dict[str, float]]]:
        """Sample episode DR parameters & mid-episode sudden push/jam events."""
        mode = self.eval_mode
        rng = self.rng

        if mode == "nom":
            cfg = {
                "groove_depth_mm": 0.0,
                "init_yaw_rad": 0.0,
                "tau_base_nm": 0.0012,
                "tau_ramp_nm_per_rev": 0.0,
                "tau_ripple_frac": 0.0,
                "tau_ripple_phase": 0.0,
                "mount_xyz_m": (0.0, 0.0, 0.0),
                "mount_rpy_deg": (0.0, 0.0, 0.0),
                "ecc_xy_m": (0.0, 0.0),
                "mu_pad": 1.60,
                "nd_mu": 0.95,
                "kp_scale": 1.00,
                "kd_scale": 1.00,
                "effort_cap_nm": 0.32,
                "delay_steps": 0,
                "q_bias_rad": np.zeros(20, dtype=np.float64),
                "q_noise_std": 0.0,
                "qd_noise_std": 0.0,
            }
            return cfg, []

        if mode == "stress_dr":
            # Deterministic hard stress benchmark: 15 mNm + 1.0 mm flute + xy 1.5mm + z -1.5mm + mu_pad=1.2 + kp=0.90
            cfg = {
                "groove_depth_mm": 1.0,
                "init_yaw_rad": math.radians(15.0),
                "tau_base_nm": 0.015,
                "tau_ramp_nm_per_rev": 0.0015,
                "tau_ripple_frac": 0.10,
                "tau_ripple_phase": 0.5,
                "mount_xyz_m": (0.0015, -0.0010, -0.0015),
                "mount_rpy_deg": (1.0, -0.8, 0.0),
                "ecc_xy_m": (0.0005, 0.0003),
                "mu_pad": 1.20,
                "nd_mu": 0.90,
                "kp_scale": 0.90,
                "kd_scale": 1.00,
                "effort_cap_nm": 0.28,
                "delay_steps": 1,
                "q_bias_rad": np.zeros(20, dtype=np.float64),
                "q_noise_std": 0.0,
                "qd_noise_std": 0.0,
            }
            return cfg, []

        if mode == "push_jam":
            # Deterministic Sudden Push + Axial Impulse + Jam Torque stress benchmark
            cfg = {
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
            events = [
                # Event 1 at t_active=2.2s: 2.0 N lateral push + +1.0 N upward pull + +18 mNm jam
                {
                    "t_start": 2.20,
                    "t_end_xy": 2.38,
                    "t_end_z": 2.34,
                    "t_end_jam": 2.55,
                    "fx": 2.0 * math.cos(math.radians(35.0)),
                    "fy": 2.0 * math.sin(math.radians(35.0)),
                    "fz": 1.0,
                    "jam_nm": 0.018,
                },
                # Event 2 at t_active=5.2s: 2.2 N opposite lateral push + -1.2 N downward shock + +22 mNm jam
                {
                    "t_start": 5.20,
                    "t_end_xy": 5.40,
                    "t_end_z": 5.35,
                    "t_end_jam": 5.60,
                    "fx": 2.2 * math.cos(math.radians(220.0)),
                    "fy": 2.2 * math.sin(math.radians(220.0)),
                    "fz": -1.2,
                    "jam_nm": 0.022,
                },
            ]
            return cfg, events

        # Default: "train_dr" scaled smoothly by self.dr_level in [0, 1]
        lv = float(np.clip(self.dr_level, 0.0, 1.0))

        # Fluted handle: 25% smooth, 75% continuous groove depth in [0.5, 1.5] mm * lv
        if lv > 1e-6 and rng.random() < 0.75:
            groove_mm = float(rng.uniform(0.5, 1.5) * lv)
        else:
            groove_mm = 0.0
        init_yaw = float(rng.uniform(0.0, math.pi / 3.0)) if lv > 1e-6 else 0.0

        # Thread base torque load: log-uniform mixture covering 1.2 -> 30.0 mNm
        if lv > 1e-6:
            tau_hi = 0.0012 * ((0.030 / 0.0012) ** lv)
            u_mix = rng.random()
            if u_mix < 0.25:
                tau_base = float(rng.uniform(0.0012, min(0.0035, tau_hi)))
            else:
                tau_base = float(math.exp(rng.uniform(math.log(0.0012), math.log(max(0.00121, tau_hi)))))
        else:
            tau_base = 0.0012
        tau_ramp = float(rng.uniform(0.0, 0.0030) * lv)
        tau_ripple = float(rng.uniform(0.0, 0.15) * lv)
        tau_rphase = float(rng.uniform(0.0, 2.0 * math.pi))

        # Mounting offset: xy +/-2.5 mm, z in [-2.5, +4.0] mm, roll/pitch +/-2.0 deg
        mx = float(rng.uniform(-0.0025, 0.0025) * lv)
        my = float(rng.uniform(-0.0025, 0.0025) * lv)
        mz = float(rng.uniform(-0.0025, 0.0040) * lv)
        mr = float(rng.uniform(-2.0, 2.0) * lv)
        mp = float(rng.uniform(-2.0, 2.0) * lv)

        # Handle eccentricity 0..1.0 mm at random angle
        ecc_r = float(rng.uniform(0.0, 0.0010) * lv)
        ecc_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        ecc_xy = (ecc_r * math.cos(ecc_ang), ecc_r * math.sin(ecc_ang))

        # Friction: mu_pad in [0.85, 1.80] around 1.60; non-distal mu <= 1.0
        mu_lo = 1.60 - lv * (1.60 - 0.85)
        mu_hi = 1.60 + lv * (1.80 - 1.60)
        mu_pad = float(rng.uniform(mu_lo, mu_hi))
        nd_mu = float(min(1.00, rng.uniform(1.0 - 0.25 * lv, 1.00)))

        # Actuator PD & effort & latency & encoder noise
        kp_scale = float(rng.uniform(1.0 - 0.25 * lv, 1.0 + 0.15 * lv))
        kd_scale = float(rng.uniform(1.0 - 0.20 * lv, 1.0 + 0.20 * lv))
        effort_cap = float(rng.uniform(0.32 - 0.08 * lv, 0.32 + 0.04 * lv))
        delay_steps = int(1 if (lv >= 0.35 and rng.random() < 0.50 * lv) else 0)
        q_bias = rng.uniform(-math.radians(0.85), math.radians(0.85), size=20) * lv
        q_noise_std = math.radians(0.25) * lv
        qd_noise_std = 0.08 * lv

        cfg = {
            "groove_depth_mm": groove_mm,
            "init_yaw_rad": init_yaw,
            "tau_base_nm": tau_base,
            "tau_ramp_nm_per_rev": tau_ramp,
            "tau_ripple_frac": tau_ripple,
            "tau_ripple_phase": tau_rphase,
            "mount_xyz_m": (mx, my, mz),
            "mount_rpy_deg": (mr, mp, 0.0),
            "ecc_xy_m": ecc_xy,
            "mu_pad": mu_pad,
            "nd_mu": nd_mu,
            "kp_scale": kp_scale,
            "kd_scale": kd_scale,
            "effort_cap_nm": effort_cap,
            "delay_steps": delay_steps,
            "q_bias_rad": q_bias,
            "q_noise_std": q_noise_std,
            "qd_noise_std": qd_noise_std,
        }

        # Mid-episode Sudden Push / Jam Perturbations (every 2..4 s, 1..3 events)
        events: list[dict[str, float]] = []
        if lv > 1e-6:
            t_cur = float(rng.uniform(1.6, 3.2))
            while t_cur < (self.episode_seconds - 0.8) and len(events) < 3:
                # Lateral push F_xy in [0.8, 2.5] N, duration 0.08-0.25 s
                do_xy = rng.random() < 0.80
                fxy_mag = float(rng.uniform(0.8, 2.5) * lv) if do_xy else 0.0
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dur_xy = float(rng.uniform(0.08, 0.25))
                # Axial pull/push F_z in [-1.5, +1.2] N, duration 0.08-0.20 s
                do_z = rng.random() < 0.65
                fz_val = float(rng.uniform(-1.5, 1.2) * lv) if do_z else 0.0
                dur_z = float(rng.uniform(0.08, 0.20))
                # Sudden jam torque spike +10..+25 mNm, duration 0.20-0.50 s
                do_jam = rng.random() < 0.70
                jam_nm = float(rng.uniform(0.010, 0.025) * lv) if do_jam else 0.0
                dur_jam = float(rng.uniform(0.20, 0.50))
                if do_xy or do_z or do_jam:
                    events.append(
                        {
                            "t_start": t_cur,
                            "t_end_xy": t_cur + dur_xy,
                            "t_end_z": t_cur + dur_z,
                            "t_end_jam": t_cur + dur_jam,
                            "fx": fxy_mag * math.cos(ang),
                            "fy": fxy_mag * math.sin(ang),
                            "fz": fz_val,
                            "jam_nm": jam_nm,
                        }
                    )
                t_cur += float(rng.uniform(2.0, 4.0))

        return cfg, events

    def _apply_flute_and_eccentricity_inplace(self, groove_depth_mm: float, ecc_xy_m: tuple[float, float]) -> None:
        """Apply continuous fluted groove geometry & handle XY eccentricity directly to MjModel (zero XML recompile!)."""
        m = self.m
        # 1. Restore exact nominal handle sizes & positions
        for g in self.handle_geoms:
            m.geom_pos[g] = self.nom_handle_pos[g]
            m.geom_size[g] = self.nom_handle_size[g]
            m.geom_rbound[g] = float(self.nom_handle_size[g][0] + self.nom_handle_size[g][1]) + 0.002

        # 2. Apply fluted grooves identically to build_fluted_stress_xml
        if groove_depth_mm > 1e-6:
            d_m = groove_depth_mm / 1000.0
            r6_nom = float(self.nom_handle_size[self.gid_seg6][0])
            r7_nom = float(self.nom_handle_size[self.gid_seg7][0])
            m.geom_size[self.gid_seg6, 0] = max(0.008, r6_nom - d_m)
            m.geom_size[self.gid_seg7, 0] = max(0.008, r7_nom - d_m)
            m.geom_rbound[self.gid_seg6] = float(m.geom_size[self.gid_seg6, 0] + m.geom_size[self.gid_seg6, 1]) + 0.002
            m.geom_rbound[self.gid_seg7] = float(m.geom_size[self.gid_seg7, 0] + m.geom_size[self.gid_seg7, 1]) + 0.002
            r_rib = max(0.0016, d_m + 0.0006)
            r_ctr = r7_nom - r_rib
            for i, gid in enumerate(self.gid_ribs):
                ang = math.radians(30.0 + 60.0 * i)
                m.geom_pos[gid, 0] = r_ctr * math.cos(ang)
                m.geom_pos[gid, 1] = r_ctr * math.sin(ang)
                m.geom_pos[gid, 2] = 0.171
                m.geom_size[gid, 0] = r_rib
                m.geom_rbound[gid] = float(m.geom_size[gid, 0] + m.geom_size[gid, 1]) + 0.002

        # 3. Apply handle XY eccentricity across handle geoms
        ex, ey = float(ecc_xy_m[0]), float(ecc_xy_m[1])
        if abs(ex) > 1e-9 or abs(ey) > 1e-9:
            for g in self.handle_geoms:
                m.geom_pos[g, 0] += ex
                m.geom_pos[g, 1] += ey

        mujoco.mj_setConst(m, self.d)
        mujoco.mj_forward(m, self.d)

    def _active_perturbation_at(self, t_active_s: float) -> tuple[float, float, float, float, float]:
        """Return (fx, fy, fz, jam_nm, active_flag) at current active time t_active_s."""
        fx = fy = fz = jam = 0.0
        active = 0.0
        for ev in self.perturb_events:
            t0 = ev["t_start"]
            if t_active_s < t0:
                continue
            if t_active_s <= ev["t_end_xy"]:
                fx += ev["fx"]
                fy += ev["fy"]
                active = 1.0
            if t_active_s <= ev["t_end_z"]:
                fz += ev["fz"]
                active = 1.0
            if t_active_s <= ev["t_end_jam"]:
                jam += ev["jam_nm"]
                active = 1.0
        return fx, fy, fz, jam, active

    def _apply_thor_filter_and_zfol(self, q_raw_cmd: np.ndarray, k_ctrl: int) -> tuple[bool, bool, float]:
        """Exact V5.4b Thor 2-pole filter + pinky ease-in + Thor Z-descent follower."""
        sim = self.sim
        q_cmd = q_raw_cmd.copy()
        alpha_p = min(1.0, (k_ctrl + 1) / float(self.pinky_ramp_steps))
        q_cmd[16:20] = (1.0 - alpha_p) * self.q_pinky_init + alpha_p * q_raw_cmd[16:20]
        if q_cmd[16] < self.j16_floor:
            q_cmd[16] = self.j16_floor

        pos = clamp_rad_for_sdk2(q_cmd, urdf_lo20=self.lo20, urdf_hi20=self.hi20)
        b = sim._thor_filter_beta
        sim._cmd_stage1_q = sim._cmd_stage1_q + b * (pos - sim._cmd_stage1_q)
        y2 = sim.command + b * (sim._cmd_stage1_q - sim.command)
        dy_pre = y2 - sim.command
        max_step = sim._thor_filter_slew * CONTROL_DT
        max_d2 = sim._thor_filter_accel * (CONTROL_DT ** 2)
        dy_slew = np.clip(dy_pre, -max_step, max_step)
        slew_clipped = bool(np.any(np.abs(dy_pre[:16]) > max_step + 1e-9))
        dy_acc = np.clip(dy_slew, sim._cmd_prev_step_q - max_d2, sim._cmd_prev_step_q + max_d2)
        accel_clipped = bool(np.any(np.abs(dy_slew[:16] - dy_acc[:16]) > 1e-9))
        cand = sim.command + dy_acc
        cand[16] = max(float(cand[16]), math.radians(8.0))
        new_cmd = clamp_rad_for_sdk2(cand, urdf_lo20=self.lo20, urdf_hi20=self.hi20)
        sim._cmd_prev_step_q = new_cmd - sim.command
        sim.command = new_cmd
        self.q_cmd_pre_filt = pos

        # Exact Thor-aligned Z-descent follower
        if sim._active_z_descent_enabled:
            fz_up_f = max(0.0, float(sim._z_axial_force_n))
            fz_abs_f = float(abs(sim._z_axial_force_n))
            fp = sim.z_descent_pause_force_n
            if sim._z_descent_paused:
                if fz_up_f <= 0.75 * fp and fz_abs_f <= 0.85 * (fp + 0.5):
                    sim._z_descent_paused = False
            elif fz_up_f >= fp or fz_abs_f >= (fp + 0.5):
                sim._z_descent_paused = True

            if fz_up_f >= 1.35 * fp and sim._z_descent_mm > 0.0:
                relief_mm = min(0.10 * CONTROL_DT, sim._z_descent_mm)
                if relief_mm > 0.0:
                    sim._apply_palm_z_step(-relief_mm / 1000.0)
                    sim._z_descent_mm = max(0.0, sim._z_descent_mm - relief_mm)
                    sim._z_descent_relief_steps += 1
                sim._z_descent_pause_steps += 1
            elif sim._z_descent_paused:
                sim._z_descent_pause_steps += 1
            elif sim._z_descent_mm < sim.z_descent_max_stroke_mm:
                pitch_mm = sim.pitch * 1000.0
                v_nom = min(sim.z_descent_max_vel_mm_s, max(0.0, pitch_mm * sim._active_z_target_rpm / 60.0))
                f_soft = min(1.5, 0.50 * fp) if fp <= 3.5 else (0.50 * fp)
                comp_scale = (
                    max(0.0, 1.0 - (fz_up_f - f_soft) / (fp - f_soft))
                    if (fz_up_f > f_soft and fp > f_soft)
                    else 1.0
                )
                dz_mm = min(v_nom * comp_scale * CONTROL_DT, sim.z_descent_max_stroke_mm - sim._z_descent_mm)
                if dz_mm > 0.0:
                    sim._apply_palm_z_step(dz_mm / 1000.0)
                    sim._z_descent_mm += dz_mm

        err_max = float(np.max(np.abs(sim.command[:16] - pos[:16])))
        return slew_clipped, accel_clipped, err_max

    def _run_40_substeps(self, *, is_seat: bool) -> dict[str, Any]:
        """Run 40 x 2 kHz MuJoCo substeps with M4 self-lock, region-selective mu_pad, and sudden push/jam."""
        m, d = self.m, self.d
        sim = self.sim
        cfg = self.dr_cfg
        mu_pad = float(cfg["mu_pad"])
        tau_base = float(cfg["tau_base_nm"])
        tau_ramp = float(cfg["tau_ramp_nm_per_rev"])
        tau_ripple = float(cfg["tau_ripple_frac"])
        tau_rphase = float(cfg["tau_ripple_phase"])
        use_region_mu = abs(mu_pad - float(cfg["nd_mu"])) > 1e-4

        d.ctrl[:] = sim.command[sim._act_to_hand_idx]

        z_force_accum = 0.0
        step_fwd_rad = 0.0
        step_backspin_rad = 0.0
        step_fz_up_sum = 0.0
        step_fz_up_max = 0.0
        step_lift_sum = 0.0
        step_lift_max = 0.0
        step_tilt_sum = 0.0
        step_tilt_max = 0.0
        step_drift_sum = 0.0
        step_drift_max = 0.0
        step_fxy_sum = 0.0
        step_fxy_max = 0.0
        step_nd_max = 0.0
        step_dist_fn_tot = 0.0
        step_dist_fn_pad = 0.0
        step_slot_sum = np.zeros(6, dtype=np.float64)
        step_slot_max = np.zeros(6, dtype=np.float64)
        step_any_hand_subs = 0
        step_self_pen_min_mm = 20.0
        last_push = (0.0, 0.0, 0.0, 0.0, 0.0)

        t_active_base = float(self.active_step) * CONTROL_DT
        cf6 = self._cf6
        tbid = self.tbid
        scbid = self.scbid
        dof_st = self.dof_st
        q_st = self.q_st
        lead = self.lead
        screw_w = self.screw_weight_n
        k_lock = M4_SELF_LOCK_K_NM_PER_N
        dist_map = self.dist_geom_to_fi
        nd_map = self.nd_geom_to_slot
        slot_map = self.geom_to_slot
        all_hand = self.all_hand_geoms
        rubber_set = self.rubber_handle_geoms
        pad_clf = self.pad_clf
        f_body_ids = sim.finger_body_ids

        for s_idx in range(self.n_sub):
            d.xfrc_applied[:] = 0.0
            d.qfrc_applied[:] = 0.0

            # Sudden Push / Jam perturbation (active phase only!)
            if not is_seat and self.perturb_events:
                t_sub = t_active_base + s_idx * self.sim_dt
                pfx, pfy, pfz, pjam, pact = self._active_perturbation_at(t_sub)
                if pact > 0.5:
                    d.xfrc_applied[tbid, 0] = pfx
                    d.xfrc_applied[tbid, 1] = pfy
                    d.xfrc_applied[tbid, 2] = pfz
                last_push = (pfx, pfy, pfz, pjam, pact)
            else:
                pjam = 0.0

            # Exact M4 self-locking thread physics + tightening ramp + ripple + jam spike
            theta_now = float(d.qpos[q_st])
            turns_now = max(0.0, (theta_now - self.origin_theta) / (2.0 * math.pi))
            tau_var = tau_base + tau_ramp * turns_now
            if tau_ripple > 1e-9:
                tau_var *= max(0.5, 1.0 + tau_ripple * math.sin(6.0 * theta_now + tau_rphase))
            tau_eff = tau_var + pjam
            f_down_eff = screw_w + self.f_bit_down_prev
            d.qfrc_applied[dof_st] = -f_down_eff * lead
            m.dof_frictionloss[dof_st] = tau_eff + k_lock * f_down_eff

            # Step physics with strict region-selective mu_pad (priority=0 invariant!)
            if use_region_mu:
                mujoco.mj_step1(m, d)
                patched = False
                ncon_pre = int(d.ncon)
                for ci in range(ncon_pre):
                    g1, g2 = int(d.contact.geom[ci, 0]), int(d.contact.geom[ci, 1])
                    fi_d = -1
                    other_g = -1
                    if g1 in dist_map and dist_map[g1] < 4:
                        fi_d = dist_map[g1]
                        other_g = g2
                    elif g2 in dist_map and dist_map[g2] < 4:
                        fi_d = dist_map[g2]
                        other_g = g1
                    if fi_d >= 0 and other_g in rubber_set:
                        bid_f = int(f_body_ids[fi_d])
                        R_f = d.xmat[bid_f].reshape(3, 3)
                        pf_loc = R_f.T @ (d.contact.pos[ci] - d.xpos[bid_f])
                        # Fast bounding precheck before cKDTree query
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

            sim._update_tool_spin()

            # 2 kHz contact & force extraction
            f_bit_down_cur = 0.0
            fz_hand_on_tool = 0.0
            fxy_x = 0.0
            fxy_y = 0.0
            slot_fn = np.zeros(6, dtype=np.float64)
            sub_any_hand = False
            ncon = int(d.ncon)

            for ci in range(ncon):
                g1, g2 = int(d.contact.geom[ci, 0]), int(d.contact.geom[ci, 1])
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])

                # 2 kHz self-collision penetration check
                if not is_seat and (g1 in all_hand and g2 in all_hand):
                    if slot_map[g1] != slot_map[g2]:
                        cd_mm = float(d.contact.dist[ci]) * 1000.0
                        if cd_mm < step_self_pen_min_mm:
                            step_self_pen_min_mm = cd_mm

                # Bit-slot downward axial load on screw (for self-locking M4 thread)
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
                f_on_tool = f_w_1on2 if b2 == tbid else -f_w_1on2
                fz_hand_on_tool += float(f_on_tool[2])

                if is_seat:
                    continue

                slot_fn[slot] += fn_c
                fxy_x += float(f_on_tool[0])
                fxy_y += float(f_on_tool[1])
                if fn_c > 0.05:
                    sub_any_hand = True
                if other_g in nd_map or slot >= 4:
                    if fn_c > step_nd_max:
                        step_nd_max = fn_c

                # Soft-pad audit on active distal contacts (sampled every 4 substeps = 500 Hz during training for speed, full 2kHz during eval)
                if (
                    other_g in dist_map
                    and slot < 4
                    and fn_c > 0.05
                    and (self.eval_mode != "train_dr" or (s_idx & 3) == 0)
                ):
                    bid_f = int(f_body_ids[slot])
                    R_f = d.xmat[bid_f].reshape(3, 3)
                    pf_loc = R_f.T @ (d.contact.pos[ci] - d.xpos[bid_f])
                    n_1to2_w = R_c[0]
                    n_finger_out_w = n_1to2_w if b2 == tbid else -n_1to2_w
                    n_finger_out_loc = R_f.T @ n_finger_out_w
                    ok_pad, _, _ = pad_clf.is_soft_pad(slot, pf_loc, n_finger_out_loc)
                    step_dist_fn_tot += fn_c
                    if ok_pad:
                        step_dist_fn_pad += fn_c

            self.f_bit_down_prev = f_bit_down_cur
            z_force_accum += -fz_hand_on_tool

            theta_cur = float(d.qpos[q_st])
            if is_seat:
                self.origin_theta = theta_cur
                self.prev_theta_sub = theta_cur
                self.theta_hwm = theta_cur
                continue

            dth = theta_cur - self.prev_theta_sub
            self.prev_theta_sub = theta_cur
            if dth < 0.0:
                step_backspin_rad += -dth
            else:
                step_fwd_rad += dth

            if sub_any_hand:
                step_any_hand_subs += 1
            step_slot_sum += slot_fn
            np.maximum(step_slot_max, slot_fn, out=step_slot_max)

            # Track per-finger active means & peaks for episode stats
            for fi in range(4):
                fv = float(slot_fn[fi])
                if fv > 0.05:
                    self.ep_f4_active_sum[fi] += fv
                    self.ep_f4_active_cnt[fi] += 1
                if fv > self.ep_f4_max[fi]:
                    self.ep_f4_max[fi] = fv
            if self.eval_mode != "train_dr":
                self.ep_f4_sub_samples.append(slot_fn[:4].copy())

            fz_up = float(max(0.0, fz_hand_on_tool))
            step_fz_up_sum += fz_up
            if fz_up > step_fz_up_max:
                step_fz_up_max = fz_up

            fxy_n = math.hypot(fxy_x, fxy_y)
            step_fxy_sum += fxy_n
            if fxy_n > step_fxy_max:
                step_fxy_max = fxy_n

            t_axis = d.xmat[tbid].reshape(3, 3)[:, 2]
            tilt_deg = math.degrees(math.acos(float(np.clip(t_axis[2], -1.0, 1.0))))
            tip_err = sim.tip_slot_error_m()
            lift_mm = float(max(0.0, tip_err[2] * 1000.0))
            drift_mm = float(math.hypot(tip_err[0], tip_err[1]) * 1000.0)

            step_tilt_sum += tilt_deg
            if tilt_deg > step_tilt_max:
                step_tilt_max = tilt_deg
            step_lift_sum += lift_mm
            if lift_mm > step_lift_max:
                step_lift_max = lift_mm
            step_drift_sum += drift_mm
            if drift_mm > step_drift_max:
                step_drift_max = drift_mm

        sim._z_axial_force_n = z_force_accum / max(1, self.n_sub)
        sim.time += CONTROL_DT

        # Positive geometric clearance across all inter-finger + distal-to-palm pairs
        # (2 kHz contact penetration is ALWAYS checked every 0.5 ms above; positive gap checked at 25 Hz in train_dr, 50 Hz in eval)
        self_clear_min_mm = step_self_pen_min_mm
        if not is_seat and (self.eval_mode != "train_dr" or (self.active_step & 1) == 0):
            for ga, gb in self.self_pairs:
                sd_mm = float(mujoco.mj_geomDistance(m, d, ga, gb, 0.010, None)) * 1000.0
                if sd_mm < self_clear_min_mm:
                    self_clear_min_mm = sd_mm

        inv_n = 1.0 / max(1, self.n_sub)
        q_now = d.qpos[sim.native_hand_q].copy()
        dip_deg = np.rad2deg(q_now[[3, 7, 11, 15]])
        dip_max_deg = float(np.max(dip_deg))

        return {
            "dth_fwd": step_fwd_rad,
            "dth_backspin": step_backspin_rad,
            "dth_net": step_fwd_rad - step_backspin_rad,
            "fz_up_mean": step_fz_up_sum * inv_n,
            "fz_up_max": step_fz_up_max,
            "lift_mean_mm": step_lift_sum * inv_n,
            "lift_max_mm": step_lift_max,
            "tilt_mean_deg": step_tilt_sum * inv_n,
            "tilt_max_deg": step_tilt_max,
            "drift_mean_mm": step_drift_sum * inv_n,
            "drift_max_mm": step_drift_max,
            "fxy_mean_n": step_fxy_sum * inv_n,
            "fxy_max_n": step_fxy_max,
            "slot_mean_n": step_slot_sum * inv_n,
            "slot_max_n": step_slot_max,
            "nd_max_n": step_nd_max,
            "dist_fn_tot": step_dist_fn_tot,
            "dist_fn_pad": step_dist_fn_pad,
            "soft_pad_ratio": (step_dist_fn_pad / step_dist_fn_tot) if step_dist_fn_tot > 1e-6 else 1.0,
            "self_clear_min_mm": self_clear_min_mm,
            "dip_deg4": dip_deg,
            "dip_max_deg": dip_max_deg,
            "any_hand_contact_frac": step_any_hand_subs * inv_n,
            "last_push": last_push,
        }

    def _noisy_proprio(self) -> tuple[np.ndarray, np.ndarray]:
        """Pure onboard joint encoder measurement (with DR zero-offset & Gaussian noise)."""
        d = self.d
        q_raw = d.qpos[self.sim.native_hand_q].astype(np.float64)
        qd_raw = d.qvel[self.sim.native_hand_dof].astype(np.float64)
        cfg = self.dr_cfg
        q_m = q_raw + cfg["q_bias_rad"]
        if cfg["q_noise_std"] > 0.0:
            q_m = q_m + self.rng.normal(0.0, cfg["q_noise_std"], size=20)
        qd_m = qd_raw
        if cfg["qd_noise_std"] > 0.0:
            qd_m = qd_m + self.rng.normal(0.0, cfg["qd_noise_std"], size=20)
        return q_m, qd_m

    def build_actor_obs(self, q_m: np.ndarray, qd_m: np.ndarray, q_prev2: np.ndarray) -> np.ndarray:
        """Strictly pure-proprioception Actor obs (ZERO screw, tilt, force, DR, groove, or push/jam info!)."""
        prop152 = build_pure_proprio_obs(
            q_meas20=q_m,
            qd_meas20=qd_m,
            q_cmd20=self.sim.command,
            q_prev2_meas20=q_prev2,
            prev_act20=self.prev_act[:20],
            prev_prev_act20=self.prev_prev_act[:20],
            lo20=self.lo20,
            hi20=self.hi20,
            phi=float(self.phi),
            cadence_hz=float(self.ref.cadence_hz * self.phase_rate),
            ep_time_frac=float(self.active_step) / max(1.0, float(self.max_active_steps)),
            blend_alpha=min(1.0, float(self.active_step) / 10.0),
        )
        if not self.enable_phase_rate:
            return prop152
        q_ref_n = normalize_q20(self.q_ref_cur, self.lo20, self.hi20)
        q_minus_ref = np.clip((q_m - self.q_ref_cur) / 0.5, -5.0, 5.0)
        dphi_feats = np.array(
            [
                (self.phase_rate - 1.0) / 0.5,
                float(self.prev_act[20]),
                float(self.prev_prev_act[20]),
            ],
            dtype=np.float64,
        )
        obs = np.concatenate([prop152, q_ref_n, q_minus_ref, dphi_feats]).astype(np.float32)
        assert obs.shape == (self.policy_obs_dim,)
        return np.clip(obs, -20.0, 20.0)

    def _build_priv_obs(self, st: dict[str, Any]) -> np.ndarray:
        """64D Privileged Critic-only observation (screw, tool pose/vel, 2kHz contacts, DR params, sudden push/jam)."""
        d = self.d
        tbid = self.tbid
        tR = d.xmat[tbid].reshape(3, 3)
        t_axis = tR[:, 2]
        tip_err = self.sim.tip_slot_error_m()
        t_qvel = d.qvel[self.sim.tool_dof : self.sim.tool_dof + 6]  # 6D: linvel(3) + angvel(3)
        theta_rel = float(d.qpos[self.q_st] - self.origin_theta)
        theta_dot = float(d.qvel[self.dof_st])
        screw_z_mm = float((d.qpos[self.q_sz] - float(self.sim.zero_screw[0])) * 1000.0)
        cfg = self.dr_cfg
        pfx, pfy, pfz, pjam, pact = st.get("last_push", (0.0, 0.0, 0.0, 0.0, 0.0))
        slot_m = st.get("slot_mean_n", np.zeros(6))
        slot_p = st.get("slot_max_n", np.zeros(6))

        priv = np.array(
            [
                # Screw & tool kinematics (15)
                theta_rel / 10.0,
                theta_dot / 5.0,
                screw_z_mm / 10.0,
                float(t_axis[0]) * 5.0,
                float(t_axis[1]) * 5.0,
                float(st.get("tilt_max_deg", 0.0)) / 10.0,
                float(tip_err[0] * 1000.0) / 5.0,
                float(tip_err[1] * 1000.0) / 5.0,
                float(st.get("lift_max_mm", 0.0)) / 2.0,
                *np.clip(t_qvel[:3] / 0.2, -5.0, 5.0).tolist(),
                *np.clip(t_qvel[3:6] / 5.0, -5.0, 5.0).tolist(),
                # 2 kHz contact & safety metrics (20)
                *np.clip(slot_m / 4.0, 0.0, 5.0).tolist(),
                *np.clip(slot_p / 8.0, 0.0, 5.0).tolist(),
                float(st.get("fz_up_mean", 0.0)) / 2.0,
                float(st.get("fz_up_max", 0.0)) / 4.0,
                float(st.get("fxy_mean_n", 0.0)) / 4.0,
                float(st.get("fxy_max_n", 0.0)) / 8.0,
                float(st.get("nd_max_n", 0.0)) / 2.0,
                float(st.get("soft_pad_ratio", 1.0)),
                float(np.clip(st.get("self_clear_min_mm", 5.0) / 5.0, -2.0, 4.0)),
                float(st.get("dip_max_deg", 12.0)) / 20.0,
                # Current episode DR params (16)
                (float(cfg["mu_pad"]) - 1.3) / 0.5,
                float(cfg["nd_mu"]),
                math.log10(max(1e-4, float(cfg["tau_base_nm"])) / 0.0012),
                float(cfg["tau_ramp_nm_per_rev"]) / 0.003,
                float(cfg["groove_depth_mm"]) / 1.5,
                float(cfg["mount_xyz_m"][0]) / 0.0025,
                float(cfg["mount_xyz_m"][1]) / 0.0025,
                float(cfg["mount_xyz_m"][2]) / 0.0040,
                float(cfg["mount_rpy_deg"][0]) / 2.0,
                float(cfg["mount_rpy_deg"][1]) / 2.0,
                float(cfg["ecc_xy_m"][0]) / 0.0010,
                float(cfg["ecc_xy_m"][1]) / 0.0010,
                (float(cfg["kp_scale"]) - 1.0) / 0.25,
                (float(cfg["kd_scale"]) - 1.0) / 0.20,
                (float(cfg["effort_cap_nm"]) - 0.32) / 0.08,
                float(cfg["delay_steps"]),
                # Active sudden push / jam perturbation state (5) - CRITIC ONLY!
                pfx / 2.5,
                pfy / 2.5,
                pfz / 1.5,
                pjam / 0.025,
                pact,
                # Zfol & remaining progress state (8)
                float(self.sim._z_descent_mm) / 25.0,
                1.0 if self.sim._z_descent_paused else 0.0,
                float(self.sim._z_axial_force_n) / 3.0,
                float(st.get("dth_fwd", 0.0)) * 20.0,
                float(st.get("dth_backspin", 0.0)) * 20.0,
                float(st.get("any_hand_contact_frac", 1.0)),
                float(self.dr_level),
                float(self.phase_rate - 1.0),
            ],
            dtype=np.float32,
        )
        assert priv.shape == (PRIV_DIM,), f"priv shape {priv.shape} != {PRIV_DIM}"
        return np.clip(priv, -20.0, 20.0)

    def _assemble_obs(self, st: dict[str, Any]) -> np.ndarray:
        q_m, qd_m = self._noisy_proprio()
        self.q_hist.append(q_m.copy())
        q_prev2 = self.q_hist[0]
        actor = self.build_actor_obs(q_m, qd_m, q_prev2)
        priv = self._build_priv_obs(st)
        return np.concatenate([actor, priv]).astype(np.float32)

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self._reset_internal_state()
        cfg, events = self._sample_dr_and_perturbations()
        self.dr_cfg = cfg
        self.perturb_events = events

        # Reset sim & apply physics DR
        self.sim.reset(geom_spec=DELI_DL260002B_SPEC)
        self.sim.apply_tool_geometry_and_physics(
            DELI_DL260002B_SPEC,
            thread_friction_nm=float(cfg["tau_base_nm"]),
            pd_kp_scale=float(cfg["kp_scale"]),
            pd_kd_scale=float(cfg["kd_scale"]),
            effort_scale=float(cfg["effort_cap_nm"]) / 0.32,
            init_yaw_rad=float(cfg["init_yaw_rad"]),
            mount_offset_xyz_m=cfg["mount_xyz_m"],
            mount_rpy_deg=cfg["mount_rpy_deg"],
        )

        # Apply continuous fluted handle & handle eccentricity in-place
        self._apply_flute_and_eccentricity_inplace(float(cfg["groove_depth_mm"]), cfg["ecc_xy_m"])

        # STRICT DECOUPLING: geom_priority = 0 everywhere; non-distal mu <= 1.0!
        self.m.geom_priority[:] = 0
        nd_mu = float(cfg["nd_mu"])
        for fi in range(5):
            for g in self.sim.finger_geoms[fi]:
                self.m.geom_friction[int(g), 0] = nd_mu
        for g in self.palm_col_geoms:
            self.m.geom_friction[int(g), 0] = nd_mu

        self.sim.set_z_descent_active(True)
        self.sim.set_thor_command_filter(
            enabled=True,
            beta=THOR_BETA,
            slew_rad_s=THOR_SLEW_RAD_S,
            accel_rad_s2=THOR_ACCEL_RAD_S2,
        )

        # Exact smooth V5.4b seating sequence (zero residual during seating!)
        self.q_pinky_init = self.sim.command[16:20].copy()
        seat_blend = self.ref.make_seat_blend(self.sim.command, ramp_steps=12, power=1.0)
        for k_seat in range(len(seat_blend)):
            self._apply_thor_filter_and_zfol(seat_blend[k_seat], k_seat)
            self._run_40_substeps(is_seat=True)
            self.ctrl_step += 1

        # Initialize active driving state
        self.phi = 0.0
        self.phase_rate = 1.0
        self.q_ref_cur = self.ref.query_cycle_continuous(0.0)
        q_m0, _ = self._noisy_proprio()
        self.q_hist.clear()
        for _ in range(3):
            self.q_hist.append(q_m0.copy())
        # Note: pre-filling `delay_steps + 1` zeros with append-then-popleft imposes at least
        # 1 control tick (20 ms) queued-action delay even at delay_steps=0. Pre-deployment alignment
        # must verify this 1-tick queued-delay semantic against `deploy_real_screwdriver.py` (lines 807-814).
        self.act_queue.clear()
        for _ in range(int(cfg["delay_steps"]) + 1):
            self.act_queue.append(np.zeros(self.act_dim, dtype=np.float64))

        self.origin_theta = float(self.d.qpos[self.q_st])
        self.prev_theta_sub = self.origin_theta
        self.theta_hwm = self.origin_theta

        return self._assemble_obs({})

    def step(self, action: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_in = np.clip(np.asarray(action, dtype=np.float64).reshape(self.act_dim), -1.0, 1.0)
        if not np.isfinite(act_in).all():
            act_in = np.zeros(self.act_dim, dtype=np.float64)

        # Control latency FIFO: with `delay_steps + 1` initial entries, append-then-popleft executes
        # with 1 control tick (20 ms) delay at delay_steps=0 (2 ticks at delay_steps=1); verify alignment
        # against `deploy_real_screwdriver.py` before any real-hardware deployment.
        self.act_queue.append(act_in.copy())
        act_exec = self.act_queue.popleft()

        # 1. Update residual joint offset Delta_q (EMA smoothed)
        dq_act = act_exec[:20].copy()
        dq_act[16:20] *= self.pinky_residual_scale
        self.res_q = self.residual_alpha * self.res_q + self.residual_gain * dq_act
        self.res_q = np.clip(self.res_q, -self.residual_max_rad, self.residual_max_rad)
        if self.pinky_residual_scale == 0.0:
            self.res_q[16:20] = 0.0

        # 2. Query reference trajectory at current phase phi, then advance phase
        q_ref = self.ref.query_cycle_continuous(self.phi)
        self.q_ref_cur = q_ref

        if self.enable_phase_rate:
            u_phi = float(act_exec[20])
            if u_phi >= 0.0:
                target_rate = 1.0 + u_phi * (self.phase_rate_max - 1.0)
            else:
                target_rate = 1.0 + u_phi * (1.0 - self.phase_rate_min)
            self.phase_rate = (1.0 - self.phase_rate_ema) * self.phase_rate + self.phase_rate_ema * target_rate
            self.phase_rate = float(np.clip(self.phase_rate, self.phase_rate_min, self.phase_rate_max))
        else:
            self.phase_rate = 1.0

        q_cmd_raw = q_ref + self.res_q
        slew_clip, accel_clip, _ = self._apply_thor_filter_and_zfol(q_cmd_raw, self.ctrl_step)
        st = self._run_40_substeps(is_seat=False)

        self.ctrl_step += 1
        self.active_step += 1
        self.phi = (self.phi + self.phase_rate / float(self.ref.n_cyc)) % 1.0

        # Accumulate episode telemetry
        self.ep_fwd_rad += st["dth_fwd"]
        self.ep_backspin_rad += st["dth_backspin"]
        self.ep_fz_up_sum += st["fz_up_mean"]
        self.ep_fz_up_max = max(self.ep_fz_up_max, st["fz_up_max"])
        self.ep_lift_max_mm = max(self.ep_lift_max_mm, st["lift_max_mm"])
        self.ep_tilt_sum += st["tilt_mean_deg"]
        self.ep_tilt_max_deg = max(self.ep_tilt_max_deg, st["tilt_max_deg"])
        self.ep_drift_max_mm = max(self.ep_drift_max_mm, st["drift_max_mm"])
        self.ep_fxy_sum += st["fxy_mean_n"]
        self.ep_nd_max = max(self.ep_nd_max, st["nd_max_n"])
        self.ep_dist_fn_total += st["dist_fn_tot"]
        self.ep_dist_fn_pad += st["dist_fn_pad"]
        self.ep_self_clear_min_mm = min(self.ep_self_clear_min_mm, st["self_clear_min_mm"])
        self.ep_dip_max_deg = max(self.ep_dip_max_deg, st["dip_max_deg"])
        self.ep_slew_clips += int(slew_clip)
        self.ep_accel_clips += int(accel_clip)
        self.ep_active_subs += self.n_sub
        self.ep_phase_rate_sum += self.phase_rate

        # Track sudden push recovery telemetry
        t_act = float(self.active_step) * CONTROL_DT
        _, _, _, _, pact = st["last_push"]
        if pact > 0.5:
            self.ep_last_push_end_t = t_act
            self._push_recovering = True
            self._push_stable_cnt = 0
            self.ep_push_max_tilt_deg = max(self.ep_push_max_tilt_deg, st["tilt_max_deg"])
        elif self._push_recovering:
            self.ep_push_max_tilt_deg = max(self.ep_push_max_tilt_deg, st["tilt_max_deg"])
            if st["tilt_max_deg"] < 3.0 and st["lift_max_mm"] < 0.35:
                self._push_stable_cnt += 1
                if self._push_stable_cnt >= 5:
                    rec_s = max(0.0, t_act - self.ep_last_push_end_t - 4 * CONTROL_DT)
                    self.ep_push_recovery_s = max(self.ep_push_recovery_s, rec_s)
                    self._push_recovering = False
            else:
                self._push_stable_cnt = 0

        # Compute V5.5 reward
        rw = self.rw
        theta_cur = float(self.d.qpos[self.q_st])
        dth_hwm = max(0.0, theta_cur - self.theta_hwm)
        if theta_cur > self.theta_hwm:
            self.theta_hwm = theta_cur

        r_cw = rw["w_cw"] * (rw["w_hwm_frac"] * dth_hwm + (1.0 - rw["w_hwm_frac"]) * max(0.0, st["dth_net"]))
        p_bk = rw["w_backspin"] * st["dth_backspin"]

        # Strong upward force & pull-out penalties
        p_fz_up = (
            rw["w_fz_up_mean"] * st["fz_up_mean"]
            + rw["w_fz_up_peak"] * max(0.0, st["fz_up_max"] - 0.15)
            + rw["w_fz_up_sq"] * (st["fz_up_mean"] ** 2)
        )
        p_lift = (
            rw["w_lift"] * st["lift_max_mm"]
            + rw["w_lift_sq"] * (max(0.0, st["lift_max_mm"] - 0.30) ** 2)
        )

        # Keep screwdriver upright & centered (neutral)
        p_tilt = (
            rw["w_tilt"] * max(0.0, st["tilt_mean_deg"] - 0.30)
            + rw["w_tilt_sq"] * (st["tilt_max_deg"] ** 2)
        )
        p_drift = (
            rw["w_drift"] * st["drift_mean_mm"]
            + 0.40 * (max(0.0, st["drift_max_mm"] - 0.50) ** 2)
        )
        p_fxy = rw["w_fxy"] * st["fxy_mean_n"] + 0.05 * (max(0.0, st["fxy_max_n"] - 2.2) ** 2)

        # Gentle force control: anchor mean 0.8-1.5 N, hard discourage >4.5/5.0 N peak!
        f4_mean = st["slot_mean_n"][:4]
        f4_max = st["slot_max_n"][:4]
        over_m1 = np.maximum(0.0, f4_mean - 1.50)
        over_m2 = np.maximum(0.0, f4_mean - 1.80)
        over_p1 = np.maximum(0.0, f4_max - 4.50)
        over_p2 = np.maximum(0.0, f4_max - 5.00)
        p_force = float(
            rw["w_f_mean"] * np.sum(over_m1)
            + rw["w_f_mean_sq"] * np.sum(over_m2 ** 2)
            + rw["w_f_peak"] * np.sum(over_p1)
            + rw["w_f_peak_sq"] * np.sum(over_p2 ** 2)
        )

        # Safety guardrails
        p_nd = rw["w_nd"] * st["nd_max_n"] + (rw["w_nd_touch"] if st["nd_max_n"] > 0.05 else 0.0)
        p_pad = rw["w_pad"] * max(0.0, 0.99 - st["soft_pad_ratio"])
        p_clear = rw["w_clear"] * max(0.0, 0.40 - st["self_clear_min_mm"]) + rw["w_pen"] * max(0.0, -st["self_clear_min_mm"])
        dip4 = st["dip_deg4"]
        p_dip = float(
            rw["w_dip_soft"] * np.sum(np.maximum(0.0, dip4 - 15.0))
            + rw["w_dip_hard"] * np.sum(np.maximum(0.0, dip4 - 16.5) ** 2)
        )
        act_delta = act_in - self.prev_act
        p_act = float(
            rw["w_act_rate"] * np.dot(act_delta, act_delta)
            + rw["w_act_l2"] * np.dot(act_in, act_in)
            + rw["w_filter_clip"] * (int(slew_clip) + int(accel_clip))
        )
        r_alive = rw["w_alive"] if (st["lift_max_mm"] < 0.50 and st["tilt_max_deg"] < 4.5 and st["any_hand_contact_frac"] > 0.25) else -0.05

        reward = float(
            r_cw
            + r_alive
            - p_bk
            - p_fz_up
            - p_lift
            - p_tilt
            - p_drift
            - p_fxy
            - p_force
            - p_nd
            - p_pad
            - p_clear
            - p_dip
            - p_act
        )

        # Strict early termination on pull-out / drop / physics blowup
        max_any_f = float(np.max(st["slot_max_n"]))
        terminated = False
        if st["lift_max_mm"] > 1.50:
            terminated = True
            self.ep_drop_reason = f"lift={st['lift_max_mm']:.2f}mm"
        elif st["tilt_max_deg"] > 10.0:
            terminated = True
            self.ep_drop_reason = f"tilt={st['tilt_max_deg']:.2f}deg"
        elif st["drift_max_mm"] > 4.50:
            terminated = True
            self.ep_drop_reason = f"drift={st['drift_max_mm']:.2f}mm"
        elif max_any_f > 22.0:
            terminated = True
            self.ep_drop_reason = f"force={max_any_f:.1f}N"
        elif not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():
            terminated = True
            self.ep_drop_reason = "nan_state"

        if terminated:
            self.ep_dropped = True
            reward -= rw["drop_penalty"]

        truncated = (not terminated) and (self.active_step >= self.max_active_steps)

        # Update action history AFTER reward calculation
        self.prev_prev_act = self.prev_act.copy()
        self.prev_act = act_in.copy()

        obs = self._assemble_obs(st)
        if not np.isfinite(obs).all():
            obs = np.nan_to_num(obs, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)

        info: dict[str, Any] = {}
        if full_info or terminated or truncated:
            info = self.episode_summary()
        return obs, float(reward), bool(terminated), bool(truncated), info

    def episode_summary(self) -> dict[str, Any]:
        act_s = max(CONTROL_DT, float(self.active_step) * CONTROL_DT)
        net_rad = float(self.d.qpos[self.q_st] - self.origin_theta)
        net_turns = net_rad / (2.0 * math.pi)
        eff_rpm = (net_turns / act_s) * 60.0
        n_steps = max(1, self.active_step)
        mean_pr = self.ep_phase_rate_sum / n_steps
        n_cyc = max(1e-6, act_s * self.ref.cadence_hz * mean_pr)
        deg_per_cyc = math.degrees(net_rad) / n_cyc

        per_f_mean = [
            float(self.ep_f4_active_sum[fi] / max(1, self.ep_f4_active_cnt[fi])) if self.ep_f4_active_cnt[fi] > 0 else 0.0
            for fi in range(4)
        ]
        f4_active_mean = float(np.mean(per_f_mean))
        f4_peak = float(np.max(self.ep_f4_max))
        if self.ep_f4_sub_samples:
            arr = np.asarray(self.ep_f4_sub_samples, dtype=np.float64)
            per_f_p95 = [float(np.percentile(arr[:, fi], 95)) for fi in range(4)]
        else:
            per_f_p95 = [0.0, 0.0, 0.0, 0.0]
        f4_p95_max = float(max(per_f_p95))
        rpm_per_n = eff_rpm / max(0.15, f4_active_mean)
        soft_pad_pct = 100.0 * (self.ep_dist_fn_pad / self.ep_dist_fn_total) if self.ep_dist_fn_total > 1e-6 else 100.0

        return {
            "active_s": round(act_s, 3),
            "eff_rpm": round(eff_rpm, 3),
            "net_turns": round(net_turns, 4),
            "deg_per_cycle": round(deg_per_cyc, 2),
            "backspin_deg": round(math.degrees(self.ep_backspin_rad), 2),
            "fz_up_mean_n": round(self.ep_fz_up_sum / n_steps, 4),
            "fz_up_max_n": round(self.ep_fz_up_max, 4),
            "max_axial_lift_mm": round(self.ep_lift_max_mm, 4),
            "mean_tilt_deg": round(self.ep_tilt_sum / n_steps, 3),
            "max_tilt_deg": round(self.ep_tilt_max_deg, 3),
            "max_drift_mm": round(self.ep_drift_max_mm, 3),
            "fxy_mean_n": round(self.ep_fxy_sum / n_steps, 3),
            "f4_active_mean_n": round(f4_active_mean, 3),
            "f4_p95_max_n": round(f4_p95_max, 3),
            "f4_peak_n": round(f4_peak, 3),
            "per_finger_mean_n": [round(x, 3) for x in per_f_mean],
            "per_finger_p95_n": [round(x, 3) for x in per_f_p95],
            "per_finger_peak_n": [round(float(x), 3) for x in self.ep_f4_max],
            "rpm_per_n": round(rpm_per_n, 2),
            "non_distal_max_n": round(self.ep_nd_max, 4),
            "soft_pad_pct": round(soft_pad_pct, 2),
            "self_min_clear_mm": round(self.ep_self_clear_min_mm, 3),
            "dip_max_deg": round(self.ep_dip_max_deg, 2),
            "slew_clip_pct": round(100.0 * self.ep_slew_clips / n_steps, 2),
            "accel_clip_pct": round(100.0 * self.ep_accel_clips / n_steps, 2),
            "mean_phase_rate": round(mean_pr, 3),
            "dropped": bool(self.ep_dropped),
            "drop_reason": self.ep_drop_reason,
            "push_max_tilt_deg": round(self.ep_push_max_tilt_deg, 3),
            "push_recovery_s": round(self.ep_push_recovery_s, 3),
        }
