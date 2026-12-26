"""Asymmetric Actor-Critic Residual RL core for `A3.2_v1.2` + `SDK 2.0.0` PH2 screwdriver driving (2x2 matrix).

Strict zero-leakage & closed-loop-reference residual architecture:
  - `obs_modality == "no_tactile"` (default):
      * Actor sees `152D` 100% pure proprioception ONLY: noisy joint encoders `(q, qd)`, tracking error
        `(q_cmd - q_meas)`, commanded targets `q_cmd`, action history `(a_{t-1}, a_{t-2})`, 2-step encoder
        delta, phase oscillator clock synchronized to the periodic reference gait, and per-finger encoder RMS.
      * Critic sees `208D = [152D Actor | 56D Privileged]` during training ONLY.
  - `obs_modality == "with_tactile"`:
      * Actor sees `188D = [152D pure proprioception | 36D shared SDK 2.0.0 6-slot skin tactile proxy]` aligned
        to `kFunTouchData (0x04) / touch() / zeroTouch()` via `a32_knob_sim2real/tactile_proxy.py` with heavy
        calibration DR (gain `0.5..2.0x`, deadzone, zero-baseline drift, dead-slot + step dropout, saturation,
        latency, `NaN -> 0.0` + valid mask).
      * Critic sees `244D = [188D Actor | 56D Privileged]` during training ONLY.
  - Residual action over verified closed-loop periodic `PH2ReferenceTrajectory` (`seat_cmds`, `c0_cmds`, `cycle_cmds`)
    with 20-step smooth cosine seating blend from zero-penetration `q_init` (seating excluded from progress).
  - ZERO tool dimensions, mass, CoM, pose, `screw_z`, thread friction, or cam-out oracle EVER enter the Actor!
  - Monotonic anti-reward-hacking `PH2RewardTracker`:
      * High-water-mark CW screw turns (`best_screw_turns`) -> oscillating forward/backward earns 0 net progress!
      * `STEP_COST (0.025) > max_per_step_shaping (0.015)` -> hovering loses >= 0.01/step while 600-step timeout
        (`-14.0`) strictly beats early abort (`-25.0`), eliminating the zero-contact suicide trap!
      * `<= 4.0 N` gentle-force barrier + sustained over-force abort (`> 4.0 N` for >= 18 steps / 0.36 s or `> 28.0 N`).
      * Cam-out / tool-drop / over-force -> 100% revocation of all earned positive progress (`-earned - 25.0`).
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
)
from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv
from a32_ph2_screwdriver.scene_ph2 import (
    OOD_EVAL_BUCKETS,
    TOOL_DR_RANGES,
    ToolGeometrySpec,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TactileDRParams,
    TactileLatencyBuffer,
    TactileProxyConfig,
    VALID_MODALITIES,
    apply_tactile_dr,
    assemble_actor_observation,
    sample_tactile_dr_params,
    tactile_feature_dim_for_modality,
)

# Backwards-compatible aliases within package
OBS_MODALITY_NO_TACTILE = MODALITY_NO_TACTILE
OBS_MODALITY_WITH_TACTILE = MODALITY_WITH_TACTILE
VALID_OBS_MODALITIES = VALID_MODALITIES
TACTILE_FULL_SCALE_N: float = 4.0


def validate_obs_modality(obs_modality: str) -> str:
    tactile_feature_dim_for_modality(obs_modality)
    return str(obs_modality)


ACT_DIM: int = 20
POLICY_PROPRIO_DIM: int = 152  # 20*7 + 12 pure proprioception scalars
PRIV_OBS_DIM: int = 56         # tool pose/vel, screw/cam-out, true contacts, true DR tool dims & physics

BASE_FREQ_HZ: float = 0.633    # matches 79-step (1.58 s) periodic closed-loop reference cycle @ 50 Hz
CONTROL_DT: float = 0.02
BLEND_STEPS: int = 15          # 0.30 s smooth cosine blend-in
RESIDUAL_MAX_RAD: float = 0.35
RESIDUAL_ALPHA: float = 0.65
RESIDUAL_GAIN: float = 0.1225  # steady-state gain = 0.1225 / (1 - 0.65) = 0.35 rad

TARGET_NET_TURNS: float = 2.0
GENTLE_FORCE_LIMIT_N: float = 4.0
SUSTAINED_OVER_FORCE_STEPS: int = 18   # 0.36 s continuous > 4.0 N -> abort + revoke
HARD_OVER_FORCE_ABORT_N: float = 28.0  # > 28.0 N physics blowup -> immediate abort + revoke
CONTACT_LOSS_ABORT_STEPS: int = 25     # 0.50 s post-seat without hand-tool or bit-slot contact -> abort + revoke


class PH2ReferenceTrajectory:
    """Periodic closed-loop reference trajectory (`seat_cmds`, `c0_cmds`, `cycle_cmds`) for residual RL."""

    def __init__(
        self,
        q_home: np.ndarray,
        *,
        seat_cmds: np.ndarray | None = None,
        c0_cmds: np.ndarray | None = None,
        cycle_cmds: np.ndarray | None = None,
    ) -> None:
        self.q_home = np.asarray(q_home, dtype=np.float64).reshape(ACT_DIM).copy()
        self.has_cyclic_prior = cycle_cmds is not None and len(cycle_cmds) > 0
        if self.has_cyclic_prior:
            self.seat_cmds = np.asarray(seat_cmds, dtype=np.float64) if seat_cmds is not None else np.repeat(self.q_home[None, :], 20, axis=0)
            self.c0_cmds = np.asarray(c0_cmds, dtype=np.float64) if c0_cmds is not None else np.zeros((0, ACT_DIM), dtype=np.float64)
            self.cycle_cmds = np.asarray(cycle_cmds, dtype=np.float64)
        else:
            self.seat_cmds = np.zeros((0, ACT_DIM), dtype=np.float64)
            self.c0_cmds = np.zeros((0, ACT_DIM), dtype=np.float64)
            self.cycle_cmds = np.zeros((0, ACT_DIM), dtype=np.float64)
        self.n_seat = int(len(self.seat_cmds))
        self.n_c0 = int(len(self.c0_cmds))
        self.n_cyc = int(len(self.cycle_cmds))
        self.cadence_hz = (1.0 / (self.n_cyc * CONTROL_DT)) if self.n_cyc > 0 else BASE_FREQ_HZ

    @classmethod
    def load(cls, npz_path: Path | str, q_home: np.ndarray) -> "PH2ReferenceTrajectory":
        p = Path(npz_path)
        if not p.is_file():
            return cls(q_home)
        with np.load(p, allow_pickle=False) as z:
            return cls(
                q_home=q_home,
                seat_cmds=z["seat_cmds"].astype(np.float64),
                c0_cmds=z["c0_cmds"].astype(np.float64),
                cycle_cmds=z["cycle_cmds"].astype(np.float64),
            )

    def make_seat_blend(
        self,
        q_init_hand: np.ndarray,
        *,
        ramp_steps: int = 12,
        power: float = 1.0,
    ) -> np.ndarray:
        """Blend smoothly from zero-penetration `q_init_hand` into `seat_cmds` (eliminates large-handle seating snap!)."""
        if self.n_seat == 0:
            return np.zeros((0, ACT_DIM), dtype=np.float64)
        q0 = np.asarray(q_init_hand, dtype=np.float64).reshape(ACT_DIM)
        denom = float(max(1, min(int(ramp_steps), self.n_seat)))
        pwr = max(0.25, float(power))
        out = np.empty_like(self.seat_cmds)
        for k in range(self.n_seat):
            # Cosine blend over first `ramp_steps` steps of seating so oversized handles close gently without slams.
            u = min(1.0, float(k + 1) / denom)
            a = (0.5 - 0.5 * math.cos(math.pi * u)) ** pwr
            out[k] = (1.0 - a) * q0 + a * self.seat_cmds[k]
        return out

    def query(self, step_idx: int, seat_blend_cmds: np.ndarray | None = None) -> tuple[np.ndarray, float, bool]:
        """Return `(q_ref_20d, cyclic_phase_0_1, is_seating)` for step `step_idx >= 0`."""
        if not self.has_cyclic_prior:
            phi = (step_idx * BASE_FREQ_HZ * CONTROL_DT) % 1.0
            return self.q_home, phi, False
        if step_idx < self.n_seat:
            src = seat_blend_cmds if (seat_blend_cmds is not None and len(seat_blend_cmds) == self.n_seat) else self.seat_cmds
            return src[step_idx], 0.0, True
        k = step_idx - self.n_seat
        if k < self.n_c0:
            return self.c0_cmds[k], float(k) / float(max(1, self.n_c0)), False
        idx = (k - self.n_c0) % self.n_cyc
        return self.cycle_cmds[idx], float(idx) / float(self.n_cyc), False


def obs_dims_for_modality(obs_modality: str = OBS_MODALITY_NO_TACTILE) -> tuple[int, int, int]:
    """Return `(policy_obs_dim, priv_obs_dim, critic_obs_dim)` for `no_tactile` (152/56/208) or `with_tactile` (188/56/244)."""
    t_dim = tactile_feature_dim_for_modality(obs_modality)
    policy_dim = POLICY_PROPRIO_DIM + t_dim
    return policy_dim, PRIV_OBS_DIM, policy_dim + PRIV_OBS_DIM


def normalize_q20(q20: np.ndarray, lo20: np.ndarray, hi20: np.ndarray) -> np.ndarray:
    span = np.maximum(hi20 - lo20, 1e-6)
    return np.clip(2.0 * (q20 - lo20) / span - 1.0, -1.5, 1.5)


def compute_sdk2_ph2_target_20(
    act20: np.ndarray,
    *,
    q_home20: np.ndarray,
    res20_state: np.ndarray,
    urdf_lo20: np.ndarray,
    urdf_hi20: np.ndarray,
    step_idx: int,
    blend_steps: int = BLEND_STEPS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Map normalized 20D action `[-1, 1]` to smoothly blended, strictly SDK-2.0.0-valid 20D joint targets (rad)."""
    act = np.clip(np.asarray(act20, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    new_res = np.clip(RESIDUAL_ALPHA * res20_state + RESIDUAL_GAIN * act, -RESIDUAL_MAX_RAD, RESIDUAL_MAX_RAD)
    if blend_steps > 0 and step_idx < blend_steps:
        blend_alpha = 0.5 - 0.5 * math.cos(math.pi * (step_idx + 1) / float(blend_steps))
    else:
        blend_alpha = 1.0
    q_des = clamp_rad_for_sdk2(q_home20 + blend_alpha * new_res, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
    _ = rad_to_sdk2_deg(q_des, strict=True)
    return q_des, new_res, float(blend_alpha)


def build_pure_proprio_obs(
    *,
    q_meas20: np.ndarray,
    qd_meas20: np.ndarray,
    q_cmd20: np.ndarray,
    q_prev2_meas20: np.ndarray,
    prev_act20: np.ndarray,
    prev_prev_act20: np.ndarray,
    lo20: np.ndarray,
    hi20: np.ndarray,
    phi: float,
    cadence_hz: float,
    ep_time_frac: float,
    blend_alpha: float,
) -> np.ndarray:
    """Build strictly 152D pure-proprioception Actor obs (ZERO tool dims, mass, CoM, pose, screw_z, or cam-out!)."""
    q_n = normalize_q20(q_meas20, lo20, hi20)
    qd_n = np.clip(qd_meas20 / 6.0, -5.0, 5.0)
    q_err_raw = q_cmd20 - q_meas20
    q_err = np.clip(q_err_raw / 0.5, -5.0, 5.0)
    q_cmd_n = normalize_q20(q_cmd20, lo20, hi20)
    q_delta = np.clip((q_meas20 - q_prev2_meas20) / 0.3, -5.0, 5.0)
    finger_err_rms = np.array(
        [math.sqrt(float(np.mean(q_err_raw[4 * i : 4 * (i + 1)] ** 2))) / 0.25 for i in range(5)],
        dtype=np.float64,
    )
    scalars = np.array(
        [
            math.sin(2.0 * math.pi * phi),
            math.cos(2.0 * math.pi * phi),
            math.sin(4.0 * math.pi * phi),
            math.cos(4.0 * math.pi * phi),
            float(cadence_hz) / 2.0,
            float(np.clip(ep_time_frac, 0.0, 1.0)),
            float(np.clip(blend_alpha, 0.0, 1.0)),
            *np.clip(finger_err_rms, 0.0, 4.0).tolist(),
        ],
        dtype=np.float64,
    )
    prop = np.concatenate([q_n, qd_n, q_err, q_cmd_n, prev_act20, prev_prev_act20, q_delta, scalars])
    if prop.shape != (POLICY_PROPRIO_DIM,):
        raise ValueError(f"Expected POLICY_PROPRIO_DIM={POLICY_PROPRIO_DIM}, got {prop.shape}")
    return np.clip(prop, -20.0, 20.0).astype(np.float32)


class PH2RewardTracker:
    """Monotonic anti-reward-hacking reward tracker with <= 4.0 N barrier, no early-suicide trap & 100% revocation."""

    # STEP_COST (0.025) > max_step_shaping (0.015) -> hovering loses >= 0.01/step (never positive!),
    # while 600-step timeout (-14.0) strictly beats early suicide (-25.0) so agent NEVER drops tool to cut losses!
    STEP_COST: float = 0.025
    COMPLETION_BONUS: float = 55.0
    TIME_EFFICIENCY_BONUS: float = 15.0

    def __init__(
        self,
        target_turns: float = TARGET_NET_TURNS,
        *,
        gentle_force_shaping_scale: float = 0.0,
    ) -> None:
        self.target_turns = float(target_turns)
        if isinstance(gentle_force_shaping_scale, (bool, np.bool_)):
            raise ValueError(f"gentle_force_shaping_scale must be a non-bool finite float, got {gentle_force_shaping_scale!r}")
        gfs = float(gentle_force_shaping_scale)
        if not math.isfinite(gfs) or gfs < 0.0:
            raise ValueError(f"gentle_force_shaping_scale must be finite and >= 0.0, got {gentle_force_shaping_scale!r}")
        self.gentle_force_shaping_scale = gfs
        self.reset()

    def reset(self, *, init_screw_turns: float = 0.0) -> None:
        self.earned_pos_reward: float = 0.0
        self.best_screw_turns: float = float(init_screw_turns)
        self.prev_screw_turns: float = float(init_screw_turns)
        self.origin_screw_turns: float = float(init_screw_turns)
        self.total_steps: int = 0
        self.steps_le_4n: int = 0
        self.sustained_over_force_steps: int = 0
        self.contact_loss_steps: int = 0
        self.total_backward_turns: float = 0.0
        self.total_supported_turns: float = 0.0
        self.episode_max_force_n: float = 0.0

    def compute(
        self,
        *,
        screw_turns: float,
        supported_forward_turns: float,
        hand_tool_contacts: int,
        bit_slot_contacts: int,
        peak_finger_forces_n: np.ndarray,
        tool_tilt_deg: float,
        tip_xy_err_mm: float,
        tip_z_lift_mm: float,
        cam_out_detected: bool,
        thumb_opp_cos: float | None,
        act20: np.ndarray,
        prev_act20: np.ndarray,
        prev_prev_act20: np.ndarray,
        all_finite: bool,
        disable_bit_contacts: bool = False,
        is_seating: bool = False,
        is_last_step: bool = False,
        remaining_frac: float = 0.0,
    ) -> tuple[float, bool, bool, str]:
        """Return `(reward, terminated, succeeded, status_reason)`."""
        forces = np.asarray(peak_finger_forces_n, dtype=np.float64).reshape(5)
        a_cur = np.asarray(act20, dtype=np.float64).reshape(ACT_DIM)
        a_prev = np.asarray(prev_act20, dtype=np.float64).reshape(ACT_DIM)
        a_pprev = np.asarray(prev_prev_act20, dtype=np.float64).reshape(ACT_DIM)
        scalars_ok = all(
            math.isfinite(float(x))
            for x in (
                screw_turns,
                supported_forward_turns,
                tool_tilt_deg,
                tip_xy_err_mm,
                tip_z_lift_mm,
                remaining_frac,
            )
        ) and (thumb_opp_cos is None or math.isfinite(float(thumb_opp_cos)))
        inputs_finite = (
            bool(all_finite)
            and scalars_ok
            and bool(np.isfinite(forces).all())
            and bool(np.isfinite(a_cur).all())
            and bool(np.isfinite(a_prev).all())
            and bool(np.isfinite(a_pprev).all())
        )
        if not inputs_finite:
            revoked = -(self.earned_pos_reward + 25.0)
            self.earned_pos_reward = 0.0
            return float(revoked), True, False, "non_finite"

        max_f = float(np.max(forces))
        self.episode_max_force_n = max(self.episode_max_force_n, max_f)
        self.total_steps += 1
        if max_f <= GENTLE_FORCE_LIMIT_N:
            self.steps_le_4n += 1
            self.sustained_over_force_steps = 0
        elif not is_seating:
            self.sustained_over_force_steps += 1

        has_hand = hand_tool_contacts >= 1
        has_bit = True if disable_bit_contacts else (bit_slot_contacts >= 1)
        coupled = has_hand and has_bit
        if is_seating:
            self.contact_loss_steps = 0
        else:
            self.contact_loss_steps = 0 if coupled else (self.contact_loss_steps + 1)

        # 1. Strictly monotonic high-water-mark CW screw turns (seating rotation NEVER counts as learned progress!)
        if is_seating:
            self.origin_screw_turns = float(screw_turns)
            self.best_screw_turns = float(screw_turns)
            self.prev_screw_turns = float(screw_turns)
            bwd_turn = 0.0
            hwm_turn_gain = 0.0
        else:
            d_turn = float(screw_turns) - self.prev_screw_turns
            self.prev_screw_turns = float(screw_turns)
            bwd_turn = max(0.0, -d_turn)
            self.total_backward_turns += bwd_turn
            self.total_supported_turns += max(0.0, float(supported_forward_turns))

            hwm_turn_gain = 0.0
            if coupled and float(supported_forward_turns) > 0.0 and float(screw_turns) > self.best_screw_turns:
                hwm_turn_gain = min(float(screw_turns) - self.best_screw_turns, float(supported_forward_turns))
                self.best_screw_turns = float(screw_turns)

        force_ok = 1.0 if (coupled and max_f <= GENTLE_FORCE_LIMIT_N) else 0.0
        gfs = self.gentle_force_shaping_scale
        if gfs > 0.0:
            # Opt-in smooth gentle-force progress weighting: full 1.0x at <=4N, smooth exponential decay above 4N
            # down to a positive 0.35 floor so turning ALWAYS dominates hovering/abort while strongly preferring <=4N!
            w_blend = min(1.0, gfs)
            f_over = max(0.0, max_f - GENTLE_FORCE_LIMIT_N)
            smooth_mult = (0.35 + 0.65 * math.exp(-0.22 * f_over)) if coupled else 0.35
            base_mult = 0.60 + 0.40 * force_ok
            prog_mult = (1.0 - w_blend) * base_mult + w_blend * smooth_mult
            prog_rew = 80.0 * hwm_turn_gain * prog_mult
        else:
            prog_rew = 80.0 * hwm_turn_gain * (0.60 + 0.40 * force_ok)

        # 2. Bounded per-step shaping strictly < STEP_COST (max 0.015 < 0.025 -> hover loses >= 0.01/step,
        #    while full 600-step timeout (-14.0) stays strictly better than early abort (-25.0)!).
        opp_ok = 1.0 if (thumb_opp_cos is not None and float(thumb_opp_cos) < -0.30) else 0.0
        upright_ok = 1.0 if (tool_tilt_deg < 6.0 and tip_xy_err_mm < 1.5) else 0.0
        step_shaping = force_ok * (0.010 * opp_ok + 0.005 * upright_ok)

        # 3. Penalties: backward turn, <= 4.0 N gentle-force barrier, tilt/tip slip, action smoothness, step cost
        bwd_pen = 20.0 * bwd_turn
        exc_soft = np.maximum(0.0, forces - 3.5)
        exc_hard = np.maximum(0.0, forces - GENTLE_FORCE_LIMIT_N)
        base_force_pen = min(
            0.50,
            0.05 * float(np.sum(exc_soft)) + 0.04 * float(np.sum(np.minimum(exc_hard, 5.0) ** 2)),
        )
        if gfs > 0.0:
            # Smooth Stage-3 force shaping targeting maxF <= 6-8 N and >= 90% <= 4 N without inducing early abort:
            # adds gentle >3.0 N pre-barrier (exc_pre), quadratic >4.0 N excess (clamped per-finger at +8 N), and
            # linear >6.0 N peak-spike term, with total per-step force_pen bounded at min(4.0, ...) for stable critics.
            exc_pre = np.maximum(0.0, forces - 3.0)
            extra_pen = gfs * (
                0.04 * float(np.sum(exc_pre))
                + 0.08 * float(np.sum(np.minimum(exc_hard, 8.0) ** 2))
                + 0.25 * max(0.0, max_f - 6.0)
            )
            force_pen = min(4.0, base_force_pen + extra_pen)
        else:
            force_pen = base_force_pen
        tilt_pen = 0.03 * max(0.0, float(tool_tilt_deg) - 2.0) + 0.08 * max(0.0, float(tool_tilt_deg) - 8.0)
        tip_pen = 0.25 * max(0.0, float(tip_xy_err_mm) - 0.5) + 0.25 * max(0.0, float(tip_z_lift_mm) - 0.5)
        da = a_cur - a_prev
        dda = a_cur - 2.0 * a_prev + a_pprev
        smooth_pen = 0.012 * float(np.dot(da, da)) + 0.006 * float(np.dot(dda, dda))

        reward = prog_rew + step_shaping - self.STEP_COST - bwd_pen - force_pen - tilt_pen - tip_pen - smooth_pen
        if reward > 0.0:
            self.earned_pos_reward += reward

        # 4. Hard safety & failure checks -> 100% progress revocation + deterrent!
        fail_reason: str | None = None
        if max_f > HARD_OVER_FORCE_ABORT_N:
            fail_reason = f"hard_over_force_{max_f:.1f}N"
        elif (not is_seating) and self.sustained_over_force_steps >= SUSTAINED_OVER_FORCE_STEPS:
            fail_reason = f"sustained_over_force_{max_f:.1f}N"
        elif (not disable_bit_contacts) and cam_out_detected:
            fail_reason = "cam_out_or_tip_slip"
        elif (not is_seating) and self.contact_loss_steps >= CONTACT_LOSS_ABORT_STEPS:
            fail_reason = "tool_dropped_or_contact_lost"

        if fail_reason is not None:
            reward -= self.earned_pos_reward + 25.0
            self.earned_pos_reward = 0.0
            return float(reward), True, False, fail_reason

        # 5. Target-turns completion bonus (strictly dominates hovering/timeout!)
        net_best = self.best_screw_turns - self.origin_screw_turns
        if (not is_seating) and net_best >= self.target_turns:
            pct_le4 = float(self.steps_le_4n) / max(float(self.total_steps), 1.0)
            if self.gentle_force_shaping_scale > 0.0:
                peak_q = math.exp(-0.12 * max(0.0, self.episode_max_force_n - 5.0))
                w_blend = min(1.0, self.gentle_force_shaping_scale)
                qual = (1.0 - w_blend) * (0.4 + 0.6 * pct_le4) + w_blend * (0.25 + 0.45 * pct_le4 + 0.30 * peak_q)
            else:
                qual = 0.4 + 0.6 * pct_le4
            reward += self.COMPLETION_BONUS * qual + self.TIME_EFFICIENCY_BONUS * float(np.clip(remaining_frac, 0.0, 1.0)) * qual
            return float(reward), True, True, "target_turns_complete"

        if is_last_step:
            if net_best < 0.25:
                reward -= 0.5 * self.earned_pos_reward + 8.0
            return float(reward), False, False, "timeout"

        return float(reward), False, False, "running"


def sample_tool_dr(
    rng: np.random.Generator,
    dr_level: float,
    *,
    eval_bucket: str = "dr",
    enable_mount_rpy_dr: bool = False,
    enable_slew_pd_backlash_dr: bool = False,
    enable_contact_compliance_dr: bool = False,
    enable_multi_impulse_3d_pushes: bool = False,
    large_tail_prob: float = 0.0,
) -> tuple[ToolGeometrySpec, dict[str, Any]]:
    """Sample multi-size screwdriver geometry & physical DR parameters (or fixed OOD eval bucket)."""
    dr = float(np.clip(dr_level, 0.0, 1.5))
    if isinstance(large_tail_prob, (bool, np.bool_)):
        raise ValueError(f"large_tail_prob must be a non-bool finite float, got {large_tail_prob!r}")
    ltp = float(large_tail_prob)
    if not math.isfinite(ltp) or ltp < 0.0 or ltp > 0.8:
        raise ValueError(f"large_tail_prob must be finite in [0.0, 0.8], got {large_tail_prob!r}")
    r = TOOL_DR_RANGES

    if eval_bucket in OOD_EVAL_BUCKETS:
        geom = OOD_EVAL_BUCKETS[eval_bucket]
    elif dr <= 0.0:
        geom = OOD_EVAL_BUCKETS["nominal"]
    else:
        def interp_sample(bounds: list[float], nominal: float = 1.0) -> float:
            lo = nominal + (bounds[0] - nominal) * min(dr, 1.2)
            hi = nominal + (bounds[1] - nominal) * min(dr, 1.2)
            lo = max(bounds[0], min(lo, hi))
            hi = min(bounds[1], max(lo, hi))
            return float(rng.uniform(lo, hi))

        sample_large_tail = (ltp > 0.0) and (float(rng.random()) < ltp)
        if sample_large_tail:
            # Oversample the upper large-handle geometry/mass tail [1.18..1.30x] during Stage-3 polish.
            s_tail = min(dr, 1.0)

            def tail_sample(tail_bounds: tuple[float, float], full_bounds: list[float], nominal: float) -> float:
                lo = nominal + (tail_bounds[0] - nominal) * s_tail
                hi = nominal + (tail_bounds[1] - nominal) * s_tail
                lo = max(full_bounds[0], min(lo, hi))
                hi = min(full_bounds[1], max(lo, hi))
                return float(rng.uniform(lo, hi))

            geom = ToolGeometrySpec(
                handle_diam_scale=tail_sample((1.18, 1.30), r["handle_diam_scale"], 1.0),
                handle_len_scale=tail_sample((1.10, 1.25), r["handle_len_scale"], 1.0),
                shaft_diam_scale=tail_sample((1.15, 1.35), r["shaft_diam_scale"], 1.0),
                shaft_len_scale=tail_sample((1.15, 1.35), r["shaft_len_scale"], 1.0),
                tool_mass_kg=tail_sample((0.095, 0.125), r["tool_mass_kg"], 0.065),
                com_z_offset_m=tail_sample((0.005, 0.025), r["com_z_offset_m"], 0.0),
                com_xy_offset_m=(
                    interp_sample(r["com_xy_offset_m"], 0.0),
                    interp_sample(r["com_xy_offset_m"], 0.0),
                ),
                bucket_name="dr_large_tail",
            )
        else:
            geom = ToolGeometrySpec(
                handle_diam_scale=interp_sample(r["handle_diam_scale"], 1.0),
                handle_len_scale=interp_sample(r["handle_len_scale"], 1.0),
                shaft_diam_scale=interp_sample(r["shaft_diam_scale"], 1.0),
                shaft_len_scale=interp_sample(r["shaft_len_scale"], 1.0),
                tool_mass_kg=interp_sample(r["tool_mass_kg"], 0.065),
                com_z_offset_m=interp_sample(r["com_z_offset_m"], 0.0),
                com_xy_offset_m=(
                    interp_sample(r["com_xy_offset_m"], 0.0),
                    interp_sample(r["com_xy_offset_m"], 0.0),
                ),
                bucket_name="dr",
            )

    if dr <= 0.0:
        phys = {
            "handle_mu": 1.1,
            "shaft_mu": 0.35,
            "hand_mu": 1.1,
            "thread_friction_nm": 0.0012,
            "thread_damping_nm_s": 5.0e-5,
            "pd_kp_scale": 1.0,
            "pd_kd_scale": 1.0,
            "effort_scale": 1.0,
            "init_yaw_rad": 0.0,
            "mount_offset_xyz_m": (0.0, 0.0, 0.0),
            "act_latency_steps": 0,
            "obs_latency_steps": 0,
            "pushes": [],
        }
    else:
        def u_dr(bounds: list[float], nom: float) -> float:
            s = min(dr, 1.0)
            lo = nom + (bounds[0] - nom) * s
            hi = nom + (bounds[1] - nom) * s
            return float(rng.uniform(min(lo, hi), max(lo, hi)))

        p2 = min(0.25, 0.20 * dr)
        p1 = min(0.45, 0.45 * dr)
        act_lat = int(rng.choice([0, 1, 2], p=[max(0.0, 1.0 - p1 - p2), p1, p2]))
        obs_lat = int(rng.choice([0, 1], p=[max(0.0, 1.0 - min(0.45, 0.45 * dr)), min(0.45, 0.45 * dr)]))

        phys = {
            "handle_mu": u_dr(r["handle_mu"], 1.1),
            "shaft_mu": u_dr(r["shaft_mu"], 0.35),
            "hand_mu": u_dr(r["hand_mu"], 1.1),
            "thread_friction_nm": u_dr(r["thread_friction_nm"], 0.0012),
            "thread_damping_nm_s": u_dr(r["thread_damping_nm_s"], 5.0e-5),
            "pd_kp_scale": u_dr(r["pd_gain_scale"], 1.0),
            "pd_kd_scale": u_dr(r["pd_gain_scale"], 1.0),
            "effort_scale": u_dr(r["effort_scale"], 1.0),
            "init_yaw_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
            "mount_offset_xyz_m": (
                u_dr(r["hand_mount_xy_err_m"], 0.0),
                u_dr(r["hand_mount_xy_err_m"], 0.0),
                u_dr(r["hand_mount_z_err_m"], 0.0),
            ),
            "act_latency_steps": act_lat,
            "obs_latency_steps": obs_lat,
            "pushes": [
                {
                    "start_k": int(rng.integers(45, 160)),
                    "end_k": 0,  # filled below
                    "fx": float(rng.uniform(-0.35, 0.35) * dr),
                    "fy": float(rng.uniform(-0.35, 0.35) * dr),
                }
            ],
        }
        phys["pushes"][0]["end_k"] = phys["pushes"][0]["start_k"] + 6

        # Opt-in extended robustness/DR hooks (disabled by default so baseline RNG sequence & running jobs are untouched).
        if enable_mount_rpy_dr:
            s_rpy = min(dr, 1.2)
            phys["mount_rpy_deg"] = (
                float(rng.uniform(-2.5, 2.5) * s_rpy),
                float(rng.uniform(-2.5, 2.5) * s_rpy),
                float(rng.uniform(-4.0, 4.0) * s_rpy),
            )
        if enable_slew_pd_backlash_dr:
            s_dr = min(dr, 1.2)
            phys["slew_rate_scale"] = float(np.clip(1.0 + s_dr * rng.uniform(-0.25, 0.25), 0.65, 1.40))
            phys["per_joint_kp_scale"] = np.clip(
                1.0 + s_dr * rng.uniform(-0.12, 0.12, size=ACT_DIM), 0.75, 1.25
            ).tolist()
            phys["per_joint_kd_scale"] = np.clip(
                1.0 + s_dr * rng.uniform(-0.12, 0.12, size=ACT_DIM), 0.75, 1.25
            ).tolist()
            phys["joint_backlash_rad"] = rng.uniform(0.0, 0.015 * s_dr, size=ACT_DIM).tolist()
        if enable_contact_compliance_dr:
            s_dr = min(dr, 1.2)
            phys["contact_solref_timeconst_scale"] = float(np.clip(1.0 + s_dr * rng.uniform(-0.45, 0.85), 0.45, 2.20))
            phys["contact_solref_dampratio_scale"] = float(np.clip(1.0 + s_dr * rng.uniform(-0.20, 0.35), 0.65, 1.60))
        if enable_multi_impulse_3d_pushes:
            s_dr = min(dr, 1.2)
            n_imp = int(rng.integers(2, 5))
            w_pushes = []
            for idx_p in range(n_imp):
                lo_k = 40 + idx_p * 100
                hi_k = min(480, lo_k + 80)
                sk = int(rng.integers(lo_k, max(lo_k + 1, hi_k)))
                dur = int(rng.integers(4, 9))
                w_pushes.append({
                    "start_k": sk,
                    "end_k": sk + dur,
                    "wrench6": [
                        float(rng.uniform(-0.35, 0.35) * s_dr),
                        float(rng.uniform(-0.35, 0.35) * s_dr),
                        float(rng.uniform(-0.25, 0.25) * s_dr),
                        float(rng.uniform(-0.005, 0.005) * s_dr),
                        float(rng.uniform(-0.005, 0.005) * s_dr),
                        float(rng.uniform(-0.004, 0.004) * s_dr),
                    ],
                })
            phys["pushes_3d_torque"] = w_pushes

    return geom, phys


class A32PH2RLEnv:
    """Single-instance Newton 1.9 / SolverMuJoCo Asymmetric Actor-Critic RL env for PH2 screwdriver driving."""

    def __init__(
        self,
        scene_meta_path: Path | str,
        *,
        obs_modality: str = OBS_MODALITY_NO_TACTILE,
        episode_seconds: float = 12.0,
        dr_level: float = 0.0,
        eval_bucket: str = "dr",
        disable_bit_contacts: bool = False,
        enable_mount_rpy_dr: bool = False,
        enable_slew_pd_backlash_dr: bool = False,
        enable_contact_compliance_dr: bool = False,
        enable_multi_impulse_3d_pushes: bool = False,
        gentle_force_shaping_scale: float = 0.0,
        large_tail_prob: float = 0.0,
    ):
        self.meta_path = Path(scene_meta_path)
        self.meta = json.loads(self.meta_path.read_text())
        self.obs_modality = validate_obs_modality(obs_modality)
        self.policy_obs_dim, self.priv_obs_dim, self.critic_obs_dim = obs_dims_for_modality(self.obs_modality)
        self.hand_side = str(self.meta["hand_side"])
        self.episode_seconds = float(episode_seconds)
        self.dr_level = float(dr_level)
        self.eval_bucket = str(eval_bucket)
        self.disable_bit_contacts = bool(disable_bit_contacts)
        self.enable_mount_rpy_dr = bool(enable_mount_rpy_dr)
        self.enable_slew_pd_backlash_dr = bool(enable_slew_pd_backlash_dr)
        self.enable_contact_compliance_dr = bool(enable_contact_compliance_dr)
        self.enable_multi_impulse_3d_pushes = bool(enable_multi_impulse_3d_pushes)
        if isinstance(gentle_force_shaping_scale, (bool, np.bool_)):
            raise ValueError(f"gentle_force_shaping_scale must be a non-bool finite float, got {gentle_force_shaping_scale!r}")
        if isinstance(large_tail_prob, (bool, np.bool_)):
            raise ValueError(f"large_tail_prob must be a non-bool finite float, got {large_tail_prob!r}")
        self.gentle_force_shaping_scale = float(gentle_force_shaping_scale)
        self.large_tail_prob = float(large_tail_prob)
        if not math.isfinite(self.gentle_force_shaping_scale) or self.gentle_force_shaping_scale < 0.0:
            raise ValueError(f"gentle_force_shaping_scale must be finite and >= 0.0, got {gentle_force_shaping_scale!r}")
        if not math.isfinite(self.large_tail_prob) or self.large_tail_prob < 0.0 or self.large_tail_prob > 0.8:
            raise ValueError(f"large_tail_prob must be finite in [0.0, 0.8], got {large_tail_prob!r}")

        self.q_home = np.asarray(self.meta["q_home_rad"], dtype=np.float64)
        ref_npz = self.meta.get("reference_cycle_npz")
        if ref_npz and Path(ref_npz).is_file():
            self.ref_traj = PH2ReferenceTrajectory.load(ref_npz, self.q_home)
        elif (self.meta_path.parent / "reference_cycle.npz").is_file():
            self.ref_traj = PH2ReferenceTrajectory.load(self.meta_path.parent / "reference_cycle.npz", self.q_home)
        else:
            self.ref_traj = PH2ReferenceTrajectory(self.q_home)
        self.seat_blend_ramp_steps = self.ref_traj.n_seat if self.hand_side == "right" else 12
        self.seat_blend_power = 1.0
        self.seat_blend_cmds = self.ref_traj.make_seat_blend(
            self.q_home,
            ramp_steps=self.seat_blend_ramp_steps,
            power=self.seat_blend_power,
        )

        self.sim = A32PH2ScrewdriverEnv(
            self.meta["scene_xml"],
            self.q_home,
            self.meta["physics"],
            scene_meta=self.meta,
        )
        self.dt = self.sim.dt
        self.max_steps = int(round(self.episode_seconds / self.dt))
        self.lo20 = np.maximum(self.sim.hand.limits[:, 0], SDK2_SAFE_LOWER_RAD_20)
        self.hi20 = np.minimum(self.sim.hand.limits[:, 1], SDK2_SAFE_UPPER_RAD_20)

        self.rng = np.random.default_rng(0)
        self.tactile_cfg = TactileProxyConfig()
        self.tactile_dr_params = TactileDRParams.nominal()
        self.tactile_buf = TactileLatencyBuffer(max_delay_steps=8)
        self.reward_tracker = PH2RewardTracker(gentle_force_shaping_scale=self.gentle_force_shaping_scale)

        self.steps = 0
        self.phi = 0.0
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.q_cmd20 = self.q_home.copy()
        self.q_bias20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.act_delay_steps = 0
        self.obs_delay_steps = 0
        self.act_queue: deque[np.ndarray] = deque()
        self.obs_meas_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.q_hist: deque[np.ndarray] = deque(maxlen=3)
        self.geom_spec = ToolGeometrySpec()
        self.phys_dr: dict[str, Any] = {}
        self.dr_info: dict[str, Any] = {}
        self._last_raw: dict[str, Any] = {}
        self.max_finger_force_n = 0.0
        self.max_tilt_deg = 0.0
        self.max_tip_xy_mm = 0.0

    def _noisy_proprio(self, raw: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        q20 = np.asarray(raw["joint_position_rad"], dtype=np.float64)
        qd20 = np.asarray(raw["joint_velocity_rad_s"], dtype=np.float64)
        if self.dr_level > 0.0:
            q20 = q20 + self.q_bias20 + self.rng.normal(0.0, TOOL_DR_RANGES["encoder_noise_std_rad"] * self.dr_level, size=20)
            qd20 = qd20 + self.rng.normal(0.0, TOOL_DR_RANGES["velocity_noise_std_rad_s"] * self.dr_level, size=20)
        return q20, qd20

    def _priv_obs(self, raw: dict[str, Any], active_push: tuple[float, float]) -> np.ndarray:
        """56D privileged Critic-only state (strictly sliced out before Actor!)."""
        tool_pose = np.asarray(raw["tool_pose_wxyz"], dtype=np.float64)
        palm_pos = np.asarray(raw["palm_pos_m"], dtype=np.float64)
        tool_axis = np.asarray(raw["tool_axis_world"], dtype=np.float64)
        handle_center_w = tool_pose[:3] + tool_axis * self.geom_spec.handle_center_z_m
        rel_pos = (handle_center_w - palm_pos) / 0.25
        tool_vel = np.asarray(raw["tool_vel_6d"], dtype=np.float64)
        lin_v = np.clip(tool_vel[:3] / 0.5, -5.0, 5.0)
        ang_v = np.clip(tool_vel[3:] / 5.0, -5.0, 5.0)

        tip_err = np.asarray(raw["tip_slot_error_m"], dtype=np.float64)
        screw_feats = np.array(
            [
                float(raw["screw_turns"]) / 5.0,
                float(raw["screw_depth_m"]) * 100.0,
                float(raw["screw_qd_rad_s"]) / 5.0,
                tip_err[0] * 200.0,
                tip_err[1] * 200.0,
                tip_err[2] * 200.0,
                math.radians(float(raw["tool_tilt_deg"])) / math.pi,
                1.0 if raw["bit_slot_contacts"] > 0 else 0.0,
                float(raw["bit_slot_torque_nm"]) * 100.0,
                1.0 if raw["cam_out_detected"] else 0.0,
            ],
            dtype=np.float64,
        )

        f5 = np.asarray(raw["peak_finger_forces_n"], dtype=np.float64)
        c5 = (f5 > 0.05).astype(np.float64)
        opp = raw.get("thumb_opposition_cosine")
        opp_val = float(opp) if opp is not None else 0.0
        contact_feats = np.concatenate(
            [
                np.clip(f5 / 5.0, 0.0, 4.0),
                c5,
                np.array([opp_val, min(4.0, float(raw["hand_tool_normal_force_n"]) / 10.0)], dtype=np.float64),
            ]
        )

        m_off = self.phys_dr.get("mount_offset_xyz_m", (0.0, 0.0, 0.0))
        dr_feats = np.array(
            [
                self.geom_spec.handle_diam_scale - 1.0,
                self.geom_spec.handle_len_scale - 1.0,
                self.geom_spec.shaft_diam_scale - 1.0,
                self.geom_spec.shaft_len_scale - 1.0,
                (self.geom_spec.tool_mass_kg - 0.065) / 0.060,
                self.geom_spec.com_z_offset_m / 0.025,
                self.phys_dr.get("handle_mu", 1.1) - 1.0,
                self.phys_dr.get("shaft_mu", 0.35) - 0.35,
                self.phys_dr.get("hand_mu", 1.1) - 1.0,
                self.phys_dr.get("thread_friction_nm", 0.0012) * 200.0,
                self.phys_dr.get("pd_kp_scale", 1.0) - 1.0,
                self.phys_dr.get("pd_kd_scale", 1.0) - 1.0,
                self.phys_dr.get("effort_scale", 1.0) - 1.0,
                float(self.act_delay_steps) / 2.0,
                float(self.obs_delay_steps),
                float(m_off[0]) * 200.0,
                float(m_off[1]) * 200.0,
                float(m_off[2]) * 100.0,
            ],
            dtype=np.float64,
        )

        dist_feats = np.array(
            [
                float(active_push[0]),
                float(active_push[1]),
                1.0 if (abs(active_push[0]) + abs(active_push[1])) > 1e-6 else 0.0,
                max(0.0, float(self.max_steps - self.steps) / max(1.0, float(self.max_steps))),
            ],
            dtype=np.float64,
        )
        priv = np.concatenate([rel_pos, tool_axis, lin_v, ang_v, screw_feats, contact_feats, dr_feats, dist_feats])
        if priv.shape != (PRIV_OBS_DIM,):
            raise ValueError(f"Expected PRIV_OBS_DIM={PRIV_OBS_DIM}, got {priv.shape}")
        return np.clip(priv, -20.0, 20.0).astype(np.float32)

    def _build_obs(self, raw: dict[str, Any], active_push: tuple[float, float], blend_alpha: float) -> np.ndarray:
        q_cur, qd_cur = self._noisy_proprio(raw)
        self.obs_meas_queue.append((q_cur, qd_cur))
        if len(self.obs_meas_queue) > self.obs_delay_steps + 1:
            self.obs_meas_queue.popleft()
        q_m, qd_m = self.obs_meas_queue[0]
        self.q_hist.append(q_m.copy())
        q_prev2 = self.q_hist[0]

        proprio = build_pure_proprio_obs(
            q_meas20=q_m,
            qd_meas20=qd_m,
            q_cmd20=self.q_cmd20,
            q_prev2_meas20=q_prev2,
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            lo20=self.lo20,
            hi20=self.hi20,
            phi=self.phi,
            cadence_hz=self.ref_traj.cadence_hz,
            ep_time_frac=float(self.steps) / max(1.0, float(self.max_steps)),
            blend_alpha=blend_alpha,
        )
        if self.obs_modality == OBS_MODALITY_WITH_TACTILE:
            raw_f_norm = np.clip(
                np.asarray(raw["touch_slot_normal_n"], dtype=np.float64) / TACTILE_FULL_SCALE_N,
                0.0,
                1.0,
            )
            raw_uv = np.asarray(raw.get("touch_slot_centroid_uv", np.zeros((6, 2))), dtype=np.float64).reshape(6, 2)
            t_frame = apply_tactile_dr(
                raw_f_norm,
                dr_params=self.tactile_dr_params,
                config=self.tactile_cfg,
                raw_centroid_uv=raw_uv,
                elapsed_s=float(self.steps) * self.dt,
                latency_buffer=self.tactile_buf,
                rng=self.rng,
            )
            actor_obs = assemble_actor_observation(
                proprio,
                t_frame,
                modality=OBS_MODALITY_WITH_TACTILE,
                expected_proprio_dim=POLICY_PROPRIO_DIM,
            )
        else:
            actor_obs = assemble_actor_observation(
                proprio,
                None,
                modality=OBS_MODALITY_NO_TACTILE,
                expected_proprio_dim=POLICY_PROPRIO_DIM,
            )

        priv = self._priv_obs(raw, active_push)
        full = np.concatenate([actor_obs, priv])
        if full.shape != (self.critic_obs_dim,):
            raise ValueError(f"Expected critic_obs_dim={self.critic_obs_dim}, got {full.shape}")
        return full.astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        dr_level: float | None = None,
        eval_bucket: str | None = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        if dr_level is not None:
            self.dr_level = float(dr_level)
        if eval_bucket is not None:
            self.eval_bucket = str(eval_bucket)

        self.geom_spec, self.phys_dr = sample_tool_dr(
            self.rng,
            self.dr_level,
            eval_bucket=self.eval_bucket,
            enable_mount_rpy_dr=self.enable_mount_rpy_dr,
            enable_slew_pd_backlash_dr=self.enable_slew_pd_backlash_dr,
            enable_contact_compliance_dr=self.enable_contact_compliance_dr,
            enable_multi_impulse_3d_pushes=self.enable_multi_impulse_3d_pushes,
            large_tail_prob=self.large_tail_prob,
        )
        self.sim.reset(apply_geometry=False)
        clear_info = self.sim.apply_tool_geometry_and_physics(
            self.geom_spec,
            handle_mu=self.phys_dr["handle_mu"],
            shaft_mu=self.phys_dr["shaft_mu"],
            hand_mu=self.phys_dr["hand_mu"],
            thread_friction_nm=self.phys_dr["thread_friction_nm"],
            thread_damping_nm_s=self.phys_dr["thread_damping_nm_s"],
            pd_kp_scale=self.phys_dr["pd_kp_scale"],
            pd_kd_scale=self.phys_dr["pd_kd_scale"],
            effort_scale=self.phys_dr["effort_scale"],
            init_yaw_rad=self.phys_dr["init_yaw_rad"],
            mount_offset_xyz_m=self.phys_dr["mount_offset_xyz_m"],
            mount_rpy_deg=self.phys_dr.get("mount_rpy_deg", (0.0, 0.0, 0.0)),
            slew_rate_scale=self.phys_dr.get("slew_rate_scale", 1.0),
            per_joint_kp_scale=self.phys_dr.get("per_joint_kp_scale"),
            per_joint_kd_scale=self.phys_dr.get("per_joint_kd_scale"),
            joint_backlash_rad=self.phys_dr.get("joint_backlash_rad"),
            contact_solref_timeconst_scale=self.phys_dr.get("contact_solref_timeconst_scale", 1.0),
            contact_solref_dampratio_scale=self.phys_dr.get("contact_solref_dampratio_scale", 1.0),
            disable_bit_contacts=self.disable_bit_contacts,
        )
        self.tactile_buf.reset()
        if self.obs_modality == OBS_MODALITY_WITH_TACTILE:
            self.tactile_dr_params = sample_tactile_dr_params(self.tactile_cfg, self.rng, dr_scale=self.dr_level)
            tactile_summary = self.tactile_dr_params.to_dict()
        else:
            self.tactile_dr_params = TactileDRParams.nominal()
            tactile_summary = {}

        self.steps = 0
        self.phi = 0.0
        self.res20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_prev_act20 = np.zeros(ACT_DIM, dtype=np.float64)
        self.q_cmd20 = self.sim.command.copy()
        self.seat_blend_cmds = self.ref_traj.make_seat_blend(
            self.q_cmd20,
            ramp_steps=self.seat_blend_ramp_steps,
            power=self.seat_blend_power,
        )
        self.q_bias20 = (
            self.rng.normal(0.0, TOOL_DR_RANGES["encoder_bias_std_rad"] * self.dr_level, size=ACT_DIM)
            if self.dr_level > 0.0
            else np.zeros(ACT_DIM, dtype=np.float64)
        )
        self.act_delay_steps = int(self.phys_dr["act_latency_steps"])
        self.obs_delay_steps = int(self.phys_dr["obs_latency_steps"])
        self.act_queue = deque([self.q_cmd20.copy() for _ in range(self.act_delay_steps + 1)])

        raw = self.sim.observe()
        self._last_raw = raw
        q0, qd0 = self._noisy_proprio(raw)
        self.obs_meas_queue = deque([(q0.copy(), qd0.copy()) for _ in range(self.obs_delay_steps + 1)])
        self.q_hist = deque([q0.copy(), q0.copy(), q0.copy()], maxlen=3)
        self.reward_tracker.reset(init_screw_turns=float(raw["screw_turns"]))
        self.max_finger_force_n = 0.0
        self.max_tilt_deg = float(raw["tool_tilt_deg"])
        self.max_tip_xy_mm = float(raw["tip_xy_err_mm"])

        self.dr_info = {
            "hand_side": self.hand_side,
            "obs_modality": self.obs_modality,
            "dr_level": self.dr_level,
            "eval_bucket": self.eval_bucket,
            "tool_geometry": self.geom_spec.to_dict(),
            "clear_info": clear_info,
            "tactile_dr": tactile_summary,
            "extended_dr_flags": {
                "mount_rpy_dr": self.enable_mount_rpy_dr,
                "slew_pd_backlash_dr": self.enable_slew_pd_backlash_dr,
                "contact_compliance_dr": self.enable_contact_compliance_dr,
                "multi_impulse_3d_pushes": self.enable_multi_impulse_3d_pushes,
                "gentle_force_shaping_scale": self.gentle_force_shaping_scale,
                "large_tail_prob": self.large_tail_prob,
            },
        }
        return self._build_obs(raw, (0.0, 0.0), blend_alpha=0.0)

    def step(self, action: np.ndarray, *, full_info: bool = False) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        q_ref, phi_now, is_seating = self.ref_traj.query(self.steps, self.seat_blend_cmds)
        q_des, self.res20, blend_alpha = compute_sdk2_ph2_target_20(
            act,
            q_home20=q_ref,
            res20_state=self.res20,
            urdf_lo20=self.sim.hand.limits[:, 0],
            urdf_hi20=self.sim.hand.limits[:, 1],
            step_idx=self.steps,
        )
        self.act_queue.append(q_des.copy())
        if len(self.act_queue) > self.act_delay_steps + 1:
            self.act_queue.popleft()
        q_apply = self.act_queue[0]

        fx, fy = 0.0, 0.0
        for pe in self.phys_dr.get("pushes", []):
            if pe["start_k"] <= self.steps < pe["end_k"]:
                fx += float(pe["fx"])
                fy += float(pe["fy"])

        ext_w6: tuple[float, float, float, float, float, float] | None = None
        w3d_list = self.phys_dr.get("pushes_3d_torque", [])
        if w3d_list:
            w_acc = np.zeros(6, dtype=np.float64)
            any_3d = False
            for pe3 in w3d_list:
                if pe3["start_k"] <= self.steps < pe3["end_k"]:
                    w_acc += np.asarray(pe3["wrench6"], dtype=np.float64)
                    any_3d = True
            if any_3d:
                ext_w6 = tuple(float(v) for v in w_acc)
                fx += float(w_acc[0])
                fy += float(w_acc[1])

        raw = self.sim.step(
            q_apply,
            external_tool_xy_force_n=(fx, fy) if ext_w6 is None else (
                fx - ext_w6[0],
                fy - ext_w6[1],
            ),
            external_tool_wrench_6d=ext_w6,
        )
        self._last_raw = raw
        self.steps += 1
        _, self.phi, _ = self.ref_traj.query(self.steps, self.seat_blend_cmds)

        f5 = np.asarray(raw["peak_finger_forces_n"], dtype=np.float64)
        self.max_finger_force_n = max(self.max_finger_force_n, float(np.max(f5)))
        self.max_tilt_deg = max(self.max_tilt_deg, float(raw["tool_tilt_deg"]))
        self.max_tip_xy_mm = max(self.max_tip_xy_mm, float(raw["tip_xy_err_mm"]))

        is_last = self.steps >= self.max_steps
        rem_frac = max(0.0, float(self.max_steps - self.steps) / max(1.0, float(self.max_steps)))
        all_finite = bool(raw["finite"]) and not any(raw["numerical_warnings"])

        reward, terminated, succeeded, reason = self.reward_tracker.compute(
            screw_turns=float(raw["screw_turns"]),
            supported_forward_turns=float(raw["supported_forward_turns"]),
            hand_tool_contacts=int(raw["hand_tool_contacts"]),
            bit_slot_contacts=int(raw["bit_slot_contacts"]),
            peak_finger_forces_n=f5,
            tool_tilt_deg=float(raw["tool_tilt_deg"]),
            tip_xy_err_mm=float(raw["tip_xy_err_mm"]),
            tip_z_lift_mm=float(raw["tip_z_lift_mm"]),
            cam_out_detected=bool(raw["cam_out_detected"]),
            thumb_opp_cos=raw.get("thumb_opposition_cosine"),
            act20=act,
            prev_act20=self.prev_act20,
            prev_prev_act20=self.prev_prev_act20,
            all_finite=all_finite,
            disable_bit_contacts=self.disable_bit_contacts,
            is_seating=is_seating,
            is_last_step=is_last,
            remaining_frac=rem_frac,
        )
        truncated = (not terminated) and is_last

        self.q_cmd20 = q_des.copy()
        self.prev_prev_act20 = self.prev_act20.copy()
        self.prev_act20 = act.copy()
        obs = self._build_obs(raw, (fx, fy), blend_alpha=blend_alpha)

        info: dict[str, Any] = {}
        if terminated or truncated or full_info:
            net_best = max(0.0, float(self.reward_tracker.best_screw_turns - self.reward_tracker.origin_screw_turns))
            net_cur = float(raw["screw_turns"]) - float(self.reward_tracker.origin_screw_turns)
            info = {
                "hand_side": self.hand_side,
                "obs_modality": self.obs_modality,
                "eval_bucket": self.eval_bucket,
                "screw_turns": round(net_cur, 5),
                "best_screw_turns": round(net_best, 5),
                "supported_turns": round(float(self.reward_tracker.total_supported_turns), 5),
                "backward_turns": round(float(self.reward_tracker.total_backward_turns), 5),
                "max_finger_force_n": round(float(self.max_finger_force_n), 3),
                "pct_steps_le_4n": round(
                    100.0 * float(self.reward_tracker.steps_le_4n) / max(1.0, float(self.reward_tracker.total_steps)),
                    2,
                ),
                "max_tilt_deg": round(float(self.max_tilt_deg), 2),
                "max_tip_xy_mm": round(float(self.max_tip_xy_mm), 3),
                "succeeded": bool(succeeded),
                "reason": reason,
                "steps": int(self.steps),
            }
        return obs, float(reward), bool(terminated), bool(truncated), info
