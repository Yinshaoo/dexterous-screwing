"""CPU-only contract & regression tests for the Demo 1 RL stack (`env_reorient`, `rl_worker_reorient`, `train_reorient_ppo`).

Covers:
  1. P0-1: Monotonic high-water-mark reward anti-cheat — oscillating tool height/tilt/hold yields <= 0 net profit,
     hovering at 6 deg to timeout strictly loses to immediate `handoff_complete` (`R_complete > R_hover_to_timeout`),
     `over_force_abort` triggers at `> 12.0 N` (matching spec), and drop/over-force revokes 100% of prior positive progress.
  2. P1-1: Stage 1 capture->lift trigger uses strictly pure-proprioception signals (dwell + encoder tracking residual;
     zero privileged contact oracle).
  3. P1-2: End-to-end CPU `run_smoke()` verifies non-zero PPO parameter update (`param_delta_l2 > 0`), exact `0.0`
     save/reload action discrepancy, post-resume update > 0 & finiteness, `zero_priv_leakage == 0.0`, pure-NumPy export
     parity `< 1e-4`, and worker `PYTHONPATH == snap_dir` snapshot immutability.
  4. P1-3: Smooth cosine-blended `q_ref` continuity across Stage 1->2 lift (`max |Δq_ref| < 0.025 rad/step`).
  5. P1-4 & P2-1/P2-2: `stage2_only` live worker spawns realistic non-zero tilted pose collision-free (`>= 14 deg`),
     normalizes `wz_m == wz_c == STAGE1_LIFT_Z_M / 0.28`, logs `±25%` PD DR, and runs NaN-free on left & right.
  6. SDK 2.0.0 strict float32 rotary bounds on 200 extreme policy actions + atomic dual-hand chirality guard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, load_hand_asset
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    ChiralityViolationError,
    SDK2_LOWER_RAD_20,
    SDK2_ROTARY_MASK,
    SDK2_UPPER_RAD_20,
    rad_to_sdk2_deg,
    update_dual_hand_bundle,
    validate_dual_hand_bundle,
)
from a32_screwdriver_reorient.deploy_real_reorient import (
    HardwareContractError,
    ModalityMismatchError,
    PureNumpyReorientActorDeploy,
    SDK2TouchSlotHook,
    SafetyAbortError,
    Sim2RealReorientController,
    resolve_reorient_bundle_dir,
    run_deploy,
)
from a32_screwdriver_reorient.env_reorient import (
    ACT_DIM,
    CRITIC_OBS_DIM,
    HANDOFF_HOLD_STEPS_REQUIRED,
    OBS_MODALITY_NO_TACTILE,
    OBS_MODALITY_WITH_TACTILE,
    OVER_FORCE_ABORT_N,
    POLICY_OBS_DIM,
    STAGE1_MAX_CAPTURE_DWELL_STEPS,
    STAGE1_MIN_CAPTURE_DWELL_STEPS,
    A32ReorientRLEnv,
    ReorientRewardTracker,
    build_pure_proprio_obs,
    compute_blended_q_ref,
    compute_sdk2_action_target_20,
    obs_dims_for_modality,
)
from a32_screwdriver_reorient.scene_reorient import (
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    build_reorient_scene,
)
from a32_screwdriver_reorient.train_reorient_ppo import (
    BinaryReorientClient,
    NewtonReorientVecEnv,
    ReorientAsymmetricActorCriticPolicy,
    check_publish_qualification,
    export_reorient_deploy_actor,
    run_smoke,
    update_2x2_modality_manifest,
    validate_2x2_modality_manifest,
    verify_zero_privilege_leakage,
    write_reorient_deploy_config,
)


class _DummyReorientGymEnv(gym.Env):
    """Lightweight CPU Gymnasium stub matching Demo 1 `(204,)` no_tactile obs / `(20,)` act shapes."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.observation_space = gym.spaces.Box(-20.0, 20.0, shape=(CRITIC_OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        return self.rng.normal(0.0, 0.3, size=(CRITIC_OBS_DIM,)).astype(np.float32), {}

    def step(self, action):
        self.step_count += 1
        obs = self.rng.normal(0.0, 0.3, size=(CRITIC_OBS_DIM,)).astype(np.float32)
        rew = float(-0.05 * np.mean(np.square(action)))
        done = self.step_count >= 16
        return obs, rew, False, done, {}


class TestScrewdriverReorientRL(unittest.TestCase):
    def test_p0_1_oscillation_zero_profit_hover_vs_complete_and_12n_abort(self) -> None:
        act0 = np.zeros(ACT_DIM, dtype=np.float64)
        gentle_f = np.array([1.8, 1.5, 1.6, 1.2, 0.0])

        # 1. Oscillation check: rocking z/cos_align/hold_steps back and forth after initial HWM must yield <= 0 net!
        tr = ReorientRewardTracker()
        tr.reset(init_tool_z_m=0.02, init_cos_align=0.0)
        # Establish initial high-water marks
        tr.compute(
            stage=1, tool_z_m=0.15, cos_align=0.0,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 60.0, "handoff_ready": False},
            finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        tr.compute(
            stage=2, tool_z_m=0.22, cos_align=0.90,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        osc_profit = 0.0
        for cycle in range(20):
            # Rock down then back up to prior peak (never exceeding HWM)
            for z_val, c_val, stg in ((0.10, 0.50, 1), (0.15, 0.90, 2)):
                r, term, _, _ = tr.compute(
                    stage=stg, tool_z_m=z_val, cos_align=c_val,
                    handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 70.0, "handoff_ready": False},
                    finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
                    act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
                )
                self.assertFalse(term)
                osc_profit += r
        self.assertLessEqual(osc_profit, 0.0, f"Oscillation yielded positive profit: {osc_profit}")

        # 2. Hover-at-6-deg to timeout vs immediate handoff_complete dominance!
        horizon = 300
        tr_hover = ReorientRewardTracker()
        tr_hover.reset(init_tool_z_m=0.20, init_cos_align=0.5)
        r_hover_total = 0.0
        for step in range(1, horizon + 1):
            r, term, _, _ = tr_hover.compute(
                stage=2, tool_z_m=0.22, cos_align=math.cos(math.radians(6.0)),
                handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
                finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
                act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
                is_last_step=(step == horizon), remaining_frac=(horizon - step) / horizon,
            )
            self.assertFalse(term)
            r_hover_total += r

        tr_done = ReorientRewardTracker()
        tr_done.reset(init_tool_z_m=0.20, init_cos_align=0.5)
        r_complete_total = 0.0
        completed = False
        for step in range(1, horizon + 1):
            r, term, succ, reason = tr_done.compute(
                stage=2, tool_z_m=0.22, cos_align=1.0,
                handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": True},
                finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
                act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
                is_last_step=(step == horizon), remaining_frac=(horizon - step) / horizon,
            )
            r_complete_total += r
            if term:
                completed = succ and reason == "handoff_complete"
                self.assertEqual(step, HANDOFF_HOLD_STEPS_REQUIRED)
                break
        self.assertTrue(completed)
        self.assertGreater(r_complete_total, r_hover_total + 50.0)

        # 3. Drop revocation & over-force abort threshold at > 12.0 N (11.5 N stays running, 12.5 N aborts!)
        self.assertEqual(OVER_FORCE_ABORT_N, 12.0)
        tr_f = ReorientRewardTracker()
        tr_f.reset(init_tool_z_m=0.20, init_cos_align=0.0)
        r_gain, term, _, _ = tr_f.compute(
            stage=2, tool_z_m=0.22, cos_align=0.95,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": True},
            finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        self.assertGreater(r_gain, 5.0)
        _, term_11p5, _, _ = tr_f.compute(
            stage=2, tool_z_m=0.22, cos_align=0.95,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=np.array([11.5, 1.0, 1.0, 1.0, 0.0]), hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        self.assertFalse(term_11p5)
        r_abort, term_12p5, succ_12p5, reason_12p5 = tr_f.compute(
            stage=2, tool_z_m=0.22, cos_align=0.95,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=np.array([12.5, 1.0, 1.0, 1.0, 0.0]), hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        self.assertTrue(term_12p5)
        self.assertFalse(succ_12p5)
        self.assertEqual(reason_12p5, "over_force")
        self.assertLessEqual(r_gain + r_abort, -25.0 + 1e-6)

        # Tool drop also revokes 100% of prior positive progress
        tr_d = ReorientRewardTracker()
        tr_d.reset(init_tool_z_m=0.20, init_cos_align=0.0)
        r_g2, _, _, _ = tr_d.compute(
            stage=2, tool_z_m=0.22, cos_align=0.90,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=gentle_f, hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        r_drop, term_d, succ_d, reason_d = tr_d.compute(
            stage=2, tool_z_m=0.02, cos_align=0.0,
            handoff={"belly_pad_digits": 0, "thumb_opposed": False, "grip_z_tool_mm": None, "blade_tip_z_mm": 5.0, "handoff_ready": False},
            finger_forces_n=np.zeros(5), hand_tool_contacts=0, hand_table_contacts=0, tool_table_contacts=2,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        self.assertTrue(term_d and not succ_d and reason_d == "tool_dropped")
        self.assertLessEqual(r_g2 + r_drop, -25.0 + 1e-6)

    def test_p1_1_stage1_lift_trigger_is_pure_proprioception(self) -> None:
        # Confirm `_update_stage1_wrist_schedule` takes ONLY encoder arrays (wrist_q_meas, q_cmd20, q_meas20)
        # with ZERO contact masks or ground-truth tool state!
        def _make_stub():
            d = object.__new__(A32ReorientRLEnv)
            d.include_stage1_wrist = True
            d.stage = 1
            d.lifted_once = False
            d.stage1_phase = "approach"
            d.capture_dwell_steps = 0
            d.wrist_target2 = np.array([0.045, 0.0], dtype=np.float64)
            d.stats = {"reached_stage2": False}
            return d

        q_zero = np.zeros(ACT_DIM, dtype=np.float64)
        q_loaded = np.full(ACT_DIM, 0.02, dtype=np.float64)  # ||q_loaded[:16] - 0||_2 = 0.08 >= 0.035 rad

        # Path A: encoder tracking load triggers lift right at min dwell (15 steps)
        env_a = _make_stub()
        env_a._update_stage1_wrist_schedule(np.array([0.004, 0.0]), q_zero, q_zero)
        self.assertEqual(env_a.stage1_phase, "capture")
        for _ in range(STAGE1_MIN_CAPTURE_DWELL_STEPS - 1):
            env_a._update_stage1_wrist_schedule(np.array([0.0, 0.0]), q_loaded, q_zero)
            self.assertEqual(env_a.stage1_phase, "capture")
        env_a._update_stage1_wrist_schedule(np.array([0.0, 0.0]), q_loaded, q_zero)
        self.assertEqual(env_a.stage1_phase, "lift")

        # Path B: zero encoder tracking error still triggers deterministically at max dwell (35 steps)
        env_b = _make_stub()
        env_b._update_stage1_wrist_schedule(np.array([0.004, 0.0]), q_zero, q_zero)
        for _ in range(STAGE1_MAX_CAPTURE_DWELL_STEPS - 1):
            env_b._update_stage1_wrist_schedule(np.array([0.0, 0.0]), q_zero, q_zero)
            self.assertEqual(env_b.stage1_phase, "capture")
        env_b._update_stage1_wrist_schedule(np.array([0.0, 0.0]), q_zero, q_zero)
        self.assertEqual(env_b.stage1_phase, "lift")

        # Monotonic Stage 1 -> Stage 2 transition & permanent wrist freeze
        wt_done = env_a._update_stage1_wrist_schedule(np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD]), q_zero, q_zero)
        self.assertIsNone(wt_done)
        self.assertEqual(env_a.stage, 2)
        self.assertIsNone(env_a._update_stage1_wrist_schedule(np.array([0.0, 0.0]), q_zero, q_zero))
        self.assertEqual(env_a.stage, 2)

    def test_p1_3_smooth_q_ref_blending_no_midair_jerk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_reorient_scene(Path(tmp), hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            q1 = np.asarray(meta["stage1_q_rad"], dtype=np.float64)
            q2 = np.asarray(meta["stage2_q_rad"], dtype=np.float64)
            # Raw unblended jump is large (> 0.30 rad); smooth cosine blend at 0.22 m/s (0.0044 m/step) must stay tiny!
            self.assertGreater(float(np.max(np.abs(q2 - q1))), 0.25)
            n_lift_steps = int(math.ceil(STAGE1_LIFT_Z_M / (0.22 * 0.02)))
            prev_ref = compute_blended_q_ref(q1, q2, 0.0)
            max_step_jump = 0.0
            for k in range(1, n_lift_steps + 1):
                cur_ref = compute_blended_q_ref(q1, q2, float(k) / float(n_lift_steps))
                max_step_jump = max(max_step_jump, float(np.max(np.abs(cur_ref - prev_ref))))
                prev_ref = cur_ref
            self.assertLess(max_step_jump, 0.025, f"Excessive per-step q_ref jump: {max_step_jump} rad")
            np.testing.assert_allclose(prev_ref, q2, atol=1e-12)

    def test_p2_1_stage2_only_wrist_obs_normalization_matches_full_mode(self) -> None:
        z20 = np.zeros(ACT_DIM, dtype=np.float64)
        lo20 = np.zeros(ACT_DIM, dtype=np.float64)
        hi20 = np.ones(ACT_DIM, dtype=np.float64)
        prop_full = build_pure_proprio_obs(
            q_meas20=z20, qd_meas20=z20, q_cmd20=z20, q_prev2_meas20=z20,
            prev_act20=z20, prev_prev_act20=z20, lo20=lo20, hi20=hi20,
            stage=2,
            wrist_q_meas2=np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD]),
            wrist_cmd2=np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD]),
            lift_progress=1.0, ep_time_frac=0.5,
        )
        prop_s2 = build_pure_proprio_obs(
            q_meas20=z20, qd_meas20=z20, q_cmd20=z20, q_prev2_meas20=z20,
            prev_act20=z20, prev_prev_act20=z20, lo20=lo20, hi20=hi20,
            stage=2,
            wrist_q_meas2=np.empty(0, dtype=np.float64),
            wrist_cmd2=np.empty(0, dtype=np.float64),
            lift_progress=1.0, ep_time_frac=0.5,
        )
        np.testing.assert_allclose(prop_s2, prop_full, atol=1e-6)
        self.assertAlmostEqual(float(prop_s2[POLICY_OBS_DIM - 6]), STAGE1_LIFT_Z_M / 0.28, places=6)
        self.assertAlmostEqual(float(prop_s2[POLICY_OBS_DIM - 4]), STAGE1_LIFT_Z_M / 0.28, places=6)

    def test_sdk2_bounds_on_200_extreme_policy_actions_left_and_right(self) -> None:
        rng = np.random.default_rng(2026)
        for side in ("left", "right"):
            hand = load_hand_asset(A3_HAND_MODEL_V12, side, data_root=DEFAULT_DATA_ROOT)
            q_ref = 0.5 * (hand.limits[:, 0] + hand.limits[:, 1])
            res = np.zeros(ACT_DIM, dtype=np.float64)
            for _ in range(200):
                act = rng.choice([-1.0, 1.0], size=ACT_DIM)
                q_des, res = compute_sdk2_action_target_20(
                    act, q_ref20=q_ref, res20_state=res, urdf_lo20=hand.limits[:, 0], urdf_hi20=hand.limits[:, 1]
                )
                deg32 = rad_to_sdk2_deg(q_des, strict=True)
                for i in range(20):
                    if SDK2_ROTARY_MASK[i]:
                        rad_val = math.radians(float(deg32[i]))
                        self.assertGreaterEqual(rad_val, float(SDK2_LOWER_RAD_20[i]))
                        self.assertLessEqual(rad_val, float(SDK2_UPPER_RAD_20[i]))

    def test_p1_2_p1_4_live_smoke_snapshot_pythonpath_tilted_stage2_and_pd_dr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s_left = tmp_dir / "scene_left"
            s_right = tmp_dir / "scene_right"
            build_reorient_scene(s_left, hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            build_reorient_scene(s_left, hand_side="left", include_stage1_wrist=False, data_root=DEFAULT_DATA_ROOT)
            build_reorient_scene(s_right, hand_side="right", include_stage1_wrist=False, data_root=DEFAULT_DATA_ROOT)

            # 1. End-to-end CPU `run_smoke()` asserting grad update > 0, reload diff == 0.0, finiteness & snap_dir PYTHONPATH!
            smoke_dir = tmp_dir / "smoke_out"
            args = argparse.Namespace(
                mode="smoke",
                scene_meta=s_left / "scene_meta.json",
                out_dir=smoke_dir,
                stage_mode="full",
                device="cpu",
                seed=42,
                n_envs=1,
                n_steps=8,
                episode_seconds=4.0,
            )
            summary = run_smoke(args)
            self.assertTrue(summary["pass"])
            self.assertGreater(summary["param_delta_l2"], 0.0)
            self.assertEqual(summary["reload_action_max_diff"], 0.0)
            self.assertGreater(summary["resume_delta_l2"], 0.0)
            self.assertTrue(summary["all_params_finite"])
            self.assertEqual(summary["zero_priv_leakage_before_after_reload"], [0.0, 0.0, 0.0])
            self.assertEqual(Path(summary["worker_pythonpath"]).resolve(), (smoke_dir / "code_snapshot").resolve())
            self.assertLess(summary["export"]["numpy_vs_pytorch_max_err"], 1e-4)

            # 2. Live `stage2_only` tilted collision-free init + wz normalization + +-25% PD DR on both left & right!
            for side, sdir in (("left", s_left), ("right", s_right)):
                cli2 = BinaryReorientClient(sdir / "scene_stage2_meta.json", stage_mode="stage2_only", episode_seconds=4.0, dr_level=1.0)
                try:
                    c2 = cli2.query_contract()
                    self.assertEqual(c2["contract"]["nu"], 20)
                    self.assertFalse(c2["contract"]["wrist_yaw_present"])
                    cli2.send_reset(seed=202 if side == "left" else 303)
                    obs2 = cli2.recv_reset()
                    self.assertEqual(obs2.shape, (CRITIC_OBS_DIM,))
                    self.assertTrue(np.isfinite(obs2).all())
                    # P2-1 check: stage2_only wrist Z obs matches full-mode lifted normalization!
                    self.assertAlmostEqual(float(obs2[POLICY_OBS_DIM - 6]), STAGE1_LIFT_Z_M / 0.28, places=5)
                    self.assertAlmostEqual(float(obs2[POLICY_OBS_DIM - 4]), STAGE1_LIFT_Z_M / 0.28, places=5)
                    # P1-4 & P2-2 check: non-zero tilted pose + PD DR logged!
                    cli2.send_step(np.zeros(ACT_DIM, dtype=np.float32), full_info=True)
                    obs2, rew2, _, _, info2 = cli2.recv_step()
                    self.assertTrue(np.isfinite(obs2).all() and math.isfinite(rew2))
                    self.assertGreaterEqual(abs(float(info2["dr_info"]["stage2_init_tilt_deg"])), 15.0)
                    for k in ("kp_scale", "kd_scale", "effort_scale", "slew_scale"):
                        self.assertIn(k, info2["dr_info"])
                        self.assertGreaterEqual(float(info2["dr_info"][k]), 0.70)
                        self.assertLessEqual(float(info2["dr_info"][k]), 1.30)
                finally:
                    cli2.close()

    def test_atomic_dual_hand_bundle_preserves_source_run_and_blocks_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dual_root = tmp_dir / "dual_bundle"
            meta_l = build_reorient_scene(tmp_dir / "s_left", hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            meta_r = build_reorient_scene(tmp_dir / "s_right", hand_side="right", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)

            def _make_side_bundle(meta: dict, seed: int, dst: Path) -> None:
                vec = VecNormalize(DummyVecEnv([lambda: _DummyReorientGymEnv(seed)]), norm_obs=True, norm_reward=True)
                model = PPO(
                    ReorientAsymmetricActorCriticPolicy,
                    vec,
                    n_steps=16,
                    batch_size=16,
                    n_epochs=1,
                    policy_kwargs={"pi_arch": (32, 32), "vf_arch": (32, 32)},
                    device="cpu",
                    seed=seed,
                    verbose=0,
                )
                self.assertEqual(verify_zero_privilege_leakage(model), 0.0)
                export_reorient_deploy_actor(model, vec, dst)
                write_reorient_deploy_config(meta, dst, stage_mode="full")

            b_left = tmp_dir / "b_left"
            b_right = tmp_dir / "b_right"
            _make_side_bundle(meta_l, 11, b_left)
            _make_side_bundle(meta_r, 99, b_right)

            m1 = update_dual_hand_bundle(dual_root, side="left", bundle_dir=b_left, source_run="run_left_001")
            self.assertEqual(m1["sides"]["left"]["status"], "ready")
            self.assertEqual(m1["sides"]["right"]["status"], "pending_retrain")

            m2 = update_dual_hand_bundle(dual_root, side="right", bundle_dir=b_right, source_run="run_right_002")
            self.assertEqual(m2["sides"]["left"]["source_run"], "run_left_001")
            self.assertEqual(m2["sides"]["right"]["source_run"], "run_right_002")
            validate_dual_hand_bundle(dual_root, require_both_ready=True, expected_screw_direction="cw_tighten")

            b_fake_right = tmp_dir / "b_fake_right"
            b_fake_right.mkdir()
            (b_fake_right / "actor_policy_weights.npz").write_bytes((b_left / "actor_policy_weights.npz").read_bytes())
            write_reorient_deploy_config(meta_r, b_fake_right, stage_mode="full")
            with self.assertRaises(ChiralityViolationError):
                update_dual_hand_bundle(dual_root, side="right", bundle_dir=b_fake_right, source_run="mirror_fake")

    def test_p2_worker_stderr_log_file_no_pipe_and_crash_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s_left = tmp_dir / "scene_left"
            build_reorient_scene(s_left, hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            log_file = tmp_dir / "worker_logs" / "worker_00.stderr.log"

            cli = BinaryReorientClient(
                s_left / "scene_meta.json",
                stage_mode="full",
                obs_modality=OBS_MODALITY_NO_TACTILE,
                stderr_log_path=log_file,
            )
            try:
                # Must NOT use subprocess.PIPE (proc.stderr is None when redirected to an OS file handle!)
                self.assertIsNone(cli.proc.stderr)
                self.assertTrue(log_file.is_file())
            finally:
                cli.close()
            # Persistent log file remains on disk after close for post-mortem inspection
            self.assertTrue(log_file.is_file())

            # Crash test: missing scene_meta triggers non-zero exit & surfaces stderr tail cleanly in RuntimeError!
            crash_log = tmp_dir / "worker_logs" / "crash.stderr.log"
            with self.assertRaises(RuntimeError) as ctx:
                BinaryReorientClient(
                    tmp_dir / "does_not_exist_scene_meta.json",
                    stderr_log_path=crash_log,
                )
            self.assertIn("worker stderr tail", str(ctx.exception))
            self.assertTrue(crash_log.is_file())
            self.assertGreater(crash_log.stat().st_size, 0)

    def test_pure_proprioception_tool_size_zero_leakage_and_critic_visibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            s_left = Path(tmp) / "scene_left"
            build_reorient_scene(s_left, hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)

            for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
                pdim, _, _ = obs_dims_for_modality(mod)
                cli = BinaryReorientClient(
                    s_left / "scene_meta.json",
                    stage_mode="full",
                    obs_modality=mod,
                    dr_level=0.0,
                )
                try:
                    cli.set_eval_bucket("ood_small")
                    cli.send_reset(seed=777)
                    obs_small = cli.recv_reset()

                    cli.set_eval_bucket("ood_large")
                    cli.send_reset(seed=777)
                    obs_large = cli.recv_reset()

                    self.assertTrue(np.isfinite(obs_small).all() and np.isfinite(obs_large).all())
                    # At collision-free reset, Actor obs[:pdim] MUST be strictly blind to tool size in BOTH modalities!
                    np.testing.assert_allclose(obs_small[:pdim], obs_large[:pdim], atol=0.0, equal_nan=False)
                    # Critic privileged obs[pdim:] MUST observe the distinct tool geometry / mass / CoM!
                    priv_diff = float(np.max(np.abs(obs_small[pdim:] - obs_large[pdim:])))
                    self.assertGreater(priv_diff, 0.5)
                finally:
                    cli.close()

    def test_2x2_smoke_manifest_deploy_dry_run_and_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s_left = tmp_dir / "scene_left"
            s_right = tmp_dir / "scene_right"
            build_reorient_scene(s_left, hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            build_reorient_scene(s_right, hand_side="right", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)

            root_2x2 = tmp_dir / "bundle_2x2"
            smoke_bundles: dict[tuple[str, str], Path] = {}

            # 1. Run end-to-end CPU smoke across ALL 4 cells of the 2x2 matrix (left/right x no_tactile/with_tactile)!
            for side, sdir in (("left", s_left), ("right", s_right)):
                for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
                    out_dir = tmp_dir / f"smoke_{side}_{mod}"
                    seed = 101 + (10 if side == "right" else 0) + (1 if mod == OBS_MODALITY_WITH_TACTILE else 0)
                    args = argparse.Namespace(
                        mode="smoke",
                        scene_meta=sdir / "scene_meta.json",
                        out_dir=out_dir,
                        stage_mode="full",
                        obs_modality=mod,
                        device="cpu",
                        seed=seed,
                        n_envs=1,
                        n_steps=8,
                        episode_seconds=3.0,
                    )
                    summary = run_smoke(args)
                    pdim_exp, _, cdim_exp = obs_dims_for_modality(mod)
                    self.assertTrue(summary["pass"])
                    self.assertEqual(summary["obs_modality"], mod)
                    self.assertEqual(summary["policy_obs_dim"], pdim_exp)
                    self.assertEqual(summary["critic_obs_dim"], cdim_exp)
                    self.assertEqual(summary["zero_priv_leakage_before_after_reload"], [0.0, 0.0, 0.0])
                    self.assertTrue((out_dir / "worker_logs" / "worker_00.stderr.log").is_file())
                    deploy_dir = out_dir / "smoke_deploy"
                    smoke_bundles[(side, mod)] = deploy_dir
                    update_2x2_modality_manifest(
                        root_2x2,
                        obs_modality=mod,
                        side=side,
                        bundle_dir=deploy_dir,
                        source_run=str(out_dir),
                    )

            # 2. Validate unified 2x2 manifest with all 4 cells ready!
            m2x2 = validate_2x2_modality_manifest(root_2x2, require_all_four_ready=True)
            self.assertEqual(m2x2["retention_matrix"], "2x2_left_right_x_no_tactile_with_tactile")

            # 3. Run deploy_real_reorient.py --dry-run on ALL 4 cells through the 2x2 manifest!
            for side in ("left", "right"):
                for mod, tmode in (
                    (OBS_MODALITY_NO_TACTILE, "off"),
                    (OBS_MODALITY_NO_TACTILE, "monitor"),
                    (OBS_MODALITY_WITH_TACTILE, "monitor"),
                ):
                    rep = run_deploy(
                        argparse.Namespace(
                            hand_side=side,
                            bundle_dir=root_2x2,
                            obs_modality=mod,
                            tactile_mode=tmode,
                            dry_run=True,
                            seconds=2.5,
                            slew_rate=4.5,
                            startup_ramp_s=0.2,
                            release_ramp_s=0.3,
                            ack_right_hand_linkage=False,
                        )
                    )
                    self.assertTrue(rep["pass"])
                    self.assertEqual(rep["sdk2_rotary_rejections"], 0)
                    self.assertTrue(rep["safe_release_sdk2_valid"])
                    self.assertEqual(rep["hand_side"], side)
                    self.assertEqual(rep["obs_modality"], mod)
                    self.assertEqual(rep["right_hand_linkage_guard_active"], side == "right")
                    self.assertLess(rep["mean_infer_us"], 5000.0)

            # 4. Strict bundle modality guards!
            # (a) Requesting with_tactile on a no_tactile single-side bundle -> ModalityMismatchError
            with self.assertRaises(ModalityMismatchError):
                Sim2RealReorientController(
                    smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)],
                    hand_side="left",
                    obs_modality=OBS_MODALITY_WITH_TACTILE,
                    tactile_mode="monitor",
                    dry_run=True,
                )
            # (b) Loading a with_tactile bundle with tactile_mode="off" -> ModalityMismatchError
            with self.assertRaises(ModalityMismatchError):
                Sim2RealReorientController(
                    smoke_bundles[("left", OBS_MODALITY_WITH_TACTILE)],
                    hand_side="left",
                    obs_modality=OBS_MODALITY_WITH_TACTILE,
                    tactile_mode="off",
                    dry_run=True,
                )
            # (c) Legacy 1204 hand_model rejected (zero legacy fallback!)
            bad_legacy = tmp_dir / "bad_legacy"
            bad_legacy.mkdir()
            for fn in ("actor_policy_weights.npz", "deploy_config.json", "export_manifest.json"):
                (bad_legacy / fn).write_bytes((smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)] / fn).read_bytes())
            cfg_bad = json.loads((bad_legacy / "deploy_config.json").read_text())
            cfg_bad["hand_model"] = "tsensei_v3_2_20d_1204"
            (bad_legacy / "deploy_config.json").write_text(json.dumps(cfg_bad))
            with self.assertRaises(HardwareContractError):
                Sim2RealReorientController(bad_legacy, hand_side="left", dry_run=True)

            # (d) Live right-hand hardware guard blocks without ack_right_hand_linkage=True!
            with self.assertRaises(HardwareContractError):
                Sim2RealReorientController(
                    smoke_bundles[("right", OBS_MODALITY_NO_TACTILE)],
                    hand_side="right",
                    dry_run=False,
                    ack_right_hand_linkage=False,
                )

            # 5. Runtime safety gates: wrist_yaw abort (+ P1-1 E-stop latch!), E-stop, over-torque, tracking-error, over-force!
            ctrl = Sim2RealReorientController(
                smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)],
                hand_side="left",
                tactile_mode="off",
                startup_ramp_s=0.0,
                tracking_fault_hold_s=0.06,
                dry_run=True,
            )
            q0 = ctrl.open_q.copy()
            # (a) P1-1: Non-zero wrist_yaw -> immediate SafetyAbortError AND latches estop_latched=True!
            with self.assertRaises(SafetyAbortError):
                ctrl.step(q0, wrist_meas_2d=np.array([0.055, 0.0]), wrist_yaw_rad=0.05)
            self.assertTrue(ctrl.estop_latched)
            with self.assertRaises(SafetyAbortError):
                ctrl.step(q0, wrist_meas_2d=np.array([0.055, 0.0]), wrist_yaw_rad=0.0)
            # (b) Over-torque -> immediate SafetyAbortError
            ctrl.reset(q0)
            with self.assertRaises(SafetyAbortError):
                ctrl.step(q0, joint_torque_nm=np.full(20, 0.60))
            self.assertTrue(ctrl.estop_latched)
            # (c) E-stop latch -> SafetyAbortError
            ctrl.reset(q0)
            ctrl.trigger_estop("test_estop")
            with self.assertRaises(SafetyAbortError):
                ctrl.step(q0)
            # (d) Sustained tracking error -> SafetyAbortError
            ctrl.reset(q0)
            with self.assertRaises(SafetyAbortError):
                for _ in range(5):
                    ctrl.step(q0 + 0.50)
            # (e) Over-force tactile reading via SDK2TouchSlotHook -> SafetyAbortError
            hook = SDK2TouchSlotHook(
                mode="monitor",
                reader_fn=lambda: {"normal_n": np.array([13.0, 0.0, 0.0, 0.0, 0.0, 0.0]), "shear_n": np.zeros(6)},
            )
            ctrl_t = Sim2RealReorientController(
                smoke_bundles[("left", OBS_MODALITY_WITH_TACTILE)],
                hand_side="left",
                obs_modality=OBS_MODALITY_WITH_TACTILE,
                tactile_mode="monitor",
                tactile_hook=hook,
                startup_ramp_s=0.0,
                dry_run=True,
            )
            with self.assertRaises(SafetyAbortError):
                ctrl_t.step(ctrl_t.open_q)
            self.assertTrue(ctrl_t.estop_latched)

            # (f) P1-2: Custom tactile hook returning NaN on a valid slot MUST trigger E-stop (never NaN > thr == False!)
            class _NanValidHook:
                def poll(self):
                    return np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]), np.zeros(6), np.ones(6), {"tactile_available": True}

            ctrl_nan = Sim2RealReorientController(
                smoke_bundles[("left", OBS_MODALITY_WITH_TACTILE)],
                hand_side="left",
                obs_modality=OBS_MODALITY_WITH_TACTILE,
                tactile_mode="monitor",
                tactile_hook=_NanValidHook(),  # type: ignore[arg-type]
                startup_ramp_s=0.0,
                dry_run=True,
            )
            with self.assertRaises(SafetyAbortError):
                ctrl_nan.step(ctrl_nan.open_q)
            self.assertTrue(ctrl_nan.estop_latched)

            # (g) P1-3: Missing export_manifest.json or boolean zero_priv_leakage_diff: false MUST be rejected!
            no_em = tmp_dir / "no_export_manifest"
            shutil.copytree(smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)], no_em)
            (no_em / "export_manifest.json").unlink()
            with self.assertRaises(FileNotFoundError):
                resolve_reorient_bundle_dir(no_em, hand_side="left")

            bool_em = tmp_dir / "bool_leakage"
            shutil.copytree(smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)], bool_em)
            em_data = json.loads((bool_em / "export_manifest.json").read_text())
            em_data["zero_priv_leakage_diff"] = False
            (bool_em / "export_manifest.json").write_text(json.dumps(em_data))
            with self.assertRaises(HardwareContractError):
                resolve_reorient_bundle_dir(bool_em, hand_side="left")

            bool_pdim = tmp_dir / "bool_pdim"
            shutil.copytree(smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)], bool_pdim)
            cfg_bp = json.loads((bool_pdim / "deploy_config.json").read_text())
            cfg_bp["policy_obs_dim"] = True
            (bool_pdim / "deploy_config.json").write_text(json.dumps(cfg_bp))
            with self.assertRaises(HardwareContractError):
                resolve_reorient_bundle_dir(bool_pdim, hand_side="left")

            # Also verify validate_2x2_modality_manifest rejects missing export_manifest.json & bool leakage!
            bad_2x2 = tmp_dir / "bad_2x2"
            shutil.copytree(root_2x2, bad_2x2)
            em_2 = bad_2x2 / "no_tactile" / "left" / "export_manifest.json"
            em_d2 = json.loads(em_2.read_text())
            em_d2["zero_priv_leakage_diff"] = False
            em_2.write_text(json.dumps(em_d2))
            with self.assertRaises(ValueError):
                validate_2x2_modality_manifest(bad_2x2)
            em_2.unlink()
            with self.assertRaises(FileNotFoundError):
                validate_2x2_modality_manifest(bad_2x2)

            # (h) P2-1: Invalid numeric args, NaN weights, and invalid wrist_state_2d in reset() rejected!
            for bad_args in (
                {"seconds": 0.0},
                {"seconds": float("nan")},
                {"slew_rate": -1.0},
                {"startup_ramp_s": float("nan")},
                {"release_ramp_s": 0.0},
            ):
                base_ns = dict(
                    hand_side="left", bundle_dir=root_2x2, obs_modality=OBS_MODALITY_NO_TACTILE,
                    tactile_mode="off", dry_run=True, seconds=2.0, slew_rate=4.5,
                    startup_ramp_s=0.1, release_ramp_s=0.2, ack_right_hand_linkage=False,
                )
                base_ns.update(bad_args)
                with self.assertRaises(HardwareContractError):
                    run_deploy(argparse.Namespace(**base_ns))

            nan_npz_dir = tmp_dir / "nan_npz"
            shutil.copytree(smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)], nan_npz_dir)
            with np.load(nan_npz_dir / "actor_policy_weights.npz", allow_pickle=False) as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["w0"][0, 0] = np.nan
            np.savez(nan_npz_dir / "actor_policy_weights.npz", **arrs)
            with self.assertRaises(HardwareContractError):
                PureNumpyReorientActorDeploy(nan_npz_dir / "actor_policy_weights.npz")

            with self.assertRaises(SafetyAbortError):
                ctrl.reset(q0, wrist_state_2d=np.array([np.nan, 0.0]))
            with self.assertRaises(SafetyAbortError):
                ctrl.reset(q0, wrist_state_2d=np.array([0.95, 0.0]))

    def test_p0_publish_qualification_gate_and_non_clobbering_prechecks(self) -> None:
        # 1. Qualification gate rejects stage2_only, 0% SR, low safety, and insufficient episodes
        ok, reason = check_publish_qualification(stage_mode="stage2_only", best_success_rate=0.95, best_pct_le_4n=0.98, n_episodes=64)
        self.assertFalse(ok)
        self.assertIn("stage2_only", reason)

        ok, _ = check_publish_qualification(stage_mode="full", best_success_rate=0.0, best_pct_le_4n=1.0, n_episodes=64)
        self.assertFalse(ok)

        ok, _ = check_publish_qualification(stage_mode="full", best_success_rate=0.80, best_pct_le_4n=0.70, n_episodes=64)
        self.assertFalse(ok)

        ok, _ = check_publish_qualification(stage_mode="full", best_success_rate=0.80, best_pct_le_4n=0.95, n_episodes=4)
        self.assertFalse(ok)

        ok, reason = check_publish_qualification(stage_mode="full", best_success_rate=0.80, best_pct_le_4n=0.95, n_episodes=32)
        self.assertTrue(ok, reason)

        # 2. Pre-checks MUST abort BEFORE clobbering an existing valid ready sibling on disk!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_l = build_reorient_scene(tmp_dir / "sl", hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            meta_r = build_reorient_scene(tmp_dir / "sr", hand_side="right", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)

            def _make_b(meta: dict, seed: int, dst: Path) -> None:
                vec = VecNormalize(DummyVecEnv([lambda: _DummyReorientGymEnv(seed)]), norm_obs=True, norm_reward=True)
                model = PPO(
                    ReorientAsymmetricActorCriticPolicy, vec, n_steps=16, batch_size=16, n_epochs=1,
                    policy_kwargs={"pi_arch": (32, 32), "vf_arch": (32, 32)}, device="cpu", seed=seed, verbose=0,
                )
                export_reorient_deploy_actor(model, vec, dst, obs_modality=OBS_MODALITY_NO_TACTILE)
                write_reorient_deploy_config(meta, dst, stage_mode="full", obs_modality=OBS_MODALITY_NO_TACTILE)

            b_l, b_r = tmp_dir / "bl", tmp_dir / "br"
            _make_b(meta_l, 11, b_l)
            _make_b(meta_r, 99, b_r)

            root_2x2 = tmp_dir / "live_2x2"
            update_2x2_modality_manifest(root_2x2, obs_modality=OBS_MODALITY_NO_TACTILE, side="left", bundle_dir=b_l, source_run="run_l")
            update_2x2_modality_manifest(root_2x2, obs_modality=OBS_MODALITY_NO_TACTILE, side="right", bundle_dir=b_r, source_run="run_r")
            right_npz = root_2x2 / "no_tactile" / "right" / "actor_policy_weights.npz"
            orig_right_sha = hashlib.sha256(right_npz.read_bytes()).hexdigest()

            # Attempt to overwrite ready right/ with mirrored left weights -> must raise BEFORE touching right/ on disk!
            b_mirror = tmp_dir / "b_mirror"
            shutil.copytree(b_r, b_mirror)
            (b_mirror / "actor_policy_weights.npz").write_bytes((b_l / "actor_policy_weights.npz").read_bytes())
            with self.assertRaises(ChiralityViolationError):
                update_2x2_modality_manifest(root_2x2, obs_modality=OBS_MODALITY_NO_TACTILE, side="right", bundle_dir=b_mirror)
            self.assertEqual(hashlib.sha256(right_npz.read_bytes()).hexdigest(), orig_right_sha)
            validate_2x2_modality_manifest(root_2x2)

            # Attempt to overwrite with missing export_manifest.json -> raises before touching disk!
            b_no_em = tmp_dir / "b_no_em"
            shutil.copytree(b_r, b_no_em)
            (b_no_em / "export_manifest.json").unlink()
            with self.assertRaises(FileNotFoundError):
                update_2x2_modality_manifest(root_2x2, obs_modality=OBS_MODALITY_NO_TACTILE, side="right", bundle_dir=b_no_em)
            self.assertEqual(hashlib.sha256(right_npz.read_bytes()).hexdigest(), orig_right_sha)

    def test_p1_2_nan_reward_revocation_and_p1_4_popen_vecenv_cleanup(self) -> None:
        # P1-2: NaN in finger_forces_n MUST trigger non_finite revocation even when all_finite=True!
        act0 = np.zeros(ACT_DIM, dtype=np.float64)
        tr = ReorientRewardTracker()
        tr.reset(init_tool_z_m=0.20, init_cos_align=0.0)
        r_pos, _, _, _ = tr.compute(
            stage=2, tool_z_m=0.22, cos_align=0.90,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=np.array([1.8, 1.5, 1.6, 1.2, 0.0]), hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        self.assertGreater(r_pos, 5.0)
        r_nan, term, succ, reason = tr.compute(
            stage=2, tool_z_m=0.22, cos_align=0.95,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=np.array([np.nan, 1.0, 1.0, 1.0, 0.0]), hand_tool_contacts=4, hand_table_contacts=0, tool_table_contacts=0,
            act20=act0, prev_act20=act0, prev_prev_act20=act0, all_finite=True, lifted_once=True,
        )
        self.assertTrue(term and not succ and reason == "non_finite")
        self.assertTrue(math.isfinite(r_nan))
        self.assertLessEqual(r_pos + r_nan, -25.0 + 1e-6)

        # P1-2: verify_zero_privilege_leakage & export_reorient_deploy_actor reject NaN outputs explicitly!
        vec = VecNormalize(DummyVecEnv([lambda: _DummyReorientGymEnv(1)]), norm_obs=True, norm_reward=True)
        model = PPO(
            ReorientAsymmetricActorCriticPolicy, vec, n_steps=16, batch_size=16, n_epochs=1,
            policy_kwargs={"pi_arch": (32, 32), "vf_arch": (32, 32)}, device="cpu", seed=1, verbose=0,
        )
        with mock.patch.object(
            model.policy,
            "_predict",
            return_value=torch.full((16, ACT_DIM), float("nan"), dtype=torch.float32),
        ):
            with self.assertRaises(RuntimeError):
                verify_zero_privilege_leakage(model)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "a32_screwdriver_reorient.train_reorient_ppo.PureNumpyReorientActor.__call__",
                return_value=np.full(ACT_DIM, np.nan, dtype=np.float32),
            ):
                with self.assertRaises(RuntimeError):
                    export_reorient_deploy_actor(model, vec, Path(tmp) / "nan_export", obs_modality=OBS_MODALITY_NO_TACTILE)

        # P1-4: Popen failure closes _stderr_fh and unlinks temp stderr log cleanly; VecEnv closes siblings on partial fail!
        with mock.patch("a32_screwdriver_reorient.train_reorient_ppo.subprocess.Popen", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                BinaryReorientClient(Path("/nonexistent/meta.json"))

        closed_flags: list[bool] = []

        class _FakeWorker:
            def __init__(self, idx: int):
                self.idx = idx
            def wait_ready(self) -> None:
                if self.idx == 1:
                    raise RuntimeError("worker 1 failed handshake")
            def close(self) -> None:
                closed_flags.append(self.idx)

        call_idx = {"n": 0}
        def _fake_client(*args, **kwargs):
            i = call_idx["n"]
            call_idx["n"] += 1
            return _FakeWorker(i)

        with mock.patch("a32_screwdriver_reorient.train_reorient_ppo.BinaryReorientClient", side_effect=_fake_client):
            with self.assertRaises(RuntimeError):
                NewtonReorientVecEnv(3, Path("/nonexistent/meta.json"))
        self.assertEqual(sorted(closed_flags), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
