"""CPU-only contract & regression tests for the Demo 1 RL stack (`env_reorient`, `rl_worker_reorient`, `train_reorient_ppo`).

Covers:
  1. Live binary-IPC worker reset/step shapes `(196,)` / `(20,)`, NaN-freedom, and zero-wrist-yaw contracts
     on BOTH `left` and `right` `A3.2_v1.2` hands (full Stage 1+2 and Stage 2 fixed-wrist `nu=20`).
  2. Strict `zero_priv_leakage == 0.0` before update, after CPU PPO update, and after save/reload, plus
     pure-NumPy deployment Actor export parity `< 1e-4`.
  3. Anti-cheat reward failure-revocation: dropping the tool or triggering over-force revokes 100% of
     previously accumulated positive progress plus `-25.0`.
  4. `SDK 2.0.0` strict float32 rotary bounds (`rad_to_sdk2_deg(q, strict=True)`) on 200 extreme `[-1, +1]` actions.
  5. Stage 1->2 transition continuity without teleporting (bounded wrist speed, zero tool qpos teleport, Stage 2 freeze).
  6. Atomic dual-hand bundle export (`update_dual_hand_bundle` preserving unchanged side's `source_run` and blocking
     chiral left->right CW mirror weight reuse).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import numpy as np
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
from a32_screwdriver_reorient.env_reorient import (
    ACT_DIM,
    CRITIC_OBS_DIM,
    POLICY_OBS_DIM,
    A32ReorientRLEnv,
    ReorientRewardTracker,
    compute_sdk2_action_target_20,
)
from a32_screwdriver_reorient.scene_reorient import (
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    build_reorient_scene,
)
from a32_screwdriver_reorient.train_reorient_ppo import (
    BinaryReorientClient,
    ReorientAsymmetricActorCriticPolicy,
    export_reorient_deploy_actor,
    verify_zero_privilege_leakage,
    write_reorient_deploy_config,
)


class _DummyReorientGymEnv(gym.Env):
    """Lightweight CPU Gymnasium stub matching Demo 1 `(196,)` obs / `(20,)` act shapes for fast PPO/export tests."""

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
    def test_zero_priv_leakage_cpu_ppo_update_reload_and_export_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vec = VecNormalize(DummyVecEnv([lambda: _DummyReorientGymEnv(1)]), norm_obs=True, norm_reward=True)
            model = PPO(
                ReorientAsymmetricActorCriticPolicy,
                vec,
                learning_rate=3e-4,
                n_steps=16,
                batch_size=16,
                n_epochs=2,
                policy_kwargs={"pi_arch": (64, 64), "vf_arch": (64, 64)},
                device="cpu",
                seed=7,
                verbose=0,
            )
            self.assertEqual(verify_zero_privilege_leakage(model), 0.0)
            model.learn(total_timesteps=32, progress_bar=False)
            self.assertEqual(verify_zero_privilege_leakage(model), 0.0)

            ckpt = tmp_dir / "model.zip"
            vn_p = tmp_dir / "vecnorm.pkl"
            model.save(str(ckpt))
            vec.save(str(vn_p))

            vec2 = VecNormalize.load(str(vn_p), DummyVecEnv([lambda: _DummyReorientGymEnv(2)]))
            model2 = PPO.load(str(ckpt), env=vec2, device="cpu")
            self.assertEqual(verify_zero_privilege_leakage(model2), 0.0)

            exp = export_reorient_deploy_actor(model2, vec2, tmp_dir / "deploy")
            self.assertEqual(exp["zero_priv_leakage_diff"], 0.0)
            self.assertEqual(exp["policy_obs_dim"], POLICY_OBS_DIM)
            self.assertEqual(exp["act_dim"], ACT_DIM)
            self.assertLess(exp["numpy_vs_pytorch_max_err"], 1e-4)

    def test_reward_failure_revocation_on_drop_and_overforce(self) -> None:
        tracker = ReorientRewardTracker()
        tracker.reset(init_tool_z_m=0.02, init_cos_align=0.0)
        act0 = np.zeros(ACT_DIM, dtype=np.float64)
        total_rew = 0.0

        # Accumulate genuine positive progress across Stage 1 lift and Stage 2 alignment
        for k in range(1, 6):
            r, term, succ, reason = tracker.compute(
                stage=1,
                tool_z_m=0.02 + 0.03 * k,
                cos_align=0.1 * k,
                handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 40.0 + 10.0 * k, "handoff_ready": False},
                finger_forces_n=np.array([1.8, 1.5, 1.6, 1.2, 0.0]),
                hand_tool_contacts=4,
                hand_table_contacts=0,
                tool_table_contacts=0,
                act20=act0,
                prev_act20=act0,
                prev_prev_act20=act0,
                all_finite=True,
                lifted_once=True,
            )
            self.assertFalse(term)
            self.assertFalse(succ)
            self.assertEqual(reason, "running")
            self.assertGreater(r, 0.0)
            total_rew += r

        self.assertGreater(total_rew, 3.0)
        self.assertGreater(tracker.earned_pos_reward, 3.0)

        # Trigger tool drop in Stage 2 -> MUST revoke 100% of prior positive progress + (-25.0)
        r_drop, term, succ, reason = tracker.compute(
            stage=2,
            tool_z_m=0.02,
            cos_align=0.0,
            handoff={"belly_pad_digits": 0, "thumb_opposed": False, "grip_z_tool_mm": None, "blade_tip_z_mm": 5.0, "handoff_ready": False},
            finger_forces_n=np.zeros(5),
            hand_tool_contacts=0,
            hand_table_contacts=0,
            tool_table_contacts=2,
            act20=act0,
            prev_act20=act0,
            prev_prev_act20=act0,
            all_finite=True,
            lifted_once=True,
        )
        self.assertTrue(term)
        self.assertFalse(succ)
        self.assertEqual(reason, "tool_dropped")
        self.assertLessEqual(total_rew + r_drop, -25.0 + 1e-6)

        # Over-force abort also revokes prior positive progress
        tracker.reset(init_tool_z_m=0.20, init_cos_align=0.8)
        r_ok, _, _, _ = tracker.compute(
            stage=2,
            tool_z_m=0.20,
            cos_align=0.95,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": True},
            finger_forces_n=np.array([2.0, 1.5, 1.5, 1.0, 0.0]),
            hand_tool_contacts=4,
            hand_table_contacts=0,
            tool_table_contacts=0,
            act20=act0,
            prev_act20=act0,
            prev_prev_act20=act0,
            all_finite=True,
            lifted_once=True,
        )
        self.assertGreater(r_ok, 0.0)
        r_of, term_of, succ_of, reason_of = tracker.compute(
            stage=2,
            tool_z_m=0.20,
            cos_align=0.95,
            handoff={"belly_pad_digits": 3, "thumb_opposed": True, "grip_z_tool_mm": 146.0, "blade_tip_z_mm": 80.0, "handoff_ready": False},
            finger_forces_n=np.array([30.0, 1.0, 1.0, 1.0, 0.0]),
            hand_tool_contacts=4,
            hand_table_contacts=0,
            tool_table_contacts=0,
            act20=act0,
            prev_act20=act0,
            prev_prev_act20=act0,
            all_finite=True,
            lifted_once=True,
        )
        self.assertTrue(term_of)
        self.assertFalse(succ_of)
        self.assertEqual(reason_of, "over_force")
        self.assertLessEqual(r_ok + r_of, -25.0 + 1e-6)

    def test_sdk2_bounds_on_200_extreme_policy_actions_left_and_right(self) -> None:
        rng = np.random.default_rng(2026)
        for side in ("left", "right"):
            hand = load_hand_asset(A3_HAND_MODEL_V12, side, data_root=DEFAULT_DATA_ROOT)
            q_ref = 0.5 * (hand.limits[:, 0] + hand.limits[:, 1])
            res = np.zeros(ACT_DIM, dtype=np.float64)
            for _ in range(200):
                act = rng.choice([-1.0, 1.0], size=ACT_DIM)
                q_des, res = compute_sdk2_action_target_20(
                    act,
                    q_ref20=q_ref,
                    res20_state=res,
                    urdf_lo20=hand.limits[:, 0],
                    urdf_hi20=hand.limits[:, 1],
                )
                deg32 = rad_to_sdk2_deg(q_des, strict=True)
                for i in range(20):
                    if SDK2_ROTARY_MASK[i]:
                        rad_val = math.radians(float(deg32[i]))
                        self.assertGreaterEqual(rad_val, float(SDK2_LOWER_RAD_20[i]))
                        self.assertLessEqual(rad_val, float(SDK2_UPPER_RAD_20[i]))

    def test_live_worker_left_and_right_shapes_nan_freedom_and_no_teleport(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rng = np.random.default_rng(11)
            for side in ("left", "right"):
                sdir = tmp_dir / f"scene_{side}"
                meta_full = build_reorient_scene(sdir, hand_side=side, include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
                meta_s2 = build_reorient_scene(sdir, hand_side=side, include_stage1_wrist=False, data_root=DEFAULT_DATA_ROOT)

                # Full Stage 1+2 worker
                cli = BinaryReorientClient(Path(sdir / "scene_meta.json"), stage_mode="full", episode_seconds=6.0, dr_level=0.5)
                try:
                    c_info = cli.query_contract()
                    self.assertEqual(c_info["contract"]["nu"], 22)
                    self.assertFalse(c_info["contract"]["wrist_yaw_present"])
                    cli.send_reset(seed=101)
                    obs = cli.recv_reset()
                    self.assertEqual(obs.shape, (CRITIC_OBS_DIM,))
                    self.assertTrue(np.isfinite(obs).all())
                    prev_wz = float(obs[POLICY_OBS_DIM - 6]) * 0.28
                    for _ in range(15):
                        act = rng.uniform(-0.4, 0.4, size=ACT_DIM).astype(np.float32)
                        cli.send_step(act, full_info=True)
                        obs, rew, term, trunc, info = cli.recv_step()
                        self.assertEqual(obs.shape, (CRITIC_OBS_DIM,))
                        self.assertTrue(np.isfinite(obs).all())
                        self.assertTrue(math.isfinite(rew))
                        self.assertEqual(info["hand_side"], side)
                        # Verify smooth bounded wrist motion (zero teleport!)
                        cur_wz = float(obs[POLICY_OBS_DIM - 6]) * 0.28
                        self.assertLessEqual(abs(cur_wz - prev_wz), 0.012)
                        prev_wz = cur_wz
                        if term or trunc:
                            break
                finally:
                    cli.close()

                # Stage 2 fixed-wrist (`nu == 20`) worker
                cli2 = BinaryReorientClient(Path(sdir / "scene_stage2_meta.json"), stage_mode="stage2_only", episode_seconds=4.0, dr_level=0.5)
                try:
                    c2 = cli2.query_contract()
                    self.assertEqual(c2["contract"]["nu"], 20)
                    self.assertFalse(c2["contract"]["wrist_yaw_present"])
                    cli2.send_reset(seed=202)
                    obs2 = cli2.recv_reset()
                    self.assertEqual(obs2.shape, (CRITIC_OBS_DIM,))
                    self.assertTrue(np.isfinite(obs2).all())
                    cli2.send_step(np.zeros(ACT_DIM, dtype=np.float32), full_info=True)
                    obs2, rew2, _, _, info2 = cli2.recv_step()
                    self.assertTrue(np.isfinite(obs2).all() and math.isfinite(rew2))
                    self.assertEqual(info2["stage"], 2)
                finally:
                    cli2.close()

    def test_stage1_to_stage2_monotonic_schedule_and_freeze(self) -> None:
        # Exercise A32ReorientRLEnv._update_stage1_wrist_schedule state machine directly without teleporting.
        dummy = object.__new__(A32ReorientRLEnv)
        dummy.include_stage1_wrist = True
        dummy.stage = 1
        dummy.lifted_once = False
        dummy.stage1_phase = "approach"
        dummy.capture_steps = 0
        dummy.wrist_target2 = np.array([0.045, 0.0], dtype=np.float64)
        dummy.stats = {"reached_stage2": False}

        # 1. Approach descends smoothly toward tabletop (0.0, 0.0)
        wt = dummy._update_stage1_wrist_schedule({"wrist_q": np.array([0.030, 0.0]), "hand_tool_contacts": 0, "belly_pad_contact_mask": np.zeros(5, dtype=bool)})
        self.assertEqual(dummy.stage1_phase, "approach")
        np.testing.assert_allclose(wt, [0.0, 0.0])

        # 2. Arrival transitions into capture phase (requires >= 6 capture steps before lifting)
        dummy._update_stage1_wrist_schedule({"wrist_q": np.array([0.005, 0.0]), "hand_tool_contacts": 0, "belly_pad_contact_mask": np.zeros(5, dtype=bool)})
        self.assertEqual(dummy.stage1_phase, "capture")
        for _ in range(5):
            wt = dummy._update_stage1_wrist_schedule({"wrist_q": np.array([0.0, 0.0]), "hand_tool_contacts": 3, "belly_pad_contact_mask": np.array([True, True, True, False, False])})
            self.assertEqual(dummy.stage1_phase, "capture")
            np.testing.assert_allclose(wt, [0.0, 0.0])
        dummy._update_stage1_wrist_schedule({"wrist_q": np.array([0.0, 0.0]), "hand_tool_contacts": 3, "belly_pad_contact_mask": np.array([True, True, True, False, False])})
        self.assertEqual(dummy.stage1_phase, "lift")

        # 3. Lift commands bounded target (0.250 m, +36 deg) until reached, then transitions monotonically to Stage 2 & freezes
        wt_mid = dummy._update_stage1_wrist_schedule({"wrist_q": np.array([0.140, 0.30]), "hand_tool_contacts": 3, "belly_pad_contact_mask": np.array([True, True, True, False, False])})
        self.assertTrue(dummy.lifted_once)
        self.assertEqual(dummy.stage, 1)
        np.testing.assert_allclose(wt_mid, [STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD])

        wt_done = dummy._update_stage1_wrist_schedule({"wrist_q": np.array([STAGE1_LIFT_Z_M, STAGE1_PITCH_DELTA_RAD]), "hand_tool_contacts": 3, "belly_pad_contact_mask": np.array([True, True, True, False, False])})
        self.assertIsNone(wt_done)
        self.assertEqual(dummy.stage, 2)
        self.assertTrue(dummy.stats["reached_stage2"])

        # 4. Once in Stage 2, wrist stays permanently frozen (returns None) even if wrist_q perturbations occur
        self.assertIsNone(dummy._update_stage1_wrist_schedule({"wrist_q": np.array([0.0, 0.0]), "hand_tool_contacts": 0, "belly_pad_contact_mask": np.zeros(5, dtype=bool)}))
        self.assertEqual(dummy.stage, 2)

    def test_atomic_dual_hand_bundle_preserves_source_run_and_blocks_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dual_root = tmp_dir / "dual_bundle"
            # Build left & right scenes + distinct dummy PPO actors
            meta_l = build_reorient_scene(tmp_dir / "s_left", hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            meta_r = build_reorient_scene(tmp_dir / "s_right", hand_side="right", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)

            def _make_side_bundle(side: str, meta: dict, seed: int, dst: Path) -> None:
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
                export_reorient_deploy_actor(model, vec, dst)
                write_reorient_deploy_config(meta, dst, stage_mode="full")

            b_left = tmp_dir / "b_left"
            b_right = tmp_dir / "b_right"
            _make_side_bundle("left", meta_l, 11, b_left)
            _make_side_bundle("right", meta_r, 99, b_right)

            # 1. Update left only -> right stays pending_retrain
            m1 = update_dual_hand_bundle(dual_root, side="left", bundle_dir=b_left, source_run="run_left_001")
            self.assertEqual(m1["sides"]["left"]["status"], "ready")
            self.assertEqual(m1["sides"]["left"]["source_run"], "run_left_001")
            self.assertEqual(m1["sides"]["right"]["status"], "pending_retrain")

            # 2. Update right with distinct weights -> preserves left source_run verbatim!
            m2 = update_dual_hand_bundle(dual_root, side="right", bundle_dir=b_right, source_run="run_right_002")
            self.assertEqual(m2["sides"]["left"]["source_run"], "run_left_001")
            self.assertEqual(m2["sides"]["right"]["source_run"], "run_right_002")
            self.assertIn("hardware_linkage_note", m2["sides"]["right"])
            validate_dual_hand_bundle(dual_root, require_both_ready=True, expected_screw_direction="cw_tighten")

            # 3. Attempt to pass identical left weights as right -> MUST raise ChiralityViolationError!
            b_fake_right = tmp_dir / "b_fake_right"
            b_fake_right.mkdir()
            (b_fake_right / "actor_policy_weights.npz").write_bytes((b_left / "actor_policy_weights.npz").read_bytes())
            write_reorient_deploy_config(meta_r, b_fake_right, stage_mode="full")
            with self.assertRaises(ChiralityViolationError):
                update_dual_hand_bundle(dual_root, side="right", bundle_dir=b_fake_right, source_run="mirror_fake")


if __name__ == "__main__":
    unittest.main()
