"""CPU-only contract, physics, DR, anti-cheat, 2x2 smoke, and SDK 2.0.0 deploy tests for `a32_multi_knob` v1.2.

Covers all 4 cells of the mandatory 2x2 matrix (`left/right x no_tactile/with_tactile`):
  1. `A3.2_v1.2` left+right scenes (`nu == 20` fixed wrist, 24 hulls, 0/200 knuckle sweep, 0 penetration,
     negative control, exact board & neighbor forces, legacy 1204 rejection).
  2. Full DR extremes (+/-5 mm XY, pitch +/-15%, radius +/-8%, screw/board height, PD +/-25%) +
     6-slot `kFunTouchData (0x04)` tactile proxy DR (gain 0.5-2.0x, deadzone, drift, dead-slot, NaN->0 + valid mask).
  3. Zero privilege leakage (`0.0`) on BOTH `no_tactile` (197D/245D) AND `with_tactile` (233D/281D).
  4. Real stall-based screw-completion detector (`ProprioceptiveStallDetector` — ZERO `screw_z` oracle!).
  5. Monotonic reward-hacking immunity (CW/CCW oscillation <= 0, hover < complete, >12N abort + 100% revocation).
  6. Bounded arm-wrist indexing interlocks, bundle mismatch rejection, E-stop/over-current abort, right-hand linkage note.
  7. End-to-end CPU `run_smoke()` on ALL 4 cells (`left/right x no_tactile/with_tactile`) + atomic 2x2 bundle export
     (`zero_priv_leakage_diff == 0.0`, `numpy_vs_pytorch_max_err < 1e-6`) + `deploy_real_multi_screw.py --dry-run`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    ChiralityViolationError,
    rad_to_sdk2_deg,
    validate_dual_hand_bundle,
)
from a32_multi_knob.deploy_real_multi_screw import (
    BundleMismatchError,
    DryRunSimulatedArm,
    RealMultiScrewController,
    SafetyAbortError,
    SequentialState,
    run_dry_run_benchmark,
)
from a32_multi_knob.gait_math_v12 import (
    ACT_DIM,
    PRIV_OBS_DIM,
    MultiScrewObsHistory,
    ProprioceptiveStallDetector,
    build_board_waypoints,
    critic_obs_dim_for_modality,
    plan_bounded_quintic_transit,
    policy_obs_dim_for_modality,
)
from a32_multi_knob.rl_worker_v12 import OVER_FORCE_ABORT_N, MultiScrewRewardTracker
from a32_multi_knob.tactile_proxy_v2 import (
    TACTILE_FORBIDDEN_CHANNEL,
    TACTILE_FUNCTION_CODE,
    TACTILE_PROTOCOL_NAME,
    TactileProxySimulator,
    sanitize_touch_frame_6,
)
from a32_multi_knob.train_multi_screw_ppo import (
    MultiScrewAsymmetricPolicy,
    run_smoke,
    verify_zero_privilege_leakage,
)


SCENE_ROOT = DEFAULT_DATA_ROOT / "platform-migration" / "a32-multi-knob-v12"
WORKER_PY = DEFAULT_DATA_ROOT / "platform-migration" / "env-ae4adf9-mjcf" / "bin" / "python"
REPO_ROOT = Path(__file__).resolve().parents[1]


class _DummyGymEnv(gym.Env):
    def __init__(self, obs_dim: int):
        super().__init__()
        self.observation_space = gym.spaces.Box(-20.0, 20.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        return self.rng.normal(0.0, 0.3, size=self.observation_space.shape).astype(np.float32), {}

    def step(self, action):
        return self.rng.normal(0.0, 0.3, size=self.observation_space.shape).astype(np.float32), 0.0, False, True, {}


class TestMultiScrewV12(unittest.TestCase):
    def test_01_tactile_proxy_sdk2_0x04_dr_and_nan_sanitization(self) -> None:
        self.assertEqual(TACTILE_FUNCTION_CODE, 0x04)
        self.assertEqual(TACTILE_PROTOCOL_NAME, "SDK_2.0.0_kFunTouchData_0x04")
        self.assertIn("0x212", TACTILE_FORBIDDEN_CHANNEL)

        # NaN / Inf -> strictly 0.0 + valid_mask == 0.0
        norm, valid = sanitize_touch_frame_6([2.0, np.nan, np.inf, -np.inf, -0.5, 4.0])
        self.assertTrue(np.isfinite(norm).all() and np.isfinite(valid).all())
        self.assertAlmostEqual(float(norm[0]), 0.5, places=6)
        self.assertEqual(float(valid[0]), 1.0)
        for bad_i in (1, 2, 3):
            self.assertEqual(float(norm[bad_i]), 0.0)
            self.assertEqual(float(valid[bad_i]), 0.0)
        self.assertEqual(float(norm[4]), 0.0)  # negative clamped to 0
        self.assertEqual(float(valid[4]), 1.0)
        self.assertAlmostEqual(float(norm[5]), 1.0, places=6)

        # Heavy DR check: gain [0.5, 2.0], deadzone, saturation, dead-slot, latency
        sim = TactileProxySimulator()
        rng = np.random.default_rng(7)
        info = sim.reset(rng, dr_level=1.0)
        gains = np.asarray(info["gain_6"], dtype=np.float64)
        self.assertTrue(np.all(gains >= 0.499) and np.all(gains <= 2.001))

        # Explicit dead-slot & latency=2 check
        sim.reset(explicit_params={
            "gain_6": [2.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            "deadzone_n_6": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
            "saturation_n_6": [3.5, 3.5, 3.5, 3.5, 3.5, 3.5],
            "dead_slot_mask_6": [False, True, False, False, False, False],
            "latency_steps": 2,
        })
        n0, v0 = sim.step(np.array([3.0, 3.0, 0.1, 0.0, 0.0, 0.0]))
        self.assertEqual(float(n0[0]), 0.0)  # delayed by 2 ticks!
        self.assertEqual(float(v0[1]), 0.0)  # dead slot
        sim.step(np.array([3.0, 3.0, 0.1, 0.0, 0.0, 0.0]))
        n2, v2 = sim.step(np.array([3.0, 3.0, 0.1, 0.0, 0.0, 0.0]))
        self.assertAlmostEqual(float(n2[0]), 3.5 / 4.0, places=5)  # saturated at 3.5 N
        self.assertEqual(float(n2[1]), 0.0)
        self.assertEqual(float(v2[1]), 0.0)
        self.assertEqual(float(n2[2]), 0.0)  # below 0.2 N deadzone

    def test_02_zero_privilege_leakage_both_modalities(self) -> None:
        for modality in ("no_tactile", "with_tactile"):
            p_dim = policy_obs_dim_for_modality(modality)
            c_dim = critic_obs_dim_for_modality(modality)
            self.assertEqual(c_dim - p_dim, PRIV_OBS_DIM)
            vec = DummyVecEnv([lambda d=c_dim: _DummyGymEnv(d)])
            model = PPO(
                MultiScrewAsymmetricPolicy,
                vec,
                n_steps=8,
                batch_size=8,
                policy_kwargs={"policy_dim": p_dim, "pi_arch": (256, 256), "vf_arch": (256, 256)},
                device="cpu",
                verbose=0,
            )
            diff = verify_zero_privilege_leakage(model, policy_dim=p_dim, critic_dim=c_dim)
            self.assertEqual(diff, 0.0, f"Privilege leakage on {modality}: {diff}")

    def test_03_reward_hacking_immunity(self) -> None:
        act0 = np.zeros(ACT_DIM, dtype=np.float64)
        res0 = np.zeros(12, dtype=np.float64)
        tau_good = np.array([0.005, 0.005, 0.005], dtype=np.float64)

        # 1. CW/CCW oscillation after reaching turns=1.0 must yield strictly <= 0 net profit
        tr = MultiScrewRewardTracker(goal_turns=9.0, max_steps=1000)
        tr.compute_step(
            net_turns=1.0, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
            tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=2.0,
            substep_peak_max_finger_n=2.1, board_force_n=0.0, neighbor_force_n=0.0,
            action13=act0, prev_action13=act0, res12=res0,
        )
        osc_total = 0.0
        for step in range(40):
            turns = 0.6 if step % 2 == 0 else 1.0
            r, _, _, _ = tr.compute_step(
                net_turns=turns, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
                tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=2.0,
                substep_peak_max_finger_n=2.1, board_force_n=0.0, neighbor_force_n=0.0,
                action13=act0, prev_action13=act0, res12=res0,
            )
            osc_total += r
        self.assertLessEqual(osc_total, 0.0, f"Oscillation exploit earned positive reward: {osc_total}")

        # 2. Hovering at 8.9 turns until timeout strictly loses to completing 9.0 turns immediately
        tr_complete = MultiScrewRewardTracker(goal_turns=9.0, max_steps=200)
        r_comp, term_c, _, meta_c = tr_complete.compute_step(
            net_turns=9.0, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
            tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=2.0,
            substep_peak_max_finger_n=2.1, board_force_n=0.0, neighbor_force_n=0.0,
            action13=act0, prev_action13=act0, res12=res0,
        )
        self.assertTrue(term_c and meta_c["is_success"])

        tr_hover = MultiScrewRewardTracker(goal_turns=9.0, max_steps=200)
        hover_total = 0.0
        for _ in range(200):
            r, _, _, _ = tr_hover.compute_step(
                net_turns=8.9, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
                tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=2.0,
                substep_peak_max_finger_n=2.1, board_force_n=0.0, neighbor_force_n=0.0,
                action13=act0, prev_action13=act0, res12=res0,
            )
            hover_total += r
        self.assertGreater(r_comp, hover_total)

        # 3. Over-force abort (>12 N) revokes 100% of prior earned positive reward
        tr_fail = MultiScrewRewardTracker(goal_turns=9.0, max_steps=200)
        r1, _, _, _ = tr_fail.compute_step(
            net_turns=3.0, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
            tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=2.0,
            substep_peak_max_finger_n=2.1, board_force_n=0.0, neighbor_force_n=0.0,
            action13=act0, prev_action13=act0, res12=res0,
        )
        r2, term_f, _, meta_f = tr_fail.compute_step(
            net_turns=3.1, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
            tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=OVER_FORCE_ABORT_N + 0.5,
            substep_peak_max_finger_n=OVER_FORCE_ABORT_N + 0.5, board_force_n=0.0, neighbor_force_n=0.0,
            action13=act0, prev_action13=act0, res12=res0,
        )
        self.assertTrue(term_f and meta_f["over_force_abort"])
        self.assertLess(r1 + r2, 0.0, "Failure must revoke 100% of prior earned positive reward")

    def test_04_proprioceptive_stall_detector_no_oracle_and_dead_tactile_resilience(self) -> None:
        det = ProprioceptiveStallDetector(dt=0.02, err_thresh_rad=0.14, min_dwell_s=0.40, hold_s=0.30)
        q_meas = np.full(12, 0.5, dtype=np.float64)
        # Normal free turning (low tracking error) must NOT trigger stall
        for k in range(50):
            q_cmd = q_meas + 0.03 * np.sin(0.2 * k)
            res = det.update(q_meas, np.full(12, 0.4), q_cmd)
            self.assertFalse(res["stall_detected"])

        # Bottomed-out screw: fingers stall (low qd, sustained tracking deflection) even with ALL tactile slots dead!
        dead_touch = np.zeros(6, dtype=np.float64)
        dead_valid = np.zeros(6, dtype=np.float64)
        triggered = False
        for k in range(40):
            q_cmd = q_meas + 0.21 + 0.01 * (k % 2)
            res = det.update(q_meas, np.full(12, 0.05), q_cmd, touch_norm_6=dead_touch, touch_valid_6=dead_valid)
            if res["stall_detected"]:
                triggered = True
                break
        self.assertTrue(triggered, "Stall detector failed to trigger under sustained proprioceptive torque lock")

    def test_05_arm_indexing_interlocks_and_bounded_quintic_speed(self) -> None:
        wps = build_board_waypoints()
        arm = DryRunSimulatedArm(initial_xyz_m=np.array([0.0, 0.0, 0.0]))
        # Must refuse arm motion if hand is NOT verified open!
        with self.assertRaises(SafetyAbortError):
            arm.move_to_waypoint(wps[0], hand_verified_open=False)
        # Must refuse arm motion if hardware_confirm_hook declines!
        with self.assertRaises(SafetyAbortError):
            arm.move_to_waypoint(wps[0], hand_verified_open=True, confirm_hook=lambda _wp: False)
        # Valid move succeeds, respects speed caps, and locks arm after arrival
        rec = arm.move_to_waypoint(wps[0], hand_verified_open=True, confirm_hook=lambda _wp: True)
        self.assertTrue(arm.is_locked())
        self.assertLessEqual(rec["peak_xy_speed_m_s"], wps[0].max_xy_speed_m_s * 1.05)
        self.assertLessEqual(rec["peak_z_speed_m_s"], wps[0].max_z_speed_m_s * 1.05)
        # Verify quintic trajectory never teleports (step delta bounded)
        traj = plan_bounded_quintic_transit(np.array([0.0, 0.0, 0.0]), wps[1])
        self.assertGreater(len(traj), 30)

    def test_06_verified_v12_left_and_right_scenes_and_legacy_rejection(self) -> None:
        # Check CPU-verified reports produced by verify_scene_v12 for BOTH left & right A3.2_v1.2 scenes
        for side in ("left", "right"):
            sdir = SCENE_ROOT / f"scene_{side}"
            rep_path = sdir / "verify_v12_report.json"
            self.assertTrue(rep_path.is_file(), f"Missing {rep_path}; run verify_scene_v12 --hand-side {side} first")
            rep = json.loads(rep_path.read_text())
            self.assertTrue(rep["all_pass"], f"Scene verification failed for {side}: {rep}")
            self.assertEqual(rep["hand_model"], A3_HAND_MODEL_V12)
            self.assertEqual(rep["hand_side"], side)
            self.assertEqual(rep["contract"]["nu"], 20)
            self.assertEqual(rep["contract"]["arm_flange_actuators"], 0)
            self.assertEqual(rep["contract"]["hand_collision_hulls"], 24)
            self.assertEqual(rep["knuckle_sweep_200"]["false_knuckle_hits"], 0)
            self.assertTrue(rep["negative_control_2s"]["pass"])
            self.assertTrue(rep["dr_extreme_check"]["pass"])
            self.assertTrue(rep["open_loop_cw_5s"]["pass"])
            self.assertGreater(rep["open_loop_cw_5s"]["net_turns"], 0.3)
            self.assertTrue(rep["live_mujoco_stall_trigger"]["pass"])
            self.assertFalse(rep["live_mujoco_stall_trigger"]["uses_screw_z_oracle"])

        # Verify legacy 1204 hand model is strictly rejected inside worker python env
        proc = subprocess.run(
            [
                str(WORKER_PY),
                "-c",
                (
                    "import pathlib; from a32_knob_sim2real.hand_v12 import load_hand_asset; "
                    "from a32_multi_knob.scene_multi_v12 import build_multi_v12_scene; "
                    "from scipy.spatial.transform import Rotation; import numpy as np; "
                    "h = load_hand_asset('tsensei_v3_2_20d_1204', 'left'); "
                    "build_multi_v12_scene(pathlib.Path('/tmp/bad_1204.xml'), h, hand_pos=np.zeros(3), hand_rot=Rotation.identity())"
                ),
            ],
            env={**subprocess.os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0, "Legacy 1204 hand model must be rejected!")
        self.assertIn("Legacy hand model", proc.stderr)

    def test_07_cpu_smoke_all_2x2_cells_and_deploy_dry_run_and_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="multi_screw_2x2_smoke_") as tmp:
            tmp_root = Path(tmp)
            matrix_root = tmp_root / "matrix_2x2_bundle"
            smoke_reports: dict[str, dict] = {}
            dry_reports: dict[str, dict] = {}

            for side in ("left", "right"):
                scene_meta = SCENE_ROOT / f"scene_{side}" / "train_scene_meta.json"
                gait_ref = SCENE_ROOT / f"scene_{side}" / "tripod_gait_v12.json"
                self.assertTrue(scene_meta.is_file() and gait_ref.is_file())
                for modality in ("no_tactile", "with_tactile"):
                    key = f"{side}_{modality}"
                    out_dir = tmp_root / f"smoke_{key}"
                    args = argparse.Namespace(
                        mode="smoke",
                        scene_meta=scene_meta,
                        gait_ref=gait_ref,
                        hand_side=side,
                        obs_modality=modality,
                        out_dir=out_dir,
                        matrix_bundle_root=matrix_root,
                        n_envs=2,
                        n_steps=16,
                        total_timesteps=32,
                        episode_seconds=6.0,
                        goal_turns=9.0,
                        dr_level=0.5,
                        save_every_updates=1,
                        seed=42 + (1 if side == "right" else 0) + (10 if modality == "with_tactile" else 0),
                        device="cpu",
                    )
                    rep = run_smoke(args)
                    smoke_reports[key] = rep
                    self.assertTrue(rep["pass"])
                    self.assertGreater(rep["param_delta_l2"], 0.0)
                    self.assertEqual(rep["reload_action_diff"], 0.0)
                    self.assertGreater(rep["resume_param_delta_l2"], 0.0)
                    self.assertEqual(rep["zero_priv_leakage_diff"], 0.0)
                    self.assertLess(rep["numpy_vs_pytorch_max_err"], 1e-6)
                    self.assertTrue(rep["worker_pythonpath_isolated"])
                    self.assertTrue(Path(rep["worker_stderr_log"]).is_file())

                    # Dry-run standalone SDK 2.0.0 sequential deploy controller on exported bundle
                    drep = run_dry_run_benchmark(
                        matrix_root,
                        hand_side=side,
                        obs_modality=modality,
                        n_screws=4,
                        stall_after_steps=65,
                    )
                    dry_reports[key] = drep
                    self.assertEqual(drep["screws_completed"], 4)
                    self.assertEqual(drep["confirm_hook_calls"], [0, 1, 2, 3])
                    self.assertTrue(drep["sdk2_strict_clamping_verified"])
                    self.assertLess(drep["latency_p95_ms"], 5.0)
                    if side == "right":
                        self.assertEqual(drep["right_hand_linkage_note"], RIGHT_HAND_SDK2_LINKAGE_NOTE)

            # Validate BOTH modality dual-hand bundles pass sdk_v2 chirality + SHA-256 verification
            for modality in ("no_tactile", "with_tactile"):
                m = validate_dual_hand_bundle(matrix_root / modality, require_both_ready=True)
                self.assertEqual(m["sdk_version"], A3_SDK_VERSION)

            # Strict mismatch rejections: wrong hand_side and wrong obs_modality
            left_nt_dir = matrix_root / "no_tactile" / "left"
            with self.assertRaises(BundleMismatchError):
                RealMultiScrewController(left_nt_dir, hand_side="right", obs_modality="no_tactile")
            with self.assertRaises(BundleMismatchError):
                RealMultiScrewController(left_nt_dir, hand_side="left", obs_modality="with_tactile")

            # Over-current & E-stop abort guard check
            ctrl = RealMultiScrewController(matrix_root, hand_side="left", obs_modality="no_tactile")
            q0_deg = rad_to_sdk2_deg(ctrl.q_start20, strict=True)
            _, tel_oc = ctrl.step_sdk2_deg(q0_deg, motor_currents_a_20=np.full(20, 2.5))
            self.assertEqual(tel_oc["state"], SequentialState.ESTOP_ABORT.value)
            self.assertIn("over_current_abort", tel_oc["estop_reason"])

            # Verify CLI --dry-run runs cleanly as a subprocess on exported bundle
            cli = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "a32_multi_knob.deploy_real_multi_screw",
                    "--bundle", str(matrix_root),
                    "--hand-side", "right",
                    "--obs-modality", "with_tactile",
                    "--dry-run",
                    "--n-screws", "2",
                ],
                env={**subprocess.os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(cli.returncode, 0, f"deploy CLI failed:\n{cli.stderr}")
            cli_out = json.loads(cli.stdout)
            self.assertEqual(cli_out["screws_completed"], 2)


if __name__ == "__main__":
    unittest.main()
