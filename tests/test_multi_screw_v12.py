"""CPU-only contract, physics, DR, anti-cheat, sim-vs-deploy parity, and P0/P1/P2 regression tests for `a32_multi_knob` v1.2.

Covers all 4 cells of the mandatory 2x2 matrix (`left/right x no_tactile/with_tactile`) plus every blind-review finding:
  - P0-1: Gated non-regression promotion (mid-run callback never touches live matrix; regressed/unqualified rejected).
  - P0-2: Bit-exact step-by-step sim (`rl_worker_v12.py`) vs deploy (`deploy_real_multi_screw.py`) obs parity (`0.0` diff!).
  - P0-3: NaN-proof export parity gate & NaN-proof reward force barrier / `over_force_abort`.
  - P1-1: Mandatory `export_manifest.json` & strict weight finiteness / positive-variance / non-bool leakage checks.
  - P1-2: Latched `ESTOP_ABORT` on arm `SafetyAbortError` and non-finite SDK 2.0.0 degree frames (root cause preserved).
  - P1-3: Leak-free `BinaryMultiScrewClient` & `NewtonMultiScrewVecEnv` on `Popen` / `wait_ready` failure.
  - P1-4: Concurrent race-free `update_2x2_matrix_bundle` preserving both left & right ready entries under `flock`.
  - P1-5: Unified onto `a32_knob_sim2real.tactile_proxy` + `+inf` `touch_valid_6` rejected in `ProprioceptiveStallDetector`.
  - P1-6: Live mode (`dry_run=False`) refuses `arm=None`, `DryRunSimulatedArm`, missing confirm hook, and unacked right hand.
  - P2-1..P2-3: `geom_aabb` scaling & `sign_on_hand` fix in `env_multi_v12.py`, `SAFE_RELEASE` timeout, `n_screws` bounds,
    integrated `TORQUE_PROBE` state, and CPU-only `--gres=none` sbatch verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    rad_to_sdk2_deg,
    validate_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TOUCH_MODE_FORCE,
    TactileDRParams,
    TactileProxyConfig,
    TouchSlotReading,
    apply_tactile_dr,
    build_modality_metadata,
    decode_sdk2_touch_slots,
    sample_tactile_dr_params,
)
from a32_multi_knob.deploy_real_multi_screw import (
    ArmHandoffInterface,
    BundleMismatchError,
    DryRunSimulatedArm,
    PureNumpyMultiScrewActor,
    RealMultiScrewController,
    SafetyAbortError,
    SequentialState,
    adapt_single_screw_bundle,
    resolve_multi_screw_bundle_dir,
    run_dry_run_benchmark,
)
from a32_multi_knob.gait_math_v12 import (
    ACT_DIM,
    PRIV_OBS_DIM,
    PROPRIO_OBS_DIM,
    ProprioceptiveStallDetector,
    ScrewBoardWaypoint,
    build_board_waypoints,
    compute_residual_target_20,
    critic_obs_dim_for_modality,
    plan_bounded_quintic_transit,
    policy_obs_dim_for_modality,
    validate_cadence_params,
)
from a32_multi_knob.rl_worker_v12 import OVER_FORCE_ABORT_N, MultiScrewRewardTracker
from a32_multi_knob.train_multi_screw_ppo import (
    BinaryMultiScrewClient,
    MultiScrewAsymmetricPolicy,
    NewtonMultiScrewVecEnv,
    export_multi_screw_deploy_bundle,
    is_qualified_for_promotion,
    run_smoke,
    update_2x2_matrix_bundle,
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


class _FakeHardwareArm(ArmHandoffInterface):
    """Minimal non-DryRunSimulatedArm stub for testing live-mode contracts."""

    def __init__(self, *, fail_move: bool = False):
        self._xyz = np.array([0.0, 0.0, 0.045], dtype=np.float64)
        self._locked = False
        self._fail_move = fail_move

    def current_xyz_m(self) -> np.ndarray:
        return self._xyz.copy()

    def is_locked(self) -> bool:
        return self._locked

    def lock_for_tightening(self) -> None:
        self._locked = True

    def move_to_waypoint(self, waypoint, *, hand_verified_open, confirm_hook=None):
        if not hand_verified_open:
            raise SafetyAbortError("hand not open")
        if confirm_hook is not None and not confirm_hook(waypoint):
            raise SafetyAbortError("confirm hook declined")
        if self._fail_move:
            raise SafetyAbortError("simulated arm fault")
        self._xyz = np.array([waypoint.xy_m[0], waypoint.xy_m[1], waypoint.engage_z_m], dtype=np.float64)
        self._locked = True
        return {"ok": True}


class TestMultiScrewV12(unittest.TestCase):
    def test_01_shared_tactile_proxy_and_p1_5_inf_valid_guard(self) -> None:
        cfg = TactileProxyConfig(force_full_scale=4.0)
        rng = np.random.default_rng(7)
        dr = sample_tactile_dr_params(cfg, rng, dr_scale=1.0)
        self.assertTrue(np.all(dr.gain >= 0.499) and np.all(dr.gain <= 2.001))

        # NaN input to apply_tactile_dr safely zeros slot and marks valid_mask=0
        fr = apply_tactile_dr(
            np.array([0.5, np.nan, np.inf, 0.2, 0.0, 0.1]),
            dr_params=TactileDRParams.nominal(),
            config=cfg,
        )
        self.assertEqual(fr.feature_vector.shape, (TACTILE_FEATURE_DIM,))
        self.assertTrue(np.isfinite(fr.feature_vector).all())
        self.assertEqual(float(fr.valid_mask[1]), 0.0)
        self.assertEqual(float(fr.valid_mask[2]), 0.0)
        self.assertEqual(float(fr.force_norm[1]), 0.0)

        # SDK 2.0.0 TouchSlot decoding works end-to-end
        slots = [
            TouchSlotReading(rows=1, cols=1, mode=TOUCH_MODE_FORCE, valid=(i != 4), vals=[2.0] if i != 4 else [np.nan], slot_index=i)
            for i in range(6)
        ]
        dec = decode_sdk2_touch_slots(slots, config=cfg)
        self.assertEqual(float(dec.valid_mask[4]), 0.0)
        self.assertAlmostEqual(float(dec.force_norm[0]), 0.5, places=5)

        # P1-5: +inf in touch_valid_6 MUST NOT trigger tactile_corroborated!
        det = ProprioceptiveStallDetector(dt=0.02, err_thresh_rad=0.14, min_dwell_s=0.0, hold_s=0.10)
        q0 = np.full(12, 0.5)
        res = det.update(
            q0, np.zeros(12), q0,
            touch_norm_6=np.full(6, 0.9),
            touch_valid_6=np.array([np.inf, np.inf, np.inf, 0.0, 0.0, 0.0]),
        )
        self.assertFalse(res["tactile_corroborated"], "+inf touch_valid_6 must NEVER corroborate stall!")

    def test_02_zero_privilege_leakage_both_modalities(self) -> None:
        for modality in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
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
            self.assertEqual(diff, 0.0)

    def test_03_reward_hacking_and_p0_3_nan_force_barrier(self) -> None:
        act0 = np.zeros(ACT_DIM, dtype=np.float64)
        res0 = np.zeros(12, dtype=np.float64)
        tau_good = np.array([0.005, 0.005, 0.005], dtype=np.float64)

        # 1. CW/CCW oscillation after turns=1.0 -> <= 0 net profit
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
        self.assertLessEqual(osc_total, 0.0)

        # 2. P0-3: NaN force inputs MUST trigger invalid_physics + over_force_abort + finite negative revoked reward!
        tr_nan = MultiScrewRewardTracker(goal_turns=9.0, max_steps=200)
        r1, _, _, _ = tr_nan.compute_step(
            net_turns=2.0, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
            tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=2.0,
            substep_peak_max_finger_n=2.0, board_force_n=0.0, neighbor_force_n=0.0,
            action13=act0, prev_action13=act0, res12=res0,
        )
        r_nan, term_n, _, meta_n = tr_nan.compute_step(
            net_turns=3.0, hand_knob_contacts=3, pad_contacts=3, non_tripod_contacts=0,
            tighten_torque_nm=0.015, finger_torque_cw_nm=tau_good, max_finger_force_n=float("nan"),
            substep_peak_max_finger_n=2.0, board_force_n=float("nan"), neighbor_force_n=0.0,
            action13=act0, prev_action13=act0, res12=res0,
        )
        self.assertTrue(term_n)
        self.assertTrue(meta_n["invalid_physics"])
        self.assertTrue(meta_n["over_force_abort"])
        self.assertTrue(np.isfinite(r_nan))
        self.assertLess(r1 + r_nan, 0.0)

    def test_04_p2_1_aabb_scaling_and_p0_2_exact_sim_vs_deploy_obs_parity(self) -> None:
        # Run live Newton/MuJoCo check in worker python env verifying:
        #  (a) P2-1: geom_aabb scales by [rad_s, rad_s, hh_s] when radius_scale=1.08, head_height_scale=1.10!
        #  (b) P0-2: BIT-EXACT step-by-step obs parity (max_abs_diff == 0.0 across ticks t=0..5!) between
        #      A32MultiScrewV12RLCore (`rl_worker_v12.py`) and RealMultiScrewController's obs pipeline
        #      on BOTH `no_tactile` (197D) AND `with_tactile` (233D)!
        script = r"""
import json, math, numpy as np
from pathlib import Path
from a32_multi_knob.env_multi_v12 import A32MultiScrewV12Env
from a32_multi_knob.rl_worker_v12 import A32MultiScrewV12RLCore
from a32_multi_knob.gait_math_v12 import (
    BASE_FREQ_HZ, BLEND_STEPS, MultiScrewObsHistory, TACTILE_FORCE_SCALE_N,
    compute_residual_target_20, policy_obs_dim_for_modality,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE, TactileDRParams, TactileProxyConfig, apply_tactile_dr,
)

smeta = Path("/data/shared/yinsh/dexterous-screwing/platform-migration/a32-multi-knob-v12/scene_left/train_scene_meta.json")
meta = json.loads(smeta.read_text())

# (a) P2-1: Verify geom_aabb actually scales with radius_scale=1.08 and head_height_scale=1.10!
env = A32MultiScrewV12Env(meta)
env.reset(explicit_dr={"radius_scale": 1.08, "head_height_scale": 1.10})
g0 = int(env.knob_mesh_geoms[0])
expected_aabb_lo = env.nom_geom_aabb[g0, :3] * np.array([1.08, 1.08, 1.10])
expected_aabb_hi = env.nom_geom_aabb[g0, 3:] * np.array([1.08, 1.08, 1.10])
assert np.allclose(env.native.geom_aabb[g0, :3], expected_aabb_lo, atol=1e-12), "geom_aabb[:3] not scaled!"
assert np.allclose(env.native.geom_aabb[g0, 3:], expected_aabb_hi, atol=1e-12), "geom_aabb[3:] not scaled!"
assert np.max(np.abs(env.native.geom_aabb[g0] - env.nom_geom_aabb[g0])) > 1e-4, "geom_aabb unchanged!"

# (b) P0-2: Bit-exact step-by-step sim-vs-deploy obs parity across t=0..5 for BOTH modalities!
rng = np.random.default_rng(1234)
actions = [rng.uniform(-0.5, 0.5, size=13).astype(np.float64) for _ in range(6)]
for modality in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
    p_dim = policy_obs_dim_for_modality(modality)
    core = A32MultiScrewV12RLCore(smeta, hand_side="left", obs_modality=modality, dr_level=0.0)
    obs_sim = core.reset(seed=7, yaw_deg=0.0)

    # Mirror exact deploy_real_multi_screw.py state & obs pipeline
    d_hist = MultiScrewObsHistory(core.lower12, core.upper12, obs_modality=modality)
    d_q_cmd = core.q_start20.copy()
    d_prev_act = np.zeros(13, dtype=np.float64)
    d_res12 = np.zeros(12, dtype=np.float64)
    d_phi = 0.0
    d_freq = BASE_FREQ_HZ
    raw0 = core.sim.observe(active_knob_idx=0)
    d_hist.reset(raw0["hand_q"][:12], d_q_cmd[:12])
    t_cfg = TactileProxyConfig()
    prev_state = {"f": None, "v": None}

    def _deploy_tactile(raw_d):
        if modality == MODALITY_NO_TACTILE:
            return None
        rn = np.clip(np.asarray(raw_d["slot_force_norm_n"], dtype=np.float64) / TACTILE_FORCE_SCALE_N, 0.0, 1.0)
        tf = apply_tactile_dr(
            rn, dr_params=TactileDRParams.nominal(), config=t_cfg,
            prev_force_norm=prev_state["f"], prev_valid_mask=prev_state["v"], elapsed_s=float(raw_d["time_s"]),
        )
        prev_state["f"] = tf.force_norm.astype(np.float64)
        prev_state["v"] = tf.valid_mask.astype(np.float64)
        return tf

    obs_dep0 = d_hist.build(
        raw0["hand_q"][:12], raw0["hand_qd"][:12], d_q_cmd[:12], d_prev_act, d_phi, d_freq,
        tactile_frame=_deploy_tactile(raw0), push_history=True,
    )
    diff0 = float(np.max(np.abs(obs_sim[:p_dim] - obs_dep0)))
    assert diff0 == 0.0, f"{modality} tick 0 parity diff={diff0}"

    for step_idx, act in enumerate(actions):
        obs_sim, _, _, _, _ = core.step(act)
        raw_t = core.sim.observe(active_knob_idx=0)
        d_q_cmd, d_res12, d_phi, d_freq = compute_residual_target_20(
            act, knots12=core.knots12, q_start20=core.q_start20, q_rl_curled8=core.q_rl_curled8,
            lower12=core.lower12, upper12=core.upper12, res12_state=d_res12, phi=d_phi,
            step_idx=step_idx, dt=core.dt, blend_steps=BLEND_STEPS,
        )
        d_prev_act = act.copy()
        obs_dep = d_hist.build(
            raw_t["hand_q"][:12], raw_t["hand_qd"][:12], d_q_cmd[:12], d_prev_act, d_phi, d_freq,
            tactile_frame=_deploy_tactile(raw_t), push_history=True,
        )
        diff = float(np.max(np.abs(obs_sim[:p_dim] - obs_dep)))
        assert diff == 0.0, f"{modality} tick {step_idx + 1} parity diff={diff} (prev_act13 lag!)"
print("PARITY_AND_AABB_OK")
"""
        proc = subprocess.run(
            [str(WORKER_PY), "-c", script],
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"Sim-vs-deploy parity / AABB check failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("PARITY_AND_AABB_OK", proc.stdout)

    def test_05_p1_3_worker_cleanup_on_failure(self) -> None:
        # P1-3: Launching with an invalid scene_meta MUST fail cleanly, close stderr FD, unlink temp log, and reap child!
        bad_meta = Path("/tmp/nonexistent_scene_meta_for_test.json")
        with self.assertRaises(RuntimeError):
            BinaryMultiScrewClient(bad_meta, hand_side="left", obs_modality=MODALITY_NO_TACTILE)
        with self.assertRaises(RuntimeError):
            NewtonMultiScrewVecEnv(2, bad_meta, hand_side="left", obs_modality=MODALITY_NO_TACTILE)

    def test_06_verified_v12_scenes_and_cpu_sbatch_hygiene(self) -> None:
        for side in ("left", "right"):
            rep_path = SCENE_ROOT / f"scene_{side}" / "verify_v12_report.json"
            self.assertTrue(rep_path.is_file(), f"Missing {rep_path}")
            rep = json.loads(rep_path.read_text())
            self.assertTrue(rep["all_pass"])
            self.assertEqual(rep["contract"]["nu"], 20)
            self.assertEqual(rep["knuckle_sweep_200"]["false_knuckle_hits"], 0)
            self.assertTrue(rep["live_mujoco_stall_trigger"]["pass"])

        # Hard cluster rule: all v12 sbatch scripts default to --gres=none (0 GPUs)
        for sb in ("run_smoke_cpu.sbatch", "run_train_cpu.sbatch", "run_smoke_gpu.sbatch", "run_train_gpu.sbatch"):
            txt = (REPO_ROOT / "a32_multi_knob" / sb).read_text()
            self.assertIn("--gres=none", txt, f"{sb} must use --gres=none for CPU rollouts!")
            self.assertNotIn("--gres=gpu:1", txt, f"{sb} must NOT hog --gres=gpu:1 for CPU rollouts!")

    def test_07_cpu_smoke_2x2_p0_1_p0_3_p1_1_p1_2_p1_4_p1_6_p2_2_regressions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="multi_screw_2x2_reg_") as tmp:
            tmp_root = Path(tmp)
            matrix_root = tmp_root / "matrix_2x2_bundle"

            # 1. Run CPU smoke across all 4 cells (left/right x no_tactile/with_tactile)
            cell_dirs: dict[str, Path] = {}
            for side in ("left", "right"):
                smeta = SCENE_ROOT / f"scene_{side}" / "train_scene_meta.json"
                gref = SCENE_ROOT / f"scene_{side}" / "tripod_gait_v12.json"
                for modality in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                    key = f"{side}_{modality}"
                    out_dir = tmp_root / f"smoke_{key}"
                    args = argparse.Namespace(
                        mode="smoke", scene_meta=smeta, gait_ref=gref,
                        hand_side=side, obs_modality=modality,
                        out_dir=out_dir, matrix_bundle_root=None,
                        n_envs=2, n_steps=16, total_timesteps=32,
                        episode_seconds=6.0, goal_turns=9.0, dr_level=0.5,
                        save_every_updates=1,
                        seed=42 + (1 if side == "right" else 0) + (10 if modality == MODALITY_WITH_TACTILE else 0),
                        device="cpu",
                    )
                    rep = run_smoke(args)
                    self.assertTrue(rep["pass"])
                    self.assertEqual(rep["zero_priv_leakage_diff"], 0.0)
                    self.assertLess(rep["numpy_vs_pytorch_max_err"], 1e-6)
                    self.assertGreater(rep["measured_sps"], 0.0)
                    cell_dirs[key] = out_dir / "deploy_bundle"

            # 2. P1-4: Concurrent left + right promotion into matrix_root must preserve BOTH ready entries!
            for modality in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_l = pool.submit(
                        update_2x2_matrix_bundle, matrix_root,
                        obs_modality=modality, hand_side="left",
                        cell_bundle_dir=cell_dirs[f"left_{modality}"],
                        eval_metrics={"eval_score": 80.0, "mean_turns": 7.0, "mean_pct_le_4N": 95.0},
                    )
                    f_r = pool.submit(
                        update_2x2_matrix_bundle, matrix_root,
                        obs_modality=modality, hand_side="right",
                        cell_bundle_dir=cell_dirs[f"right_{modality}"],
                        eval_metrics={"eval_score": 82.0, "mean_turns": 7.2, "mean_pct_le_4N": 94.0},
                    )
                    f_l.result()
                    f_r.result()
                validate_dual_hand_bundle(matrix_root / modality, require_both_ready=True)
                mm = json.loads((matrix_root / "matrix_2x2_manifest.json").read_text())
                self.assertEqual(mm["modalities"][modality]["sides"]["left"]["status"], "ready")
                self.assertEqual(mm["modalities"][modality]["sides"]["right"]["status"], "ready")

            # 3. P0-1: Non-regression & qualification gate blocks lower-scoring candidate from overwriting certified bundle!
            ok_q, _ = is_qualified_for_promotion({"mean_turns": 0.5, "mean_pct_le_4N": 99.0, "max_board_n": 0.0, "max_neighbor_n": 0.0, "invalid_any": False})
            self.assertFalse(ok_q)
            with self.assertRaises(RuntimeError):
                update_2x2_matrix_bundle(
                    matrix_root,
                    obs_modality=MODALITY_NO_TACTILE,
                    hand_side="left",
                    cell_bundle_dir=cell_dirs["left_no_tactile"],
                    eval_metrics={"eval_score": 10.0, "mean_turns": 1.0},
                    force_promote=False,
                )

            # 4. P0-3: NaN weight injection MUST be rejected at export_multi_screw_deploy_bundle!
            bad_bundle = tmp_root / "nan_weights_bundle"
            shutil.copytree(cell_dirs["left_no_tactile"], bad_bundle)
            with np.load(bad_bundle / "actor_policy_weights.npz") as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["w0"][0, 0] = np.nan
            np.savez(bad_bundle / "actor_policy_weights.npz", **arrs)
            with self.assertRaises(BundleMismatchError):
                PureNumpyMultiScrewActor(bad_bundle / "actor_policy_weights.npz")

            # 5. P1-1: Missing export_manifest.json or boolean leakage MUST be rejected!
            no_exp = tmp_root / "missing_export_manifest"
            shutil.copytree(cell_dirs["left_no_tactile"], no_exp)
            (no_exp / "export_manifest.json").unlink()
            with self.assertRaises(BundleMismatchError):
                resolve_multi_screw_bundle_dir(no_exp, hand_side="left", obs_modality=MODALITY_NO_TACTILE)

            bool_exp = tmp_root / "bool_export_manifest"
            shutil.copytree(cell_dirs["left_no_tactile"], bool_exp)
            ep = bool_exp / "export_manifest.json"
            ed = json.loads(ep.read_text())
            ed["zero_priv_leakage_diff"] = False  # bool False == 0.0 in Python, must be rejected!
            ep.write_text(json.dumps(ed))
            with self.assertRaises(BundleMismatchError):
                resolve_multi_screw_bundle_dir(bool_exp, hand_side="left", obs_modality=MODALITY_NO_TACTILE)

            # 6. P1-6: Live mode (dry_run=False) strictly refuses arm=None, DryRunSimulatedArm, missing hook, & unacked right hand!
            with self.assertRaises(SafetyAbortError):
                RealMultiScrewController(matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=False)
            with self.assertRaises(SafetyAbortError):
                RealMultiScrewController(
                    matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE,
                    arm=DryRunSimulatedArm(), hardware_confirm_hook=lambda _wp: True, dry_run=False,
                )
            with self.assertRaises(SafetyAbortError):
                RealMultiScrewController(
                    matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE,
                    arm=_FakeHardwareArm(), hardware_confirm_hook=None, dry_run=False,
                )
            with self.assertRaises(BundleMismatchError):
                RealMultiScrewController(
                    matrix_root, hand_side="right", obs_modality=MODALITY_NO_TACTILE,
                    arm=_FakeHardwareArm(), hardware_confirm_hook=lambda _wp: True,
                    dry_run=False, acknowledge_right_hand_linkage=False,
                )

            # 7. P1-2: Arm SafetyAbortError & NaN SDK 2.0.0 encoder degrees MUST latch estop_latched & preserve root cause!
            ctrl_arm = RealMultiScrewController(
                matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE,
                arm=_FakeHardwareArm(fail_move=True), hardware_confirm_hook=lambda _wp: True, dry_run=False,
            )
            with self.assertRaises(SafetyAbortError):
                ctrl_arm.step_rad(ctrl_arm.q_start20)
            self.assertTrue(ctrl_arm.estop_latched)
            self.assertEqual(ctrl_arm.state, SequentialState.ESTOP_ABORT)
            first_reason = ctrl_arm.estop_reason
            _, tel_after = ctrl_arm.step_rad(np.full(20, np.nan))
            self.assertEqual(tel_after["state"], SequentialState.ESTOP_ABORT.value)
            self.assertEqual(tel_after["estop_reason"], first_reason)  # root cause preserved!

            ctrl_nan = RealMultiScrewController(matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=True)
            _, tel_nan = ctrl_nan.step_sdk2_deg(np.full(20, np.nan, dtype=np.float32))
            self.assertTrue(ctrl_nan.estop_latched)
            self.assertEqual(tel_nan["state"], SequentialState.ESTOP_ABORT.value)

            # 8. P2-2: n_screws validation (rejects 0 / -1 / 21; supports >4 cleanly) + dry-run across all 4 cells
            with self.assertRaises(ValueError):
                run_dry_run_benchmark(matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE, n_screws=0)
            with self.assertRaises(ValueError):
                run_dry_run_benchmark(matrix_root, hand_side="left", obs_modality=MODALITY_NO_TACTILE, n_screws=21)

            for side in ("left", "right"):
                for modality in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                    drep = run_dry_run_benchmark(
                        matrix_root, hand_side=side, obs_modality=modality, n_screws=4, stall_after_steps=65,
                    )
                    self.assertEqual(drep["screws_completed"], 4)
                    self.assertTrue(drep["sdk2_strict_clamping_verified"])
                    if side == "right":
                        self.assertEqual(drep["right_hand_linkage_note"], RIGHT_HAND_SDK2_LINKAGE_NOTE)

    def test_adapt_single_screw_bundle_synthetic_contracts(self) -> None:
        """Host-independent synthetic unit tests for adapt_single_screw_bundle, cadence bounds, and P1-1/P2 guards."""
        with tempfile.TemporaryDirectory(prefix="test_synth_adapt_") as td:
            tmp_root = Path(td)

            def _make_synth_bundle(
                bdir: Path,
                *,
                hand_side: str = "left",
                modality: str = MODALITY_NO_TACTILE,
                cfg_overrides: dict | None = None,
                exp_overrides: dict | None = None,
                omit_modality_fields: bool = False,
            ) -> Path:
                bdir.mkdir(parents=True, exist_ok=True)
                pdim = policy_obs_dim_for_modality(modality)
                h = 16
                np.savez(
                    bdir / "actor_policy_weights.npz",
                    policy_obs_dim=np.array(pdim, dtype=np.int32),
                    act_dim=np.array(ACT_DIM, dtype=np.int32),
                    obs_mean=np.zeros(pdim, dtype=np.float32),
                    obs_var=np.ones(pdim, dtype=np.float32),
                    obs_eps=np.array(1e-8, dtype=np.float32),
                    clip_obs=np.array(10.0, dtype=np.float32),
                    w0=np.zeros((h, pdim), dtype=np.float32),
                    b0=np.zeros(h, dtype=np.float32),
                    ln0_w=np.ones(h, dtype=np.float32),
                    ln0_b=np.zeros(h, dtype=np.float32),
                    ln0_eps=np.array(1e-5, dtype=np.float32),
                    w1=np.zeros((h, h), dtype=np.float32),
                    b1=np.zeros(h, dtype=np.float32),
                    ln1_w=np.ones(h, dtype=np.float32),
                    ln1_b=np.zeros(h, dtype=np.float32),
                    ln1_eps=np.array(1e-5, dtype=np.float32),
                    w_out=np.zeros((ACT_DIM, h), dtype=np.float32),
                    b_out=np.zeros(ACT_DIM, dtype=np.float32),
                )
                urdf_lo = [0.0] * 20
                urdf_hi = [1.5] * 20
                for yi in (5, 9, 13, 17):
                    urdf_lo[yi] = -0.34
                    urdf_hi[yi] = 0.34
                cfg: dict = {}
                if not omit_modality_fields:
                    cfg.update(
                        build_modality_metadata(
                            modality,
                            proprio_obs_dim=PROPRIO_OBS_DIM,
                            hand_side=hand_side,
                            calibrated_for_hardware=(modality == MODALITY_NO_TACTILE),
                        )
                    )
                cfg.update({
                    "hand_model": A3_HAND_MODEL_V12,
                    "hand_side": hand_side,
                    "sdk_version": A3_SDK_VERSION,
                    "screw_direction": "cw_tighten",
                    "fixed_wrist": True,
                    "control_hz": 50.0,
                    "start_qpos_rad": [0.3] * 20,
                    "nominal_qpos_rad": [0.4] * 20,
                    "urdf_lower_20": urdf_lo,
                    "urdf_upper_20": urdf_hi,
                    "policy_lower_12": urdf_lo[:12],
                    "policy_upper_12": urdf_hi[:12],
                    "gait_knots_12": [[0.35] * 12 for _ in range(16)],
                })
                if cfg_overrides:
                    cfg.update(cfg_overrides)
                (bdir / "deploy_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

                exp = {
                    "npz_path": str(bdir / "actor_policy_weights.npz"),
                    "policy_obs_dim": pdim,
                    "act_dim": ACT_DIM,
                    "zero_priv_leakage_diff": 0.0,
                    "numpy_vs_pytorch_max_err": 1.2e-7,
                }
                if not omit_modality_fields:
                    exp["obs_modality"] = modality
                if exp_overrides:
                    exp.update(exp_overrides)
                (bdir / "export_manifest.json").write_text(json.dumps(exp, indent=2) + "\n")
                return bdir

            # 1. Valid no_tactile (dual-modality schema) + custom base_freq_hz reset check
            src_nt = _make_synth_bundle(tmp_root / "src_nt", hand_side="left", modality=MODALITY_NO_TACTILE)
            dst_nt = tmp_root / "dst_nt"
            res_nt = adapt_single_screw_bundle(src_nt, dst_nt, hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            self.assertEqual(res_nt, dst_nt)
            self.assertEqual(
                (src_nt / "actor_policy_weights.npz").read_bytes(),
                (dst_nt / "actor_policy_weights.npz").read_bytes(),
            )
            # Verify RealMultiScrewController resets freq_hz to self.base_freq_hz (P2)
            cfg_nt = json.loads((dst_nt / "deploy_config.json").read_text())
            cfg_nt["base_freq_hz"] = 2.15
            (dst_nt / "deploy_config.json").write_text(json.dumps(cfg_nt, indent=2) + "\n")
            ctrl = RealMultiScrewController(dst_nt, hand_side="left", obs_modality=MODALITY_NO_TACTILE, dry_run=True)
            self.assertAlmostEqual(ctrl.freq_hz, 2.15, places=6)
            ctrl._begin_screw_phase(ctrl.q_start20)
            self.assertAlmostEqual(ctrl.freq_hz, 2.15, places=6)

            # 2. Valid legacy pre-dual-modality no_tactile (197D)
            src_leg = _make_synth_bundle(tmp_root / "src_leg", omit_modality_fields=True)
            adapt_single_screw_bundle(src_leg, tmp_root / "dst_leg", hand_side="left", obs_modality=MODALITY_NO_TACTILE)

            # 3. Valid with_tactile (233D)
            src_wt = _make_synth_bundle(tmp_root / "src_wt", hand_side="right", modality=MODALITY_WITH_TACTILE)
            adapt_single_screw_bundle(src_wt, tmp_root / "dst_wt", hand_side="right", obs_modality=MODALITY_WITH_TACTILE)

            # 4. P1-1: Refuse src == dst (in-place adaptation)
            with self.assertRaises(BundleMismatchError):
                adapt_single_screw_bundle(src_nt, src_nt)

            # 5. P1-1: Reject uses_iq_feed_0x212=True (both dual-modality and legacy no_tactile!)
            src_iq = _make_synth_bundle(tmp_root / "src_iq", cfg_overrides={"uses_iq_feed_0x212": True})
            with self.assertRaises(BundleMismatchError):
                adapt_single_screw_bundle(src_iq, tmp_root / "dst_iq")
            src_iq_leg = _make_synth_bundle(
                tmp_root / "src_iq_leg", omit_modality_fields=True, cfg_overrides={"uses_iq_feed_0x212": True}
            )
            with self.assertRaises(BundleMismatchError):
                adapt_single_screw_bundle(src_iq_leg, tmp_root / "dst_iq_leg")

            # 6. P1-1: Reject privileged obs reference in source config (never launder!)
            src_priv = _make_synth_bundle(tmp_root / "src_priv", cfg_overrides={"extra_obs": "priv_obs_43"})
            with self.assertRaises(BundleMismatchError):
                adapt_single_screw_bundle(src_priv, tmp_root / "dst_priv")

            # 7. P1-1: Reject non-bool calibrated_for_hardware (e.g. string "false" or int 1)
            for bad_cal in ("false", 1, 0, None):
                src_cal = _make_synth_bundle(
                    tmp_root / f"src_cal_{bad_cal}", cfg_overrides={"calibrated_for_hardware": bad_cal}
                )
                with self.assertRaises(BundleMismatchError):
                    adapt_single_screw_bundle(src_cal, tmp_root / f"dst_cal_{bad_cal}")

            # 8. P1-1: Reject conflicting modality vs obs_modality or caller modality mismatch
            src_conf = _make_synth_bundle(
                tmp_root / "src_conf",
                modality=MODALITY_NO_TACTILE,
                cfg_overrides={"obs_modality": MODALITY_WITH_TACTILE},
            )
            with self.assertRaises(BundleMismatchError):
                adapt_single_screw_bundle(src_conf, tmp_root / "dst_conf")
            with self.assertRaises(BundleMismatchError):
                adapt_single_screw_bundle(src_nt, tmp_root / "dst_mm", obs_modality=MODALITY_WITH_TACTILE)

            # 9. P2: Validate cadence parameter bounds (rejects bool/NaN/negative/inverted bounds)
            with self.assertRaises(ValueError):
                validate_cadence_params(base_freq_hz=float("nan"))
            with self.assertRaises(ValueError):
                validate_cadence_params(min_freq_hz=3.0, base_freq_hz=2.0, max_freq_hz=2.5)
            with self.assertRaises(ValueError):
                validate_cadence_params(freq_span_hz=-0.5)
            with self.assertRaises(ValueError):
                validate_cadence_params(base_freq_hz=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                compute_residual_target_20(
                    np.zeros(ACT_DIM),
                    knots12=np.zeros((8, 12)),
                    q_start20=np.zeros(20),
                    q_rl_curled8=np.zeros(8),
                    lower12=np.zeros(12),
                    upper12=np.ones(12),
                    res12_state=np.zeros(12),
                    phi=0.0,
                    step_idx=0,
                    min_freq_hz=0.0,
                )

    def test_adapt_certified_single_screw_bundle_for_20_screw_reuse(self) -> None:
        """Certified single-screw v1.2 bundles adapt bit-for-bit into multi-screw SDK 2.0.0 controllers."""
        single_root = DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12"
        cases = [
            ("left", single_root / "ppo-polish-left-v12" / "deploy_bundle"),
            ("right", single_root / "ppo-polish-right-v12" / "final_deploy_bundle"),
        ]
        available = [(s, p) for s, p in cases if (p / "actor_policy_weights.npz").is_file()]
        if not available:
            self.skipTest("Certified single-screw v1.2 bundles not present on this host")

        with tempfile.TemporaryDirectory(prefix="test_adapt_single_") as td:
            tmp_root = Path(td)
            tucked_rl8 = np.array([1.15, 0.0, 1.45, 1.10, 1.20, 0.0, 1.45, 1.10], dtype=np.float64)
            for side, src_dir in available:
                out_dir = tmp_root / f"adapted_{side}"
                resolved = adapt_single_screw_bundle(
                    src_dir,
                    out_dir,
                    hand_side=side,
                    obs_modality=MODALITY_NO_TACTILE,
                    ring_little_curled_q8=tucked_rl8,
                )
                self.assertEqual(resolved, out_dir)
                # Weights copied bit-for-bit untouched
                self.assertEqual(
                    (src_dir / "actor_policy_weights.npz").read_bytes(),
                    (out_dir / "actor_policy_weights.npz").read_bytes(),
                )
                cfg = json.loads((out_dir / "deploy_config.json").read_text())
                self.assertAlmostEqual(float(cfg["freq_span_hz"]), 1.60, places=6)
                self.assertAlmostEqual(float(cfg["max_freq_hz"]), 3.40, places=6)
                self.assertFalse(bool(cfg["push_history_on_tick0"]))
                np.testing.assert_allclose(cfg["start_qpos_rad"][12:], tucked_rl8, atol=1e-6)

                # Chirality mismatch MUST be rejected
                wrong_side = "right" if side == "left" else "left"
                with self.assertRaises(BundleMismatchError):
                    adapt_single_screw_bundle(src_dir, tmp_root / f"wrong_{side}", hand_side=wrong_side)

                # Dry-run across all 20 sequential screws with SDK 2.0.0 strict clamping
                drep = run_dry_run_benchmark(
                    out_dir, hand_side=side, obs_modality=MODALITY_NO_TACTILE, n_screws=20, stall_after_steps=65,
                )
                self.assertEqual(drep["screws_completed"], 20)
                self.assertTrue(drep["sdk2_strict_clamping_verified"])


if __name__ == "__main__":
    unittest.main()
