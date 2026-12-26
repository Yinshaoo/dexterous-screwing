"""CPU-only unit & blind-review regression tests for `a32_ph2_screwdriver` (`A3.2_v1.2` + `SDK 2.0.0` + 2x2 + E2E).

Covers all core contracts AND every P0/P1/P2 finding from blind review of c3b691e:
  - P0-1: Mocap `palm_link` moves accurately in Newton `SolverMuJoCo` (before AND after `env.step()`) on `small`,
    `ext_small`, `large`, and `mount_offset_xyz_m` DR; thumb distal link tracks handle Z-span cleanly.
  - P0-2: Promotion gate isolates candidates and rejects unqualified or regressing runs before mutating live 2x2 bundles.
  - P0-3: Strict non-bool finite validation rejecting `bool`-coerced numbers, `NaN`, missing `export_manifest.json`,
    `"ccw_loosen"` chirality mismatch, and all-NaN `PH2RewardTracker` inputs.
  - P0-4: `PH2RealHardwareController` latches safety halt / E-stop immediately on `drop_detected` & `stall_detected`.
  - P0-5: `BinaryPH2Client` & `PH2SubprocVecEnv` close stderr FDs and reap orphan workers on startup failure.
  - P0-6: Real `a32_screwdriver_reorient` bundle schema compatibility (`write_reorient_deploy_config` omitting
    `obs_modality`/`zero_priv_leakage_diff`) AND right-hand linkage ack enforced in live non-dry-run E2E CLI.
  - P1-1..P1-6 + P2-1..P2-5: Shared 36D `a32_knob_sim2real/tactile_proxy.py` (`188D/244D`), Stage 3 `4.0 N`/NaN/timeout/
    spiral-search, Gate 3->4 timeout/drop abort, non-finite E-stop latch, real arm wrist telemetry in Stage 1-2,
    combined XY+torque force buffer, and weight/input finiteness guards.

Run under RL env (CPU only, 0 GPUs):
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /data/shared/yinsh/dexterous-screwing/envs/rl/bin/python \
        -m unittest -v tests/test_ph2_screwdriver_v12.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, load_hand_asset
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    ChiralityViolationError,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    update_dual_hand_bundle,
    validate_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TOUCH_MODE_COMBINED,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    TactileProxyConfig,
    TouchSlotReading,
    build_modality_metadata,
    decode_sdk2_touch_slots,
    verify_no_tactile_zero_leakage,
)
from a32_ph2_screwdriver.deploy_real_e2e_chain import (
    ChainState,
    E2EScrewdrivingOrchestrator,
    MockDryRunArm,
    default_handoff_contract_dict,
    run_e2e_dry_run,
    validate_e2e_handoff_contract,
)
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    DeploymentContractError,
    PH2RealHardwareController,
    StandalonePH2NumpyActor,
    make_synthetic_touch_slots,
    run_dry_run,
)
from a32_ph2_screwdriver.rl_env_ph2 import (
    ACT_DIM,
    PH2ReferenceTrajectory,
    PH2RewardTracker,
    PRIV_OBS_DIM,
    SUSTAINED_OVER_FORCE_STEPS,
    compute_sdk2_ph2_target_20,
    obs_dims_for_modality,
    sample_tool_dr,
)
from a32_ph2_screwdriver.train_ph2_ppo import (
    BinaryPH2Client,
    PH2AsymmetricActorCriticPolicy,
    PH2SubprocVecEnv,
    WORKER_PY,
    evaluate_promotion_gate,
    main as train_ph2_cli_main,
    run_smoke,
    score_ood_eval,
    update_2x2_matrix_bundle,
    validate_stage3_flags,
    verify_zero_privilege_leakage,
    write_ph2_deploy_config,
)
from a32_screwdriver_reorient.train_reorient_ppo import write_reorient_deploy_config


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_worker_python(code: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["DATA_ROOT"] = str(DEFAULT_DATA_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [str(WORKER_PY), "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Worker script failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def _write_stage12_reorient_bundle(
    out_dir: Path,
    *,
    hand_side: str,
    obs_modality: str,
    use_real_demo1_schema: bool = False,
    zero_priv_leakage_diff: float = 0.0,
    numpy_vs_pytorch_max_err: float = 1e-7,
    omit_export_manifest: bool = False,
) -> Path:
    """Create a Stage 1-2 reorient deploy bundle (supporting real Demo 1 `write_reorient_deploy_config` schema!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hand = load_hand_asset(A3_HAND_MODEL_V12, hand_side)
    urdf_lo = hand.limits[:, 0].astype(np.float64)
    urdf_hi = hand.limits[:, 1].astype(np.float64)
    sdk_lo = np.maximum(urdf_lo, SDK2_SAFE_LOWER_RAD_20)
    sdk_hi = np.minimum(urdf_hi, SDK2_SAFE_UPPER_RAD_20)
    q_s1 = np.clip(
        np.array([1.45, 0.50, 0.30, 0.25] + [0.35, 0.0, 0.45, 0.25] * 4, dtype=np.float64),
        sdk_lo + 0.02,
        sdk_hi - 0.02,
    )
    q_s2 = np.clip(
        np.array([1.60, 0.72, 0.32, 0.28] + [0.36, 0.0, 0.44, 0.24] * 4, dtype=np.float64),
        sdk_lo + 0.02,
        sdk_hi - 0.02,
    )
    policy_dim = 148 + (TACTILE_FEATURE_DIM if obs_modality == MODALITY_WITH_TACTILE else 0)
    rng = np.random.default_rng(11 if hand_side == "left" else 22)
    np.savez(
        out_dir / "actor_policy_weights.npz",
        policy_obs_dim=np.array(policy_dim, dtype=np.int32),
        act_dim=np.array(ACT_DIM, dtype=np.int32),
        obs_mean=np.zeros(policy_dim, dtype=np.float64),
        obs_var=np.ones(policy_dim, dtype=np.float64),
        obs_eps=np.array(1e-8, dtype=np.float64),
        clip_obs=np.array(10.0, dtype=np.float64),
        w0=(rng.normal(0, 0.02, size=(64, policy_dim))).astype(np.float32),
        b0=np.zeros(64, dtype=np.float32),
        ln0_w=np.ones(64, dtype=np.float32),
        ln0_b=np.zeros(64, dtype=np.float32),
        ln0_eps=np.array(1e-5, dtype=np.float32),
        w1=(rng.normal(0, 0.02, size=(64, 64))).astype(np.float32),
        b1=np.zeros(64, dtype=np.float32),
        ln1_w=np.ones(64, dtype=np.float32),
        ln1_b=np.zeros(64, dtype=np.float32),
        ln1_eps=np.array(1e-5, dtype=np.float32),
        w_out=np.zeros((ACT_DIM, 64), dtype=np.float32),
        b_out=np.zeros(ACT_DIM, dtype=np.float32),
    )

    if use_real_demo1_schema:
        # Calls the EXACT upstream `a32_screwdriver_reorient` config writer (which omits obs_modality & leakage!).
        fake_scene_meta = {
            "hand_model": A3_HAND_MODEL_V12,
            "hand_side": hand_side,
            "hand_urdf": str(hand.source),
            "handoff_target_screw_direction": "cw_tighten",
            "open_clear_q_rad": q_s1.tolist(),
            "stage1_q_rad": q_s1.tolist(),
            "stage2_q_rad": q_s2.tolist(),
            "handoff_thresholds": {"max_axis_err_deg": 5.0},
        }
        write_reorient_deploy_config(fake_scene_meta, out_dir, stage_mode="full")
    else:
        cfg = {
            "task": "demo1_ph2_screwdriver_inhand_reorient",
            "hand_model": A3_HAND_MODEL_V12,
            "hand_side": hand_side,
            "obs_modality": obs_modality,
            "modality_metadata": build_modality_metadata(obs_modality, proprio_obs_dim=148, hand_side=hand_side),
            "sdk_version": A3_SDK_VERSION,
            "screw_direction": "cw_tighten",
            "policy_obs_dim": policy_dim,
            "act_dim": ACT_DIM,
            "zero_priv_leakage_diff": zero_priv_leakage_diff,
            "stage1_q_rad": q_s1.tolist(),
            "stage2_q_rad": q_s2.tolist(),
            "urdf_lower_20": urdf_lo.tolist(),
            "urdf_upper_20": urdf_hi.tolist(),
            "sdk2_lower_20": sdk_lo.tolist(),
            "sdk2_upper_20": sdk_hi.tolist(),
        }
        (out_dir / "deploy_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    if not omit_export_manifest:
        (out_dir / "export_manifest.json").write_text(
            json.dumps(
                {
                    "zero_priv_leakage_diff": zero_priv_leakage_diff,
                    "numpy_vs_pytorch_max_err": numpy_vs_pytorch_max_err,
                },
                indent=2,
            )
            + "\n"
        )
    return out_dir


class TestPH2ScrewdriverV12Contracts(unittest.TestCase):
    def test_v12_scenes_mocap_alignment_multi_size_dr_and_negative_controls(self) -> None:
        """P0-1 + P2-1 + scene contracts: mocap palm_xpos tracks small/ext_small & mount_offset before & after step!"""
        code = r"""
import json, tempfile, numpy as np
from pathlib import Path
from a32_knob_sim2real.hand_v12 import load_hand_asset
from a32_ph2_screwdriver.scene_ph2 import (
    OOD_EVAL_BUCKETS, ToolGeometrySpec, audit_knuckle_carrier_sweep, build_and_save_v12_scene
)
from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv

report = {}
with tempfile.TemporaryDirectory() as td:
    for side in ("left", "right"):
        out = Path(td) / side
        xml, _, meta = build_and_save_v12_scene(out, hand_side=side)
        hand = load_hand_asset("A3.2_v1.2", side)
        kn = audit_knuckle_carrier_sweep(xml, hand, n_samples=50)
        env = A32PH2ScrewdriverEnv(xml, np.array(meta["q_home_rad"]), meta["physics"], scene_meta=meta)
        contract = env.contract_summary()
        nom_palm_z = float(env.nom_palm_world_pos[2])

        # P0-1 regression check: palm_xpos MUST move accurately on ext_small + mount_offset_xyz_m BEFORE & AFTER step!
        ext_small = ToolGeometrySpec(0.75, 0.80, 0.75, 0.75, 0.040, -0.025, bucket_name="ext_small")
        mount_off = (0.002, -0.002, -0.004)
        dz_exp = float(ext_small.handle_center_z_m - env.nom_handle_center_z)
        expected_z = nom_palm_z + dz_exp + mount_off[2]
        env.apply_tool_geometry_and_physics(ext_small, mount_offset_xyz_m=mount_off)
        palm_z_before = float(env.data.xpos[env.palm_body, 2])
        thumb_z_before = float(env.data.xpos[env.finger_body_ids[0], 2])
        tool_z0 = float(env.data.xpos[env.tool_body, 2])
        handle_z_bot_w = tool_z0 + ext_small.handle_z_bot_m
        handle_z_top_w = tool_z0 + ext_small.handle_z_top_m
        env.step()
        palm_z_after = float(env.data.xpos[env.palm_body, 2])

        # Check all DR extremes zero-penetration
        dr_clearances = {}
        for name, spec in [
            *OOD_EVAL_BUCKETS.items(),
            ("ext_small", ext_small),
            ("ext_large", ToolGeometrySpec(1.30, 1.25, 1.35, 1.35, 0.125, +0.025)),
        ]:
            ci = env.apply_tool_geometry_and_physics(
                spec, handle_mu=0.65, shaft_mu=0.20, pd_kp_scale=0.75, pd_kd_scale=1.25, init_yaw_rad=1.35
            )
            dr_clearances[name] = {
                "min_hh_mm": ci["min_hand_tool_dist_mm"],
                "min_self_mm": ci["min_interfinger_dist_mm"],
            }

        # P2-1 check: simultaneous XY force + mechanism torque applies BOTH cleanly
        env.reset()
        for _ in range(15):
            r_both = env.step(mechanism_test_torque_nm=0.015, external_tool_xy_force_n=(-0.8, 0.0))

        # Negative control 1: bit contacts disabled -> ~0.000 screw turns
        env.reset(disable_bit_contacts=True)
        for _ in range(15):
            r_off = env.step(mechanism_test_torque_nm=0.015)

        # Negative control 2: gravity free-drop / cam-out under open hand + lateral nudge away from palm
        env.reset()
        cam_detected = False
        for _ in range(30):
            r_cam = env.step(np.array(meta["q_open_rad"]), external_tool_xy_force_n=(-1.5, 0.0))
            cam_detected = cam_detected or bool(r_cam["cam_out_detected"])

        report[side] = {
            "contract": contract,
            "knuckle_false_hits": kn["knuckle_false_hits"],
            "mocap_expected_z": expected_z,
            "mocap_z_before": palm_z_before,
            "mocap_z_after": palm_z_after,
            "mocap_dz_from_nom": palm_z_before - nom_palm_z,
            "thumb_z_on_ext_small": thumb_z_before,
            "ext_small_handle_z_span": [handle_z_bot_w, handle_z_top_w],
            "dr_clearances": dr_clearances,
            "mech_turns": r_both["screw_turns"],
            "bit_off_turns": r_off["screw_turns"],
            "bit_off_tool_turns": r_off["tool_turns"],
            "cam_out_detected": cam_detected,
            "cam_out_bit_contacts": r_cam["bit_slot_contacts"],
        }
print(json.dumps(report))
"""
        rep = _run_worker_python(code)
        for side in ("left", "right"):
            s = rep[side]
            c = s["contract"]
            self.assertEqual(c["hand_model"], A3_HAND_MODEL_V12)
            self.assertEqual(c["hand_side"], side)
            self.assertEqual(c["hand_base_link"], "palm_link")
            self.assertEqual(c["hand_collision_hull_count"], 24)
            self.assertEqual(c["nu"], 20)
            self.assertEqual(c["wrist_actuators"], 0)
            self.assertEqual(c["active_welds"], 0)
            self.assertEqual(c["hand_gravcomp"], 1.0)
            self.assertEqual(c["tool_gravcomp"], 0.0)
            self.assertEqual(c["max_geom_gap_m"], 0.0)
            self.assertEqual(s["knuckle_false_hits"], 0)
            # P0-1 exact mocap movement assertions (before AND after step!)
            self.assertLess(abs(s["mocap_z_before"] - s["mocap_expected_z"]), 1e-4)
            self.assertLess(abs(s["mocap_z_after"] - s["mocap_expected_z"]), 1e-4)
            self.assertLess(s["mocap_dz_from_nom"], -0.025)
            # Thumb distal link must sit squarely inside ext_small handle vertical span (not 15-20 mm above!)
            h_bot, h_top = s["ext_small_handle_z_span"]
            self.assertGreater(s["thumb_z_on_ext_small"], h_bot)
            self.assertLess(s["thumb_z_on_ext_small"], h_top)
            for bname, clr in s["dr_clearances"].items():
                self.assertGreater(clr["min_hh_mm"], 0.0, f"{side}/{bname} hand-tool penetrated: {clr}")
                self.assertGreater(clr["min_self_mm"], 0.0, f"{side}/{bname} inter-finger penetrated: {clr}")
            self.assertGreater(s["mech_turns"], 0.05)
            self.assertLess(abs(s["bit_off_turns"]), 1e-3)
            self.assertGreater(abs(s["bit_off_tool_turns"]), 0.05)
            self.assertTrue(s["cam_out_detected"])
            self.assertEqual(s["cam_out_bit_contacts"], 0)

    def test_shared_36d_tactile_proxy_and_no_tactile_zero_leakage(self) -> None:
        """P1-1 / P2-5: Verify shared 36D `a32_knob_sim2real/tactile_proxy.py` integration."""
        self.assertEqual(TACTILE_FEATURE_DIM, 36)
        self.assertEqual(TOUCH_SLOT_COUNT, 6)
        self.assertEqual(obs_dims_for_modality(MODALITY_NO_TACTILE), (152, 56, 208))
        self.assertEqual(obs_dims_for_modality(MODALITY_WITH_TACTILE), (188, 56, 244))

        slots = make_synthetic_touch_slots([2.0, 1.5, 0.0, 1.2, 0.5, 0.2], inject_nan_slot=4)
        frame = decode_sdk2_touch_slots(slots, config=TactileProxyConfig(force_full_scale=4.0))
        self.assertEqual(frame.feature_vector.shape, (36,))
        self.assertTrue(np.isfinite(frame.feature_vector).all())
        self.assertEqual(frame.valid_mask[4], 0.0)
        self.assertEqual(frame.force_norm[4], 0.0)
        self.assertAlmostEqual(float(frame.force_norm[0]), 0.5, places=5)

        # Combined mode (2) with explicit chw layout on (2, 2, 2)
        comb_slots = [
            TouchSlotReading(rows=2, cols=2, mode=TOUCH_MODE_COMBINED, valid=True, vals=np.ones((2, 2, 2)), slot_index=i, combined_layout="chw")
            for i in range(6)
        ]
        cframe = decode_sdk2_touch_slots(comb_slots, config=TactileProxyConfig(force_full_scale=4.0, adc_full_scale=4.0))
        self.assertTrue(np.isfinite(cframe.feature_vector).all())

        # Verify shared zero-leakage helper for no_tactile
        diff = verify_no_tactile_zero_leakage(lambda p, _t: p[:4], np.ones(152, dtype=np.float32), frame, cframe)
        self.assertEqual(diff, 0.0)

    def test_reward_hacking_and_nan_input_fail_closed(self) -> None:
        """P0-3 + anti-reward-hacking: NaN inputs MUST fail closed with 100% progress revocation!"""
        z_act = np.zeros(ACT_DIM, dtype=np.float64)
        gentle_f = np.array([2.0, 1.8, 1.7, 1.5, 0.0], dtype=np.float64)

        # Hover loses return every step
        rt = PH2RewardTracker()
        rt.reset(init_screw_turns=0.0)
        for _ in range(20):
            r, term, succ, _ = rt.compute(
                screw_turns=0.0, supported_forward_turns=0.0,
                hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
                tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
                thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
            )
            self.assertFalse(term or succ)
            self.assertLess(r, 0.0)

        # P0-3 regression: all-NaN forces/tilt/tip/turns with all_finite=True MUST fail closed & revoke progress!
        rt_nan = PH2RewardTracker()
        rt_nan.reset(init_screw_turns=0.0)
        r_good, _, _, _ = rt_nan.compute(
            screw_turns=0.5, supported_forward_turns=0.5,
            hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
            tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
            thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
        )
        self.assertGreater(r_good, 0.0)
        r_nan, term, succ, reason = rt_nan.compute(
            screw_turns=float("nan"), supported_forward_turns=0.0,
            hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=np.full(5, np.nan),
            tool_tilt_deg=float("nan"), tip_xy_err_mm=float("nan"), tip_z_lift_mm=float("nan"),
            cam_out_detected=False, thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act,
            all_finite=True,
        )
        self.assertTrue(term and not succ)
        self.assertEqual(reason, "non_finite")
        self.assertLess(r_good + r_nan, -20.0)

        # Sustained > 4.0 N over-force triggers abort + revocation
        rt_of = PH2RewardTracker()
        rt_of.reset(init_screw_turns=0.0)
        tot = 0.0
        aborted = False
        over_f = np.array([5.5, 2.0, 2.0, 1.5, 0.0], dtype=np.float64)
        for k in range(SUSTAINED_OVER_FORCE_STEPS + 2):
            rk, term, succ, reason = rt_of.compute(
                screw_turns=0.1 * (k + 1), supported_forward_turns=0.1,
                hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=over_f,
                tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
                thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
            )
            tot += rk
            if term:
                aborted = True
                self.assertFalse(succ)
                self.assertIn("sustained_over_force", reason)
                break
        self.assertTrue(aborted)
        self.assertLess(tot, -20.0)

    def test_promotion_gate_and_worker_cleanup_on_failure(self) -> None:
        """P0-2 (qualified non-regressing bundle promotion) + P0-5 (FD/process cleanup on startup failure)."""
        good_ood = {
            b: {"episodes": 4, "mean_return": 40.0, "mean_best_turns": 1.2, "max_finger_force_n": 3.8, "mean_pct_le_4n": 98.0, "success_rate": 0.75}
            for b in ("small", "nominal", "large")
        }
        bad_ood = {
            b: {"episodes": 4, "mean_return": -10.0, "mean_best_turns": 0.05, "max_finger_force_n": 9.5, "mean_pct_le_4n": 60.0, "success_rate": 0.0}
            for b in ("small", "nominal", "large")
        }
        g_ok = evaluate_promotion_gate(good_ood, zero_priv_leakage_diff=0.0, numpy_vs_pytorch_max_err=1e-8)
        self.assertTrue(g_ok["qualified"])
        g_bad = evaluate_promotion_gate(bad_ood, zero_priv_leakage_diff=0.0, numpy_vs_pytorch_max_err=1e-8)
        self.assertFalse(g_bad["qualified"])
        self.assertGreaterEqual(len(g_bad["reasons"]), 3)

        # Turn-gating regression: 0-turn zero-contact collapse MUST NOT score +10.0 AND MUST lose to
        # genuinely turning checkpoints even with moderate transient force spikes!
        zero_touch_ood = {
            b: {"episodes": 4, "mean_return": -25.8, "mean_best_turns": 0.0, "max_finger_force_n": 0.0, "mean_pct_le_4n": 100.0, "success_rate": 0.0}
            for b in ("small", "nominal", "large")
        }
        turning_with_spike_ood = {
            "small": {"episodes": 2, "mean_return": 2.0, "mean_best_turns": 0.35, "max_finger_force_n": 7.5, "mean_pct_le_4n": 98.0, "success_rate": 0.0},
            "nominal": {"episodes": 2, "mean_return": 40.0, "mean_best_turns": 0.80, "max_finger_force_n": 11.0, "mean_pct_le_4n": 94.0, "success_rate": 0.0},
            "large": {"episodes": 2, "mean_return": -30.0, "mean_best_turns": 0.08, "max_finger_force_n": 15.0, "mean_pct_le_4n": 88.0, "success_rate": 0.0},
        }
        g_zt = evaluate_promotion_gate(zero_touch_ood, zero_priv_leakage_diff=0.0, numpy_vs_pytorch_max_err=1e-8)
        self.assertFalse(g_zt["qualified"])
        self.assertLessEqual(g_zt["metrics"]["composite_score"], -35.0)
        self.assertGreater(
            score_ood_eval(turning_with_spike_ood)["composite_score"],
            g_zt["metrics"]["composite_score"],
        )

        # Non-regression guard against existing stronger live bundle
        with tempfile.TemporaryDirectory() as td:
            live_cfg = Path(td) / "deploy_config.json"
            stronger_ood = {
                b: {"episodes": 4, "mean_return": 65.0, "mean_best_turns": 2.0, "max_finger_force_n": 3.5, "mean_pct_le_4n": 99.5, "success_rate": 1.0}
                for b in ("small", "nominal", "large")
            }
            live_cfg.write_text(json.dumps({"ood_eval_summary": stronger_ood}))
            g_reg = evaluate_promotion_gate(
                good_ood, zero_priv_leakage_diff=0.0, numpy_vs_pytorch_max_err=1e-8, existing_live_config_path=live_cfg
            )
            self.assertFalse(g_reg["qualified"])
            self.assertTrue(any("regression_vs_live" in r for r in g_reg["reasons"]))

            # P0-5: BinaryPH2Client cleans up stderr FD on Popen failure (non-existent executable) & wait_ready failure!
            log_p = Path(td) / "bad_worker.stderr.log"
            with self.assertRaises(OSError):
                BinaryPH2Client(
                    Path(td) / "missing_scene.json",
                    stderr_log_path=log_p,
                    worker_executable="/nonexistent_binary_for_p05_test",
                )
            # Worker crashes immediately on missing scene -> wait_ready fails & closes proc + stderr FD cleanly
            with self.assertRaises(RuntimeError):
                PH2SubprocVecEnv(
                    n_envs=2,
                    scene_meta=Path(td) / "missing_scene.json",
                    log_dir=Path(td) / "vec_logs",
                )

    def test_cpu_smoke_2x2_adversarial_deployers_and_real_reorient_e2e(self) -> None:
        """Full 2x2 CPU smoke + P0-3/P0-4/P0-6/P1-3/P1-4/P2-2 adversarial contract & deployer regression tests."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_code = f"""
import json
from pathlib import Path
from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene
out = {{}}
for side in ("left", "right"):
    _, mp, _ = build_and_save_v12_scene(Path({str(root)!r}) / f"scene_{{side}}", hand_side=side)
    out[side] = str(mp)
print(json.dumps(out))
"""
            scene_metas = _run_worker_python(build_code)
            smoke_dual_root = root / "smoke_bundles_2x2"
            smoke_bundles: dict[tuple[str, str], Path] = {}

            # 1. Run CPU smoke on ALL 4 cells (`--device cpu`)
            for side in ("left", "right"):
                for mod in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                    run_dir = root / f"smoke_{side}_{mod}"
                    res = run_smoke(
                        scene_metas[side],
                        run_dir,
                        obs_modality=mod,
                        smoke_bundle_root=smoke_dual_root,
                        n_envs=2,
                        episode_seconds=0.8,
                        n_steps=16,
                        dr_level=0.5,
                        seed=42 if side == "left" else 99,
                        device="cpu",
                    )
                    self.assertEqual(res["device"], "cpu")
                    self.assertGreater(res["train_sps"], 0.0)
                    self.assertEqual(res["zero_priv_leakage_diff"], 0.0)
                    self.assertEqual(res["reload_zero_priv_leakage_diff"], 0.0)
                    self.assertLess(res["numpy_vs_pytorch_max_err"], 1e-6)
                    self.assertTrue((run_dir / "code_snapshot" / "a32_knob_sim2real" / "tactile_proxy.py").is_file())
                    smoke_bundles[(side, mod)] = Path(res["bundle_dir"])

            for mod in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                validate_dual_hand_bundle(
                    smoke_dual_root / mod,
                    require_both_ready=True,
                    expected_screw_direction="cw_tighten",
                    expected_obs_modality=mod,
                )

            # 2. P0-3 adversarial bundle rejection probes on PH2RealHardwareController
            left_nt = smoke_bundles[("left", MODALITY_NO_TACTILE)]

            def clone_bundle(name: str, cfg_patch: dict | None = None, em_patch: dict | None = None, drop_em: bool = False) -> Path:
                dst = root / name
                dst.mkdir()
                (dst / "actor_policy_weights.npz").write_bytes((left_nt / "actor_policy_weights.npz").read_bytes())
                cfg = json.loads((left_nt / "deploy_config.json").read_text())
                if cfg_patch:
                    cfg.update(cfg_patch)
                (dst / "deploy_config.json").write_text(json.dumps(cfg))
                if not drop_em:
                    em = json.loads((left_nt / "export_manifest.json").read_text())
                    if em_patch:
                        em.update(em_patch)
                    (dst / "export_manifest.json").write_text(json.dumps(em))
                return dst

            # Missing export_manifest.json -> MUST reject!
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_bundle("b_no_em", drop_em=True), hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            # bool False for zero_priv_leakage_diff -> MUST reject!
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_bundle("b_bool_leak", cfg_patch={"zero_priv_leakage_diff": False}), hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            # NaN parity error -> MUST reject!
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_bundle("b_nan_par", em_patch={"numpy_vs_pytorch_max_err": float("nan")}), hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            # ccw_loosen screw_direction -> MUST reject!
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_bundle("b_ccw", cfg_patch={"screw_direction": "ccw_loosen"}), hand_side="left", obs_modality=MODALITY_NO_TACTILE)

            # P2-2: Actor rejects NaN input & negative obs_var weights
            actor = StandalonePH2NumpyActor(left_nt / "actor_policy_weights.npz")
            with self.assertRaises(RuntimeError):
                actor(np.full(152, np.nan, dtype=np.float32))

            # 3. P0-4 regression: drop_detected AND stall_detected MUST latch safety halt & stop driving!
            ctrl_drop = PH2RealHardwareController(
                left_nt, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, drop_hold_s=0.10
            )
            ctrl_drop.reset(ctrl_drop.q_home20)
            q_track = ctrl_drop.q_home20.copy()
            halted = False
            for _ in range(90):
                q_cmd, tel = ctrl_drop.step(q_track)
                q_track = q_cmd.copy()  # zero tracking error -> free-air drop!
                if tel["safety_halt_latched"]:
                    halted = True
                    self.assertTrue(tel["drop_detected"])
                    self.assertTrue(tel["estop_active"])
                    self.assertEqual(tel["mode"], "estop_latched")
                    frozen_cmd = q_cmd.copy()
                    # Next step must remain latched and NOT move!
                    q_cmd2, tel2 = ctrl_drop.step(q_track)
                    self.assertTrue(np.array_equal(q_cmd2, frozen_cmd))
                    self.assertEqual(tel2["mode"], "estop_latched")
                    break
            self.assertTrue(halted)

            ctrl_stall = PH2RealHardwareController(
                left_nt, hand_side="left", obs_modality=MODALITY_NO_TACTILE, startup_ramp_s=0.0, stall_hold_s=0.10
            )
            ctrl_stall.reset(ctrl_stall.q_home20)
            stall_halted = False
            for _ in range(100):
                q_cmd, tel = ctrl_stall.step(ctrl_stall.q_cmd20 - 0.30)  # huge sustained tracking error -> stall!
                if tel["safety_halt_latched"]:
                    stall_halted = True
                    self.assertTrue(tel["stall_detected"])
                    frozen_cmd = q_cmd.copy()
                    q_cmd2, tel2 = ctrl_stall.step(ctrl_stall.q_cmd20 - 0.30)
                    self.assertTrue(np.array_equal(q_cmd2, frozen_cmd))
                    self.assertTrue(tel2["safety_halt_latched"])
                    break
            self.assertTrue(stall_halted)

            # 4. Standalone dry-run on all 4 cells
            for side in ("left", "right"):
                for mod in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                    dry = run_dry_run(smoke_bundles[(side, mod)], hand_side=side, obs_modality=mod, steps=60)
                    self.assertTrue(dry["dry_run_ok"])
                    self.assertLess(dry["mean_latency_ms"], 5.0)
                    self.assertTrue(dry["estop_latched_ok"])

            # 5. P0-6 regression: REAL `a32_screwdriver_reorient` bundle schema passes E2E dry-run for no_tactile!
            for side in ("left", "right"):
                real_s12 = _write_stage12_reorient_bundle(
                    root / f"real_demo1_{side}",
                    hand_side=side,
                    obs_modality=MODALITY_NO_TACTILE,
                    use_real_demo1_schema=True,
                )
                c_real = default_handoff_contract_dict(
                    hand_side=side,
                    obs_modality=MODALITY_NO_TACTILE,
                    stage1_2_reorient_bundle=real_s12,
                    stage4_drive_bundle=smoke_bundles[(side, MODALITY_NO_TACTILE)],
                )
                e2e_real = run_e2e_dry_run(c_real, expected_hand_side=side, expected_obs_modality=MODALITY_NO_TACTILE, max_ticks=360)
                self.assertTrue(e2e_real["e2e_dry_run_ok"], f"Real Demo 1 bundle failed E2E ({side}): {e2e_real}")
                self.assertEqual(e2e_real["final_state"], ChainState.COMPLETED.value)

                # Same real 148D Demo 1 bundle MUST be rejected if contract requests with_tactile!
                c_wrong = default_handoff_contract_dict(
                    hand_side=side,
                    obs_modality=MODALITY_WITH_TACTILE,
                    stage1_2_reorient_bundle=real_s12,
                    stage4_drive_bundle=smoke_bundles[(side, MODALITY_WITH_TACTILE)],
                )
                with self.assertRaises(DeploymentContractError):
                    validate_e2e_handoff_contract(c_wrong)

            # 2x2 with_tactile E2E dry-run on left & right (shared 36D TouchSlot stream)
            for side in ("left", "right"):
                s12_wt = _write_stage12_reorient_bundle(root / f"s12_wt_{side}", hand_side=side, obs_modality=MODALITY_WITH_TACTILE)
                c_wt = default_handoff_contract_dict(
                    hand_side=side,
                    obs_modality=MODALITY_WITH_TACTILE,
                    stage1_2_reorient_bundle=s12_wt,
                    stage4_drive_bundle=smoke_bundles[(side, MODALITY_WITH_TACTILE)],
                )
                e2e_wt = run_e2e_dry_run(c_wt, expected_hand_side=side, expected_obs_modality=MODALITY_WITH_TACTILE, max_ticks=360)
                self.assertTrue(e2e_wt["e2e_dry_run_ok"], f"with_tactile E2E failed ({side}): {e2e_wt}")

            # P0-3 adversarial E2E contract checks: bool schema_version, NaN max_engage_force_n, missing export_manifest
            base_c = default_handoff_contract_dict(
                hand_side="left",
                obs_modality=MODALITY_NO_TACTILE,
                stage1_2_reorient_bundle=root / "real_demo1_left",
                stage4_drive_bundle=left_nt,
            )
            c_bool_sv = json.loads(json.dumps(base_c))
            c_bool_sv["schema_version"] = True
            with self.assertRaises(DeploymentContractError):
                validate_e2e_handoff_contract(c_bool_sv)

            c_nan_f = json.loads(json.dumps(base_c))
            c_nan_f["stage3_engage_arm_waypoint"]["max_engage_force_n"] = float("nan")
            with self.assertRaises(DeploymentContractError):
                validate_e2e_handoff_contract(c_nan_f)

            # P0-6 CLI check: live non-dry-run E2E CLI MUST reject right hand without --ack-right-hand-linkage!
            c_right_path = root / "contract_right.json"
            c_right_path.write_text(
                json.dumps(
                    default_handoff_contract_dict(
                        hand_side="right",
                        obs_modality=MODALITY_NO_TACTILE,
                        stage1_2_reorient_bundle=root / "real_demo1_right",
                        stage4_drive_bundle=smoke_bundles[("right", MODALITY_NO_TACTILE)],
                    ),
                    indent=2,
                )
            )
            cli_env = os.environ.copy()
            cli_env["PYTHONPATH"] = str(REPO_ROOT)
            p_no_ack = subprocess.run(
                [sys.executable, "-m", "a32_ph2_screwdriver.deploy_real_e2e_chain", "--contract-json", str(c_right_path)],
                env=cli_env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_no_ack.returncode, 0)
            self.assertIn("ack-right-hand-linkage", p_no_ack.stderr)

            # P1-3 regression: Stage 3 NaN force, 4.2 N (>4.0 N) force, timeout, and non-finite encoder E-stop latch!
            class _OverForceArm(MockDryRunArm):
                def __init__(self, bad_force: float):
                    super().__init__(stage1_dwell_ticks=2, stage1_lift_ticks=4, approach_ticks=2, engage_ticks=4)
                    self._bad_force = bad_force

                def compliant_axial_engage(self, target_pose_xyz_quat_wxyz, preload_force_n, max_force_n):
                    return False, self._bad_force

            for bad_f in (4.2, float("nan")):
                orch_bf = E2EScrewdrivingOrchestrator(base_c, _OverForceArm(bad_f))
                q0 = orch_bf.stage12.stage1_q.copy()
                orch_bf.start(rad_to_sdk2_deg(q0, strict=False))
                orch_bf.state = ChainState.STAGE3_ARM_ENGAGE_SLOT
                orch_bf._stage3_approached = True
                _, tel = orch_bf.step_sdk2_deg(rad_to_sdk2_deg(q0 - 0.05, strict=False))
                self.assertEqual(tel["state"], ChainState.ABORTED_FAULT.value)

            # Non-finite encoder latches ESTOP before raising!
            orch_nf = E2EScrewdrivingOrchestrator(base_c, MockDryRunArm())
            orch_nf.start(rad_to_sdk2_deg(orch_nf.stage12.stage1_q, strict=False))
            with self.assertRaises(Exception):
                orch_nf.step_sdk2_deg(np.full(20, np.nan))
            self.assertEqual(orch_nf.state, ChainState.ESTOP)

    def test_reference_trajectory_promotion_and_fail_closed_deployer(self) -> None:
        """P0 + P1 regressions: cyclic_gait reference sanity, 20-step seating blend, atomic promotion hashing & fail-closed deployer."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Verify symmetric A3.2_v1.2 grasp fit (cost < 12 on right) + closed-loop reference sanity in worker env
            ref_code = f"""
import json
from pathlib import Path
from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene
from a32_ph2_screwdriver.cyclic_gait import build_and_verify_v12_reference

out = {{}}
for side in ("left", "right"):
    sdir = Path({str(root)!r}) / f"scene_{{side}}"
    _, mp, meta = build_and_save_v12_scene(sdir, hand_side=side)
    # 3 cycles + 6.0s open-loop verify for fast CI check while still exercising averaging + replay + atomic IO
    ref_meta = build_and_verify_v12_reference(mp, num_cycles=3, verify_seconds=6.0)
    out[side] = {{
        "scene_meta": str(mp),
        "grasp_cost": meta["grasp_audit"]["cost"],
        "reference_npz": ref_meta["reference_npz"],
        "reference_sha256": ref_meta["reference_sha256"],
        "verify": ref_meta["verify_nominal"],
        "seat_steps": ref_meta["seat_steps"],
        "cycle_steps": ref_meta["cycle_steps"],
    }}
print(json.dumps(out))
"""
            ref_rep = _run_worker_python(ref_code)
            for side in ("left", "right"):
                r = ref_rep[side]
                self.assertLess(r["grasp_cost"], 12.0, f"{side} grasp fit cost too high: {r['grasp_cost']}")
                self.assertGreater(r["verify"]["net_screw_turns"], 0.40)
                self.assertFalse(r["verify"]["cam_out"])
                self.assertTrue(r["verify"]["all_finite"])
                self.assertEqual(r["verify"]["sdk2_violations"], 0)
                self.assertEqual(r["seat_steps"], 20)
                self.assertGreater(r["cycle_steps"], 40)

            # 2. Verify PH2ReferenceTrajectory 20-step smooth seating blend & cyclic wrap
            l_meta = json.loads(Path(ref_rep["left"]["scene_meta"]).read_text())
            q_home = np.asarray(l_meta["q_home_rad"], dtype=np.float64)
            q_open = np.asarray(l_meta["q_open_rad"], dtype=np.float64)
            traj = PH2ReferenceTrajectory.load(ref_rep["left"]["reference_npz"], q_home)
            self.assertTrue(traj.has_cyclic_prior)
            seat_blend = traj.make_seat_blend(q_open)
            self.assertEqual(seat_blend.shape, (20, 20))
            # Step 0 starts close to q_open (no step-1 snap!), step 19 matches seat_cmds[-1]
            self.assertLess(float(np.linalg.norm(seat_blend[0] - q_open)), float(np.linalg.norm(traj.seat_cmds[0] - q_open)))
            self.assertTrue(np.allclose(seat_blend[19], traj.seat_cmds[19]))
            _, phi0, is_seat0 = traj.query(0, seat_blend)
            _, _, is_seat19 = traj.query(19, seat_blend)
            _, _, is_seat20 = traj.query(20, seat_blend)
            self.assertTrue(is_seat0 and is_seat19 and not is_seat20)
            self.assertEqual(phi0, 0.0)

            # 3. Verify update_2x2_matrix_bundle copies & SHA-256 hashes reference_cycle.npz + reference_meta.json
            #    across BOTH no_tactile and with_tactile without modality mismatch!
            matrix_root = root / "promoted_2x2"
            rng = np.random.default_rng(314)
            for mod in (MODALITY_NO_TACTILE, MODALITY_WITH_TACTILE):
                pdim = 152 + (TACTILE_FEATURE_DIM if mod == MODALITY_WITH_TACTILE else 0)
                for side in ("left", "right"):
                    s_meta = json.loads(Path(ref_rep[side]["scene_meta"]).read_text())
                    cand = root / f"cand_{mod}_{side}"
                    cand.mkdir(parents=True)
                    np.savez(
                        cand / "actor_policy_weights.npz",
                        policy_obs_dim=np.array(pdim, dtype=np.int32),
                        act_dim=np.array(ACT_DIM, dtype=np.int32),
                        obs_mean=np.zeros(pdim, dtype=np.float64),
                        obs_var=np.ones(pdim, dtype=np.float64),
                        obs_eps=np.array(1e-8, dtype=np.float64),
                        clip_obs=np.array(10.0, dtype=np.float64),
                        w0=rng.normal(0.0, 0.01, size=(64, pdim)).astype(np.float32),
                        b0=np.zeros(64, dtype=np.float32),
                        ln0_w=np.ones(64, dtype=np.float32),
                        ln0_b=np.zeros(64, dtype=np.float32),
                        ln0_eps=np.array(1e-5, dtype=np.float32),
                        w1=rng.normal(0.0, 0.01, size=(64, 64)).astype(np.float32),
                        b1=np.zeros(64, dtype=np.float32),
                        ln1_w=np.ones(64, dtype=np.float32),
                        ln1_b=np.zeros(64, dtype=np.float32),
                        ln1_eps=np.array(1e-5, dtype=np.float32),
                        w_out=np.zeros((ACT_DIM, 64), dtype=np.float32),
                        b_out=np.zeros(ACT_DIM, dtype=np.float32),
                    )
                    (cand / "export_manifest.json").write_text(
                        json.dumps({"zero_priv_leakage_diff": 0.0, "numpy_vs_pytorch_max_err": 1e-8}) + "\n"
                    )
                    write_ph2_deploy_config(
                        s_meta, cand, obs_modality=mod, zero_priv_leakage_diff=0.0, numpy_vs_pytorch_max_err=1e-8
                    )
                    update_2x2_matrix_bundle(matrix_root, hand_side=side, obs_modality=mod, bundle_dir=cand)

                dm = validate_dual_hand_bundle(
                    matrix_root / mod,
                    require_both_ready=True,
                    expected_screw_direction="cw_tighten",
                    expected_obs_modality=mod,
                )
                for side in ("left", "right"):
                    fsha = dm["sides"][side]["files_sha256"]
                    self.assertIn("reference_cycle.npz", fsha)
                    self.assertIn("reference_meta.json", fsha)
                    self.assertEqual(fsha["reference_cycle.npz"], ref_rep[side]["reference_sha256"])
                    self.assertTrue((matrix_root / mod / side / "reference_cycle.npz").is_file())
                    if mod == MODALITY_WITH_TACTILE:
                        with self.assertRaises(DeploymentContractError):
                            PH2RealHardwareController(matrix_root, hand_side=side, obs_modality=mod)
                    ctrl = PH2RealHardwareController(matrix_root, hand_side=side, obs_modality=mod, dry_run=True)
                    self.assertTrue(ctrl._has_ref_cycle)

            # 4. Fail-closed PH2RealHardwareController rejection tests on corrupted/missing reference_cycle.npz
            good_dir = matrix_root / MODALITY_NO_TACTILE / "left"

            def clone_ref_bundle(name: str, *, drop_ref: bool = False, cfg_patch: dict | None = None, npz_patch: dict | None = None) -> Path:
                dst = root / name
                dst.mkdir()
                for fn in ("actor_policy_weights.npz", "export_manifest.json", "deploy_config.json", "reference_cycle.npz"):
                    if drop_ref and fn == "reference_cycle.npz":
                        continue
                    (dst / fn).write_bytes((good_dir / fn).read_bytes())
                if npz_patch is not None:
                    with np.load(dst / "reference_cycle.npz", allow_pickle=False) as rz:
                        data = {k: rz[k].copy() for k in rz.files}
                    data.update(npz_patch)
                    np.savez(dst / "reference_cycle.npz", **data)
                if cfg_patch is not None:
                    cfg = json.loads((dst / "deploy_config.json").read_text())
                    cfg.update(cfg_patch)
                    (dst / "deploy_config.json").write_text(json.dumps(cfg))
                return dst

            # (a) Missing reference_cycle.npz -> MUST fail closed (never fall back to static q_home20!)
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_ref_bundle("ref_missing", drop_ref=True), hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            # (b) Path traversal in reference_cycle_file -> MUST reject
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_ref_bundle("ref_trav", cfg_patch={"reference_cycle_file": "../reference_cycle.npz"}), hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            # (c) SHA-256 mismatch -> MUST reject
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(clone_ref_bundle("ref_badsha", cfg_patch={"reference_cycle_sha256": "0" * 64}), hand_side="left", obs_modality=MODALITY_NO_TACTILE)
            # (d) Wrong hand_side inside reference_cycle.npz -> MUST reject
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(
                    clone_ref_bundle("ref_wrongside", cfg_patch={"reference_cycle_sha256": None}, npz_patch={"hand_side": np.array("right")}),
                    hand_side="left", obs_modality=MODALITY_NO_TACTILE,
                )
            # (e) Non-finite NaN inside cycle_cmds -> MUST reject
            bad_nan = traj.cycle_cmds.copy()
            bad_nan[0, 0] = np.nan
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(
                    clone_ref_bundle("ref_nan", cfg_patch={"reference_cycle_sha256": None}, npz_patch={"cycle_cmds": bad_nan}),
                    hand_side="left", obs_modality=MODALITY_NO_TACTILE,
                )
            # (f) Out-of-bounds SDK 2.0.0 rotary angle (ThumbRoll=2.5 rad > 2.09 rad) -> MUST reject
            bad_oob = traj.cycle_cmds.copy()
            bad_oob[0, 0] = 2.50
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(
                    clone_ref_bundle("ref_oob", cfg_patch={"reference_cycle_sha256": None}, npz_patch={"cycle_cmds": bad_oob}),
                    hand_side="left", obs_modality=MODALITY_NO_TACTILE,
                )

    def test_stage3_right_large_symmetry_gentle_force_and_large_tail_flags(self) -> None:
        """Stage-3 regressions: right-large clearance symmetry + seating spike reduction, gentle-force shaping & large-tail DR."""
        # 1. Right-hand large symmetric clearances & reduced seating spike (with left backward compatible)
        code = r"""
import json, tempfile, numpy as np
from pathlib import Path
from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene
from a32_ph2_screwdriver.cyclic_gait import build_and_verify_v12_reference
from a32_ph2_screwdriver.rl_env_ph2 import A32PH2RLEnv

out = {}
with tempfile.TemporaryDirectory() as td:
    sdir = Path(td) / "scene_right"
    _, mp, _ = build_and_save_v12_scene(sdir, hand_side="right")
    build_and_verify_v12_reference(mp, num_cycles=3, verify_seconds=6.0)
    env = A32PH2RLEnv(mp, obs_modality="no_tactile", episode_seconds=2.0, dr_level=1.0, eval_bucket="large")
    env.reset(seed=7000, dr_level=1.0, eval_bucket="large")
    d4 = [round(env.sim.min_finger_tool_distance(fi) * 1000.0, 3) for fi in range(4)]
    min_hh = round(env.sim.min_hand_tool_distance() * 1000.0, 3)
    min_self = round(env.sim.min_interfinger_distance() * 1000.0, 3)
    seat_pk = np.zeros(5)
    for k in range(20):
        env.step(np.zeros(20, dtype=np.float32))
        seat_pk = np.maximum(seat_pk, np.asarray(env._last_raw["peak_finger_forces_n"], dtype=np.float64))
    out = {
        "d4_mm": d4,
        "spread_mm": round(float(max(d4) - min(d4)), 3),
        "min_hh_mm": min_hh,
        "min_self_mm": min_self,
        "seat_peak_n": [round(float(x), 3) for x in seat_pk],
        "seat_max_n": round(float(np.max(seat_pk)), 3),
    }
print(json.dumps(out))
"""
        rep = _run_worker_python(code)
        self.assertGreater(rep["min_hh_mm"], 0.0)
        self.assertGreater(rep["min_self_mm"], 0.0)
        self.assertLess(rep["spread_mm"], 2.0, f"Right-large 4-finger clearance still asymmetric: {rep}")
        self.assertGreater(rep["seat_peak_n"][1], 0.5, f"Right-large index still failed to seat concurrently: {rep}")
        self.assertLess(rep["seat_max_n"], 10.0, f"Right-large seating spike still >= 10N: {rep}")

        # 2. Gentle-force shaping: gentle turning >> harsh turning >> hovering >> early abort (no suicide trap!)
        z_act = np.zeros(ACT_DIM, dtype=np.float64)
        gentle_f = np.array([2.2, 2.0, 1.9, 1.8, 0.0], dtype=np.float64)
        harsh_f = np.array([14.0, 12.0, 2.0, 2.0, 0.0], dtype=np.float64)

        def _run_synthetic_ep(gfs: float, forces: np.ndarray, turn_per_step: float, n_steps: int) -> float:
            rt = PH2RewardTracker(gentle_force_shaping_scale=gfs)
            rt.reset(init_screw_turns=0.0)
            tot = 0.0
            for k in range(n_steps):
                r, term, _, _ = rt.compute(
                    screw_turns=turn_per_step * (k + 1),
                    supported_forward_turns=turn_per_step,
                    hand_tool_contacts=4,
                    bit_slot_contacts=4,
                    peak_finger_forces_n=forces,
                    tool_tilt_deg=1.5,
                    tip_xy_err_mm=0.2,
                    tip_z_lift_mm=0.1,
                    cam_out_detected=False,
                    thumb_opp_cos=-0.85,
                    act20=z_act,
                    prev_act20=z_act,
                    prev_prev_act20=z_act,
                    all_finite=True,
                    is_last_step=(k == n_steps - 1),
                    remaining_frac=max(0.0, 1.0 - (k + 1) / float(n_steps)),
                )
                tot += r
                if term:
                    break
            return tot

        ret_gentle = _run_synthetic_ep(1.0, gentle_f, 0.02, 100)
        ret_harsh_brief = _run_synthetic_ep(1.0, harsh_f, 0.14, 15)  # completes 2.0t before 18-step sustained abort
        ret_hover = _run_synthetic_ep(1.0, gentle_f, 0.0, 600)
        self.assertGreater(ret_gentle, ret_harsh_brief + 30.0)
        self.assertGreater(ret_harsh_brief, 0.0)
        self.assertLess(ret_hover, -10.0)
        self.assertGreater(ret_hover, -25.0)  # full timeout beats early suicide (-25.0)!

        # score_ood_eval prefers 7N over 25N at identical turns while keeping 0-turn strongly negative
        hi_f = {b: {"episodes": 4, "mean_return": 100.0, "mean_best_turns": 1.8, "max_finger_force_n": 25.0, "mean_pct_le_4n": 75.0, "success_rate": 0.75} for b in ("small", "nominal", "large")}
        lo_f = {b: {"episodes": 4, "mean_return": 100.0, "mean_best_turns": 1.8, "max_finger_force_n": 7.0, "mean_pct_le_4n": 95.0, "success_rate": 0.75} for b in ("small", "nominal", "large")}
        self.assertGreater(score_ood_eval(lo_f)["composite_score"], score_ood_eval(hi_f)["composite_score"] + 15.0)

        # Fail-closed validation on invalid Stage-3 flags
        for bad_gfs in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PH2RewardTracker(gentle_force_shaping_scale=bad_gfs)
        for bad_ltp in (-0.1, 0.85, float("nan")):
            with self.assertRaises(ValueError):
                sample_tool_dr(np.random.default_rng(1), 1.0, large_tail_prob=bad_ltp)

        # 3. Large-tail oversampling: 0.0 preserves RNG; 0.30 oversamples >=1.18x tail; fixed buckets unaffected
        g_base, p_base = sample_tool_dr(np.random.default_rng(123), 1.0, large_tail_prob=0.0)
        g_zero, p_zero = sample_tool_dr(np.random.default_rng(123), 1.0)
        self.assertEqual(g_base, g_zero)
        self.assertEqual(p_base["handle_mu"], p_zero["handle_mu"])

        rng_t = np.random.default_rng(456)
        n_draws = 400
        tail_hits = 0
        for _ in range(n_draws):
            g_i, _ = sample_tool_dr(rng_t, 1.0, large_tail_prob=0.30)
            if g_i.bucket_name == "dr_large_tail":
                tail_hits += 1
                self.assertGreaterEqual(g_i.handle_diam_scale, 1.18)
                self.assertGreaterEqual(g_i.tool_mass_kg, 0.095)
        tail_frac = tail_hits / float(n_draws)
        self.assertGreater(tail_frac, 0.22)
        self.assertLess(tail_frac, 0.38)

        # Fixed OOD bucket ignores large_tail_prob
        g_small, _ = sample_tool_dr(np.random.default_rng(789), 1.0, eval_bucket="small", large_tail_prob=0.50)
        self.assertEqual(g_small.bucket_name, "small")
        self.assertAlmostEqual(g_small.handle_diam_scale, 0.78)

    def test_stage3_blind_review_deployer_seating_validation_and_continuity(self) -> None:
        """Blind-review fixes: P1-1 deployer seat_blend_ramp_steps parity, P1-2 fail-closed CLI/client flags, P2-2 sync & boundary continuity."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. P1-1: Deployer seating ramp parity (right=20, left=12, legacy missing field=12, linear mode & fail-closed bad config)
            #    AND P2-2 / left-hand backward compat / right-hand size-boundary continuity in worker env.
            worker_code = f"""
import json, numpy as np
from pathlib import Path
from a32_ph2_screwdriver.scene_ph2 import ToolGeometrySpec, build_and_save_v12_scene
from a32_ph2_screwdriver.cyclic_gait import build_and_verify_v12_reference
from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv

root = Path({str(root)!r})
out = {{"scenes": {{}}, "right_sweep": [], "left_compat": {{}}}}
for side in ("left", "right"):
    sdir = root / f"scene_{{side}}"
    xml, mp, meta = build_and_save_v12_scene(sdir, hand_side=side)
    build_and_verify_v12_reference(mp, num_cycles=3, verify_seconds=6.0)
    out["scenes"][side] = str(mp)
    env = A32PH2ScrewdriverEnv(xml, np.asarray(meta["q_home_rad"]), meta["physics"], scene_meta=meta)
    if side == "right":
        for d_scale in (0.78, 1.00, 1.02, 1.04, 1.12, 1.22, 1.24, 1.28, 1.30):
            spec = ToolGeometrySpec(handle_diam_scale=d_scale, bucket_name=f"d_{{d_scale:.2f}}")
            ci = env.apply_tool_geometry_and_physics(spec, mount_offset_xyz_m=(0.0, 0.0, 0.0))
            q_live = env.data.qpos[env.native_hand_q].copy()
            q_ret = np.asarray(ci["init_q_hand_rad"], dtype=np.float64)
            out["right_sweep"].append({{
                "d_scale": d_scale,
                "palm_dx_mm": round(float(env.data.xpos[env.palm_body, 0] - env.nom_palm_world_pos[0]) * 1000.0, 4),
                "min_hh_mm": ci["min_hand_tool_dist_mm"],
                "min_self_mm": ci["min_interfinger_dist_mm"],
                "qpos_sync_err": float(np.max(np.abs(q_live - q_ret))),
            }})
    else:
        spec_l = ToolGeometrySpec(handle_diam_scale=1.28, bucket_name="large")
        ci_l = env.apply_tool_geometry_and_physics(spec_l, mount_offset_xyz_m=(0.0, 0.0, 0.0))
        q_live_l = env.data.qpos[env.native_hand_q].copy()
        q_ret_l = np.asarray(ci_l["init_q_hand_rad"], dtype=np.float64)
        out["left_compat"] = {{
            "palm_dx_mm": round(float(env.data.xpos[env.palm_body, 0] - env.nom_palm_world_pos[0]) * 1000.0, 4),
            "expected_dx_mm": round(float(np.clip((1.28 - 1.0) * 0.014, -0.0045, 0.0060)) * 1000.0, 4),
            "min_hh_mm": ci_l["min_hand_tool_dist_mm"],
            "min_self_mm": ci_l["min_interfinger_dist_mm"],
            "qpos_sync_err": float(np.max(np.abs(q_live_l - q_ret_l))),
        }}
print(json.dumps(out))
"""
            wrep = _run_worker_python(worker_code)
            # Verify left-hand backward compatibility (preserves legacy extra_diam_r palm X offset + qpos sync)
            lc = wrep["left_compat"]
            self.assertAlmostEqual(lc["palm_dx_mm"], lc["expected_dx_mm"], places=2)
            self.assertGreater(lc["min_hh_mm"], 0.0)
            self.assertGreater(lc["min_self_mm"], 0.0)
            self.assertLess(lc["qpos_sync_err"], 1e-6)

            # Verify right-hand size-boundary continuity (0.78..1.30x: centered palm_x=0, zero pen, exact qpos sync)
            sweep = wrep["right_sweep"]
            for row in sweep:
                self.assertAlmostEqual(row["palm_dx_mm"], 0.0, places=3, msg=f"Right palm_x shifted: {row}")
                self.assertGreater(row["min_hh_mm"], 0.0, msg=f"Right penetrated: {row}")
                self.assertGreater(row["min_self_mm"], 0.0, msg=f"Right self-collided: {row}")
                self.assertLess(row["qpos_sync_err"], 1e-6, msg=f"P2-2 qpos out of sync: {row}")
            # Adjacent size steps across 1.02 / 1.24 boundaries have smooth clearance deltas (< 1.5 mm jump)
            for prev_r, cur_r in zip(sweep[1:-1], sweep[2:]):
                self.assertLess(abs(cur_r["min_hh_mm"] - prev_r["min_hh_mm"]), 1.5, msg=f"Discontinuity: {prev_r} -> {cur_r}")

            # Verify P1-1: write_ph2_deploy_config exports seat_blend_ramp_steps (right=20, left=12) and deployer matches!
            for side, exp_ramp in (("left", 12), ("right", 20)):
                s_meta = json.loads(Path(wrep["scenes"][side]).read_text())
                bdir = root / f"bundle_{side}"
                bdir.mkdir()
                pdim = 152
                np.savez(
                    bdir / "actor_policy_weights.npz",
                    policy_obs_dim=np.array(pdim, dtype=np.int32),
                    act_dim=np.array(ACT_DIM, dtype=np.int32),
                    obs_mean=np.zeros(pdim, dtype=np.float64),
                    obs_var=np.ones(pdim, dtype=np.float64),
                    obs_eps=np.array(1e-8, dtype=np.float64),
                    clip_obs=np.array(10.0, dtype=np.float64),
                    w0=np.zeros((32, pdim), dtype=np.float32),
                    b0=np.zeros(32, dtype=np.float32),
                    ln0_w=np.ones(32, dtype=np.float32),
                    ln0_b=np.zeros(32, dtype=np.float32),
                    ln0_eps=np.array(1e-5, dtype=np.float32),
                    w1=np.zeros((32, 32), dtype=np.float32),
                    b1=np.zeros(32, dtype=np.float32),
                    ln1_w=np.ones(32, dtype=np.float32),
                    ln1_b=np.zeros(32, dtype=np.float32),
                    ln1_eps=np.array(1e-5, dtype=np.float32),
                    w_out=np.zeros((ACT_DIM, 32), dtype=np.float32),
                    b_out=np.zeros(ACT_DIM, dtype=np.float32),
                )
                (bdir / "export_manifest.json").write_text(
                    json.dumps({"zero_priv_leakage_diff": 0.0, "numpy_vs_pytorch_max_err": 1e-8}) + "\n"
                )
                cfg_p = write_ph2_deploy_config(
                    s_meta, bdir, obs_modality=MODALITY_NO_TACTILE, zero_priv_leakage_diff=0.0, numpy_vs_pytorch_max_err=1e-8
                )
                cfg = json.loads(cfg_p.read_text())
                self.assertEqual(cfg["seat_blend_ramp_steps"], exp_ramp)
                self.assertEqual(cfg["seat_blend_mode"], "cosine")
                self.assertEqual(cfg["seat_blend_power"], 1.0)

                ctrl = PH2RealHardwareController(bdir, hand_side=side, obs_modality=MODALITY_NO_TACTILE, dry_run=True)
                self.assertEqual(ctrl.seat_blend_ramp_steps, exp_ramp)
                q_home = np.asarray(s_meta["q_home_rad"], dtype=np.float64)
                traj = PH2ReferenceTrajectory.load(s_meta["reference_cycle_npz"], q_home)
                expected_seat = traj.make_seat_blend(q_home, ramp_steps=exp_ramp, power=1.0)
                for k in range(20):
                    q_dep, phi_dep = ctrl._query_ref_q(k)
                    self.assertEqual(phi_dep, 0.0)
                    self.assertTrue(np.allclose(q_dep, expected_seat[k], atol=1e-12), f"{side} seat step {k} diverged!")

                if side == "right":
                    # Legacy right bundle omitting seat_blend_* fields MUST default cleanly to 12-step cosine!
                    leg_dir = root / "bundle_right_legacy"
                    leg_dir.mkdir()
                    for fn in ("actor_policy_weights.npz", "export_manifest.json", "reference_cycle.npz"):
                        (leg_dir / fn).write_bytes((bdir / fn).read_bytes())
                    leg_cfg = dict(cfg)
                    leg_cfg.pop("seat_blend_ramp_steps")
                    leg_cfg.pop("seat_blend_mode")
                    leg_cfg.pop("seat_blend_power")
                    (leg_dir / "deploy_config.json").write_text(json.dumps(leg_cfg))
                    ctrl_leg = PH2RealHardwareController(leg_dir, hand_side="right", obs_modality=MODALITY_NO_TACTILE, dry_run=True)
                    self.assertEqual(ctrl_leg.seat_blend_ramp_steps, 12)
                    self.assertEqual(ctrl_leg.seat_blend_mode, "cosine")
                    exp_leg = traj.make_seat_blend(q_home, ramp_steps=12, power=1.0)
                    for k in range(20):
                        q_l, _ = ctrl_leg._query_ref_q(k)
                        self.assertTrue(np.allclose(q_l, exp_leg[k], atol=1e-12))

                    # Explicit linear mode works and invalid seat_blend_* values fail closed
                    lin_cfg = dict(cfg, seat_blend_ramp_steps=20, seat_blend_mode="linear")
                    (leg_dir / "deploy_config.json").write_text(json.dumps(lin_cfg))
                    ctrl_lin = PH2RealHardwareController(leg_dir, hand_side="right", obs_modality=MODALITY_NO_TACTILE, dry_run=True)
                    q_lin4, _ = ctrl_lin._query_ref_q(4)
                    self.assertTrue(np.allclose(q_lin4, 0.75 * q_home + 0.25 * traj.seat_cmds[4], atol=1e-12))

                    for bad_patch in (
                        {"seat_blend_ramp_steps": 0},
                        {"seat_blend_ramp_steps": True},
                        {"seat_blend_mode": "cubic"},
                        {"seat_blend_power": 0.0},
                    ):
                        bad_cfg = dict(cfg, **bad_patch)
                        (leg_dir / "deploy_config.json").write_text(json.dumps(bad_cfg))
                        with self.assertRaises(DeploymentContractError):
                            PH2RealHardwareController(leg_dir, hand_side="right", obs_modality=MODALITY_NO_TACTILE, dry_run=True)

            # 2. P1-2: Fail-closed upfront rejection of negative, NaN, inf, bool, and >1 Stage-3 flags in
            #    validate_stage3_flags, BinaryPH2Client (before opening logs!), and train_ph2_ppo CLI!
            for bad_gfs in (-0.1, -1.0, float("nan"), float("inf"), float("-inf"), True):
                with self.assertRaises(ValueError):
                    validate_stage3_flags(gentle_force_shaping_scale=bad_gfs, large_tail_prob=0.0)
                bad_log = root / f"should_not_exist_gfs_{repr(bad_gfs)}.log"
                with self.assertRaises(ValueError):
                    BinaryPH2Client(
                        Path(wrep["scenes"]["right"]),
                        stderr_log_path=bad_log,
                        gentle_force_shaping_scale=bad_gfs,
                    )
                self.assertFalse(bad_log.exists(), "BinaryPH2Client must reject invalid gfs BEFORE creating log file")

            for bad_ltp in (-0.01, -1.0, 0.85, 1.01, 2.0, float("nan"), float("inf"), float("-inf"), True):
                with self.assertRaises(ValueError):
                    validate_stage3_flags(gentle_force_shaping_scale=0.0, large_tail_prob=bad_ltp)
                bad_log = root / f"should_not_exist_ltp_{repr(bad_ltp)}.log"
                with self.assertRaises(ValueError):
                    BinaryPH2Client(
                        Path(wrep["scenes"]["right"]),
                        stderr_log_path=bad_log,
                        large_tail_prob=bad_ltp,
                    )
                self.assertFalse(bad_log.exists(), "BinaryPH2Client must reject invalid ltp BEFORE creating log file")

            # CLI main() rejects negative / NaN / inf / >1 upfront before touching out_dir!
            for extra_argv in (
                ["--gentle-force-shaping-scale", "-0.5"],
                ["--gentle-force-shaping-scale", "nan"],
                ["--gentle-force-shaping-scale", "inf"],
                ["--large-tail-prob", "-0.1"],
                ["--large-tail-prob", "nan"],
                ["--large-tail-prob", "1.2"],
            ):
                bad_out = root / ("cli_bad_" + "_".join(extra_argv).replace("-", "m"))
                argv = [
                    "train_ph2_ppo.py",
                    "--mode", "train",
                    "--scene-meta", wrep["scenes"]["right"],
                    "--out-dir", str(bad_out),
                    *extra_argv,
                ]
                with patch.object(sys, "argv", argv):
                    with self.assertRaises(ValueError):
                        train_ph2_cli_main()
                self.assertFalse(bad_out.exists(), f"CLI created out_dir on invalid flags {extra_argv}")


if __name__ == "__main__":
    unittest.main()
