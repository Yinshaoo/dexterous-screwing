"""CPU-only unit & contract tests for upgraded `a32_ph2_screwdriver` (`A3.2_v1.2` + `SDK 2.0.0` + 2x2 + E2E chain).

Run under the RL environment (CPU only, 0 GPUs):
    CUDA_VISIBLE_DEVICES="" /data/shared/yinsh/dexterous-screwing/envs/rl/bin/python \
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
from a32_ph2_screwdriver.deploy_real_e2e_chain import (
    ChainState,
    default_handoff_contract_dict,
    run_e2e_dry_run,
    validate_e2e_handoff_contract,
)
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    DeploymentContractError,
    PH2RealHardwareController,
    run_dry_run,
)
from a32_ph2_screwdriver.rl_env_ph2 import (
    ACT_DIM,
    PH2RewardTracker,
    PRIV_OBS_DIM,
    SUSTAINED_OVER_FORCE_STEPS,
    compute_sdk2_ph2_target_20,
    obs_dims_for_modality,
)
from a32_ph2_screwdriver.tactile_proxy import (
    NON_SKIN_TOUCH_IQ_FEED_NOTE,
    OBS_MODALITY_NO_TACTILE,
    OBS_MODALITY_WITH_TACTILE,
    SDK2_TOUCH_FUN_DATA,
    SDK2_TOUCH_SLOT_NUM,
    TACTILE_CONTRACT_METADATA,
    TACTILE_PROXY_DIM,
    TactileProxyCalibrationDR,
    sanitize_and_encode_tactile_24,
)
from a32_ph2_screwdriver.train_ph2_ppo import (
    PH2AsymmetricActorCriticPolicy,
    WORKER_PY,
    run_smoke,
    verify_zero_privilege_leakage,
)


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


def _write_mock_stage12_reorient_bundle(
    out_dir: Path,
    *,
    hand_side: str,
    obs_modality: str,
    zero_priv_leakage_diff: float = 0.0,
    hand_model: str = A3_HAND_MODEL_V12,
) -> Path:
    """Create a valid pure-NumPy Stage 1-2 reorient deploy bundle matching Demo 1 schema for E2E dry-run tests."""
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
    policy_dim = 148 + (TACTILE_PROXY_DIM if obs_modality == OBS_MODALITY_WITH_TACTILE else 0)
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
    cfg = {
        "task": "demo1_ph2_screwdriver_inhand_reorient",
        "hand_model": hand_model,
        "hand_side": hand_side,
        "obs_modality": obs_modality,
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
    (out_dir / "export_manifest.json").write_text(
        json.dumps({"zero_priv_leakage_diff": zero_priv_leakage_diff, "numpy_vs_pytorch_max_err": 0.0}, indent=2) + "\n"
    )
    return out_dir


class TestPH2ScrewdriverV12Contracts(unittest.TestCase):
    def test_v12_scenes_left_right_multi_size_dr_and_negative_controls(self) -> None:
        """Verify A3.2_v1.2 left+right scenes: 24 hulls, 0 knuckle hits, multi-size zero-penetration, drop & cam-out."""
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

        dr_clearances = {}
        for name, spec in [
            *OOD_EVAL_BUCKETS.items(),
            ("ext_small", ToolGeometrySpec(0.75, 0.80, 0.75, 0.75, 0.040, -0.025)),
            ("ext_large", ToolGeometrySpec(1.30, 1.25, 1.35, 1.35, 0.125, +0.025)),
        ]:
            ci = env.apply_tool_geometry_and_physics(
                spec, handle_mu=0.65, shaft_mu=0.20, pd_kp_scale=0.75, pd_kd_scale=1.25, init_yaw_rad=1.35
            )
            dr_clearances[name] = {
                "min_hh_mm": ci["min_hand_tool_dist_mm"],
                "min_self_mm": ci["min_interfinger_dist_mm"],
            }

        # Mechanism test: external test torque transfers cleanly via PH2 wings -> helical screw
        env.reset()
        for _ in range(15):
            r_mech = env.step(mechanism_test_torque_nm=0.015)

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
            "dr_clearances": dr_clearances,
            "mech_turns": r_mech["screw_turns"],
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
            for bname, clr in s["dr_clearances"].items():
                self.assertGreater(clr["min_hh_mm"], 0.0, f"{side}/{bname} hand-tool penetrated: {clr}")
                self.assertGreater(clr["min_self_mm"], 0.0, f"{side}/{bname} inter-finger penetrated: {clr}")
            self.assertGreater(s["mech_turns"], 0.05)
            self.assertLess(abs(s["bit_off_turns"]), 1e-3)
            self.assertGreater(abs(s["bit_off_tool_turns"]), 0.05)
            self.assertTrue(s["cam_out_detected"])
            self.assertEqual(s["cam_out_bit_contacts"], 0)

    def test_tactile_proxy_contract_nan_and_heavy_dr(self) -> None:
        self.assertEqual(SDK2_TOUCH_FUN_DATA, 0x04)
        self.assertEqual(SDK2_TOUCH_SLOT_NUM, 6)
        self.assertEqual(TACTILE_PROXY_DIM, 24)
        self.assertIn("0x212", NON_SKIN_TOUCH_IQ_FEED_NOTE)
        self.assertEqual(TACTILE_CONTRACT_METADATA["fun_touch_data"], "0x04")

        # NaN / Inf sanitization -> 0.0 + valid_mask = 0
        norm = np.array([2.5, np.nan, np.inf, 0.03, 4.0, -1.0], dtype=np.float64)
        shr = np.array([0.6, 0.2, 0.1, 0.05, np.nan, 0.1], dtype=np.float64)
        enc = sanitize_and_encode_tactile_24(norm, shr, deadzone_n=0.10)
        self.assertEqual(enc.shape, (24,))
        self.assertTrue(np.isfinite(enc).all())
        # Slots 1 (NaN), 2 (Inf), 4 (NaN shear) must have valid_mask == 0 and values == 0
        for bad_slot in (1, 2, 4):
            self.assertEqual(enc[bad_slot], 0.0)
            self.assertEqual(enc[6 + bad_slot], 0.0)
            self.assertEqual(enc[12 + bad_slot], 0.0)
            self.assertEqual(enc[18 + bad_slot], 0.0)
        # Slot 3 below deadzone (0.03 < 0.10) -> valid=1, contact=0, norm=0
        self.assertEqual(enc[18 + 3], 1.0)
        self.assertEqual(enc[12 + 3], 0.0)
        self.assertEqual(enc[3], 0.0)
        # Slot 0 active -> valid=1, contact=1, norm=2.5/5.0=0.5
        self.assertAlmostEqual(float(enc[0]), 0.5, places=5)
        self.assertEqual(enc[12 + 0], 1.0)
        self.assertEqual(enc[18 + 0], 1.0)

        # Heavy calibration DR stays finite even under dropout/NaN injection
        dr = TactileProxyCalibrationDR()
        rng = np.random.default_rng(123)
        summary = dr.reset(rng, dr_level=1.0)
        self.assertGreaterEqual(summary["tactile_gain_min_max"][0], 0.5)
        self.assertLessEqual(summary["tactile_gain_min_max"][1], 2.0)
        for _ in range(30):
            feat = dr.observe(np.array([1.5, 1.2, 1.4, 1.1, 0.0, 0.2]), np.array([0.3, 0.2, 0.3, 0.2, 0.0, 0.0]), rng)
            self.assertEqual(feat.shape, (24,))
            self.assertTrue(np.isfinite(feat).all())

    def test_reward_hacking_immunity(self) -> None:
        z_act = np.zeros(ACT_DIM, dtype=np.float64)
        gentle_f = np.array([2.0, 1.8, 1.7, 1.5, 0.0], dtype=np.float64)

        # 1. Hovering without turning strictly loses reward every step (STEP_COST > max step shaping)
        rt = PH2RewardTracker()
        rt.reset(init_screw_turns=0.0)
        hover_total = 0.0
        for _ in range(40):
            r, term, succ, _ = rt.compute(
                screw_turns=0.0, supported_forward_turns=0.0,
                hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
                tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
                thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
            )
            self.assertFalse(term)
            self.assertFalse(succ)
            self.assertLess(r, 0.0)
            hover_total += r
        self.assertLess(hover_total, -0.5)

        # 2. Forward+backward screw oscillation earns <= 0 net progress after initial peak
        rt2 = PH2RewardTracker()
        rt2.reset(init_screw_turns=0.0)
        r_first, _, _, _ = rt2.compute(
            screw_turns=0.20, supported_forward_turns=0.20,
            hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
            tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
            thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
        )
        self.assertGreater(r_first, 0.0)
        osc_ret = 0.0
        for _ in range(5):
            r_b, _, _, _ = rt2.compute(
                screw_turns=0.05, supported_forward_turns=0.0,
                hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
                tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
                thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
            )
            r_f, _, _, _ = rt2.compute(
                screw_turns=0.20, supported_forward_turns=0.15,
                hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
                tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
                thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
            )
            osc_ret += r_b + r_f
        self.assertLess(osc_ret, -10.0)

        # 3. Cam-out triggers 100% progress revocation (total return strictly negative)
        rt3 = PH2RewardTracker()
        rt3.reset(init_screw_turns=0.0)
        tot = 0.0
        r1, _, _, _ = rt3.compute(
            screw_turns=0.5, supported_forward_turns=0.5,
            hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=gentle_f,
            tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
            thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
        )
        tot += r1
        r_fail, term, succ, reason = rt3.compute(
            screw_turns=0.5, supported_forward_turns=0.0,
            hand_tool_contacts=4, bit_slot_contacts=0, peak_finger_forces_n=gentle_f,
            tool_tilt_deg=22.0, tip_xy_err_mm=6.0, tip_z_lift_mm=5.0, cam_out_detected=True,
            thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
        )
        tot += r_fail
        self.assertTrue(term and not succ)
        self.assertEqual(reason, "cam_out_or_tip_slip")
        self.assertLess(tot, -20.0)

        # 4. Sustained > 4.0 N over-force triggers abort + 100% progress revocation
        rt4 = PH2RewardTracker()
        rt4.reset(init_screw_turns=0.0)
        tot4 = 0.0
        over_f = np.array([5.5, 2.0, 2.0, 1.5, 0.0], dtype=np.float64)
        aborted = False
        for k in range(SUSTAINED_OVER_FORCE_STEPS + 2):
            rk, term, succ, reason = rt4.compute(
                screw_turns=0.1 * (k + 1), supported_forward_turns=0.1,
                hand_tool_contacts=4, bit_slot_contacts=4, peak_finger_forces_n=over_f,
                tool_tilt_deg=1.0, tip_xy_err_mm=0.2, tip_z_lift_mm=0.1, cam_out_detected=False,
                thumb_opp_cos=-0.85, act20=z_act, prev_act20=z_act, prev_prev_act20=z_act, all_finite=True,
            )
            tot4 += rk
            if term:
                aborted = True
                self.assertFalse(succ)
                self.assertIn("sustained_over_force", reason)
                break
        self.assertTrue(aborted)
        self.assertLess(tot4, -20.0)

    def test_sdk2_strict_clamping_and_zero_leakage_both_modalities(self) -> None:
        hand = load_hand_asset(A3_HAND_MODEL_V12, "left")
        q_home = np.clip(np.zeros(20), SDK2_SAFE_LOWER_RAD_20 + 0.05, SDK2_SAFE_UPPER_RAD_20 - 0.05)
        res = np.zeros(20)
        rng = np.random.default_rng(7)
        for k in range(200):
            act = rng.choice([-1.0, 1.0], size=20)
            q_des, res, _ = compute_sdk2_ph2_target_20(
                act, q_home20=q_home, res20_state=res, urdf_lo20=hand.limits[:, 0], urdf_hi20=hand.limits[:, 1], step_idx=k
            )
            deg = rad_to_sdk2_deg(q_des, strict=True)
            _ = rad_to_sdk2_deg(sdk2_deg_to_rad(deg), strict=True)

        # Verify exact 0.0 privilege leakage on BOTH no_tactile (152D) and with_tactile (176D)
        for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
            p_dim, priv_dim, c_dim = obs_dims_for_modality(mod)

            class _DummyEnv(gym.Env):
                def __init__(self):
                    self.observation_space = gym.spaces.Box(-20.0, 20.0, shape=(c_dim,), dtype=np.float32)
                    self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)

                def reset(self, *, seed=None, options=None):
                    return np.zeros(c_dim, dtype=np.float32), {}

                def step(self, action):
                    return np.zeros(c_dim, dtype=np.float32), 0.0, False, True, {}

            vec = DummyVecEnv([_DummyEnv])
            model = PPO(
                PH2AsymmetricActorCriticPolicy,
                vec,
                n_steps=8,
                batch_size=8,
                policy_kwargs={"policy_dim": p_dim, "pi_arch": (64, 64), "vf_arch": (64, 64)},
                device="cpu",
                verbose=0,
            )
            leak = verify_zero_privilege_leakage(model, policy_obs_dim=p_dim, priv_obs_dim=priv_dim)
            self.assertEqual(leak, 0.0)
            vec.close()

    def test_cpu_smoke_2x2_matrix_deployers_and_e2e_chain(self) -> None:
        """Full CPU smoke across left/right x no_tactile/with_tactile + standalone & E2E dry-run + mismatch guards."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Build left and right A3.2_v1.2 scenes in worker env
            build_code = f"""
import json
from pathlib import Path
from a32_ph2_screwdriver.scene_ph2 import build_and_save_v12_scene
out = {{}}
for side in ("left", "right"):
    xml, mp, _ = build_and_save_v12_scene(Path({str(root)!r}) / f"scene_{{side}}", hand_side=side)
    out[side] = str(mp)
print(json.dumps(out))
"""
            scene_metas = _run_worker_python(build_code)
            dual_root = root / "bundles_2x2"
            smoke_bundles: dict[tuple[str, str], Path] = {}

            # 2. Run CPU smoke on ALL 4 cells of the 2x2 matrix!
            for side in ("left", "right"):
                for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
                    run_dir = root / f"smoke_{side}_{mod}"
                    res = run_smoke(
                        scene_metas[side],
                        run_dir,
                        obs_modality=mod,
                        dual_bundle_root=dual_root,
                        n_envs=2,
                        episode_seconds=0.8,
                        n_steps=16,
                        dr_level=0.5,
                        seed=42 if side == "left" else 99,
                        device="cpu",
                    )
                    self.assertEqual(res["zero_priv_leakage_diff"], 0.0)
                    self.assertEqual(res["reload_zero_priv_leakage_diff"], 0.0)
                    self.assertLess(res["numpy_vs_pytorch_max_err"], 1e-6)
                    self.assertTrue((run_dir / "worker_logs" / "worker_00.stderr.log").is_file())
                    self.assertTrue((run_dir / "code_snapshot" / "a32_ph2_screwdriver" / "scene_ph2.py").is_file())
                    self.assertEqual(set(res["ood_eval"].keys()), {"small", "nominal", "large"})
                    smoke_bundles[(side, mod)] = Path(res["bundle_dir"])

            # 3. Validate dual-hand bundles for BOTH modalities + chirality guard rejecting identical weights!
            for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
                manifest = validate_dual_hand_bundle(dual_root / mod, require_both_ready=True, expected_screw_direction="cw_tighten")
                self.assertEqual(manifest["sdk_version"], A3_SDK_VERSION)
                self.assertEqual(manifest["hand_model"], A3_HAND_MODEL_V12)

            # Chirality guard: copying left weights into a right-labeled bundle MUST raise ChiralityViolationError!
            bad_right = root / "bad_mirrored_right"
            bad_right.mkdir()
            left_b = smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)]
            bad_cfg = json.loads((left_b / "deploy_config.json").read_text())
            bad_cfg["hand_side"] = "right"
            (bad_right / "deploy_config.json").write_text(json.dumps(bad_cfg))
            (bad_right / "actor_policy_weights.npz").write_bytes((left_b / "actor_policy_weights.npz").read_bytes())
            with self.assertRaises(ChiralityViolationError):
                update_dual_hand_bundle(dual_root / OBS_MODALITY_NO_TACTILE, side="right", bundle_dir=bad_right)

            # 4. Test deploy_real_screwdriver.py --dry-run across all 4 cells + strict mismatch rejection!
            for side in ("left", "right"):
                for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
                    dry = run_dry_run(smoke_bundles[(side, mod)], hand_side=side, obs_modality=mod, steps=60)
                    self.assertTrue(dry["dry_run_ok"])
                    self.assertLess(dry["mean_latency_ms"], 5.0)
                    self.assertTrue(dry["safe_release_valid"])
                    self.assertTrue(dry["estop_latched_ok"])
                    if side == "right":
                        self.assertIn("left-hand", dry["right_hand_linkage_note"])

            # CLI smoke check for deploy_real_screwdriver.py --dry-run
            cli_env = os.environ.copy()
            cli_env["PYTHONPATH"] = str(REPO_ROOT)
            cli_out = subprocess.check_output(
                [
                    sys.executable, "-m", "a32_ph2_screwdriver.deploy_real_screwdriver",
                    "--hand-side", "left", "--obs-modality", "with_tactile",
                    "--bundle-dir", str(dual_root), "--dry-run", "--dry-run-steps", "40",
                ],
                env=cli_env,
                text=True,
            )
            self.assertTrue(json.loads(cli_out)["dry_run_ok"])

            # Strict mismatch rejections: wrong modality, wrong side, right-hand live without linkage ack
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)], hand_side="left", obs_modality=OBS_MODALITY_WITH_TACTILE)
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)], hand_side="right", obs_modality=OBS_MODALITY_NO_TACTILE)
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(
                    smoke_bundles[("right", OBS_MODALITY_NO_TACTILE)],
                    hand_side="right",
                    obs_modality=OBS_MODALITY_NO_TACTILE,
                    require_right_linkage_ack=True,
                    ack_right_hand_linkage=False,
                )

            # 5. Test deploy_real_e2e_chain.py --dry-run across all 4 cells + strict contract mismatch rejection!
            for side in ("left", "right"):
                for mod in (OBS_MODALITY_NO_TACTILE, OBS_MODALITY_WITH_TACTILE):
                    s12_dir = _write_mock_stage12_reorient_bundle(
                        root / f"mock_s12_{side}_{mod}", hand_side=side, obs_modality=mod
                    )
                    contract = default_handoff_contract_dict(
                        hand_side=side,
                        obs_modality=mod,
                        stage1_2_reorient_bundle=s12_dir,
                        stage4_drive_bundle=smoke_bundles[(side, mod)],
                    )
                    e2e = run_e2e_dry_run(contract, expected_hand_side=side, expected_obs_modality=mod, max_ticks=320)
                    self.assertTrue(e2e["e2e_dry_run_ok"], f"E2E failed for {side}/{mod}: {e2e}")
                    self.assertEqual(e2e["final_state"], ChainState.COMPLETED.value)
                    self.assertEqual(
                        e2e["states_visited"],
                        [
                            ChainState.STAGE1_2_PICKUP_REORIENT.value,
                            ChainState.GATE_12_TO_3_GRASP_HOLD.value,
                            ChainState.STAGE3_ARM_ENGAGE_SLOT.value,
                            ChainState.GATE_3_TO_4_SEAT_CONFIRM.value,
                            ChainState.STAGE4_DRIVE_SCREW.value,
                            ChainState.SAFE_RELEASE_RETRACT.value,
                            ChainState.COMPLETED.value,
                        ],
                    )
                    self.assertLess(e2e["mean_latency_ms"], 5.0)

            # CLI smoke check for deploy_real_e2e_chain.py --dry-run
            c_path = root / "e2e_contract_left_with_tactile.json"
            c_path.write_text(
                json.dumps(
                    default_handoff_contract_dict(
                        hand_side="left",
                        obs_modality=OBS_MODALITY_WITH_TACTILE,
                        stage1_2_reorient_bundle=root / "mock_s12_left_with_tactile",
                        stage4_drive_bundle=smoke_bundles[("left", OBS_MODALITY_WITH_TACTILE)],
                    ),
                    indent=2,
                )
            )
            e2e_cli = subprocess.check_output(
                [
                    sys.executable, "-m", "a32_ph2_screwdriver.deploy_real_e2e_chain",
                    "--contract-json", str(c_path), "--dry-run", "--max-ticks", "320",
                ],
                env=cli_env,
                text=True,
            )
            self.assertTrue(json.loads(e2e_cli)["e2e_dry_run_ok"])

            # E2E contract rejection tests: mismatched Stage 1-2 vs Stage 4 modality, mismatched side, >4N engage force, non-zero leakage
            bad_mod_contract = default_handoff_contract_dict(
                hand_side="left",
                obs_modality=OBS_MODALITY_NO_TACTILE,
                stage1_2_reorient_bundle=root / "mock_s12_left_with_tactile",
                stage4_drive_bundle=smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)],
            )
            with self.assertRaises(DeploymentContractError):
                validate_e2e_handoff_contract(bad_mod_contract)

            bad_force_contract = json.loads(c_path.read_text())
            bad_force_contract["stage3_engage_arm_waypoint"]["max_engage_force_n"] = 6.5
            with self.assertRaises(DeploymentContractError):
                validate_e2e_handoff_contract(bad_force_contract)

            leaky_s12 = _write_mock_stage12_reorient_bundle(
                root / "mock_s12_leaky", hand_side="left", obs_modality=OBS_MODALITY_NO_TACTILE, zero_priv_leakage_diff=1e-4
            )
            bad_leak_contract = default_handoff_contract_dict(
                hand_side="left",
                obs_modality=OBS_MODALITY_NO_TACTILE,
                stage1_2_reorient_bundle=leaky_s12,
                stage4_drive_bundle=smoke_bundles[("left", OBS_MODALITY_NO_TACTILE)],
            )
            with self.assertRaises(DeploymentContractError):
                validate_e2e_handoff_contract(bad_leak_contract)


if __name__ == "__main__":
    unittest.main()
