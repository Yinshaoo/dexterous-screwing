"""Unit tests covering origin/main@3aaa1f2 audit fixes, tactile contracts, 20-screw DR/tactile, and opt-in DR hooks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from a32_knob_sim2real.deploy_real_hand import Sim2RealKnobController
from a32_knob_sim2real.gait_math import (
    ACT_DIM as S2R_ACT_DIM,
    POLICY_OBS_DIM as S2R_PROPRIO_DIM,
    TACTILE_SIM_FORCE_FULL_SCALE_N,
)
from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    TACTILE_FEATURE_DIM,
    TACTILE_TAXEL_AGGREGATION_NOTE,
    TASK_TACTILE_CONTRACTS,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    TactileContractError,
    TactileProxyConfig,
    TouchSlotReading,
    build_modality_metadata,
    decode_sdk2_touch_slots,
    get_task_tactile_contract,
    tactile_contract_check,
    validate_tactile_scale_compatibility,
)
from a32_multi_knob.deploy_real_multi_screw import (
    ArmHandoffInterface,
    BundleMismatchError,
    RealMultiScrewController,
    adapt_single_screw_bundle,
)
from a32_multi_knob.run_all20_v12 import _resolve_tactile_runtime_contract
from a32_ph2_screwdriver.deploy_real_screwdriver import (
    ACT_DIM as PH2_ACT_DIM,
    POLICY_PROPRIO_DIM as PH2_PROPRIO_DIM,
    DeploymentContractError,
    PH2RealHardwareController,
)
from a32_ph2_screwdriver.rl_env_ph2 import sample_tool_dr


def _write_dummy_actor_npz(path: Path, *, obs_dim: int, act_dim: int) -> None:
    h0, h1 = 16, 16
    np.savez(
        path,
        policy_obs_dim=np.int64(obs_dim),
        act_dim=np.int64(act_dim),
        obs_mean=np.zeros(obs_dim, dtype=np.float64),
        obs_var=np.ones(obs_dim, dtype=np.float64),
        obs_eps=np.float64(1e-8),
        clip_obs=np.float64(10.0),
        w0=np.zeros((h0, obs_dim), dtype=np.float32),
        b0=np.zeros(h0, dtype=np.float32),
        ln0_w=np.ones(h0, dtype=np.float32),
        ln0_b=np.zeros(h0, dtype=np.float32),
        ln0_eps=np.float64(1e-5),
        w1=np.zeros((h1, h0), dtype=np.float32),
        b1=np.zeros(h1, dtype=np.float32),
        ln1_w=np.ones(h1, dtype=np.float32),
        ln1_b=np.zeros(h1, dtype=np.float32),
        ln1_eps=np.float64(1e-5),
        w_out=np.zeros((act_dim, h1), dtype=np.float32),
        b_out=np.zeros(act_dim, dtype=np.float32),
    )


def _make_single_screw_bundle(
    bdir: Path,
    *,
    hand_side: str = "left",
    modality: str = MODALITY_WITH_TACTILE,
    calibrated: bool = False,
    omit_scale_key: bool = False,
) -> Path:
    bdir.mkdir(parents=True, exist_ok=True)
    pdim = S2R_PROPRIO_DIM + (TACTILE_FEATURE_DIM if modality == MODALITY_WITH_TACTILE else 0)
    _write_dummy_actor_npz(bdir / "actor_policy_weights.npz", obs_dim=pdim, act_dim=S2R_ACT_DIM)
    mod_meta = build_modality_metadata(
        modality,
        proprio_obs_dim=S2R_PROPRIO_DIM,
        hand_side=hand_side,
        calibrated_for_hardware=calibrated,
    )
    lo20 = SDK2_SAFE_LOWER_RAD_20.tolist()
    hi20 = SDK2_SAFE_UPPER_RAD_20.tolist()
    start20 = np.clip(np.zeros(20, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20).tolist()
    cfg = {
        **mod_meta,
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": modality,
        "sdk_version": A3_SDK_VERSION,
        "screw_direction": "cw_tighten",
        "start_qpos_rad": start20,
        "nominal_qpos_rad": start20,
        "urdf_lower_20": lo20,
        "urdf_upper_20": hi20,
        "policy_lower_12": lo20[:12],
        "policy_upper_12": hi20[:12],
        "gait_knots_12": np.zeros((8, 12), dtype=np.float64).tolist(),
    }
    if modality == MODALITY_WITH_TACTILE and not omit_scale_key:
        cfg["tactile_sim_force_full_scale_n"] = float(TACTILE_SIM_FORCE_FULL_SCALE_N)
    (bdir / "deploy_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    exp = {
        "npz_path": str(bdir / "actor_policy_weights.npz"),
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": modality,
        "policy_obs_dim": pdim,
        "act_dim": S2R_ACT_DIM,
        "zero_priv_leakage_diff": 0.0,
        "numpy_vs_pytorch_max_err": 1.0e-7,
    }
    (bdir / "export_manifest.json").write_text(json.dumps(exp, indent=2) + "\n")
    return bdir


def _make_ph2_bundle(
    bdir: Path,
    *,
    hand_side: str = "left",
    modality: str = MODALITY_WITH_TACTILE,
    calibrated: bool = False,
) -> Path:
    bdir.mkdir(parents=True, exist_ok=True)
    pdim = PH2_PROPRIO_DIM + (TACTILE_FEATURE_DIM if modality == MODALITY_WITH_TACTILE else 0)
    _write_dummy_actor_npz(bdir / "actor_policy_weights.npz", obs_dim=pdim, act_dim=PH2_ACT_DIM)
    mod_meta = build_modality_metadata(
        modality,
        proprio_obs_dim=PH2_PROPRIO_DIM,
        hand_side=hand_side,
        calibrated_for_hardware=calibrated,
    )
    lo20 = SDK2_SAFE_LOWER_RAD_20.tolist()
    hi20 = SDK2_SAFE_UPPER_RAD_20.tolist()
    q0 = np.clip(np.zeros(20, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20).tolist()
    cfg = {
        "hand_model": A3_HAND_MODEL_V12,
        "sdk_version": A3_SDK_VERSION,
        "hand_side": hand_side,
        "screw_direction": "cw_tighten",
        "obs_modality": modality,
        "policy_obs_dim": pdim,
        "zero_priv_leakage_diff": 0.0,
        "numpy_vs_pytorch_max_err": 1.0e-7,
        "modality_metadata": mod_meta,
        "q_home_rad": q0,
        "q_open_rad": q0,
        "urdf_lower_20": lo20,
        "urdf_upper_20": hi20,
        "sdk2_lower_20": lo20,
        "sdk2_upper_20": hi20,
    }
    (bdir / "deploy_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    exp = {
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": hand_side,
        "obs_modality": modality,
        "policy_obs_dim": pdim,
        "zero_priv_leakage_diff": 0.0,
        "numpy_vs_pytorch_max_err": 1.0e-7,
    }
    (bdir / "export_manifest.json").write_text(json.dumps(exp, indent=2) + "\n")
    return bdir


class _DummyLiveArm(ArmHandoffInterface):
    def __init__(self) -> None:
        self._xyz = np.zeros(3, dtype=np.float64)
        self._locked = True

    def current_xyz_m(self) -> np.ndarray:
        return self._xyz.copy()

    def is_locked(self) -> bool:
        return self._locked

    def lock_for_tightening(self) -> None:
        self._locked = True

    def move_to_waypoint(self, waypoint, *, hand_verified_open: bool, confirm_hook=None):
        self._xyz = np.array([waypoint.xy_m[0], waypoint.xy_m[1], waypoint.engage_z_m], dtype=np.float64)
        self._locked = True
        return {"ok": True}


class TestTactile6xAndCrossTaskContracts(unittest.TestCase):
    def test_per_task_tactile_contracts_and_aggregation_caveat(self) -> None:
        self.assertEqual(set(TASK_TACTILE_CONTRACTS.keys()), {"single_screw", "multi_screw", "ph2_screwdriver"})
        s_c = get_task_tactile_contract("single_screw")
        m_c = get_task_tactile_contract("multi_screw")
        p_c = get_task_tactile_contract("ph2_screwdriver")
        self.assertAlmostEqual(s_c.force_full_scale_n, 6.0)
        self.assertEqual(s_c.centroid_axes, "local_xy")
        self.assertAlmostEqual(s_c.finger_centroid_scale_m, 0.015)
        self.assertAlmostEqual(m_c.force_full_scale_n, 4.0)
        self.assertEqual(m_c.centroid_axes, "zero_placeholder")
        self.assertAlmostEqual(p_c.force_full_scale_n, 4.0)
        self.assertEqual(p_c.centroid_axes, "local_xz")
        self.assertAlmostEqual(p_c.finger_centroid_scale_m, 0.018)
        self.assertIn("mean", TACTILE_TAXEL_AGGREGATION_NOTE)
        self.assertIn("sum", TACTILE_TAXEL_AGGREGATION_NOTE)
        self.assertIn("max", TACTILE_TAXEL_AGGREGATION_NOTE)

        # Scale compatibility helper fails closed on 6.0 N vs 4.0 N mismatch
        validate_tactile_scale_compatibility(6.0, 6.0)
        with self.assertRaises(TactileContractError):
            validate_tactile_scale_compatibility(6.0, 4.0, context="unit_test")

        # tactile_contract_check enforces expected_force_full_scale_n when declared in bundle metadata
        meta_6n = build_modality_metadata(
            MODALITY_WITH_TACTILE,
            proprio_obs_dim=S2R_PROPRIO_DIM,
            extra={"tactile_sim_force_full_scale_n": 6.0},
        )
        tactile_contract_check(
            meta_6n,
            expected_modality=MODALITY_WITH_TACTILE,
            expected_force_full_scale_n=6.0,
        )
        with self.assertRaises(TactileContractError):
            tactile_contract_check(
                meta_6n,
                expected_modality=MODALITY_WITH_TACTILE,
                expected_force_full_scale_n=4.0,
            )

        # Verify localized multi-taxel contact dilution under mean vs sum/max
        grid = np.zeros((4, 4), dtype=np.float64)
        grid[1, 1] = 3.0  # single active taxel with 3.0 N on 4x4 grid
        slots = [
            TouchSlotReading(rows=4, cols=4, mode=TOUCH_MODE_FORCE, valid=True, vals=grid if i == 0 else np.zeros((4, 4)))
            for i in range(TOUCH_SLOT_COUNT)
        ]
        f_mean = decode_sdk2_touch_slots(slots, config=TactileProxyConfig(force_full_scale=6.0, taxel_aggregation="mean"))
        f_max = decode_sdk2_touch_slots(slots, config=TactileProxyConfig(force_full_scale=6.0, taxel_aggregation="max"))
        f_sum = decode_sdk2_touch_slots(slots, config=TactileProxyConfig(force_full_scale=6.0, taxel_aggregation="sum"))
        self.assertAlmostEqual(float(f_mean.force_norm[0]), 3.0 / 6.0 / 16.0, places=6)
        self.assertAlmostEqual(float(f_max.force_norm[0]), 0.5, places=6)
        self.assertAlmostEqual(float(f_sum.force_norm[0]), 0.5, places=6)

    def test_deploy_real_hand_default_force_full_scale_is_6n(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _make_single_screw_bundle(Path(tmp) / "wt", modality=MODALITY_WITH_TACTILE, omit_scale_key=True)
            ctrl = Sim2RealKnobController(bdir, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=True)
            self.assertAlmostEqual(ctrl.tactile_config.force_full_scale, 6.0, places=6)
            # 3.0 N reading must normalize to 0.50 (NOT clip to 1.0 as with old 1.0 N bug!)
            slots = [
                TouchSlotReading(
                    rows=2,
                    cols=2,
                    mode=TOUCH_MODE_FORCE,
                    valid=True,
                    vals=np.full((2, 2), 3.0 if i == 0 else 0.0, dtype=np.float64),
                    slot_index=i,
                )
                for i in range(TOUCH_SLOT_COUNT)
            ]
            frame = ctrl._resolve_tactile_frame(touch_slots=slots, tactile_frame=None, combined_layout=None)
            assert frame is not None
            self.assertAlmostEqual(float(frame.force_norm[0]), 0.5, places=6)

    def test_fail_closed_uncalibrated_tactile_in_live_mode_all_3_deployers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Single-screw Sim2RealKnobController
            s_uncal = _make_single_screw_bundle(root / "s_uncal", modality=MODALITY_WITH_TACTILE, calibrated=False)
            s_cal = _make_single_screw_bundle(root / "s_cal", modality=MODALITY_WITH_TACTILE, calibrated=True)
            with self.assertRaises(TactileContractError):
                Sim2RealKnobController(s_uncal, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=False)
            ctrl_s_opt = Sim2RealKnobController(
                s_uncal,
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                dry_run=False,
                allow_uncalibrated_tactile=True,
            )
            self.assertAlmostEqual(ctrl_s_opt.tactile_config.force_full_scale, 6.0, places=6)
            ctrl_s_dry = Sim2RealKnobController(s_uncal, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=True)
            self.assertTrue(ctrl_s_dry.dry_run)
            ctrl_s_cal = Sim2RealKnobController(s_cal, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=False)
            self.assertFalse(ctrl_s_cal.dry_run)

            # 2. Multi-screw RealMultiScrewController (also verifies 6.0 N scale propagation on adapted bundle!)
            m_uncal = adapt_single_screw_bundle(s_uncal, root / "m_uncal", hand_side="left", obs_modality=MODALITY_WITH_TACTILE)
            m_cal = adapt_single_screw_bundle(s_cal, root / "m_cal", hand_side="left", obs_modality=MODALITY_WITH_TACTILE)
            with self.assertRaises(BundleMismatchError):
                RealMultiScrewController(
                    m_uncal,
                    hand_side="left",
                    obs_modality=MODALITY_WITH_TACTILE,
                    arm=_DummyLiveArm(),
                    hardware_confirm_hook=lambda _wp: True,
                    dry_run=False,
                )
            ctrl_m_opt = RealMultiScrewController(
                m_uncal,
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                arm=_DummyLiveArm(),
                hardware_confirm_hook=lambda _wp: True,
                dry_run=False,
                allow_uncalibrated_tactile=True,
            )
            self.assertAlmostEqual(ctrl_m_opt.tactile_cfg.force_full_scale, 6.0, places=6)
            ctrl_m_cal = RealMultiScrewController(
                m_cal,
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                arm=_DummyLiveArm(),
                hardware_confirm_hook=lambda _wp: True,
                dry_run=False,
            )
            self.assertAlmostEqual(ctrl_m_cal.tactile_cfg.force_full_scale, 6.0, places=6)

            # 3. PH2 PH2RealHardwareController
            p_uncal = _make_ph2_bundle(root / "p_uncal", modality=MODALITY_WITH_TACTILE, calibrated=False)
            p_cal = _make_ph2_bundle(root / "p_cal", modality=MODALITY_WITH_TACTILE, calibrated=True)
            with self.assertRaises(DeploymentContractError):
                PH2RealHardwareController(p_uncal, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=False)
            ctrl_p_opt = PH2RealHardwareController(
                p_uncal,
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                dry_run=False,
                allow_uncalibrated_tactile=True,
            )
            self.assertAlmostEqual(ctrl_p_opt.tactile_cfg.force_full_scale, 4.0, places=6)
            ctrl_p_dry = PH2RealHardwareController(p_uncal, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=True)
            self.assertTrue(ctrl_p_dry.dry_run)
            ctrl_p_cal = PH2RealHardwareController(p_cal, hand_side="left", obs_modality=MODALITY_WITH_TACTILE, dry_run=False)
            self.assertFalse(ctrl_p_cal.dry_run)

    def test_run_all20_v12_tactile_scale_mismatch_rejection_and_adaptation(self) -> None:
        # Adapted single-screw 6.0 N bundle MUST be rejected unless allow_tactile_scale_adaptation=True
        cfg_single_adapted = {
            "adapted_from_single_screw_bundle": "/tmp/single",
            "tactile_sim_force_full_scale_n": 6.0,
            "tactile_centroid_axes": "local_xy",
        }
        with self.assertRaises(TactileContractError):
            _resolve_tactile_runtime_contract(
                cfg_single_adapted,
                obs_modality=MODALITY_WITH_TACTILE,
                allow_tactile_scale_adaptation=False,
                tactile_force_scale_n=None,
            )
        # Explicit scale mismatch (e.g. caller insists on 4.0 N for a 6.0 N bundle) MUST still fail closed!
        with self.assertRaises(TactileContractError):
            _resolve_tactile_runtime_contract(
                cfg_single_adapted,
                obs_modality=MODALITY_WITH_TACTILE,
                allow_tactile_scale_adaptation=True,
                tactile_force_scale_n=4.0,
            )
        # Opt-in adaptation aligns to 6.0 N + local_xy centroids
        res_adapt = _resolve_tactile_runtime_contract(
            cfg_single_adapted,
            obs_modality=MODALITY_WITH_TACTILE,
            allow_tactile_scale_adaptation=True,
            tactile_force_scale_n=None,
        )
        self.assertTrue(res_adapt["enabled"])
        self.assertTrue(res_adapt["scale_adaptation_active"])
        self.assertAlmostEqual(res_adapt["force_full_scale_n"], 6.0)
        self.assertEqual(res_adapt["centroid_axes"], "local_xy")

        # Native multi-screw 4.0 N bundle works directly without adaptation
        cfg_native_multi = {"task": "a32_v12_sequential_multi_screw"}
        res_native = _resolve_tactile_runtime_contract(
            cfg_native_multi,
            obs_modality=MODALITY_WITH_TACTILE,
            allow_tactile_scale_adaptation=False,
            tactile_force_scale_n=None,
        )
        self.assertAlmostEqual(res_native["force_full_scale_n"], 4.0)
        self.assertFalse(res_native["scale_adaptation_active"])
        self.assertEqual(res_native["centroid_axes"], "zero_placeholder")

        # Verify run_all20_v12_demo signature exposes dr_level (default 0.0) & with_tactile flags
        import inspect
        from a32_multi_knob.run_all20_v12 import run_all20_v12_demo

        sig = inspect.signature(run_all20_v12_demo)
        self.assertIn("dr_level", sig.parameters)
        self.assertEqual(sig.parameters["dr_level"].default, 0.0)
        self.assertIn("allow_tactile_scale_adaptation", sig.parameters)
        self.assertIs(sig.parameters["allow_tactile_scale_adaptation"].default, False)
        self.assertIn("tactile_force_scale_n", sig.parameters)

    def test_ph2_sample_tool_dr_opt_in_flags_default_off_and_active_when_on(self) -> None:
        g_off, p_off = sample_tool_dr(np.random.default_rng(123), 1.0)
        for k in ("mount_rpy_deg", "slew_rate_scale", "per_joint_kp_scale", "contact_solref_timeconst_scale", "pushes_3d_torque"):
            self.assertNotIn(k, p_off)

        g_on, p_on = sample_tool_dr(
            np.random.default_rng(123),
            1.0,
            enable_mount_rpy_dr=True,
            enable_slew_pd_backlash_dr=True,
            enable_contact_compliance_dr=True,
            enable_multi_impulse_3d_pushes=True,
        )
        # Baseline geometry & physics prefix MUST be bit-exact identical when opt-in flags are toggled!
        self.assertEqual(g_off, g_on)
        self.assertAlmostEqual(p_off["handle_mu"], p_on["handle_mu"], places=12)
        self.assertIn("mount_rpy_deg", p_on)
        self.assertEqual(len(p_on["mount_rpy_deg"]), 3)
        self.assertIn("slew_rate_scale", p_on)
        self.assertEqual(len(p_on["per_joint_kp_scale"]), 20)
        self.assertEqual(len(p_on["per_joint_kd_scale"]), 20)
        self.assertEqual(len(p_on["joint_backlash_rad"]), 20)
        self.assertIn("contact_solref_timeconst_scale", p_on)
        self.assertIn("contact_solref_dampratio_scale", p_on)
        self.assertGreaterEqual(len(p_on["pushes_3d_torque"]), 2)
        self.assertEqual(len(p_on["pushes_3d_torque"][0]["wrench6"]), 6)


class TestOptInPhysicsDRHooks(unittest.TestCase):
    """Physics integration tests for opt-in DR hooks (runs when Newton+MuJoCo & scene assets exist)."""

    def test_single_screw_opt_in_dr_hooks(self) -> None:
        try:
            import newton  # noqa: F401
        except ImportError:
            self.skipTest("Newton physics runtime not installed in this Python env")

        meta_path = DEFAULT_DATA_ROOT / "platform-migration" / "a32-knob-sim2real-v12" / "scene_left" / "scene_meta.json"
        if not meta_path.is_file():
            self.skipTest(f"Missing scene_meta at {meta_path}")

        from a32_knob_sim2real.env_sim2real import A32KnobSim2RealEnv

        meta = json.loads(meta_path.read_text())
        env = A32KnobSim2RealEnv(meta)

        # Default: external push MUST fail closed and opt-in DR hooks MUST remain inactive!
        env.reset(dr_rng=np.random.default_rng(7), dr_level=1.0)
        self.assertFalse(env.dr_info["per_joint_pd_backlash_active"])
        self.assertFalse(env.dr_info["fingertip_compliance_active"])
        self.assertFalse(env.dr_info["sticky_thread_active"])
        np.testing.assert_allclose(env.native.geom_solref, env.nom_geom_solref)
        with self.assertRaises(RuntimeError):
            env.step(env.start_q, external_knob_wrench_6d=(0.2, 0.0, 0.0, 0.0, 0.0, 0.0))

        # Enabled: opt-in DR hooks mutate PD/backlash, solref, sticky thread friction, and allow bounded pushes cleanly
        env_push = A32KnobSim2RealEnv(meta, allow_external_pushes=True)
        env_push.reset(
            dr_rng=np.random.default_rng(7),
            dr_level=1.0,
            enable_per_joint_pd_backlash_dr=True,
            enable_fingertip_compliance_dr=True,
            enable_sticky_thread_dr=True,
        )
        self.assertTrue(env_push.dr_info["per_joint_pd_backlash_active"])
        self.assertTrue(env_push.dr_info["fingertip_compliance_active"])
        self.assertTrue(env_push.dr_info["sticky_thread_active"])
        self.assertGreater(float(np.max(env_push.joint_backlash_rad)), 0.0)
        self.assertFalse(np.allclose(env_push.native.geom_solref[env_push.hand_geoms], env_push.nom_geom_solref[env_push.hand_geoms]))
        obs_p = env_push.step(env_push.start_q, external_knob_wrench_6d=(0.15, -0.10, 0.0, 0.0, 0.0, 0.002))
        self.assertTrue(obs_p["all_finite"])
        self.assertEqual(float(np.max(np.abs(env_push.data.xfrc_applied))), 0.0)

    def test_ph2_opt_in_dr_hooks_physics(self) -> None:
        try:
            import newton  # noqa: F401
        except ImportError:
            self.skipTest("Newton physics runtime not installed in this Python env")

        meta_path = DEFAULT_DATA_ROOT / "platform-migration" / "a32-ph2-v12-residual-2x2" / "scene_left" / "scene_meta.json"
        if not meta_path.is_file():
            self.skipTest(f"Missing PH2 scene_meta at {meta_path}")

        from a32_ph2_screwdriver.rl_env_ph2 import A32PH2RLEnv

        rl_env = A32PH2RLEnv(
            meta_path,
            dr_level=1.0,
            enable_mount_rpy_dr=True,
            enable_slew_pd_backlash_dr=True,
            enable_contact_compliance_dr=True,
            enable_multi_impulse_3d_pushes=True,
        )
        obs0 = rl_env.reset(seed=99)
        self.assertEqual(obs0.shape, (rl_env.critic_obs_dim,))
        self.assertTrue(np.isfinite(obs0).all())
        self.assertGreaterEqual(float(rl_env.dr_info["clear_info"]["min_hand_tool_dist_mm"]), 0.0)
        self.assertGreater(float(np.max(rl_env.sim.joint_backlash_rad)), 0.0)
        self.assertFalse(
            np.allclose(
                rl_env.sim.native.geom_solref[rl_env.sim.hand_geoms],
                rl_env.sim.nom_geom_solref[rl_env.sim.hand_geoms],
            )
        )
        obs1, rew, term, trunc, _ = rl_env.step(np.zeros(20, dtype=np.float32))
        self.assertTrue(np.isfinite(obs1).all())
        self.assertTrue(math.isfinite(rew))


if __name__ == "__main__":
    unittest.main()
