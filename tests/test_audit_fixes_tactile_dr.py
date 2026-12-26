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
from a32_multi_knob.run_all20_v12 import _resolve_tactile_runtime_contract, run_all20_v12_demo
from a32_ph2_screwdriver.deploy_real_e2e_chain import (
    E2EScrewdrivingOrchestrator,
    MockDryRunArm,
    REORIENT_PROPRIO_DIM,
    default_handoff_contract_dict,
    main as e2e_cli_main,
    validate_e2e_handoff_contract,
)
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

            # Nit 1: deploy_real_hand CLI live mode wires --allow-uncalibrated-tactile cleanly
            import sys
            from unittest.mock import patch
            from a32_knob_sim2real.deploy_real_hand import main as hand_cli_main

            with patch.object(
                sys,
                "argv",
                ["deploy_real_hand.py", "--bundle", str(s_uncal), "--hand-side", "left", "--obs-modality", MODALITY_WITH_TACTILE],
            ):
                with self.assertRaises(TactileContractError):
                    hand_cli_main()
            with patch.object(
                sys,
                "argv",
                [
                    "deploy_real_hand.py",
                    "--bundle",
                    str(s_uncal),
                    "--hand-side",
                    "left",
                    "--obs-modality",
                    MODALITY_WITH_TACTILE,
                    "--allow-uncalibrated-tactile",
                ],
            ):
                with self.assertRaises(SystemExit) as cm:
                    hand_cli_main()
                self.assertIn("Controller initialized and verified", str(cm.exception))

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

        sig = inspect.signature(run_all20_v12_demo)
        self.assertIn("dr_level", sig.parameters)
        self.assertEqual(sig.parameters["dr_level"].default, 0.0)
        self.assertIn("allow_tactile_scale_adaptation", sig.parameters)
        self.assertIs(sig.parameters["allow_tactile_scale_adaptation"].default, False)
        self.assertIn("tactile_force_scale_n", sig.parameters)

        # Nit: reject unknown centroid_axes fail closed
        with self.assertRaises(TactileContractError):
            _resolve_tactile_runtime_contract(
                {"tactile_sim_force_full_scale_n": 4.0, "tactile_centroid_axes": "local_xz"},
                obs_modality=MODALITY_WITH_TACTILE,
                allow_tactile_scale_adaptation=True,
                tactile_force_scale_n=None,
            )

        # Nit: pre-write contract check fails BEFORE creating out_dir or writing adapted_bundle
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_wt = _make_single_screw_bundle(root / "single_wt", hand_side="left", modality=MODALITY_WITH_TACTILE)
            fake_meta = root / "demo_meta.json"
            fake_meta.write_text(
                json.dumps(
                    {
                        "hand_model": A3_HAND_MODEL_V12,
                        "hand_side": "left",
                        "start_qpos_rad": [0.0] * 20,
                    }
                )
            )
            out_dir = root / "should_not_be_written"
            with self.assertRaises(TactileContractError):
                run_all20_v12_demo(
                    fake_meta,
                    s_wt,
                    out_dir,
                    hand_side="left",
                    obs_modality=MODALITY_WITH_TACTILE,
                    allow_tactile_scale_adaptation=False,
                )
            self.assertFalse(out_dir.exists())

    def test_e2e_live_calibration_gating_stage12_and_stage4_and_cli(self) -> None:
        """Blocking #2: E2EScrewdrivingOrchestrator & live CLI enforce calibrated_for_hardware=True on BOTH stages."""
        import sys
        from unittest.mock import patch

        def _make_stage12_bundle(bdir: Path, *, calibrated: bool, with_mod_meta: bool = True) -> Path:
            bdir.mkdir(parents=True, exist_ok=True)
            pdim = REORIENT_PROPRIO_DIM + TACTILE_FEATURE_DIM
            _write_dummy_actor_npz(bdir / "actor_policy_weights.npz", obs_dim=pdim, act_dim=PH2_ACT_DIM)
            lo20 = SDK2_SAFE_LOWER_RAD_20.tolist()
            hi20 = SDK2_SAFE_UPPER_RAD_20.tolist()
            q0 = np.clip(np.zeros(20, dtype=np.float64), SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20).tolist()
            cfg = {
                "hand_model": A3_HAND_MODEL_V12,
                "sdk_version": A3_SDK_VERSION,
                "hand_side": "left",
                "screw_direction": "cw_tighten",
                "obs_modality": MODALITY_WITH_TACTILE,
                "policy_obs_dim": pdim,
                "zero_priv_leakage_diff": 0.0,
                "calibrated_for_hardware": calibrated,
                "stage1_q_rad": q0,
                "stage2_q_rad": q0,
                "urdf_lower_20": lo20,
                "urdf_upper_20": hi20,
                "sdk2_lower_20": lo20,
                "sdk2_upper_20": hi20,
            }
            if with_mod_meta:
                cfg["modality_metadata"] = build_modality_metadata(
                    MODALITY_WITH_TACTILE,
                    proprio_obs_dim=REORIENT_PROPRIO_DIM,
                    hand_side="left",
                    calibrated_for_hardware=calibrated,
                )
            (bdir / "deploy_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            exp = {
                "hand_model": A3_HAND_MODEL_V12,
                "hand_side": "left",
                "obs_modality": MODALITY_WITH_TACTILE,
                "policy_obs_dim": pdim,
                "zero_priv_leakage_diff": 0.0,
                "numpy_vs_pytorch_max_err": 1.0e-7,
            }
            (bdir / "export_manifest.json").write_text(json.dumps(exp, indent=2) + "\n")
            return bdir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s12_uncal = _make_stage12_bundle(root / "s12_uncal", calibrated=False, with_mod_meta=True)
            s12_uncal_nometa = _make_stage12_bundle(root / "s12_uncal_nometa", calibrated=False, with_mod_meta=False)
            s12_cal = _make_stage12_bundle(root / "s12_cal", calibrated=True, with_mod_meta=True)
            s4_uncal = _make_ph2_bundle(root / "s4_uncal", hand_side="left", modality=MODALITY_WITH_TACTILE, calibrated=False)
            s4_cal = _make_ph2_bundle(root / "s4_cal", hand_side="left", modality=MODALITY_WITH_TACTILE, calibrated=True)

            # Stage 1-2 uncalibrated (even with calibrated Stage 4) MUST fail closed in live mode!
            for bad_s12 in (s12_uncal, s12_uncal_nometa):
                c_s12_bad = default_handoff_contract_dict(
                    hand_side="left",
                    obs_modality=MODALITY_WITH_TACTILE,
                    stage1_2_reorient_bundle=bad_s12,
                    stage4_drive_bundle=s4_cal,
                )
                with self.assertRaises(DeploymentContractError):
                    E2EScrewdrivingOrchestrator(c_s12_bad, MockDryRunArm(), dry_run=False)
                # dry_run=True and allow_uncalibrated_tactile=True both succeed for bench testing
                orch_dry = E2EScrewdrivingOrchestrator(c_s12_bad, MockDryRunArm(), dry_run=True)
                self.assertTrue(orch_dry.dry_run)
                orch_opt = E2EScrewdrivingOrchestrator(
                    c_s12_bad, MockDryRunArm(), dry_run=False, allow_uncalibrated_tactile=True
                )
                self.assertTrue(orch_opt.allow_uncalibrated_tactile)

            # Stage 4 uncalibrated (even with calibrated Stage 1-2) MUST fail closed in live mode!
            c_s4_bad = default_handoff_contract_dict(
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                stage1_2_reorient_bundle=s12_cal,
                stage4_drive_bundle=s4_uncal,
            )
            with self.assertRaises(DeploymentContractError):
                E2EScrewdrivingOrchestrator(c_s4_bad, MockDryRunArm(), dry_run=False)
            with self.assertRaises(DeploymentContractError):
                validate_e2e_handoff_contract(c_s4_bad, require_hardware_calibrated=True)

            # Both calibrated succeeds in live mode
            c_both_cal = default_handoff_contract_dict(
                hand_side="left",
                obs_modality=MODALITY_WITH_TACTILE,
                stage1_2_reorient_bundle=s12_cal,
                stage4_drive_bundle=s4_cal,
            )
            orch_live = E2EScrewdrivingOrchestrator(c_both_cal, MockDryRunArm(), dry_run=False)
            self.assertFalse(orch_live.dry_run)

            # Live CLI main() rejects uncalibrated contract unless --allow-uncalibrated-tactile is passed
            c_s12_path = root / "c_s12_bad.json"
            c_s12_path.write_text(
                json.dumps(
                    default_handoff_contract_dict(
                        hand_side="left",
                        obs_modality=MODALITY_WITH_TACTILE,
                        stage1_2_reorient_bundle=s12_uncal,
                        stage4_drive_bundle=s4_cal,
                    )
                )
            )
            with patch.object(sys, "argv", ["deploy_real_e2e_chain.py", "--contract-json", str(c_s12_path)]):
                with self.assertRaises(DeploymentContractError):
                    e2e_cli_main()
            with patch.object(
                sys,
                "argv",
                ["deploy_real_e2e_chain.py", "--contract-json", str(c_s12_path), "--allow-uncalibrated-tactile"],
            ):
                with self.assertRaises(SystemExit) as cm:
                    e2e_cli_main()
                self.assertIn("E2E contract validated", str(cm.exception))

    def test_ph2_stage2_checkpoint_validation_mismatch_and_no_leaked_envs(self) -> None:
        """Blocking #1: PH2 Stage-2 VecNormalize/init_model mismatch fails closed and closes raw_vec cleanly."""
        try:
            import gymnasium as gym
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
            from a32_ph2_screwdriver.train_ph2_ppo import (
                PH2AsymmetricActorCriticPolicy,
                load_and_validate_stage2_checkpoint,
            )
            from a32_ph2_screwdriver.rl_env_ph2 import obs_dims_for_modality
        except ImportError:
            self.skipTest("SB3/PyTorch runtime not installed in this Python env")

        class _TrackCloseEnv(gym.Env):
            def __init__(self, obs_dim: int, tracker: list[bool]):
                super().__init__()
                self.observation_space = gym.spaces.Box(-20.0, 20.0, shape=(obs_dim,), dtype=np.float32)
                self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(PH2_ACT_DIM,), dtype=np.float32)
                self._obs_dim = obs_dim
                self._tracker = tracker

            def reset(self, *, seed=None, options=None):
                return np.zeros(self._obs_dim, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(self._obs_dim, dtype=np.float32), 0.0, False, False, {}

            def close(self):
                self._tracker.append(True)

        p_nt, priv_d, c_nt = obs_dims_for_modality(MODALITY_NO_TACTILE)
        p_wt, _, c_wt = obs_dims_for_modality(MODALITY_WITH_TACTILE)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nt_vec = VecNormalize(DummyVecEnv([lambda: _TrackCloseEnv(c_nt, [])]))
            nt_model = PPO(
                PH2AsymmetricActorCriticPolicy,
                nt_vec,
                n_steps=8,
                batch_size=8,
                policy_kwargs={"policy_dim": p_nt, "pi_arch": (32, 32), "vf_arch": (32, 32)},
                device="cpu",
                seed=7,
            )
            nt_model_p = root / "nt_model.zip"
            nt_vn_p = root / "nt_vecnorm.pkl"
            nt_model.save(str(nt_model_p))
            nt_vec.save(str(nt_vn_p))
            nt_vec.close()

            # 1. Cross-modality mismatch (no_tactile 208D vecnorm loaded into with_tactile 244D run) MUST fail closed
            closed_flags: list[bool] = []
            raw_wt = DummyVecEnv([lambda: _TrackCloseEnv(c_wt, closed_flags)])
            try:
                with self.assertRaises(ValueError):
                    load_and_validate_stage2_checkpoint(
                        raw_wt,
                        init_model=nt_model_p,
                        init_vecnorm=nt_vn_p,
                        policy_obs_dim=p_wt,
                        priv_obs_dim=priv_d,
                        critic_obs_dim=c_wt,
                        lr_fn=lambda _r: 1e-4,
                        device="cpu",
                    )
            finally:
                raw_wt.close()
            self.assertEqual(len(closed_flags), 1)

            # 2. Matching modality (no_tactile 208D) succeeds cleanly
            raw_nt = DummyVecEnv([lambda: _TrackCloseEnv(c_nt, [])])
            loaded_vec = None
            try:
                loaded_vec, loaded_model = load_and_validate_stage2_checkpoint(
                    raw_nt,
                    init_model=nt_model_p,
                    init_vecnorm=nt_vn_p,
                    policy_obs_dim=p_nt,
                    priv_obs_dim=priv_d,
                    critic_obs_dim=c_nt,
                    lr_fn=lambda _r: 1e-4,
                    device="cpu",
                )
                self.assertEqual(loaded_vec.obs_rms.mean.shape, (c_nt,))
                self.assertIsInstance(loaded_model.policy, PH2AsymmetricActorCriticPolicy)
            finally:
                if loaded_vec is not None:
                    loaded_vec.close()
                else:
                    raw_nt.close()

            # 3. Non-PH2 standard MlpPolicy checkpoint MUST be rejected by policy type check
            bad_pol_vec = VecNormalize(DummyVecEnv([lambda: _TrackCloseEnv(c_nt, [])]))
            bad_pol_model = PPO("MlpPolicy", bad_pol_vec, n_steps=8, batch_size=8, device="cpu", seed=9)
            bad_pol_p = root / "bad_pol.zip"
            bad_pol_model.save(str(bad_pol_p))
            bad_pol_vec.close()
            raw_nt2 = DummyVecEnv([lambda: _TrackCloseEnv(c_nt, [])])
            try:
                with self.assertRaises(TypeError):
                    load_and_validate_stage2_checkpoint(
                        raw_nt2,
                        init_model=bad_pol_p,
                        init_vecnorm=nt_vn_p,
                        policy_obs_dim=p_nt,
                        priv_obs_dim=priv_d,
                        critic_obs_dim=c_nt,
                        lr_fn=lambda _r: 1e-4,
                        device="cpu",
                    )
            finally:
                raw_nt2.close()

            # 4. Simulated `python -m` __main__ vs package-module class-identity loading MUST succeed
            import types as _types
            import a32_ph2_screwdriver.train_ph2_ppo as _ph2_mod

            fake_main_cls = _types.new_class("PH2AsymmetricActorCriticPolicy", (object,))
            fn_globals = dict(load_and_validate_stage2_checkpoint.__globals__)
            fn_globals["PH2AsymmetricActorCriticPolicy"] = fake_main_cls
            fn_as_main = _types.FunctionType(load_and_validate_stage2_checkpoint.__code__, fn_globals)
            raw_nt3 = DummyVecEnv([lambda: _TrackCloseEnv(c_nt, [])])
            loaded_vec3 = None
            try:
                loaded_vec3, loaded_model3 = fn_as_main(
                    raw_nt3,
                    init_model=nt_model_p,
                    init_vecnorm=nt_vn_p,
                    policy_obs_dim=p_nt,
                    priv_obs_dim=priv_d,
                    critic_obs_dim=c_nt,
                    lr_fn=lambda _r: 1e-4,
                    device="cpu",
                )
                self.assertFalse(isinstance(loaded_model3.policy, fake_main_cls))
                self.assertEqual(type(loaded_model3.policy).__name__, "PH2AsymmetricActorCriticPolicy")
            finally:
                if loaded_vec3 is not None:
                    loaded_vec3.close()
                else:
                    raw_nt3.close()

    def test_reorient_with_tactile_dual_and_2x2_publishing(self) -> None:
        """Blocking #3: reorient with_tactile publishing passes obs_modality & validates expected_obs_modality."""
        try:
            from a32_knob_sim2real.sdk_v2 import update_dual_hand_bundle, validate_dual_hand_bundle
            from a32_screwdriver_reorient.env_reorient import obs_dims_for_modality as reorient_obs_dims
            from a32_screwdriver_reorient.train_reorient_ppo import (
                update_2x2_modality_manifest,
                validate_2x2_modality_manifest,
            )
        except ImportError:
            self.skipTest("SB3/PyTorch runtime not installed in this Python env")

        pdim_wt, _, _ = reorient_obs_dims(MODALITY_WITH_TACTILE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir = root / "reorient_wt_left"
            bdir.mkdir()
            _write_dummy_actor_npz(bdir / "actor_policy_weights.npz", obs_dim=pdim_wt, act_dim=PH2_ACT_DIM)
            (bdir / "deploy_config.json").write_text(
                json.dumps(
                    {
                        "hand_model": A3_HAND_MODEL_V12,
                        "sdk_version": A3_SDK_VERSION,
                        "hand_side": "left",
                        "obs_modality": MODALITY_WITH_TACTILE,
                        "modality": MODALITY_WITH_TACTILE,
                        "screw_direction": "cw_tighten",
                        "policy_obs_dim": pdim_wt,
                        "zero_priv_leakage_diff": 0.0,
                    },
                    indent=2,
                )
                + "\n"
            )
            (bdir / "export_manifest.json").write_text(
                json.dumps(
                    {
                        "hand_model": A3_HAND_MODEL_V12,
                        "hand_side": "left",
                        "obs_modality": MODALITY_WITH_TACTILE,
                        "policy_obs_dim": pdim_wt,
                        "zero_priv_leakage_diff": 0.0,
                        "numpy_vs_pytorch_max_err": 1.0e-7,
                    },
                    indent=2,
                )
                + "\n"
            )

            # 1. Direct --dual-bundle-root path with obs_modality="with_tactile"
            droot = root / "dual_wt"
            update_dual_hand_bundle(
                droot,
                side="left",
                bundle_dir=bdir,
                hand_model=A3_HAND_MODEL_V12,
                obs_modality=MODALITY_WITH_TACTILE,
                screw_direction="cw_tighten",
                source_run="unit_test_reorient",
            )
            dm = validate_dual_hand_bundle(
                droot,
                require_both_ready=False,
                expected_screw_direction="cw_tighten",
                expected_obs_modality=MODALITY_WITH_TACTILE,
            )
            self.assertEqual(dm["obs_modality"], MODALITY_WITH_TACTILE)

            # 2. 2x2 modality manifest publishing + validation enforces expected_obs_modality
            mroot = root / "matrix_2x2"
            update_2x2_modality_manifest(
                mroot,
                obs_modality=MODALITY_WITH_TACTILE,
                side="left",
                bundle_dir=bdir,
                hand_model=A3_HAND_MODEL_V12,
                screw_direction="cw_tighten",
                source_run="unit_test_reorient",
            )
            m2 = validate_2x2_modality_manifest(mroot, require_all_four_ready=False)
            self.assertEqual(m2["modalities"][MODALITY_WITH_TACTILE]["sides"]["left"]["status"], "ready")

            # Tampering sub-manifest obs_modality to no_tactile inside with_tactile/ MUST be rejected!
            sub_m_path = mroot / MODALITY_WITH_TACTILE / "dual_hand_manifest.json"
            sub_m = json.loads(sub_m_path.read_text())
            sub_m["obs_modality"] = MODALITY_NO_TACTILE
            sub_m_path.write_text(json.dumps(sub_m, indent=2) + "\n")
            with self.assertRaises(ValueError):
                validate_2x2_modality_manifest(mroot, require_all_four_ready=False)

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
        env.reset(dr_level=0.0)
        self.assertFalse(env.dr_info["per_joint_pd_backlash_active"])
        self.assertFalse(env.dr_info["fingertip_compliance_active"])
        self.assertFalse(env.dr_info["sticky_thread_active"])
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
        # Nit 3: backlash hysteresis MUST keep both _backlash_q and command strictly within SDK2/URDF limits
        rl_env.sim.step(np.full(20, 99.0, dtype=np.float64))
        self.assertTrue(np.all(rl_env.sim._backlash_q <= rl_env.sim.sdk_hi20 + 1e-6))
        self.assertTrue(np.all(rl_env.sim.command <= rl_env.sim.sdk_hi20 + 1e-6))


if __name__ == "__main__":
    unittest.main()
