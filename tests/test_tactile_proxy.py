"""CPU-only unit tests for the shared 2x2 dual-modality skin tactile proxy (`tactile_proxy.py`).

Verifies:
  1. Exact 6-slot SDK 2.0.0 layout (`kTouchSlotNum=6`: thumb/index/middle/ring/little + palm/aux).
  2. Heavy tactile DR bounds (gain 0.5-2.0x, deadzone, 3 s zeroTouch() baseline drift, saturation, latency buffer).
  3. NaN/Inf masking across `apply_tactile_dr` and `decode_sdk2_touch_slots` (Adc/Force/Combined modes).
  4. Persistent dead-slot masking and stochastic per-step packet dropout (zeroing features & valid_mask).
  5. Strict zero-leakage & deploy-time `no_tactile` vs `with_tactile` mismatch rejection (`tactile_contract_check`).
  6. Strict protocol separation between `kFunTouchData 0x04 / touch() / zeroTouch()` and `setTouchIqFeed` (CAN 0x212).
"""

from __future__ import annotations

import unittest

import numpy as np

from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    SDK2_IQ_FEED_API,
    SDK2_IQ_FEED_CAN_ID,
    SDK2_TOUCH_FUN_CODE,
    SDK2_TOUCH_PROTOCOL,
    SDK2_TOUCH_READ_API,
    SDK2_TOUCH_ZERO_API,
    SLICE_CENTROID_U,
    SLICE_CENTROID_V,
    SLICE_CONTACT_FLAG,
    SLICE_FORCE_DELTA,
    SLICE_FORCE_NORM,
    SLICE_VALID_MASK,
    TACTILE_CALIBRATION_NOTE,
    TACTILE_FEATURE_DIM,
    TACTILE_IQ_FEED_SEPARATION_NOTE,
    TACTILE_SCHEMA_VERSION,
    TOUCH_MODE_ADC,
    TOUCH_MODE_COMBINED,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    TOUCH_SLOT_NAMES,
    TactileContractError,
    TactileDRParams,
    TactileLatencyBuffer,
    TactileProxyConfig,
    TouchSlotReading,
    TouchSlotSchemaError,
    apply_tactile_dr,
    assemble_actor_observation,
    build_modality_metadata,
    decode_sdk2_touch_slots,
    sample_tactile_dr_params,
    tactile_contract_check,
    tactile_feature_dim_for_modality,
    verify_no_tactile_zero_leakage,
)


def _make_uniform_slots(
    *,
    rows: int = 2,
    cols: int = 2,
    mode: int = TOUCH_MODE_FORCE,
    value: float = 0.5,
    valid: bool = True,
) -> list[TouchSlotReading]:
    return [
        TouchSlotReading(
            rows=rows,
            cols=cols,
            mode=mode,
            valid=valid,
            vals=np.full((rows, cols), value, dtype=np.float64),
            slot_index=i,
        )
        for i in range(TOUCH_SLOT_COUNT)
    ]


class TestTactileProxy(unittest.TestCase):
    def test_six_slot_layout_and_feature_slices(self) -> None:
        self.assertEqual(TOUCH_SLOT_COUNT, 6)
        self.assertEqual(TOUCH_SLOT_NAMES, ("thumb", "index", "middle", "ring", "little", "palm_aux"))
        self.assertEqual(TACTILE_FEATURE_DIM, 36)
        self.assertEqual(MODALITY_NO_TACTILE, "no_tactile")
        self.assertEqual(MODALITY_WITH_TACTILE, "with_tactile")
        self.assertEqual(tactile_feature_dim_for_modality(MODALITY_NO_TACTILE), 0)
        self.assertEqual(tactile_feature_dim_for_modality(MODALITY_WITH_TACTILE), 36)
        self.assertEqual(SDK2_TOUCH_FUN_CODE, 0x04)
        self.assertEqual(SDK2_IQ_FEED_CAN_ID, 0x212)

        # Decode 6 slots with distinct forces and known corner centroids.
        slots: list[TouchSlotReading] = []
        for i in range(TOUCH_SLOT_COUNT):
            grid = np.zeros((3, 3), dtype=np.float64)
            if i == 0:
                grid[0, 0] = 0.90  # top-left -> centroid (-1, -1)
            elif i == 5:
                grid[2, 2] = 0.45  # bottom-right palm slot -> centroid (+1, +1)
            else:
                grid[1, 1] = 0.18 * i  # center -> centroid (0, 0)
            slots.append(TouchSlotReading(rows=3, cols=3, mode=TOUCH_MODE_FORCE, valid=True, vals=grid, slot_index=i))

        frame = decode_sdk2_touch_slots(slots)
        vec = frame.to_vector()
        self.assertEqual(vec.shape, (36,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.allclose(vec[SLICE_VALID_MASK], np.ones(6)))
        self.assertAlmostEqual(float(vec[SLICE_FORCE_NORM][0]), 0.10, places=5)  # 0.90 / 9
        self.assertAlmostEqual(float(vec[SLICE_FORCE_NORM][5]), 0.05, places=5)  # 0.45 / 9
        self.assertEqual(float(vec[SLICE_CONTACT_FLAG][0]), 1.0)
        self.assertAlmostEqual(float(vec[SLICE_CENTROID_U][0]), -1.0, places=5)
        self.assertAlmostEqual(float(vec[SLICE_CENTROID_V][0]), -1.0, places=5)
        self.assertAlmostEqual(float(vec[SLICE_CENTROID_U][5]), 1.0, places=5)
        self.assertAlmostEqual(float(vec[SLICE_CENTROID_V][5]), 1.0, places=5)
        self.assertTrue(np.allclose(vec[SLICE_FORCE_DELTA], np.zeros(6)))
        self.assertTrue(frame.calibration_required)

        # Reject wrong slot count or mismatched slot_index.
        with self.assertRaises(TouchSlotSchemaError):
            decode_sdk2_touch_slots(slots[:5])
        bad_idx = list(slots)
        bad_idx[2] = TouchSlotReading(rows=2, cols=2, mode=TOUCH_MODE_ADC, valid=True, vals=[0.1, 0.2, 0.3, 0.4], slot_index=3)
        with self.assertRaises(TouchSlotSchemaError):
            decode_sdk2_touch_slots(bad_idx)

    def test_dr_sampling_bounds_and_physical_effects(self) -> None:
        cfg = TactileProxyConfig()
        rng = np.random.default_rng(20261225)

        # dr_scale=0.0 returns exact nominal identity params.
        nom = sample_tactile_dr_params(cfg, rng, dr_scale=0.0)
        self.assertTrue(np.allclose(nom.gain, 1.0))
        self.assertTrue(np.allclose(nom.deadzone, 0.0))
        self.assertTrue(np.allclose(nom.baseline_offset, 0.0))
        self.assertTrue(np.allclose(nom.baseline_drift_rate_per_s, 0.0))
        self.assertTrue(np.allclose(nom.saturation_norm, 1.0))
        self.assertFalse(np.any(nom.dead_slot_mask))
        self.assertEqual(nom.latency_steps, 0)

        # Verify sampled DR bounds across 256 draws.
        min_gain, max_gain = float("inf"), 0.0
        for _ in range(256):
            p = sample_tactile_dr_params(cfg, rng, dr_scale=1.0)
            min_gain = min(min_gain, float(np.min(p.gain)))
            max_gain = max(max_gain, float(np.max(p.gain)))
            self.assertTrue(np.all(p.gain >= cfg.gain_range[0]))
            self.assertTrue(np.all(p.gain <= cfg.gain_range[1]))
            self.assertTrue(np.all(p.deadzone >= cfg.deadzone_range[0]))
            self.assertTrue(np.all(p.deadzone <= cfg.deadzone_range[1]))
            self.assertTrue(np.all(p.baseline_offset >= cfg.baseline_offset_range[0]))
            self.assertTrue(np.all(p.baseline_offset <= cfg.baseline_offset_range[1]))
            self.assertTrue(np.all(p.baseline_drift_rate_per_s >= cfg.baseline_drift_rate_per_s_range[0]))
            self.assertTrue(np.all(p.baseline_drift_rate_per_s <= cfg.baseline_drift_rate_per_s_range[1]))
            self.assertTrue(np.all(p.saturation_norm >= cfg.saturation_range[0]))
            self.assertTrue(np.all(p.saturation_norm <= cfg.saturation_range[1]))
            self.assertLessEqual(int(np.sum(p.dead_slot_mask)), cfg.max_dead_slots)
            self.assertGreaterEqual(p.latency_steps, cfg.latency_steps_range[0])
            self.assertLessEqual(p.latency_steps, cfg.latency_steps_range[1])
        self.assertLess(min_gain, 0.65)
        self.assertGreater(max_gain, 1.75)

        # Deterministic check of gain, deadzone, zeroTouch() baseline drift, and saturation ceiling.
        dr = TactileDRParams(
            gain=np.array([0.5, 2.0, 1.0, 1.0, 1.0, 1.0]),
            deadzone=np.array([0.05, 0.05, 0.08, 0.0, 0.0, 0.0]),
            baseline_offset=np.array([0.0, 0.0, 0.0, 0.04, -0.05, 0.0]),
            baseline_drift_rate_per_s=np.array([0.0, 0.0, 0.0, 0.005, 0.0, 0.0]),
            noise_std=np.zeros(6),
            saturation_norm=np.array([1.0, 0.72, 1.0, 1.0, 1.0, 0.65]),
            dead_slot_mask=np.zeros(6, dtype=bool),
            step_dropout_prob=0.0,
            latency_steps=0,
        )
        raw = np.array([0.40, 0.60, 0.06, 0.20, 0.03, 0.95], dtype=np.float64)
        out = apply_tactile_dr(raw, dr_params=dr, elapsed_s=10.0)
        # Slot 0: 0.5*0.40 - 0.05 = 0.15
        self.assertAlmostEqual(float(out.force_norm[0]), 0.15, places=5)
        # Slot 1: 2.0*0.60 - 0.05 = 1.15 -> saturated at 0.72
        self.assertAlmostEqual(float(out.force_norm[1]), 0.72, places=5)
        # Slot 2: 0.06 - 0.08 -> clamped at 0.0 (deadzone), contact_flag == 0
        self.assertAlmostEqual(float(out.force_norm[2]), 0.0, places=6)
        self.assertEqual(float(out.contact_flag[2]), 0.0)
        # Slot 3: 0.20 + 0.04 + 0.005*10.0 = 0.29 (zeroTouch drift)
        self.assertAlmostEqual(float(out.force_norm[3]), 0.29, places=5)
        # Slot 4: 0.03 - 0.05 -> 0.0
        self.assertAlmostEqual(float(out.force_norm[4]), 0.0, places=6)
        # Slot 5: 0.95 -> saturated at 0.65
        self.assertAlmostEqual(float(out.force_norm[5]), 0.65, places=5)

    def test_latency_buffer_exact_fifo_delay_and_delta(self) -> None:
        buf = TactileLatencyBuffer(max_delay_steps=4)
        dr = TactileDRParams.nominal()
        dr.latency_steps = 2

        f0 = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
        f1 = np.array([0.25, 0.30, 0.35, 0.45, 0.55, 0.65])
        f2 = np.array([0.50, 0.50, 0.50, 0.50, 0.50, 0.50])
        f3 = np.array([0.80, 0.70, 0.60, 0.50, 0.40, 0.30])

        out0 = apply_tactile_dr(f0, dr_params=dr, latency_buffer=buf)
        out1 = apply_tactile_dr(f1, dr_params=dr, latency_buffer=buf)
        out2 = apply_tactile_dr(f2, dr_params=dr, latency_buffer=buf)
        out3 = apply_tactile_dr(f3, dr_params=dr, latency_buffer=buf)

        # First 2 ticks emit zero/invalid while transport pipeline primes.
        self.assertTrue(np.allclose(out0.valid_mask, 0.0))
        self.assertTrue(np.allclose(out1.valid_mask, 0.0))
        # Tick 2 emits f0 with zero delta (previous emitted frame was invalid).
        self.assertTrue(np.allclose(out2.valid_mask, 1.0))
        self.assertTrue(np.allclose(out2.force_norm, f0, atol=1e-5))
        self.assertTrue(np.allclose(out2.force_delta, 0.0, atol=1e-6))
        # Tick 3 emits f1 with exact delta (f1 - f0).
        self.assertTrue(np.allclose(out3.force_norm, f1, atol=1e-5))
        self.assertTrue(np.allclose(out3.force_delta, f1 - f0, atol=1e-5))

    def test_nan_masking_in_dr_and_sdk2_modes(self) -> None:
        # 1) apply_tactile_dr masks NaN/Inf force slots to invalid+zero and NaN centroids to 0.0.
        raw_f = np.array([0.5, np.nan, np.inf, 0.4, -np.inf, 0.3], dtype=np.float64)
        raw_uv = np.array([[0.2, np.nan], [0.5, 0.5], [0.1, 0.1], [np.nan, -0.4], [0.0, 0.0], [0.3, -0.3]])
        frame_dr = apply_tactile_dr(raw_f, dr_params=TactileDRParams.nominal(), raw_centroid_uv=raw_uv)
        self.assertTrue(np.isfinite(frame_dr.feature_vector).all())
        self.assertGreaterEqual(frame_dr.nan_replaced_count, 5)
        self.assertEqual(frame_dr.valid_mask.tolist(), [1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        for bad_slot in (1, 2, 4):
            self.assertEqual(float(frame_dr.force_norm[bad_slot]), 0.0)
            self.assertEqual(float(frame_dr.contact_flag[bad_slot]), 0.0)
            self.assertEqual(float(frame_dr.centroid_u[bad_slot]), 0.0)
            self.assertEqual(float(frame_dr.centroid_v[bad_slot]), 0.0)
        self.assertEqual(float(frame_dr.centroid_v[0]), 0.0)
        self.assertEqual(float(frame_dr.centroid_u[3]), 0.0)

        # 2) decode_sdk2_touch_slots across Adc (0), Force (1), Combined (2) with partial & all-NaN taxels.
        slots = [
            # Slot 0 (Adc): partial NaN -> valid, mean over finite taxels (0.4, 0.6) = 0.5
            {"rows": 2, "cols": 2, "mode": TOUCH_MODE_ADC, "valid": True, "vals": [0.4, float("nan"), 0.6, float("nan")]},
            # Slot 1 (Force): all NaN -> masked to invalid (valid_mask=0, features=0)
            {"rows": 2, "cols": 2, "mode": TOUCH_MODE_FORCE, "valid": True, "vals": [float("nan")] * 4},
            # Slot 2 (Combined, 2-channel): Force channel has NaN on one taxel -> falls back to Adc channel
            {
                "rows": 1,
                "cols": 2,
                "mode": TOUCH_MODE_COMBINED,
                "valid": True,
                "vals": [[[0.2, 0.8]], [[0.6, float("nan")]]],  # shape (2, 1, 2): [Adc, Force]
            },
            # Slot 3 (Combined, single-grid): normal finite grid
            {"rows": 2, "cols": 2, "mode": TOUCH_MODE_COMBINED, "valid": True, "vals": [0.2, 0.2, 0.6, 0.6]},
            # Slot 4 (Force): valid=False with empty vals
            {"rows": 0, "cols": 0, "mode": TOUCH_MODE_FORCE, "valid": False, "vals": []},
            # Slot 5 (palm_aux, Force): valid with 1x1 grid
            {"rows": 1, "cols": 1, "mode": TOUCH_MODE_FORCE, "valid": True, "vals": [0.35]},
        ]
        prev_f = np.full(6, 0.20, dtype=np.float32)
        prev_v = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float32)
        decoded = decode_sdk2_touch_slots(slots, prev_force_norm=prev_f, prev_valid_mask=prev_v)
        self.assertTrue(np.isfinite(decoded.feature_vector).all())
        self.assertEqual(decoded.valid_mask.tolist(), [1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(float(decoded.force_norm[0]), 0.50, places=5)
        self.assertAlmostEqual(float(decoded.force_norm[1]), 0.0, places=6)
        self.assertAlmostEqual(float(decoded.force_norm[2]), 0.70, places=5)  # mean(0.6, 0.8)
        self.assertAlmostEqual(float(decoded.force_norm[3]), 0.40, places=5)
        self.assertAlmostEqual(float(decoded.force_norm[4]), 0.0, places=6)
        self.assertAlmostEqual(float(decoded.force_norm[5]), 0.35, places=5)
        # Delta: slot 0 valid->valid (0.50 - 0.20 = 0.30); slot 3 prev invalid -> 0.0; slot 1 curr invalid -> 0.0
        self.assertAlmostEqual(float(decoded.force_delta[0]), 0.30, places=5)
        self.assertAlmostEqual(float(decoded.force_delta[1]), 0.0, places=6)
        self.assertAlmostEqual(float(decoded.force_delta[3]), 0.0, places=6)
        self.assertEqual(decoded.modes, (0, 1, 2, 2, 1, 1))

        # Invalid mode or wrong vals length raises TouchSlotSchemaError.
        bad_mode = _make_uniform_slots()
        bad_mode[0] = TouchSlotReading(rows=2, cols=2, mode=99, valid=True, vals=[0.1] * 4)
        with self.assertRaises(TouchSlotSchemaError):
            decode_sdk2_touch_slots(bad_mode)

        bad_shape = _make_uniform_slots()
        bad_shape[0] = TouchSlotReading(rows=2, cols=2, mode=TOUCH_MODE_FORCE, valid=True, vals=[0.1, 0.2])
        with self.assertRaises(TouchSlotSchemaError):
            decode_sdk2_touch_slots(bad_shape)

    def test_dead_slot_and_step_dropout(self) -> None:
        dr = TactileDRParams.nominal()
        dr.dead_slot_mask = np.array([False, True, False, False, False, True], dtype=bool)
        raw_f = np.full(6, 0.80, dtype=np.float64)
        raw_uv = np.full((6, 2), 0.50, dtype=np.float64)
        out = apply_tactile_dr(raw_f, dr_params=dr, raw_centroid_uv=raw_uv, prev_force_norm=np.full(6, 0.3))
        self.assertEqual(out.valid_mask.tolist(), [1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        for dead in (1, 5):
            self.assertEqual(float(out.force_norm[dead]), 0.0)
            self.assertEqual(float(out.contact_flag[dead]), 0.0)
            self.assertEqual(float(out.centroid_u[dead]), 0.0)
            self.assertEqual(float(out.centroid_v[dead]), 0.0)
            self.assertEqual(float(out.force_delta[dead]), 0.0)
        for alive in (0, 2, 3, 4):
            self.assertAlmostEqual(float(out.force_norm[alive]), 0.80, places=5)
            self.assertAlmostEqual(float(out.force_delta[alive]), 0.50, places=5)

        # Stochastic step_dropout_prob=1.0 drops every slot cleanly.
        dr_drop = TactileDRParams.nominal()
        dr_drop.step_dropout_prob = 1.0
        out_drop = apply_tactile_dr(raw_f, dr_params=dr_drop, rng=np.random.default_rng(7))
        self.assertTrue(np.allclose(out_drop.feature_vector, 0.0))

    def test_zero_leakage_and_strict_modality_mismatch_rejection(self) -> None:
        proprio = np.linspace(-1.0, 1.0, 197, dtype=np.float32)
        tactile_a = decode_sdk2_touch_slots(_make_uniform_slots(value=0.15))
        tactile_b = decode_sdk2_touch_slots(_make_uniform_slots(value=0.85))

        # assemble_actor_observation enforces exact modality contract.
        obs_no = assemble_actor_observation(proprio, None, modality=MODALITY_NO_TACTILE, expected_proprio_dim=197)
        self.assertEqual(obs_no.shape, (197,))
        with self.assertRaises(TactileContractError):
            assemble_actor_observation(proprio, tactile_a, modality=MODALITY_NO_TACTILE)

        obs_yes = assemble_actor_observation(proprio, tactile_a, modality=MODALITY_WITH_TACTILE, expected_proprio_dim=197)
        self.assertEqual(obs_yes.shape, (197 + 36,))
        with self.assertRaises(TactileContractError):
            assemble_actor_observation(proprio, None, modality=MODALITY_WITH_TACTILE)

        # Zero-leakage audit passes for pure proprioception and rejects leaky callable.
        self.assertEqual(
            verify_no_tactile_zero_leakage(lambda p, _t: p * 2.0, proprio, tactile_a, tactile_b),
            0.0,
        )
        with self.assertRaises(TactileContractError):
            verify_no_tactile_zero_leakage(
                lambda p, t: p + (0.0 if t is None else float(np.sum(t.force_norm))),
                proprio,
                tactile_a,
                tactile_b,
            )

        # Dual-modality metadata & strict deploy-time mismatch rejection across 2x2 matrix.
        for side in ("left", "right"):
            meta_no = build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=197, hand_side=side)
            meta_yes = build_modality_metadata(
                MODALITY_WITH_TACTILE,
                proprio_obs_dim=197,
                hand_side=side,
                touch_mode=TOUCH_MODE_FORCE,
                calibrated_for_hardware=False,
            )
            self.assertEqual(meta_no["tactile_feature_dim"], 0)
            self.assertEqual(meta_no["tactile_schema_version"], 0)
            self.assertEqual(meta_no["total_actor_obs_dim"], 197)
            self.assertEqual(meta_yes["tactile_feature_dim"], 36)
            self.assertEqual(meta_yes["tactile_schema_version"], TACTILE_SCHEMA_VERSION)
            self.assertEqual(meta_yes["total_actor_obs_dim"], 233)
            self.assertEqual(meta_yes["touch_slot_count"], 6)
            self.assertEqual(meta_yes["touch_protocol"], SDK2_TOUCH_PROTOCOL)
            self.assertFalse(meta_yes["uses_iq_feed_0x212"])

            res_no = tactile_contract_check(
                meta_no,
                expected_modality=MODALITY_NO_TACTILE,
                tactile_input_provided=False,
                actor_obs_dim=197,
                expected_hand_side=side,
            )
            self.assertTrue(res_no["ok"])

            res_yes = tactile_contract_check(
                meta_yes,
                expected_modality=MODALITY_WITH_TACTILE,
                tactile_input_provided=True,
                actor_obs_dim=233,
                expected_hand_side=side,
            )
            self.assertTrue(res_yes["ok"])

            # Cross-modality deployment mismatches MUST raise TactileContractError.
            with self.assertRaises(TactileContractError):
                tactile_contract_check(meta_no, expected_modality=MODALITY_WITH_TACTILE)
            with self.assertRaises(TactileContractError):
                tactile_contract_check(meta_yes, expected_modality=MODALITY_NO_TACTILE)
            with self.assertRaises(TactileContractError):
                tactile_contract_check(meta_no, expected_modality=MODALITY_NO_TACTILE, tactile_input_provided=True)
            with self.assertRaises(TactileContractError):
                tactile_contract_check(meta_yes, expected_modality=MODALITY_WITH_TACTILE, tactile_input_provided=False)
            with self.assertRaises(TactileContractError):
                tactile_contract_check(meta_yes, expected_modality=MODALITY_WITH_TACTILE, actor_obs_dim=197)
            with self.assertRaises(TactileContractError):
                tactile_contract_check(
                    meta_yes,
                    expected_modality=MODALITY_WITH_TACTILE,
                    require_hardware_calibrated=True,
                )

            # Calibrated with_tactile bundle passes hardware calibration gate.
            meta_yes_cal = build_modality_metadata(
                MODALITY_WITH_TACTILE,
                proprio_obs_dim=197,
                hand_side=side,
                touch_mode=TOUCH_MODE_FORCE,
                calibrated_for_hardware=True,
            )
            self.assertTrue(
                tactile_contract_check(
                    meta_yes_cal,
                    expected_modality=MODALITY_WITH_TACTILE,
                    tactile_input_provided=True,
                    require_hardware_calibrated=True,
                )["calibrated_for_hardware"]
            )

    def test_set_touch_iq_feed_separation_and_rejection(self) -> None:
        # Separation and calibration notes must document exact SDK 2.0.0 protocol boundary.
        for token in (
            "kFunTouchData",
            "0x04",
            SDK2_TOUCH_READ_API,
            SDK2_TOUCH_ZERO_API,
            "3.0 s max-baseline subtraction",
            "kTouchSlotNum=6",
            SDK2_IQ_FEED_API,
            "0x212",
            "touch-key IQ feedforward",
        ):
            self.assertIn(token, TACTILE_IQ_FEED_SEPARATION_NOTE)
        self.assertNotIn("current/torque feedback", TACTILE_IQ_FEED_SEPARATION_NOTE.lower())
        for token in ("Adc", "Force", "Combined", "zeroTouch()", "3.0 s max-baseline subtraction", "calibration"):
            self.assertIn(token, TACTILE_CALIBRATION_NOTE)

        # Reject any bundle attempting to use setTouchIqFeed / CAN 0x212 as skin tactile.
        bad_iq_flag = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        bad_iq_flag["uses_iq_feed_0x212"] = True
        with self.assertRaises(TactileContractError):
            tactile_contract_check(bad_iq_flag, expected_modality=MODALITY_WITH_TACTILE)

        bad_proto = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        bad_proto["touch_protocol"] = "setTouchIqFeed_0x212"
        with self.assertRaises(TactileContractError):
            tactile_contract_check(bad_proto, expected_modality=MODALITY_WITH_TACTILE)

        with self.assertRaises(TactileContractError):
            build_modality_metadata(
                MODALITY_WITH_TACTILE,
                proprio_obs_dim=197,
                extra={"sensor_source": "setTouchIqFeed"},
            )

    def test_p1_1_zero_leakage_rejects_nan_inf_and_shape_changes(self) -> None:
        proprio = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
        tactile_a = decode_sdk2_touch_slots(_make_uniform_slots(value=0.2))
        tactile_b = decode_sdk2_touch_slots(_make_uniform_slots(value=0.8))

        # Regression: Python max(0.0, nan, nan) == 0.0 must NEVER hide NaN leaks.
        with self.assertRaises(TactileContractError):
            verify_no_tactile_zero_leakage(
                lambda p, t: p if t is None else np.full_like(p, np.nan),
                proprio,
                tactile_a,
                tactile_b,
            )
        # Single-probe NaN (out_a == out_none, out_b is NaN) must also fail.
        with self.assertRaises(TactileContractError):
            verify_no_tactile_zero_leakage(
                lambda p, t: np.full_like(p, np.nan) if (t is not None and float(t.force_norm[0]) > 0.5) else p,
                proprio,
                tactile_a,
                tactile_b,
            )
        # Inf output must fail.
        with self.assertRaises(TactileContractError):
            verify_no_tactile_zero_leakage(
                lambda p, _t: np.full_like(p, np.inf),
                proprio,
                tactile_a,
                tactile_b,
            )
        # Shape mismatch across probes must fail.
        with self.assertRaises(TactileContractError):
            verify_no_tactile_zero_leakage(
                lambda p, t: p if t is None else p[:8],
                proprio,
                tactile_a,
                tactile_b,
            )

    def test_p1_2_strict_contract_dims_bools_modes_and_protocol(self) -> None:
        # build_modality_metadata must reject bool touch_mode and non-positive/bool proprio_obs_dim.
        with self.assertRaises(TactileContractError):
            build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197, touch_mode=True)  # type: ignore[arg-type]
        with self.assertRaises(TactileContractError):
            build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197, touch_mode=False)  # type: ignore[arg-type]
        with self.assertRaises(TactileContractError):
            build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=-10)
        with self.assertRaises(TactileContractError):
            build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=True)  # type: ignore[arg-type]

        # Omitted total_actor_obs_dim must STILL validate actor_obs_dim against proprio_obs_dim + tactile_dim.
        meta_yes_no_tot = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        meta_yes_no_tot.pop("total_actor_obs_dim")
        self.assertTrue(
            tactile_contract_check(
                meta_yes_no_tot, expected_modality=MODALITY_WITH_TACTILE, actor_obs_dim=233
            )["ok"]
        )
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_yes_no_tot, expected_modality=MODALITY_WITH_TACTILE, actor_obs_dim=197)

        # Omitting BOTH total_actor_obs_dim and proprio_obs_dim must fail when actor_obs_dim is checked.
        meta_yes_no_dims = dict(meta_yes_no_tot)
        meta_yes_no_dims.pop("proprio_obs_dim")
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_yes_no_dims, expected_modality=MODALITY_WITH_TACTILE, actor_obs_dim=233)

        # Reject bool == int coercion across schema, feature_dim, slot_count, touch_mode, and actor_obs_dim.
        meta_yes_bool_schema = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        meta_yes_bool_schema["tactile_schema_version"] = True
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_yes_bool_schema, expected_modality=MODALITY_WITH_TACTILE)

        meta_no_bool_dim = build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=197)
        meta_no_bool_dim["tactile_feature_dim"] = False
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_no_bool_dim, expected_modality=MODALITY_NO_TACTILE)

        meta_no_bool_slots = build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=197)
        meta_no_bool_slots["touch_slot_count"] = False
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_no_bool_slots, expected_modality=MODALITY_NO_TACTILE)

        meta_yes_bool_mode = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        meta_yes_bool_mode["touch_mode"] = True
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_yes_bool_mode, expected_modality=MODALITY_WITH_TACTILE)

        # Reject negative proprio_obs_dim, invalid touch_mode, and non-none touch_protocol on no_tactile.
        meta_neg_p = build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=197)
        meta_neg_p["proprio_obs_dim"] = -5
        meta_neg_p["total_actor_obs_dim"] = -5
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_neg_p, expected_modality=MODALITY_NO_TACTILE)

        meta_bad_mode = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        meta_bad_mode["touch_mode"] = 99
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_bad_mode, expected_modality=MODALITY_WITH_TACTILE)

        meta_no_bad_proto = build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=197)
        meta_no_bad_proto["touch_protocol"] = SDK2_TOUCH_PROTOCOL
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_no_bad_proto, expected_modality=MODALITY_NO_TACTILE)

        meta_no_bad_mode = build_modality_metadata(MODALITY_NO_TACTILE, proprio_obs_dim=197)
        meta_no_bad_mode["touch_mode"] = TOUCH_MODE_FORCE
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_no_bad_mode, expected_modality=MODALITY_NO_TACTILE)

    def test_p1_3_recursive_forbidden_ref_rejection(self) -> None:
        # Nested dicts, lists, tuples, and sets containing setTouchIqFeed / 0x212 / priv_obs must be rejected.
        nested_payloads = [
            {"nested": {"deep_key": "uses setTouchIqFeed"}},
            {"nested": {"setTouchIqFeed_enabled": False}},
            {"sources": ["touch_0x04", ["can_0x212"]]},
            {"tuple_wrap": ({"inner": ("priv_obs",)},)},
            {"tag_set": {"clean", "qfrc_applied"}},
        ]
        for extra in nested_payloads:
            with self.assertRaises(TactileContractError, msg=f"Failed to reject nested payload: {extra!r}"):
                build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197, extra=extra)

            meta = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
            meta["audit_info"] = extra
            with self.assertRaises(TactileContractError, msg=f"Contract check failed to reject: {extra!r}"):
                tactile_contract_check(meta, expected_modality=MODALITY_WITH_TACTILE)

        # Attempting to hide nested dict under allowlisted key name must also be rejected.
        meta_sneaky = build_modality_metadata(MODALITY_WITH_TACTILE, proprio_obs_dim=197)
        meta_sneaky["iq_feed_separation_note"] = {"hidden": "setTouchIqFeed"}
        with self.assertRaises(TactileContractError):
            tactile_contract_check(meta_sneaky, expected_modality=MODALITY_WITH_TACTILE)

    def test_p1_4_combined_2x2x2_layout_disambiguation_and_post_scale_baseline(self) -> None:
        # Construct a (2, 2, 2) tensor where CHW Force plane (arr[1]) has mean 0.80
        # while HWC Force plane (arr[:, :, 1]) has mean 0.30.
        arr_222 = np.array(
            [
                [[0.10, 0.20], [0.10, 0.20]],
                [[0.80, 0.40], [0.80, 0.40]],
            ],
            dtype=np.float64,
        )
        # CHW: arr[1] = [[0.80, 0.40], [0.80, 0.40]] -> mean = 0.60
        # HWC: arr[:, :, 1] = [[0.20, 0.20], [0.40, 0.40]] -> mean = 0.30
        slots_ambig = _make_uniform_slots(rows=2, cols=2, mode=TOUCH_MODE_FORCE, value=0.25)
        slots_ambig[0] = TouchSlotReading(
            rows=2, cols=2, mode=TOUCH_MODE_COMBINED, valid=True, vals=arr_222, slot_index=0
        )

        # Without explicit combined_layout, (2, 2, 2) MUST raise TouchSlotSchemaError (ValueError).
        with self.assertRaises(TouchSlotSchemaError):
            decode_sdk2_touch_slots(slots_ambig)

        # Explicit CHW vs HWC decodes distinctly and accurately.
        dec_chw = decode_sdk2_touch_slots(slots_ambig, combined_layout="chw")
        dec_hwc = decode_sdk2_touch_slots(slots_ambig, combined_layout="hwc")
        self.assertAlmostEqual(float(dec_chw.force_norm[0]), 0.60, places=5)
        self.assertAlmostEqual(float(dec_hwc.force_norm[0]), 0.30, places=5)

        # Per-slot combined_layout overrides call-level default.
        slots_override = list(slots_ambig)
        slots_override[0] = TouchSlotReading(
            rows=2, cols=2, mode=TOUCH_MODE_COMBINED, valid=True, vals=arr_222, slot_index=0, combined_layout="hwc"
        )
        dec_override = decode_sdk2_touch_slots(slots_override, combined_layout="chw")
        self.assertAlmostEqual(float(dec_override.force_norm[0]), 0.30, places=5)

        # P2-1 check: zero_baseline is in post-full-scale normalized units.
        cfg_scaled = TactileProxyConfig(force_full_scale=4.0)
        raw_slots = _make_uniform_slots(rows=2, cols=2, mode=TOUCH_MODE_FORCE, value=2.0)  # 2.0 / 4.0 = 0.50
        dec_base = decode_sdk2_touch_slots(
            raw_slots,
            config=cfg_scaled,
            zero_baseline=np.full(6, 0.10, dtype=np.float64),
        )
        self.assertAlmostEqual(float(dec_base.force_norm[0]), 0.40, places=5)

    def test_p2_2_strict_int_guards_latency_reset_copy_and_delayed_nan_count(self) -> None:
        # Strict non-bool int guards on config, DR params, and latency buffer.
        with self.assertRaises(ValueError):
            TactileProxyConfig(max_dead_slots=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TactileProxyConfig(max_dead_slots=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TactileProxyConfig(latency_steps_range=(False, 2))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TactileProxyConfig(latency_steps_range=(0, True))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TactileDRParams(
                gain=np.ones(6),
                deadzone=np.zeros(6),
                baseline_offset=np.zeros(6),
                baseline_drift_rate_per_s=np.zeros(6),
                noise_std=np.zeros(6),
                saturation_norm=np.ones(6),
                dead_slot_mask=np.zeros(6, dtype=bool),
                latency_steps=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            TactileLatencyBuffer(max_delay_steps=True)  # type: ignore[arg-type]

        buf = TactileLatencyBuffer(max_delay_steps=2)
        ones = np.ones(6, dtype=np.float64)
        zeros = np.zeros(6, dtype=np.float64)

        # Boundary checks: delay_steps < 0, > max_delay_steps, and bool delay_steps rejected.
        with self.assertRaises(ValueError):
            buf.push_and_pop(ones, ones, ones, zeros, zeros, delay_steps=-1)
        with self.assertRaises(ValueError):
            buf.push_and_pop(ones, ones, ones, zeros, zeros, delay_steps=3)
        with self.assertRaises(ValueError):
            buf.push_and_pop(ones, ones, ones, zeros, zeros, delay_steps=True)  # type: ignore[arg-type]

        # Copy-on-pop: mutating returned arrays at delay=0 must NOT mutate queued snapshot.
        v0, f0, c0, u0, w0, n0 = buf.push_and_pop(ones, np.full(6, 0.5), ones, zeros, zeros, delay_steps=0)
        self.assertEqual(n0, 0)
        f0[:] = 999.0
        # Next tick with delay_steps=1 retrieves the uncorrupted previous snapshot (0.5, not 999.0).
        _, f_prev, _, _, _, _ = buf.push_and_pop(ones, np.full(6, 0.7), ones, zeros, zeros, delay_steps=1)
        self.assertTrue(np.allclose(f_prev, 0.5))

        # Boundary delay_steps == max_delay_steps (2) + delayed nan_replaced_count + reset().
        buf.reset()
        self.assertIsNone(buf.last_emitted_force)
        self.assertIsNone(buf.last_emitted_valid)

        dr = TactileDRParams.nominal()
        dr.latency_steps = 2
        nan_input = np.array([0.4, np.nan, 0.4, 0.4, 0.4, 0.4], dtype=np.float64)
        clean_input = np.full(6, 0.6, dtype=np.float64)

        out0 = apply_tactile_dr(nan_input, dr_params=dr, latency_buffer=buf)
        out1 = apply_tactile_dr(clean_input, dr_params=dr, latency_buffer=buf)
        out2 = apply_tactile_dr(clean_input, dr_params=dr, latency_buffer=buf)
        out3 = apply_tactile_dr(clean_input, dr_params=dr, latency_buffer=buf)

        # NaN injected at tick 0 is reported when tick 0 emerges at tick 2 (not prematurely at tick 0).
        self.assertEqual(out0.nan_replaced_count, 0)
        self.assertEqual(out1.nan_replaced_count, 0)
        self.assertEqual(out2.nan_replaced_count, 1)
        self.assertEqual(out2.valid_mask.tolist(), [1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual(out3.nan_replaced_count, 0)
        self.assertEqual(out3.valid_mask.tolist(), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

        # After reset(), latency pipeline primes from scratch again.
        buf.reset()
        out_after_reset = apply_tactile_dr(clean_input, dr_params=dr, latency_buffer=buf)
        self.assertTrue(np.allclose(out_after_reset.valid_mask, 0.0))
        self.assertEqual(out_after_reset.nan_replaced_count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
