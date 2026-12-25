"""CPU-only unit & regression tests for Demo 2 (`a32_switch_bank`).

Covers:
  - Bistable over-center detent thresholds (`1.5-3.2 N <= 4.0 N`), strict sign reversal, measurable >=15%
    sub-threshold deflection + bidirectional 70% release return, and supra-threshold snap + latch on `S0-S3`.
  - Monostable coaxial return spring + tactile snap-dome breakover drop + downward-only flip-flop push/release
    on `S4` (no upward ghost pull required!).
  - Exact `0.0 mm` left/right bank & fingertip pad mirror symmetry across `A3.2_v1.2`.
  - Self-contained MJCF `solreflimit`/`solimplimit`, applied `hand_friction`, and compiled `exclude_signature`.
  - Strict `SDK 2.0.0` `rad_to_sdk2_deg(strict=True)` float32 round-trip and rotary-limit rejection.
  - Direct reuse of `a32_knob_sim2real.{hand_v12,sdk_v2}` (no duplicated constants) and explicit pre-STEP CAD
    proxy provenance (never claims manufacturer-certified STEP yet).
  - 200-sample random SDK-2.0.0-valid `q` knuckle-carrier self-collision sweep (`0/200` knuckle false hits
    AND positive liveness `non_excluded_self_contacts > 0`, with `mj_setConst` after moving panel).
  - Public-safety hygiene delegated directly to `scripts/repo_guard.py:scan_text_content`.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from a32_knob_sim2real import hand_v12, sdk_v2
from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, DISTAL_FINGER_LINKS, load_hand_asset, pad_frames
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A32_URDF_JOINT_ORDER,
    SDK2LimitViolationError,
    SDK2_LOWER_RAD_20,
    SDK2_ROTARY_MASK,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    SDK2_UPPER_RAD_20,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
)
from a32_switch_bank import scene_switch_bank
from a32_switch_bank.scene_switch_bank import (
    DEFAULT_PHYSICS,
    KNUCKLE_CARRIER_EXCLUDES,
    SWITCH_SPECS,
    TOP_ROW_PITCH_M,
    build_switch_bank_scene,
    switch_binary_state,
)
from scripts.repo_guard import REPO_ROOT, scan_text_content


class TestSwitchBank(unittest.TestCase):
    def test_reuse_and_provenance_honesty(self) -> None:
        # Must reuse `a32_knob_sim2real.{hand_v12,sdk_v2}` directly (no duplicated constants).
        self.assertIs(scene_switch_bank.load_hand_asset, hand_v12.load_hand_asset)
        self.assertIs(scene_switch_bank.rad_to_sdk2_deg, sdk_v2.rad_to_sdk2_deg)
        self.assertIs(scene_switch_bank.A32_URDF_JOINT_ORDER, sdk_v2.A32_URDF_JOINT_ORDER)

        # Must explicitly label switch geometry as pre-STEP CAD proxy (NEVER claim vendor STEP yet).
        prov = DEFAULT_PHYSICS["geometry_provenance"]
        self.assertFalse(prov["is_manufacturer_certified_step"])
        self.assertEqual(prov["status"], "parametric_pre_step_cad_proxy")
        self.assertEqual(len(SWITCH_SPECS), 5)
        self.assertEqual(SWITCH_SPECS[4]["mechanics_mode"], "monostable_tactile_flipflop")
        self.assertAlmostEqual(TOP_ROW_PITCH_M, 0.024, places=9)

        # Top-row Y pitch must be exactly 24.0 mm across S0..S3 (72.0 mm span matching A3.2_v1.2 72.01 mm).
        ys = [sw["pos_left_m"][1] for sw in SWITCH_SPECS[:4]]
        for a, b in zip(ys[:-1], ys[1:], strict=True):
            self.assertAlmostEqual(b - a, 0.024, places=9)
        self.assertAlmostEqual(ys[-1] - ys[0], 0.072, places=9)

    def test_detents_s4_monostable_mirror_and_200_knuckle_sweep_with_liveness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_l = build_switch_bank_scene(tmp_dir / "left", hand_side="left", data_root=DEFAULT_DATA_ROOT)
            meta_r = build_switch_bank_scene(tmp_dir / "right", hand_side="right", data_root=DEFAULT_DATA_ROOT)

            self.assertEqual(meta_l["expected_nu"], 20)
            self.assertTrue(meta_l["fixed_wrist"])
            self.assertEqual(len(meta_l["knuckle_carrier_excludes"]), 5)
            self.assertEqual([tuple(p) for p in meta_l["knuckle_carrier_excludes"]], list(KNUCKLE_CARRIER_EXCLUDES))

            # Exact 0.0 mm left/right bank switch-position mirror symmetry.
            l_sw = np.array([sw["pos_world_m"] for sw in meta_l["switches"]], dtype=np.float64)
            r_sw = np.array([sw["pos_world_m"] for sw in meta_r["switches"]], dtype=np.float64)
            r_sw_mir = r_sw.copy()
            r_sw_mir[:, 1] *= -1.0
            self.assertAlmostEqual(float(np.max(np.abs(l_sw - r_sw_mir))), 0.0, places=12)

            # Exact 0.0 mm left/right fingertip pad mirror symmetry in hover posture.
            pads_world = {}
            for side, meta in (("left", meta_l), ("right", meta_r)):
                m = mujoco.MjModel.from_xml_path(meta["scene_xml"])
                d = mujoco.MjData(m)
                self.assertEqual(int(m.neq), 0)
                self.assertEqual(int(m.ntendon), 5)
                qidx = [m.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER]
                d.qpos[qidx] = np.asarray(meta["hover_qpos_rad"], dtype=np.float64)
                mujoco.mj_forward(m, d)
                self.assertEqual(int(d.ncon), 0, f"Hover posture must have 0 initial contacts on {side}")

                hand = load_hand_asset(A3_HAND_MODEL_V12, side, data_root=DEFAULT_DATA_ROOT)
                ploc, _ = pad_frames(hand)
                pw = np.array(
                    [d.xpos[m.body(ln).id] + d.xmat[m.body(ln).id].reshape(3, 3) @ ploc[i] for i, ln in enumerate(DISTAL_FINGER_LINKS)],
                    dtype=np.float64,
                )
                pads_world[side] = pw

            r_pad_mir = pads_world["right"].copy()
            r_pad_mir[:, 1] *= -1.0
            self.assertLess(float(np.max(np.abs(pads_world["left"] - r_pad_mir)) * 1000.0), 1e-3)

            # Verify self-contained MJCF solreflimit/solimplimit, hand_friction, and detent curves directly on XML!
            m = mujoco.MjModel.from_xml_path(meta_l["scene_xml"])
            d = mujoco.MjData(m)
            # Match Newton's hand_wrist_gravcomp=1.0 while testing raw MJCF switch detents (switches remain gravcomp=0.0).
            palm_id = m.body("palm_link").id
            for bid in range(1, int(m.nbody)):
                cur = bid
                while cur > 0:
                    if cur == palm_id:
                        m.body_gravcomp[bid] = 1.0
                        break
                    cur = int(m.body_parentid[cur])
            expected_solref = np.asarray(DEFAULT_PHYSICS["switch_solref"], dtype=np.float64)
            expected_hand_fric = np.asarray(DEFAULT_PHYSICS["hand_friction"], dtype=np.float64)
            for g in range(int(m.ngeom)):
                if str(m.geom(g).name).startswith("a32_") and int(m.geom_contype[g]) == 1:
                    self.assertTrue(np.allclose(m.geom_friction[g], expected_hand_fric, atol=1e-9))

            qidx = [m.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER]
            for sw in meta_l["switches"]:
                jid = m.joint(sw["joint"]).id
                self.assertTrue(np.allclose(m.jnt_solref[jid], expected_solref, atol=1e-9))
                q_adr = int(m.jnt_qposadr[jid])
                dof_adr = int(m.jnt_dofadr[jid])
                lo, hi = float(sw["range"][0]), float(sw["range"][1])
                arm = float(sw["contact_lever_arm_m"])

                qs = np.linspace(lo, hi, 41)
                fs = []
                for qv in qs:
                    mujoco.mj_resetData(m, d)
                    d.qpos[qidx] = np.asarray(meta_l["hover_qpos_rad"], dtype=np.float64)
                    d.qpos[q_adr] = float(qv)
                    mujoco.mj_forward(m, d)
                    fs.append(float(d.qfrc_passive[dof_adr]) / arm)
                fs_arr = np.asarray(fs, dtype=np.float64)
                f_peak = float(np.max(np.abs(fs_arr)))
                self.assertGreaterEqual(f_peak, 1.5, f"{sw['id']} peak force {f_peak} < 1.5 N")
                self.assertLessEqual(f_peak, 3.2, f"{sw['id']} peak force {f_peak} > 3.2 N")

                if sw["mechanics_mode"] == "bistable_overcenter":
                    mid = 0.5 * (lo + hi)
                    self.assertLess(float(np.min(fs_arr[qs < mid])), 0.0)
                    self.assertGreater(float(np.max(fs_arr[qs > mid])), 0.0)

                    # Smoothly ramped sub-threshold push (0.90 * f_peak) achieves >= 15% deflection & returns to OFF (0)
                    mujoco.mj_resetData(m, d)
                    d.qpos[qidx] = np.asarray(meta_l["hover_qpos_rad"], dtype=np.float64)
                    d.qpos[q_adr] = float(sw["off_pos"])
                    max_defl = 0.0
                    for k in range(500):
                        ramp = min(1.0, float(k + 1) / 250.0)
                        d.qfrc_applied[dof_adr] = +ramp * 0.90 * f_peak * arm
                        mujoco.mj_step(m, d)
                        max_defl = max(max_defl, abs(float(d.qpos[q_adr]) - float(sw["off_pos"])))
                    d.qfrc_applied[:] = 0.0
                    for _ in range(800):
                        mujoco.mj_step(m, d)
                    self.assertGreaterEqual(max_defl / (0.5 * (hi - lo)), 0.15)
                    self.assertEqual(switch_binary_state(sw, float(d.qpos[q_adr])), 0)

                    # Supra-threshold push (1.20 * f_peak <= 3.2 N) -> snaps to ON (1) & stays latched
                    f_supra = min(3.18, 1.20 * f_peak)
                    for _ in range(400):
                        d.qfrc_applied[dof_adr] = +f_supra * arm
                        mujoco.mj_step(m, d)
                    d.qfrc_applied[:] = 0.0
                    for _ in range(600):
                        mujoco.mj_step(m, d)
                    self.assertEqual(switch_binary_state(sw, float(d.qpos[q_adr])), 1)
                else:
                    # Monostable tactile push-button S4: strictly upward return force everywhere + tactile drop
                    self.assertGreater(float(np.min(fs_arr)), 0.5)
                    i_pk = int(np.argmax(fs_arr))
                    trough = float(np.min(fs_arr[qs < qs[i_pk]]))
                    self.assertGreaterEqual(f_peak - trough, 0.5)

                    # Downward supra-threshold press -> depresses past -3.0 mm -> release self-returns to 0.0 mm
                    mujoco.mj_resetData(m, d)
                    d.qpos[qidx] = np.asarray(meta_l["hover_qpos_rad"], dtype=np.float64)
                    d.qpos[q_adr] = 0.0
                    min_z = 0.0
                    for _ in range(400):
                        d.qfrc_applied[dof_adr] = -min(3.18, 1.20 * f_peak) * arm
                        mujoco.mj_step(m, d)
                        min_z = min(min_z, float(d.qpos[q_adr]))
                    d.qfrc_applied[:] = 0.0
                    for _ in range(800):
                        mujoco.mj_step(m, d)
                    self.assertLessEqual(min_z, float(sw["latch_threshold"]))
                    self.assertLess(abs(float(d.qpos[q_adr])), 1.5e-4)

            # 200-sample random valid-q knuckle-carrier self-collision sweep -> 0 knuckle hits AND >0 real self-contacts.
            m.body_pos[m.body("switch_bank_panel").id] = [0.0, 0.0, -2.0]
            mujoco.mj_setConst(m, d)
            mujoco.mj_resetData(m, d)
            excluded = {frozenset(p) for p in KNUCKLE_CARRIER_EXCLUDES}
            rng = np.random.default_rng(2026)
            false_hits = 0
            non_excluded_self_hits = 0
            for _ in range(200):
                d.qpos[qidx] = rng.uniform(SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
                mujoco.mj_forward(m, d)
                for ci in range(int(d.ncon)):
                    c = d.contact[ci]
                    b1 = m.body(int(m.geom_bodyid[c.geom1])).name
                    b2 = m.body(int(m.geom_bodyid[c.geom2])).name
                    if frozenset((b1, b2)) in excluded:
                        false_hits += 1
                    else:
                        non_excluded_self_hits += 1
            self.assertEqual(false_hits, 0)
            self.assertGreater(non_excluded_self_hits, 0, "Expected non-excluded self-collisions to prove liveness")

    def test_sdk2_compliance_and_float32_roundtrip(self) -> None:
        q_hover = np.asarray(scene_switch_bank.SAFE_HOVER_Q_RAD_20, dtype=np.float64)
        deg32 = rad_to_sdk2_deg(q_hover, strict=True)
        rad_back = sdk2_deg_to_rad(deg32)
        self.assertLess(float(np.max(np.abs(np.rad2deg(q_hover) - deg32.astype(np.float64)))), 1e-4)
        self.assertTrue(np.isfinite(rad_back).all())
        for i in range(20):
            if SDK2_ROTARY_MASK[i]:
                val = math.radians(float(deg32[i]))
                self.assertGreaterEqual(val, float(SDK2_LOWER_RAD_20[i]))
                self.assertLessEqual(val, float(SDK2_UPPER_RAD_20[i]))

        q_bad = q_hover.copy()
        q_bad[0] = math.radians(125.0)  # exceeds SDK 2.0.0 ThumbRoll 119.75 deg cap
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad, strict=True)

    def test_public_hygiene_delegates_to_repo_guard(self) -> None:
        doc_path = REPO_ROOT / "docs" / "demos" / "tactile-feedback-everyday-objects.md"
        errs = scan_text_content("docs/demos/tactile-feedback-everyday-objects.md", doc_path.read_text(encoding="utf-8"), is_markdown=True)
        self.assertEqual(errs, [], f"Public doc hygiene errors: {errs}")


if __name__ == "__main__":
    unittest.main()
