"""CPU-only unit & regression tests for Demo 1 (`a32_screwdriver_reorient`).

Covers:
  - PH2 provenance, SHA-256, and bistable resting pivot inside CoM DR `[115, 145] mm`.
  - P1-1: Stage 1->2 lift height continuity (`dz = +250 mm`) and lifted 4-finger mean distal pad Z `>= 200 mm`.
  - P1-2: Pure horizontal `wrist_pitch` axis (`|axis_z| < 1e-9`, zero yaw coupling).
  - P1-3: 0 false knuckle-carrier self-collisions across 200 random SDK-2.0.0-valid `q` poses.
  - P1-5: Real `source_side` / `is_mirrored_copy` chirality enforcement in `evaluate_handoff_to_ph2` and
          strict belly-pad-only `grip_z` filtering.
  - P2-3: True CoM kinetic energy via `d.cvel` matching `mujoco.mj_energyVel` to machine precision.
  - Public-safety hygiene delegated to `scripts/repo_guard.py:scan_text_content`.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT, DISTAL_FINGER_LINKS, load_hand_asset, pad_frames
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A32_URDF_JOINT_ORDER,
    ChiralityViolationError,
    SDK2LimitViolationError,
    SDK2_SAFE_LOWER_RAD_20,
    SDK2_SAFE_UPPER_RAD_20,
    rad_to_sdk2_deg,
)
from a32_screwdriver_reorient.audit_feasibility import (
    audit_ph2_assets,
    audit_public_hygiene,
)
from a32_screwdriver_reorient.scene_reorient import (
    COM_Z_DR_RANGE_M,
    KNUCKLE_CARRIER_EXCLUDES,
    STAGE1_LIFT_Z_M,
    STAGE1_PITCH_DELTA_RAD,
    build_reorient_scene,
    evaluate_handoff_to_ph2,
    load_verified_ph2_manifest,
)


class TestScrewdriverReorient(unittest.TestCase):
    def test_public_hygiene_passes(self) -> None:
        res = audit_public_hygiene()
        self.assertTrue(res["passed"], f"Hygiene errors: {res['errors']}")

    def test_ph2_assets_and_bistable_pivot(self) -> None:
        ph2_dir, info = load_verified_ph2_manifest(DEFAULT_DATA_ROOT)
        self.assertTrue(ph2_dir.is_dir())
        self.assertEqual(len(info["handle_parts"]), 7)
        self.assertEqual(len(info["blade_parts"]), 5)

        audit = audit_ph2_assets(DEFAULT_DATA_ROOT)
        eq = audit["resting_equilibria_y_flat"]
        pivot_mm = eq["front_bulge_pivot_z_mm"]
        self.assertGreater(pivot_mm, COM_Z_DR_RANGE_M[0] * 1000.0)
        self.assertLess(pivot_mm, COM_Z_DR_RANGE_M[1] * 1000.0)
        self.assertLess(eq["handle_resting_tilt_deg"], 0.0)
        self.assertGreater(eq["nose_down_tilt_deg"], 5.0)

    def test_p1_1_p1_2_p1_3_scene_lift_axis_and_200_random_knuckle_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_s12 = build_reorient_scene(tmp_dir, hand_side="left", include_stage1_wrist=True, data_root=DEFAULT_DATA_ROOT)
            meta_s2 = build_reorient_scene(tmp_dir, hand_side="left", include_stage1_wrist=False, data_root=DEFAULT_DATA_ROOT)

            # Knuckle excludes explicitly logged in scene_meta.json
            self.assertEqual(len(meta_s12["knuckle_carrier_excludes"]), 5)
            self.assertEqual([tuple(p) for p in meta_s12["knuckle_carrier_excludes"]], list(KNUCKLE_CARRIER_EXCLUDES))

            m12 = mujoco.MjModel.from_xml_path(meta_s12["scene_xml"])
            d12 = mujoco.MjData(m12)

            # P1-2: wrist_pitch axis must be purely horizontal (world-Z == 0, zero yaw coupling)
            wp_jid = m12.joint("wrist_pitch").id
            self.assertLess(abs(float(m12.jnt_axis[wp_jid, 2])), 1e-9)
            self.assertGreater(float(np.linalg.norm(m12.jnt_axis[wp_jid, :2])), 0.999999)

            # P1-1: Stage 1 lifted palm_z continuity against Stage 2 fixed scene & lifted 4-finger mean pad Z >= 200 mm
            wz_q = m12.joint("wrist_z").qposadr[0]
            wp_q = m12.joint("wrist_pitch").qposadr[0]
            h_qidx = np.array([m12.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
            d12.qpos[wz_q] = STAGE1_LIFT_Z_M
            d12.qpos[wp_q] = STAGE1_PITCH_DELTA_RAD
            d12.qpos[h_qidx] = np.asarray(meta_s12["stage2_q_rad"], dtype=np.float64)
            mujoco.mj_kinematics(m12, d12)

            palm_id = m12.body("palm_link").id
            lifted_palm_z_mm = float(d12.xpos[palm_id, 2] * 1000.0)
            stage2_palm_z_mm = float(meta_s2["hand_pos_m"][2] * 1000.0)
            self.assertLess(abs(lifted_palm_z_mm - stage2_palm_z_mm), 15.0)

            hand = load_hand_asset(A3_HAND_MODEL_V12, "left", data_root=DEFAULT_DATA_ROOT)
            pads, _ = pad_frames(hand)
            f_ids = [m12.body(n).id for n in DISTAL_FINGER_LINKS]
            pad_zs_mm = [float((d12.xpos[f_ids[i]] + d12.xmat[f_ids[i]].reshape(3, 3) @ pads[i])[2] * 1000.0) for i in range(4)]
            self.assertGreaterEqual(float(np.mean(pad_zs_mm)), 200.0)

            # P1-3: 0 false knuckle-carrier self-collisions across 200 random SDK-2.0.0-valid joint poses
            m2 = mujoco.MjModel.from_xml_path(meta_s2["scene_xml"])
            d2 = mujoco.MjData(m2)
            h_qidx2 = np.array([m2.joint(n).qposadr[0] for n in A32_URDF_JOINT_ORDER])
            fj_q = m2.joint("screwdriver_free").qposadr[0]
            d2.qpos[fj_q : fj_q + 3] = [2.0, 2.0, 2.0]  # park tool away from hand
            excluded = {frozenset(p) for p in KNUCKLE_CARRIER_EXCLUDES}
            rng = np.random.default_rng(2026)
            false_hits = 0
            for _ in range(200):
                d2.qpos[h_qidx2] = rng.uniform(SDK2_SAFE_LOWER_RAD_20, SDK2_SAFE_UPPER_RAD_20)
                mujoco.mj_forward(m2, d2)
                for ci in range(int(d2.ncon)):
                    c = d2.contact[ci]
                    b1 = m2.body(int(m2.geom_bodyid[c.geom1])).name
                    b2 = m2.body(int(m2.geom_bodyid[c.geom2])).name
                    if frozenset((b1, b2)) in excluded:
                        false_hits += 1
            self.assertEqual(false_hits, 0)

    def test_p1_5_handoff_gate_chirality_and_belly_pad_filtering(self) -> None:
        q_ok = np.minimum(
            np.array(
                [1.75, 0.95, 0.45, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.0, 0.55, 0.35, 0.45, 0.1, 0.55, 0.35],
                dtype=np.float64,
            ),
            SDK2_SAFE_UPPER_RAD_20 - 1e-3,
        )
        base_kwargs = dict(
            tool_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            blade_tip_z_m=0.065,
            tool_lin_vel_mps=np.zeros(3),
            tool_ang_vel_rps=np.zeros(3),
            finger_forces_n=np.array([2.4, 2.1, 2.3, 1.8, 0.0]),
            belly_pad_contact_mask=np.array([True, True, True, True, False]),
            contact_z_tool_m=np.array([0.160, 0.138, 0.136, 0.142]),
            q20_cmd_rad=q_ok,
            hand_side="left",
            source_side="left",
            is_mirrored_copy=False,
        )
        ok_res = evaluate_handoff_to_ph2(**base_kwargs)
        self.assertTrue(ok_res["handoff_ready"], f"Expected ready: {ok_res}")

        ok_right = evaluate_handoff_to_ph2(**{**base_kwargs, "hand_side": "right", "source_side": "right"})
        self.assertTrue(ok_right["handoff_ready"])

        # P1-5: evaluate_handoff_to_ph2 MUST reject mirrored left->right CW copy directly (not a self-pass no-op!)
        with self.assertRaises(ChiralityViolationError):
            evaluate_handoff_to_ph2(**{**base_kwargs, "hand_side": "right", "source_side": "left", "is_mirrored_copy": True})

        # Empty belly-pad contact_z array must fail require_contact=True even if non-belly contacts existed elsewhere
        empty_bp = evaluate_handoff_to_ph2(**{**base_kwargs, "contact_z_tool_m": np.empty(0, dtype=np.float64), "require_contact": True})
        self.assertFalse(empty_bp["handoff_ready"])
        self.assertFalse(empty_bp["checks"]["grip_band_valid"])

        # Reject > 5 deg tilt, > 4.0 N force, grip band outside [132, 160] mm, missing thumb, and SDK 2.0.0 violation
        ang = math.radians(12.0)
        tilted = evaluate_handoff_to_ph2(**{**base_kwargs, "tool_quat_wxyz": np.array([math.cos(ang / 2), math.sin(ang / 2), 0.0, 0.0])})
        self.assertFalse(tilted["checks"]["axis_aligned"])

        over_f = evaluate_handoff_to_ph2(**{**base_kwargs, "finger_forces_n": np.array([4.5, 2.0, 2.0, 1.5, 0.0])})
        self.assertFalse(over_f["checks"]["force_le_4n"])

        bad_band = evaluate_handoff_to_ph2(**{**base_kwargs, "contact_z_tool_m": np.array([0.185, 0.182, 0.180])})
        self.assertFalse(bad_band["checks"]["grip_band_valid"])

        no_thumb = evaluate_handoff_to_ph2(**{**base_kwargs, "belly_pad_contact_mask": np.array([False, True, True, True, False])})
        self.assertFalse(no_thumb["checks"]["belly_pad_opposing"])

        q_bad = q_ok.copy()
        q_bad[0] = math.radians(125.0)
        bad_sdk = evaluate_handoff_to_ph2(**{**base_kwargs, "q20_cmd_rad": q_bad})
        self.assertFalse(bad_sdk["checks"]["sdk2_valid"])
        with self.assertRaises(SDK2LimitViolationError):
            rad_to_sdk2_deg(q_bad, strict=True)

    def test_p2_3_true_com_kinetic_energy_matches_mj_energyVel(self) -> None:
        xml = """
        <mujoco>
          <option><flag energy="enable"/></option>
          <worldbody>
            <body name="screwdriver" pos="0.1 -0.2 0.3" euler="0.4 -0.5 0.7">
              <freejoint name="screwdriver_free"/>
              <inertial pos="0 0 0.1309" mass="0.065" diaginertia="1.55e-4 1.55e-4 8e-6"/>
              <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.015"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        d.qvel[:] = [0.3, -0.4, 0.5, 1.2, -2.5, 3.1]
        mujoco.mj_forward(m, d)
        mujoco.mj_energyVel(m, d)
        mujoco.mj_comVel(m, d)

        bid = m.body("screwdriver").id
        cvel_t = d.cvel[bid]
        omega_w, v_com_w = cvel_t[:3], cvel_t[3:]
        R_i = d.ximat[bid].reshape(3, 3)
        omega_i = R_i.T @ omega_w
        ke_cvel = 0.5 * float(m.body_mass[bid]) * float(np.dot(v_com_w, v_com_w)) + 0.5 * float(
            np.dot(omega_i, m.body_inertia[bid] * omega_i)
        )
        self.assertAlmostEqual(ke_cvel, float(d.energy[1]), places=12)


if __name__ == "__main__":
    unittest.main()
