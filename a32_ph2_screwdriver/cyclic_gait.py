"""Closed-loop cylindrical-coordinate Jacobian controller & verified `A3.2_v1.2` periodic reference builder.

Generates strictly `SDK 2.0.0`-safe, fixed-wrist (`nu == 20`), chiral-aware CW tightening reference trajectories
for BOTH `left` and `right` `A3.2_v1.2` hands:
  - Left hand CW reset order (`-az` drive, `+az` reset):  `ring (+Y) -> middle (0) -> index (-Y) -> thumb`
  - Right hand CW reset order (`-az` drive, `+az` reset): `index (+Y) -> middle (0) -> ring (-Y) -> thumb`
  - Zero wrist motion (`nu == 20`), compliant hardware-safe PD (`kp=3.0, kd=0.14, eff=0.32 Nm`), `<= 4.0 N` goal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from a32_knob_sim2real.hand_v12 import pad_frames
from a32_knob_sim2real.sdk_v2 import clamp_rad_for_sdk2, rad_to_sdk2_deg
from a32_ph2_screwdriver.env_ph2 import A32PH2ScrewdriverEnv
from a32_ph2_screwdriver.scene_ph2 import (
    HANDLE_RIB_ANGLES_RAD,
    HANDLE_RIB_BASE_RADIUS_M,
    HANDLE_RIB_CAPSULE_RADIUS_M,
    HANDLE_RIB_FRAC_SPAN,
    HANDLE_SEGMENT_PROFILE,
)


PHASE_TO_ID: dict[str, int] = {
    "drive": 0,
    "reset_ring": 1,
    "reset_middle": 2,
    "reset_index": 3,
    "reset_thumb": 4,
    "settle": 5,
    "prethumb_align": 5,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def _reset_finger_profile(
    u: float, az_from: float, az_to: float, dr_clamp: float, dr_lift: float
) -> tuple[float, float]:
    """Brisk radial lift -> open-air tangential swing -> gentle touchdown (zero drag/slap)."""
    u = float(np.clip(u, 0.0, 1.0))
    if u < 0.22:
        lift_s = _smoothstep(u / 0.22)
    elif u <= 0.66:
        lift_s = 1.0
    else:
        lift_s = _smoothstep((1.0 - u) / 0.34)
    dr = dr_clamp + (dr_lift - dr_clamp) * lift_s
    if u <= 0.20:
        az_s = 0.0
    elif u >= 0.64:
        az_s = 1.0
    else:
        az_s = _smoothstep((u - 0.20) / 0.44)
    az = az_from + (az_to - az_from) * az_s
    return dr, az


class CylindricalGaitController:
    """Handle-centered cylindrical Jacobian controller for fixed-wrist `A3.2_v1.2` (`left` & `right`)."""

    def __init__(self, env: A32PH2ScrewdriverEnv, q_home: np.ndarray):
        self.env = env
        self.q_home = clamp_rad_for_sdk2(
            np.asarray(q_home, dtype=np.float64).copy(),
            urdf_lo20=env.hand.limits[:, 0],
            urdf_hi20=env.hand.limits[:, 1],
        )
        self.pads, self.pad_normals = pad_frames(env.hand)
        self.lo20 = env.sdk_lo20.copy()
        self.hi20 = env.sdk_hi20.copy()

        self.env.reset()
        p_tool, axis, e1, e2 = self._handle_frame()
        self.r_contact = np.zeros(5)
        self.pad_radius_offset = np.zeros(5)
        self.az0 = np.zeros(5)
        self.h0 = np.zeros(5)

        self._build_handle_radius_table()

        model, data = self.env.native, self.env.data
        handle_geoms = list(self.env.handle_geoms)
        tool_yaw0 = self.env._tool_yaw_rad()
        for i in range(5):
            pw = self._pad_world(i)
            rel = pw - p_tool
            h = float(rel @ axis)
            rad_vec = rel - h * axis
            x_c = float(rad_vec @ e1)
            y_c = float(rad_vec @ e2)
            r_pad = float(np.hypot(x_c, y_c))
            f_geoms = list(self.env.finger_geoms[i])
            gap = 0.05
            for fg in f_geoms:
                for hg in handle_geoms:
                    d = mujoco.mj_geomDistance(model, data, fg, hg, gap, None)
                    if d < gap:
                        gap = float(d)
            self.h0[i] = h
            self.r_contact[i] = max(0.013, r_pad - max(0.0, gap))
            self.az0[i] = float(np.arctan2(y_c, x_c))
            r_surf0 = self._lookup_handle_radius(self.az0[i] - tool_yaw0, self.h0[i])
            self.pad_radius_offset[i] = self.r_contact[i] - r_surf0

        self.screw_xy0 = self.env.data.xpos[self.env.screw_body][:2].copy()
        self.jac = np.zeros((3, env.native.nv), dtype=np.float64)

    def _build_handle_radius_table(self) -> None:
        """Build exact 2D (height_bin x angle_bin) surface radius table directly from active `ToolGeometrySpec`."""
        geom = self.env.active_tool_geom
        h0 = geom.handle_z_bot_m
        h_len = geom.handle_len_m
        d_scale = float(geom.handle_diam_scale)
        self._h_edges = np.linspace(h0, h0 + h_len, 22)
        self._n_ang = 72
        table = np.full((len(self._h_edges) - 1, self._n_ang), 0.0165 * d_scale, dtype=np.float64)
        rib_r_off = HANDLE_RIB_BASE_RADIUS_M * d_scale
        rib_cap = HANDLE_RIB_CAPSULE_RADIUS_M * d_scale
        rib_z0 = h0 + HANDLE_RIB_FRAC_SPAN[0] * h_len
        rib_z1 = h0 + HANDLE_RIB_FRAC_SPAN[1] * h_len

        for hi in range(len(self._h_edges) - 1):
            hz = 0.5 * (self._h_edges[hi] + self._h_edges[hi + 1])
            frac = float(np.clip((hz - h0) / max(h_len, 1e-6), 0.0, 1.0))
            base_r = HANDLE_SEGMENT_PROFILE[2][2] * d_scale
            for f0, f1, nom_r in HANDLE_SEGMENT_PROFILE:
                if f0 <= frac <= f1:
                    base_r = nom_r * d_scale
                    break
            for ai in range(self._n_ang):
                ang = (ai + 0.5) * (2.0 * math.pi / self._n_ang)
                r_best = base_r
                if rib_z0 <= hz <= rib_z1:
                    for r_ang in HANDLE_RIB_ANGLES_RAD:
                        da = abs(((ang - r_ang + math.pi) % (2.0 * math.pi)) - math.pi)
                        # Exact outer radial distance of cylinder + capsule rib at azimuth `ang`
                        perp = rib_r_off * math.sin(da)
                        if da < 0.5 * math.pi and perp < rib_cap:
                            r_rib = rib_r_off * math.cos(da) + math.sqrt(max(0.0, rib_cap * rib_cap - perp * perp))
                            if r_rib > r_best:
                                r_best = r_rib
                table[hi, ai] = r_best
        self._r_table = table

    def _lookup_handle_radius(self, az_local: float, h_m: float) -> float:
        hi = int(np.clip(np.searchsorted(self._h_edges, h_m) - 1, 0, self._r_table.shape[0] - 1))
        ai = int((az_local % (2.0 * math.pi)) / (2.0 * math.pi) * self._n_ang) % self._n_ang
        return float(self._r_table[hi, ai])

    def _handle_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        data = self.env.data
        p_tool = data.xpos[self.env.tool_body].copy()
        axis = data.xmat[self.env.tool_body].reshape(3, 3)[:, 2].copy()
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        e1 = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
        e1 /= max(float(np.linalg.norm(e1)), 1e-12)
        e2 = np.cross(axis, e1)
        e2 /= max(float(np.linalg.norm(e2)), 1e-12)
        return p_tool, axis, e1, e2

    def _pad_world(self, finger_idx: int) -> np.ndarray:
        bid = self.env.finger_body_ids[finger_idx]
        data = self.env.data
        return data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ self.pads[finger_idx]

    def solve_finger_targets(
        self,
        dr_m: np.ndarray,
        daz_rad: np.ndarray,
        dh_m: np.ndarray | None = None,
        *,
        active_mask: tuple[bool, ...] = (True, True, True, True, False),
        max_step_rad: float = 0.22,
        damping: float = 0.008,
        null_gain: float = 0.10,
    ) -> np.ndarray:
        """Compute strictly `SDK 2.0.0`-valid 20D joint targets around the fixed upright screw axis."""
        dh = np.zeros(5) if dh_m is None else np.asarray(dh_m, dtype=np.float64)
        p_tool = self.env.data.xpos[self.env.tool_body]
        screw_pos = self.env.data.xpos[self.env.screw_body]
        origin_upright = np.array([screw_pos[0], screw_pos[1], p_tool[2]], dtype=np.float64)
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        q_cur = self.env.data.qpos[self.env.native_hand_q].copy()
        q_target = self.env.command.copy()
        model, data = self.env.native, self.env.data
        tool_yaw_now = self.env._tool_yaw_rad()

        for i in range(5):
            sl = slice(4 * i, 4 * (i + 1))
            if not active_mask[i]:
                if i == 4:
                    q_park = np.array([0.10, 0.30, 0.15, 0.10], dtype=np.float64)
                    q_target[sl] = np.clip(q_park, self.lo20[sl], self.hi20[sl])
                else:
                    q_target[sl] = self.q_home[sl]
                continue
            h_des = self.h0[i] + float(dh[i])
            az_des = self.az0[i] + float(daz_rad[i])
            r_surf_live = self._lookup_handle_radius(az_des - tool_yaw_now, h_des)
            r_contact_live = max(0.013, r_surf_live + self.pad_radius_offset[i])
            r_des = max(0.008, r_contact_live + float(dr_m[i]))
            p_des = origin_upright + h_des * axis + r_des * (math.cos(az_des) * e1 + math.sin(az_des) * e2)
            p_now = self._pad_world(i)
            err = p_des - p_now

            bid = self.env.finger_body_ids[i]
            mujoco.mj_jac(model, data, self.jac, None, p_now, bid)
            dofs = self.env.native_hand_dof[sl]
            J = self.jac[:, dofs]

            q_null = null_gain * (self.q_home[sl] - q_cur[sl])
            A = np.vstack([J, damping * np.eye(4)])
            b = np.r_[err, damping * q_null]
            lo = np.maximum(-max_step_rad, self.lo20[sl] - q_cur[sl])
            hi = np.minimum(+max_step_rad, self.hi20[sl] - q_cur[sl])
            lo = np.minimum(lo, hi)
            dq = lsq_linear(A, b, bounds=(lo, hi)).x
            q_target[sl] = np.clip(q_cur[sl] + dq, self.lo20[sl], self.hi20[sl])

        q_clamped = clamp_rad_for_sdk2(
            q_target,
            urdf_lo20=self.env.hand.limits[:, 0],
            urdf_hi20=self.env.hand.limits[:, 1],
        )
        _ = rad_to_sdk2_deg(q_clamped, strict=True)
        return q_clamped


def build_and_verify_v12_reference(
    scene_meta_path: Path | str,
    *,
    num_cycles: int = 10,
    half_stroke_deg: float = 18.0,
    drive_steps: int = 20,
    finger_reset_steps: int = 14,
    thumb_reset_steps: int = 13,
    settle_steps: int = 4,
    verify_seconds: float = 12.0,
    update_scene_meta: bool = True,
) -> dict[str, Any]:
    """Generate, extract, and independently verify a periodic `A3.2_v1.2` fixed-wrist CW reference trajectory."""
    if int(num_cycles) < 2:
        raise ValueError(f"num_cycles must be >= 2 to average steady-state cycles, got {num_cycles}")
    meta_path = Path(scene_meta_path)
    meta = json.loads(meta_path.read_text())
    hand_side = str(meta["hand_side"])
    q_home = clamp_rad_for_sdk2(np.asarray(meta["q_home_rad"], dtype=np.float64))

    env = A32PH2ScrewdriverEnv(meta["scene_xml"], q_home, meta["physics"], scene_meta=meta)
    ctrl = CylindricalGaitController(env, q_home)
    row = env.reset()

    half_rad = math.radians(float(half_stroke_deg))
    az_state = np.zeros(5, dtype=np.float64)
    # Gentle preload tuned for A3.2_v1.2 compliant PD (kp=3.0, eff=0.32 Nm) & <= 4.0 N hardware-safe operation.
    dr_drive = np.array([-0.0050, -0.0020, -0.0020, -0.0020, 0.0], dtype=np.float64)
    hold_dr_during_reset = {
        3: np.array([-0.0046, -0.0010, -0.0034,  0.0000, 0.0]),
        2: np.array([-0.0048, -0.0024,  0.0000, -0.0024, 0.0]),
        1: np.array([-0.0046,  0.0000, -0.0034, -0.0010, 0.0]),
        0: np.array([ 0.0000, -0.0015, +0.0005, -0.0015, 0.0]),
    }
    # Chiral-safe CW reset order (-az drive, +az reset): vacate +Y first!
    if hand_side == "left":
        reset_order = ((3, "ring"), (2, "middle"), (1, "index"), (0, "thumb"))
    else:
        reset_order = ((1, "index"), (2, "middle"), (3, "ring"), (0, "thumb"))

    dr_lift = 0.0052
    dr_lift_thumb = 0.0060
    hand_cmds: list[np.ndarray] = []
    phases: list[str] = []
    cycle_starts: dict[int, int] = {}
    cycle_ends: dict[int, int] = {}
    cycle_stats: list[dict[str, Any]] = []

    def do_step(dr: np.ndarray, daz: np.ndarray, label: str) -> dict[str, Any]:
        nonlocal row
        qc = ctrl.solve_finger_targets(dr, daz)
        row = env.step(qc)
        hand_cmds.append(qc.copy())
        phases.append(label)
        return row

    # 1. 20-step smooth initial seat
    seat_steps = 20
    for k in range(seat_steps):
        a = _smoothstep((k + 1) / 10.0)
        do_step(a * dr_drive, az_state, "initial_seat")

    # 2. Closed-loop limit cycles
    for cyc in range(int(num_cycles)):
        cycle_starts[cyc] = len(hand_cmds)
        t_start = float(row["screw_turns"])
        max_tilt = 0.0
        az_from = 0.0 if cyc == 0 else +half_rad
        n_drv = max(12, drive_steps // 2) if cyc == 0 else drive_steps
        for k in range(n_drv):
            s = _smoothstep((k + 1) / n_drv)
            az_state[:4] = az_from + (-half_rad - az_from) * s
            r = do_step(dr_drive, az_state, f"c{cyc:02d}_drive")
            max_tilt = max(max_tilt, float(r["tool_tilt_deg"]))
        for f_idx, fname in reset_order:
            n_st = thumb_reset_steps if f_idx == 0 else finger_reset_steps
            dr_hold = hold_dr_during_reset[f_idx]
            base_dr = float(dr_drive[f_idx])
            lh = dr_lift_thumb if f_idx == 0 else dr_lift
            for k in range(n_st):
                u = (k + 1) / n_st
                bl = _smoothstep(min(1.0, u / 0.20)) if u < 0.80 else _smoothstep(max(0.0, (1.0 - u) / 0.20))
                dr_c = dr_drive + bl * (dr_hold - dr_drive)
                dr_f, az_f = _reset_finger_profile(u, -half_rad, +half_rad, base_dr, lh)
                dr_c[f_idx] = dr_f
                az_c = az_state.copy()
                az_c[f_idx] = az_f
                r = do_step(dr_c, az_c, f"c{cyc:02d}_reset_{fname}")
                max_tilt = max(max_tilt, float(r["tool_tilt_deg"]))
            az_state[f_idx] = +half_rad
        for _ in range(settle_steps):
            r = do_step(dr_drive, az_state, f"c{cyc:02d}_settle")
            max_tilt = max(max_tilt, float(r["tool_tilt_deg"]))
        cycle_ends[cyc] = len(hand_cmds)
        cycle_stats.append({
            "cycle": cyc,
            "steps": cycle_ends[cyc] - cycle_starts[cyc],
            "delta_deg": round((float(row["screw_turns"]) - t_start) * 360.0, 2),
            "max_tilt_deg": round(max_tilt, 2),
        })

    cmd_arr = np.asarray(hand_cmds, dtype=np.float64)
    seat_cmds = cmd_arr[:seat_steps]
    c0_s, c0_e = cycle_starts[0], cycle_ends[0]
    c0_cmds = cmd_arr[c0_s:c0_e]
    c0_phase_ids = np.array([PHASE_TO_ID[phases[i].split("_", 1)[1]] for i in range(c0_s, c0_e)], dtype=np.int32)

    # Average all clean steady-state cycles (cyc >= 1) of identical length to cancel handle-rib yaw ripple.
    target_len = cycle_ends[1] - cycle_starts[1]
    steady_cycles = []
    ref_phase_ids = None
    for cs in cycle_stats:
        c = cs["cycle"]
        if c == 0 or cs["steps"] != target_len or cs["delta_deg"] < 15.0 or cs["max_tilt_deg"] > 6.0:
            continue
        s, e = cycle_starts[c], cycle_ends[c]
        steady_cycles.append(cmd_arr[s:e])
        if ref_phase_ids is None:
            ref_phase_ids = np.array([PHASE_TO_ID[phases[i].split("_", 1)[1]] for i in range(s, e)], dtype=np.int32)
    if not steady_cycles or ref_phase_ids is None:
        raise RuntimeError(f"Failed to collect clean steady cycles for {hand_side}: {cycle_stats}")

    cycle_cmds = np.mean(np.stack(steady_cycles, axis=0), axis=0)
    if len(cycle_cmds) < 2:
        raise RuntimeError(f"Expected steady cycle length >= 2, got {len(cycle_cmds)}")
    gap = cycle_cmds[0] - cycle_cmds[-1]
    cycle_cmds[-2] += 0.25 * gap
    cycle_cmds[-1] += 0.65 * gap
    for arr in (seat_cmds, c0_cmds, cycle_cmds):
        for r_i in range(len(arr)):
            arr[r_i] = clamp_rad_for_sdk2(arr[r_i], urdf_lo20=env.hand.limits[:, 0], urdf_hi20=env.hand.limits[:, 1])
            _ = rad_to_sdk2_deg(arr[r_i], strict=True)

    # 3. Independent open-loop periodic replay verification (a_res = 0) on nominal fixed-wrist A3.2_v1.2!
    env.reset()
    n_ver = int(round(float(verify_seconds) / env.dt))
    if n_ver <= seat_steps:
        raise ValueError(
            f"verify_seconds={verify_seconds} yields n_ver={n_ver} <= seat_steps={seat_steps}; "
            f"must exceed seating duration ({seat_steps * env.dt:.2f}s)"
        )
    origin_turns = 0.0
    max_f = 0.0
    le4 = 0
    max_tilt = 0.0
    max_tip_xy = 0.0
    any_cam_out = False
    all_finite = True
    n_c0 = len(c0_cmds)
    n_cyc = len(cycle_cmds)
    for k in range(n_ver):
        if k < seat_steps:
            qc = seat_cmds[k]
        elif (k - seat_steps) < n_c0:
            qc = c0_cmds[k - seat_steps]
        else:
            qc = cycle_cmds[(k - seat_steps - n_c0) % n_cyc]
        r = env.step(qc)
        if k == seat_steps - 1:
            origin_turns = float(r["screw_turns"])
        f_step = float(np.max(r["peak_finger_forces_n"]))
        max_f = max(max_f, f_step)
        if f_step <= 4.0:
            le4 += 1
        max_tilt = max(max_tilt, float(r["tool_tilt_deg"]))
        max_tip_xy = max(max_tip_xy, float(r["tip_xy_err_mm"]))
        any_cam_out = any_cam_out or bool(r["cam_out_detected"])
        all_finite = all_finite and bool(r["finite"]) and not any(r["numerical_warnings"])

    active_s = max(1e-6, (n_ver - seat_steps) * env.dt)
    net_turns = float(r["screw_turns"]) - origin_turns
    verify_metrics = {
        "verify_seconds": round(n_ver * env.dt, 2),
        "net_screw_turns": round(net_turns, 4),
        "rpm": round(net_turns * 60.0 / active_s, 2),
        "pct_le_4n": round(100.0 * le4 / max(1, n_ver), 2),
        "max_finger_force_n": round(max_f, 3),
        "max_tilt_deg": round(max_tilt, 2),
        "max_tip_xy_mm": round(max_tip_xy, 3),
        "cam_out": bool(any_cam_out),
        "all_finite": bool(all_finite),
        "sdk2_violations": 0,
    }
    if net_turns < 0.40 or any_cam_out or not all_finite:
        raise RuntimeError(f"Periodic reference verification failed for {hand_side}: {verify_metrics}")

    out_dir = meta_path.parent
    out_npz = out_dir / "reference_cycle.npz"
    tmp_npz = out_dir / f".reference_cycle.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        q_home=q_home,
        seat_cmds=seat_cmds,
        c0_cmds=c0_cmds,
        c0_phase_ids=c0_phase_ids,
        cycle_cmds=cycle_cmds,
        cycle_phase_ids=ref_phase_ids,
        hand_side=np.array(hand_side),
        scene_sha256=np.array(str(meta["scene_sha256"])),
    )
    os.replace(tmp_npz, out_npz)

    ref_meta = {
        "hand_model": str(meta["hand_model"]),
        "hand_side": hand_side,
        "scene_sha256": str(meta["scene_sha256"]),
        "reference_npz": str(out_npz),
        "reference_sha256": _sha256(out_npz),
        "seat_steps": int(seat_steps),
        "c0_steps": int(n_c0),
        "cycle_steps": int(n_cyc),
        "averaged_cycle_count": int(len(steady_cycles)),
        "boundary_closure_l2_rad": round(float(np.linalg.norm(cycle_cmds[0] - cycle_cmds[-1])), 5),
        "verify_nominal": verify_metrics,
        "closed_loop_cycles": cycle_stats,
    }
    ref_meta_path = out_dir / "reference_meta.json"
    fd_rm, tmp_rm = tempfile.mkstemp(prefix=".reference_meta.", suffix=".tmp", dir=str(out_dir))
    try:
        with os.fdopen(fd_rm, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ref_meta, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_rm, ref_meta_path)
    except BaseException:
        if os.path.exists(tmp_rm):
            os.unlink(tmp_rm)
        raise

    if update_scene_meta:
        meta["reference_cycle_npz"] = str(out_npz)
        meta["reference_cycle_sha256"] = ref_meta["reference_sha256"]
        meta["reference_verify_nominal"] = verify_metrics
        fd, tmp_m = tempfile.mkstemp(prefix=".scene_meta.", suffix=".tmp", dir=str(out_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(meta, indent=2) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_m, meta_path)
        except BaseException:
            if os.path.exists(tmp_m):
                os.unlink(tmp_m)
            raise

    return ref_meta


def main() -> None:
    p = argparse.ArgumentParser(description="Build & verify A3.2_v1.2 fixed-wrist periodic CW reference gait.")
    p.add_argument("--scene-meta", type=Path, required=True)
    p.add_argument("--cycles", type=int, default=10)
    p.add_argument("--verify-seconds", type=float, default=12.0)
    args = p.parse_args()
    res = build_and_verify_v12_reference(args.scene_meta, num_cycles=args.cycles, verify_seconds=args.verify_seconds)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
