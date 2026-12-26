"""Continuous 20-Knob (4x5) Sequential Assembly Demo on `A3.2_v1.2` + `SDK 2.0.0` (0-GPU Pure CPU).

Reuses an ALREADY-CERTIFIED fixed-wrist single-screw `A3.2_v1.2` pure-NumPy Actor (`no_tactile` 197D,
`zero_priv_leakage_diff == 0.0`, `numpy_vs_pytorch_max_err < 1e-6`) paired with:
  - Strictly LOCKED arm flange (`arm_target_xyz=None`, zero wrist yaw, zero wrist drift) during screwing.
  - Smooth cosine `SAFE_RELEASE` back to wide collision-free `q_start20` (`>= 6.5 mm` radial clearance).
  - Bounded 3-segment quintic Cartesian arm-flange hops (`plan_bounded_quintic_transit`: lift `+45 mm` ->
    XY glide `<= 0.25 m/s` -> lower `<= 0.10 m/s`, zero teleporting, zero wrist yaw) across all 20 knobs.
  - Strict `SDK 2.0.0` rotary-limit clamping and zero-violation audit on every 50 Hz tick.
  - Full bit-exact open-loop replay audit (`max_qpos_err == 0.0`, `max_turns_err == 0.0`).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from a32_knob_sim2real.hand_v12 import DEFAULT_DATA_ROOT
from a32_knob_sim2real.sdk_v2 import (
    A3_HAND_MODEL_V12,
    A3_SDK_VERSION,
    VALID_HAND_SIDES,
    clamp_rad_for_sdk2,
    rad_to_sdk2_deg,
    sdk2_deg_to_rad,
    sdk2_rotary_violations,
    validate_dual_hand_bundle,
)
from a32_knob_sim2real.tactile_proxy import (
    MODALITY_NO_TACTILE,
    MODALITY_WITH_TACTILE,
    VALID_MODALITIES,
    TactileContractError,
    TactileDRParams,
    TactileLatencyBuffer,
    TactileProxyConfig,
    apply_tactile_dr,
    sample_tactile_dr_params,
    validate_tactile_scale_compatibility,
)
from a32_multi_knob.deploy_real_multi_screw import (
    PureNumpyMultiScrewActor,
    adapt_single_screw_bundle,
    resolve_multi_screw_bundle_dir,
)
from a32_multi_knob.gait_math_v12 import (
    BASE_FREQ_HZ,
    BLEND_STEPS,
    FREQ_SPAN_HZ,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    TACTILE_FORCE_SCALE_N,
    MultiScrewObsHistory,
    ScrewBoardWaypoint,
    compute_residual_target_20,
    plan_bounded_quintic_transit,
    validate_cadence_params,
)


def _prepare_bundle(
    bundle_dir: Path,
    *,
    out_dir: Path,
    hand_side: str,
    obs_modality: str,
    ring_little_curled_q8: np.ndarray,
) -> Path:
    """Resolve a multi-screw bundle or adapt a certified single-screw v1.2 bundle (including dual-hand roots)."""
    target = Path(bundle_dir)
    if (target / "matrix_2x2_manifest.json").is_file():
        return resolve_multi_screw_bundle_dir(
            target,
            hand_side=hand_side,
            obs_modality=obs_modality,
            require_hardware_calibrated=False,
        )
    if (target / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(
            target,
            require_both_ready=False,
            expected_screw_direction="cw_tighten",
        )
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise ValueError(f"Dual-hand bundle side {hand_side!r} is status={entry['status']!r} (not ready)")
        target = target / entry["subdir"]

    cfg_path = target / "deploy_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        if "modality_metadata" not in cfg or cfg.get("task") != "a32_v12_sequential_multi_screw":
            return adapt_single_screw_bundle(
                target,
                out_dir / "adapted_bundle",
                hand_side=hand_side,
                obs_modality=obs_modality,
                ring_little_curled_q8=ring_little_curled_q8,
                source_run=str(target),
            )
    return resolve_multi_screw_bundle_dir(
        target,
        hand_side=hand_side,
        obs_modality=obs_modality,
        require_hardware_calibrated=False,
    )


def _resolve_tactile_runtime_contract(
    cfg: dict[str, Any],
    *,
    obs_modality: str,
    allow_tactile_scale_adaptation: bool,
    tactile_force_scale_n: float | None,
) -> dict[str, Any]:
    """Resolve and validate per-task tactile scale & centroid alignment for 20-screw rollouts."""
    if obs_modality == MODALITY_NO_TACTILE:
        return {
            "enabled": False,
            "force_full_scale_n": None,
            "centroid_axes": "none",
            "adapted_from_single_screw": False,
        }

    is_adapted_single = bool(cfg.get("adapted_from_single_screw_bundle"))
    default_bundle_scale = 6.0 if is_adapted_single else float(TACTILE_FORCE_SCALE_N)
    raw_scale = cfg.get("tactile_sim_force_full_scale_n", default_bundle_scale)
    if isinstance(raw_scale, (bool, np.bool_)) or not isinstance(raw_scale, (int, float, np.integer, np.floating)):
        raise TactileContractError(
            f"Invalid tactile_sim_force_full_scale_n={raw_scale!r} in deploy_config.json"
        )
    bundle_scale_n = float(raw_scale)
    if not (math.isfinite(bundle_scale_n) and bundle_scale_n > 0.0):
        raise TactileContractError(
            f"Invalid tactile_sim_force_full_scale_n={raw_scale!r} in deploy_config.json"
        )

    if tactile_force_scale_n is not None:
        validate_tactile_scale_compatibility(
            tactile_force_scale_n,
            bundle_scale_n,
            context="run_all20_v12 caller --tactile-force-scale-n vs bundle",
        )

    native_multi_scale_n = float(TACTILE_FORCE_SCALE_N)
    scale_differs_from_multi = not math.isclose(bundle_scale_n, native_multi_scale_n, rel_tol=1e-6, abs_tol=1e-9)
    if scale_differs_from_multi and not allow_tactile_scale_adaptation:
        validate_tactile_scale_compatibility(
            bundle_scale_n,
            native_multi_scale_n,
            context=(
                "run_all20_v12 with_tactile scale mismatch between reused bundle and native multi-screw "
                "(pass --allow-tactile-scale-adaptation to explicitly adapt force scale & local_xy centroids)"
            ),
        )

    centroid_axes = str(
        cfg.get("tactile_centroid_axes", "local_xy" if is_adapted_single else "zero_placeholder")
    )
    valid_centroid_axes = ("local_xy", "zero_placeholder")
    if centroid_axes not in valid_centroid_axes:
        raise TactileContractError(
            f"Unsupported tactile_centroid_axes={centroid_axes!r}; expected one of {valid_centroid_axes}"
        )
    return {
        "enabled": True,
        "force_full_scale_n": bundle_scale_n,
        "native_multi_screw_scale_n": native_multi_scale_n,
        "centroid_axes": centroid_axes,
        "adapted_from_single_screw": is_adapted_single,
        "scale_adaptation_active": bool(scale_differs_from_multi and allow_tactile_scale_adaptation),
    }


def _peek_bundle_deploy_config(
    bundle_dir: Path,
    *,
    hand_side: str,
    obs_modality: str,
) -> dict[str, Any] | None:
    """Read-only peek at a source bundle's `deploy_config.json` before writing any adapted bundle to disk."""
    target = Path(bundle_dir)
    if (target / "matrix_2x2_manifest.json").is_file():
        target = target / obs_modality
    if (target / "dual_hand_manifest.json").is_file():
        manifest = validate_dual_hand_bundle(
            target,
            require_both_ready=False,
            expected_screw_direction="cw_tighten",
        )
        entry = manifest["sides"][hand_side]
        if entry["status"] != "ready":
            raise ValueError(f"Dual-hand bundle side {hand_side!r} is status={entry['status']!r} (not ready)")
        target = target / entry["subdir"]
    cfg_path = target / "deploy_config.json"
    if not cfg_path.is_file():
        return None
    raw_cfg = json.loads(cfg_path.read_text())
    if "modality_metadata" not in raw_cfg or raw_cfg.get("task") != "a32_v12_sequential_multi_screw":
        preview = dict(raw_cfg)
        preview.setdefault("adapted_from_single_screw_bundle", str(target))
        if obs_modality == MODALITY_WITH_TACTILE:
            preview.setdefault("tactile_sim_force_full_scale_n", 6.0)
            preview.setdefault("tactile_centroid_axes", "local_xy")
        return preview
    return raw_cfg


def run_all20_v12_demo(
    demo_meta_path: Path,
    bundle_path: Path,
    out_dir: Path,
    *,
    hand_side: str | None = None,
    obs_modality: str = MODALITY_NO_TACTILE,
    dr_level: float = 0.0,
    dr_seed: int = 2026,
    allow_tactile_scale_adaptation: bool = False,
    tactile_force_scale_n: float | None = None,
    goal_turns: float = 9.0,
    max_knob_seconds: float = 22.0,
    clearance_z_m: float = 0.045,
    max_xy_speed_m_s: float = 0.25,
    max_z_speed_m_s: float = 0.10,
    release_seconds: float = 0.34,
    settle_steps: int = 5,
    trace_stride: int = 2,
    verify_replay: bool = True,
) -> dict[str, Any]:
    """Execute one unbroken 20-knob sequential rollout + bit-exact open-loop replay on CPU."""
    if obs_modality not in VALID_MODALITIES:
        raise ValueError(f"Invalid obs_modality={obs_modality!r}; expected one of {VALID_MODALITIES}")
    dr_lv = float(dr_level)
    if not (math.isfinite(dr_lv) and dr_lv >= 0.0):
        raise ValueError(f"dr_level must be finite >= 0.0, got {dr_level!r}")

    demo_meta = json.loads(demo_meta_path.read_text())
    resolved_side = hand_side or str(demo_meta["hand_side"])
    if resolved_side != str(demo_meta["hand_side"]):
        raise ValueError(f"Hand side mismatch: requested {resolved_side!r}, demo_meta has {demo_meta['hand_side']!r}")
    if demo_meta.get("hand_model") != A3_HAND_MODEL_V12:
        raise ValueError(f"Expected hand_model={A3_HAND_MODEL_V12!r}, got {demo_meta.get('hand_model')!r}")

    # Pre-write tactile contract check BEFORE creating out_dir or writing adapted_bundle to disk!
    preview_cfg = _peek_bundle_deploy_config(
        bundle_path,
        hand_side=resolved_side,
        obs_modality=obs_modality,
    )
    if preview_cfg is not None:
        _resolve_tactile_runtime_contract(
            preview_cfg,
            obs_modality=obs_modality,
            allow_tactile_scale_adaptation=allow_tactile_scale_adaptation,
            tactile_force_scale_n=tactile_force_scale_n,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    rl_curled8 = np.asarray(demo_meta["start_qpos_rad"][12:], dtype=np.float64)
    adapted_dir = _prepare_bundle(
        bundle_path,
        out_dir=out_dir,
        hand_side=resolved_side,
        obs_modality=obs_modality,
        ring_little_curled_q8=rl_curled8,
    )
    cfg = json.loads((adapted_dir / "deploy_config.json").read_text())
    exp = json.loads((adapted_dir / "export_manifest.json").read_text())
    tactile_runtime = _resolve_tactile_runtime_contract(
        cfg,
        obs_modality=obs_modality,
        allow_tactile_scale_adaptation=allow_tactile_scale_adaptation,
        tactile_force_scale_n=tactile_force_scale_n,
    )
    actor = PureNumpyMultiScrewActor(adapted_dir / "actor_policy_weights.npz")

    knots12 = np.asarray(cfg["gait_knots_12"], dtype=np.float64)
    q_start20 = np.asarray(cfg["start_qpos_rad"], dtype=np.float64)
    q_rl_curled8 = q_start20[12:].copy()
    urdf_lo20 = np.asarray(cfg["urdf_lower_20"], dtype=np.float64)
    urdf_hi20 = np.asarray(cfg["urdf_upper_20"], dtype=np.float64)
    lower12 = np.asarray(cfg["policy_lower_12"], dtype=np.float64)
    upper12 = np.asarray(cfg["policy_upper_12"], dtype=np.float64)
    base_freq_hz, freq_span_hz, min_freq_hz, max_freq_hz = validate_cadence_params(
        base_freq_hz=cfg.get("base_freq_hz", BASE_FREQ_HZ),
        freq_span_hz=cfg.get("freq_span_hz", FREQ_SPAN_HZ),
        min_freq_hz=cfg.get("min_freq_hz", MIN_FREQ_HZ),
        max_freq_hz=cfg.get("max_freq_hz", MAX_FREQ_HZ),
    )
    push_hist_t0 = bool(cfg.get("push_history_on_tick0", True))

    from a32_multi_knob.env_multi_v12 import A32MultiScrewV12Env

    env = A32MultiScrewV12Env(demo_meta)
    dt = env.dt
    n_knobs = env.n_knobs
    knobs = list(demo_meta["active_knobs"])
    init_yaws_deg = [round((i * 73.5 + 15.0) % 360.0, 2) for i in range(n_knobs)]
    init_yaws_rad = [math.radians(y) for y in init_yaws_deg]

    dr_rng = np.random.default_rng(int(dr_seed)) if dr_lv > 0.0 else None
    obs_rng = np.random.default_rng(int(dr_seed) + 10007)
    per_knob_xy_err_m = np.zeros((n_knobs, 2), dtype=np.float64)
    if dr_lv > 0.0:
        # Realistic per-screw arm-indexing calibration residual (<= 3.5 mm XY, 4.2 mm radial cap @ DR=1.0).
        xy_lim = 0.0035 * dr_lv
        r_cap = 0.0042 * dr_lv
        for k_i in range(n_knobs):
            dx, dy = obs_rng.uniform(-xy_lim, xy_lim, size=2)
            r_xy = math.hypot(float(dx), float(dy))
            if r_xy > r_cap and r_xy > 1e-9:
                dx *= r_cap / r_xy
                dy *= r_cap / r_xy
            per_knob_xy_err_m[k_i] = (dx, dy)

    init_arm_xyz: np.ndarray | None = None
    if dr_lv > 0.0:
        xy0 = knobs[0]["xy"]
        init_arm_xyz = np.array(
            [float(xy0[0]) + float(per_knob_xy_err_m[0, 0]), float(xy0[1]) + float(per_knob_xy_err_m[0, 1]), 0.0],
            dtype=np.float64,
        )

    t_wall0 = time.perf_counter()
    raw = env.reset(
        init_q_override=q_start20,
        init_yaws_rad=init_yaws_rad,
        init_arm_xyz=init_arm_xyz,
        active_knob_idx=0,
        dr_rng=dr_rng,
        dr_level=dr_lv,
    )
    if dr_lv == 0.0 and int(env.data.ncon) != 0:
        raise RuntimeError(f"Expected 0 initial contacts on nominal reset, found {int(env.data.ncon)}")
    init_ncon = int(env.data.ncon)
    tactile_cfg = TactileProxyConfig()

    cmd_hand: list[np.ndarray] = []
    cmd_arm: list[np.ndarray | None] = []
    cmd_kidx: list[int] = []

    trace_qpos: list[np.ndarray] = []
    trace_tel: list[dict[str, Any]] = []
    knob_audits: list[dict[str, Any]] = []
    transit_audits: list[dict[str, Any]] = []
    completed_flags = [False] * n_knobs
    sdk2_violations_total = 0
    step_global = 0
    last_recorded_step = -1

    def _record_trace(r: dict[str, Any], phase: str, k_idx: int, force_keep: bool = False) -> None:
        nonlocal last_recorded_step
        if step_global == last_recorded_step:
            return
        if (step_global % trace_stride == 0) or force_keep:
            last_recorded_step = step_global
            trace_qpos.append(env.data.qpos.copy())
            trace_tel.append({
                "t": round(float(r["time_s"]), 3),
                "phase": phase,
                "k": int(k_idx),
                "k_turns": round(float(r["net_turns"]), 3),
                "tot_turns": round(float(sum(r["all_knob_turns"])), 3),
                "all_turns": [round(float(v), 2) for v in r["all_knob_turns"]],
                "completed": list(completed_flags),
                "f3": [round(float(v), 3) for v in r["finger_force_norm_n"]],
                "sub_f3": [round(float(v), 3) for v in r["substep_peak_finger_force_n"]],
                "board_n": round(float(r["substep_peak_board_force_n"]), 3),
                "nbr_n": round(float(r["substep_peak_neighbor_force_n"]), 3),
                "arm_xyz": [round(float(v), 4) for v in r["arm_xyz_m"]],
            })

    def _safe_step(q_des20: np.ndarray, *, active_k: int, arm_xyz: np.ndarray | None, phase: str) -> dict[str, Any]:
        nonlocal sdk2_violations_total, step_global
        q_clamped = clamp_rad_for_sdk2(q_des20, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
        deg = rad_to_sdk2_deg(q_clamped, strict=True)
        sdk2_violations_total += len(sdk2_rotary_violations(sdk2_deg_to_rad(deg)))
        cmd_hand.append(q_clamped.copy())
        cmd_arm.append(None if arm_xyz is None else np.asarray(arm_xyz, dtype=np.float64).copy())
        cmd_kidx.append(int(active_k))
        r = env.step(q_clamped, active_knob_idx=active_k, arm_target_xyz=arm_xyz, arm_max_speed_m_s=max(max_xy_speed_m_s, max_z_speed_m_s))
        step_global += 1
        _record_trace(r, phase, active_k)
        return r

    _record_trace(raw, "SCREWING", 0, force_keep=True)

    max_knob_steps = int(round(max_knob_seconds / dt))
    release_steps = max(4, int(round(release_seconds / dt)))

    for k in range(n_knobs):
        spec = knobs[k]
        # --- PHASE 1: FIXED-WRIST SCREWING ON KNOB k (arm flange strictly LOCKED!) ---
        hist = MultiScrewObsHistory(lower12, upper12, obs_modality=obs_modality)
        q_bias12 = obs_rng.uniform(-0.006 * dr_lv, 0.006 * dr_lv, size=12) if dr_lv > 0.0 else np.zeros(12, dtype=np.float64)
        if dr_lv > 0.0:
            p_d2 = min(0.30, 0.25 * dr_lv)
            p_d1 = min(0.50, 0.50 * dr_lv)
            p_d0 = max(0.0, 1.0 - p_d1 - p_d2)
            act_delay_k = int(obs_rng.choice([0, 1, 2], p=[p_d0, p_d1, p_d2]))
            obs_delay_k = int(obs_rng.random() < min(0.55, 0.50 * dr_lv))
        else:
            act_delay_k = 0
            obs_delay_k = 0

        def _read_noisy_q12(r: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            q12 = r["hand_q"][:12].copy()
            qd12 = r["hand_qd"][:12].copy()
            if dr_lv > 0.0:
                q12 = q12 + q_bias12 + obs_rng.normal(0.0, 0.003 * dr_lv, size=12)
                qd12 = qd12 + obs_rng.normal(0.0, 0.12 * dr_lv, size=12)
            return q12, qd12

        q12_init, qd12_init = _read_noisy_q12(raw)
        hist.reset(q12_init, q_start20[:12])
        q_cmd20 = q_start20.copy()
        act_queue_k: deque[np.ndarray] = deque([q_cmd20.copy() for _ in range(act_delay_k)])
        obs_queue_k: deque[tuple[np.ndarray, np.ndarray]] = deque([(q12_init, qd12_init) for _ in range(obs_delay_k + 1)])
        tactile_buf_k = TactileLatencyBuffer(max_delay_steps=8)
        tactile_dr_k = (
            sample_tactile_dr_params(tactile_cfg, rng=obs_rng, dr_scale=dr_lv)
            if (obs_modality == MODALITY_WITH_TACTILE and dr_lv > 0.0)
            else TactileDRParams.nominal()
        )
        prev_act13 = np.zeros(13, dtype=np.float64)
        res12 = np.zeros(12, dtype=np.float64)
        phi = 0.0
        freq_hz = base_freq_hz

        arm_pos_start = raw["arm_xyz_m"].copy()
        f_list: list[float] = []
        sub_f_list: list[float] = []
        max_board = 0.0
        max_nbr = 0.0
        max_pitch_err = 0.0
        max_arm_drift = 0.0
        max_wrist_yaw = 0.0
        pad_contacts = 0
        total_contacts = 0
        tau_sum = np.zeros(3, dtype=np.float64)
        warned = False
        sdk2_k0 = sdk2_violations_total

        for step_k in range(max_knob_steps):
            if step_k > 0:
                obs_queue_k.append(_read_noisy_q12(raw))
                while len(obs_queue_k) > obs_delay_k + 1:
                    obs_queue_k.popleft()
            q12_obs, qd12_obs = obs_queue_k[0]

            t_frame_k = None
            if obs_modality == MODALITY_WITH_TACTILE:
                scale_n = float(tactile_runtime["force_full_scale_n"])
                raw_slot_norm = np.asarray(raw["slot_force_norm_n"], dtype=np.float64) / scale_n
                raw_uv = (
                    np.asarray(raw["slot_centroid_uv"], dtype=np.float64)
                    if tactile_runtime["centroid_axes"] == "local_xy"
                    else None
                )
                t_frame_k = apply_tactile_dr(
                    raw_slot_norm,
                    dr_params=tactile_dr_k,
                    config=tactile_cfg,
                    raw_centroid_uv=raw_uv,
                    elapsed_s=float(step_k) * dt,
                    latency_buffer=tactile_buf_k,
                    rng=obs_rng,
                )

            obs_vec = hist.build(
                q12_obs,
                qd12_obs,
                q_cmd20[:12],
                prev_act13,
                phi,
                freq_hz,
                tactile_frame=t_frame_k,
                push_history=(True if push_hist_t0 else (step_k > 0)),
            )
            act13 = actor(obs_vec).astype(np.float64)
            q_des20, res12, phi, freq_hz = compute_residual_target_20(
                act13,
                knots12=knots12,
                q_start20=q_start20,
                q_rl_curled8=q_rl_curled8,
                lower12=lower12,
                upper12=upper12,
                res12_state=res12,
                phi=phi,
                step_idx=step_k,
                dt=dt,
                blend_steps=BLEND_STEPS,
                base_freq_hz=base_freq_hz,
                freq_span_hz=freq_span_hz,
                min_freq_hz=min_freq_hz,
                max_freq_hz=max_freq_hz,
            )
            q_cmd20 = clamp_rad_for_sdk2(q_des20, urdf_lo20=urdf_lo20, urdf_hi20=urdf_hi20)
            act_queue_k.append(q_cmd20.copy())
            q_apply20 = act_queue_k.popleft()
            raw = _safe_step(q_apply20, active_k=k, arm_xyz=None, phase="SCREWING")
            prev_act13 = act13.copy()

            f_list.append(float(raw["max_single_finger_force_n"]))
            sub_f_list.append(float(raw["substep_peak_max_finger_n"]))
            max_board = max(max_board, float(raw["substep_peak_board_force_n"]))
            max_nbr = max(max_nbr, float(raw["substep_peak_neighbor_force_n"]))
            max_pitch_err = max(max_pitch_err, abs(float(raw["pitch_residual_m"])))
            max_arm_drift = max(max_arm_drift, float(np.linalg.norm(raw["arm_xyz_m"] - arm_pos_start)))
            max_wrist_yaw = max(max_wrist_yaw, abs(float(raw["wrist_yaw_deg"])))
            pad_contacts += int(raw["pad_contacts"])
            total_contacts += int(raw["hand_knob_contacts"])
            tau_sum += np.maximum(0.0, raw["finger_torque_cw_nm"])
            warned = warned or bool(raw["mujoco_warning"])

            if float(raw["net_turns"]) >= float(goal_turns):
                break

        k_steps = len(f_list)
        k_dur = k_steps * dt
        net_turns = float(raw["net_turns"])
        completed = bool(net_turns >= float(goal_turns) and not warned)
        completed_flags[k] = completed
        fa = np.asarray(f_list, dtype=np.float64)
        sfa = np.asarray(sub_f_list, dtype=np.float64)
        ts_tot = float(np.sum(tau_sum))
        shares = (tau_sum / ts_tot).tolist() if ts_tot > 1e-6 else [0.0, 0.0, 0.0]

        k_rec = {
            "knob_idx": int(k),
            "knob_name": str(spec["name"]),
            "cell": list(spec.get("cell", [0, 0])),
            "xy_m": [float(spec["xy"][0]), float(spec["xy"][1])],
            "init_yaw_deg": float(init_yaws_deg[k]),
            "net_turns": round(net_turns, 4),
            "advance_mm": round(float(raw["advance_m"]) * 1000.0, 3),
            "duration_s": round(k_dur, 3),
            "rpm": round(net_turns / max(k_dur, 1e-6) * 60.0, 2),
            "pct_le_4N": round(float(np.mean(fa <= 4.0) * 100.0), 2),
            "sub_pct_le_4N": round(float(np.mean(sfa <= 4.0) * 100.0), 2),
            "p50_f_n": round(float(np.percentile(fa, 50)), 3),
            "p90_f_n": round(float(np.percentile(fa, 90)), 3),
            "max_f_n": round(float(np.max(fa)), 3),
            "max_sub_f_n": round(float(np.max(sfa)), 3),
            "max_board_n": round(max_board, 4),
            "max_neighbor_n": round(max_nbr, 4),
            "max_pitch_error_m": round(max_pitch_err, 6),
            "pad_fraction": round(pad_contacts / max(total_contacts, 1), 4),
            "tau_shares": [round(float(v), 3) for v in shares],
            "min_tau_share": round(float(min(shares)), 3),
            "max_arm_drift_mm": round(max_arm_drift * 1000.0, 4),
            "max_wrist_yaw_deg": round(max_wrist_yaw, 6),
            "sdk2_violations": int(sdk2_violations_total - sdk2_k0),
            "mujoco_warning": bool(warned),
            "completed": bool(completed),
        }
        knob_audits.append(k_rec)
        print(
            f"  [Knob {k+1:02d}/{n_knobs} cell={k_rec['cell']}] "
            f"turns={k_rec['net_turns']:6.3f} | {k_rec['rpm']:5.1f} RPM | "
            f"<=4N={k_rec['pct_le_4N']:5.1f}% (P90 {k_rec['p90_f_n']:4.2f}N) | "
            f"board={k_rec['max_board_n']:.2f}N | nbr={k_rec['max_neighbor_n']:.2f}N | "
            f"drift={k_rec['max_arm_drift_mm']:.3f}mm | pass={completed}",
            flush=True,
        )

        # --- PHASE 2: SAFE_RELEASE + BOUNDED QUINTIC ARM HOP TO NEXT KNOB ---
        if k + 1 < n_knobs:
            t_max_brd = 0.0
            t_max_nbr = 0.0
            t_max_next_knob = 0.0
            t_max_any_knob = 0.0
            q_from = raw["hand_target"].copy()
            for rstep in range(release_steps):
                a = 0.5 - 0.5 * math.cos(math.pi * (rstep + 1) / float(release_steps))
                raw = _safe_step((1.0 - a) * q_from + a * q_start20, active_k=k, arm_xyz=None, phase="SAFE_RELEASE")
                t_max_brd = max(t_max_brd, float(raw["substep_peak_board_force_n"]))
                t_max_nbr = max(t_max_nbr, float(raw["substep_peak_neighbor_force_n"]))
            for _ in range(settle_steps):
                raw = _safe_step(q_start20, active_k=k, arm_xyz=None, phase="SAFE_RELEASE")
                t_max_brd = max(t_max_brd, float(raw["substep_peak_board_force_n"]))
                t_max_nbr = max(t_max_nbr, float(raw["substep_peak_neighbor_force_n"]))

            # P1-2: Gate hand-verified-open tolerance (0.08 rad) BEFORE arm transit starts!
            open_err = float(np.max(np.abs(raw["hand_q"] - q_start20)))
            max_open_err_rad = 0.08
            if open_err > max_open_err_rad:
                raise RuntimeError(
                    f"SAFE_RELEASE interlock failed before hop {k}->{k+1}: open_err={open_err:.4f} rad > {max_open_err_rad} rad"
                )
            next_spec = knobs[k + 1]
            cell_next = next_spec.get("cell", [0, 0])
            wp_next = ScrewBoardWaypoint(
                screw_index=k + 1,
                col=int(cell_next[0]),
                row=int(cell_next[1]),
                xy_m=(
                    float(next_spec["xy"][0]) + float(per_knob_xy_err_m[k + 1, 0]),
                    float(next_spec["xy"][1]) + float(per_knob_xy_err_m[k + 1, 1]),
                ),
                engage_z_m=0.0,
                clearance_z_m=float(clearance_z_m),
                max_xy_speed_m_s=float(max_xy_speed_m_s),
                max_z_speed_m_s=float(max_z_speed_m_s),
            )
            p_start = raw["arm_xyz_m"].copy()
            traj = plan_bounded_quintic_transit(p_start, wp_next, dt=dt, min_segment_s=0.22)
            full_pts = np.vstack([p_start[None, :], traj])
            vel = np.diff(full_pts, axis=0) / dt
            peak_xy_v = float(np.max(np.linalg.norm(vel[:, :2], axis=1)))
            peak_z_v = float(np.max(np.abs(vel[:, 2])))
            # P1-2: Gate bounded Cartesian arm speed caps BEFORE executing arm transit!
            if peak_xy_v > max_xy_speed_m_s * 1.05 or peak_z_v > max_z_speed_m_s * 1.05:
                raise RuntimeError(
                    f"ARM_TRANSIT speed cap violation before hop {k}->{k+1}: "
                    f"peak_xy={peak_xy_v:.4f} (cap {max_xy_speed_m_s}), peak_z={peak_z_v:.4f} (cap {max_z_speed_m_s})"
                )

            # P1-2: Audit BOTH active_k=k+1 (`substep_peak_max_finger_n` + `hand_knob_contacts`) AND all other 19 knobs (`substep_peak_neighbor_force_n`)!
            for p_arm in traj:
                raw = _safe_step(q_start20, active_k=k + 1, arm_xyz=p_arm, phase="ARM_TRANSIT")
                next_k_f = float(raw["substep_peak_max_finger_n"])
                nbr_f = float(raw["substep_peak_neighbor_force_n"])
                t_max_brd = max(t_max_brd, float(raw["substep_peak_board_force_n"]))
                t_max_nbr = max(t_max_nbr, nbr_f)
                t_max_next_knob = max(t_max_next_knob, next_k_f)
                t_max_any_knob = max(t_max_any_knob, next_k_f, nbr_f)
            for _ in range(settle_steps):
                raw = _safe_step(q_start20, active_k=k + 1, arm_xyz=traj[-1], phase="ARM_TRANSIT")
                next_k_f = float(raw["substep_peak_max_finger_n"])
                nbr_f = float(raw["substep_peak_neighbor_force_n"])
                t_max_brd = max(t_max_brd, float(raw["substep_peak_board_force_n"]))
                t_max_nbr = max(t_max_nbr, nbr_f)
                t_max_next_knob = max(t_max_next_knob, next_k_f)
                t_max_any_knob = max(t_max_any_knob, next_k_f, nbr_f)

            transit_audits.append({
                "from_knob": int(k),
                "to_knob": int(k + 1),
                "from_cell": list(spec.get("cell", [0, 0])),
                "to_cell": list(cell_next),
                "hand_open_err_before_hop_rad": round(open_err, 4),
                "transit_steps": int(len(traj)),
                "transit_duration_s": round(len(traj) * dt, 3),
                "peak_xy_speed_m_s": round(peak_xy_v, 4),
                "peak_z_speed_m_s": round(peak_z_v, 4),
                "max_board_n": round(t_max_brd, 4),
                "max_neighbor_n": round(t_max_nbr, 4),
                "max_next_knob_n": round(t_max_next_knob, 4),
                "max_any_knob_n": round(t_max_any_knob, 4),
            })

    # Final safe release after last knob so ending looks crisp & open
    q_from = raw["hand_target"].copy()
    for rstep in range(release_steps):
        a = 0.5 - 0.5 * math.cos(math.pi * (rstep + 1) / float(release_steps))
        raw = _safe_step((1.0 - a) * q_from + a * q_start20, active_k=n_knobs - 1, arm_xyz=None, phase="COMPLETE")
    _record_trace(raw, "COMPLETE", n_knobs - 1, force_keep=True)

    final_qpos_live = env.data.qpos.copy()
    final_turns_live = np.asarray(raw["all_knob_turns"], dtype=np.float64).copy()
    rollout_wall_s = time.perf_counter() - t_wall0

    # --- PHASE 3: BIT-EXACT OPEN-LOOP REPLAY VERIFICATION ---
    replay_audit: dict[str, Any] = {"verified": False}
    if verify_replay:
        print(f"Verifying bit-exact open-loop replay across all {len(cmd_hand)} commands...", flush=True)
        t_rep0 = time.perf_counter()
        env_rep = A32MultiScrewV12Env(demo_meta)
        dr_rng_rep = np.random.default_rng(int(dr_seed)) if dr_lv > 0.0 else None
        env_rep.reset(
            init_q_override=q_start20,
            init_yaws_rad=init_yaws_rad,
            init_arm_xyz=init_arm_xyz,
            active_knob_idx=0,
            dr_rng=dr_rng_rep,
            dr_level=dr_lv,
        )
        raw_rep = None
        for q_h, a_xyz, k_i in zip(cmd_hand, cmd_arm, cmd_kidx, strict=True):
            raw_rep = env_rep.step(
                q_h,
                active_knob_idx=k_i,
                arm_target_xyz=a_xyz,
                arm_max_speed_m_s=max(max_xy_speed_m_s, max_z_speed_m_s),
            )
        assert raw_rep is not None
        max_qpos_err = float(np.max(np.abs(env_rep.data.qpos - final_qpos_live)))
        max_turns_err = float(np.max(np.abs(np.asarray(raw_rep["all_knob_turns"], dtype=np.float64) - final_turns_live)))
        replay_pass = bool(max_qpos_err == 0.0 and max_turns_err == 0.0)
        replay_audit = {
            "verified": True,
            "total_steps": len(cmd_hand),
            "max_qpos_err": max_qpos_err,
            "max_turns_err": max_turns_err,
            "elapsed_s": round(time.perf_counter() - t_rep0, 2),
            "pass": replay_pass,
        }
        print(f"  Replay result: max_qpos_err={max_qpos_err}, max_turns_err={max_turns_err}, pass={replay_pass}", flush=True)

    # Save compact trace for CPU/OSMesa rendering
    trace_npz_path = out_dir / "demo_all20_v12_trace.npz"
    trace_meta_path = out_dir / "demo_all20_v12_trace_meta.json"
    np.savez_compressed(trace_npz_path, qpos=np.stack(trace_qpos, axis=0).astype(np.float64))

    n_completed = sum(1 for a in knob_audits if a["completed"])
    total_turns = float(sum(a["net_turns"] for a in knob_audits))
    mean_rpm = float(np.mean([a["rpm"] for a in knob_audits]))
    min_rpm = float(np.min([a["rpm"] for a in knob_audits]))
    max_rpm = float(np.max([a["rpm"] for a in knob_audits]))
    mean_pct_le4 = float(np.mean([a["pct_le_4N"] for a in knob_audits]))
    min_pct_le4 = float(np.min([a["pct_le_4N"] for a in knob_audits]))
    mean_sub_pct_le4 = float(np.mean([a["sub_pct_le_4N"] for a in knob_audits]))
    mean_p90 = float(np.mean([a["p90_f_n"] for a in knob_audits]))
    max_board_all = max(
        [a["max_board_n"] for a in knob_audits] + [t["max_board_n"] for t in transit_audits] + [0.0]
    )
    max_nbr_screw = max([a["max_neighbor_n"] for a in knob_audits] + [0.0])
    max_nbr_transit = max([t["max_neighbor_n"] for t in transit_audits] + [0.0])
    max_transit_next_knob = max([t["max_next_knob_n"] for t in transit_audits] + [0.0])
    max_transit_any_knob = max([t["max_any_knob_n"] for t in transit_audits] + [0.0])
    max_nbr_all = max(max_nbr_screw, max_transit_any_knob)
    max_arm_drift_mm = max([a["max_arm_drift_mm"] for a in knob_audits] + [0.0])
    max_wrist_yaw_deg = max([a["max_wrist_yaw_deg"] for a in knob_audits] + [0.0])

    report: dict[str, Any] = {
        "hand_model": A3_HAND_MODEL_V12,
        "hand_side": resolved_side,
        "obs_modality": obs_modality,
        "dr_level": round(dr_lv, 4),
        "dr_seed": int(dr_seed),
        "init_ncon": int(init_ncon),
        "env_dr_info": dict(env.dr_info),
        "per_knob_xy_err_mm": np.round(per_knob_xy_err_m * 1000.0, 3).tolist(),
        "tactile_runtime_contract": tactile_runtime,
        "sdk_version": A3_SDK_VERSION,
        "screw_direction": "cw_tighten",
        "fixed_wrist_during_tightening": True,
        "demo_meta": str(demo_meta_path),
        "source_bundle": str(bundle_path),
        "adapted_bundle": str(adapted_dir),
        "zero_priv_leakage_diff": float(exp["zero_priv_leakage_diff"]),
        "numpy_vs_pytorch_max_err": float(exp["numpy_vs_pytorch_max_err"]),
        "n_knobs": int(n_knobs),
        "n_completed": int(n_completed),
        "all_knobs_completed": bool(n_completed == n_knobs),
        "goal_turns_per_knob": float(goal_turns),
        "total_demo_time_s": round(float(raw["time_s"]), 2),
        "total_net_turns": round(total_turns, 3),
        "mean_turns_per_knob": round(total_turns / max(n_knobs, 1), 4),
        "min_turns_per_knob": round(min(a["net_turns"] for a in knob_audits), 4),
        "mean_screwing_rpm": round(mean_rpm, 2),
        "min_screwing_rpm": round(min_rpm, 2),
        "max_screwing_rpm": round(max_rpm, 2),
        "mean_pct_le_4N": round(mean_pct_le4, 2),
        "min_pct_le_4N": round(min_pct_le4, 2),
        "mean_sub_pct_le_4N": round(mean_sub_pct_le4, 2),
        "mean_p90_f_n": round(mean_p90, 3),
        "max_board_force_across_all_n": round(max_board_all, 4),
        "max_neighbor_force_screwing_n": round(max_nbr_screw, 4),
        "max_neighbor_force_transit_n": round(max_nbr_transit, 4),
        "max_transit_next_knob_force_n": round(max_transit_next_knob, 4),
        "max_transit_any_knob_force_n": round(max_transit_any_knob, 4),
        "max_neighbor_force_across_all_n": round(max_nbr_all, 4),
        "max_arm_drift_during_screwing_mm": round(max_arm_drift_mm, 4),
        "max_wrist_yaw_deg": round(max_wrist_yaw_deg, 6),
        "sdk2_violations_total": int(sdk2_violations_total),
        "rollout_wall_s": round(rollout_wall_s, 2),
        "replay_audit": replay_audit,
        "knob_audits": knob_audits,
        "transit_audits": transit_audits,
    }

    trace_meta_path.write_text(json.dumps({
        "scene_xml": demo_meta["scene_xml"],
        "hand_side": resolved_side,
        "hand_model": A3_HAND_MODEL_V12,
        "n_knobs": n_knobs,
        "goal_turns": float(goal_turns),
        "fps": round(1.0 / (dt * trace_stride), 3),
        "knobs": knobs,
        "summary": {k: v for k, v in report.items() if k not in ("knob_audits", "transit_audits")},
        "frames": trace_tel,
    }) + "\n")

    report_path = out_dir / "demo_all20_v12_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved report -> {report_path}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run 20-knob sequential A3.2_v1.2 demo reusing a certified single-screw policy (0-GPU CPU).")
    p.add_argument("--hand-side", choices=VALID_HAND_SIDES, default="left")
    p.add_argument("--demo-meta", type=Path, default=None)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--obs-modality", choices=VALID_MODALITIES, default=MODALITY_NO_TACTILE)
    p.add_argument("--dr-level", type=float, default=0.0, help="Sim-to-Real DR intensity (0.0 nominal .. 1.0 full DR)")
    p.add_argument("--dr-seed", type=int, default=2026, help="Deterministic RNG seed for DR sampling")
    p.add_argument(
        "--allow-tactile-scale-adaptation",
        action="store_true",
        help="Explicitly adapt single-screw 6.0 N / local_xy tactile bundle on multi-screw board",
    )
    p.add_argument(
        "--tactile-force-scale-n",
        type=float,
        default=None,
        help="Optional expected tactile force full-scale (N); fails closed on mismatch with bundle",
    )
    p.add_argument("--goal-turns", type=float, default=9.0)
    p.add_argument("--max-knob-seconds", type=float, default=22.0)
    p.add_argument("--clearance-z", type=float, default=0.045)
    p.add_argument("--max-xy-speed", type=float, default=0.25)
    p.add_argument("--max-z-speed", type=float, default=0.10)
    p.add_argument("--release-seconds", type=float, default=0.34)
    p.add_argument("--trace-stride", type=int, default=2)
    p.add_argument("--skip-replay", action="store_true")
    args = p.parse_args()

    demo_meta = args.demo_meta or (
        DEFAULT_DATA_ROOT / "platform-migration" / "a32-multi-knob-v12" / f"scene_{args.hand_side}" / "demo_all20_meta.json"
    )
    rep = run_all20_v12_demo(
        demo_meta,
        args.bundle,
        args.out_dir,
        hand_side=args.hand_side,
        obs_modality=args.obs_modality,
        dr_level=args.dr_level,
        dr_seed=args.dr_seed,
        allow_tactile_scale_adaptation=args.allow_tactile_scale_adaptation,
        tactile_force_scale_n=args.tactile_force_scale_n,
        goal_turns=args.goal_turns,
        max_knob_seconds=args.max_knob_seconds,
        clearance_z_m=args.clearance_z,
        max_xy_speed_m_s=args.max_xy_speed,
        max_z_speed_m_s=args.max_z_speed,
        release_seconds=args.release_seconds,
        trace_stride=args.trace_stride,
        verify_replay=not args.skip_replay,
    )
    compact = {k: v for k, v in rep.items() if k not in ("knob_audits", "transit_audits")}
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
