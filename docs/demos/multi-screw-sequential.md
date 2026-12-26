# Sequential Multi-Screw Board Assembly — Real-Robot-Ready `A3.2_v1.2` + `SDK 2.0.0` (2×2 Matrix)

Canonical package: [`a32_multi_knob/`](../../a32_multi_knob/) (promoted over legacy single-knob [`a32_knob_board/`](../../a32_knob_board/), whose single-knob sim-to-real successor is [`a32_knob_sim2real/`](../../a32_knob_sim2real/)).

---

## 1. Legacy Audit & Sim-to-Real Gap Table (`a32_multi_knob/` & `a32_knob_board/`)

Before upgrading, both legacy packages (`a32_multi_knob/` and `a32_knob_board/`) were audited against the mandatory real-robot standard (`AGIMani/hand-models` **`A3.2_v1.2`**, **`AGIMani/a3.2_cpp_sdk_v2` `SDK 2.0.0` (`v2.0.0-docs-r3`)**, shared [`a32_knob_sim2real/tactile_proxy.py`](../../a32_knob_sim2real/tactile_proxy.py), **2×2 matrix** `left/right × no_tactile/with_tactile`, `≤ 4.0 N` force compliance, zero privilege leakage):

| Dimension | Legacy `a32_multi_knob/` (v0.3.0) | Legacy `a32_knob_board/` (v0.3.0) | Upgraded `a32_multi_knob/` v1.2 (`*_v12.py`) |
| :--- | :--- | :--- | :--- |
| **Hand Asset & URDF** | Legacy `tsensei_v3_2_20d_1204` (`left` only), coupled to removed `robot_sim.scenes.screwdriver` | Legacy `tsensei_v3_2_20d_1204` (`left` only), coupled to removed `robot_sim.scenes.screwdriver` | **Official `A3.2_v1.2`** (`palm_link` origin, 24 convex hulls/hand, **`left` AND `right`**), zero `robot_sim` dep via [`hand_v12.py`](../../a32_knob_sim2real/hand_v12.py); **legacy `1204` strictly rejected** |
| **Control SDK & Limits** | Raw radians (`URDF` limits only; violates SDK 2.0.0 `ThumbRoll 119.75°` & `ThumbFlex 99.69°` whole-frame caps) | Raw radians (`URDF` limits only) | **Strict `SDK 2.0.0`** via [`sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py): `rad_to_sdk2_deg(strict=True)`, dual-hand chirality guard, mandatory right-hand linkage acknowledgement in live mode |
| **Observation Space (Actor)** | `104D` **privileged sim oracle**: `screw_theta`, `screw_z`, `screw_omega`, `pad_rel_knob`, exact 3D `finger_force_world`, `board_force_n`, `neighbor_force_n`, `tau_ema` | `96D` **privileged sim oracle**: `screw_theta`, `screw_z`, `pad_rel_knob`, exact 3D `finger_force_world`, `board_force_n` | **Asymmetric PPO (`0.0` privilege leakage, bit-exact sim-vs-deploy obs parity)**:<br>• `no_tactile`: **`197D`** pure proprioception (Critic `245D`)<br>• `with_tactile`: **`233D`** proprio + canonical 36D `kFunTouchData (0x04)` via [`tactile_proxy.py`](../../a32_knob_sim2real/tactile_proxy.py) (Critic `281D`) |
| **Wrist / Arm Coupling** | Privileged `wrist_z` auto-follow tracking sim `screw_z` (`0.70 × screw_z`) during tightening + unguarded `wrist_xyz` | Privileged `wrist_z` auto-follow tracking sim `screw_z` during tightening | **Clean hardware split**:<br>(a) **Bounded arm-flange indexing interface** (verified-open interlock, speed-capped quintic lift-glide-lower, mandatory `arm` + `hardware_confirm_hook` in live mode, zero teleport)<br>(b) **`nu == 20` 100% fixed wrist** during tightening (`0` wrist actuators!) |
| **Screw-Completion Trigger** | Sim oracle `all_knob_turns[k] >= goal_turns` (impossible on real hardware) | Sim oracle `net_turns >= goal_turns` | **Pure-proprioception stall/bottom-out detector** ([`ProprioceptiveStallDetector`](../../a32_multi_knob/gait_math_v12.py) + integrated 3-finger synchronous CW torque probe `<= 4.0 N`; optional `with_tactile` corroboration; **zero `screw_z` oracle**) |
| **Contact Force Compliance** | High-speed `kp=6.0`, `effort=0.6 Nm`, `slew=8.5 rad/s`; force barrier only above `14.0 N` | High-speed `kp=6.0`, `effort=0.6 Nm`, `slew=6.5 rad/s`; force barrier only above `10.0 N` | Compliant defaults (`kp=3.5`, `kd=0.14`, `effort=0.34 Nm`, `slew=5.0 rad/s`), **NaN-proof `<= 4.0 N` smooth force barrier** (50 Hz + 500 Hz substep peak), hard abort `> 12.0 N` |
| **Domain Randomization** | Initial knob yaw + `±0.008 rad` init `q` only (no offset, friction, geometry, PD, or latency DR) | Initial knob yaw + `±0.010 rad` init `q` only | Full Sim-to-Real DR: **`±5.0 mm` XY**, `±2.5 mm` screw Z, `±2.0 mm` board Z, `±15%` pitch, `±8%` radius + `±10%` height (scaling `mesh_vert` + `geom_rbound` + `geom_aabb`), friction, thread torque `0.5–15 mNm`, **PD `±25%`**, action/obs latency, encoder noise/bias, and canonical tactile DR |
| **Reward Anti-Hacking** | Non-monotonic `dturn` reward | Non-monotonic `dturn` reward | **Monotonic NaN-proof high-water-mark (HWM)** progress + CW torque/pad gating + `100%` failure revocation (`oscillation <= 0`, `hover < complete`) |
| **Worker IPC, Promotion & Compute** | `stderr=DEVNULL` / `PIPE`, no standalone deployment SDK, `--gres=gpu:1` | `stderr=DEVNULL`, no standalone deployment SDK, `--gres=gpu:1` | Leak-free per-worker file-backed `stderr.log`, immutable `code_snapshot/`, isolated candidate bundles + gated non-regression 2×2 promotion, standalone [`deploy_real_multi_screw.py`](../../a32_multi_knob/deploy_real_multi_screw.py), and **CPU-only `--gres=none` / `--device cpu`** Slurm scripts |

**Promotion decision**: `a32_multi_knob/` is promoted as the canonical sequential multi-screw package (upgraded via zero-`robot_sim` `*_v12.py` modules + `train_multi_screw_ppo.py` + `deploy_real_multi_screw.py`). `a32_knob_board/` is preserved untouched for historical v0.3.0 reproducibility.

---

## 2. Hardware Architecture & Contracts

### 2.1 Clean Separation: Arm-Wrist Indexing vs. Fixed-Wrist Tightening (`nu == 20`)
1. **Bounded Arm-Wrist Indexing Interface (`ArmHandoffInterface` / `DryRunSimulatedArm`)**:
   - Explicitly owns multi-screw board indexing across the 4×5 grid (`dx = 56 mm`, `dy = 62 mm`, 20 screws; supports `1..20` screws cleanly without silent truncation).
   - **Mandatory interlocks in live mode (`dry_run=False`)**:
     - Strictly refuses `arm=None`, refuses `DryRunSimulatedArm`, refuses `hardware_confirm_hook=None`, and requires explicit `acknowledge_right_hand_linkage=True` on right-hand hardware.
     - Hand MUST complete the cosine `SAFE_RELEASE` ramp (with jam timeout E-stop) and verify all 20 joints are within `0.08 rad` of wide collision-free `q_start20` (`>= 6.5 mm` radial clearance).
     - Minimum-jerk 3-segment quintic transit: vertical lift `+45 mm` above proud knobs → XY glide (`<= 0.25 m/s`) → vertical engage descent (`<= 0.10 m/s`), strictly zero wrist yaw, zero hidden teleporting.
     - Any arm `SafetyAbortError` or non-finite SDK 2.0.0 encoder frame immediately latches `ESTOP_ABORT` (preserving root-cause `estop_reason`) until explicit `reset()`.
2. **Fixed-Wrist Screw-Tightening Skill (`nu == 20`)**:
   - During `SCREWING` / `TORQUE_PROBE`, wrist/arm actuators are strictly absent (`nu == 20` in `train_neighborhood_v12`) or rigidly locked.
   - Left and right hands are trained **separately** for CW tightening (mirroring a left-hand CW policy yields right-hand CCW unscrewing; blocked by `sdk_v2.py`'s chirality guard).
   - Pure-proprioception bottom-out / torque-stall detection (`ProprioceptiveStallDetector` + integrated `TORQUE_PROBE` state running `compute_sync_cw_torque_probe_20` `<= 4.0 N`) switches cleanly to `SAFE_RELEASE -> ARM_INDEX_NEXT` with **zero `screw_z` oracle**.

### 2.2 Unified 2×2 Matrix & Canonical `kFunTouchData (0x04)` Tactile Proxy
- **`no_tactile`** (`left` & `right`): `197D` Actor (`53D` current proprioception + `4 × 36D` history) | `245D` Critic (`197D + 48D` privileged).
- **`with_tactile`** (`left` & `right`): `233D` Actor (`197D` proprioception + canonical `36D` SDK `2.0.0` tactile frame `[touch_valid_mask(6), force_norm(6), contact_flag(6), centroid_u(6), centroid_v(6), force_delta(6)]`) | `281D` Critic (`233D + 48D` privileged).
- Directly reuses shared [`a32_knob_sim2real/tactile_proxy.py`](../../a32_knob_sim2real/tactile_proxy.py) (`TACTILE_SCHEMA_VERSION = 1`, `kFunTouchData 0x04 / touch() / zeroTouch()`, `TouchSlot` modes `0=Adc, 1=Force, 2=Combined`, `tactile_contract_check`, strictly separate from `setTouchIqFeed` CAN `0x212`).

---

## 3. CPU Physics, 2×2 Smoke & SDK 2.0.0 Dry-Run Verification Results

All verification was executed strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0` GPUs):

### 3.1 `A3.2_v1.2` Left & Right Fixed-Wrist Scene & Gait Verification (`verify_scene_v12.py`)

| Check | `A3.2_v1.2` Left | `A3.2_v1.2` Right | Status |
| :--- | :---: | :---: | :---: |
| Actuators (`nu`) / Collision hulls | `20` (fixed wrist) / `24` | `20` (fixed wrist) / `24` | PASS |
| 200-pose random legal SDK 2.0.0 knuckle sweep | `0 / 200` hits | `0 / 200` hits | PASS |
| 2.0 s gravity negative control (`q_start`) | `0` contacts, `0.0` drift, `0.0 N` board/nbr | `0` contacts, `0.0` drift, `0.0 N` board/nbr | PASS |
| DR extremes (`+5 mm` XY, `1.08×` rad+AABB, `1.15×` pitch, `+2 mm` board, `0.75×` PD) | `0` init contacts, all finite | `0` init contacts, all finite | PASS |
| Open-loop CW tripod gait (5 s / 10 s) | `+1.427` / `+2.923` turns (`17.54 RPM`), `98.4% <= 4 N`, `0.0 N` board/nbr | `+1.765` / `+3.684` turns (`22.10 RPM`), `93.6% <= 4 N`, `0.0 N` board/nbr | PASS |
| Live MuJoCo stall trigger (no `screw_z` oracle!) | `free 3 mNm`: `False` (`0.0163 rad`)<br>`jam 500 mNm`: **`True`** (`0.0294 rad`, `3.871 N`) | `free 3 mNm`: `False` (`0.0150 rad`)<br>`jam 500 mNm`: **`True`** (`0.0270 rad`, `3.832 N`) | PASS |

### 3.2 CPU `run_smoke()` (`--device cpu`, 0 GPUs) & `deploy_real_multi_screw.py --dry-run`

- **Sim-vs-Deploy Observation Parity**: `max_abs_diff == 0.0` (bit-exact across ticks `t = 0..5` on BOTH `no_tactile` 197D and `with_tactile` 233D!).
- **Bundle & Export Gates**: `zero_priv_leakage_diff == 0.0`, `reload_action_diff == 0.0`, `numpy_vs_pytorch_max_err < 1e-6`, `export_manifest.json` mandatory at load time, race-free `flock` 2×2 manifest updates, and gated non-regression promotion.

---

## 4. Mandatory Proven Recipe: Reuse Certified Single-Screw `v1.2` Policy (Do NOT Retrain From Scratch!)

> **CRITICAL GUARDRAIL FOR FUTURE MIGRATIONS**:
> **NEVER retrain sequential multi-screw screwing policies from scratch.**
> The single-screw (`a32_knob_sim2real`) and multi-screw (`a32_multi_knob`) `A3.2_v1.2` stacks share the exact `197D` pure-proprioception observation (`no_tactile`), `13D` residual action, `A3.2_v1.2` kinematics, `SDK 2.0.0` limits, knob geometry (`25 mm` 6-lobe, `1.0 mm` pitch), and compliant PD physics (`kp=3.5, kd=0.14, effort=0.34 Nm, slew=5.0 rad/s`).
> Retraining `a32_multi_knob` from scratch wastes hours and is vulnerable to contact-avoidance collapse; instead, **always reuse the already-certified fixed-wrist single-screw `v1.2` policy** paired with:
> 1. **Bit-exact bundle adaptation** (`adapt_single_screw_bundle` in [`deploy_real_multi_screw.py`](../../a32_multi_knob/deploy_real_multi_screw.py)): copies `actor_policy_weights.npz` untouched (`0.0` privilege leakage, `< 1e-6` NumPy/PyTorch parity), preserves `a32_knob_sim2real` cadence bounds (`freq_span_hz=1.60`, `max_freq_hz=3.40`, `push_history_on_tick0=False`), and tucks passive ring/little joints (`q[12:20]`) for 4×5 neighbor clearance.
> 2. **Locked wrist during screwing** (`arm_target_xyz=None`, `0.0°` wrist yaw).
> 3. **Bounded quintic Cartesian arm-flange hops** (`plan_bounded_quintic_transit`: cosine `SAFE_RELEASE` -> lift `+45 mm` -> XY glide `<= 0.25 m/s` -> lower `<= 0.10 m/s`) across all 20 screws (`ALL_20_SCREW_CELLS`).

### 4.1 Verified Zero-Shot 20/20 Sequential Results (`run_all20_v12.py`, 0 GPUs, Pure CPU)

| Metric | `A3.2_v1.2` Left (`ppo-polish-left-v12`) | `A3.2_v1.2` Right (`ppo-polish-right-v12`) |
| :--- | :---: | :---: |
| Knobs completed (`>= 9.0` turns/knob) | **20 / 20** (`180.274` total turns) | **20 / 20** (`180.224` total turns) |
| Mean / Min screwing RPM | **53.02 RPM** (`50.56–57.90`) | **45.74 RPM** (`45.32–46.34`) |
| `<= 4.0 N` force compliance (mean / min / P90) | **97.11%** / 95.89% / `2.032 N` | **96.42%** / 95.24% / `2.755 N` |
| Max board collision force (all 20 knobs + 19 hops) | **0.000 N** | **0.000 N** |
| Max neighbor collision force (screwing + hops) | **0.000 N** | **0.000 N** |
| `SDK 2.0.0` rotary limit violations | **0** (`12,795` audited 50 Hz ticks / `6,399` rendered 25 fps trace frames) | **0** (`14,404` audited 50 Hz ticks / `7,204` rendered 25 fps trace frames) |
| Zero privilege leakage / NumPy parity error | `0.0` / `1.19e-7` | `0.0` / `3.58e-7` |
| Bit-exact open-loop replay (`max_qpos_err` / `max_turns_err`) | **PASS** (`0.0` / `0.0`, `12,795` steps) | **PASS** (`0.0` / `0.0`, `14,404` steps) |

### 4.2 Exact 0-GPU Reproduction Commands

```bash
# 1. Build 20-knob (4x5) A3.2_v1.2 scene (left or right, 0 GPUs, ~5 s)
python3 -m a32_multi_knob.scene_multi_v12 --hand-side left --all20

# 2. Run unbroken 20/20 sequential rollout + bit-exact open-loop replay reusing certified single-screw v1.2 bundle
python3 -m a32_multi_knob.run_all20_v12 \
  --hand-side left \
  --bundle "${DATA_ROOT}/platform-migration/a32-knob-sim2real-v12/ppo-polish-left-v12/deploy_bundle" \
  --out-dir "${DATA_ROOT}/platform-migration/a32-multi-knob-v12/demo-all20-left-v12" \
  --goal-turns 9.0

# 3. Render 1.0x dual-view 1280x720@25fps H.264 (yuv420p) demo MP4 on CPU OSMesa
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 \
python3 -m a32_multi_knob.render_all20_v12_video \
  --trace-dir "${DATA_ROOT}/platform-migration/a32-multi-knob-v12/demo-all20-left-v12" \
  --out-mp4 "${DATA_ROOT}/platform-migration/latest-videos/00_a32_multi_knob_v12_left_all20_1x.mp4" \
  --workers 8
```

Standalone SDK `2.0.0` dry-run verification on any adapted 20-screw bundle:

```bash
python3 -m a32_multi_knob.deploy_real_multi_screw \
  --bundle "${DATA_ROOT}/platform-migration/a32-multi-knob-v12/demo-all20-left-v12/adapted_bundle" \
  --hand-side left \
  --obs-modality no_tactile \
  --dry-run \
  --n-screws 20
```

> **Right-Hand SDK 2.0.0 Hardware Note**: Per A3.2 developer documentation, SDK `2.0.0`'s built-in linear linkage table uses left-hand mechanism parameters; verify right-hand slot/linkage calibration against device delivery configuration and pass `acknowledge_right_hand_linkage=True` before energizing physical right-hand hardware.
