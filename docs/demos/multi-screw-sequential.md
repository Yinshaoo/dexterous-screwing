# Sequential Multi-Screw Board Assembly — Real-Robot-Ready `A3.2_v1.2` + `SDK 2.0.0` (2×2 Matrix)

Canonical package: [`a32_multi_knob/`](../../a32_multi_knob/) (promoted over legacy single-knob [`a32_knob_board/`](../../a32_knob_board/), whose single-knob sim-to-real successor is [`a32_knob_sim2real/`](../../a32_knob_sim2real/)).

---

## 1. Legacy Audit & Sim-to-Real Gap Table (`a32_multi_knob/` & `a32_knob_board/`)

Before upgrading, both legacy packages (`a32_multi_knob/` and `a32_knob_board/`) were audited against the mandatory real-robot standard (`AGIMani/hand-models` **`A3.2_v1.2`**, **`AGIMani/a3.2_cpp_sdk_v2` `SDK 2.0.0` (`v2.0.0-docs-r3`)**, **2×2 matrix** `left/right × no_tactile/with_tactile`, `≤ 4.0 N` force compliance, zero privilege leakage):

| Dimension | Legacy `a32_multi_knob/` (v0.3.0) | Legacy `a32_knob_board/` (v0.3.0) | Upgraded `a32_multi_knob/` v1.2 (`*_v12.py`) |
| :--- | :--- | :--- | :--- |
| **Hand Asset & URDF** | Legacy `tsensei_v3_2_20d_1204` (`left` only), coupled to removed `robot_sim.scenes.screwdriver` | Legacy `tsensei_v3_2_20d_1204` (`left` only), coupled to removed `robot_sim.scenes.screwdriver` | **Official `A3.2_v1.2`** (`palm_link` origin, 24 convex hulls/hand, **`left` AND `right`**), zero `robot_sim` dep via [`hand_v12.py`](../../a32_knob_sim2real/hand_v12.py); **legacy `1204` strictly rejected** |
| **Control SDK & Limits** | Raw radians (`URDF` limits only; violates SDK 2.0.0 `ThumbRoll 119.75°` & `ThumbFlex 99.69°` whole-frame caps) | Raw radians (`URDF` limits only) | **Strict `SDK 2.0.0`** via [`sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py): `rad_to_sdk2_deg(strict=True)`, dual-hand chirality guard, right-hand linear linkage note |
| **Observation Space (Actor)** | `104D` **privileged sim oracle**: `screw_theta`, `screw_z`, `screw_omega`, `pad_rel_knob`, exact 3D `finger_force_world`, `board_force_n`, `neighbor_force_n`, `tau_ema` | `96D` **privileged sim oracle**: `screw_theta`, `screw_z`, `pad_rel_knob`, exact 3D `finger_force_world`, `board_force_n` | **Asymmetric PPO (`0.0` privilege leakage)**:<br>• `no_tactile`: **`197D`** pure proprioception (Critic `245D`)<br>• `with_tactile`: **`233D`** proprio + 6-slot `kFunTouchData (0x04)` proxy (Critic `281D`) |
| **Wrist / Arm Coupling** | Privileged `wrist_z` auto-follow tracking sim `screw_z` (`0.70 × screw_z`) during tightening + unguarded `wrist_xyz` | Privileged `wrist_z` auto-follow tracking sim `screw_z` during tightening | **Clean hardware split**:<br>(a) **Bounded arm-flange indexing interface** (verified-open interlock, speed-capped quintic lift-glide-lower, `hardware_confirm_hook`, zero teleport)<br>(b) **`nu == 20` 100% fixed wrist** during tightening (`0` wrist actuators!) |
| **Screw-Completion Trigger** | Sim oracle `all_knob_turns[k] >= goal_turns` (impossible on real hardware) | Sim oracle `net_turns >= goal_turns` | **Pure-proprioception stall/bottom-out detector** ([`ProprioceptiveStallDetector`](../../a32_multi_knob/gait_math_v12.py) + 3-finger synchronous CW torque probe `<= 4.0 N`; optional `with_tactile` corroboration; **zero `screw_z` oracle**) |
| **Contact Force Compliance** | High-speed `kp=6.0`, `effort=0.6 Nm`, `slew=8.5 rad/s`; force barrier only above `14.0 N` | High-speed `kp=6.0`, `effort=0.6 Nm`, `slew=6.5 rad/s`; force barrier only above `10.0 N` | Compliant defaults (`kp=3.5`, `kd=0.14`, `effort=0.34 Nm`, `slew=5.0 rad/s`), **`<= 4.0 N` smooth force barrier** (50 Hz + 500 Hz substep peak), hard abort `> 12.0 N` |
| **Domain Randomization** | Initial knob yaw + `±0.008 rad` init `q` only (no offset, friction, geometry, PD, or latency DR) | Initial knob yaw + `±0.010 rad` init `q` only | Full Sim-to-Real DR: **`±5.0 mm` XY**, `±2.5 mm` screw Z, `±2.0 mm` board Z, `±15%` pitch, `±8%` radius, `±10%` head height, friction, thread torque `0.5–15 mNm`, **PD `±25%`**, action/obs latency, encoder noise/bias, and heavy tactile DR |
| **Reward Anti-Hacking** | Non-monotonic `dturn` reward | Non-monotonic `dturn` reward | **Monotonic high-water-mark (HWM)** progress + CW torque/pad gating + `100%` failure revocation (`oscillation <= 0`, `hover < complete`) |
| **Worker IPC & Export** | `stderr=DEVNULL` / `PIPE`, no standalone deployment SDK | `stderr=DEVNULL`, no standalone deployment SDK | Per-worker file-backed `stderr.log` (zero `PIPE` deadlock), immutable `code_snapshot/`, atomic 2×2 bundle export (`< 1e-6` NumPy/PyTorch parity), standalone [`deploy_real_multi_screw.py`](../../a32_multi_knob/deploy_real_multi_screw.py) |

**Promotion decision**: `a32_multi_knob/` is promoted as the canonical sequential multi-screw package (upgraded via zero-`robot_sim` `*_v12.py` modules + `train_multi_screw_ppo.py` + `deploy_real_multi_screw.py`). `a32_knob_board/` is preserved untouched for historical v0.3.0 reproducibility.

---

## 2. Hardware Architecture & Contracts

### 2.1 Clean Separation: Arm-Wrist Indexing vs. Fixed-Wrist Tightening (`nu == 20`)
1. **Bounded Arm-Wrist Indexing Interface (`ArmHandoffInterface` / `DryRunSimulatedArm`)**:
   - Explicitly owns multi-screw board indexing across the 4×5 grid (`dx = 56 mm`, `dy = 62 mm`, 20 screws; default 4-screw 2×2 center block or full 20-screw serpentine sequence).
   - **Mandatory interlocks before any arm motion**:
     - Hand MUST complete the cosine `SAFE_RELEASE` ramp and verify all 20 joints are within `0.08 rad` of wide collision-free `q_start20` (`>= 6.5 mm` radial clearance).
     - Explicit `hardware_confirm_hook(waypoint)` must approve moving to the next screw before commanding real arm hardware.
     - Minimum-jerk 3-segment quintic transit: vertical lift `+45 mm` above proud knobs → XY glide (`<= 0.25 m/s`) → vertical engage descent (`<= 0.10 m/s`), strictly zero wrist yaw, zero hidden teleporting.
     - Arm flange locks rigidly (`arm_locked == True`) before handing control to the hand policy.
2. **Fixed-Wrist Screw-Tightening Skill (`nu == 20`)**:
   - During `SCREWING`, wrist/arm actuators are strictly absent (`nu == 20` in `train_neighborhood_v12`) or rigidly locked.
   - Left and right hands are trained **separately** for CW tightening (mirroring a left-hand CW policy yields right-hand CCW unscrewing; blocked by `sdk_v2.py`'s chirality guard).
   - Pure-proprioception bottom-out / torque-stall detection (`ProprioceptiveStallDetector` + gentle `<= 4.0 N` 3-finger synchronous CW torque probe `compute_sync_cw_torque_probe_20`) switches cleanly to `SAFE_RELEASE -> ARM_INDEX_NEXT` with **zero `screw_z` oracle**.

### 2.2 Mandatory 2×2 Matrix & `kFunTouchData (0x04)` Tactile Proxy
- **`no_tactile`** (`left` & `right`): `197D` Actor (`53D` current proprioception + `4 × 36D` history) | `245D` Critic (`197D + 48D` privileged).
- **`with_tactile`** (`left` & `right`): `233D` Actor (`197D` proprioception + `12D` current `[touch_norm6, touch_valid6]` + `4 × 6D` tactile history) | `281D` Critic (`233D + 48D` privileged).
- Tactile contract ([`tactile_proxy_v2.py`](../../a32_multi_knob/tactile_proxy_v2.py)):
  - Strictly aligned to `SDK 2.0.0` **`kFunTouchData (0x04)` / `A3HandApi::touch()` / `A3HandApi::zeroTouch()`** across the 6 physical skin slots `(thumb, index, middle, ring, little, palm)`.
  - Strictly **NOT** motor-current `setTouchIqFeed` (CAN `0x212`).
  - Heavy Sim-to-Real DR: per-slot gain `[0.5, 2.0]×`, deadzone `[0.05, 0.35] N`, zero-baseline offset + thermal random-walk drift, saturation `[3.5, 6.0] N`, Gaussian noise, dead-slot + transient packet dropout, `0..2` tick latency, and strict `NaN/Inf -> 0.0` + `valid_mask = 0.0` sanitization.

---

## 3. CPU Physics, 2×2 Smoke & SDK 2.0.0 Dry-Run Verification Results

All verification was executed strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0` GPUs):

### 3.1 `A3.2_v1.2` Left & Right Fixed-Wrist Scene & Gait Verification (`verify_scene_v12.py`)

| Check | `A3.2_v1.2` Left | `A3.2_v1.2` Right | Status |
| :--- | :---: | :---: | :---: |
| Actuators (`nu`) / Collision hulls | `20` (fixed wrist) / `24` | `20` (fixed wrist) / `24` | PASS |
| 200-pose random legal SDK 2.0.0 knuckle sweep | `0 / 200` hits | `0 / 200` hits | PASS |
| 2.0 s gravity negative control (`q_start`) | `0` contacts, `0.0` drift, `0.0 N` board/nbr | `0` contacts, `0.0` drift, `0.0 N` board/nbr | PASS |
| DR extremes (`+5 mm` XY, `1.08×` rad, `1.15×` pitch, `+2 mm` board, `0.75×` PD) | `0` init contacts, all finite | `0` init contacts, all finite | PASS |
| Open-loop CW tripod gait (5 s / 10 s) | `+1.427` / `+2.923` turns (`17.54 RPM`), `98.4% <= 4 N`, `0.0 N` board/nbr | `+1.765` / `+3.684` turns (`22.10 RPM`), `93.6% <= 4 N`, `0.0 N` board/nbr | PASS |
| Live MuJoCo stall trigger (no `screw_z` oracle!) | `free 3 mNm`: `False` (`0.0163 rad`)<br>`jam 500 mNm`: **`True`** (`0.0294 rad`, `3.871 N`) | `free 3 mNm`: `False` (`0.0150 rad`)<br>`jam 500 mNm`: **`True`** (`0.0270 rad`, `3.832 N`) | PASS |

### 3.2 CPU `run_smoke()` & `deploy_real_multi_screw.py --dry-run` Across All 4 Matrix Cells

| Cell (`hand_side × obs_modality`) | Actor / Critic Dim | `param_delta_l2` / `resume` | `reload_diff` / `priv_leak` | NumPy vs PyTorch Max Err | 4-Screw Dry-Run Latency (mean / p95) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `left × no_tactile` | `197D / 245D` | `0.2060` / `0.1563` | `0.0` / `0.0` | `2.61e-8` (`< 1e-6`) | `0.290 ms` / `0.294 ms` |
| `left × with_tactile` | `233D / 281D` | `0.2130` / `0.1544` | `0.0` / `0.0` | `2.05e-8` (`< 1e-6`) | `0.334 ms` / `0.334 ms` |
| `right × no_tactile` | `197D / 245D` | `0.2055` / `0.1650` | `0.0` / `0.0` | `2.61e-8` (`< 1e-6`) | `0.454 ms` / `0.582 ms` |
| `right × with_tactile` | `233D / 281D` | `0.2149` / `0.1701` | `0.0` / `0.0` | `1.86e-8` (`< 1e-6`) | `0.329 ms` / `0.331 ms` |

---

## 4. Post-Review Training & Deployment Commands

> **Right-Hand SDK 2.0.0 Hardware Note**: Per A3.2 developer documentation, SDK `2.0.0`'s built-in linear linkage table uses left-hand mechanism parameters; verify right-hand slot/linkage calibration against device delivery configuration before energizing physical right-hand hardware.

Launch full 2×2 GPU training after blind review approval:

```bash
for SIDE in left right; do
  for MOD in no_tactile with_tactile; do
    sbatch --export=ALL,HAND_SIDE=${SIDE},OBS_MODALITY=${MOD} a32_multi_knob/run_train_gpu.sbatch
  done
done
```

Standalone SDK `2.0.0` dry-run verification on any exported 2×2 bundle:

```bash
python3 -m a32_multi_knob.deploy_real_multi_screw \
  --bundle "${DATA_ROOT}/platform-migration/a32-multi-knob-v12/matrix_2x2_deploy_bundle" \
  --hand-side left \
  --obs-modality no_tactile \
  --dry-run \
  --n-screws 4
```
