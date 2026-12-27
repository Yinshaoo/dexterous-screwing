# `a32_knob_sim2real` — Sim-to-Real Hardware-Deployable Single-Knob Screwing

Direct-to-hardware **100% Fixed-Wrist, `≤ 4.0 N` Force-Safe** 3-finger cooperative screwing controller for the **A3.2 20-DoF hand** on a **25 mm 6-lobe M6 star knob** (`pitch = 1.0 mm`, `head_height = 11.0 mm`), certified across the full **`A3.2_v1.2` (`left`/`right`, 24 convex hulls, `palm_link` wrist-flange origin) × `no_tactile` (`197D` pure proprioception) / `with_tactile` (`233D`, 36D `kFunTouchData 0x04`) `2×2` matrix** under **A3 C++ Control SDK `2.0.0`** (`setJointAnglesDeg`, degrees, strict rotary limits), integrated with the **Tianji MARVIN M6-S (7-DoF) column side-mounted** arm adapter (`tianji_arm.py`, `hand_transport.py`, `preflight_real_deploy.py`), and backwards-compatible with legacy `v0.4.0` (`tsensei_v3_2_20d_1204` left hand) bundles.

> **Dual Left + Right & Dual-Modality (`2×2`) Rule**: Every single-hand policy retains independent `left/` and `right/` entries in `dual_hand_manifest.json` across both `no_tactile` (`197D`) and `with_tactile` (`233D`) modalities. Because M6 threads are chiral (CW = tighten) and the `A3.2_v1.2` right hand is the palm-XZ mirror of the left hand, mirroring a left-hand CW policy yields right-hand CCW unscrewing; `left/` and `right/` CW policies are therefore built and trained separately. Before energizing physical right-hand / Arm B hardware or `with_tactile` policies, satisfy the fail-closed gates in [`docs/tianji-real-hardware-deploy.md`](../docs/tianji-real-hardware-deploy.md).

## Key Hardware-Deployability Guarantees

1. **Zero Privileged Observations (`0.0` leakage cryptographically audited)**:
   - Trained with **Asymmetric Actor-Critic PPO** (`asym_ppo.py`): the training-only Critic receives privileged contact forces, knob state, and DR parameters (`240D` for `no_tactile` / `276D` for `with_tactile`), while the exported **Actor strictly slices `obs[:, :197]` (`no_tactile`) or `obs[:, :233]` (`with_tactile`)**.
   - Real-hardware inputs at **50 Hz** (`no_tactile`, Tier 1 first commissioning target): 12 active joint encoder angles `q`, velocities `qd`, tracking deflection `q_cmd - q_meas` (implicit proprioceptive contact cue!), previous action, internal gait clock `(sin/cos φ)`, and a 4-frame (`100 ms`) history buffer. **No tactile sensors, no motor-current sensor, no vision/knob pose required.** Optional `with_tactile` (`233D`) appends the canonical `36D` 6-slot `kFunTouchData (0x04)` skin tactile proxy from `tactile_proxy.py` (strictly separated from `setTouchIqFeed` CAN `0x212`, `calibrated_for_hardware=False` until physical skin calibration + 3.0 s `zeroTouch()`).
2. **100% Fixed Wrist (`nu == 20`, zero arm-hand coupling)**:
   - Zero wrist joints and zero wrist actuators during screwing — simply position the A3.2 hand at the fixed nominal pose above the knob, hold the arm stationary, and run the 50 Hz hand loop.
3. **Strict `≤ 4.0 N` Hardware Force Budget**:
   - Trained with compliant impedance physics (`kp = 3.5 Nm/rad`, `kd = 0.14`, `effort_limit = 0.34 Nm`, `slew = 5.0 rad/s`, randomized `±25%` in DR) + Stage-2 gentle-force polishing (`ppo-polish-31239`).
   - Achieves **97.17% `≤ 4.0 N`** (`P50 = 1.44 N`, `P90 = 2.24 N`, per-finger `98.7–99.4% ≤ 4.0 N`) nominally and **90.72% `≤ 4.0 N`** (`P50 = 2.09 N`, `P90 = 3.70 N`, per-finger `96.3–97.7% ≤ 4.0 N`) under full real-world DR!
4. **Zero-Dependency Pure-NumPy Runtime (`489 KB`, `0.27 ms` / step)**:
   - `Sim2RealKnobController` (`deploy_real_hand.py`) runs in pure Python + NumPy with **no PyTorch, SB3, Newton, or MuJoCo**, including smooth cosine startup ramp, URDF joint clamping, slew-rate limiting, and safe wide withdrawal (`q_start`).

---

## Certified `A3.2_v1.2` + `SDK 2.0.0` `2×2` Single-Knob Benchmark (`left`/`right` × `no_tactile`/`with_tactile`)

All four `A3.2_v1.2` + `SDK 2.0.0` cells are trained independently and certified strictly through the zero-dependency pure-NumPy `Sim2RealKnobController` (`0.0` privileged leakage, `< 4.2e-7` NumPy-vs-PyTorch max error, `0` SDK `2.0.0` rotary limit violations, bit-exact open-loop replay):

| Cell (`A3.2_v1.2` + `SDK 2.0.0`) | Actor Dim | Nominal `24/24` (360°) | Full `DR=1.0` (`36` eps) | OOD `DR=1.3` (`24` eps) | `24 s` Endurance | Tianji M6-S Column Side-Mount 27-DoF Single-Screw (`run_tianji_demos.py`) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Left `no_tactile`** *(Tier 1: First Commissioning Target)* | `197D` | **`24/24` (100%)**<br>`62.2 RPM` · **`97.36% ≤ 4 N`** (`P90 2.17 N`) | **`36/36` (100%)**<br>`54.9 RPM` · **`92.80% ≤ 4 N`** (`P90 3.40 N`) | **`24/24` (100%)**<br>`46.1 RPM` · `88.31% ≤ 4 N` | `+14.59` turns<br>`98.42% ≤ 4 N` | **`1/1` (`9.00 t`) · `100.00% ≤ 4 N`**<br>`Max 2.61 N` (`P90 1.41 N`), `0.000 N` col, `0.115 mm` drift, `29.7°` margin |
| **Left `with_tactile`** *(requires physical `FUN 0x04` cal)* | `233D` | **`24/24` (100%)**<br>`69.6 RPM` · **`96.53% ≤ 4 N`** (`P90 2.32 N`) | **`36/36` (100%)**<br>`55.5 RPM` · **`92.27% ≤ 4 N`** (`P90 3.52 N`) | **`24/24` (100%)**<br>`46.5 RPM` · `89.44% ≤ 4 N` | `+13.70` turns<br>`97.92% ≤ 4 N` | **`1/1` (`9.00 t`) · `100.00% ≤ 4 N`**<br>`Max 2.63 N` (`P90 1.21 N`), `0.000 N` col, `0.085 mm` drift, `29.7°` margin |
| **Right `no_tactile`** *(requires right linkage + Arm B cal)* | `197D` | **`24/24` (100%)**<br>`46.9 RPM` · **`96.29% ≤ 4 N`** (`P90 2.95 N`) | **`36/36` (100%)**<br>`47.4 RPM` · **`90.12% ≤ 4 N`** (`P90 3.73 N`) | **`23/24` (95.8%)**<br>`39.7 RPM` · `88.77% ≤ 4 N` | `+13.56` turns<br>`98.00% ≤ 4 N` | **`1/1` (`9.00 t`) · `100.00% ≤ 4 N`**<br>`Max 3.18 N` (`P90 1.41 N`), `0.000 N` col, `0.110 mm` drift, `28.4°` margin |
| **Right `with_tactile`** *(requires right + `FUN 0x04` cal)* | `233D` | **`24/24` (100%)**<br>`64.3 RPM` · **`95.76% ≤ 4 N`** (`P90 3.02 N`) | **`36/36` (100%)**<br>`48.9 RPM` · **`89.48% ≤ 4 N`** (`P90 3.87 N`) | **`22/24` (91.7%)**<br>`40.7 RPM` · `87.97% ≤ 4 N` | `+15.03` turns<br>`97.92% ≤ 4 N` | **`1/1` (`9.00 t`) · `100.00% ≤ 4 N`**<br>`Max 3.81 N` (`P90 1.29 N`), `0.000 N` col, `0.077 mm` drift, `28.4°` margin |

*(Every column side-mounted Tianji 27-DoF demo uses the pure-proprioception `<= 4.0 N` compliant guard in [`compliant_force_guard.py`](compliant_force_guard.py) — achieving `100.00% <= 4.0 N` with `0` over-4N frames across all 4 single-screw and all 4 20-screw demos, `0.000 N` collision across all 5 classes, `0` SDK `2.0.0` rotary violations, and `0` Tianji CCS joint/coupling violations. See the root [`README.md`](../README.md) for the full before-vs-after and 20/20 multi-screw board tables.)*

---

## Legacy `v0.4.0` Reference Benchmark (`tsensei_v3_2_20d_1204`, left hand)

Evaluated strictly through the exported zero-dependency `Sim2RealKnobController` (`eval_sim2real.py`, `final_deploy_bundle`, `actor_policy_weights.npz` parity vs PyTorch `3.58e-7`, zero-privilege-leakage diff `0.0`):

| Held-Out Suite (Target `+9.0` Turns, Fixed Wrist) | Pass Rate | Mean Speed | Max-Finger `≤ 4.0 N` | Per-Finger `≤ 4.0 N` (T/I/M) | 3D Force `P50 / P90` | 3-Finger Min Torque Share | Zero-Board Episodes | Mean Infer Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal 360°** (`24` angles, `DR=0.0`) | **24 / 24 (100%)** | **63.8 RPM** | **97.17%** | `98.7 / 99.4 / 99.1%` | **1.44 N / 2.24 N** | `27.9%` | **24 / 24 (`0.00 N`)** | `269 μs` |
| **Real-World Full DR (`DR=1.0`)** (`36` episodes) | **36 / 36 (100%)** | **56.3 RPM** | **90.72%** | `97.7 / 96.5 / 96.3%` | **2.09 N / 3.70 N** | `25.4%` | `28 / 36` *(note 1)* | `268 μs` |
| **Extreme OOD Stress (`DR=1.3`)** (`24` episodes) | **24 / 24 (100%)** | **47.8 RPM** | **88.80%** | `96.5 / 96.0 / 95.5%` | **2.22 N / 3.88 N** | `20.8%` | `18 / 24` | `267 μs` |
| **24 s Full-Stroke Endurance** (`DR=0.0`, no stop) | **+14.56 turns** | — | **98.25%** | `99.3 / 99.7 / 99.3%` | **P90 = 2.07 N** (max `8.67 N`) | `23.2%` | **0.00 N** | `268 μs` |
| **Bit-Exact Open-Loop Replay** (`423` steps) | **PASS** | — | — | — | `max_qpos_err = 0.0` | — | — | — |

> *Note 1*: All `8/36` DR=1.0 board grazes occurred exclusively when DR shifted the fixed hand downward by `dz ∈ [-1.0, -1.8] mm` toward the wooden board. Mounting the real hand at nominal height (`0 mm`) or `+0.5 to +1.0 mm` higher preserves `0.00 N` board clearance while maintaining full 9-turn reach.

### Domain Randomization Coverage (`DR = 1.0` / `DR = 1.3` OOD)
- **TCP placement offset**: `dx, dy ∈ ±3.5 mm` (`±4.5 mm` OOD), `dz ∈ ±2.0 mm` (`±2.6 mm` OOD)
- **TCP mounting orientation error**: `roll/pitch ∈ ±2.0°`, `yaw ∈ ±4.0°` pivoted at knob center
- **Initial knob angle**: full `0–360°` uniform
- **Surface friction**: head & fingertips independently `[0.68, 1.32]x` nominal (`0.95`)
- **M6 thread resistance**: log-uniform **`[0.5, 15.0] mNm`** (`up to ~20 mNm` OOD), damping `[0.4, 3.5] mNm·s`
- **Actuator compliance & torque**: `kp ∈ [0.72, 1.35]x`, `kd ∈ [0.72, 1.35]x`, `effort ∈ [0.78, 1.28]x`, `slew ∈ [0.78, 1.25]x`
- **Control/sensor latency & encoder noise**: action delay `{0, 20, 40} ms`, obs delay `{0, 20} ms`, encoder zero-bias `±0.006 rad`, Gaussian noise `σ_q = 0.003 rad`, `σ_qd = 0.12 rad/s`

---

## Real-Hardware Quick Start (50 Hz Pure NumPy + Tianji MARVIN M6-S)

For full **Tianji MARVIN M6-S + A3.2_v1.2 (`SDK 2.0.0`)** wiring, flange-to-palm calibration, orientation alignment, and the physical-site Go/No-Go checklist, see **[`docs/tianji-real-hardware-deploy.md`](../docs/tianji-real-hardware-deploy.md)**.

Verify any certified `A3.2_v1.2` dual-hand bundle offline (pure CPU, zero hardware, zero GPU):

```bash
# Pure-CPU preflight (bundle integrity, zero-leakage/parity, column side-mount flange<->palm SE(3) & SDK 2.0.0 dry-run)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <DATA_DIR>/dual_deploy_bundle \
  --hand-side left \
  --task single_screw \
  --run-dry-run

# Direct single-knob SDK 2.0.0 dry-run
python3 -m a32_knob_sim2real.deploy_real_hand \
  --bundle <DATA_DIR>/dual_deploy_bundle \
  --hand-side left \
  --dry-run --seconds 6.0

# 27-DoF Tianji M6-S (column side-mounted, z=1.23 m) + A3.2_v1.2 closed-loop CPU demo & 1.0x video renderer
python3 -m a32_knob_sim2real.run_tianji_demos \
  --mode single --hand-side left --obs-modality no_tactile \
  --bundle <DATA_DIR>/dual_deploy_bundle --out-dir <OUT_DIR>/tianji_single_left
python3 -m a32_knob_sim2real.render_tianji_demo_video \
  --trace-dir <OUT_DIR>/tianji_single_left --out-mp4 <OUT_DIR>/tianji_single_left.mp4
```

Legacy `v0.4.0` (`tsensei_v3_2_20d_1204`) bundles can still be checked with `python3 -m a32_knob_sim2real.deploy_example --bundle ./final_deploy_bundle --dry-run --seconds 10.0`.

### Physical Mounting & Controller Checklist Before Running on Real A3.2 Hand
1. **Joint order & SDK `2.0.0` units/limits**: Verify all 20 channels match `A32_JOINT_ORDER` (`a3::Joint` 0..19) in `deploy_real_hand.py` (`thumb[0..3], index[4..7], middle[8..11], ring[12..15], little[16..19]`, signs matching `A3.2_v1.2` / `tsensei_v3_2_20d_1204` URDF). For **A3 C++ Control SDK `2.0.0`** (`A3HandApi::setJointAnglesDeg`), use `ctrl.step_sdk2_deg(q_meas_deg, qd_meas_deg_s)` which outputs float32 degrees clamped safely inside SDK `2.0.0` rotary limits (`ThumbRoll ≤ 119.75°`, `ThumbFlex ≤ 99.69°`, 4-finger yaw `±20.0°`); legacy radian callers may still use `ctrl.step(q_meas_rad, qd_meas_rad_s)`.
2. **Compliant impedance / current cap**: Configure the A3.2 low-level servo gains to a gentle compliant profile (simulation baseline: `kp ≈ 3.5 Nm/rad`, `kd ≈ 0.14`, torque/current cap corresponding to `~0.34 Nm` / `≤ 4.0 N` fingertip force; bench-verify on a single finger against a kitchen/force scale before touching the knob!).
3. **Pre-approach pose**: Command the hand to `ctrl.safe_release_target_sdk2_deg()` (or `ctrl.safe_release_target()` in radians, giving `5.8–7.9 mm` radial clearance around the 25 mm knob), move the robot arm to the fixed nominal pose in `deploy_config.json` (`hand_position_in_knob_frame_m`, `hand_euler_xyz_deg`, or `+0.5 mm` Z safety bias), lock the arm brake, and start the 50 Hz `ctrl.step_sdk2_deg(...)` / `ctrl.step(...)` loop!

### Explicit Simulation Assumptions & Boundaries
- Compliant PD gains, torque caps (`0.34 Nm`), slew limits (`5.0 rad/s`), surface friction, and M6 thread friction (`0.5–15 mNm`) are explicit simulation assumptions randomized broadly in DR — not factory-calibrated A3.2 motor parameters.
- The knob starts pre-engaged on an ideal helical constraint (`z = -(1.0 mm / 2π) · θ`); initial thread cross-threading, hole alignment, and physical hardware validation are outside simulation scope and must be verified incrementally on the bench.
