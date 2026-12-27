# `a32_knob_sim2real` — Sim-to-Real Hardware-Deployable Single-Knob Screwing

Direct-to-hardware **100% Fixed-Wrist, Pure-Proprioception, `≤ 4.0 N` Force-Safe** 3-finger cooperative screwing controller for the **A3.2 20-DoF hand** on a **25 mm 6-lobe M6 star knob** (`pitch = 1.0 mm`, `head_height = 11.0 mm`), supporting both **official `A3.2_v1.2` (left & right hands, 24 convex hulls, wrist-flange origin)** with **A3 C++ Control SDK `2.0.0`** (`setJointAnglesDeg`, degrees, strict rotary limits) and backwards-compatible `v0.4.0` (`tsensei_v3_2_20d_1204` left hand) bundles.

> **Dual Left + Right Policy Rule**: Every single-hand policy retains both `left/` and `right/` entries in `dual_hand_manifest.json`. Because M6 threads are chiral (CW = tighten) and the `A3.2_v1.2` right hand is the palm-XZ mirror of the left hand, mirroring a left-hand CW policy yields right-hand CCW unscrewing; `left/` and `right/` CW policies are therefore built and trained separately (and any untrained side is marked `pending_retrain`). Before energizing physical right-hand hardware, verify right-hand linear linkage parameters against the device delivery config per A3.2 developer docs.

## Key Hardware-Deployability Guarantees

1. **Zero Privileged Observations (`0.0` leakage cryptographically audited)**:
   - Trained with **Asymmetric Actor-Critic PPO** (`asym_ppo.py`): the training-only Critic receives privileged contact forces, knob state, and DR parameters (`240D`), while the exported **Actor strictly slices `obs[:, :197]`** (pure proprioception ONLY).
   - Real-hardware inputs at **50 Hz**: 12 active joint encoder angles `q`, velocities `qd`, tracking deflection `q_cmd - q_meas` (implicit proprioceptive contact cue!), previous action, internal gait clock `(sin/cos φ)`, and a 4-frame (`100 ms`) history buffer. **No tactile sensors, no motor-current sensor, no vision/knob pose required.**
2. **100% Fixed Wrist (`nu == 20`, zero arm-hand coupling)**:
   - Zero wrist joints and zero wrist actuators during screwing — simply position the A3.2 hand at the fixed nominal pose above the knob, hold the arm stationary, and run the 50 Hz hand loop.
3. **Strict `≤ 4.0 N` Hardware Force Budget**:
   - Trained with compliant impedance physics (`kp = 3.5 Nm/rad`, `kd = 0.14`, `effort_limit = 0.34 Nm`, `slew = 5.0 rad/s`, randomized `±25%` in DR) + Stage-2 gentle-force polishing (`ppo-polish-31239`).
   - Achieves **97.17% `≤ 4.0 N`** (`P50 = 1.44 N`, `P90 = 2.24 N`, per-finger `98.7–99.4% ≤ 4.0 N`) nominally and **90.72% `≤ 4.0 N`** (`P50 = 2.09 N`, `P90 = 3.70 N`, per-finger `96.3–97.7% ≤ 4.0 N`) under full real-world DR!
4. **Zero-Dependency Pure-NumPy Runtime (`489 KB`, `0.27 ms` / step)**:
   - `Sim2RealKnobController` (`deploy_real_hand.py`) runs in pure Python + NumPy with **no PyTorch, SB3, Newton, or MuJoCo**, including smooth cosine startup ramp, URDF joint clamping, slew-rate limiting, and safe wide withdrawal (`q_start`).

---

## Independent 84-Episode Pure-NumPy Hardware Certification — `v0.4.0` (`tsensei_v3_2_20d_1204`, left hand)

> **Status Note**: The certified `84 / 84` benchmark below is from Release **`v0.4.0`** (`tsensei_v3_2_20d_1204` left hand). Dedicated **`A3.2_v1.2` left and right** CW tightening policies under **SDK `2.0.0`** are pending certification once their training runs complete.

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
# Pure-CPU preflight (bundle integrity, zero-leakage/parity, flange<->palm SE(3) & SDK 2.0.0 dry-run)
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle /path/to/dual_deploy_bundle \
  --hand-side left \
  --task single_screw \
  --run-dry-run

# Direct single-knob SDK 2.0.0 dry-run
python3 -m a32_knob_sim2real.deploy_real_hand \
  --bundle /path/to/dual_deploy_bundle \
  --hand-side left \
  --dry-run --seconds 6.0

# 27-DoF Tianji M6-S + A3.2_v1.2 closed-loop CPU simulation demo & 1.0x video renderer
python3 -m a32_knob_sim2real.run_tianji_demos \
  --mode single --hand-side left --obs-modality no_tactile \
  --bundle /path/to/dual_deploy_bundle --out-dir /tmp/tianji_single_left
python3 -m a32_knob_sim2real.render_tianji_demo_video \
  --trace-dir /tmp/tianji_single_left --out-mp4 /tmp/tianji_single_left.mp4
```

Legacy `v0.4.0` (`tsensei_v3_2_20d_1204`) bundles can still be checked with `python3 -m a32_knob_sim2real.deploy_example --bundle ./final_deploy_bundle --dry-run --seconds 10.0`.

### Physical Mounting & Controller Checklist Before Running on Real A3.2 Hand
1. **Joint order & SDK `2.0.0` units/limits**: Verify all 20 channels match `A32_JOINT_ORDER` (`a3::Joint` 0..19) in `deploy_real_hand.py` (`thumb[0..3], index[4..7], middle[8..11], ring[12..15], little[16..19]`, signs matching `A3.2_v1.2` / `tsensei_v3_2_20d_1204` URDF). For **A3 C++ Control SDK `2.0.0`** (`A3HandApi::setJointAnglesDeg`), use `ctrl.step_sdk2_deg(q_meas_deg, qd_meas_deg_s)` which outputs float32 degrees clamped safely inside SDK `2.0.0` rotary limits (`ThumbRoll ≤ 119.75°`, `ThumbFlex ≤ 99.69°`, 4-finger yaw `±20.0°`); legacy radian callers may still use `ctrl.step(q_meas_rad, qd_meas_rad_s)`.
2. **Compliant impedance / current cap**: Configure the A3.2 low-level servo gains to a gentle compliant profile (simulation baseline: `kp ≈ 3.5 Nm/rad`, `kd ≈ 0.14`, torque/current cap corresponding to `~0.34 Nm` / `≤ 4.0 N` fingertip force; bench-verify on a single finger against a kitchen/force scale before touching the knob!).
3. **Pre-approach pose**: Command the hand to `ctrl.safe_release_target_sdk2_deg()` (or `ctrl.safe_release_target()` in radians, giving `5.8–7.9 mm` radial clearance around the 25 mm knob), move the robot arm to the fixed nominal pose in `deploy_config.json` (`hand_position_in_knob_frame_m`, `hand_euler_xyz_deg`, or `+0.5 mm` Z safety bias), lock the arm brake, and start the 50 Hz `ctrl.step_sdk2_deg(...)` / `ctrl.step(...)` loop!

### Explicit Simulation Assumptions & Boundaries
- Compliant PD gains, torque caps (`0.34 Nm`), slew limits (`5.0 rad/s`), surface friction, and M6 thread friction (`0.5–15 mNm`) are explicit simulation assumptions randomized broadly in DR — not factory-calibrated A3.2 motor parameters.
- The knob starts pre-engaged on an ideal helical constraint (`z = -(1.0 mm / 2π) · θ`); initial thread cross-threading, hole alignment, and physical hardware validation are outside simulation scope and must be verified incrementally on the bench.
