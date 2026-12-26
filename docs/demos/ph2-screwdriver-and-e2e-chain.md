# PH2 Screwdriver Driving (`A3.2_v1.2` + `SDK 2.0.0` + 2×2 Matrix) & Real-Robot End-to-End Chain

This specification documents:
1. The exact gap audit of the legacy `a32_ph2_screwdriver/` stack (`1204` / `robot_sim`),
2. The upgraded real-robot-ready **`A3.2_v1.2` + `SDK 2.0.0` + 2×2 matrix** (`left`/`right` × `no_tactile`/`with_tactile`) scene, multi-size screwdriver domain randomization, and Asymmetric PPO stack,
3. The full real-robot **End-to-End Chain** (`Pick up flat screwdriver -> In-hand reorient -> Screw-in-slot engage -> Twist/drive screw -> Safe release`) and its versioned handoff contract JSON,
4. CPU verification results and post-review GPU training launch commands.

---

## 1. Legacy `a32_ph2_screwdriver/` Gap Audit

Auditing the pre-migration `a32_ph2_screwdriver/` implementation against real-robot `A3.2_v1.2` + `SDK 2.0.0` requirements identified **9 concrete blocking gaps**:

| # | Legacy Defect | Location | Real-Robot Blocking Impact | Resolution in Upgraded Stack |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Removed platform import** | `scene_ph2.py`, `env_ph2.py`, `cyclic_gait.py` | Imported `robot_sim.scenes.screwdriver.{scene,grasp,simulation}`, removed upstream in `0c2ee2a`. | Removed all `robot_sim` imports; imports read-only [`hand_v12.py`](../../a32_knob_sim2real/hand_v12.py) and [`sdk_v2.py`](../../a32_knob_sim2real/sdk_v2.py). |
| 2 | **Legacy `1204` left-hand-only URDF** | `scene_ph2.py`, `env_ph2.py` | Hardcoded `tsensei_v3_2_20d_1204` left hand; no `A3.2_v1.2` (`palm_link` wrist-flange origin, 24 convex hulls/hand), no right hand, no documented knuckle excludes. | Strictly `A3.2_v1.2` (`left` & `right`, 24 hulls/hand, 5 `KNUCKLE_CARRIER_EXCLUDES`, zero legacy `1204` fallback). |
| 3 | **Missing `SDK 2.0.0` bounds & chirality guard** | `env_ph2.py`, `residual_worker.py` | Allowed URDF `ThumbRoll` up to `130°` (SDK 2.0.0 rejects whole frame > `119.748°`) and `ThumbFlex` up to `100°` (SDK 2.0.0 cap `99.695°`); no chirality guard or right-hand linkage check. | Enforces `clamp_rad_for_sdk2` + `rad_to_sdk2_deg(strict=True)` on every tick + `update_dual_hand_bundle` chirality guard + right-hand linkage check. |
| 4 | **Wrist coupling & privileged `screw_z` leakage** | `scene_ph2.py`, `residual_worker.py` | 5-DoF virtual wrist drove `wz = row["screw_depth_m"] - 0.0005` (reading privileged `screw_depth_m`!) and fed `wz`/`dwz` directly into Actor obs. | 100% **fixed wrist (`nu == 20`)** during driving; zero virtual wrist joints, zero `wrist_yaw`, zero `screw_z` leakage! |
| 5 | **Ground-truth tactile oracle & no `no_tactile` mode** | `residual_worker.py` | Fed ground-truth MuJoCo 3-axis palm-frame fingertip forces (`15D`) + normal loads (`6D`) straight into Actor; no pure-proprioception policy and no `kFunTouchData 0x04` calibration DR. | Dual modality via shared [`a32_knob_sim2real/tactile_proxy.py`](../../a32_knob_sim2real/tactile_proxy.py): `no_tactile` (`152D` 100% pure proprioception) AND `with_tactile` (`188D` = `152D` + `36D` 6-slot `kFunTouchData 0x04` proxy with heavy DR). |
| 6 | **Non-`<= 4.0 N` hardware-unsafe actuation** | `scene_ph2.py`, `residual_worker.py` | `kp=6.0`, `kd=0.25`, `effort=0.60 Nm`, over-force abort at `80 N / 120 N` (20–30× over `4.0 N` ceiling). | Compliant hardware-safe default (`kp=3.0`, `kd=0.14`, `effort=0.32 Nm`), `<= 4.0 N` barrier + sustained over-force abort (`> 4.0 N` for `>= 0.20 s`, hard abort `> 12.0 N`). |
| 7 | **Zero screwdriver geometry DR** | `scene_ph2.py`, `residual_worker.py` | Single fixed CAD handle/shaft geometry; cannot generalize to real workshop screwdrivers of different sizes. | Runtime continuous multi-size DR (handle diam/len, shaft diam/len, mass, CoM, separate handle/shaft friction, PD `±25%`, latency) + blind OOD `small`/`nominal`/`large` eval buckets. |
| 8 | **Symmetric PPO & subprocess hygiene gaps** | `train_residual_ppo.py` | No Asymmetric Critic, no `0.0` leakage proof, no pure-NumPy export (`< 1e-6`), no code snapshot, `DEVNULL` / `PIPE` worker stderr handling. | Asymmetric PPO (`PH2AsymmetricActorCriticPolicy`), `0.0` leakage check, `< 1e-6` pure-NumPy export, persistent worker stderr log files, immutable `code_snapshot/`. |
| 9 | **No real-robot deployers or E2E chain** | `a32_ph2_screwdriver/` | No standalone SDK 2.0.0 deployer and no Stage 1–4 end-to-end orchestrator connecting pickup/reorient to slot engage and driving. | Added zero-PyTorch [`deploy_real_screwdriver.py`](../../a32_ph2_screwdriver/deploy_real_screwdriver.py) and [`deploy_real_e2e_chain.py`](../../a32_ph2_screwdriver/deploy_real_e2e_chain.py) with versioned handoff contract JSON. |

---

## 2. Physics, `<= 4.0 N` Mass Budget & Multi-Size Screwdriver DR

### 2.1 `<= 4.0 N` Grip-Force Feasibility Analysis for Tool Mass
During in-hand cyclic re-grasping, worst-case holding occurs during single-finger reset phases when **2 opposing fingers** (thumb + 1 opposing finger) support the screwdriver against gravity with minimum DR friction `mu_eff = 0.65`:
- Maximum tool mass in DR: `m_max = 0.125 kg` (`W_max = 1.226 N`).
- Required normal force per finger at `1.5×` slip safety margin: `F_n = 1.5 * 1.226 / (2 * 0.65) = 1.415 N << 4.0 N`.
- Adding peak driving tangential load (`tau_max = 0.0045 Nm` at minimum handle radius `r_min = 0.012 m` -> `F_t = 0.375 N`) gives combined peak normal force `< 1.8 N`, staying comfortably below the `4.0 N` hardware ceiling across the entire `[0.040, 0.125] kg` mass range (`40 g .. 125 g`, spanning light precision drivers through heavy workshop PH2 drivers).

### 2.2 Continuous Multi-Size Geometry & Physical DR (`TOOL_DR_RANGES`)
The 4 CAD PH2 cross-blade wings (`blade_wing_0..3`) and 13 CAD M4 PH2 screw-recess hulls stay at exact `1.0×` scale so mechanical blade-in-slot torque transfer and tip-slip/cam-out physics remain authentic. The cylindrical steel shaft (`blade_shaft_col`), 5-segment contoured ergonomic handle (`handle_seg_0..4`), and 4 fluted axial grip ribs (`handle_rib_0..3`) rescale continuously in-place (`geom_size`, `geom_pos`, `geom_rbound`, `body_mass`, `body_inertia`, `body_ipos` + `mj_setConst`) at every episode reset with automatic monotonic outward finger clearance polish guaranteeing **strictly zero initial interpenetration**.

| Parameter | DR Range (Actor Strictly Blind!) | OOD `small` | OOD `nominal` | OOD `large` |
| :--- | :--- | :---: | :---: | :---: |
| Handle diameter scale | `0.75× – 1.30×` (`~25.5 – 44.2 mm`) | `0.78×` | `1.00×` | `1.28×` |
| Handle length scale | `0.80× – 1.25×` (`~85.6 – 133.8 mm`) | `0.82×` | `1.00×` | `1.22×` |
| Shaft diameter scale | `0.75× – 1.35×` (`~4.5 – 8.1 mm`) | `0.78×` | `1.00×` | `1.32×` |
| Shaft length scale | `0.75× – 1.35×` (`~72.2 – 130.0 mm`) | `0.78×` | `1.00×` | `1.32×` |
| Tool mass | `0.040 – 0.125 kg` (`<= 4.0 N` backed) | `0.044 kg` | `0.065 kg` | `0.118 kg` |
| CoM axial / radial offset | `±25 mm` Z / `±2 mm` XY | `-12 mm` Z | `0 mm` | `+15 mm` Z |
| Handle / Shaft / Hand friction | `0.65–1.55` / `0.20–0.65` / `0.65–1.50` | DR | DR | DR |
| Screw thread friction & damping | `0.0006–0.0045 Nm` / `2e-5–1.5e-4 Nm·s` | DR | DR | DR |
| Hand PD gains & effort | `±25%` (`0.75×–1.25×`) / `0.80×–1.20×` | DR | DR | DR |
| Control / Obs latency (50 Hz) | `0–2` steps / `0–1` step | DR | DR | DR |
| Encoder bias / noise / vel noise | `0.010 rad` / `0.004 rad` / `0.08 rad/s` | DR | DR | DR |

---

## 3. Mandatory 2×2 Policy Matrix & SDK 2.0.0 Tactile Proxy Contract

Every single-hand PH2 driving policy is trained and retained across the full **2×2 matrix** (`left`/`right` × `no_tactile`/`with_tactile`):
- **Chirality rule**: `A3.2_v1.2` right hand is the exact palm-XZ mirror of the left hand; mirroring a left-hand CW tightening policy yields right-hand **CCW unscrewing**. Left and right CW tightening policies are trained independently and enforced by `sdk_v2.update_dual_hand_bundle`.
- **`no_tactile` modality**: `152D` 100% pure proprioception Actor (`208D` Critic = `152D` + `56D` privileged).
- **`with_tactile` modality**: `188D` Actor (`152D` proprioception + `36D` shared skin tactile proxy from [`a32_knob_sim2real/tactile_proxy.py`](../../a32_knob_sim2real/tactile_proxy.py); `244D` Critic = `188D` + `56D` privileged), aligned to SDK 2.0.0:
  - Protocol: `kFunTouchData (0x04)` via `touch()` and host-side 3.0 s max-baseline subtraction via `zeroTouch()`, `TouchSlot::mode` (`0 = Adc`, `1 = Force`, `2 = Combined`).
  - Layout (`36D`): `6` slots (`thumb, index, middle, ring, little, palm_aux`) × `[valid_mask, force_norm, contact_flag, centroid_u, centroid_v, force_delta]`.
  - Heavy calibration DR: gain `0.50–2.00×`, deadzone `0.00–0.10` norm, zero-baseline offset `±0.08` + thermal drift, dead-slot + step dropout, saturation `0.65–1.0`, latency `0–3` steps @ 50 Hz, strict `NaN/Inf -> 0.0` with `valid_mask = 0`.
  - **Non-skin distinction**: `setTouchIqFeed` (`FUN 0x12` / CAN `0x212`) is motor touch-key IQ feedforward, **NOT** skin tactile, and is strictly excluded (`uses_iq_feed_0x212 == False`).

---

## 3.5 Proven Two-Stage Closed-Loop Reference -> Residual RL Recipe (`run_v3_robust` Paradigm)

To prevent from-scratch zero-contact RL collapse, `a32_ph2_screwdriver` strictly follows the proven two-stage paradigm from legacy `run_v3_robust` adapted natively to fixed-wrist `A3.2_v1.2` + `SDK 2.0.0`:
1. **Closed-loop periodic reference (`cyclic_gait.py`)**: Fit symmetric left/right `A3.2_v1.2` overhead grasps (`palm_link` rigid offset `[-13.525, -4.010, +3.999] mm` from legacy `1204`; XZ-mirror for `right`), run `CylindricalGaitController` with chiral-safe CW reset ordering (`left`: `ring -> middle -> index -> thumb`; `right`: `index -> middle -> ring -> thumb`), average clean steady-state 79-step cycles into `reference_cycle.npz`, and require open-loop (`a_res = 0`) verification (`net_turns >= 0.40`, `cam_out = False`, `0` SDK 2.0.0 violations) before RL starts.
2. **Zero-init Residual Asymmetric PPO (`rl_env_ph2.py`, `train_ph2_ppo.py`)**: Command `q_des = clamp_rad_for_sdk2(q_ref(step) + blend_alpha * res20)` with zero-initialized `action_net` (`log_std_init = -1.75`, `res_max = 0.35 rad`, `alpha = 0.65`), 20-step cosine seating blend from zero-penetration `q_init` (seating excluded from progress & contact-loss abort), `STEP_COST = 0.025` (hover still net-negative while 600-step timeout `-14.0` strictly beats early abort `-25.0`), turn-gated OOD `score_ood_eval` (0-turn policies cannot score `+10.0`), and progressive DR (`0.0 -> 0.35 -> 0.70 -> 1.00`) on CPU-only `--gres=none`.

---

## 4. Full Real-Robot End-to-End Chain (`deploy_real_e2e_chain.py`)

```mermaid
flowchart LR
    S12["Stage 1-2: Flat Pickup & In-Hand Reorient\n(a32_screwdriver_reorient bundle)"] --> G12["Gate 1-2 -> 3\nPure-Proprio Grasp Retention\n+ Velocity Settle (+ Optional Tactile)"]
    G12 --> S3["Stage 3: Arm Waypoint Approach\n& Compliant PH2 Blade-in-Slot Engage\n(<= 4.0 N Preload + Spiral Search)"]
    S3 --> G34["Gate 3 -> 4\nCompliant Seat Dwell\n& Grasp Retention Confirm"]
    G34 --> S4["Stage 4: Fixed-Wrist CW Screw Driving\n(a32_ph2_screwdriver bundle, nu=20)"]
    S4 --> REL["Safe Release & Arm Retract\n(Stall/Bottom-Out Confirm -> Cosine Open)"]
    REL --> DONE["COMPLETED"]
```

### Versioned Handoff Contract JSON (`schema_version = 1`)
[`deploy_real_e2e_chain.py`](../../a32_ph2_screwdriver/deploy_real_e2e_chain.py) validates a single versioned JSON manifest before energizing hardware:
- `stage1_2_reorient_bundle`: Demo 1 (`a32_screwdriver_reorient`) bundle path
- `stage3_engage_arm_waypoint`: `pre_engage_pose_m_quat_wxyz`, `engage_pose_m_quat_wxyz`, `retract_pose_m_quat_wxyz`, `spiral_search_radius_m`, `axial_preload_force_n`, `max_engage_force_n <= 4.0`
- `stage4_drive_bundle`: upgraded `a32_ph2_screwdriver` bundle path
- `transition_gates`: **100% sim-oracle-free** pure-proprioception (+ optional 6-slot tactile) thresholds for grasp retention, velocity settling, seat confirmation, bottom-out stall detection, and drop abort.
- Strict startup rejection on any `hand_model != A3.2_v1.2`, `sdk_version != 2.0.0`, `hand_side` mismatch, `obs_modality` mismatch, `zero_priv_leakage_diff != 0.0`, or `max_engage_force_n > 4.0 N`.

---

## 5. CPU Verification & Smoke Results (0 GPUs)

All physics contract checks, negative controls, multi-size zero-penetration checks, reward-hacking immunity tests, 2×2 CPU smokes, and standalone + E2E dry-runs pass under [`tests/test_ph2_screwdriver_v12.py`](../../tests/test_ph2_screwdriver_v12.py):

- **Scene & Negative Controls (`left` & `right`)**: `24` hulls/hand, `palm_link`, `nu = 20`, `active_welds = 0`, `hand_gravcomp = 1.0`, `tool_gravcomp = 0.0`, `0/50` knuckle false hits on both hands; multi-size extremes (`small`, `nominal`, `large`, `0.75×` min, `1.30×/1.35×` max) all `> +0.43 mm` hand-tool clearance & `> +2.38 mm` inter-finger clearance; bit-contact-disabled negative control gives `< 1e-4` screw turns while tool spins freely; open-hand lateral nudge triggers `cam_out_detected = True` with `bit_slot_contacts = 0`.
- **Measured CPU Training Throughput (`--device cpu`, `n_envs=4`, `dr_level=1.0`, 0 GPUs)**: `no_tactile` (`152D/208D`) = **`64.9 sps`** (`1.49e-8` parity), `with_tactile` (`188D/244D`) = **`60.9 sps`** (`1.77e-8` parity) — scaling to `~300+ sps` at `n_envs=20` in `run_v12_train_cpu.sbatch` without occupying any GPU.
- **2×2 CPU Smoke & Dry-Run Latency Benchmarks**:

| Cell (`hand_side × obs_modality`) | Actor / Critic Dim | Leakage Diff | NumPy vs PyTorch Max Err | Standalone Dry-Run Mean / p99 | E2E Chain Dry-Run Mean / p99 | E2E Final State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `left × no_tactile` | `152D / 208D` | `0.0` | `< 1e-6` | `< 1.0 ms` | `< 1.0 ms` | `COMPLETED` |
| `left × with_tactile` | `188D / 244D` | `0.0` | `< 1e-6` | `< 1.0 ms` | `< 1.0 ms` | `COMPLETED` |
| `right × no_tactile` | `152D / 208D` | `0.0` | `< 1e-6` | `< 1.0 ms` | `< 1.0 ms` | `COMPLETED` |
| `right × with_tactile` | `188D / 244D` | `0.0` | `< 1e-6` | `< 1.0 ms` | `< 1.0 ms` | `COMPLETED` |

---

## 6. Post-Review CPU-Only Training Launch Commands (Hard Cluster Rule: `--gres=none`)

Per the cluster compute rule, small-MLP PPO with CPU MuJoCo rollouts MUST run CPU-only (`--gres=none`, `--device cpu`) and never occupy GPUs. After async blind review approves this branch, launch the 4 independent cells of the 2×2 matrix via [`run_v12_train_cpu.sbatch`](../../a32_ph2_screwdriver/run_v12_train_cpu.sbatch) (with `flock`-protected scene setup and qualified OOD promotion gating):

```bash
for SIDE in left right; do
  for MOD in no_tactile with_tactile; do
    sbatch --export=ALL,HAND_SIDE=${SIDE},OBS_MODALITY=${MOD} \
      a32_ph2_screwdriver/run_v12_train_cpu.sbatch
  done
done
```
