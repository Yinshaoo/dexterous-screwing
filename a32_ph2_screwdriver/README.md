# `a32_ph2_screwdriver` — `A3.2_v1.2` + `SDK 2.0.0` PH2 Screwdriver Driving & Real-Robot E2E Chain

Upgraded real-robot-ready package for **fixed-wrist (`nu = 20`) in-hand PH2 Phillips screwdriver driving** and the full **Pick up flat screwdriver -> In-hand reorient -> Screw-in-slot engage -> Twist/drive screw** real-robot orchestrator.

## Key Real-Robot Standards
- **Hand & SDK**: Official `AGIMani/hand-models` **`A3.2_v1.2`** (`palm_link` wrist-flange origin, `24` convex hulls/hand, 5 documented `KNUCKLE_CARRIER_EXCLUDES`, `gravcomp = 1.0` on hand links only, full gravity on free 6-DoF screwdriver, zero welds) + **`AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`)** via read-only [`a32_knob_sim2real/hand_v12.py`](../a32_knob_sim2real/hand_v12.py) and [`a32_knob_sim2real/sdk_v2.py`](../a32_knob_sim2real/sdk_v2.py). Zero legacy `1204` or `robot_sim` dependencies.
- **2×2 Matrix**: Separate `left` and `right` CW-tightening policies (chirality-guarded, never mirrored) × `no_tactile` (`152D` 100% pure proprioception Actor) and `with_tactile` (`188D` = `152D` + `36D` shared SDK 2.0.0 `kFunTouchData 0x04` 6-slot skin tactile proxy from [`a32_knob_sim2real/tactile_proxy.py`](../a32_knob_sim2real/tactile_proxy.py); strictly NOT `setTouchIqFeed` CAN `0x212`).
- **Strong Multi-Size Screwdriver DR**: Handle diameter `0.75–1.30×`, handle length `0.80–1.25×`, shaft diameter `0.75–1.35×`, shaft length `0.75–1.35×`, mass `0.040–0.125 kg` (`<= 4.0 N` grip-budget backed), CoM offset, separate handle/shaft friction, screw thread torque DR, PD `±25%`, latency, and blind OOD `small`/`nominal`/`large` eval buckets.

## Proven Two-Stage Recipe (Closed-Loop Reference -> Residual RL)
**CRITICAL**: Do **NOT** train PH2 screwdriver driving from scratch around a static `q_home20` posture — without a periodic cyclic gait prior, RL collapses into early contact-loss / zero-touch suicide. Always follow the proven `run_v3_robust` two-stage recipe on `A3.2_v1.2`:
1. **Stage 1 — Verified Closed-Loop Periodic Reference (`scene_ph2.py` -> `cyclic_gait.py`)**: Fit symmetric overhead grasps for `left` and `right` (`A3.2_v1.2` `palm_link` offset `[-13.525, -4.010, +3.999] mm` from legacy `1204`, XZ-mirrored for `right`), then run `python -m a32_ph2_screwdriver.cyclic_gait --scene-meta <scene_meta.json>` to generate and open-loop-verify `reference_cycle.npz` (`seat_cmds`, `c0_cmds`, `cycle_cmds`) using chiral-safe CW reset order (`ring->middle->index->thumb` on `left`; `index->middle->ring->thumb` on `right`) with `nu=20` fixed wrist and zero SDK 2.0.0 violations.
2. **Stage 2 — Zero-Init Residual Asymmetric PPO (`rl_env_ph2.py` -> `train_ph2_ppo.py`)**: Add bounded smooth residual actions (`±0.35 rad`, `alpha=0.65`, `action_net` zero-initialized, `log_std_init=-1.75`) onto `q_ref(step)` with a 20-step smooth seating blend from `q_init` (seating rotation excluded from progress, `contact_loss` paused during seating), non-suicidal `STEP_COST (0.025)` + turn-gated OOD scoring, and progressive DR (`0.0 -> 0.35 -> 0.70 -> 1.00`) on CPU-only `--gres=none`.

## Key Modules

| File | Role |
| :--- | :--- |
| `scene_ph2.py` | Official `A3.2_v1.2` (`left` & `right`) fixed-wrist scene builder, multi-size `ToolGeometrySpec`, symmetric overhead grasp fitter, and knuckle-carrier sweep audit |
| `cyclic_gait.py` | Closed-loop cylindrical-coordinate Jacobian controller (`CylindricalGaitController`) and `build_and_verify_v12_reference()` generating & verifying periodic `reference_cycle.npz` for `left` & `right` hands |
| `env_ph2.py` | Newton 1.9 / `SolverMuJoCo` CPU physics env with runtime multi-size scaling, zero-penetration reset polish, 6-slot skin tactile extraction, and cam-out/tip-slip telemetry |
| `rl_env_ph2.py` / `rl_worker_ph2.py` | Asymmetric Actor-Critic Residual RL core (`PH2ReferenceTrajectory` + 20-step seating blend, `152D`/`188D` Actor, `56D` privileged Critic, shared 36D `tactile_proxy`), non-suicidal monotonic anti-reward-hacking tracker, and binary-IPC Newton worker |
| `train_ph2_ppo.py` | CPU-default zero-init Residual Asymmetric PPO trainer (`--device cpu`), CPU `run_smoke()`, `0.0` privilege leakage verifier, `< 1e-6` pure-NumPy Actor exporter, turn-gated OOD scoring, atomic `reference_cycle.npz` promotion, and qualified 2×2 bundle export |
| `deploy_real_screwdriver.py` | Zero-PyTorch/zero-MuJoCo 50 Hz `SDK 2.0.0` standalone deployer (`--dry-run`, `--preflight`, `--align-only`, `--live --confirm-hardware`): `A3HandTransportBridge` USB/TCP (`5001`), dual arm backends (`--arm-backend none|tianji`), 3-point board calibration, mandatory `0.350 m` flange floor, SOP 3.6 telemetry RX drain, `A32RealCompliantProfile` (`DEFAULT_PH2_COMPLIANT_GUARD` -> SDK `2.0.0`), Tier 1/2/3 & manual pre-placement confirmation gates, `SIGINT`/`SIGTERM` idempotent E-stop & JSON audit log |
| `tianji_ph2_scene.py` | Column side-mounted (`z = 1.23 m`, `100 mm` center column + ground footplate + grounded `z_top = 0.750 m` tabletop) 27-DoF Tianji MARVIN M6-S + 6-piece adapter + `A3.2_v1.2` + PH2 screwdriver + M4 screw MJCF builder & 7-DoF IK verifier (`min_board_flange_z_m = 0.350 m`) |
| `run_tianji_ph2_demos.py` / `render_tianji_ph2_video.py` | 27-DoF Tianji + PH2 `2×2` closed-loop evaluator (`<= 4.0 N` compliant guard via `a32_knob_sim2real.compliant_force_guard`, nominal + strong DR + OOD buckets) & parallel 0-GPU 1.0× OSMesa 1280×720 HD renderer |
| `deploy_real_e2e_chain.py` | Full 4-stage E2E real-robot orchestrator (`Pickup/Reorient -> Arm Slot Engage -> Drive Screw -> Safe Release`) compatible with real `a32_screwdriver_reorient` bundles, versioned handoff contract JSON, and `--dry-run` |
| `run_v12_{verify_cpu,smoke_cpu,train_cpu}.sbatch` | CPU-only (`--gres=none`, `--device cpu`) verification, 2×2 smoke, and training Slurm templates (`flock`-protected scene setup) |

## Tianji MARVIN M6-S (Column Side-Mount) + `A3.2_v1.2` + PH2 Screwdriver `2×2` (`<= 4.0 N`)

All 4 cells (`left/right × no_tactile 152D / with_tactile 188D`) run closed-loop on the exact `AGIMani/robot-sim-platform` column side-mounted 27-DoF assembly (`100 mm` center column + ground footplate + `z = 1.23 m` side shoulders + `z_top = 0.750 m` grounded workbench + 6-piece flange adapter + `A3.2_v1.2` hand) with real-hardware-deployable compliant force guard (`DEFAULT_PH2_COMPLIANT_GUARD` in `a32_knob_sim2real/compliant_force_guard.py`, strictly onboard motor encoders, zero physics/friction/`solref` tampering, `0.0` privileged leakage). All `100.0% ≤ 4.0 N` (`Max 2.61–3.82 N`) figures below are **50 Hz control-step** measurements; **500 Hz physical substep** peaks & `≤ 4.0 N` compliance (`99.82–99.97%`) are reported alongside:

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4">
        <img src="../docs/media/tianji_a32_v12_ph2_left_no_tactile.gif" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 + PH2 Screwdriver Left no_tactile (152D)" width="100%"/>
      </a>
      <br/>
      <sub><b>Tianji + PH2 — Left <code>no_tactile</code> (152D, Tier 1)</b><br/>Column Side-Mount (<code>z=1.23 m</code>) → Locked-Wrist PH2 Driving (<code>+2.00</code> turns, <code>100.0% ≤ 4.0 N</code> @ 50 Hz, <code>Max 2.95 N</code>, <code>0.000 N</code> col) → Vertical Arm Retract — click preview for 1.0× 1280×720 HD MP4</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0">
        <img src="../docs/media/tianji_a32_v12_ph2_2x2_showcase.png" alt="Column Side-Mounted Tianji MARVIN M6-S + A3.2_v1.2 + PH2 Screwdriver 2x2 Showcase" width="100%"/>
      </a>
      <br/>
      <sub><b>Tianji + PH2 2×2 Matrix Visual Comparison</b><br/>All 4 cells (<code>left/right × no_tactile/with_tactile</code>) achieve <code>100%</code> pass, <code>100.0% ≤ 4.0 N</code> @ 50 Hz (<code>Max 2.61–3.82 N</code>; <code>99.82–99.96%</code> @ 500 Hz), and <code>0.000 N</code> unwanted collision — click for <a href="https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0">Release <code>v0.5.0</code></a></sub>
    </td>
  </tr>
</table>

> **Full-HD `1280×720` 1.0× Real-Time MP4 Videos ([Release `v0.5.0`](https://github.com/Yinshaoo/dexterous-screwing/releases/tag/v0.5.0))**:
> - **Left `no_tactile` (`152D`, Tier 1)**: [`01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/01_tianji_a32_v12_ph2_left_no_tactile_1x.mp4)
> - **Left `with_tactile` (`188D`)**: [`02_tianji_a32_v12_ph2_left_with_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/02_tianji_a32_v12_ph2_left_with_tactile_1x.mp4)
> - **Right `no_tactile` (`152D`)**: [`03_tianji_a32_v12_ph2_right_no_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/03_tianji_a32_v12_ph2_right_no_tactile_1x.mp4)
> - **Right `with_tactile` (`188D`)**: [`04_tianji_a32_v12_ph2_right_with_tactile_1x.mp4`](https://github.com/Yinshaoo/dexterous-screwing/releases/download/v0.5.0/04_tianji_a32_v12_ph2_right_with_tactile_1x.mp4)

| 27-DoF Tianji + PH2 Cell (`SDK 2.0.0`) | Nominal 50 Hz (`2.0` Turns) | Nominal 500 Hz Substep Max (`<=4N %`) | Strong DR 50 Hz (`0.78×` Fric, `1.80×` Thread) | Max Unwanted Col | Max Wrist Drift | Min Joint / J6–J7 Margin | Engage IK Err *(Clear)* |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Left `no_tactile` (`152D`)** *(Tier 1)* | **PASS (`2.001 t`)** · **100.0% `≤ 4.0 N`** (`Max 2.95 N`, `P99 2.30 N`, `P90 1.30 N`) | `5.143 N` (`99.94%`, `P99 3.16 N`) | **PASS (`2.003 t`)** · **100.0% `≤ 4.0 N`** (`Max 3.05 N`, `500 Hz 4.19 N / 99.96%`) | **0.000 N** | `0.109 mm` | `23.9° / 46.8°` | `0.004 mm / 0.001°` *(`0.009 mm / 0.002°`)* |
| **Left `with_tactile` (`188D`)** | **PASS (`2.004 t`)** · **100.0% `≤ 4.0 N`** (`Max 3.82 N`, `P99 2.85 N`, `P90 1.74 N`) | `4.195 N` (`99.82%`, `P99 3.51 N`) | **PASS (`2.003 t`)** · **100.0% `≤ 4.0 N`** (`Max 3.20 N`, `500 Hz 4.27 N / 99.86%`) | **0.000 N** | `0.068 mm` | `23.9° / 46.8°` | `0.004 mm / 0.001°` *(`0.009 mm / 0.002°`)* |
| **Right `no_tactile` (`152D`)** | **PASS (`2.000 t`)** · **100.0% `≤ 4.0 N`** (`Max 2.61 N`, `P99 1.49 N`, `P90 0.98 N`) | `9.058 N` (`99.96%`, `P99 2.72 N`) | **PASS (`2.006 t`)** · **100.0% `≤ 4.0 N`** (`Max 3.56 N`, `500 Hz 4.61 N / 99.90%`) | **0.000 N** | `0.035 mm` | `30.1° / 33.1°` | `0.012 mm / 0.001°` *(`0.005 mm / 0.0015°`)* |
| **Right `with_tactile` (`188D`)** | **PASS (`2.000 t`)** · **100.0% `≤ 4.0 N`** (`Max 3.12 N`, `P99 2.22 N`, `P90 1.52 N`) | `4.231 N` (`99.96%`, `P99 2.71 N`) | **PASS (`2.004 t`)** · **100.0% `≤ 4.0 N`** (`Max 3.29 N`, `500 Hz 4.27 N / 99.97%`) | **0.000 N** | `0.111 mm` | `30.1° / 33.1°` | `0.012 mm / 0.001°` *(`0.005 mm / 0.0015°`)* |

- **Physical Floor Trade-Off on Extreme OOD Tool Sizes (`small`/`large`)**: Under the strict `f_eff_n = 1.20` (`0.027–0.102 Nm`) lever-arm torque cap, 2/4 `small` (`0.78×`, `44 g`) routes succeed at `100.0% ≤ 4.0 N`, while `large` (`1.28×` diam / `1.32×` len, `118 g`) remains `<= 2.94 N` (`100%`) but cannot sustain holding torque during 3-finger reset transitions (`0.05–0.10 turns`) — reflecting the physical static-friction holding floor of a `118 g` wide-diameter tool under a `< 0.10 Nm` cap.
- **Dynamic Tool-Length Flange Floor (`0.350 m`)**: `TianjiWorkspaceBounds.for_tool(tool_length_m=0.205, fixture_height_m=0.060, grip_overlap_m=0.055)` enforces `z_flange >= 0.350 m` above the tabletop (vs `0.140 m` for bare-hand knob screwing) across `preflight_real_deploy.py --task ph2_screwdriver`, `deploy_real_screwdriver.py --live`, and `tianji_ph2_scene.py`.

## Live Real-Hardware Closed-Loop (`deploy_real_screwdriver.py --live`) & SDK `2.0.0` Force Mapping

`deploy_real_screwdriver.py` provides the complete 50 Hz real-hardware control loop (zero PyTorch / zero MuJoCo) over `A3HandTransportBridge` (USB `/dev/ttyACM*` or Ethernet TCP `5001`) with dual arm backends (`--arm-backend none` fixed bench or `--arm-backend tianji` MARVIN M6-S):

- **Mandatory Safety Interlocks**: FUN `0x01` handshake (`proto_major == 1`, `app_major == 1`, exact `hand_side` match), dual board-frame AND physical world tabletop `>= 0.350 m` flange floor (`world_tabletop_z_m >= 0.750 m`, combined `>= 1.100 m`, shared `±15.0°` orientation cap) across `--preflight` (honoring `--calib-pt-c00/c30/c04`) and `--live` separating `--board-origin-xyz`/3-point calibration from `--target-screw-xyz` (full non-sampled FK check across every waypoint, even after 3-point calibration), pre-shaping empty-RX + zero-residual SOP 3.6 / final-tick drains requiring fresh forward-advancing `tick_ms` and two-phase causal `open_hand_and_verify()`, pre-connect & retroactive per-joint/per-frame sticky fault/over-current/444B/rollback latch in shared `hand_transport.py` (blocking `connect()`, `enable_all_self_motors()`, arm position mode, every arm move, and `zeroTouch()`), post-command fresh-frame requirement for tail & two-phase release, re-entrant `arm_lock` immediate-E-stop & bounded-lock background pre-placement + per-tick locked-arm health watchdogs (`state == 1` enforced across every planning/retract/trajectory read, `error == 0`, drift `<= 0.50°`), manual PH2 pre-placement confirmation gate (`--confirm-screwdriver-preplaced` + unconditional TTY `SEATED` prompt or audited `--non-interactive-confirm --preplace-operator-id`), Tier 2 (`--ack-right-hand-linkage --confirm-right-arm-unverified`) and Tier 3 (`--enable-tactile-live-calibration` + per-frame exact-timestamp gap-checked, peak-preserving & per-slot-fresh `zeroTouch()`) fail-closed gates, and fail-closed `BrokenPipeError`-safe mutually isolated in-place E-stop on stall/drop/fault/signal (`FUN 0x21` driver-off + MIT zero-vel/zero-iq hold + MARVIN `state=0`, honest split wire-stop flags, never blind-retracting a jammed tool) with atomic JSON audit logging.
- **Transparent `DEFAULT_PH2_COMPLIANT_GUARD` → SDK `2.0.0` Mapping (`A32RealCompliantProfile`)**:
  - **Enforced on wire at 50 Hz (`FUN 0x20` / `FUN 0x02`)**: exact simultaneous 3-interval feasible intersection of SDK `2.0.0` / URDF limits, smooth `tanh` encoder-deflection admittance (`e_cap = 0.092 rad` proximal, `0.054 rad` yaw/distal), and position slew cap (`1.80 rad/s` / `<= 2.063°/tick`, failing closed if infeasible), plus excess-velocity brake (`qd_cap = 0.35 rad/s`, `k_qd = 0.16 s`), strict `seat_blend_ramp_steps = 22`, zero MIT `vel/iq` feedforward, and per-frame lever-arm-scaled (`0.55–1.80 A`) + global (`1.80 A`) `FUN 0x02` current cutoff.
  - **Hardware / Protocol Boundary**: SDK `2.0.0` `FUN 0x20` carries ONLY `self_pos[18] + mit_pos[2] + mit_vel_ff[2] + mit_iq_ff[2]` (NO per-tick `kp`/`kd`, NO per-tick motor torque/current limit packet, and NO standalone force-control frame; 50 Hz host loop vs 2 kHz sim inner substep). Always bench-verify H7 firmware motor PD and current caps with a digital force gauge on one finger before touching the PH2 handle.

```bash
# Tier 1 Left no_tactile: Preflight -> --align-only -> --live
python3 -m a32_knob_sim2real.preflight_real_deploy \
  --bundle <PH2_BUNDLE> --fixed-scene-meta <PH2_SCENE_META> \
  --hand-side left --obs-modality no_tactile --task ph2_screwdriver --run-dry-run

python3 -m a32_ph2_screwdriver.deploy_real_screwdriver \
  --bundle-dir <PH2_BUNDLE> --fixed-scene-meta <PH2_SCENE_META> \
  --hand-side left --obs-modality no_tactile \
  --arm-backend tianji --arm-ip <MARVIN_IP> --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --hand-transport usb --hand-usb /dev/ttyACM0 \
  --min-board-flange-z-m 0.350 --align-only --confirm-hardware

python3 -m a32_ph2_screwdriver.deploy_real_screwdriver \
  --bundle-dir <PH2_BUNDLE> --fixed-scene-meta <PH2_SCENE_META> \
  --hand-side left --obs-modality no_tactile \
  --arm-backend tianji --arm-ip <MARVIN_IP> --tianji-sdk-root "$TIANJI_SDK_ROOT" \
  --hand-transport usb --hand-usb /dev/ttyACM0 \
  --min-board-flange-z-m 0.350 --retract-z-m 0.055 --seconds 12.0 \
  --live --confirm-hardware --confirm-screwdriver-preplaced --audit-log /tmp/ph2_live_audit.json
```


## V5.4b Low-Grip Big-Stroke & V5.5 0-GPU Pure-CPU Residual RL (`v5p5_residual_rl/`)

> **Status: Simulation-Verified Only (`SIM_VERIFIED_ONLY_NOT_DEPLOYED_TO_THOR`)** — V5.5 has **NOT** been deployed to physical Thor hardware yet.

[`a32_ph2_screwdriver/v5p5_residual_rl/`](v5p5_residual_rl/) packages the 0-GPU pure-CPU (`CUDA_VISIBLE_DEVICES=""`, `--gres=none`) residual RL stack trained atop the locked V5.4b Deli `DL260002B` low-grip (`mean_z = 155.79 mm`) big-stroke open-loop reference:

- **Physics Ruler**: M4x0.7 self-locking thread (`k_lock = 3.70e-4 N·m/N`, `0/-1/-3/-5 N -> 0.000 rad/s`), Thor 2-pole cascaded EMA filter (`beta = 0.60, slew = 4.1 rad/s, accel = 125.0 rad/s²`, pinky `1.0 s` ease-in, `j16 >= 8.5°`), Thor Z-descent follower (`0.14 mm/s, f_pause = 1.30 N`), `geom_priority = 0`, region-selective `visual_1` soft-pad friction, and `0.0` privileged leakage (`< 1e-6` pure-NumPy parity).
- **Champion (`A0_final`, `152D -> 20D` Thor 8790 interface-compatible)**: `26.91 / 26.91 RPM` (`mu=1.6/1.1`, 30 s, `+119%` vs `V5.4b_Mid_OL` `12.29 RPM`), `0.000 N` non-distal, `0/0%` Thor filter clip, `f4_mean = 1.18 N` (`22.8 RPM/N`), `fzUp = 0.021 N`, `maxTilt = 1.87°`, `DR-20 13/20 (65%)`, `Push/Jam-10 6/10 (60%, 0.05 s recovery)`, `Real Fluted-8 8/8 @ 24.51 RPM`, `15/30 mNm 23.39/18.73 RPM`, `Ecc-12 12/12`. Full metadata & external weight SHA-256s live in [`champion_manifest.json`](v5p5_residual_rl/champion_manifest.json).
- **Honest Caveats**: `R_pad = 82.1%` (Thumb curved lateral `visual_1` flank with `0%` dorsal nail shell + Ring radial-palmar rim), hairline `clr = -0.021 mm` (`index_middle <-> middle_middle`; `A0_best` keeps `+0.022 mm`), 30 s final Z-follower lag `overZ = -7.22 mm` (`2.21 mm` descent vs `9.43 mm` screw advance; avoids steady-state over-descent while transient contact loads still require hardware force monitoring; bench-validate tuning `z_descent_max_vel_mm_s` toward **`~0.30 mm/s`** before any future real Thor deployment at `26+ RPM`), and pre-deployment alignment must verify the 1-tick (20 ms) queued-action delay semantic between `v5p5_env.py` / `eval_v5p5_harvest.py` and `deploy_real_screwdriver.py`.

```bash
# 0-GPU unit tests (M4 self-lock, 152D/195D 0.0 leakage, <1e-6 NumPy parity, repo hygiene)
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v tests/test_v5p5_residual_rl.py

# 0-GPU 2 kHz harvest benchmark against external $DATA_ROOT artifacts
CUDA_VISIBLE_DEVICES="" DEX_DATA_ROOT=<DATA_DIR> python3 -m a32_ph2_screwdriver.v5p5_residual_rl.eval_v5p5_harvest
```

## Full Specification & Gap Audit
See [docs/demos/ph2-screwdriver-and-e2e-chain.md](../docs/demos/ph2-screwdriver-and-e2e-chain.md) and [docs/tianji-real-hardware-deploy.md](../docs/tianji-real-hardware-deploy.md).
