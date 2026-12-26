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
| `deploy_real_screwdriver.py` | Zero-PyTorch/zero-MuJoCo 50 Hz `SDK 2.0.0` standalone deployer with fail-closed `reference_cycle.npz` SHA-256/chirality/SDK-limit validation and latched stall/drop/E-stop halt |
| `deploy_real_e2e_chain.py` | Full 4-stage E2E real-robot orchestrator (`Pickup/Reorient -> Arm Slot Engage -> Drive Screw -> Safe Release`) compatible with real `a32_screwdriver_reorient` bundles, versioned handoff contract JSON, and `--dry-run` |
| `run_v12_{verify_cpu,smoke_cpu,train_cpu}.sbatch` | CPU-only (`--gres=none`, `--device cpu`) verification, 2×2 smoke, and training Slurm templates (`flock`-protected scene setup) |

## Full Specification & Gap Audit
See [docs/demos/ph2-screwdriver-and-e2e-chain.md](../docs/demos/ph2-screwdriver-and-e2e-chain.md).
