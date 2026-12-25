# `a32_ph2_screwdriver` — `A3.2_v1.2` + `SDK 2.0.0` PH2 Screwdriver Driving & Real-Robot E2E Chain

Upgraded real-robot-ready package for **fixed-wrist (`nu = 20`) in-hand PH2 Phillips screwdriver driving** and the full **Pick up flat screwdriver -> In-hand reorient -> Screw-in-slot engage -> Twist/drive screw** real-robot orchestrator.

## Key Real-Robot Standards
- **Hand & SDK**: Official `AGIMani/hand-models` **`A3.2_v1.2`** (`palm_link` wrist-flange origin, `24` convex hulls/hand, 5 documented `KNUCKLE_CARRIER_EXCLUDES`, `gravcomp = 1.0` on hand links only, full gravity on free 6-DoF screwdriver, zero welds) + **`AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`)** via read-only [`a32_knob_sim2real/hand_v12.py`](../a32_knob_sim2real/hand_v12.py) and [`a32_knob_sim2real/sdk_v2.py`](../a32_knob_sim2real/sdk_v2.py). Zero legacy `1204` or `robot_sim` dependencies.
- **2×2 Matrix**: Separate `left` and `right` CW-tightening policies (chirality-guarded, never mirrored) × `no_tactile` (`152D` 100% pure proprioception Actor) and `with_tactile` (`176D` = `152D` + `24D` SDK 2.0.0 `kFunTouchData 0x04` 6-slot skin tactile proxy with heavy calibration DR; strictly NOT `setTouchIqFeed` CAN `0x212`).
- **Strong Multi-Size Screwdriver DR**: Handle diameter `0.75–1.30×`, handle length `0.80–1.25×`, shaft diameter `0.75–1.35×`, shaft length `0.75–1.35×`, mass `0.040–0.125 kg` (`<= 4.0 N` grip-budget backed), CoM offset, separate handle/shaft friction, screw thread torque DR, PD `±25%`, latency, and blind OOD `small`/`nominal`/`large` eval buckets.

## Key Modules

| File | Role |
| :--- | :--- |
| `scene_ph2.py` | Official `A3.2_v1.2` (`left` & `right`) fixed-wrist scene builder, multi-size `ToolGeometrySpec`, overhead grasp fitter, and knuckle-carrier sweep audit |
| `env_ph2.py` | Newton 1.9 / `SolverMuJoCo` CPU physics env with runtime multi-size scaling, zero-penetration reset polish, 6-slot skin tactile extraction, and cam-out/tip-slip telemetry |
| `tactile_proxy.py` | Pure-NumPy SDK 2.0.0 `kFunTouchData 0x04` 6-slot skin tactile encoder (`NaN -> 0.0` + `valid_mask`) and heavy calibration DR |
| `rl_env_ph2.py` / `rl_worker_ph2.py` | Asymmetric Actor-Critic RL core (`152D`/`176D` Actor, `56D` privileged Critic), monotonic anti-reward-hacking tracker (`<= 4.0 N` barrier + sustained over-force abort), and binary-IPC Newton worker |
| `train_ph2_ppo.py` | Asymmetric PPO trainer, CPU `run_smoke()`, `0.0` privilege leakage verifier, `< 1e-6` pure-NumPy Actor exporter, persistent worker stderr logs, code snapshot, and atomic 2×2 bundle exporter |
| `deploy_real_screwdriver.py` | Zero-PyTorch/zero-MuJoCo 50 Hz `SDK 2.0.0` standalone deployer (`--hand-side`, `--obs-modality`, `--bundle-dir`, `--dry-run`, mismatch rejection, stall/drop/E-stop/safe-release) |
| `deploy_real_e2e_chain.py` | Full 4-stage E2E real-robot orchestrator (`Pickup/Reorient -> Arm Slot Engage -> Drive Screw -> Safe Release`) with versioned handoff contract JSON and `--dry-run` |
| `run_v12_{verify_cpu,smoke_cpu,train_gpu}.sbatch` | CPU verification, CPU 2×2 smoke, and post-review GPU training Slurm templates |

## Full Specification & Gap Audit
See [docs/demos/ph2-screwdriver-and-e2e-chain.md](../docs/demos/ph2-screwdriver-and-e2e-chain.md).
