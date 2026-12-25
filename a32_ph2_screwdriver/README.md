# `a32_ph2_screwdriver` — `A3.2_v1.2` + `SDK 2.0.0` PH2 Screwdriver Driving & Real-Robot E2E Chain

Upgraded real-robot-ready package for **fixed-wrist (`nu = 20`) in-hand PH2 Phillips screwdriver driving** and the full **Pick up flat screwdriver -> In-hand reorient -> Screw-in-slot engage -> Twist/drive screw** real-robot orchestrator.

## Key Real-Robot Standards
- **Hand & SDK**: Official `AGIMani/hand-models` **`A3.2_v1.2`** (`palm_link` wrist-flange origin, `24` convex hulls/hand, 5 documented `KNUCKLE_CARRIER_EXCLUDES`, `gravcomp = 1.0` on hand links only, full gravity on free 6-DoF screwdriver, zero welds) + **`AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`)** via read-only [`a32_knob_sim2real/hand_v12.py`](../a32_knob_sim2real/hand_v12.py) and [`a32_knob_sim2real/sdk_v2.py`](../a32_knob_sim2real/sdk_v2.py). Zero legacy `1204` or `robot_sim` dependencies.
- **2×2 Matrix**: Separate `left` and `right` CW-tightening policies (chirality-guarded, never mirrored) × `no_tactile` (`152D` 100% pure proprioception Actor) and `with_tactile` (`188D` = `152D` + `36D` shared SDK 2.0.0 `kFunTouchData 0x04` 6-slot skin tactile proxy from [`a32_knob_sim2real/tactile_proxy.py`](../a32_knob_sim2real/tactile_proxy.py); strictly NOT `setTouchIqFeed` CAN `0x212`).
- **Strong Multi-Size Screwdriver DR**: Handle diameter `0.75–1.30×`, handle length `0.80–1.25×`, shaft diameter `0.75–1.35×`, shaft length `0.75–1.35×`, mass `0.040–0.125 kg` (`<= 4.0 N` grip-budget backed), CoM offset, separate handle/shaft friction, screw thread torque DR, PD `±25%`, latency, and blind OOD `small`/`nominal`/`large` eval buckets.

## Key Modules

| File | Role |
| :--- | :--- |
| `scene_ph2.py` | Official `A3.2_v1.2` (`left` & `right`) fixed-wrist scene builder, multi-size `ToolGeometrySpec`, overhead grasp fitter, and knuckle-carrier sweep audit |
| `env_ph2.py` | Newton 1.9 / `SolverMuJoCo` CPU physics env with runtime multi-size scaling, zero-penetration reset polish, 6-slot skin tactile extraction, and cam-out/tip-slip telemetry |
| `rl_env_ph2.py` / `rl_worker_ph2.py` | Asymmetric Actor-Critic RL core (`152D`/`188D` Actor, `56D` privileged Critic, shared 36D `tactile_proxy`), monotonic anti-reward-hacking tracker (`<= 4.0 N` barrier + sustained over-force abort + NaN fail-closed), and binary-IPC Newton worker |
| `train_ph2_ppo.py` | CPU-default Asymmetric PPO trainer (`--device cpu`), CPU `run_smoke()`, `0.0` privilege leakage verifier, `< 1e-6` pure-NumPy Actor exporter, persistent worker stderr logs with leak-free cleanup, code snapshot, and OOD-qualified 2×2 bundle promotion |
| `deploy_real_screwdriver.py` | Zero-PyTorch/zero-MuJoCo 50 Hz `SDK 2.0.0` standalone deployer (`--hand-side`, `--obs-modality`, `--bundle-dir`, `--dry-run`, mismatch/`ccw_loosen`/NaN rejection, latched stall/drop/E-stop halt) |
| `deploy_real_e2e_chain.py` | Full 4-stage E2E real-robot orchestrator (`Pickup/Reorient -> Arm Slot Engage -> Drive Screw -> Safe Release`) compatible with real `a32_screwdriver_reorient` bundles, versioned handoff contract JSON, and `--dry-run` |
| `run_v12_{verify_cpu,smoke_cpu,train_cpu}.sbatch` | CPU-only (`--gres=none`, `--device cpu`) verification, 2×2 smoke, and training Slurm templates (`flock`-protected scene setup) |

## Full Specification & Gap Audit
See [docs/demos/ph2-screwdriver-and-e2e-chain.md](../docs/demos/ph2-screwdriver-and-e2e-chain.md).
