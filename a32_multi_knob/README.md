# `a32_multi_knob`: Real-Robot-Ready Sequential Multi-Screw Board (`A3.2_v1.2` + `SDK 2.0.0`, 2×2 Matrix)

Canonical sequential multi-screw package for the 4×5 (20-knob) birch board, upgraded to official **`AGIMani/hand-models` `A3.2_v1.2`** (`left` & `right`, 24 convex hulls/hand, `palm_link` origin) + **`AGIMani/a3.2_cpp_sdk_v2` `SDK 2.0.0`** (`v2.0.0-docs-r3`) with mandatory **2×2 matrix** (`left/right × no_tactile/with_tactile`).

## Real-Robot-Ready `v1.2` Stack (Zero Legacy `1204` / Zero `robot_sim` Dependency)
- `scene_multi_v12.py`: Builds strictly `A3.2_v1.2` (`left` & `right`) fixed-wrist tightening (`nu == 20`, 1 active knob + 8 neighbor obstacles) and 4×5 sequential board scenes (`0/200` false knuckle hits, wide collision-free `q_start`).
- `tactile_proxy_v2.py`: Pure-NumPy 6-slot skin tactile proxy aligned strictly to `SDK 2.0.0` `kFunTouchData (0x04)` / `touch()` / `zeroTouch()` (NOT `setTouchIqFeed` CAN `0x212`) with heavy DR and `NaN -> 0.0` + valid mask.
- `gait_math_v12.py`: Shared 2×2 observation builder (`197D` `no_tactile`, `233D` `with_tactile`), pure-proprioception bottom-out/stall detector (`ProprioceptiveStallDetector` + 3-finger synchronous CW torque probe, zero `screw_z` oracle), and bounded quintic arm-flange indexing contract (`ScrewBoardWaypoint`, `plan_bounded_quintic_transit`).
- `env_multi_v12.py` / `build_tripod_gait_v12.py` / `verify_scene_v12.py`: Newton 1.9 `SolverMuJoCo` CPU core with full DR (`±5 mm` XY, pitch `±15%`, radius `±8%`, head/board height, friction, thread torque `0.5–15 mNm`, PD `±25%`), side-specific CW tripod gait builder, and negative-control / stall-trigger verifier.
- `rl_worker_v12.py` / `train_multi_screw_ppo.py`: Asymmetric PPO (`no_tactile` `197D/245D`, `with_tactile` `233D/281D`), monotonic HWM anti-cheat rewards, `<= 4.0 N` barrier, file-backed worker `stderr.log`, immutable `code_snapshot/`, `0.0` privilege leakage, `< 1e-6` NumPy/PyTorch parity, and atomic 2×2 bundle export.
- `deploy_real_multi_screw.py`: Standalone zero-PyTorch / zero-MuJoCo `SDK 2.0.0` sequential state machine with bounded arm-handoff interlocks (`hardware_confirm_hook` + `--dry-run`), strict `rad_to_sdk2_deg(strict=True)`, bundle side/modality mismatch rejection, safe-release ramp, and E-stop/over-current abort.
- `run_smoke_gpu.sbatch` / `run_train_gpu.sbatch`: Slurm templates parameterized by `HAND_SIDE={left,right}` and `OBS_MODALITY={no_tactile,with_tactile}`.

See full design, legacy audit gap table, and CPU verification metrics in [docs/demos/multi-screw-sequential.md](../docs/demos/multi-screw-sequential.md).
