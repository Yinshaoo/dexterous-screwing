# Repository Map (`dexterous-screwing`)

Compact single-page index for orientation before reading or modifying code. Always start here plus `git status`, then open only the files needed for your task.

---

## 1. Core Packages

| Package | Task & Control Regime | Key Modules & Entrypoints | Status |
| :--- | :--- | :--- | :--- |
| [`a32_knob_sim2real/`](../a32_knob_sim2real/) | **Sim-to-Real Single Star Knob (`≤ 4.0 N`)**<br>100% fixed wrist (`nu=20`), `197D` pure-proprioception Actor (`240D` privileged Critic) + shared `2×2` dual-modality contract (`no_tactile` / `with_tactile`), **`A3.2_v1.2` (left & right, 24 hulls) + SDK `2.0.0`** + legacy `1204` compat | `hand_v12.py` (standalone `A3.2_v1.2` + `1204` loader, zero `robot_sim` dep)<br>`sdk_v2.py` (SDK `2.0.0` deg/limits + chirality guard + dual `left/`+`right/` bundle)<br>`tactile_proxy.py` (shared 6-slot `kFunTouchData 0x04` tactile DR, `TouchSlot` decoder & `2×2` modality contract)<br>`scene_sim2real.py` (left/right fixed-wrist scene & IK fit)<br>`build_gentle_gait.py` (64-knot CW tripod ref)<br>`gait_math.py` (shared 197D obs & target math)<br>`env_sim2real.py` / `rl_worker.py` (Newton worker)<br>`asym_ppo.py` / `train_sim2real_ppo.py` (PPO + dual-bundle export)<br>`eval_sim2real.py` / `verify_sim2real.py` (84-ep cert & contract)<br>`deploy_real_hand.py` / `deploy_example.py` (pure-NumPy 50 Hz SDK `2.0.0`)<br>`render_sim2real_video.py` (OSMesa dual-view renderer)<br>`run_{build_verify,smoke_gpu,train_gpu,polish_gpu,cert_render}.sbatch` | **Primary hardware-ready demo** (`v0.4.0` `1204` certified `84/84`; `A3.2_v1.2` left+right & SDK `2.0.0` active) |
| [`a32_multi_knob/`](../a32_multi_knob/) | **4×5 (20-Knob) Sequential Board Assembly**<br>Staggered 3-finger IK gait + 13D residual PPO (`104D` obs) + 3-DoF zero-yaw Cartesian transit | `scene_multi.py` / `verify_scene.py` / `verify_all20_scene.py`<br>`build_tripod_gait.py` / `gait_math.py`<br>`env_multi.py` / `rl_worker.py` / `train_coop_ppo.py`<br>`demo_worker.py` / `run_4knob_demo.py` (4-knob & all-20 runner)<br>`render_demo_video.py` / `render_static_audit.py`<br>`run_{smoke_gpu,train_gpu,train_fast_gpu,demo_render,all20_demo}.sbatch` | **Certified** (`20/20` knobs @ `101.9 RPM`, Release `v0.3.0`) |
| [`a32_knob_board/`](../a32_knob_board/) | **High-Speed Single 25 mm Star Knob**<br>Direct 12D tripod finger-velocity PPO (`96D` obs) + 1-DoF axial `wrist_z` | `scene_knob.py` / `verify_scene.py` / `render_static_audit.py`<br>`env_knob.py` / `rl_worker.py` / `train_knob_ppo.py`<br>`render_knob_video.py`<br>`run_{smoke_gpu,train_gpu}.sbatch` | **Certified** (`108.0 RPM` 12/12, Release `v0.3.0`) |
| [`a32_ph2_screwdriver/`](../a32_ph2_screwdriver/) | **Free 6-DoF PH2 Screwdriver**<br>55-cycle reference gait + 132D residual PPO (`20D` finger residual, 1-DoF axial `wrist_z`) | `prepare_ph2_assets.py` / `scene_ph2.py` / `env_ph2.py`<br>`cyclic_gait.py` / `run_continuous_ph2.py` / `extract_reference.py`<br>`residual_worker.py` / `train_residual_ppo.py`<br>`verify_scene.py` / `verify_residual_env.py`<br>`render_ph2_video.py` / `render_comparison_video.py`<br>`run_{cpu,render_cpu,residual_rl}.sbatch`, `render_residual_videos.sbatch` | **Certified** (`68/68` DR1.0–1.5, Release `v0.3.0`) |
| [`a32_screwdriver_reorient/`](../a32_screwdriver_reorient/) | **Demo 1: Flat PH2 Pickup → In-Hand Reorientation**<br>Stage 1 bounded lift (`wrist_z`, `wrist_pitch`, `wrist_yaw=0`) + Stage 2 fixed-wrist (`nu=20`) pivot to `a32_ph2_screwdriver` CW handoff; **`2×2` (`left`/`right` × `no_tactile` `148D` / `with_tactile` `172D`)**, 4-axis screwdriver geometry + mass/CoM/friction/tactile calibration DR, **`A3.2_v1.2` + SDK `2.0.0`** | `audit_feasibility.py` (PH2/v1.2 workspace, bistable CoM pivot & hygiene audit)<br>`scene_reorient.py` (Newton 1.9 / `SolverMuJoCo` left+right scene, continuous 4-axis tool geometry DR, OOD size buckets, 6-slot tactile proxy)<br>`env_reorient.py` / `rl_worker_reorient.py` (`148D`/`172D` Actor, `56D` Critic priv, tactile calibration DR, binary-IPC worker)<br>`train_reorient_ppo.py` (SB3 Asymmetric PPO, persistent stderr logs, `0.0` leakage check, `2×2` manifest export)<br>`deploy_real_reorient.py` (pure-NumPy 50 Hz SDK `2.0.0` deployer, modality/wrist/E-stop/right-hand guards & `TouchSlot` hook)<br>`verify_reorient.py` / `run_cpu_verify.sbatch`, `run_{smoke,train}_cpu.sbatch` (`--gres=none` CPU-only) | **Real-robot-ready stack & CPU `2×2` + DR verified** (CPU `2×2` training pending re-review) |
| [`a32_switch_bank/`](../a32_switch_bank/) | **Demo 2: Heterogeneous 5-Switch Mechanical Bank (`≤ 4.0 N`)**<br>100% fixed wrist (`nu=20`), `3×` toggle + rocker + push-button on `24 mm` pitch (`72 mm` span), passive spatial-tendon bistable detents (`1.5–3.2 N`), **`A3.2_v1.2` (left & right) + SDK `2.0.0`** | `scene_switch_bank.py` (Newton 1.9 / `SolverMuJoCo` left+right scene, pre-STEP CAD proxy, passive over-center detents)<br>`verify_switch_bank.py` / `run_cpu_verify.sbatch` (4 detent negative controls, `0/200` knuckle sweep, `0.0 mm` L/R mirror & SDK `2.0.0` verification) | **CPU scene/negative-control verified** (vendor STEP & RL/GPU pending) |

---

## 2. Repository Governance, Guard & Documentation

| Path | Role |
| :--- | :--- |
| [`README.md`](../README.md) | Public overview, benchmark table, inline GIF previews, and Release download links |
| [`pyproject.toml`](../pyproject.toml) | Package metadata and setuptools discovery (`a32_knob_sim2real`, `a32_multi_knob`, `a32_knob_board`, `a32_ph2_screwdriver`, `a32_screwdriver_reorient`, `a32_switch_bank`) |
| [`scripts/repo_guard.py`](../scripts/repo_guard.py) | Zero-dependency hygiene check (secrets/IPs, forbidden files, stale legacy paths, oversize binaries, Markdown links, Python syntax) |
| [`tests/test_v12_sdk200_dual_hand.py`](../tests/test_v12_sdk200_dual_hand.py) | CPU unit tests for `A3.2_v1.2` left/right symmetry, SDK `2.0.0` rotary limits/stroke kinematics, chirality guard & dual-hand bundle validation |
| [`tests/test_tactile_proxy.py`](../tests/test_tactile_proxy.py) | CPU unit tests for 6-slot SDK `2.0.0` `kFunTouchData 0x04` tactile proxy, DR bounds, NaN masking, dead-slot dropout, zero-leakage & `2×2` modality contract |
| [`tests/test_screwdriver_reorient.py`](../tests/test_screwdriver_reorient.py) | CPU unit tests for Demo 1 PH2 provenance, bistable CoM pivot, multi-size tool geometry DR + OOD buckets, tactile calibration DR & `NaN->0`, handoff gate, SDK `2.0.0` caps & chirality guard |
| [`tests/test_screwdriver_reorient_rl.py`](../tests/test_screwdriver_reorient_rl.py) | CPU RL contract tests for Demo 1 `2×2` (`left`/`right` × `no_tactile`/`with_tactile`) smoke & `deploy_real_reorient.py --dry-run`, stderr log-file redirect (no `PIPE`), tool-size zero leakage, safety/modality guards & `2×2` manifest |
| [`tests/test_switch_bank.py`](../tests/test_switch_bank.py) | CPU unit tests for Demo 2 bistable detent thresholds (`1.5–3.2 N`), `0.0 mm` left/right mirror symmetry, `0/200` knuckle sweep, SDK `2.0.0` compliance & pre-STEP provenance |
| [`docs/demos/screwdriver-inhand-reorient.md`](demos/screwdriver-inhand-reorient.md) | Public-safe Demo 1 design spec (flat PH2 pickup → fixed-wrist in-hand reorientation to operating grasp) |
| [`docs/demos/tactile-feedback-everyday-objects.md`](demos/tactile-feedback-everyday-objects.md) | Public-safe Demo 2 design spec (heterogeneous 5-switch mechanical bank #1, click ballpoint pen #2, BOM & servo-bandwidth gate) |
| [`docs/demos/multi-screw-sequential.md`](demos/multi-screw-sequential.md) | Real-robot-ready sequential multi-screw spec & audit (`a32_multi_knob/` `A3.2_v1.2` + `SDK 2.0.0`, 2×2 `left/right × no_tactile/with_tactile`, fixed-wrist `nu=20` + arm indexing) |
| [`docs/repo-map.md`](repo-map.md) | This compact full-repository index |
| [`docs/development-workflow.md`](development-workflow.md) | Context-loading workflow, artifact lifecycle, dual-track async review, and permanent `2×2` (`left/right × no_tactile/with_tactile`) policy standard |
| [`docs/media/`](media/) | Compact tracked README previews (`4` GIFs + `1` PNG, each `< 7 MB`) |
| `docs/a32-*.md` | Dated experiment & verification reports for the four core benchmarks |

---

## 3. Pinned Platform Dependency & Storage Boundary

### Hand Asset & Simulation Platform Dependency Split
- **`a32_knob_sim2real` (decoupled, `A3.2_v1.2` + `SDK 2.0.0` + dual left/right)**:
  - Uses standalone [`a32_knob_sim2real/hand_v12.py`](../a32_knob_sim2real/hand_v12.py) (zero dependency on `robot_sim.scenes.screwdriver`) and official **`AGIMani/hand-models` tag `A3.2_v1.2`** (`shell/A3.2_v1.2/urdf/{left,right}/urdf/hand.urdf`: wrist-flange origin `palm_link`, 24 convex collision hulls/hand), while retaining backwards compatibility with legacy `tsensei_v3_2_20d_1204` bundles.
  - Real-hardware commands target **`AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`)** via [`a32_knob_sim2real/sdk_v2.py`](../a32_knob_sim2real/sdk_v2.py) (`setJointAnglesDeg` in degrees, strict rotary caps `ThumbRoll [0, 119.75°]`, `ThumbFlex [0, 99.69°]`, yaw `±20.05°`, and dual `left/` + `right/` bundle retention with chirality guard) and shared [`a32_knob_sim2real/tactile_proxy.py`](../a32_knob_sim2real/tactile_proxy.py) (`no_tactile` pure proprioception vs `with_tactile` 6-slot `kFunTouchData 0x04 / touch() / zeroTouch()` skin tactile proxy, strictly separated from `setTouchIqFeed` CAN `0x212`).
- **`a32_multi_knob`, `a32_knob_board`, `a32_ph2_screwdriver` (pinned on `platform-ae4adf9` / `1204` pending migration/retrain)**:
  - Still run against pinned Newton 1.9 + MuJoCo 4.1 checkout `platform-ae4adf9` (`tsensei_v3_2_20d_1204` left hand) and import `robot_sim.scenes.screwdriver.{scene,grasp,simulation}`.
  - Upstream `AGIMani/robot-sim-platform` (`main@7695f28`) removed `src/robot_sim/scenes/screwdriver/` in commit `0c2ee2a` and still ships `tsensei_v3_2_20d_1204`; do NOT blindly bump `PYTHONPATH` for these three packages until they are migrated onto `hand_v12.py` and retrained.

### Code vs. External Artifact Boundary
- **Tracked in Git**: source code, `.sbatch` launch templates (supporting `${REPO_ROOT}` override), concise docs, and compact `docs/media/` README previews.
- **Outside Git (external shared data volume + GitHub Releases)**: Python virtual environments (dual-env split: physics worker Python 3.12 + Newton 1.9 vs. RL/render Python 3.10 + PyTorch/SB3), hand/tool CAD & meshes, generated scene XMLs, checkpoints (`.zip`, `.pkl`, `.npz`, `.pt`), rollout traces, full-HD `1.0x` MP4 videos, and batch scheduler logs.
- **Strictly Never Committed**: local machine rule files (`AGENTS.md`, `CLAUDE.md`), runtime logs (`MUJOCO_LOG.TXT`, `*.log`), credentials/tokens/IPs, or large binary weights/videos.
