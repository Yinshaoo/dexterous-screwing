# `a32_multi_knob`: A3.2 4×5 (20-Knob) 3-Finger Cooperative Residual PPO & Multi-Knob Demo

独立实现 A3.2 左手（`tsensei_v3_2_20d_1204`）在 Newton 1.9 `SolverMuJoCo` 上对 **4×5 二十螺母木板**进行**三指协同残差强化学习旋拧 + 固定五次多项式移栽连续拧紧 4 颗螺母**的完整流水线。

## 模块结构
- `scene_multi.py`: 构建 `a32_train_neighborhood.xml`（1 活动 + 8 邻居）与 `a32_demo_4x5_board.xml`（4×5 = 20 颗花瓣螺母，4 颗活动 + 16 颗碰撞背景 + 3-DoF 零偏航笛卡尔手腕）。
- `env_multi.py`: Newton `SolverMuJoCo` 物理核心，逐指分解 CW 拧紧力矩 `finger_torque_nm[0..2]`，独立审计底板力与邻域碰撞力。
- `build_tripod_gait.py` / `gait_math.py`: 64 节点三指错相步态参考轨迹生成与开环物理验证。
- `rl_worker.py` / `train_coop_ppo.py`: 104D 平移不变观测 + 13D 残差三指协同 PPO（12D 关节残差 + 1D 步频调节），支持 1-GPU CUDA 冒烟、训练与 24 角度审计。
- `demo_worker.py` / `run_4knob_demo.py`: 4×5 木板连续 4 颗螺母顺序演示 + 固定五次多项式移栽 + 全段开环零误差复现验证。
- `render_demo_video.py`: 1.0x 原速 `1280×720 @ 25 fps` 双视角渲染（左 4×5 全局 + 右正前方跟随三指特写与 T/I/M 力矩实时条形图）。

详见项目文档：[docs/a32-multi-knob-4x5-demo-20261216.md](../docs/a32-multi-knob-4x5-demo-20261216.md)。
