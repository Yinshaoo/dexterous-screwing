# `a32_ph2_screwdriver` — A3.2 左手 + PH2 自由螺丝刀连续旋拧与残差强化学习

本目录实现基于 **`tsensei_v3_2_20d_1204` 左手 + Newton/MuJoCo (`platform-migration`) + 原尺寸 PH2 十字槽自由 6DoF 螺丝刀** 的完整连续旋拧与强鲁棒残差 PPO 流水线。

## 核心设计原则
- **真实接触物理**：螺丝刀为自由 6DoF 刚体，0 激活 weld，0 工具/螺丝执行器；保留原始 A3.2 URDF 网格、惯量、自碰撞与机械限位；手腕仅允许 1-DoF 纯轴向 `Z` 随动（严禁腕部偏航 `wrist_yaw`，静态 XY 安装误差完全由手指自适配）。
- **周期参考 + 全回合残差控制**：从已验证的 55 周期参考轨迹（`24846`, `+4.05` 圈）提取 79 步标准周期参考；残差 PPO 从 `initial_seat` 第 0 步即介入控制（132D 非特权本体 + 掌心系三轴指尖触觉观测，20D 平滑手指关节残差 `±0.28 rad`），同时严格排除落座期转角不计入进度奖励，失败触发正向进度全额撤回。
- **双环境隔离通信**：Newton 物理工作进程运行于 `/data/shared/yinsh/dexterous-screwing/platform-migration/env-ae4adf9-mjcf/bin/python`（Python 3.12 + Newton 1.9 + MuJoCo 4.1），SB3 PPO 学习器与 OSMesa 渲染运行于 `/data/shared/yinsh/dexterous-screwing/envs/rl/bin/python`（Python 3.10 + PyTorch 2.5.1 + SB3 2.7.0），全部计算在 `TenseiNode1` 经 Slurm 调度执行。

## 目录结构

| 文件 | 作用 |
|---|---|
| `prepare_ph2_assets.py` | 只读复制经哈希校验的 PH2 螺丝刀/螺丝 CAD 并生成 25 块零重叠凸分解碰撞壳 |
| `scene_ph2.py` | 构建 A3.2 + PH2 MJCF 场景与 16° 俯视零穿透初始抓握 (`fit_overhead_grasp`) |
| `env_ph2.py` | Newton `SolverMuJoCo` CPU 环境封装（物理契约断言、纯 XY 外推力 `body_f` 注入） |
| `verify_scene.py` | 场景物理契约、单次纯偶拨转与断刀头负对照审计 |
| `cyclic_gait.py` / `run_continuous_ph2.py` | 柱面雅可比极限环步态控制器与 55 周期参考轨迹生成、回放及负对照 |
| `extract_reference.py` | 从 `24846` 提取 27 周期平均的标准 79 步周期参考轨迹 (`reference_cycle.npz`) |
| `residual_worker.py` | 132D 非特权域随机化残差 RL 物理工作进程（含外张间隙梯度退指、传感噪声、侧推脉冲与持续侧拉） |
| `verify_residual_env.py` | 残差环境契约、零初始穿透、初偏航同步与侧推力响应校验 |
| `train_residual_ppo.py` | 多进程向量化 SB3 残差 PPO 统一入口（支持 `--mode baseline \| smoke \| train \| eval`） |
| `render_ph2_video.py` | 1.0x 原速多视角（主视角 + 手柄特写 + 螺槽微距 + 双表盘/指力 HUD）OSMesa 并行渲染器 |
| `render_comparison_video.py` | 1.0x 原速同种子左右对照（开环基线 vs 残差 PPO）OSMesa 并行渲染器 |
| `run_cpu.sbatch` / `run_render_cpu.sbatch` | 场景构建、参考轨迹与单路视频 Slurm 提交脚本 |
| `run_residual_rl.sbatch` | 残差 PPO 基线、smoke、多核训练与独立审计 Slurm 提交脚本 |
| `render_residual_videos.sbatch` | 残差对照视频与 50 s 扰动耐力视频一键 1.0x 渲染脚本 |

## 复现命令（TenseiNode1 / Slurm）

```bash
cd /home/yinsh/code/dexterous-screwing

# 1. PPO 更新与保存/恢复 smoke 校验（必跑前置）
sbatch --cpus-per-task=16 --mem=48G --time=00:06:00 a32_ph2_screwdriver/run_residual_rl.sbatch \
  --mode smoke --out-dir /data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl/run_v3_robust \
  --n-envs 8 --horizon 750 --residual-max 0.28 --init-log-std -1.5

# 2. 32 核并行强鲁棒残差 PPO 训练（支持 --resume-model / --resume-vecnorm 分段续训）
sbatch --cpus-per-task=32 --mem=80G --time=00:40:00 a32_ph2_screwdriver/run_residual_rl.sbatch \
  --mode train --out-dir /data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train \
  --dr-stages "0.0:0.85,0.25:1.15,0.65:1.45" --n-envs 32 --horizon 750 --total-timesteps 393216 \
  --eval-every 65536 --n-steps 256 --batch-size 512 --n-epochs 8 --lr-start 3e-4 --lr-end 3e-5 \
  --init-log-std -1.75 --residual-max 0.28 --obs-noise 1.0 --sustained-load 1.0 --seed 2026

# 3. 16 核 5 套件留出评估 + 50 s 耐力 + 开环精确回放 + 负对照审计
sbatch --cpus-per-task=16 --mem=48G --time=00:18:00 a32_ph2_screwdriver/run_residual_rl.sbatch \
  --mode eval --out-dir /data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train \
  --n-envs 16 --horizon 750 --residual-max 0.28

# 4. 1.0x 原速左右对照与 50 s 扰动耐力视频渲染
sbatch a32_ph2_screwdriver/render_residual_videos.sbatch \
  /data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/final_eval
```

## 完整实验报告与最新产物
- 参考步态报告：[docs/a32-ph2-continuous-20261209.md](../docs/a32-ph2-continuous-20261209.md)
- 残差 PPO 报告（含 `Base vs v2 vs v3_robust` 完整对比与哈希）：[docs/a32-ph2-residual-rl-20261210.md](../docs/a32-ph2-residual-rl-20261210.md)
- 当前最优权重：`/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/best_model.zip` 与 `best_vecnorm.pkl`

> 仿真假设边界：手指 PD（`kp=6.0, kd=0.25`）、力矩上限（`0.6 Nm`）、速度上限（`2.8 rad/s`）、摩擦、工具质量与预啮合理想螺旋约束均为本任务显式仿真假设，不宣称硬件参数标定、真实螺纹牙面起扣或真机力矩已验证。
