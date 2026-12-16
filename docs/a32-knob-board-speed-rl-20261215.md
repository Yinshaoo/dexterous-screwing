# A3.2 左手 + 大底板 25 mm 六瓣花瓣形手拧 M6 螺钉：Newton/MuJoCo 迁移与 1-GPU 高速 PPO 总结（2026-12-15）

## 1. 任务迁移与核心结论

将原有 [knob_board/](file:///home/yinsh/code/lyn-bolt-nut/knob_board/)（大块桦木底板 + 钢制螺纹镶套 + 25 mm 六瓣黑色花瓣形/星形手拧 M6 螺钉，旧手+MuJoCo 最佳 `m6-25-ppo-17752` 均速 `0.1383 圈/s`、平均仅拧 `8.92` 圈）完整迁移至当前主平台——**`tsensei_v3_2_20d_1204`（A3.2 左手 20-DoF）+ Newton 1.9 `SolverMuJoCo`（MuJoCo 4.1 原生椭圆接触）**，并在 1 张 `NVIDIA A100-SXM4-80GB` 上完成 `10.39M` 步高速强化学习训练（Slurm `29432`，独立包 [a32_knob_board/](file:///home/yinsh/code/lyn-bolt-nut/a32_knob_board/)）。

- **最优策略（`best-0010137600`）核心指标**：
  - **全 360° 12 角度验证集（每 30° 采样）**：**12 / 12（100%）** 在 `6.68 s` 内拧完满程 **`+12.03` 圈**（直抵钢镶套上方 1 mm），合格平均转速 **`1.8003 圈/s`（`108.02 RPM`）**，最差角度 **`1.7864 圈/s`（`107.18 RPM`）**，全程板面接触力 **`0.00 N`**，指腹占比 **`94.75%`**，切向力矩支持 **`95.73%`**。
  - **全 360° 24 个全新留出角度独立审计（每 15° 采样，Slurm `29694`）**：
    - **22 / 24（91.7%）** 完整拧满 `+12.0` 圈且全程板面接触力 `0.00 N`，完赛 22 角度均速 **`1.7948 圈/s`（`107.69 RPM`）**；
    - 其余 2 个互差精确 60° 瓣峰相位的角度（`288.7°`、`348.7°`）在起步 `0.14 s` 瞬时接触力达到 `78.1–83.3 N` 触发 `>60 N` 过力保护停机；将这 2 个角度按 `0.0` 计入全部 24 角度合格均值后，仍达 **`1.6453 圈/s`（`98.72 RPM`）**——是旧版 `m6-25-ppo-17752`（`0.1383 圈/s`）的 **`11.90×` 提速**（完赛角度提速 **`12.98×`**），且比旧版多拧入 **`+3.1` 圈**（`12.02` vs `8.92` 圈）！
    - 全部 24 角度最大板面力 **`0.00 N`**、最大螺距误差 **`0.158 mm`**、手腕绕轴偏航 **`9.46e-16°`（严格 `0.000°`）**、MuJoCo 数值警告 **`0`**。
  - **精确开环回放审计**：对视频展示角 `138.7°`（`seed=9009`）执行 337 步无策略开环回放，**`max_qpos_err = 0.0`、`max_turns_err = 0.0`**（`exact_match = True`）。

---

## 2. 模型、约束与显式仿真假设（遵循 `AGENTS.md`）

- **灵巧手**：`tsensei_v3_2_20d_1204` 左手原始 URDF 网格、惯量与机械限位完整保留；保留全部指甲壳与手部自碰撞，仅显式排除 A3.2 五指双轴 CMC/MCP 同位载体连杆隔开的 5 对内部关节壳体（记录于 [scene_meta.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/scene/scene_meta.json)）。
- **底板与花瓣螺钉（精确移植自 `knob_board/config-25mm.json` + `build.py`）**：
  - 桦木底板 `0.20 × 0.30 × 0.03 m`（程序生成 `birch.png` 纹理）+ 钢制螺纹镶套（`r=6.5 mm, h=1.0 mm`），均参与手部碰撞并逐步审计板面接触力。
  - 黑色树脂六瓣花瓣/星形手拧 M6 螺钉：外径 `25 mm`、瓣谷半径 `9.84375 mm`、头高 `11 mm`、30 块径向凸碰撞扇区保留 6 处瓣谷与侧壁；M6 粗牙螺纹外观（杆径 `6 mm`、长 `20 mm`、螺距 `1.0 mm`、初始旋入 `6 mm`，总有效行程 `13.0 mm = 13.0` 圈）；质量 `12 g`、`diaginertia=[1.2e-6, 1.2e-6, 1.5e-6]`、`thread_friction_nm=0.001`、`thread_damping_nm_s=0.0006`。
  - 预啮合理想螺旋等式约束 `screw_z = -(1.0mm / 2π) * tighten_angle`（顺时针向下 `-Z`，`eq_solref=[-6e6, -5000]`）；**不宣称真实牙面摩擦、起扣或硬件标定已验证**。
- **控制与腕部**：12 维拇/食/中指目标速度动作（`action_rate = 6.5 rad/s`，软弯曲下限仅约束目标不投影状态）；无名指/小指高收避板；手腕仅配备 **1-DoF 轴向 `wrist_z` 自动跟随**（跟踪 `0.70 × screw_z`、限幅 `-9 mm`、限速 `15 mm/s`，**零偏航/零 XY/零倾角**，不假称机械臂建模）。
- **显式仿真参数假设**：`physics_dt=0.0005 s`、`control_substeps=40`（50 Hz）、`hand_kp=6.0`、`hand_kd=0.22`、`hand_effort_limit_nm=0.6 Nm`、`hand/head friction=[1.1, 0.005, 0.0001]`。

---

## 3. 全流程 Slurm 溯源

| 阶段 | Slurm ID | 内容 | 核验结果 |
|---|---|---|---|
| **1. 构景与物理检验** | `29414` | 360° 零穿透三指指腹初姿拟合 + 6 s 多相静持 + 3 s 无接触对照 + 螺旋机构单测 + 5 s `6.5 rad/s` 随机稳定性 + 四视角静态图 | **ALL_PASSED**：全 360° 间隙 `+0.16–0.18 mm`（零穿透）、静持漂移 `2.0e-7` 圈、机构误差 `1.3 µm`、随机测试螺距误差 `0.157 mm` 且板面力 `0.0 N`。见 [verify_scene_report.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/scene/verify_scene_report.json)、[initial_grasp_4view.png](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/scene/initial_grasp_4view.png) |
| **2. 1-GPU CUDA 冒烟** | `29415` | 脱落失败撤回 + `A100-SXM4-80GB` 真实更新 + 保存/重载一致性 + 续训更新 | **ALL_PASSED**：失败回报 `-77.104`、阶段一 `L2=0.0537`、重载动作差 `0.0`、续训 `L2=0.0117`。见 [smoke_report.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/smoke-29415/smoke_report.json) |
| **3. 1-GPU 高速训练** | `29432` | `1×A100`、`38 CPU`（30 路二进制 IPC Newton 物理 + 6 路并行 360° 评估）、`64 GB`、`10.39M` 步、`4h 21m`、`~673 steps/s` | **COMPLETED (0:0)**：最优 `best-0010137600` 在 12 角度上 **12/12 完赛 `+12.03` 圈、`1.8003 圈/s`（`108.0 RPM`）、`0.00 N` 板面力** |
| **4. 24 角度审计与 1.0x 视频** | `29694` | 全周 24 个全新角度独立审计 + 337 步开环回放 + `1280×720 @ 25fps` 1.0x 双视角 MP4 渲染与解码检验 | **COMPLETED (0:0)**：22/24 完赛均速 `1.7948 圈/s`（全 24 合格均值 `1.6453 圈/s = 98.7 RPM`），开环回放误差 `0.0`，170 帧 `6.80 s` MP4 解码完整 |

---

## 4. 产物索引

- **代码包**：[a32_knob_board/](file:///home/yinsh/code/lyn-bolt-nut/a32_knob_board/)
- **最优权重（`best-0010137600`）**：[policy.zip](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/checkpoints/best-0010137600/policy.zip) & [vecnormalize.pkl](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/checkpoints/best-0010137600/vecnormalize.pkl)
- **独立 24 角度审计与渲染报告**：[independent_eval_report.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/final_eval/independent_eval_report.json)、[render_report.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/final_eval/video_1x/render_report.json)
- **1.0x 原速双视角视频（`seed=9009, yaw0=138.7°`，`6.74 s` 拧满 `+12.02` 圈 / `12.01 mm`，`107.0 RPM`，板面力 `0.00 N`）**：
  - [a32-knob-board-speed-1x.mp4](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/final_eval/video_1x/a32-knob-board-speed-1x.mp4)（SHA256 `34e54e2481ea10d5b3e26e489c7ce0801f472d35a1c0be92812ebdcb9093d08f`）
  - 关键帧：[起始 t=0.00s](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/final_eval/video_1x/frame_start.png) ｜ [中段 t=3.40s（109.7 RPM）](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/final_eval/video_1x/frame_mid.png) ｜ [完赛 t=6.74s（+12.02 圈）](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-knob-board/ppo-speed-29432/final_eval/video_1x/frame_end.png)
