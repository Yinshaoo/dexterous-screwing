# A3.2 + PH2 自由螺丝刀参考轨迹残差强化学习实验报告（2026-12-10，含 `v3_robust` 强鲁棒终版）

## 1. 任务目标与系统边界

在已验证的 `tsensei_v3_2_20d_1204` 左手 + Newton/MuJoCo + 原尺寸 PH2 十字槽自由 6DoF 螺丝刀 55 周期连续旋拧参考轨迹（Slurm `24846`，净旋 `+4.0483` 圈）基础上，构建并迭代了两代**基于周期参考轨迹的残差强化学习（Residual PPO）**：
- **初代 `run_v1 / run_v2`（131D）**：验证了残差 PPO 能在留出扰动下显著提速并降低回转，但也暴露出两个鲁棒性瓶颈：（1）`initial_seat` 前 20 步由开环执行、RL 未介入；（2）旧版启发式退指在拇指方向符号相反，遇椭圆手柄大偏航时会引发初始接触力尖峰。
- **强鲁棒终版 `run_v3_robust`（132D，当前推荐）**：彻底修复上述根因，将残差策略前移覆盖 `initial_seat` 第 0 步（同时严格不计落座转角为进度奖励），采用启动时有限差分计算的每指**外张间隙梯度**确保零初始穿透，扩大并加快残差纠偏裕度（`±0.28 rad`, 时间常数 `0.057 s`），引入鲁棒优先奖励与编码器/触觉传感噪声 + 持续侧向拉拽训练，最终在 **68/68（100.0%）** 全留出基准与极端压力测试中实现零失败通关。

### 严格遵守的物理与项目约束（`AGENTS.md`）
- **计算与隔离环境**：全部仿真、基线校准、PPO smoke、32 核并行训练、独立审计与 1.0x OSMesa 渲染均在 `TenseiNode1` 通过 Slurm 提交执行；物理进程位于 `env-ae4adf9-mjcf`（Python 3.12 + Newton 1.9 + MuJoCo 4.1），学习器与渲染位于 `envs/rl`（Python 3.10 + PyTorch 2.5.1 + SB3 2.7.0 + Gymnasium 1.2.2），通过标准 stdin/stdout JSON-RPC 通信，未改系统 Python 与 `dexscrew`。
- **自由刚体与执行器边界**：螺丝刀保持 6DoF 自由刚体（0 激活 weld、0 工具/螺丝执行器）；保留原始 `tsensei_v3_2_20d_1204` URDF 网格、碰撞分解、惯量、自碰撞与机械关节限位；策略仅输出 **20 维手指关节残差动作**，手腕仅保留 **1-DoF 纯轴向 `Z` 随动**（无腕部偏航 `wrist_yaw`，静态 XY 安装误差完全不由手腕代偿）。
- **非特权观测（132D）**：仅包含本体关节角/速度（40D）、参考误差/前瞻（40D）、当前平滑残差（20D）、每指法向力（5D）与掌心系三轴指尖触觉力（15D）、总接触力（1D）、手腕轴向 `Z` 与下降增量（2D）、相位 `sin/cos`（2D）及 7 维阶段独热编码（含 `initial_seat`）；**不包含**任何特权世界坐标工具位姿、倾角、刀头槽偏移或隐藏 DR 参数。
- **失败进度撤回与落座隔离**：`tick < 20`（`initial_seat`）阶段不累计任何旋拧进度奖励，在第 20 步落座完成后才快照 `start_turns`；一旦发生倾角 `> 18°`、槽偏移 `> 5 mm`、落座后连续失接触 `≥ 0.24 s`、过力（落座 `> 120 N` / 旋拧 `> 80 N`）或数值告警，立即终止并全额撤回已获正向进度奖励并附加 `-25.0` 失败惩罚（`r = -pos_progress_earned - 25.0`）。
- **明示仿真假设**：手指 PD（`kp=6.0, kd=0.25`）、力矩上限（`0.6 Nm`）、速度上限（`2.8 rad/s`）、摩擦、工具质量与理想预啮合螺旋约束（`z = -pitch * theta / (2*pi)`, `pitch = 1.0 mm`）均为本任务显式仿真假设，**不宣称**真实硬件参数标定、真实螺纹牙面起扣或真机力矩已验证。

---

## 2. 架构、参考轨迹与域随机化配置

- **代码入口**：详见 [a32_ph2_screwdriver/README.md](file:///home/yinsh/code/lyn-bolt-nut/a32_ph2_screwdriver/README.md)
  - 参考提取：[extract_reference.py](file:///home/yinsh/code/lyn-bolt-nut/a32_ph2_screwdriver/extract_reference.py) → `/data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/reference_cycle.npz`（27 周期平均 79 步，$C^0$ 闭合 `0.020 rad`，SHA256 `47ed1820a107b77d721012d3ef2c16dcfe43c0794a701be313c5c1793b84058a`；场景 XML SHA256 `a1d3e6631cde57197b6a6433da2b9d8b635211416042fcced2aae27d9f909a6e`）
  - 残差环境：[residual_worker.py](file:///home/yinsh/code/lyn-bolt-nut/a32_ph2_screwdriver/residual_worker.py)（平滑残差 `res_t = clip(0.65 * res_{t-1} + 0.098 * a_t, -0.28, +0.28)` rad，时间常数 `0.057 s`）
  - 训练与审计：[train_residual_ppo.py](file:///home/yinsh/code/lyn-bolt-nut/a32_ph2_screwdriver/train_residual_ppo.py)（`MlpPolicy(pi=[384, 256], vf=[384, 256], Tanh)` + `VecNormalize(norm_obs=True, norm_reward=False)`，末层 `action_net` 零初始化，按留出存活率 + 回报联合筛选最优权重）
- **域随机化（按 `dr_level` 线性缩放，训练课程 `0.85 → 1.15 → 1.35` / `1.05 → 1.30 → 1.50`）**：
  1. 螺丝+螺丝刀同步初始偏航 `[0, 360°)`（棱纹椭圆手柄全周相位，并平移 `eq_data[0]` 保持螺距零误差）；
  2. 未补偿静态手腕 XY 安装误差：`±2.8 mm × dr`（`DR=1.5` 达 **`±4.2 mm`**），`t=0` 通过有限差分外张间隙梯度做严格单调单指微退确保零初始穿透；
  3. 手柄摩擦倍率 `[0.65, 1.30]`、手部摩擦倍率 `[0.70, 1.25]`；
  4. 螺纹阻力：`[0.0008, 0.0042] Nm`（`DR=1.5` 最高达标称 `0.0012 Nm` 的 **`4.75×`**）；
  5. 螺丝刀质量与惯量倍率：`[0.70, 1.90]`（`DR=1.5` 达 **`153 g`**）；
  6. 手指执行器力矩上限抖动 `[0.75, 1.15]`；
  7. 回合中纯 XY 侧推脉冲（经 Newton `state_in.body_f` 注入工具质心，**零 Z 轴力矩**）：早期 `0.75–1.35 N × dr` + 约每 4 s 一次 `0.85–1.55 N × dr`（`DR=1.5` 最高 **`2.3 N`**，持续 `0.12 s`）；
  8. 额外鲁棒训练扰动：编码器高斯噪声（`q: 0.004 rad`, `qd: 0.04 rad/s`）、触觉力噪声（`0.12 N`）及持续 `0.44 s` 的 `0.24–0.45 N × dr` 侧向持续拉拽。

---

## 3. 全链路 Slurm 实验记录

| 阶段 | Slurm ID | 配置与内容 | 关键结果 |
|---|---|---|---|
| `v1/v2` 基线与 smoke | `25099` / `25116` | 16 CPU / 8 workers | 131D PPO 更新/重载误差 `0.0` 通过；`v1` (`25124`) + `v2` (`25147`) 43 万步留档 |
| `v3_robust` 132D PPO Smoke | `25219` | 16 CPU, 8 workers, 1m16s | Step-0 零残差 `0.0`；首次更新 L2 `0.1974`；重载动作误差 `0.0`；13 项优化器恢复；续训 L2 `0.2039`（`passed=True`） |
| `v3_robust` 阶段一训练 | `25221` | 32 CPU, 80G, 19m56s, 229,376 步 | `DR=1.0` 倾角压降至 `2.89°`、回转 `0.006`；经 `25233` / `25237` / `25239` 诊断彻底修复拇指退指符号与 `over_force` 阈值 |
| `v3_robust` 终版续训 | `25241` | 32 CPU, 80G, 35m28s, 再训 393,216 步（累计 **622,592 步**），`DR 1.05→1.30→1.50` + 噪声 + 持续侧拉 | 全程 7 轮留出评估均保持 `DR=1.0` `16/16` 与 `DR=1.3` `16/16` 零失败；末轮 `DR=1.0` `+3.256` 圈、`DR=1.3` `+3.246` 圈 |
| `v3_robust` 独立全面审计 | `25252` | 16 CPU, 48G, 15m53s | 6 大留出测试套件 **68/68（100%）** 全通关；2,520 步无策略开环回放误差 `0.0`；6 s 静持与 520 步 10 s 断刀头负对照全部通过 |
| `v3_robust` 1.0x 视频渲染 | `25253` | 12 CPU (6 路 OSMesa), 3m00s | 产出同种子对照与 50 s `+9.94` 圈耐力两段 1280×720@25fps 1.0x 视频，完成解码与关键帧目视核验 |

---

## 4. 独立对照评估结果（同环境零穿透基线 `a_res=0` vs 残差 PPO `v3_robust`）

所有评估种子严格留出（`DR=1.0`: `1000..1015`、`DR=1.3`: `2000..2015`、`DR=1.5`: `4000..4015`、`DR=1.2+噪声+持续侧拉`: `5000..5015`、50 s 耐力: `3000..3002`；训练种子从 `10000+` 起）。

| 评测基准 | 控制器 | 存活率 | 均净旋圈数 | 均回转滑移 | 均最大倾角 | 均回报 |
|---|---|---:|---:|---:|---:|---:|
| 无扰动 `DR=0.0`（15 s, 1 种子） | 开环参考 (`a_res=0`) | 1/1 (100%) | +0.783 | 0.032 | 4.61° | +53.93 |
| 无扰动 `DR=0.0`（15 s, 1 种子） | **`v3_robust` 残差 PPO** | **1/1 (100%)** | **+3.329 (4.25×)** | **0.012 (-63%)** | **2.59° (-44%)** | **+123.61** |
| 留出 `DR=1.0`（15 s, 16 种子） | 开环参考 (`a_res=0`) | 13/16 (81.3%) | +0.677 | 0.082 | 7.86° | +29.72 |
| 留出 `DR=1.0`（15 s, 16 种子） | **`v3_robust` 残差 PPO** | **16/16 (100%)** | **+3.256 (4.81×)** | **0.006 (-93%)** | **2.85° (-64%)** | **+118.50** |
| 严苛压力 `DR=1.3`（15 s, 16 种子） | 开环参考 (`a_res=0`) | 5/16 (31.3%) | +0.399 | 0.052 | 14.89° | -7.85 |
| 严苛压力 `DR=1.3`（15 s, 16 种子） | **`v3_robust` 残差 PPO** | **16/16 (100%)** | **+3.246 (8.14×)** | **0.008 (-85%)** | **3.13° (-79%)** | **+111.47** |
| **极端压力 `DR=1.5`**（15 s, 16 种子，`±4.2 mm` / `2.3 N` / `153 g`） | 开环参考 (`a_res=0`) | 7/16 (43.8%) | +0.458 | 0.103 | 14.32° | -16.14 |
| **极端压力 `DR=1.5`**（15 s, 16 种子，`±4.2 mm` / `2.3 N` / `153 g`） | **`v3_robust` 残差 PPO** | **16/16 (100%)** | **+3.220 (7.03×)** | **0.009 (-91%)** | **3.44° (-76%)** | **+105.68** |
| **`DR=1.2` + 传感噪声 + 持续侧拉**（15 s, 16 种子） | 开环参考 (`a_res=0`) | 9/16 (56.3%) | +0.532 | 0.097 | 11.90° | +12.77 |
| **`DR=1.2` + 传感噪声 + 持续侧拉**（15 s, 16 种子） | **`v3_robust` 残差 PPO** | **16/16 (100%)** | **+3.193 (6.00×)** | **0.007 (-93%)** | **3.14° (-74%)** | **+110.33** |
| **50 s 连续多圈耐力 `DR=1.0`**（3 种子，13 次侧推） | 开环参考 (`a_res=0`) | 0/3 (0%) | +1.115 | 0.086 | 19.32° | — |
| **50 s 连续多圈耐力 `DR=1.0`**（3 种子，13 次侧推） | **`v3_robust` 残差 PPO** | **3/3 (100%)** | **+9.798 (8.79×)** | **0.022 (-74%)** | **2.71° (-86%)** | — |

### 50 s 连续多圈扰动耐力逐种子明细（`DR=1.0`，各含 13 次侧推脉冲）
- **`seed=3000`**：开环 `0.398` 圈后倾倒（`20.12°`） → `v3_robust` 完整 50 s 净旋 **`+9.9231` 圈**，回转 `0.0022`，最大倾角 **`2.54°`**，最大槽偏移 **`0.171 mm`**。
- **`seed=3001`**：开环 `2.040` 圈后倾倒（`18.18°`） → `v3_robust` 完整 50 s 净旋 **`+9.5330` 圈**，回转 `0.0557`，最大倾角 **`3.27°`**，最大槽偏移 **`0.154 mm`**。
- **`seed=3002`**：开环 `0.908` 圈后倾倒（`19.65°`） → `v3_robust` 完整 50 s 净旋 **`+9.9375` 圈**（下沉 `-10.00 mm` 平齐木块表面），回转 `0.0084`，最大倾角 **`2.32°`**，最大槽偏移 **`0.109 mm`**。

### 精确回放与负对照审计（Slurm `25252`）
- **无策略开环精确回放（`seed=3002` 全程 2,520 步，含 20 步落座 + 2,500 步旋拧）**：`max_joint_q_err_rad = 0.0`、`max_tool_pose_err = 0.0`、`max_screw_turn_err = 0.0`（`exact_match = True`）。
- **6 s 静持负对照**：落座后静持 6 s，螺丝被动漂移 `+0.001318` 圈（`passed = True`）。
- **10 s 断刀头接触负对照（带训练完成的 `v3_robust` 策略连续运行 520 步）**：`max_bit_slot_contacts = 0`、`net_screw_turns = 1e-5` 圈（`0.0036°`），而自由工具本体旋转 `-0.2494` 圈（`passed = True`），严格证明全部进度均来自真实物理接触传矩。

---

## 5. 最新终版产物索引（`run_v3_robust/final_train/`）

- **最优策略与归一化器**：
  - [best_model.zip](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/best_model.zip)（SHA256 `3850fd462e969771baa26f70b62a58b0c68fb336efd61597946466f7ac663556`）
  - [best_vecnorm.pkl](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/best_vecnorm.pkl)（SHA256 `09dfe9cd6f9addf0390447d2df631b22cb4d8ef9e66b646a9c99a07232acbbd2`）
- **完整审计报告与 smoke 留档**：
  - [eval_report.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/final_eval/eval_report.json)
  - [smoke_report.json](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/smoke/smoke_report.json)
- **1.0x 原速展示视频（`1280×720 @ 25 fps`，已解码并目视检查关键帧）**：
  - **最新极端扰动左右对照视频（Slurm `28727`，`seed=4011, DR=1.5`，`XY err=[-1.859, 3.487] mm, Yaw=87°, Mass=1.75×, Thread=3.11 mNm`：左开环运行 3.64 s 后倾倒 `24.12°` 止步 `+0.398` 圈 vs 右 `v3_robust` 132D 策略稳拧 15 s `+3.185` 圈，最大倾角 `3.53°`）**：[a32-ph2-residual-comparison-1x.mp4](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/final_eval/video_dr15_comparison/a32-ph2-residual-comparison-1x.mp4)（386 帧, 15.44 s, SHA256 `1d1300f764d29899c3e710124d489f84e5fad0ff5a0d862d899741f4493463dd`）
  - **严苛扰动左右对照视频（Slurm `25253`，`seed=2015, DR=1.3`，`XY err=[1.03, 2.66] mm, Mass=2.12×, Thread=3.4×`：左开环 0.46 s 倾倒 `+0.117` 圈 vs 右 `v3_robust` 稳拧 15 s `+3.294` 圈，倾角 `< 3.1°`）**：[a32-ph2-residual-comparison-1x.mp4](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/final_eval/video_comparison/a32-ph2-residual-comparison-1x.mp4)（386 帧, 15.44 s, SHA256 `e42fdae2874cf14beffb09ef47e93de6a83d1d7081382e99f0ac0b05643c0ab7`）
  - **50 s 连续多圈扰动耐力视频（Slurm `25253`，`seed=3002, DR=1.0`：13 次侧推冲击，连续净旋 `+9.94` 圈下沉 10 mm 平齐木块表面，最大倾角 `2.32°`）**：[a32-ph2-residual-endurance-1x.mp4](file:///data/shared/yinsh/lyn-bolt-nut/platform-migration/a32-ph2-residual-rl/run_v3_robust/final_train/final_eval/video_endurance/a32-ph2-residual-endurance-1x.mp4)（1261 帧, 50.44 s, SHA256 `3589843651d103718af46c5b22681352ab85692079c56437ae5bc99cee73d078`）
- **历史对照留档**：早期 131D 版本 `run_v1`、`run_v2` 及 55 周期参考轨迹 `a32-ph2-continuous-55c` 均完整保留在 `/data/shared/yinsh/lyn-bolt-nut/platform-migration/` 供复查。
