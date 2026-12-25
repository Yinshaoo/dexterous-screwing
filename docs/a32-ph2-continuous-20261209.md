# A3.2 (`tsensei_v3_2_20d_1204`) + PH2 Phillips 持续旋拧螺丝（Newton/MuJoCo）

## 任务与边界
- **主平台**：`tsensei_v3_2_20d_1204` 左手 + Newton `SolverMuJoCo`（CPU 原生零间隙接触 `rigid_gap = 0.0`，`newton 1.9.0.dev0+a32.2` / `mujoco 4.1.0`）。保留原 URDF 视觉/碰撞网格、惯量与机械关节限位，保留手部自碰撞。
- **工具与螺丝资产**：按用户确认改用自定心十字槽资产，只读复用经哈希核对的既有 PH2 Phillips CAD（`/data/shared/yinsh/dexscrew/assets/ph2_detailed` 的 `ph2_handle.stl`、`ph2_blade.stl`、`m4_ph2_screw.stl` 与 `fit-check.json`，未修改 `dexscrew` 任何文件），复制到 `/data/shared/yinsh/dexterous-screwing/assets/ph2_a32_stock/` 并生成 25 个紧致 CAD 顶点凸分解碰撞体（7 片刀柄 + 4 翼刀头与刀杆 + 8 象限槽壁 + 4 槽端封盖 + 槽底），经 Slurm `24723` 静态 MuJoCo 距离审计：
  - 对齐落座高度 `0.38–0.43 mm`（间隙 `+0.021 ~ +0.045 mm`，零初始穿透）；
  - 旋转 `±5°..±20°` 四翼对称咬合；8 个侧向方向 `0.5 mm` 均对称自定心（`-0.262 ~ -0.405 mm`）。
- **物理真实性**：
  - 螺丝刀为自由 6DoF 刚体（`screwdriver_free`），无手-工具或工具-螺丝焊死约束，工具和螺丝均无执行器；
  - 螺丝保持初始已啮合理想螺旋约束 `screw_z = -pitch * screw_theta / (2*pi)`（`pitch = 1.0 mm/圈`，不宣称真实牙面摩擦或起扣已验证）；
  - 手腕仅使用 **1-DoF 纯轴向 `Z` 随动**（`wrist_x = wrist_y = wrist_pitch = wrist_roll = 0`，且场景中不存在 `wrist_yaw` 自由度），全部旋拧扭矩完全来自手指-刀柄接触与 PH2 刀头-十字槽壁接触。
- **显式仿真假设（非硬件标定参数）**：
  - 发现原 `hand.urdf` 导出名义力矩仅 `0.0018–0.01 Nm`（明显未标定/量纲偏小），本实现显式设定仿真伺服参数：`hand_kp = 6.0`、`hand_kd = 0.25`、`hand_effort_limit_nm = 0.6`、`hand_target_rate_rad_s = 2.8`；
  - 螺丝刀仿真质量 `0.065 kg`（原实体 CAD 为 `0.107 kg`），螺纹阻力 `thread_friction_nm = 0.0012 Nm`、`thread_damping_nm_s = 5e-5 Nm·s`（附刚性摩擦参数 `solreffriction="0.001 1" solimpfriction="0.9999 0.9999 0.0001"`）。

## 关键设计与控制方法
1. **对齐参考视频的上方微倾包夹构型**（`scene_ph2.py:fit_overhead_grasp`）：手腕位于刀柄上方倾斜 `16°`，四指竖向垂下包夹刀柄，自然形成：
   - 120° 等边三爪卡盘（`thumb -179.5°`、`index -62.5°`、`ring +61.5°`）；
   - 180° 对置虎钳（`thumb -179.5° ↔ middle +0.1°`）；小指外展避让，避免与无名指干涉。
2. **闭环圆柱坐标雅可比控制器 + 力平衡极限环步态**（`cyclic_gait.py`、`run_continuous_ph2.py`）：
   - 绕固定直立螺轴 `(screw_x, screw_y)` 构建自定心刚度势阱，并基于 `ph2_handle.stl` 预计算刚体截面半径查表，消除椭圆/凹槽刀柄随转角旋转带来的夹持力波动；
   - 单周期 5 阶段：四指同步纯力偶顺时针拨转（`+18° → -18°`）→ 按 `+Y` 空位顺序依次无碰撞抬离回位（`ring → middle → index → thumb`，每阶段保持其余指 `ΣFx ≈ 0, ΣFy ≈ 0` 力平衡对置/三爪夹持，且在抬起拇指前执行 `tilt ≤ 1.5°` 闭环整直门控）→ 4 步恢复夹持进入下一周期。

## Slurm 验证与最终结果

| 阶段 | Slurm ID | 主要结果 |
|---|---|---|
| PH2 CAD 凸分解与静态拟合 | `24723` | 25 凸壳，对齐落座间隙 `+0.045 mm`，四翼旋转咬合 + 八向对称自定心通过 |
| 契约 / 负对照 / 单行程验证 | `24822` | 单次 0.8 s 纯力偶拨转 `+41.02°`（`99.998%` 槽壁支持、倾角 `≤1.36°`、偏心 `≤0.035 mm`）；去刀头对照 `0.0006°` |
| **55 周期持续旋拧正式运行** | **`24846`** | **55/55 周期全部完成（`87.14 s`），净拧紧 `+4.0483 圈（+1457.4°）`，进给 `-4.094 mm`** |
| **1.0x 实时多视角视频渲染** | **`24859`** | `1280×720 @ 25 fps`，`2179` 帧（`87.16 s`，`1.0x`），已解码核验 |

### 正式运行 `24846` 核心指标（`a32-ph2-continuous-55c/report.json`）
- **螺丝净转 / 刀柄净转 / 正向槽壁支持**：**`+4.0483 圈`** / **`+4.0300 圈`** / **`+4.6526 圈`**（平均转速 **`0.0467 圈/s`**，约为旧 LYN `23296` 的 2.6 倍，第 55 周期仍单圈推进 `+32.6°`，无衰减）。
- **稳定性与接触**：中位轴倾角 **`1.02°`**（最大 `4.42°`），刀尖侧偏最大 **`0.181 mm`**，PH2 刀头接触率 **`100.0%`**，手部接触率 **`99.17%`**（≥2 指承载 `95.25%`），最大接触力 `23.9 N`，数值警告 `0`，全程有限值。
- **独立审计与负对照**：
  - 开环命令磁带独立重放：`max_q_err = 0.0`、`max_tool_err = 0.0`、`max_turn_err = 0.0`；
  - 静置 6 s 负对照（落座后）：净漂移 `+0.00132 圈`，最大倾角 `1.02°`；
  - 关闭刀头-螺丝接触 10 s 负对照：螺丝转角 `+1.40e-5 圈`（`0.005°`），最大槽口接触 `0`。

## 文件与产出
- 代码目录：`/home/yinsh/code/dexterous-screwing/a32_ph2_screwdriver/`
  - `prepare_ph2_assets.py`、`scene_ph2.py`、`env_ph2.py`、`cyclic_gait.py`、`verify_scene.py`、`run_continuous_ph2.py`、`render_ph2_video.py`、`run_cpu.sbatch`、`run_render_cpu.sbatch`
- 资产清单：`/data/shared/yinsh/dexterous-screwing/assets/ph2_a32_stock/manifest.json`
- 正式运行产出：`/data/shared/yinsh/dexterous-screwing/platform-migration/a32-ph2-continuous-55c/`
  - 报告：`report.json`（`scene_sha256`、`commands_sha256`、`cycle_metrics`）
  - 1.0x 视频：`video/a32-ph2-continuous-1x.mp4`（SHA256 `461b40679d2ff98d7753f56aa00b8a181a7b0dba7eb3d0217159cae65ec10e0b`）
