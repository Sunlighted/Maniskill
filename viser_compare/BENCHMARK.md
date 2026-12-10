# Transfer-gap benchmark：当前配置（2026-12-09）

Sim-to-sim 设定。名义仿真 $\mathcal{M}_\text{sim}$ 是外观变体 A。"真实环境" $\mathcal{M}_\text{real}^{k,\delta}$ 与 A 只在一个 POMDP 分量 $k$ 上差 $\delta$，其余完全相同。指标是成功率 SR 和 transfer gap $G_X^k(\delta)=\mathrm{SR}(\mathcal{M}_\text{sim})-\mathrm{SR}(\mathcal{M}_\text{real}^{k,\delta})$（`draft.tex` Eq. 2）。

## 1. 任务

`<Task>Daily-v1`（`daily.py`、`daily_envs.py`）把 ManiSkill3 原任务里的几何体换成扫描的 YCB 物体，碰撞形状与视觉网格一致。

| 任务 | 物体 | 成功条件（名义，$R$ 轴 $k=1$） | 回合上限（步，20 Hz） |
|---|---|---|---|
| PickCube | meat_can | 物体到目标点距离 < 2.5 cm（`goal_thresh`） | 250 |
| StackCube | gelatin_box 放到 pudding_box 上 | A 在 B 顶面上，xy 偏差 < B 的半边长，且静止、松开 | 350 |
| PullCubeTool | hammer（工具）、meat_can（0.6×） | 用工具把罐子拉到离机器人底座 < 0.6 m | 450 |

- 回合上限取 `human_oracle.MAX_STEPS`，`Rollout` 到上限就停。任一步成功即算成功，示范和 rollout 都在第一次成功处截断。
- 另外 7 个任务（InsertKey、AssembleNut、BalanceBar、SlidePuck、WipeTable、PushTee、PlaceFragile）的环境和 human oracle 都已实现，但只有 InsertKey 采了示范，都还没进 gap 表。
- `draft.tex` Table I 列了全部 10 个任务；BalanceBar、SlidePuck、PushT 标了 †，表示需要通过交互辨识隐藏动力学参数。

## 2. 机器人、观测、动作

- **机器人**：Panda + 腕部相机（`panda_wristcam`），GPU PhysX，`sim_backend="gpu"`。
- **控制**：`pd_ee_delta_pose`，20 Hz。动作 7 维：3 维 TCP 平移增量、3 维旋转增量、1 维夹爪，范围裁到 [-1, 1]。
- **策略观测**：
  - 两路 128×128 RGB：`base_camera`、`hand_camera`。
  - proprio：qpos、qvel，加上任务的 `extra` 字段（tcp_pose；PickCube 还有 goal_pos 和 is_grasped）。维度 PickCube 29，StackCube 25，PullCubeTool 25。
- **特权信息**：state 观测（物体位姿等），只给 oracle 和特权 critic 用，部署时的策略看不到。

## 3. 专家与示范数据

- **Human oracle**（`human_oracle.py`，OCBench 风格，非马尔可夫）：
  - 只在（重新）规划时读特权状态，平时按时间回放关键帧计划，每步用 `pd_ee_delta_pose` 跟踪 TCP。
  - 带随机速度、抖动、抓取噪声和 gate；抓取或拉动失败时重新规划，最多 2 次（`MAX_RETRIES`）。
  - 采集时 `P_MISTAKE` 设为 0，只保留成功回合。
- **数据量**：每个任务 2000 条 train、250 条 val（`demos_human/{train,val}/<Task>Daily-v1/`），图像用变体 A 渲染（`obs_A.h5`）。
- **消融数据**：
  - 无重试示范：`--clean`。
  - 运动规划示范：`demos_mp/`，每个任务 1000 条。

## 4. 策略与 SFT 基座

- **结构**（`fp/policy.py`、`fp/nets.py`）：flow-matching 动作块策略。
  - 每路相机一个 IMPALA CNN（16/32/32 通道，每段 2 个残差块）→ LayerNorm → MLP，输出 256 维特征。
  - 向量场是 1024×4 的 MLP，10 步 flow。
  - 一次预测 16 步动作，执行前 8 步（receding horizon）。
  - 不用历史（h0）。
- **SFT 基座**：在 A 示范上训练 50k 步。按 Sim 成功率落在 20–60% 来选示范量：PickCube d50，StackCube d200，PullCubeTool d50。
  - 检查点：`rl_runs/fp/<Task>_bc_d<D>_h0_s0/ckpt_50000.pt`。
  - 成功率：PickCube 40%，StackCube 44%，PullCubeTool 40%，平均 41%。

## 5. Gap 轴（`gaps.py`、`realism.py`）

| 轴 | 设置 | 含义 | 实现 |
|---|---|---|---|
| $Z$ | Z1 "tex." | 物体换成扫描贴图 | `realism.LEVELS` |
| | Z2 "+table" | 再换真实桌面（Bridge），原始几何体换 G 材质 | |
| | Z3 "+light" | 再加 HDR 环境光、机械臂线缆 | |
| | G "+RT" | Z3 改用光线追踪渲染（rt_soft_ao，32 spp，path depth 16，OptiX 去噪） | 16 个环境，分 4 批 |
| $\rho_0$ | rho:1.5、rho:2 | 任务物体 xy 出生点相对名义均值的偏移放大 1.5 / 2 倍 | 包装 `_initialize_episode` |
| $T_\text{p}$ | friction:0.5、friction:0.25 | 任务物体静、动摩擦系数 ×0.5 / ×0.25 | 构建时改碰撞材质 |
| | mass:2、mass:5 | 任务物体密度（质量）×2 / ×5 | 构建时改 density |
| $T_\text{c}$ | delay:2、delay:4 | 动作晚 2 / 4 个控制步到达，即 100 / 200 ms | step hook |
| | gain:0.7、gain:1.5 | 机械臂增量位姿命令 ×0.7 / ×1.5，夹爪不变 | step hook |
| $R$ | tol:1.5、tol:2.5 | 成功判据收紧 $k$ 倍（见下） | 包装 `evaluate` |

$R$ 轴每个任务的收紧方式：

- **PickCube**：目标半径除以 $k$。
- **StackCube**：xy 对齐容差除以 $k$。
- **PullCubeTool**：要求拉动的距离乘以 $k$，即 $d<d_0-k(d_0-0.6)$，$d_0$ 是初始距离。只缩半径的话目标根本达不到，所以这里改成拉动距离。

G+ 已经弃用：所有方法在 G 下已经全部失效。

## 6. 方法（表中各行）

| 类别 | 行 | 做法 | run 名 |
|---|---|---|---|
| 基座 | SFT | 上面的 SFT 基座 | `*_bc_d*` |
| 蒸馏 | Offline distill. | SFT 初始化，在 1000 条 oracle 示范上训 120k 步，lr 1e-4 | `*_distill_n1000_*` |
| | (no retry) | 只用 1000 条没有重试的示范 | `*_distillclean_n1000_*` |
| | (planner) | 改用 1000 条运动规划示范 | `*_distillmp_n1000_*` |
| | DAgger | oracle takeover，共 12 轮 | `*_dagger_r12_*` |
| 直接 RL | FPO++ | flow policy PPO，编码器冻结 | `*_fpo_l05n06_*` |
| | QF3 | 截断的一步 Q 梯度，带 base anchor，critic 用特权状态 | `*_qf3_lb003_*` |
| 冻结基座 + 模块 | Residual | 冻结 SFT，残差 actor 用 TD3 训练，critic 用特权状态，res-scale 0.2 | `*_residual_rs02en15_*` |
| | IQL steering | 冻结 SFT，部署时由可部署的视觉 IQL critic 引导 | `@iqls` |
| | RFT + steering | 策略做 RFT，再由它自己的视觉 critic 引导 | `@rfts` |
| | Steering w/ QF3 critic† | 冻结 SFT，由特权 QF3 critic 引导，不可部署 | `@qgs` |

## 7. 评测协议

- **unified_eval**（`diag/unified_eval.py`）：
  - 每格 50 个回合，seed 从 $10^7$ 开始，示范的 seed 都小于 $2\times10^6$。
  - 同一方法的所有设置用同一组 seed，A 列就是配对的 Sim 基线。
  - 采样用 ODE，噪声固定 seed，所以重复评测结果完全一样。
- **gap_runner**（`gap_runner.py`）：一个进程只跑一格（任务 × 设置 × 检查点），50 个环境一批跑完，环境都是全新的。
- **输出**：结果追加到 `rl_runs/fp/unified_eval.csv`，再用 `make_gap_table.py` 生成 `tab_prelim.tex`（三任务平均）和 `tab_prelim_tasks.tex`（分任务）。
- **噪声**：50 回合下大约 ±8 pp，差异小于这个数不算数。依据：把物体材质换成一个参数完全相同的新材质，SR 也会变化最多 8 pp。
- **其他说明**：PickCube 上摩擦力在物理上不起作用，摩擦系数 ×0.05 也不会打滑。目前只跑了 1 个训练 seed。

## 8. 已知问题

- **夹爪抓着物体时 reset 的污染**：GPU PhysX 里，回合结束时夹爪还抓着物体就直接 reset，同一个 env 对象的下一批会变差（no-retry 策略从 .96 掉到 .32）。
  - gap 表每格都是单批、全新环境，不受影响。
  - 受影响的：训练中的评测（100 回合，分两批）、一个进程里连续评测多个设置的诊断、G 列（16 个环境分 4 批）、迭代式方法收集数据时的 rollout。
  - 修复办法：reset 前先松开夹爪、抬起 20 步，验证后是 .98。还没合进 `Rollout`。
- **G 列**：每批只有 16 个环境、要跑 4 批，后几批会受上面的污染。不过这一列所有方法本来就接近 0。

## 9. 当前结果（三任务平均，SR %）

| | Sim | tex. | +table | +light | +RT | ρ×1.5 | ρ×2 | μ×.5 | μ×.25 | m×2 | m×5 | 100ms | 200ms | K×.7 | K×1.5 | R×1.5 | R×2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT | 41 | 17 | 1 | 1 | 0 | 20 | 16 | 39 | 37 | 40 | 22 | 27 | 1 | 7 | 8 | 27 | 15 |
| Offline distill. | 83 | 49 | 5 | 5 | 2 | 59 | 37 | 79 | 72 | 78 | 50 | 36 | 5 | 30 | 17 | 53 | 37 |
| DAgger | 89 | 27 | 0 | 1 | 0 | 63 | 40 | 83 | 77 | 84 | 56 | 56 | 8 | 21 | 36 | 57 | 47 |
| FPO++ | 88 | 51 | 17 | 23 | 5 | 55 | 37 | 76 | 71 | 88 | 73 | 39 | 17 | 40 | 19 | 75 | 40 |
| QF3 | 87 | 49 | 10 | 19 | 1 | 60 | 33 | 87 | 81 | 83 | 72 | 56 | 18 | 38 | 17 | 61 | 37 |
| Residual | 89 | 51 | 27 | 30 | 0 | 63 | 39 | 80 | 71 | 86 | 71 | 71 | 29 | 36 | 43 | 59 | 41 |

完整表格（含消融和引导类方法）见 `tab_prelim.tex`、`tab_prelim_tasks.tex`。

各轴的规律：

- **$Z$**：只换贴图时还剩约一半成功率；一换桌面和光照，所有方法都接近 0。冻结编码器的方法保留得最多。
- **$\rho_0$**：放大 1.5 倍掉 25–30 pp，各方法差别不大。
- **$T_\text{p}$**：质量 ×5 最伤，蒸馏类方法受影响最大。
- **$T_\text{c}$**：200 ms 延迟下所有方法都失效，Residual 最稳。
- **$R$**：所有方法都下降。
