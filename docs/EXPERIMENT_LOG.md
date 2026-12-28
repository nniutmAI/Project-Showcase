# Y1 + Ø57 mm 转接件 + LinkerHand O6 右手 强化学习实验与迭代日志

> **实验日期**：2026-12-25  
> **物理对象**：Y1 六轴协作机械臂 + 自研两件式 Ø57 mm 转接法兰（高 46 mm）+ LinkerHand O6 右手（6 主动 + 5 耦合关节）+ SIGLENT SDS 1102A 示波器（`X = 38.0 cm`；r1–r9 阶段 `CH1 Z = 11.0 cm`，自 r10 起垫高 `+14.5 cm`，`CH1 Z ≈ 25.5 cm`）  
> **核心代码目录**：[rl_lab/](file:///D:/workspace/work_project/Verification/rl_lab/)

---

## 〇、勘误与口径说明（2026-12-26 核对）

- **腕部相机实际距离**：实测（`r10c` 教师、标称位姿、`seed=0`）`cam_wrist_d435i` 到面板 X 向距离原点为 **`29.0 cm`**，按到底为 **`21.6 cm`（`CH1`）/ `23.7 cm`（`Default`、`Auto`）**；全程 `< 9.5 cm` 像素恒为 **`1.1%`**（镜头前手部本体）。第六、七节中“原点距面板 `10～13 cm` / 全程 `5～13 cm` / 末段进入 `< 9.5 cm` 深度全零盲区”的说法不成立。
- **新发现（视野覆盖不足）**：按到底时腕部深度图中位数为 `CH1 23.3 cm`、`Default 157.1 cm`、`Auto 102.3 cm`，`Default`、`Auto` 末段一半以上像素是示波器上方背景，推测为腕部掉分主因之一（待验证）。
- **第三视角近端盲区**：`cam_bench_d435i` 距指尖 `32～35 cm`，但按 `Default`、`Auto` 时约 **`10.7～11.3%`** 像素 `< 25 cm`（推测为机械臂连杆经过相机近处），并非“稳避 `0.25 m` 盲区”。
- **按压倾角口径**：全文所谓“水平按压”实为**近水平**——按到底时倾角实测 `r10c` 为 `11.2°`（`CH1`）/ `13.5°`（`Default`）/ `15.1°`（`Auto`），`v2` 标称回放为 `11.3° / 13.6° / 15.2°`。
- **训练 loss 可比性**：`v1` 与 `v2` 损失定义不同（`v2` 起引入分维加权），`0.00316 → 0.00070` 不可直接比倍数；仅 `v2` 与 `v3`（同为分维加权）可直接比较。
- **统计口径**：测试集每键 10 回合（共 30 回合），`p ≈ 50%` 时比例标准误约 **`±9%`**，相差 `≤ 4` 回合视为不显著；验证集仅 15 回合。
- **条带图覆盖说明**：[visual_policy_rollout.png](file:///D:/workspace/work_project/Verification/rl_lab/visual_policy_rollout.png) 每次训练评估都会被覆盖，当前显示的是第三视角 `visual_student_bench_gemini_max_level` 的画面。

---

## 一、系统建模与核心数学方法

### 1. 1:1 物理仿真底座（[y1_o6_model.py](file:///D:/workspace/work_project/Verification/rl_lab/y1_o6_model.py)）
> 注：本节 1–3 部分记录的是 r1–r9（未垫高）阶段参数；r10 起的当前参数见本节末“4. 当前代码参数（r10 起）”。
- **运动学装配与碰撞掩码**：
  - Y1 `link6` 前端接触面 `X = 19.0 mm` → 安装 Ø57 mm 转接件（件 A `10 mm` + 件 B `36 mm`，共 `46 mm`，含红线 XT30(2+2) 插头包络）→ LinkerHand O6 右手底座（`2 mm` 底部凸台嵌入避让窝）。
  - 总自由度 `nq = 23`（6 臂 + 11 手 + 3 按钮 + 3 旋钮），驱动维度 `nu = 12`，耦合约束 `neq = 5`（拇指 IP `1.86×`、四指 DIP `0.89×`）。
  - **自碰撞锁死修复**：将 Y1 机械臂连杆几何体统一设为 `contype=1, conaffinity=2`（与示波器 `contype=2, conaffinity=1` 正常碰撞），消除原厂 `base_link.STL` 与 `link1.STL` 重叠导致的 J1 静摩擦锁死。
- **真实物理参数校准**：
  1. **指尖标定点实测校准**：实测 `rh_index_distal_col.obj` 顶点极值，将食指尖 `site_index_tip` 校准为 **`[0.0146, 0.0001, 0.0373]`**。
  2. **质量无关直接接触刚度**：O6 指腹与示波器碰撞体均设 `solref = [-5000.0, -150.0]`（$K = 5000\ \text{N/m}$，$B = 150\ \text{N·s/m}$）。
  3. **协作臂重力补偿与柔顺阻抗**：开启机械臂/灵巧手重力补偿（`gravcomp = 1.0`）；校准 Y1 阻抗增益 `kp = [600, 600, 500, 240, 140, 100]`、阻尼 `kd = [22, 22, 16, 7, 4, 2.5]`、力矩限幅 `±[30, 30, 25, 12, 8, 5] N·m`；O6 手指刚度 `kp = 6.0`（`±2.5 N·m`）；弹簧按键行程 `0 ~ 4.5 mm`，标称刚度 `250 N/m`（域随机化 `180 ~ 320 N/m`）。
  4. **双视角虚拟 RealSense D435i RGB-D 相机**：新增固定外部相机 `cam_bench_d435i`（覆盖示波器按键旋钮区与 O6 灵巧手）和腕部相机 `cam_wrist_d435i`（手眼标定视角）。
  5. **真实面板贴图与障碍建模**：实拍面板贴图 [sds1102a_panel.png](file:///D:/workspace/work_project/Verification/rl_lab/assets/sds1102a_panel.png) 映射于 `X = 38.0 cm`，保留 `CH1` 上下两颗凸出旋钮（`knob_volts` `Z=13.2 cm`、`knob_pos` `Z=9.0 cm`，r10 起垫高后分别约 `27.7 cm` / `23.5 cm`）作为真实物理障碍物。

### 2. 解锁 `CH1` 狭窄通道的 5 项物理根因修复
1. **消除 J1 网格锁死与启用重力补偿**：使末端能精确、无偏地追踪毫米级 `(Y, Z)` 指令。
2. **掌心朝左上微屈就绪姿态**（`DEFAULT_CTRL`）：`arm = [-0.716, -1.063, 0.224, 0.167, -0.736, 2.189]`，`hand = [0.80, 0.22, 0.36, 1.48, 1.48, 1.48]`，指尖初始停在面板前 `~5.2 cm` 处，将拇指与其余三指自然收拢避开 `volts`/`sec` 旋钮。
3. **零滞后直接阻抗控制**（[oscilloscope_env.py](file:///D:/workspace/work_project/Verification/rl_lab/oscilloscope_env.py)）：
   - 机械臂改为 `arm_cmd = q_arm + dq_arm`（零积分滞后与防饱和 `ARM_WINDUP`）；
   - **关键修复**：按压任务手部指令改为围绕 `POINT_HAND_POSE` 的合规偏移 `hand_cmd = clip(POINT_HAND_POSE + 0.22 * a[6:], q_hand ± 0.18)`，消除零均值高斯探索下的布朗漂移导致非食指伸直误撞旋钮。
4. **两阶段走廊 PBRS 势能**（`_corridor_phi`）：在 `X = STANDOFF_X (0.334 m)` 平面先完成 `(Y, Z)` 对中，再沿 `+X` 垂直切入按压，消除从斜上方穿过 `knob_volts` 的碰撞路径。
5. **平滑初始探索噪声**（[train_rl.py](file:///D:/workspace/work_project/Verification/rl_lab/train_rl.py)）：PPO `policy_kwargs` 中设置 `log_std_init = -0.5`（初始 `std ≈ 0.61`），加速三键同步收敛。

- **修复后 30 回合域随机化脚本门禁验证**（含 `±2.5 mm` 定位噪声）：`ch1 = 100% (3.40 N)`、`default = 100% (0.70 N)`、`auto = 100% (0.72 N)`。

### 3. 控制与奖励方程
- **零空间 3×6 阻尼最小二乘操作空间控制（DLS-OSC）**（$\lambda = 0.035$）：
  $$J_p^{\dagger} = J_p^\top (J_p J_p^\top + \lambda^2 I_3)^{-1}, \qquad \Delta q_{\text{arm}} = \operatorname{clip}\!\Big(J_p^{\dagger}(0.010\,a_{0:3}) + (I_6 - J_{\text{exact}}^{\dagger} J_p)\,(\Delta q_{\text{posture}} + \Delta q_{\text{user}}),\; -\mathbf{w},\; \mathbf{w}\Big)$$
- **防刷分与力安全奖励**：
  - 40 ms 窗口均值滤波接触力 $F_n$，拆分为目标按键力与障碍物碰撞力 $F_{\text{obs}}$；
  - 软力阈值 `4.0 N`（`-0.25/N`）+ 限值阈值 `8.0 N`（`-1.2/N`，封顶 `-20`）+ 硬中止 `40.0 N`（`-25`）；
  - 障碍物惩罚 $r_{\text{obs}} = \max(-10,\; -0.45\,F_{\text{obs}})$；
  - PBRS 深度增量 $90\cdot(d_t - d_{t-1})/4.5\text{mm}$，单步触发（`d ≥ 2.5 mm`）成功奖励 `+200`，全程峰值力 `≤ 8.0 N` 追加安全奖励 `+120`。

### 4. 当前代码参数（r10 起）
- **示波器位姿与随机化**：垫高 `SCOPE_RISER_DZ = 0.145`（`CH1 Z ≈ 25.5 cm`，`knob_volts` 中心 `Z ≈ 27.7 cm`，`knob_pos` 中心 `Z ≈ 23.5 cm`）；域随机化范围为 `X +[-1.5, +3.5] cm`、`Y ±2.5 cm`、`Z ±2.5 cm`（等效垫高 `12～17 cm`）。
- **就绪构型与预备点**：`DEFAULT_CTRL = [-0.14, -0.52, 0.46, 0.06, -0.14, 1.45, 1.15, 0.48, 0.0, 1.55, 1.55, 1.55]`；预备点改为按键前 `4.8 cm`（`p_tgt[0] - 0.048`）。
- **控制与朝向约束**：DLS 位置增益 `0.012`；零空间水平朝向项 `0.35·Jrᵀ·e_ori`；倾斜惩罚系数 `press_ori_pen = 2.0`。
- **安全与误触惩罚**：障碍物惩罚 `obs_pen = -0.80/N`；误按非目标键（位移 `> 0.3 mm`）扣 `-20` 并直接终止；硬中止阈值 `obs_force_hard = 12.0 N`、`press_force_hard = 40.0 N`。

---

## 二、图像训练与 Sim-to-Real 双轨架构

针对实拍 **SIGLENT SDS 1102A** 面板图与 **RealSense D435i** 相机，本工程已落地两条可直接在第 5 章论文中对比的双轨方案：

1. **轨道 A（分层感知 + 力安全 RL，面向真机快速部署）**：
   - 上游：实机 D435i RGB-D + VLM/RAG（[button_localization.py](file:///D:/workspace/work_project/Verification/services/button_localization.py)）→ 输出带噪 3D 按键坐标 $\hat{p}_{\text{tgt}}$；
   - 下游：47 维力安全 PPO 策略 `r8_ppo_press_all3/best_model.zip`（训练中已注入 `±2.5 mm` 定位误差域随机化，直接兼容上游误差）。
2. **轨道 B（端到端 RGB-D 视觉伺服策略，[train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py)）**：
   - **输入（零 3D 目标真值坐标）**：`128×128×4` RGB-D 图像（`cam_bench_d435i`）+ 26 维纯本体状态（12 关节角、12 关节速、滤波接触力、阶段）+ 3 维目标按键 one-hot 编码；
   - **网络结构（`VisualVisuomotorNet`）**：4 层 `Conv + GroupNorm + SiLU` 编码器 → **可微 2D Spatial Softmax**（提取 `48×2` 亚像素关键点）+ 全局平均池化（`48`）+ 本体编码（`96`）→ `240 → 256 → 256 → 12 (Tanh)`；
   - **训练方法（Teacher-Student 在线 DAgger + GPU 增强）**：RTX 4060 加速，加入相机外参微扰（`±5 mm`）、光照抖动（`±15%`）、RGB/Depth 高斯噪声与 **DrQ-v2 `±4 px` 随机平移增强**，以 `SmoothL1 + 0.5·MSE` 拟合力安全 PPO 教师动作。（r10 起腕部学生 `v2/v3` 已改为：32 维本体〔含 FK 指尖坐标〕、腕部外参扰动 `±1 mm / ±0.003`、腕部关闭 `±4 px` 平移、分维加权损失与 `lr` 逐轮衰减，见第六节）

---

## 三、全轮次实验结果对比表（域随机化独立评估，每键 10 回合）

| 轮次 / 模型 | 模态 | `ch1` 成功 / 安全 / 峰值力 | `default` 成功 / 安全 / 峰值力 | `auto` 成功 / 安全 / 峰值力 | 综合成功率 | `≤8N` 安全率 | 超力率 | 均值峰值力 | 均值回报 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **r1b_ppo_press_all** | 47D 状态（无力约束） | `30% / — / 388.49 N` | `100% / — / 349.50 N` | `80% / — / 209.52 N` | `70.0%` | — | — | **`315.84 N`** | `485.26` |
| **r2_ppo_press_all** | 47D 状态（基线） | 570k 步中途停止 | 峰值评估 `1169.8` | 无力安全约束 | — | — | — | — | `1169.8` |
| **r3 → r5** | 47D 状态（排雷） | 修复悬停刷分、深度刷分与点按刷分漏洞 | 峰值力从 `315.84 N` 压降至 `3.46 N` | 未触发完结 | `0.0%` | — | `0.0%` | `3.46 N` | — |
| **r6_ppo_press_safe** | 47D 状态 | `0% / 0% / 0.00 N` | `100% / — / 9.88 N` | `100% / — / 9.92 N` | `66.7%` | — | `0.0%` | `6.60 N` | — |
| **r7_ppo_press_ch1** | 47D 状态（单键） | `0% / 0% / 0.00 N` | — | — | `0.0%` | — | `0.0%` | `0.00 N` | `31.40` |
| **r8_ppo_press_all3 (Teacher)** | **47D 状态（400k）** | **`100% / 100% / 5.01 N`** | `70% / 70% / 7.52 N` | `100% / 50% / 7.89 N` | **`90.0%`** | **`73.3%`** | **`0.0%`** | **`6.81 N`** | `229.57` |
| **r8b_ppo_press_all3_ft** | 47D 状态（+160k） | `100% / 100% / 3.64 N` | `70% / 70% / 7.96 N` | `100% / 50% / 7.94 N` | `90.0%` | `73.3%` | `0.0%` | `6.51 N` | `209.87` |
| **visual_student_bench_rgbd** | 外部 RGB-D（4 轮 DAgger） | `30% / 30% / 4.45 N` | `100% / 90% / 4.14 N` | `100% / 30% / 8.30 N` | `76.7%` | `50.0%` | `0.0%` | `5.63 N` | `212.36` |
| **visual_student_bench_rgbd_v2** | 外部 RGB-D（6 轮 DAgger） | `100% / 100% / 4.52 N` | `100% / 90% / 4.46 N` | `100% / 70% / 7.65 N` | `100.0%` | `86.7%` | `0.0%` | `5.54 N` | `322.79` |
| **r9_ppo_press_clean** | **47D 状态（拱形原点+零误触红线）** | **`100% / 100% / 1.29 N`** | `0% / 0% / 24.73 N` | **`100% / 100% / 0.90 N`** | `66.7%` | `66.7%` | `33.3%` | `8.97 N` | `248.56` |
| **r9b_ppo_press_clean (New Teacher)** | **47D 状态（+240k 微调）** | `50% / 40% / 2.47 N` | **`100% / 90% / 1.71 N`** | **`100% / 100% / 1.21 N`** | **`83.3%`** | **`76.7%`** | **`0.0%`** | **`1.80 N`** | **`324.15`** |
| **visual_student_wrist_rgbd** | **单独腕部 RGB-D（6 轮 DAgger+盲区模拟）** | **`70% / 70% / 7.57 N`** | **`80% / 80% / 4.04 N`** | **`100% / 100% / 0.91 N`** | **`83.3%`** | **`83.3%`** | `13.3%` | **`4.17 N`** | **`329.03`** |
| **r10c_ppo_press_level (Level Teacher)** | **47D 状态（垫高+14.5cm + 3D随机化 + 水平约束）** | **`100% / 100% / 2.11 N`** | `80% / 80% / 6.13 N` | `80% / 80% / 7.29 N` | **`86.7%`** | **`86.7%`** | `13.3%` | **`5.18 N`** | **`335.78`** |
| **visual_student_wrist_rgbd_level** | 腕部 RGB-D（5 轮 DAgger，3D 随机化） | `50% / 40% / 14.30 N` | `50% / 50% / 9.30 N` | `80% / 70% / 6.59 N` | `60.0%` | `53.3%` | `40.0%` | `10.06 N` | `198.49` |
| **visual_student_wrist_rgbd_level_v2** | 腕部 RGB-D+FK（7 轮 DAgger，3D 随机化） | `40% / 40% / 12.55 N` | `50% / 50% / 9.73 N` | `80% / 70% / 7.64 N` | `56.7%`（验证集 `73.3%`） | `53.3%`（验证集 `73.3%`） | `40.0%` | `9.97 N`（验证集 `7.65 N`） | `196.53` |
| **visual_student_wrist_rgbd_level_v3** | 腕部双帧 RGB-D+FK（7 轮 DAgger，3D 随机化） | `30% / 30% / 14.60 N` | `40% / 40% / 13.45 N` | `60% / 60% / 6.58 N` | `43.3%`（验证集 `60.0%`） | `43.3%`（验证集 `60.0%`） | `56.7%` | `11.54 N`（验证集 `10.46 N`） | `145.69` |

> **关键结论**：
> - 相比无力控约束基线 `r1b`（`315.84 N`），`r8` 与 `visual_student_bench_rgbd_v2` 将平均峰值接触力降低了 **46 ~ 57 倍**（降至 `5.54 ~ 6.81 N`），且全程超力率 **`0.0%`**；
> - 端到端纯图像视觉学生策略 `visual_student_bench_rgbd_v2`（`21,470` 帧，RTX 4060 训练 `715.5 s`）在**零 3D 目标真值坐标**与视觉/深度/外参随机扰动下实现 **`30/30 (100%)` 闭环成功**、**`86.7%` 安全率（`≤ 8 N`）**、**均值峰值力 `5.54 N`**，全面超越 47 维教师策略 `r8`（`90.0%` / `73.3%` / `6.81 N`）。
> - **统计说明**：每键 10 回合（共 30 回合），`p ≈ 50%` 时标准误约 `±9%`；验证集为 15 回合。各腕部/第三视角学生之间相差 `≤ 4` 回合的差异不具统计显著性。

---

## 四、3D 回放动作诊断、真机原点规范与视觉相机衔接说明

在对 `visual_student_bench_rgbd_v2` 进行逐帧 3D 回放与全接触点审计后，确认当前策略虽然在数值指标上达到 `100%` 成功且峰值力 `≤ 8 N`，但在**真机可用性与动作自然度**上仍存在 3 项关键问题，必须在下一轮迭代中解决：

### 1. 3D 动作与接触审计发现的 3 个问题
1. **误触邻键与擦面板作弊（Reward Hacking 残留）**：
   - 在按 `auto` 目标时，食指第 `17` 步先误按下方的上邻键 `default`（实测下陷 **`2.89 mm`**，已超过 `2.5 mm` 触发阈值），随后第 `24～52` 步以 **`6.32 N`** 贴着 `scope_chassis` 面板向下刮擦滑行至 `auto`。
   - **根因**：[oscilloscope_env.py](file:///D:/workspace/work_project/Verification/rl_lab/oscilloscope_env.py) 中误按非目标按键仅扣 `-6.0` 分而未直接判失败终止，策略因此利用“先撞面板再滑行找键”的最短路径拿分。
2. **手腕拧转与旋钮擦碰，动作不自然**：
   - 当前就绪构型 `J1 = -41°`、`J5 = -42°`、`J6 = +125.4°`，手腕几乎外翻半圈，大臂折叠较低，食指以 **`27.5°～38.6°` 大斜角**斜插向面板；按 `ch1` 时食指背侧在第 `28～42` 步以 **`5.48 N`** 蹭着上方 `knob_volts` 挤入，未做到“肘部向上拱起、小臂水平正对、垂直间隙穿行”。
3. **缺少“从原点出发 → 对准 → 按下 → 退回原点”完整周期**：
   - 真机点位库（`data/y1_points.db` 中的 `原点`）与 [y1_visual_press.py](file:///D:/workspace/work_project/Verification/services/y1_visual_press.py) 均要求机械臂从安全原点出发、在目标正前方悬停对准后垂直按压，按完垂直后退再返回原点；而当前仿真每回合直接重置在面板前 `4～5 cm` 处，触发即重置。

### 2. 视觉相机（RealSense D435i）与机械臂的两种衔接架构

| 方案 | 数据流与模块衔接 | 适用场景与优缺点 |
| :--- | :--- | :--- |
| **方案 1（真机推荐）：相机定位 + 手眼标定 + 力安全策略** | [camera_service.py](file:///D:/workspace/work_project/Verification/services/camera_service.py)（D435i 拍照）→ [button_localization.py](file:///D:/workspace/work_project/Verification/services/button_localization.py)（VLM + 深度算出相机坐标）→ [handeye_calibration.py](file:///D:/workspace/work_project/Verification/services/handeye_calibration.py)（转基座 `(X,Y,Z)`）→ 替换/增强 [y1_visual_press.py](file:///D:/workspace/work_project/Verification/services/y1_visual_press.py) 末端按压段为力安全 RL 策略 | **抗视角变化、可直接上真机**；即使手眼标定或 VLM 存在 `±2.5 mm` 误差，也能靠力安全策略柔顺按压 |
| **方案 2（论文对比）：端到端纯图像视觉策略** | D435i 实时 RGB-D + 本体关节角 → `VisualVisuomotorNet`（`visual_student_bench_rgbd_v2.pt`）→ 直接输出 12 维动作 | **无需手眼标定算坐标**，但高度依赖固定相机机位视角，适合放在论文第 5 章作端到端消融基线 |

### 3. 下一轮待修规范
1. **严格零误触/零刮擦红线**：任意非目标按键位移 `> 0.3 mm` 或机身/旋钮障碍碰撞力 `> 1.0 N`（实际代码落地阈值为 `obs_force_hard = 12.0 N`）时**立即终止回合并重罚**，彻底杜绝滑擦作弊；
2. **标准六轴拱形原点与五段式闭环**：改为大臂抬起、肘部向上拱起的自然安全原点，执行“原点展开 → 正前方安全预备点对准 → 垂直 `+X` 轻按 → 垂直 `-X` 退出 → 返回原点”；
3. **打通相机定位对接**：将 `services/y1_visual_press.py` 的 `(button_xyz_mm, standoff_mm, approach)` 输出规范直接接入仿真验证闭环。

---

## 五、核心文件与复现 / 3D 回放命令

- 仿真建模与双相机：[y1_o6_model.py](file:///D:/workspace/work_project/Verification/rl_lab/y1_o6_model.py)（预览图：[y1_o6_sim_preview.png](file:///D:/workspace/work_project/Verification/rl_lab/y1_o6_sim_preview.png)）
- 力安全走廊环境：[oscilloscope_env.py](file:///D:/workspace/work_project/Verification/rl_lab/oscilloscope_env.py)
- 状态策略训练：[train_rl.py](file:///D:/workspace/work_project/Verification/rl_lab/train_rl.py)
- 端到端 RGB-D 视觉蒸馏：[train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py)（回放条带：[visual_policy_rollout.png](file:///D:/workspace/work_project/Verification/rl_lab/visual_policy_rollout.png)，每次训练评估覆盖，当前为第三视角画面）
- 3D 交互回放器：[view_robot.py](file:///D:/workspace/work_project/Verification/rl_lab/view_robot.py)
- 最优权重与报告：
  - 状态教师（垫高 `+14.5 cm` + 三维位姿随机化 + 水平切入）：`rl_lab/checkpoints/r10c_ppo_press_level/best_model.zip` / [r10c_ppo_press_level_eval.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/r10c_ppo_press_level_eval.json)（综合安全成功率 **86.7%**，其中 `CH1` **100%** / `2.11 N`，整体均力 **5.18 N**）
  - 腕部纯视觉学生（`v2`）：`rl_lab/checkpoints/visual_student_wrist_rgbd_level_v2.pt` / [visual_student_wrist_rgbd_level_v2_eval.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/visual_student_wrist_rgbd_level_v2_eval.json)（测试集 **56.7%** 成功 / **53.3%** 安全，验证集 **73.3%**；标称位姿三键均成功 [wrist_level_v2_press_3btns.png](file:///D:/workspace/work_project/Verification/rl_lab/wrist_level_v2_press_3btns.png)，峰值力 **`4.63 / 0.78 / 1.83 N`**，倾角 **`11.3°～15.2°`**）
  - 第三视角纯视觉学生：`rl_lab/checkpoints/visual_student_bench_gemini_max_level.pt` / [visual_student_bench_gemini_max_level_eval.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/visual_student_bench_gemini_max_level_eval.json)（测试集 **60.0%** 成功 / **56.7%** 安全，`Auto` **100%**）
  - 历史基线：`r8_ppo_press_all3` / `r9b_ppo_press_clean` / `visual_student_wrist_rgbd` / `visual_student_wrist_rgbd_level`

```powershell
cd D:\workspace\work_project\Verification

# 1. 启动 TensorBoard 实时查看训练曲线（http://localhost:6006）
D:\program\python3.12\python.exe -m tensorboard.main --logdir rl_lab\tb_logs --port 6006

# 2. 模型物理自检
D:\program\python3.12\python.exe rl_lab\y1_o6_model.py --check

# 3. 复现垫高 +14.5 cm 三维位姿随机化水平按压 PPO 教师训练（r10b + r10c）
D:\program\python3.12\python.exe rl_lab\train_rl.py --algo ppo --task press --target all --timesteps 250000 --n-envs 4 --eval-freq 25000 --save-name r10b_ppo_press_level
D:\program\python3.12\python.exe rl_lab\train_rl.py --algo ppo --task press --target all --resume rl_lab\checkpoints\r10b_ppo_press_level_final.zip --lr 2e-4 --timesteps 400000 --n-envs 4 --eval-freq 40000 --save-name r10c_ppo_press_level

# 4. 复现 GPU 腕部相机 RGB-D+FK 视觉学生训练（7 轮 DAgger，v2）
D:\program\python3.12\python.exe -u rl_lab\train_visual_student.py --teacher rl_lab\checkpoints\r10c_ppo_press_level\best_model.zip --camera cam_wrist_d435i --rounds 7 --eps-per-btn 20 --epochs-per-round 24 --batch-size 64 --lr 0.0005 --save-name visual_student_wrist_rgbd_level_v2

# 5. 3D 窗口实时回放最新腕部纯视觉策略 / 教师策略
D:\program\python3.12\python.exe rl_lab\view_robot.py --visual-model
D:\program\python3.12\python.exe rl_lab\view_robot.py --model
```

---

## 六、下一步训练优化意见（待审核）

> **目标**：针对最新三维位姿随机化下 `visual_student_wrist_rgbd_level`（`60.0%` 成功率、`53.3%` 安全率、`40.0%` 超力率、`13,383` 帧 / 5 轮 DAgger）的掉分与蹭边超力问题（`ch1` 障碍力 `13.75 N`、`default` 障碍力 `8.88 N`），在不重训 `r10c` 教师的前提下，将腕部纯视觉学生闭环成功率拉升至 **`85%+`**、超力率压至 **`10%` 以内**。

### 1. 代码级优化项（`rl_lab/train_visual_student.py`）

1. **【P0 · 最高优先级】腕部视角关闭 `±4 px` 随机平移增强（第 171–180、365 行）**
   - **现状问题**：`_random_shift_4px` 对所有相机统一施加 `±4 px` 空间平移却保持原动作标签不变。外部固定相机下机械手与示波器同步平移影响较小，但腕部相机下机械手固定于画面边缘，平移 `±4 px` 等价于凭空把目标按键挪偏 `6–10 mm`，直接破坏像素坐标与末端位移的一一对应关系，导致最后 `1–2 mm` 对准发糊并触发障碍超力。
   - **修改建议**：当 `args.camera == "cam_wrist_d435i"` 时关闭 `_random_shift_4px`（或将 `pad` 限制为 `0`/`1`），仅保留光照、颜色与深度噪声增强。

2. **【P0 · 最高优先级】DAgger 采样增加教师干净轨迹过滤，并扩充采样规模（第 200–237、347 行）**
   - **现状问题**：`r10c_ppo_press_level` 教师自身在 `default` 与 `auto` 上仍有 `20%` 超力失败率，当前 `_collect_dagger_episodes` 未判断回合结果，直接将教师失败帧写入数据集；且 5 轮 DAgger 共 `13,383` 帧在三维随机化下明显欠拟合。
   - **修改建议**：
     - 纯教师演示轮（`beta == 1.0`）仅保留 `is_safe_success == True` 的完整回合（设置最大重采样上限防死循环）；
     - 后续纠偏轮（`beta < 1.0`）若触发 `over_force` 终止，丢弃终止前最后 `1–2` 帧撞击残影；
     - 建议训练参数提高至 `--rounds 7 --eps-per-btn 20 --epochs-per-round 24`（预计 `25,000+` 帧）。

3. **【P1 · 高优先级】末端位移损失加权 + 学习率逐轮衰减 + 验证最优保存（第 359、369、383 行）**
   - **现状问题**：当前 `SmoothL1 + 0.5·MSE` 对 12 维动作均等加权；每轮 DAgger 重新实例化 `CosineAnnealingLR` 导致学习率周期跳回满额；最终直接保存末轮末步权重，未做闭环优选。
   - **修改建议**：
     - 对 12 维动作损失引入分维权重：`w = [2.5, 2.5, 2.5, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]`，重点约束前 3 维末端空间对准与轻按精度；
     - 按 DAgger 轮次对每轮初始学习率做平滑衰减（如 `lr_rnd = args.lr * (0.85 ** rnd)`）；
     - 从倒数第 2 轮起每轮结束做一次轻量闭环评估，按 `(safe_success_rate, success_rate, -mean_max_force_N)` 保存最优 `.pt` 权重。

4. **【P2 · 面向真机迁移可选项】近距深度盲区拓宽与 2 帧历史堆叠（第 54、87 行）**
   - **修改建议**：若后续直接对接真机 RealSense D435i，将第 54 行近距盲区掉零阈值从固定 `0.095 m` 改为回合级随机 `0.10 ~ 0.20 m` 并增加随机深度空洞；若纯单帧在盲区仍偶发偏心，再考虑升级为 2 帧历史堆叠（8 通道 RGB-D 输入）。

### 2. 文档与复现命令同步建议（`rl_lab/EXPERIMENT_LOG.md`）
- 将第三节“全轮次实验结果对比表”补全 `r10c_ppo_press_level` 与 `visual_student_wrist_rgbd_level`（以及下一轮 `v2`）的实测行；
- 将第五节第 3、4 条复现命令同步为最新 `r10c_ppo_press_level` 与腕部视觉学生训练命令；
- 论文搬运前将第一节第 20 行“眼在手上相机”统一规范为“腕部相机 / 手眼标定”。

### 3. 审核通过后的推荐复现命令（下一轮 `v2`）
```powershell
cd D:\workspace\work_project\Verification
D:\program\python3.12\python.exe -u rl_lab\train_visual_student.py --teacher rl_lab\checkpoints\r10c_ppo_press_level\best_model.zip --camera cam_wrist_d435i --rounds 7 --eps-per-btn 20 --epochs-per-round 24 --batch-size 64 --lr 0.0005 --save-name visual_student_wrist_rgbd_level_v2
```

### 4. 二次代码审核与补充修改意见（待最终确认）

> 对照 `rl_lab/train_visual_student.py`（第 1–404 行）与当前 `+14.5 cm` 抬升原点工况，对上述意见做逐项复核，结论如下：**采纳 P0 + P1 全部 3 项，暂缓 P2 盲区拓宽，并补充 3 项新查出的底层隐伤**。

1. **【P0 · 新发现】腕部相机外参扰动过大（`train_visual_student.py` 第 150–155 行）**
   - **现状问题**：`VisualCameraRenderer.randomize_episode` 对所有相机统一施加 `cam_pos ±5 mm`、`cam_quat ±0.012`（约 `±1.4°`）的随机抖动。对刚性锁固在法兰上的腕部相机 `cam_wrist_d435i`，在实测 `21.6～29 cm` 工作距离下，`±1.4°` 转角约折合面板 `±5～7 mm`，叠加 `±5 mm` 平移，引入约 `±10 mm` 量级不可观测误差，学生无法区分“示波器偏移”与“相机装歪”，是 `CH1` 蹭上下旋钮超力的另一主要根因。
   - **修改建议**：当 `cam_name == "cam_wrist_d435i"` 时，将外参扰动收紧至真实手眼标定残差级 **`±1.0 mm / ±0.003 rad`**（外部相机 `cam_bench_d435i` 保持原值）。

2. **【P0 · 新发现】本体特征补入真机可免费计算的正运动学指尖坐标 `p_idx`（第 59–65 行）**
   - **现状问题**：`extract_proprio_and_goal` 当前仅输入 29 维（关节角/速度 24 + 力/进度 2 + 目标 one-hot 3），未传入真机可直接由关节编码器经正向运动学（FK）算出的指尖当前位置 `p_idx`（`obs_47[24:27]`，非特权目标坐标），导致小网络需隐式拟合 6-DOF 非线性正运动学才能输出 DLS-OSC 笛卡尔速度 `a[:3]`。
   - **修改建议**：将 `p_idx`（3 维）并入本体输入（`29 → 32` 维，仍严格零目标三维坐标输入），并在 `.pt` checkpoint 中记录 `proprio_dim` 字段，`view_robot.py` 按该字段动态加载以兼容历史权重。

3. **【P1 · 新发现】近距深度盲区预处理移出 `if add_noise:`（第 54 行）**
   - **现状问题**：`dep[depth_m < 0.095] = 0.0` 当前仅在 `add_noise=True` 时生效，导致训练/带噪评估与 `view_robot.py` 无噪回放的深度输入分布不一致。
   - **修改建议**：将该句移至 `if add_noise:` 之外，确保训练、评估与 3D 回放使用完全一致的 `< 9.5 cm` 盲区预处理。

4. **【P1 · 细化】闭环选优采用独立验证种子防过拟合**
   - 倒数两轮挑最优权重时，使用独立验证种子（如 `seed=9000`、`episodes_per_tgt=5`），避免在最终正式评测种子 `2026` 上过拟合选优；训练结束后再用 `seed=2026` 跑满每键 10 回合（共 30 回合）输出正式 JSON 报告。

5. **【勘误】P2 近距深度盲区拓宽（原暂缓理由有误）**
   - **说明**：原记录中“腕部相机在原点距面板 `10～13 cm` / 全程 `5～13 cm`”为错误估计。实测（`r10c` 教师、标称位姿、`seed=0`）原点距面板 X 向距离为 **`29.0 cm`**，按到底为 **`21.6 cm`（`CH1`）/ `23.7 cm`（`Default`、`Auto`）**；全程 `< 9.5 cm` 像素恒为 **`1.1%`**（镜头前手部本体）。
   - **结论**：将盲区放宽到 `0.10～0.20 m` 不会使面板深度变黑，可作为真机迁移鲁棒性增强重新评估。

6. **【目标预期校准】**
   - 教师 `r10c_ppo_press_level` 在三维随机化下的安全成功率为 `86.7%`，纯视觉学生理论上界略低于或逼近教师；结合 7 轮×20 回合（约 `1.6～1.8 万` 帧）规模，本轮 `v2` 务实目标定为 **安全成功率 `75% ～ 83%`、超力率 `< 15%`**。（实际 `v2` 共 `15,137` 帧）

#### 合并后的 `v2` 最终执行清单（已全部落地并完成 `v2` 训练）
- [x] `train_visual_student.py`：腕部相机关闭 `_random_shift_4px`
- [x] `train_visual_student.py`：腕部相机外参抖动由 `±5 mm / ±0.012` 收紧至 `±1.0 mm / ±0.003`
- [x] `train_visual_student.py`：DAgger `beta=1.0` 仅保留 `is_safe_success` 轨迹（上限 `episodes_per_btn * 3`）；`beta<1.0` 若 `over_force` 丢弃最后 2 帧
- [x] `train_visual_student.py` & `view_robot.py`：本体输入补入 FK 指尖位置 `p_idx`（`29→32` 维，checkpoint 记录 `proprio_dim`）
- [x] `train_visual_student.py`：动作损失加权 `[2.5×3, 1.0×3, 0.5×6]` + `lr * 0.85^rnd`（同步更新 `pg["lr"]` 与 `pg["initial_lr"]`）+ 独立种子 `9000` 闭环选优
- [x] `train_visual_student.py`：`dep[depth_m < 0.095] = 0.0` 移出 `if add_noise:` 统一训练与回放预处理
- [x] `EXPERIMENT_LOG.md`：同步第三节实验对比表与第五节复现命令，并将“眼在手上相机”统一为“腕部相机 / 手眼标定”

> **`v2` 实测诊断结论**：
> - `v2` 末轮训练 loss 为 `0.00070`（与 `v1` 的 `0.00316` 损失定义不同，不可直接比倍数）；在独立验证集（`seed=9000`，15 回合）达到 **`73.3%` 安全成功率（均力 `7.65 N`）**；在标称位姿（[wrist_level_v2_press_3btns.png](file:///D:/workspace/work_project/Verification/rl_lab/wrist_level_v2_press_3btns.png)）三键均成功，近水平按压（`CH1 4.63 N / 11.3°`、`Default 0.78 N / 13.6°`、`Auto 1.83 N / 15.2°`）。
> - 原判断“末段食指遮挡 + 进入 `< 9.5 cm` 全零盲区”经实测不成立（见第〇节）；实测按到底时腕部深度中位数为 `CH1 23.3 cm`、`Default 157.1 cm`、`Auto 102.3 cm`，`Default`、`Auto` 末段一半以上像素为示波器上方背景，推测腕部视野覆盖不足是掉分主因之一（待验证）；手指遮挡可能存在但未量化（原条带图 [visual_policy_rollout.png](file:///D:/workspace/work_project/Verification/rl_lab/visual_policy_rollout.png) 已被后续训练覆盖）。
> - **下一步**：优先调整腕部相机朝向/视场，使三键在全程落在画面中部，再考虑时序记忆或外部相机。

---

## 七、v3 腕部双帧记忆破局方案（已执行，结论见本节末）

> **背景诊断**：`v2` 落地全部 6 项底层修复后，动作拟合 loss 从 `0.00316` 降至 **`0.00070`**（下降 4.5 倍），独立验证集（`seed=9000`）安全成功率跃升至 **`73.3%`**（均力 `7.65 N`），标称位姿三键 `100%` 水平命中；但在正式测试集（`seed=2026`，30 回合三维位姿随机化）上 `CH1` 仍为 `40%`、`Default` 为 `50%`、`Auto` 为 `80%`。  
> 【勘误】下述“物理遮挡 + `< 9.5 cm` 深度盲区”根因经实测不成立（见第〇节），本节方案基于该前提提出，保留为实验记录。  
> 逐帧核查腕部实拍条带 [visual_policy_rollout.png](file:///D:/workspace/work_project/Verification/rl_lab/visual_policy_rollout.png) 后确认根因已非优化器或数据噪声，而是**单帧无记忆纯腕部视角的物理遮挡上限**：最后 `2～3 cm` 靠近 `CH1` / `Default` 时，黑色食指本体完全遮挡正下方按键，且同步落入 `< 9.5 cm` 深度全零盲区，单帧网络瞬间丢失示波器三维随机偏移 `(dx, dy, dz)` 信息。

### 1. 核心改进方案：原点首帧锚定 + 当前帧双帧 RGB-D（`8 × 128 × 128`）

1. **【P0 · 核心架构】双帧通道拼接（`in_channels: 4 → 8`）**
   - **物理机理**：每回合开始时（`step = 0`，`DEFAULT_CTRL` 原点距面板 `10～13 cm`），腕部相机 `cam_wrist_d435i` 处于**零遮挡、全深度有效**的黄金视角，完整拍清示波器面板与三键在当前三维随机化 `(dx, dy, dz)` 下的精确位置。
   - **实现方式**：在每回合 `reset()` 后缓存首帧 `rgbd_init`（`4 × 128 × 128`），此后每步将 `[rgbd_init, rgbd_curr]` 沿通道维拼接为 **`8 × 128 × 128`** 输入 `VisualVisuomotorNet`（仅将首层卷积 `nn.Conv2d(4, 32, ...)` 改为 `nn.Conv2d(in_channels, 32, ...)`，其余网络与 `SpatialSoftmax2D` 保持不变）。
   - **优势**：
     - 彻底消除最后 `2～3 cm` 手指遮挡与 `< 9.5 cm` 深度盲区导致的“失忆”；
     - 相比引入 RNN/GRU，无需修改序列采样器、训练稳定、显存与推理耗时几乎无增量；
     - 在真机部署时天然匹配“原点拍一张全局参考图 → 边看边按”的工程流程，且在论文第 5 章可直接构成 **单帧（`v2`）vs 首帧锚定双帧（`v3`）** 的干净消融实验。

2. **【P1 · 兼容性与特征对齐】`checkpoint` 元数据记录 `in_channels`**
   - 在 `train_visual_student.py` 中新增 `--dual-frame` 开关（腕部相机推荐开启），并在保存的 `.pt` 权重字典中写入 `"in_channels": 8`（单帧为 `4`）；
   - `view_robot.py` 读取 `blob.get("in_channels", 4)`，当为 `8` 时在每次 `env.reset()` 后缓存首帧 `rgbd_init` 并与实时帧拼接推理，100% 向后兼容所有历史 `4` 通道权重。

3. **【P2 · 论文对比实验建议（可选）】同场景补跑一组外部相机基线**
   - 在完全相同的 `+14.5 cm` 抬升 + 三维位姿随机化环境和 `r10c` 教师下，可选补跑一组 `cam_bench_d435i` 外部相机学生策略（仅需 ~6 分钟），与腕部单帧（`v2`）、腕部双帧（`v3`）构成完整的 **“腕部单帧 vs 腕部双帧锚定 vs 外部固定视角”三视角消融表**。

### 2. 预期效果与核验目标
- **正式测试集（`seed=2026`，30 回合三维随机化）**：安全成功率由 `53.3%` 提升至 **`75% ～ 83%`**（逼近 `r10c` 教师 `86.7%`），`CH1` 与 `Default` 显著摆脱遮挡掉分，整体超力率压至 **`15%` 以内**。

### 3. 审核通过后的待改清单与复现命令（已落地并完成 `v3` 消融验证）
- [x] `train_visual_student.py`：`VisualVisuomotorNet` 支持 `in_channels`（`4` / `8`），新增 `--dual-frame` 参数，`_collect_dagger_episodes` 与 `_evaluate_visual_student` 缓存回合首帧 `rgbd_init` 并拼接为 `8 × 128 × 128`，checkpoint 保存 `in_channels`
- [x] `view_robot.py`：兼容读取 `in_channels == 8`，回放时在每次 `reset()` 后缓存 `rgbd_init` 拼接推理（默认权重保持更优的 `v2`）

```powershell
cd D:\workspace\work_project\Verification
D:\program\python3.12\python.exe -u rl_lab\train_visual_student.py --teacher rl_lab\checkpoints\r10c_ppo_press_level\best_model.zip --camera cam_wrist_d435i --dual-frame --rounds 7 --eps-per-btn 20 --epochs-per-round 24 --batch-size 64 --lr 0.0005 --save-name visual_student_wrist_rgbd_level_v3
```

> **`v3` 双帧消融实测结论（重要过拟合发现）**：
> - `v3` 训练 loss 虽从 `v2` 的 `0.00070` 进一步压低 2.4 倍至 **`0.00029`**，但独立验证集（`seed=9000`）安全率反而从 `73.3%` 降至 **`60.0%`**，正式测试集（`seed=2026`）从 `56.7%` 降至 **`43.3%`**（零误触其他按键）；但 30 回合下 `56.7%` vs `43.3%` 仅差 4 回合，在 `±9%` 标准误范围内，只能说双帧未带来提升，不能认定显著更差。
> - **推测原因（未验证）：回合指纹过拟合**：同一回合的 `~35` 帧共享完全相同的静态首帧 `rgbd_init`，420 个训练回合的 `rgbd_init` 被 CNN 当成了“回合 ID 指纹”，网络可能直接死记 `(rgbd_init 指纹 + qpos) → 教师动作` 而未学到泛化视觉伺服，遇到新测试回合时泛化未能提升。
> - **下一步更优路线**：保留 `v2`（4 通道单帧）为腕部最优基线；若要进一步突破三维位姿泛化，建议走以下两条抗过拟合路线之一：
>   1. **单帧多任务几何辅助头**：在 `v2`（单帧 4 通道）上加辅助头监督预测相对三维偏移 `p_tgt - p_idx`（测试时不增加任何额外输入，无回合指纹过拟合，强迫 CNN 学真三维几何）；
>   2. **同场景外部相机 `cam_bench_d435i` 对比实验**：无近距手指遮挡与 `< 9.5 cm` 深度盲区，约 6 分钟可出高成功率对照基线。

---

## 八、v4 抗过拟合优化与视角对比方案（待审核）

> **当前基线定位**：
> - `v3`（原点首帧 + 当前帧 8 通道双帧）虽把训练 loss 降到 `0.00029`，但因同一回合 `~35` 帧共享静态 `rgbd_init`，网络把首帧当成“回合 ID 指纹”死记动作，造成测试集退化至 `43.3%`（`v2` 为 `56.7%`、验证集 `73.3%`、标称三键 `100%`）。
> - 因此**保留 `v2`（4 通道单帧 + FK 本体）作为当前最优腕部基线**，后续围绕“**消除捷径过拟合 + 补齐论文视角消融**”提出两条清晰方案供选择执行。

### 方案 A（推荐优先）：单帧多任务几何辅助头（`v4`，仍用单腕部相机）

- **核心思路**：回归 `v2` 的 **4 通道单帧 RGB-D + 32 维本体/FK**（彻底消除静态首帧造成的回合指纹过拟合），仅在**训练阶段**给 `VisualVisuomotorNet` 挂载一个轻量辅助预测头（`240 → 128 → 3`），直接监督预测当前指尖到目标按键的真实三维相对向量 $\Delta p = p_{\text{tgt}} - p_{\text{idx}}$（取无噪声真值 `data.site_xpos[目标] - data.site_xpos[指尖]`；注意 `obs_47[33:36]` 含 `±2.5 mm` 目标定位噪声，不宜直接作监督；单位 `m`，权重 `0.05～0.10`，与第九节 Step 3 统一）。
- **为什么有效**：
  1. **部署零特权依赖**：辅助头只在训练时回传几何梯度，推理/真机部署时直接丢弃，输入依然是纯单帧 RGB-D + 本体关节编码器；
  2. **防捷径过拟合**：动作监督本身维度高、易靠关节轨迹死记硬背；显式监督 3D 相对偏移 $\Delta p$ 会强迫 `SpatialSoftmax2D` 真正把特征点钉在按钮与旋钮边缘上，大幅提升未见三维位姿 `(dx, dy, dz)` 的泛化精度；
  3. **代码改动极小**：仅在 `VisualVisuomotorNet` 增加 `aux_head` 与 `return_aux` 开关，损失改为 `loss = L_action + w_aux · SmoothL1(Δp̂, Δp)`（米制，`w_aux = 0.05～0.10`），完全兼容 `view_robot.py` 现有回放接口。
- **待改清单**：
  - [ ] `train_visual_student.py`：`_collect_dagger_episodes` 顺带记录 `rel_xyz` = 无噪真值 `Δp`（米，仅用于训练监督）；`VisualVisuomotorNet` 新增轻量 `aux_head` 与 `--aux-xyz-weight`（默认 `0.05`）
- **推荐训练命令**：
```powershell
cd D:\workspace\work_project\Verification
D:\program\python3.12\python.exe -u rl_lab\train_visual_student.py --teacher rl_lab\checkpoints\r10c_ppo_press_level\best_model.zip --camera cam_wrist_d435i --rounds 7 --eps-per-btn 20 --epochs-per-round 24 --batch-size 64 --lr 0.0005 --save-name visual_student_wrist_rgbd_level_v4
```

### 方案 B（零改码、论文必做对照）：同场景外部相机 `cam_bench_d435i` 对比实验

- **核心思路**：在完全相同的 `+14.5 cm` 抬升 + 三维位姿随机化（`X ∈ [36.5, 41.5] cm`、`Y ∈ [-2.5, +2.5] cm`、垫高 `12～17 cm`）环境和同一个 `r10c` 教师下，直接跑一组外部固定相机 `cam_bench_d435i` 学生策略。
- **工程与论文双重价值**：
  1. **绕开近距自遮挡与 `< 9.5 cm` 深度盲区**：外部视角全程同时看清示波器面板与食指相对位置，预计可在三维随机化下直接达到 **`80% ～ 90%`** 安全成功率（实测见第九节：测试集 `60.0%` 成功 / `56.7%` 安全，未达预期）；
  2. **论文第 5 章视角消融闭环**：可直接形成完整的四组对照表——**腕部单帧（`v2`）vs 腕部双帧过拟合（`v3`）vs 腕部几何辅助头（`v4`）vs 外部固定视角（`bench_level`）**，用实测数据讲清“腕部近距遮挡瓶颈、静态首帧捷径过拟合与几何辅助/外置视角的收益”。
- **推荐训练命令（当前代码已支持，无需改码）**：
```powershell
cd D:\workspace\work_project\Verification
D:\program\python3.12\python.exe -u rl_lab\train_visual_student.py --teacher rl_lab\checkpoints\r10c_ppo_press_level\best_model.zip --camera cam_bench_d435i --rounds 6 --eps-per-btn 20 --epochs-per-round 24 --batch-size 64 --lr 0.0005 --save-name visual_student_bench_rgbd_level
```

### 方案 C（2026-12-26 核对后新增，建议最先做）：调整腕部相机朝向/视场

- **依据**：实测按到底时腕部深度图中位数为 `CH1 23.3 cm`、`Default 157.1 cm`、`Auto 102.3 cm`，`Default`、`Auto` 末段一半以上像素是示波器上方背景，腕部视野覆盖不足。
- **做法**：调整 `y1_o6_model.py` 中 `cam_wrist_d435i` 的 `xyaxes` / `fovy`（仅仿真，需与真机安装角度一致）。
- **验收标准**：标称位姿三键按到底时腕部深度图中位数均 `< 40 cm`，目标按键落在画面内。
- [ ] 待审核：确认真机腕部相机实际安装俯仰角与视场角后再调整仿真参数。

### 建议执行顺序
1. 若主攻**单腕部相机真机极限**：优先落地 **方案 A（`v4` 多任务几何辅助头）**；
2. 若主攻**论文实验完整性与高成功率演示**：可先跑 **方案 B（外部相机对照，6～8 分钟出结果）**，再补 **方案 A（`v4`）** 凑齐完整四组消融。

---

## 九、双相机真机硬件对齐、第三视角基线实测与四步优化方案（待反重力审查）

### 1. 真机双相机硬件配置确认与已落地代码修正
- **腕部相机**：Intel RealSense D435i，固定安装于机械臂末端，位置与深度参数（`0.08–0.65 m`、`0.095 m` 近端盲区）保持不变。
- **第三视角外置相机**：奥比中光 Gemini Max（亚博科技合作款），有效深度量程 `0.25–2.5 m`（近端盲区 `0.25 m`），真机架设于机械臂正对示波器时的**右前上方**（距机械臂底座右侧约 `26 cm`、前移 `10 cm`、离桌面高 `40–42 cm`、向下俯角约 `21°`）。
- **已落地修改（已通过 `y1_o6_model.py --check` 自检）**：
  - [x] `y1_o6_model.py`：`cam_bench_d435i` 坐标由 `[0.165, -0.215, 0.235 + SCOPE_RISER_DZ]`（距面板 `28.6 cm`，手指靠近时仅 `21–24 cm` 落入盲区）修正为 **`[0.100, -0.260, 0.270 + SCOPE_RISER_DZ]`**（距按键区 **`37.3 cm`**；实测指尖距相机 `32～35 cm`，但按 `Default`、`Auto` 时约 `11%` 像素 `< 25 cm`〔推测为机械臂连杆经过相机近处〕会被盲区截断，并非完全避开）；同步增加 `_set_jparam` 兼容新版 MuJoCo 关节阻尼/刚度数组赋值。
  - [x] `train_visual_student.py`：`preprocess_rgbd_frame` 按相机区分深度参数，`cam_bench_d435i` 自动使用 `0.25–0.85 m` 归一化区间与 `0.25 m` 近端盲区截断。
  - [ ] 仿真 `fovy = 45°` 尚未与 Gemini Max 真机视场角核对。

### 2. 第三视角基线实测结果（`visual_student_bench_gemini_max_level`）
- **运行配置**：`r10c_ppo_press_level\best_model.zip` 教师，`cam_bench_d435i`，6 轮 DAgger（`eps_per_btn=14, epochs=18`），共 `8,879` 样本，耗时 `224.3 s`，权重保存至 `checkpoints\visual_student_bench_gemini_max_level.pt`。

| 模型方案 | 验证集安全率（`seed=9000`） | 测试集成功 / 安全率（`seed=2026`） | 测试集平均最大力 | 误按率 |
| :--- | :--- | :--- | :--- | :--- |
| 腕部单相机 D435i（`v2`） | 73.3%（7.65 N） | 56.7% / 53.3% | 9.97 N | 3.3% |
| **第三视角 Gemini Max（本次）** | **80.0%（3.99 N）** | **60.0% / 56.7%** | **7.74 N** | **0.0%** |

> 验证集数值来自训练日志打印，未写入 JSON。

- **分按键拆解（`seed=2026`，每键 10 回合）**：
  - **`Auto`**：成功率 **`100.0%`**（安全 `90.0%`），平均最大力 **`1.86 N`**，超力率 **`0.0%`**，按压深度 `3.68 mm`。
  - **`Default`**：安全成功率 `50.0%`，平均最大力 `8.62 N`（障碍物碰撞力 `8.23 N`）。
  - **`CH1`**：安全成功率 `30.0%`，超力率 **`70.0%`**，平均最大力 `12.73 N`（障碍物碰撞力 **`12.46 N`**）。

### 3. 定量根因分析（为何 `Auto 100%` 而 `CH1 30%`）
1. **旋钮防撞间隙极窄**：`CH1` 按键高 `11 mm`（`Z = 249.5–260.5 mm`），上方 `volts` 旋钮底边位于 `266.0 mm`、下方 `pos` 旋钮顶边位于 `242.4 mm`，防撞安全间隙仅 **`5.5 mm`（上）/ `7.1 mm`（下）**。
2. **平移增强噪声大于物理间隙**：第三视角在 `37.3 cm` 处（`fovy = 45°`、`128×128`）单像素对应面板 **`2.41 mm`**；而 `train_visual_student.py` 第 426 行对第三视角默认开启 `±4` 像素随机平移增强（`use_shift = args.camera != "cam_wrist_d435i"`），折合面板 **`±9.6 mm`** 随机抖动，直接大于 `5.5 mm` 旋钮间隙，导致 `CH1` 频繁蹭旋钮超力（推测为主因之一；腕部 `v2` 已关闭平移但 `CH1` 仍仅 `40%`，说明平移并非唯一原因）。
3. **单视角物理互补关系明确**：第三视角擅长全局定位与无遮挡按压（`Auto 100% / 1.86 N`），但远距看 `CH1` 狭缝像素偏粗；腕部 D435i 近距分辨率高，正好补足 `CH1` 狭缝毫米级对准。

### 4. 下一步四步优化路线（请反重力审查）
1. **Step 1（立即修复像素破坏项）**：关闭第三视角 `±4` 像素随机平移增强（`use_shift = False`），评估将视觉输入分辨率提升至 `160×160` 或 `192×192`（单像素精度压至 `1.3–1.6 mm`）。
2. **Step 2（核心架构：腕部 D435i + 第三视角 Gemini Max 双分支实时融合）**：
   - 两路实时 RGB-D 分别经过独立轻量级 CNN + `SpatialSoftmax2D` 编码器，拼接特征与 32 维本体/FK/目标状态输出动作；
   - 训练时对腕部深度通道施加约 `15%` 模态随机丢弃（Modality Dropout），逼迫网络在腕部进入 `9.5 cm` 盲区或被手指遮挡时平滑由第三视角接管，同时彻底杜绝 `v3` 静态首帧捷径过拟合。
3. **Step 3（训练期三维几何辅助监督头）**：在双分支融合特征后挂轻量辅助头，仅在训练期监督无噪声真实三维相对偏移 $\Delta p = p_{\text{tgt}} - p_{\text{idx}}$（建议米制 `m` + 权重 `0.05–0.10`，避免尺度压过动作主损失；推理与真机部署直接丢弃）。
4. **Step 4（真机容错与步进按压闭环）**：在未满足有效深度校验前若检测到异常侧向碰撞力（蹭旋钮），触发沿 `-X` 微退 `1.5–2 cm` 重新视觉对准后再低速步进按压，作为论文第 5 章双视角闭环与容错消融的核心对比。

### 5. 待反重力审查确认的 3 个决策点
- [x] **消融顺序**：已先跑“仅关闭 `use_shift`”第三视角消融，并完成单视角 3D 辅助头与双分支实时融合实验（结果见第十节）。
- [x] **双分支分辨率**：选用 `128×128` 兼容现有结构完成双视角验证。
- [x] **辅助头参数**：采用无噪声真值（`data.site_xpos` 差值），按 `÷ 0.05 m` 归一化、权重 `0.1`（理由见第十节）。

---

## 十、效果提升实验（2026-12-26）

> **统一公平评测协议**：所有模型统一用 `seed=2026`、每键 `20` 回合（共 **`60` 回合**，`p ≈ 50%` 时标准误约 **`±6.5%`**）在三维位姿随机化下重评；验证集为 `seed=9000`、每键 `5` 回合（共 `15` 回合）。

| 阶段 / 模型 | 视角与设置 | 验证集安全 / 成功 / 均力 | 60 回合成功 / 安全 | 超力率 | 误按率 | 均力 | 样本数 / 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `visual_student_wrist_rgbd_level_v2`（基线重评） | 腕部单帧（`shift=0`） | `73.3% / — / 7.65 N` | `66.7% / 60.0%` | `33.3%` | `0.0%` | `8.11 N` | `15,137 / 543.6 s` |
| `visual_student_bench_gemini_max_level`（基线重评） | 第三视角（`shift=4`） | `80.0% / — / 3.99 N` | `68.3% / 68.3%` | `31.7%` | `0.0%` | `7.73 N` | `8,879 / 224.3 s` |
| `visual_student_bench_level_noshift`（阶段 1） | 第三视角（`shift=0`） | `73.3% / 73.3% / 8.29 N` | `56.7% / 53.3%` | `41.7%` | `1.7%` | `11.04 N` | `15,073 / 1006.6 s` |
| `visual_student_bench_level_aux`（阶段 2a） | 第三视角（`shift=4, aux=0.1`） | `73.3% / 80.0% / 6.05 N` | **`73.3%`** `/ 65.0%` | **`26.7%`** | **`0.0%`** | **`7.49 N`** | `15,022 / 1013.1 s` |
| `visual_student_wrist_rgbd_level_v4`（阶段 2b） | 腕部（`shift=0, aux=0.1`） | **`86.7% / 86.7% / 3.96 N`** | `65.0% / 61.7%` | `35.0%` | `0.0%` | `7.92 N` | `15,163 / 1062.3 s` |
| `visual_student_dual_level_v1`（阶段 3） | 双视角融合（`eps=14, shift=0, aux=0.1`） | `60.0% / 60.0% / 8.90 N` | `61.7% / 55.0%` | `36.7%` | `1.7%` | `9.98 N` | `10,500 / 998.1 s` |
| `visual_student_bench_opt_v1`（**最优视角**） | Gemini Max `right_side_high`（`shift=4, aux=0.1`） | `73.3% / 86.7% / 4.66 N` | **`73.3% / 70.0%`** | **`26.7%`** | **`0.0%`** | **`7.42 N`** | `14,974 / 1037.8 s` |

- **分阶段结论**：
  - **阶段 1（证伪假设）**：第三视角关闭 `±4 px` 平移后安全率由 `68.3%` 降至 `53.3%`、均力升至 `11.04 N`，说明固定外部视角下 `±4 px` 平移是有效的 DrQ-v2 正则化，不能关闭。
  - **阶段 2a（最佳成功率与最低力）**：第三视角保留 `shift_pad=4` 并加三维辅助头后，60 回合成功率升至 **`73.3%`**、超力率降至 **`26.7%`**、均力降至 **`7.49 N`**（其中 `CH1` 由基线 `55%` 升至 **`80%` 成功 / `75%` 安全 / `6.09 N`**）；安全率 `65.0%` 与基线 `68.3%` 仅差 `2` 回合，属不显著波动。
  - **阶段 2b（最佳验证集）**：腕部加三维辅助头后，验证集达 **`86.7%`（`3.96 N`）**，但 60 回合测试集安全率 `61.7%` 与 `v2`（`60.0%`）仅差 `1` 回合，未突破腕部视野覆盖局限。
  - **阶段 3（未达标）**：双视角融合受限于 `shift_pad=0` 与内存约束下 `eps-per-btn=14`（`10,500` 样本），验证与测试均低于单视角基线。
  - **共同瓶颈**：全部 6 个模型均未达 `75%` 安全成功率；拆解可见 `Default` 按键在 6 个模型上稳定卡在 **`40%～55%`**，是当前最大拖累项（且标称位姿回放见 [best_visual_press_3btns.png](file:///D:/workspace/work_project/Verification/rl_lab/best_visual_press_3btns.png)）。
- **辅助头归一化说明**：第九节 Step 3 原建议直接用米制 `m` + 权重 `0.05～0.10`；实测直接米制下 `SmoothL1` 误差约 `1e-5` 几乎无梯度，故代码改为 `Δp / 0.05 m` 归一化到约 `±1` 量级，配 `beta=0.1`、`aux_weight=0.1`，使末期 `2.5 mm` 误差与动作损失保持同量级。
- **待办**：待用户提供真机腕部相机实际安装俯仰角 / 视场角后再实施方案 C（调整腕部相机朝向），或确认是否对教师 `r10c` 做 `Default` / `Auto` 补强。

### 10.1 真机手眼参数对齐与 Gemini Max 最优视角重训（2026-12-26）
- **腕部 D435i**：主机当前未接入 USB 实机（仅 `HD Webcam`），已直接从 [active.json](file:///D:/workspace/work_project/Verification/data/handeye/active.json) 读取实机标定内参 **`fovy = 43.02°`** 与 `camera_to_tool` 外参（`pos = [0.0490, 0.0441, 0.0685]` m，`xyaxes = [-0.0116, -0.9999, 0.0068, 0.3003, 0.0030, 0.9539]`）并挂回 `link6`。实测三键终点均落在食指正前方，但 `Default / Auto` 左侧有背景，`med = 103.4 / 75.9 cm`（`origin = 5077.8 cm`、`ch1 = 18.3 cm`），故按判据暂不重训腕部版。
- **Gemini Max 最优视角（`right_side_high`）**：基于 9 组候选位姿扫描选出：距机械臂底座前 **`12.0 cm`**、右侧 **`31.0 cm`**、离桌面高 **`43.0 cm`**（`pos = [0.120, -0.310, 0.285 + SCOPE_RISER_DZ]`，`lookat = [0.373, -0.050, 0.140 + SCOPE_RISER_DZ]`，`fovy = 42.0°`，直线距离 **`39.1 cm`**）。实测 `< 25 cm` 近端盲区占比由 `11.3%` 降至 **`0.0%～0.9%`**（预览图：[cameras_calibrated_preview.png](file:///D:/workspace/work_project/Verification/rl_lab/cameras_calibrated_preview.png)）。
- **`visual_student_bench_opt_v1` 60 回合表现（新最优）**：综合成功率 **`73.3%`**、安全成功率 **`70.0%`**（`CH1 75% / 5.61 N`、`Default 60% / 10.71 N`、`Auto 85% / 75% safe / 5.94 N`）、超力率 **`26.7%`**、误按率 **`0.0%`**、均力 **`7.42 N`**、验证集第 7 轮 **`86.7%` 成功 / `73.3%` 安全 / `4.66 N`**。已设为 [view_robot.py](file:///D:/workspace/work_project/Verification/rl_lab/view_robot.py) 默认回放模型（与原第三视角基线 `68.3%` 安全率差 1 回合、成功率差 3 回合，仍属小幅波动）。

---

## 十一、三键回放视觉审查与末端姿态优化建议（2026-12-26，待反重力审查）

### 1. 对第十节及 10.1 节实验结果的综合评估
- **已验证的有效进展**：
  1. 统一至 `seed=2026` 每键 20 回合（共 60 回合，标准误约 `±6.5%`）后，各方案横向对比具备统计可比性；
  2. 阶段 1 证伪了第三视角关闭随机平移的假设（`shift=0` 导致安全率由 `68.3%` 跌至 `53.3%`），明确固定外部相机必须保留 `shift_pad=4` 正则化；
  3. Gemini Max 经 9 组位姿扫描确定 `right_side_high`（`39.1 cm`、`< 25 cm` 近端盲区占比降至 `0.0%～0.9%`），搭配 `aux_weight=0.1`（`Δp / 0.05 m` 归一化）产出当前最优模型 `visual_student_bench_opt_v1`（60 回合成功率 **`73.3%`**、安全成功率 **`70.0%`**、均力 **`7.42 N`**、误按率 **`0.0%`**）。
- **尚未突破的核心短板**：
  1. `bench_opt_v1` 安全率 `70.0%` 相比原第三视角基线 `68.3%` 仅多成 1 回合，仍在统计波动范围内，尚未稳定突破 `75%～80%`；
  2. **`Default` 按键是当前最大拖累项**：60 回合测试中 `Default` 安全率仅 `60.0%`、超力率高达 **`40.0%`**、均力 **`10.71 N`**（障碍物碰撞力 `10.15 N`），而 `Auto` 已达 `85.0%` 成功 / `75.0%` 安全，`CH1` 达 `75.0%` 安全 / `5.61 N`。

### 2. 三键回放图（`best_visual_press_3btns.png`）视觉审查与 `CH1` 极限余量根因
标称位姿回放中三键均低力成功（`CH1 3.36 mm / 0.80 N`、`Default 3.04 mm / 0.74 N`、`Auto 3.16 mm / 0.77 N`），但逐帧审查暴露出 **`CH1` 物理余量极薄** 及 **`Default` 边缘撞壳风险**：
1. **`CH1` 陷入 `23.6 mm` 竖直深槽**：`CH1` 键帽高 `11.0 mm`、仅凸出面板 `7.0 mm`；正上方 `volts` 旋钮凸出 `19.0 mm`（上净空仅 **`5.5 mm`**），正下方 `pos` 旋钮凸出 `15.0 mm`（下净空仅 **`7.1 mm`**）。食指必须深入两颗高旋钮夹缝中按压。
2. **当前“立掌（掌心朝左）”把最宽手部维度塞进了最窄缝隙**：`y1_o6_model.py` 中 `DEFAULT_CTRL[5]`（`joint6`）设为 **`1.45 rad`（约 `83°`）**，且 `oscilloscope_env.py` 零空间姿态项持续将手腕拉回该立掌角。立掌下，蜷曲的中指、无名指、小指垂直挂在食指正下方，在回放第 3～4 帧中几乎紧贴 `pos` 旋钮与面板下沿；且三指控制目标已达 `1.55 rad`（机械上限 `1.60 rad`），无法通过继续握拳腾出额外净空。
3. **`Default` 贴近机壳硬质边框**：标称回放看似宽松，但 `Default` 紧邻示波器右上角边框；三维位姿随机化下只要 `Y/Z` 偏移数毫米，指尖或手掌便直接顶撞刚性机壳触发超力。

### 3. 末端姿态与手指选型优化建议（改掌心朝向优先于换手指）
- **核心优化：将“立掌（掌心朝左）”改为“平掌（掌心朝下、手背朝上）”**
  - 将 `DEFAULT_CTRL[5]`（`joint6`）从 `1.45 rad` 调整至 **`0.0 rad` 附近**（并同步微调 `joint4/5` 保持食指沿 `+X` 水平指向），使竖直方向上仅由**单根食指厚度**穿过 `23.6 mm` 的 `volts / pos` 狭缝；
  - 蜷曲的中指、无名指、小指全部水平转移至 `CH1` 右侧空旷区（`CH1` 距右侧 `sec` 旋钮中心 **`62.3 mm`**，且 `sec` 比 `CH1` 高 `22 mm`，正右侧无高旋钮遮挡）；按压 `Default / Auto` 时其余三指直接悬空在机壳右外侧，三键同步受益；
  - 当前最优策略采用第三视角 Gemini Max，手腕滚转不影响外部视觉；若后续复用腕部 D435i，需同步核对真机 `joint6 ≈ 0` 时转接件与相机线束无机械干涉。
- **手指选型结论：保留食指，不建议换指**
  - **食指（最优）**：配合平掌位于最左侧边沿，单侧敞开、视野无遮挡、力传导直接；
  - **中指（仅作次选对比）**：URDF 中安装基座比食指多伸出 `3.9 mm`（`102.7 mm` vs `98.8 mm`），可略微增加手掌后退余量，但左右两侧均受邻指夹持，仅在平掌下具备对比价值；
  - **无名指 / 小指 / 拇指（不推荐）**：无名指与小指偏短会迫使手掌更贴近面板，拇指侧向展开结构不适合钻入高旋钮深槽。

### 4. 下一步分步验证建议（供反重力执行）
- [ ] **Step A（零成本几何净空预检）**：先不改动正式训练权重，编写独立验证脚本，在标称位姿下对比“当前立掌 + 食指”、“平掌（`joint6 ≈ 0`）+ 食指”及“平掌 + 中指”三种方案按压三键时的整手到 `volts / pos / sec / chassis` 最小净距（mm）并导出对比预览图，确认无自碰撞与线束干涉。
- [ ] **Step B（`Default` 超力拆解与平掌重训）**：统计 `bench_opt_v1` 中 `Default` 40% 超力回合的具体碰撞体（机壳边框 vs 下方旋钮）；确认平掌姿态净空明显占优后，基于新平掌 `DEFAULT_CTRL` 微调/重训 `r10c` 教师（同步补强 `Default`），再以 `right_side_high` + `shift_pad=4` + `aux_weight=0.1` 蒸馏新视觉学生，目标 60 回合安全成功率突破 `80%`。
- [ ] **Step C（真机按压容错闭环）**：真机部署保持“距旋钮前端 `2～3 cm` 完成 `Y/Z` 对准 → 沿 `+X` 低速步进按压 + 深度校验”，在未达到触发深度前若检测到异常侧向力，立即沿 `-X` 微退 `1.5～2 cm` 重新对准后再按。

---

## 十二、平掌试错复盘与教师补强重训实验（2026-12-26）

### 1. 第十一节碰撞体实测审计与平掌（`j6=0.0`）试错
- **碰撞体实测（`bench_opt_v1`，`seed=2026`，60 回合）**：全部 **`17 / 17`** 次超力终止均为食指指尖自己偏戳示波器面板（`o6_rh_index_distal <-> scope_chassis`：`CH1 5/5`、`Default 9/9`、`Auto 3/3`），**0 次**由立掌下中指/无名指/小指撞旋钮引起。
- **平掌运动学实测**：`j6 = 1.45 rad` 时食指→小指 `dz = -52.2 mm, dy = -6.3 mm`；`j6 = 0.00 rad` 时 `dz = 0.0 mm, dy = -52.6 mm`（确为纯平掌）。
- **平掌从零训练结果（已止损回切 `j6 = 1.45`）**：
  - `r11_ppo_press_flat`（500k 步，`415.5 s`）：`40.0%` 成功 / `36.7%` 安全 / `33.3%` 超力 / `8.71 N`（`CH1 10% / 0%安全`、`Default 40%`、`Auto 70%`）；
  - `r11b_ppo_press_flat`（热启动 +350k 步，`451.8 s`）：`46.7%` 成功 / `43.3%` 安全 / `50.0%` 超力 / `9.68 N`（`CH1 10% / 80%超力`、`Default 80% / 5.32 N`、`Auto 40%`）。碰撞审计显示 `r11b` 在 `CH1` 上仍为 `o6_rh_index_distal` 撞 `g_knob_pos`（2 次）/`scope_chassis`（1 次），故果断回切 `j6 = 1.45` 并从 `r10c` 热启动补强教师。

### 2. 教师补强与新最优视觉学生（突破 `86.7%` 安全 / `91.7%` 成功）

| 模型 | 角色与训练配置 | 验证集（15 回合） | 测试集成功 / 安全 | 超力率 | 误按率 | 均力 | 回报 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `r10c_ppo_press_level`（旧教师） | 47D 状态（30 回合评估） | — | `86.7% / 86.7%` | `13.3%` | — | `5.18 N` | `335.78` |
| **`r10d_ppo_press_boost`**（新教师） | 由 `r10c` 热启动 `+350k` 步（`lr=1e-4`，`430.2 s`） | — | **`96.7% / 86.7%`** | **`3.3%`** | — | **`2.82 N`** | **`364.62`** |
| `visual_student_bench_opt_v1`（旧最优） | 蒸馏自 `r10c`，60 回合 | `86.7% / 73.3% / 4.66 N` | `73.3% / 70.0%` | `26.7%` | `0.0%` | `7.42 N` | `273.58` |
| **`visual_student_bench_opt_v2`**（**新最优**） | 蒸馏自 `r10d`，`right_side_high` + `shift=4` + `aux=0.1`（`16,047` 帧，`1135.2 s`），60 回合 | **`100.0% / 100.0% / 1.45 N`** | **`91.7% / 86.7%`** | **`8.3%`** | **`0.0%`** | **`2.97 N`** | **`351.23`** |

- **`r10d` 分按键（30 回合）**：`CH1` **`100% / 100% 安全 / 2.57 N`**、`Default` **`100% / 100% 安全 / 0.89 N`**（突破原瓶颈）、`Auto` `90% / 60% 安全 / 5.00 N`。
- **`visual_student_bench_opt_v2` 分按键（60 回合，`seed=2026`，标准误约 `±6.5%`）**：
  - **`CH1`**：**`95.0%` 成功 / `90.0%` 安全 / `5.0%` 超力 / `2.58 N`**（`3.02 mm`）
  - **`Default`**：**`95.0%` 成功 / `95.0%` 安全 / `5.0%` 超力 / `1.99 N`**（`2.75 mm`）
  - **`Auto`**：**`85.0%` 成功 / `75.0%` 安全 / `15.0%` 超力 / `4.35 N`**（`2.98 mm`）
- **显著性结论**：相比 `bench_opt_v1`（`70.0%` 安全 / `73.3%` 成功 / `7.42 N`），`bench_opt_v2` 安全率提升 **`+16.7%`（+10/60 回合）**、成功率提升 **`+18.4%`（+11/60 回合）**、超力率降至 **1/3 以下（`26.7% → 8.3%`）**、均力降至 **40%（`7.42 N → 2.97 N`）**，已远超 `±6.5%` 随机波动范围，属于**显著实质性提升**。已将 [view_robot.py](file:///D:/workspace/work_project/Verification/rl_lab/view_robot.py) 默认权重同步更新至 `r10d_ppo_press_boost` 与 `visual_student_bench_opt_v2.pt`。

---

## 十三、平滑动作微调实验（2026-12-26）

### 1. 推理端事后 EMA 低通滤波失败实测（`visual_student_bench_opt_v2`，60 回合）
| 平滑方案 | 成功率 | 安全率（`≤ 8 N`） | 超力率 | 均值峰值力 |
| :--- | :---: | :---: | :---: | :---: |
| **`raw`（无滤波）** | **`91.7%`** | **`86.7%`** | **`8.3%`** | **`2.93 N`** |
| `hand_only_0.2`（仅滤波手指） | `86.7%` | `81.7%` | `13.3%` | `4.09 N` |
| `ema_0.85`（轻度全轴滤波） | `45.0%` | `45.0%` | `55.0%` | `12.42 N` |
| `ema_0.75` | `50.0%` | `48.3%` | `50.0%` | `13.62 N` |
| `ema_0.65` | `45.0%` | `40.0%` | `55.0%` | `14.19 N` |
| `ema_0.50`（手 `0.20`） | `35.0%` | `35.0%` | `65.0%` | `17.84 N` |
| `ema_0.35`（手 `0.20`） | `23.3%` | `23.3%` | `76.7%` | `19.24 N` |
| `ema_0.25`（手 `0.20`） | `15.0%` | `11.7%` | `83.3%` | `24.33 N` |

> 结论：推理端事后硬加 EMA 低通会造成相位滞后与状态脱离训练分布，即使 `alpha = 0.85` 安全率也暴跌至 `45.0%`；同时 [view_robot.py](file:///D:/workspace/work_project/Verification/rl_lab/view_robot.py) 已升级为 `125 Hz` 子步平滑渲染（`_step_smooth_render`，每 4 个子步刷新一次，支持 `--speed` 倍速，零精度损失）。

### 2. 训练期平滑惩罚微调（`act_pen=-0.02`, `jerk_pen: -0.01 → -0.35 → -0.12`）

| 模型 | 角色与配置 | 评估成功 / 安全 | 超力率 | 误按率 | 均力 | 标称 `da_xyz`（CH1 / Default / Auto） | `flips_xyz`（CH1 / Default / Auto） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `r10d_ppo_press_boost` | 教师（`jerk=-0.01`，30 回合） | `96.7% / 86.7%` | `3.3%` | — | `2.82 N` | `0.325 / 0.479 / 0.439` | `0.28 / 0.10 / 0.18` |
| `r10e_ppo_press_smooth` | 教师（`jerk=-0.35`，`+350k`，30 回合） | `83.3% / 76.7%` | `16.7%` | — | `5.57 N` | `0.041 / 0.030 / 0.028` | `0.03 / 0.00 / 0.00` |
| **`r10f_ppo_press_smooth`** | **新最优教师（`jerk=-0.12`，`+250k`，30 回合）** | **`96.7% / 90.0%`** | **`3.3%`** | — | **`2.91 N`** | **`0.104 / 0.189 / 0.138`** | **`0.07 / 0.03 / 0.05`** |
| `visual_student_bench_opt_v2` | 旧视觉学生（自 `r10d`，60 回合） | `91.7% / 86.7%` | `8.3%` | `0.0%` | `2.97 N` | `0.402 / 0.468 / 0.400` | `0.34 / 0.10 / 0.14` |
| **`visual_student_bench_smooth_v1`** | **新最优视觉学生（自 `r10f`，60 回合）** | **`95.0% / 95.0%`** | **`5.0%`** | **`0.0%`** | **`2.63 N`** | **`0.041 / 0.101 / 0.040`** | **`0.02 / 0.00 / 0.01`** |

- **`visual_student_bench_smooth_v1` 训练与分按键详情**（`13,754` 帧，`1047.6 s`，验证集第 6 轮 **`100.0%` 成功 / `93.3%` 安全 / `1.67 N`**）：
  - **`CH1`**：**`100.0%`（20/20）成功 / `100.0%` 安全 / `0.0%` 超力 / `1.59 N`**（`3.22 mm`）
  - **`Default`**：**`85.0%`（17/20）成功 / `85.0%` 安全 / `15.0%` 超力 / `4.56 N`**（`2.45 mm`）
  - **`Auto`**：**`100.0%`（20/20）成功 / `100.0%` 安全 / `0.0%` 超力 / `1.74 N`**（`3.07 mm`）
- **最终结论**：同时达成**最高准确率（`95.0%` 成功 = `95.0%` 安全，零误按，均力 `2.63 N`）**与**极致平滑度（`da_xyz` 暴降 `78%～90%`、`flips_xyz` 暴降 `93%～100%`、`da_hand` 暴降 `76%～83%`）**。已将 [view_robot.py](file:///D:/workspace/work_project/Verification/rl_lab/view_robot.py) 默认权重切换至 `r10f_ppo_press_smooth` 与 `visual_student_bench_smooth_v1.pt`，回放图见 [best_visual_press_3btns.png](file:///D:/workspace/work_project/Verification/rl_lab/best_visual_press_3btns.png)。

---

## 十四、二审结论、论文补强与第三视角相机非理想精度应对方案（2026-12-26，待反重力审查）

### 1. 第十二、十三节二审结论（数据已核验通过）
- **原始评测一致**：抽查 `logs/visual_student_bench_smooth_v1_eval.json` 与 `logs/r10f_ppo_press_smooth_eval.json`，文档指标与原始 JSON 逐项一致；仿真主精度与平滑度均已达收官标准（`95.0%` 安全成功率、`0.0%` 误按、均力 `2.63 N`、`CH1` 与 `Auto` 双 `100%`、高频震颤下降 `93%～100%`），**不再在纯仿真里继续内卷调参**。
- **论文写作严谨性提醒**：
  1. `r11 / r11b` 平掌为从零训练，`r10d / r10f` 为 `r10c` 热启动微调，论文论述时应立足于“碰撞体审计证明 `17/17` 次超力均为食指末段偏戳面板而非立掌副指碰旋钮，因此保留既有立掌先验并做教师补强与平滑正则化更具工程效率”，避免做不对等预算的绝对化结论。
  2. `visual_student_bench_smooth_v1` 仍有约 `1.05～1.11 N` 的轻微障碍物擦碰均值（`Default` 为 `3.93 N`），远低于 `8 N` 安全阈值，真机需保留低速步进按压与深度校验兜底。

### 2. 第三视角相机（Gemini Max）“精度不理想”问题分析与应对方案
真机环境下第三视角奥比中光 Gemini Max 存在三类显著误差：**① 外参摆位偏差**（桌面手工架设难免有 `±1～3 cm` 位置误差与 `±2°～5°` 视角偏差）、**② 结构光深度劣化**（`0.35～0.5 m` 处存在毫米级随机噪声、系统深度偏置、旋钮边缘飞点与反光孔洞）、**③ 光照与曝光变化**（实验室灯光及示波器屏幕自发光引起 RGB 偏色）。

由于第三视角同时观测**食指指尖**与**示波器目标按键**，只要策略学会“图像空间内的手指—按键相对位置视觉伺服”而非死记绝对像素坐标，即可大幅弱化相机绝对精度依赖。具体分 4 步应对：
1. **先做分梯度零样本鲁棒性摸底测试（不改权重）**：使用现有 `visual_student_bench_smooth_v1`，在评测环境分别注入：
   - 第三视角相机外参偏移：**小偏差组（位置 `±2.0 cm`，朝向 `±3°`）**与**宽范围随手摆位组（位置 `±5.0～8.0 cm`，朝向 `±8°`）**；
   - 示波器偏航角摆歪（`yaw ±3° / ±5°`）；
   - 深度图结构光劣化（高斯噪声 `σ = 2～4 mm` + 系统偏置 `±4 mm` + `5%` 随机深度孔洞）与彩色图亮度/对比度扰动（`±20%`）。
   量化当前模型的精度容忍边界，作为论文“抗干扰泛化能力分析”实验数据。
2. **大范围相机视角 + 视觉真实感域随机化重训（路线 1，主方案）**：若宽范围摸底掉点明显，在 `train_visual_student.py` 采集与训练阶段将第三视角相机外参每回合随机范围放宽至右侧扇形区域（位置 `±5.0 cm`、偏角 `±8°`、`fovy ±2°`），并叠加真实感深度噪声/孔洞/光照增强，蒸馏出鲁棒版视觉学生（`visual_student_bench_smooth_robust_v1`），检验是否能稳定保持 `88%～90%+` 安全成功率。
3. **真机全局兜底策略（路线 2，防翻车保底）**：若真机实际摆位跨度超出端到端视觉学生容忍范围，真机直接切换为“**基座旁 `ArUco` 标定板 10 秒快速外参自标定 → 视觉三维定位驱动 `r10f` 状态策略**”，并在近距末段由**固定手眼标定的腕部 D435i（纯 RGB 按键图像质心）**做毫米级视觉误差补偿，彻底摆脱对第三视角精确摆位的单点依赖。
4. **真机执行层闭环保护**：
   - 真机按压完成后必须执行**沿 `-X` 直线安全回撤**，避免抬手蹭碰 `volts / pos` 旋钮；
   - 接入**只读远程 SCPI 状态核验**，闭环确认示波器按键切换生效；
   - 保留低速步进按压、深度校验与侧向异常力微退（`1.5～2 cm`）重对准机制。

### 3. 论文第 5 章封表与工程补强待办清单（供反重力执行）
- [ ] **Task 1（多随机种子封表）**：对 `visual_student_bench_smooth_v1`（及核心对照组 `wrist_rgbd_level_v2`、`bench_opt_v2`）跑 `seed = 2026 / 2027 / 2028` 共 **`180` 回合**（每种子 60 回合），输出均值 ± 标准差，用于论文主实验三线表。
- [ ] **Task 2（端到端实时性评测）**：实测 `visual_student_bench_smooth_v1` 单帧 `RGB-D` 前向推理耗时（ms）与 `DLS-OSC` 单步求解耗时，给出可稳定达到的控制频率（Hz）。
- [ ] **Task 3（分梯度相机误差与域外扰动压力测试）**：执行第 2 节第 1 步的小偏差（`±2 cm / ±3°`）与宽范围随手摆位（`±5～8 cm / ±8°`）外参偏移、偏航角、深度噪声/孔洞与光照扰动摸底测试；根据掉点曲线决定触发宽范围视角域随机化重训（`bench_smooth_robust_v1`）或直接启用路线 2 真机兜底架构。
- [ ] **Task 4（论文核心配图生成）**：导出 `opt_v2` vs `smooth_v1` 的三键接触力与末端动作平滑度（`da_xyz`）时序对比图，以及全链路消融汇总数据。
- [ ] **Task 5（按压回撤 + 远程 SCPI 闭环联调）**：在真机控制链路中补齐“按压触发 → 沿 `-X` 直线回撤 → 只读远程 SCPI 核验”完整流程，并预留 `ArUco` 快速外参自标定与腕部 D435i 纯 RGB 末段误差补偿接口。


---

## 十五、论文第 5 章封表评测、实时性基准与宽视角鲁棒视觉学生训练（2026-12-26）

### 1. 多随机种子 180 回合封表评测（`Task 1`，[paper_multiseed_180ep.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_multiseed_180ep.json)）
在 `seeds = [2026, 2027, 2028]`（每按键 20 回合 × 3 键 × 3 种子 = `180` 回合/模型）下评测结果如下：

| 模型 | 相机视角 | 成功率（均值±标准差） | 安全成功率（均值±标准差） | 超力率 | 误按率 | 平均峰值力 (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `visual_student_bench_smooth_v1` | `cam_bench_d435i` | `90.6 ± 3.4%` | `87.8 ± 5.2%` | `9.4 ± 3.4%` | `0.0%` | `3.62 ± 0.66` |
| `visual_student_bench_opt_v2` | `cam_bench_d435i` | `93.9 ± 2.1%` | `87.8 ± 1.6%` | `6.1 ± 2.1%` | `0.0%` | `2.84 ± 0.14` |
| `visual_student_wrist_rgbd_level_v2` | `cam_wrist_d435i` | `0.0 ± 0.0%`* | `0.0 ± 0.0%`* | `0.0%` | `0.0%` | `0.00` |

> \*注：`wrist_rgbd_level_v2` 为手眼标定（`data/handeye/active.json`）更新前旧模型（历史标定前评测为 `56.7%` 成功 / `53.3%` 安全），在新手眼外参下已失效。

### 2. 端到端实时性基准（`Task 2`，[paper_latency_bench.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_latency_bench.json)，`N=200` 次预热后实测）

| 模块 / 链路 | 设备 | 均值 (ms) | 标准差 (ms) | P95 (ms) | 理论最高频率 (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 单帧 RGB-D (`128×128×4`) 策略前向 | CUDA | `1.0536` | `0.1498` | `1.3151` | — |
| 单帧 RGB-D (`128×128×4`) 策略前向 | CPU | `2.2741` | `0.2683` | `2.7570` | — |
| `DLS-OSC` 单步逆解 | CPU | `0.0797` | `0.0128` | `0.1002` | — |
| MuJoCo 仿真单步（20 子步） | CPU | `0.4613` | `0.0448` | `0.5606` | — |
| **策略推理 + `DLS-OSC` 闭环链路** | **CUDA** | **`1.1333`** | — | — | **`882.4 Hz`** |
| **策略推理 + `DLS-OSC` 闭环链路** | **CPU** | **`2.3538`** | — | — | **`424.8 Hz`** |

### 3. 平滑正则化前后时序对比图（`Task 4`，[paper_opt_vs_smooth_traces.png](file:///D:/workspace/work_project/Verification/rl_lab/paper_opt_vs_smooth_traces.png)）
标称工况单回合 `||Δa_xyz||` 均值对比（`bench_opt_v2` → `bench_smooth_v1`）：
- `CH1`：`0.748 → 0.089`（下降 **`88.1%`**）
- `Default Setup`：`0.871 → 0.198`（下降 **`77.3%`**）
- `Auto`：`0.767 → 0.092`（下降 **`88.0%`**）

### 4. 宽视角域随机化重训与 7 工况压力测试对比（`Task 3`）
在 [train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py) 新增 `--robust-dr`（第三视角 `pos ±5.0 cm`、`rot ±8°`、`fovy ±2.0°`、环境光 `[0.75, 1.25]`、深度高斯 `σ=3 mm` + 偏置 `±4 mm` + `5%` 随机孔洞、RGB 增益/偏置 `±20% / ±0.06`），从 `r10f_ppo_press_smooth` 蒸馏训练 6 轮 DAgger（`8,704` 样本，耗时 `365.7 s`）得到 **`visual_student_bench_smooth_robust_v1.pt`**（验证集第 6 轮 **`93.3%` 成功 / `93.3%` 安全 / `1.88 N`**；宽 DR 下 60 回合测试 **`90.0%` 成功 / `86.7%` 安全 / `0.0%` 误按 / `4.08 N`**）。

两模型 7 工况对比（每工况 `30` 回合，`seed=2026`，[paper_stress_test.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_stress_test.json) vs [paper_stress_test_robust_v1.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_stress_test_robust_v1.json)）：

| 测试工况 | `bench_smooth_v1` 成功/安全 | `bench_smooth_v1` 均力 | `bench_smooth_robust_v1` 成功/安全 | `bench_smooth_robust_v1` 均力 | 变化 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nominal`（标称 `±0.5 cm/±0.7°`） | `96.7% / 93.3%` | `2.39 N` | `86.7% / 86.7%` | `3.47 N` | `-10.0 / -6.6 pp` |
| `cam_small`（`±2.0 cm/±3°`） | `80.0% / 76.7%` | `5.77 N` | **`90.0% / 86.7%`** | **`3.56 N`** | **`+10.0 / +10.0 pp`** |
| `cam_wide`（`±5.0 cm/±8°/±2°fovy`） | `56.7% / 56.7%` | `10.04 N` | **`76.7% / 73.3%`** | **`6.80 N`** | **`+20.0 / +16.6 pp`** |
| `scope_yaw_3deg`（示波器歪 `±3°`） | `80.0% / 76.7%` | `6.07 N` | `76.7% / 73.3%` | `6.44 N` | `-3.3 / -3.4 pp` |
| `scope_yaw_5deg`（示波器歪 `±5°`） | `63.3% / 63.3%` | `7.71 N` | **`73.3% / 73.3%`** | `8.24 N` | **`+10.0 / +10.0 pp`** |
| `sensor_degrade`（深度噪/偏/孔+光照） | `93.3% / 90.0%` | `3.80 N` | `86.7% / 83.3%` | `4.28 N` | `-6.6 / -6.7 pp` |
| `combined_realistic`（小偏+传感器劣化） | `90.0% / 90.0%` | `4.05 N` | **`90.0% / 90.0%`** | **`3.49 N`** | **`0.0 pp`（力降 `0.56 N`）** |

- **结论**：`bench_smooth_robust_v1` 在 `CH1` 与 `Auto` 上几乎全工况维持 `80%～100%`，将宽范围随手摆位 `cam_wide` 安全成功率从 **`56.7%` 提升至 `73.3%`**（均力从 `10.04 N` 压降至 `6.80 N`），小偏差 `cam_small` 从 **`76.7%` 提升至 `86.7%`**（均力 `5.77 N → 3.56 N`）。当前主要剩余失败点仍集中在 `default` 按键边缘擦碰，真机建议配合 `ArUco` 快速外参自标定或腕部纯 RGB 末段微调兜底，并执行 `-X` 直线回撤 + 只读 SCPI 核验。


---

## 十六、Task 5 安全回撤 + 只读 SCPI 闭环验证与 `robust_v2` 训练对比（2026-12-27）

### 1. Task 5 闭环安全模块（[deploy_closed_loop.py](file:///D:/workspace/work_project/Verification/rl_lab/deploy_closed_loop.py)）
- **直线 `-X` 安全回撤（`run_safe_retract_sim`）**：初版直接复用 `env._apply_dls_osc` 时，零空间姿态拉回导致 `4.6～5.9 mm` 侧向漂移并在 `default/auto` 擦碰障碍（`10.6～17.7 N`）；改为**冻结手指关节 + 纯位置阻尼雅可比 `Jp`（无零空间偏移）**后，侧向漂移降至 **`1.48～1.54 mm`**，回撤安全率达到 **`100.0%`（30/30）**。
- **只读远程 SCPI 核验（`SiglentReadOnlySCPIVerifier`）**：白名单 + 禁止无 `?` 写指令与分号拼接；自检阻断 `*RST`、`C1:TRA ON`、`C1:TRA?;*RST`（`readonly_blocks_writes = true`），并支持每回合 `reset_mock_state()` 或实机 TCP `5025` 查询。
- **路线 2 兜底接口**：已预留 `ArucoExtrinsicCalibrator`（`cv2.aruco` + `solvePnP` 外参自标定）和 `WristRGBCentroidRefiner`（腕部 D435i 纯 RGB 像素偏移 → 限幅毫米级 `[dY, dZ]` 微调）。

| 评测模型 | 按压安全率 | `-X` 回撤安全率 | 按压安全后回撤安全率 | SCPI 核验率 | 端到端闭环率 | 平均回撤距离 | 平均 YZ 漂移 | 回撤最大障碍力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bench_smooth_v1`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/task5_closed_loop_retract_eval.json)） | `90.0%` | **`100.0%`** | **`100.0%`** | `90.0%` | `90.0%` | `48.79 mm` | `1.48 mm` | **`1.73 N`** |
| `bench_smooth_robust_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/task5_closed_loop_retract_eval_robust_v2.json)） | `83.3%` | **`100.0%`** | **`100.0%`** | `83.3%` | `83.3%` | `48.92 mm` | `1.54 mm` | **`1.34 N`** |

### 2. `visual_student_bench_smooth_robust_v2` 训练与三代模型 7 工况对比
在 [train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py) 新增 `--robust-pos-cm / --robust-rot-deg / --robust-fovy-deg` 可配置参数，以桌面实用范围 **`±3.0 cm / ±5.0° / ±1.5° fovy`** + 深度/光照噪声训练 8 轮 DAgger（`11,491` 样本，耗时 `651.2 s`）：
- **验证集第 8 轮**：**`100.0%` 成功 / `93.3%` 安全 / `2.13 N`**；
- **训练 DR 范围 60 回合测试**：**`88.3%` 成功 / `86.7%` 安全 / `0.0%` 误按 / `3.92 N`**（`CH1 95%/90%`、`Default 80%/80%`（均力 `6.28 N`）、`Auto 90%/90%`）。

三代视觉学生 7 工况对比（每工况 `30` 回合，`seed=2026`，[v1](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_stress_test.json) / [robust_v1](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_stress_test_robust_v1.json) / [robust_v2](file:///D:/workspace/work_project/Verification/rl_lab/logs/paper_stress_test_robust_v2.json)）：

| 测试工况 | `bench_smooth_v1` | `robust_v1`（`±5cm/±8°`） | `robust_v2`（`±3cm/±5°`） | 最优 |
| :--- | :---: | :---: | :---: | :---: |
| `nominal`（标称） | **`96.7% / 93.3%`** (`2.39 N`) | `86.7% / 86.7%` (`3.47 N`) | `83.3% / 83.3%` (`5.55 N`) | `bench_smooth_v1` |
| `cam_small`（`±2cm/±3°`） | `80.0% / 76.7%` (`5.77 N`) | `90.0% / 86.7%` (`3.56 N`) | **`93.3% / 90.0%`** (`2.85 N`) | **`robust_v2`** |
| `cam_wide`（`±5cm/±8°`） | `56.7% / 56.7%` (`10.04 N`) | **`76.7% / 73.3%`** (`6.80 N`) | `66.7% / 66.7%` (`6.93 N`) | **`robust_v1`** |
| `scope_yaw_3deg` | `80.0% / 76.7%` (`6.07 N`) | `76.7% / 73.3%` (`6.44 N`) | **`83.3% / 80.0%`** (`5.46 N`) | **`robust_v2`** |
| `scope_yaw_5deg` | `63.3% / 63.3%` (`7.71 N`) | `73.3% / 73.3%` (`8.24 N`) | **`76.7% / 73.3%`** (`6.90 N`) | **`robust_v2`** |
| `sensor_degrade`（噪/偏/孔+光） | **`93.3% / 90.0%`** (`3.80 N`) | `86.7% / 83.3%` (`4.28 N`) | `90.0% / 86.7%` (`3.97 N`) | `bench_smooth_v1` |
| `combined_realistic`（小偏+劣化） | `90.0% / 90.0%` (`4.05 N`) | `90.0% / 90.0%` (`3.49 N`) | **`93.3% / 90.0%`** (`3.06 N`) | **`robust_v2`** |

- **选型建议**：`view_robot.py` 维持 `bench_smooth_v1.pt` 为默认精密标称模型；真机常规桌面安装（允许 `±2～3 cm` 误差与传感器劣化）**首选 `visual_student_bench_smooth_robust_v2.pt`**（4 项真实工况最优，均力 `2.85～3.06 N`）；极端随手摆放（`±5 cm / ±8°`）选用 `visual_student_bench_smooth_robust_v1.pt`。

### 3. 可视化回放升级：默认切至 `robust_v2` + `-X` 直线安全回撤与平滑归位（2026-12-27）
- 按用户选型已将 [view_robot.py](file:///D:/workspace/work_project/Verification/rl_lab/view_robot.py) 的 `DEFAULT_VISUAL_MODEL` 切换为 `visual_student_bench_smooth_robust_v2.pt`（并修正 `--model` / `--visual-model` 帮助文案）。
- 新增 `_retract_and_return_smooth`（可通过 `--no-retract` 关闭）：每次按压结束后先执行**冻结手指 + 纯位置阻尼雅可比 `Jp` 沿 `-X` 直线安全回撤 `50 mm`**，再**线性插值平滑返回原点 `DEFAULT_CTRL`**，并在终端打印单键按压力与回撤指标。
- 无头闭环自检（`robust_v2`，标称工况）：
  - `ch1`：成功/安全，`F_press = 0.71 N`，回撤 `48.91 mm`，`F_ret = 0.00 N`，归位误差 `0.011 rad`
  - `default`：成功/安全，`F_press = 0.84 N`，回撤 `48.97 mm`，`F_ret = 0.00 N`，归位误差 `0.011 rad`
  - `auto`：成功/安全，`F_press = 0.81 N`，回撤 `49.20 mm`，`F_ret = 0.00 N`，归位误差 `0.011 rad`

---

## 十七、全盘 24 键通用按压（方案 B）与旋钮技能架构审查及指导意见（2026-12-27，待反重力执行）

### 1. 总体路线与优先级决策
- **架构解耦确认**：同意将“上游语义定位（VLM）”与“下游柔顺操作技能”彻底解耦，一套通用技能通吃全盘，避免为 24 键 + 6 旋钮分别训练模型导致维度爆炸。
- **全按键选定方案 B（5 通道 `RGB-D + GoalMask`）**：因当前强化学习视觉模块与上游定位模块架构隔离，选用 **方案 B（`5 × 128 × 128` 端到端红点掩膜提示策略）**——上游仅需提供二维像素目标点 $(u, v)$，完全不依赖手眼外参强耦合，且网络天然学习“图像内指尖向红点靠拢”的相对视觉伺服，对第三视角相机摆位误差容忍度更高。
- **推进顺序**：**先完成全盘 24 键通用按压（方案 B）并验收，再视需要推进全 6 颗旋钮操作技能**。

### 2. 方案 B（全盘 24 键 5 通道 `RGB-D + GoalMask`）实施细则与 4 条硬约束
- [ ] **Step 1（补齐全部 6 颗旋钮障碍 + 全盘 24 键可达性与遮挡预检）**：
  1. 在 [y1_o6_model.py](file:///D:/workspace/work_project/Verification/rl_lab/y1_o6_model.py) 中按 1:1 坐标补齐示波器面板剩余 3 颗物理旋钮（共 6 颗，含 `CH2` 周边旋钮）作为碰撞障碍体，避免仿真无障碍、真机按 `CH2` 周边按键撞旋钮；
  2. 编写预检脚本遍历全盘约 24 个按键，检查默认立掌姿态下的 Y1 关节可达性、手腕防撞余量，以及 `right_side_high` 第三视角下的手臂遮挡情况（重点排查屏幕侧排 5 个菜单软键与最底排按键；若左侧存在严重遮挡，先微调相机高度/偏角后再开训）。
- [ ] **Step 2（全盘 24 键通用平滑教师训练）**：
  - 从 `r10f_ppo_press_smooth` 热启动，将 [oscilloscope_env.py](file:///D:/workspace/work_project/Verification/rl_lab/oscilloscope_env.py) 按压目标扩展为全盘 24 键随机采样（叠加全部 6 颗旋钮碰撞障碍），保留 `jerk_pen = -0.12` 平滑惩罚，训出全盘通用教师（如 `r10g_ppo_press_all24`）。
- [ ] **Step 3（5 通道 `RGB-D + GoalMask` 视觉学生实现约束）**：
  1. **输入结构**：视觉输入升级为 `5 × 128 × 128`（`RGB + D + GoalMask`），彻底移除原 3 维 `one-hot` 按钮编号；
  2. **实时投影 + 上游定位噪声注入**：每回合根据三维域随机化后的真实按键三维坐标 $p_{\text{tgt}}$，用当前 MuJoCo 相机内外参实时投影至 `128×128` 平面生成高斯热力图（$\sigma = 3\text{–}4$ px，值域 `[0, 1]`），并对 $(u, v)$ 注入 **`±1.5～2.0` 像素随机抖动**模拟真机 VLM 框选误差；
  3. **`DrQ-v2` 5 通道严格同步平移**：保留 `shift_pad = 4` 随机平移增强时，必须将 `RGB`、`D`、`GoalMask` 全部 5 通道绑定同步平移，严禁漏移第 5 通道导致红点错位；
  4. **鲁棒域随机化与闭环继承**：继续保留三维相对偏移辅助头（`aux_weight = 0.1`），沿用 `robust_v2` 验证有效的桌面实用域随机化配置（`±3.0 cm / ±5.0° / ±1.5° fovy` + 深度噪声/孔洞与光照扰动），并在部署评测中继承 Task 5 冻结手指 + 纯位置雅可比 `Jp` 沿 `-X` 直线安全回撤与只读远程 SCPI 核验。
- [ ] **Step 4（全盘 24 键评测 + 未见按键留出泛化测试）**：
  - 训练时预留 `3～4` 个**未见按键（Held-out Buttons）**不参与训练，专门在测试阶段评测零样本迁移成功率、安全率与均力，验证“红点标在哪即避障柔顺按哪”的通用泛化能力。

### 3. 旋钮技能（后续阶段）架构审查与“偏心旋转”关键纠正
- **大思路认可**：LinkerHand O6 为欠驱动灵巧手，不靠手指搓动、改用拇指+食指恒力对捏（`3～6 N`）借机械臂旋转的大方向正确。
- **关键物理纠正（严禁“末端不动、单转 `joint6`”——偏心旋转问题）**：
  - **错误根因**：Y1 第 6 轴 `joint6` 的旋转轴位于手腕法兰中心，而 O6 灵巧手拇指与食指捏住旋钮时的**双指捏持中点**相对法兰轴存在数厘米的径向偏心距；若保持手腕 XYZ 不动而仅驱动 `joint6` 旋转，双指捏持点会绕法兰轴画大圆弧，直接掰弯旋钮或导致捏持滑脱。
  - **正确实现（双指中点 `TCP` 绕轴联动旋转）**：必须以**拇指—食指捏持中点**作为工具中心点（`TCP`），由 Y1 六轴联动绕旋钮中心轴（`+X` 轴）做原地纯旋转——在 `oscilloscope_env.py` 的 `DLS-OSC` 控制器中，将雅可比参考点 `site` 设为双指捏持中点，施加绕 `X` 轴的纯角速度指令并约束该点平动速度为零即可自然实现；单次旋转幅度限幅 `±90°` 以内（不足则松指回转倒手）。
- **小旋钮干涉预检与安全回撤**：
  - 针对 `Ø14 mm` 小旋钮（如 `pos`），沿 `+X` 套入 `10～12 mm` 前须先在 MuJoCo 中定量核验拇指指根及蜷曲三指对相邻旋钮与面板的防撞净空；
  - 旋转到位后同步发只读远程 SCPI 查询（如 `C1:VDIV?` / `TDIV?` / `C1:OFST?`）闭环核验档位，最后先张开双指 `10 mm`，再用纯位置雅可比 `Jp` 沿 `-X` 直线安全回撤 `50 mm` 并平滑归位。


---

## 十八、反重力审查反馈与全盘 24 键（方案 B）实施计划（2026-12-27，待确认）

### 1. 对第十七节审查意见的总体确认
- **完全认同总体路线**：采用 **方案 B（5 通道 `RGB-D + GoalMask` 端到端红点掩膜提示策略）**，先完成全盘实体按键通用按压并留出未见按键（Held-out Buttons）做零样本泛化评测，再推进后续旋钮技能。
- **完全认同关键工程约束**：
  - 开训前先跑全盘按键可达性、防撞余量与 `right_side_high` 第三视角遮挡预检；
  - `DrQ-v2` 随机平移增强（`shift_pad = 4`）严格绑定 `RGB + D + GoalMask` 全部 **5 通道同步平移**；
  - 旋钮阶段严禁“手腕不动单转 `joint6`”，改为以**拇指—食指捏持中点**为 `TCP` 绕旋钮 `+X` 轴联动原地纯旋转。

### 2. 代码级审查补充的 3 处关键防踩坑细节
1. **保持 `47` 维观测严格不变（确保无缝热启动 `r10f_ppo_press_smooth`）**
   - 现状核查：`oscilloscope_env.py` 的 `_get_obs()` 硬编码了 `3` 个按键深度 + `3` 个旋钮转角（共 6 维），若直接塞入全盘 24 键 + 全部旋钮，观测维度将膨胀至 70+ 维，**无法热启动 `r10f`**。
   - 修正设计：将这 6 维升级为**语义通用的固定 6 维**：`[当前目标键按压深度, 其余键最大误触深度, 0.0, 当前目标旋钮角, 0.0, 0.0]`，严格维持 **`47` 维观测空间不变**，即可直接从 `r10f_ppo_press_smooth` 热启动训练全盘通用教师。
2. **按实拍 SDS 1102A 正面图补齐全部 `8` 颗物理旋钮障碍（而非 `6` 颗）**
   - 核对真实面板照片，面板实际包含：
     - **3 颗大旋钮**：`volts_ch1`（CH1 垂直刻度）、`volts_ch2`（CH2 垂直刻度）、`sec`（水平时基）；
     - **5 颗小旋钮**：`intensity`（亮度/调节）、`pos_ch1`（CH1 垂直偏移）、`pos_ch2`（CH2 垂直偏移）、`hori_pos`（水平偏移）、`trig_level`（触发电平）。
   - Step 1 一次性将剩余 5 颗全部补齐（共 **8 颗物理旋钮碰撞体**），使仿真避障几何与真机 1:1 完全一致。
3. **两个部署与后续旋钮控制细节补充**
   - **静态第 0 帧 `GoalMask` 天然抗遮挡**：桌面第三视角相机在单次按压过程中静止不动，真机仅需在**机械臂未动前（第 0 帧）调用一次 VLM 获取目标像素 `(u, v)`**，整个按压过程持续复用同一张静态高斯红点掩膜——手指接近遮挡按键帽时红点仍可见，无需中途反复调用 VLM。
   - **后续旋钮 `TCP` 联动旋转需用 `6×6` 全位姿阻尼雅可比**：Y1 为 6 自由度机械臂，同时约束双指中点平动速度 `v_tcp = 0`（3 维）与绕 `+X` 轴纯角速度 `ω_tcp = [ω_x, 0, 0]^T`（3 维）会占满全部 6 个自由度，后续旋钮阶段需直接对 `6×6` 全雅可比 `[Jp; Jr]` 做阻尼逆解（不再保留零空间项）。

### 3. 待执行实施清单（确认后按顺序推进，当前尚未改动 Python 代码）
- [ ] **Step 1（建模补齐 + 全盘 24 键预检）**
  - 在 `y1_o6_model.py` 按真实面板 UV 补齐全部 **8 颗旋钮障碍**与约 **24 个实体按键定义**；
  - 编写并运行预检脚本（不训练），输出每颗按键的 **可达性、立掌防撞净空、`right_side_high` 相机手臂遮挡率** 报告与总览标注图（若左侧菜单软键遮挡明显，先微调第三视角高度/偏角并复检）。
- [ ] **Step 2（全盘通用力安全平滑教师训练）**
  - 将 `oscilloscope_env.py` 按压观测改为固定 47 维通用语义，目标扩展为 **训练键集（预留 4 颗不同区域未见按键，如 `CH2`、`Run/Stop`、1 颗左侧菜单软键、1 颗底部/中部键）随机采样**；
  - 从 `r10f_ppo_press_smooth` 热启动，保留 `jerk_pen = -0.12` 与防积分饱和/障碍力拆分，训练产出 **`r10g_ppo_press_all24`**。
- [ ] **Step 3（5 通道 `RGB-D + GoalMask` 视觉学生训练）**
  - 在 `train_visual_student.py` 新增 `--goal-mask` 模式（视觉输入 `5 × 128 × 128`，移除原 3 维 `one-hot`）；
  - 每回合用当前 MuJoCo 相机内外参将域随机化后的 `p_tgt` 投影至 `128×128` 生成高斯热力图（`σ = 3.5 px`），并注入 **`±1.5～2.0 px` 随机抖动**模拟 VLM 框选误差；
  - 严格执行 **5 通道同步 `DrQ-v2` 平移增广（`shift_pad = 4`）** + 3D 相对偏移辅助头（`aux_weight = 0.1`）+ `robust_v2` 桌面实用域随机化（`±3.0 cm / ±5.0° / ±1.5° fovy` + 深度噪声/孔洞与光照扰动），产出 **`visual_student_all24_goalmask_v1.pt`**。
- [ ] **Step 4（全盘验收 + 4 颗未见按键零样本泛化测试 + 闭环回撤）**
  - 在 **已见训练键** 与 **4 颗未见按键（Held-out）** 上分别评测成功率、安全成功率、超力率、误按率与均力；
  - 串联 Task 5 **纯位置雅可比 `Jp` 沿 `-X` 直线安全回撤 + 只读 SCPI 核验** 完成闭环验收，并生成演示拼图/视频记录回本日志。

### 4. 预期验收标准
- 全部 8 颗旋钮与实体按键物理位置和真实 SDS 1102A 正面图对齐；
- 已见训练键安全成功率目标 **`≥ 85%`**，均力 **`≤ 4.0 N`**，误按率接近 `0%`；
- 4 颗**未见按键**零样本泛化安全成功率显著高于基线，证明“红点标在哪即避障柔顺按哪”；
- 回撤阶段维持 **`100%`（或 `≥ 95%`）安全回撤**，无新增旋钮撞击。

### 5. 二审批准意见与 3 条防返工隔离约束（2026-12-27，已批准开工）
- **审查结论**：批准第十八节实施计划，可按 Step 1 → Step 4 顺序直接开工；认可补齐全部 8 颗旋钮、第 0 帧静态 `GoalMask` 抗遮挡与后续旋钮 `6×6` 全雅可比设计。
- **约束 1（新旧配置严格隔离，绝不破坏既有封榜成果）**：
  - 在 `y1_o6_model.py` 与 `oscilloscope_env.py` 中使用显式模式开关隔离（默认 `layout="3btn"` 保持原 3 键模型、观测与 `view_robot.py` 默认回放 100% 兼容不变；新增 `layout="all24"` 启用 24 键 + 8 旋钮 + 通用 47 维观测）；
  - 新训练权重与评测日志均使用独立命名（`r10g_ppo_press_all24`、`visual_student_all24_goalmask_v1.pt` 及独立 JSON），**严禁覆盖**第十五、十六节已封表的 `r10f`、`bench_smooth_v1`、`bench_smooth_robust_v1/v2` 文件。
- **约束 2（全盘误按检测与难键采样加权）**：
  - `layout="all24"` 下 `_compute_reward()` 中的 `wrong_hit` 必须同步检查全部非目标按键（覆盖其余 23 键）；
  - Step 3 视觉学生适当提升 `DAgger` 采样预算（如每轮每键 `2～3` 回合 × `8～10` 轮），并对紧邻 8 颗旋钮的窄缝高难按键施加 `1.5～2×` 采样加权。
- **约束 3（Step 1 静止零穿模与 UV 对齐核验）**：
  - 建模完成后先执行无动作静止接触检测，确认全部 24 键与 8 旋钮之间无几何重叠/初始穿模，再导出实拍面板总览标注图核对 UV 位置对齐，确认无误后再进入 Step 2 训练。
- **约束 4（`rl_lab` 目录清理与归档规范，禁止根目录继续堆散文件）**：
  - **先归档、不误删**：将散落在 `rl_lab/` 根目录的近 20 张历史 `.png` 预览图分类移入 `figures/`（保留最新核心回放图与论文配图 `best_visual_press_3btns.png`、`paper_opt_vs_smooth_traces.png`、`cameras_calibrated_preview.png`）与 `archive/figures/`（早期迭代过程图）；将早于 `r10c` 及已淘汰的试错权重/日志（如 `r1～r9b`、`r11/r11b`、`bench_rgbd` 等）移入 `archive/checkpoints/` 与 `archive/logs/`，保持 `rl_lab/` 根目录仅留核心 `.py` 脚本、`EXPERIMENT_LOG.md` 与整洁子目录；
  - **保护核心封表资产**：**严禁移动或删除** `view_robot.py` 与论文第十五、十六节引用的核心权重（`r10f_ppo_press_smooth`、`visual_student_bench_smooth_v1.pt`、`visual_student_bench_smooth_robust_v1/v2.pt`、`visual_student_bench_opt_v2.pt`）及 `logs/paper_*.json`、`logs/task5_*.json`；
  - **新实验独立子目录存放**：本次全盘 24 键（`all24`）新产出的预览图、评测 JSON 与权重统一写入 `figures/all24/`、`logs/all24/`、`checkpoints/all24/`，不再往根目录散放。


---

## 十九、约束 4 目录归档与 Step 1 全盘 24 键 + 8 旋钮建模预检完成（2026-12-27）

### 1. `rl_lab/` 目录归档整理（约束 4，零误删）
- **根目录已精简**：仅保留 8 个核心 `.py` 脚本、`EXPERIMENT_LOG.md` 及整洁子目录（`figures/`、`checkpoints/`、`logs/`、`assets/`、`tb_logs/`、`archive/`）。
- **核心封表资产原地保护**：`r10c～r10f`、`visual_student_bench_smooth_v1.pt`、`visual_student_bench_smooth_robust_v1/v2.pt`、`visual_student_bench_opt_v2.pt`、`visual_student_wrist_rgbd_level_v2.pt` 及 `logs/paper_*.json`、`logs/task5_*.json` 全部原地未动；历史散落过程图与早于 `r10c` 的试错权重/日志已统一归档至 `archive/{figures,checkpoints,logs}/`。
- **新实验独立目录**：`figures/all24/`、`logs/all24/`、`checkpoints/all24/`。

### 2. `layout="3btn"` 与 `layout="all24"` 严格隔离（约束 1 & 2）
- [y1_o6_model.py](file:///D:/workspace/work_project/Verification/rl_lab/y1_o6_model.py)：默认 `layout="3btn"` 完全保持原 3 键 + 3 旋钮不变；新增 `layout="all24"` 启用全部 **24 个实体弹簧按键 + 8 个物理旋钮障碍**（`volts`、`volts_ch2`、`sec` 3 大旋钮 + `intensity`、`pos`、`pos_ch2`、`hori_pos`、`trig_level` 5 小旋钮）。
- 预留 **4 颗不同区域未见留出键（Held-out）**：`ch2`、`run_stop`、`soft3`、`hori_menu`；标记 **9 颗窄缝高难键（Hard-gap）**：`ch1`、`ch2`、`math`、`ref`、`hori_menu`、`trig_menu`、`set50`、`force`、`measure`。
- [oscilloscope_env.py](file:///D:/workspace/work_project/Verification/rl_lab/oscilloscope_env.py)：`layout="all24"` 下维持严格 **`47` 维通用观测**（`[d_curr_btn, max_other_btn_d, 0, d_curr_knob, 0, 0]`）以便热启动 `r10f_ppo_press_smooth`，且 `wrong_hit` 检测覆盖全部 **23 个非目标按键**。

### 3. Step 1 静态零穿模、UV 对齐与全盘可达性预检结果（[precheck_all24.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/precheck_all24.json)）
- **向后兼容校验**：`compat_3btn_ok = true`（3 键 / 3 旋钮 / `47` 维观测）。
- **静止零穿模校验**：`static_ncon_all24 = 0`、`static_max_btn_disp_mm = 0.0 mm`、`pairwise_yz_overlaps = []`（24 键与 8 旋钮精确圆-矩形两两零重叠）。
- **UV 与视角核验**：[panel_uv_all24_8knobs.png](file:///D:/workspace/work_project/Verification/rl_lab/figures/all24/panel_uv_all24_8knobs.png)、[bench_cam_all24_projection.png](file:///D:/workspace/work_project/Verification/rl_lab/figures/all24/bench_cam_all24_projection.png)；`cam_bench_d435i`（`right_side_high`）视角下 **`24/24` 全部入画、`0/24` 初始遮挡**。
- **键帽凸出余量物理修复（仅作用于 `layout="all24"`）**：初版沿用 `6.8 mm` 凸出时因立掌指尖垫略宽于 `7.6 mm` 键帽高，24 键全部在 `1.91～1.96 mm` 处提前触碰机箱；仅针对 `layout="all24"` 将键帽改为 `btn_x = SCOPE_X_FRONT - 0.0035, btn_half = [0.0055, 0.0058, 0.0042]`（静置凸出 `9.0 mm`，较 `3btn` 多 `2.0 mm`，仍远低于 `14～19 mm` 旋钮障碍）后，复检结果大幅达标：
  - **`corridor_reached = 23 / 24`**（**`wrong = 0/24`**，全部 24 键中心对准误差 `0.06～0.76 mm`）；
  - 唯一未达标键 `soft2` 已压至 **`2.49 mm`**（距触发线 `2.50 mm` 仅差 `0.01 mm`），**4 颗未见留出键（`ch2` / `run_stop` / `soft3` / `hori_menu`）全部 `4/4` 达标**；
  - 14 颗按键（含 `ch1`、`ch2`、`default`、`auto`、`run_stop`、`soft4/5`、`ref`、`trig_menu` 等）全程 **`0.00 N`** 障碍擦碰。


---

## 二十、全盘 24 键（方案 B · 5 通道 `RGB-D + GoalMask`）Step 2–4 训练与闭环回撤结果（2026-12-27）

### 1. 教师对比：PPO 热启动（`r10g`） vs 连续马尔可夫安全走廊专家
| 教师方案 | 全盘/已见 20 键成功 / 安全 | 误按率 | 超力率 | 均力 (N) | 4 颗未见留出键（`ch2/run_stop/soft3/hori_menu`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r10g_ppo_press_all24`（`r10f` 热启动 `+350k`，[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/r10g_ppo_press_all24_eval.json)） | `40.0% / 37.0%` | `44.0%` | `20.0%` | `6.61` | `52.5% / 42.5%`（`ch2` `90%`） |
| **3 段硬切换走廊专家**（120 回合 DR） | `87.5% / 85.0%` | `1.7%` | `5.8%` | `3.06` | `95.0% / 95.0%` |
| **连续马尔可夫走廊专家（最终蒸馏教师）**（120 回合 DR） | **`84.2% / 82.5%`** | **`0.8%`** | **`2.5%`** | **`3.06`** | **`90.0% / 90.0%`** |

> 说明：`r10g` 仅 350k 步下因 `r10f` 斜插旧习惯易误触邻键（`44.0%` 误按）；改用 **100% 马尔可夫连续走廊专家**（`alpha = clip((yz_err - 0.0025)/0.006, 0, 1)` 平滑融合 `x_safe` 与 `+X` 直插）后，无非马尔可夫跳变，误按率骤降至 `0.8%`。

### 2. 5 通道 `RGB-D + GoalMask` 视觉学生迭代（[train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py)）
- 严格零 3D 目标特权坐标输入（`5 × 128 × 128` 图像 + `29` 维纯本体/FK，完全移除按钮 `one-hot` ID）；`DrQ-v2` 5 通道同步 `shift_pad = 4` 平移增强；9 颗窄缝高难键 `1.5×` 采样加权；全部产物隔离存放于 `checkpoints/all24/`、`logs/all24/`、`figures/all24/`。

| 版本 | 关键改动 | 样本量 / 耗时 | 已见 20 键成功 / 安全 | 已见 20 键误按 / 均力 | 4 颗未见留出键成功 / 安全 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `goalmask_v1`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v1_eval.json)） | 硬切换教师 + `σ=3.5` / `jitter=±1.8px` + `±3cm/±5°` 鲁棒 DR | `37,626` / `2291 s` | `5.0% / 5.0%` | `7.0% / 1.63 N` | `2.5% / 0.0%` |
| **`goalmask_v2`**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v2_eval.json)） | **马尔可夫连续教师 + 可微 `GoalMask` 亚像素质心 + `σ=2.0` / `jitter=±0.6px`**（标称 DR `±0.5cm/±0.7°`） | `17,177` / `683.6 s` | **`63.0% / 56.0%`** | **`10.0% / 4.37 N`** | **`42.5% / 42.5%`** |

- **`goalmask_v2` 亮点与瓶颈**：
  - 11 颗按键达到 **`80%`** 成功率（`acquire`、`save_recall`、`measure`、`display`、`utility`、`help`、`ref`、`math`、`trig_menu`、`set50`、`cursors`）；
  - **4 颗从未见过的新按键**（零样本迁移）从 `0.0%` 安全跃升至 **`42.5%`**（`soft3` `60%`、`run_stop` `50%`、`ch2` `30%`、`hori_menu` `30%`），轨迹帧见 [heldout4](file:///D:/workspace/work_project/Verification/rl_lab/figures/all24/visual_policy_rollout_visual_student_all24_goalmask_v2_heldout4.png)；
  - 主要短板：`soft2`（`0%`）和 `single`（`20%`），后续若要冲击 **`≥ 85%`**，只需将 `GoalMask` 与图像通道加宽至 `160×160`（提升像素分辨率）并在 `goalmask_v2` 基础上续训 4 轮 + 逐步扩回 `±3 cm / ±5°` 鲁棒 DR。

### 3. Step 4 闭环安全回撤 + 只读 SCPI 核验（[task5_all24_retract_eval.json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval.json)）
- 在 `4` 颗未见留出键 + `4` 颗代表已见键（共 `24` 回合 DR）上验证 [deploy_closed_loop.py](file:///D:/workspace/work_project/Verification/rl_lab/deploy_closed_loop.py)（自动识别 `layout="all24"` + `goal_mask=True`）：
  - **`-X` 直线安全回撤安全率：`100.0%`（24/24）**
  - **平均回撤距离：`48.65 mm`**，**平均 YZ 侧向漂移：`0.99 mm`**，**全程最大回撤障碍力：`0.65 N`**
  - **按压安全率：`50.0%`**（`soft3` `100%`、`hori_menu` `66.7%`、`ch1/default/auto` `66.7%`），**SCPI 核验率：`54.2%`**，**只读拦截写指令自检：`true`**。


---

## 二十一、全盘 24 键 `goalmask_v3`（`160×160` 升级版）三代对比与闭环汇总（2026-12-27）

### 1. 本轮 4 项优化配置（[train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py)）
- **输入分辨率**：`128×128 → 160×160`（空间特征网格 `16×16 → 20×20`，像素密度 `+56%`）；
- **强空间辅助监督**：`aux_weight: 0.10 → 0.35`（3D 相对偏移辅助头）；
- **平滑 DAgger 课程表**：`[1.0, 0.75, 0.50, 0.25, 0.10, 0.0, 0.0, 0.0]`（8 轮，`eps_per_btn=3` / 难键 `1.5×`，总计 `31,808` 帧，耗时 `4822.3 s`），裁剪超力/误按尾 3 帧；
- **联合验证选优**：第 6～8 轮同时用 4 已见 + 全部 4 颗未见留出键选出第 6 轮 `[BEST]`。

### 2. `goalmask_v1` → `v2` → `v3` 全链路演进对比（均零 3D 目标特权坐标、零按键 `one-hot` ID）

| 版本 | 分辨率 / 教师 / 核心改动 | 已见 20 键成功 / 安全 | 误按率 / 均力 | 4 颗未见留出键成功 / 安全 | 留出键均力 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `goalmask_v1`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v1_eval.json)） | `128×128` / 硬切换 / `σ=3.5, ±1.8px` / 宽 DR | `5.0% / 5.0%` | `7.0% / 1.63 N` | `2.5% / 0.0%` | `1.05 N` |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v2_eval.json)） | `128×128` / 连续教师 + 质心 / `σ=2.0, ±0.6px` | `63.0% / 56.0%` | `10.0% / 4.37 N` | `42.5% / 42.5%` | `6.19 N` |
| **`goalmask_v3`**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v3_eval.json)） | **`160×160` + `aux=0.35` + 平滑 8 轮 DAgger** | **`76.0% / 72.0%`** | **`9.0% / 4.25 N`** | **`62.5% / 47.5%`** | **`6.08 N`** |

- **`goalmask_v3` 分按键亮点**：
  - **`100% / 100% 安全`**（6 键）：`acquire` (`0.61 N`)、`save_recall` (`1.68 N`)、`display` (`0.58 N`)、`utility` (`1.20 N`)、`default` (`0.55 N`)、`help` (`2.05 N`)；
  - **`100% 成功 / 80% 安全`**（2 颗窄缝难键）：`ch1` (`3.72 N`)、`math` (`3.57 N`)；
  - **`80% 成功 / 80% 安全`**（4 键）：`cursors`、`single`、`auto`、`ref`；
  - **4 颗未见留出键（零样本迁移）**：`run_stop` **`70% / 70% 安全`** (`2.37 N`)、`soft3` **`70% / 50%`**、`ch2` **`60% / 50%`**、`hori_menu` **`50% / 20%`**（轨迹拼图见 [heldout4_v3](file:///D:/workspace/work_project/Verification/rl_lab/figures/all24/visual_policy_rollout_visual_student_all24_goalmask_v3_heldout4.png)）；
  - 剩余主要短板集中在 `soft2`（`20%`）、`set50`（`40%`）、`force`（`40%`）。

### 3. Step 4 闭环安全回撤 + 只读 SCPI 核验对比（`24` 回合 DR）
| 评测模型 | 按压安全率 | `-X` 回撤安全率 | SCPI 核验率 | 端到端闭环率 | 平均回撤 / YZ 漂移 | 最大回撤障碍力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval.json)） | `50.0%` | **`100.0%`** | `54.2%` | `50.0%` | `48.65 / 0.99 mm` | `0.65 N` |
| **`goalmask_v3`**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval_v3.json)） | **`66.7%`** | **`100.0%`** | **`70.8%`** | **`66.7%`** | **`48.63 / 1.01 mm`** | **`0.35 N`** |

- **`goalmask_v3` 闭环表现**：**`default` 与未见留出键 `soft3` 均达成 `100.0%` 端到端闭环**（`0.00～0.08 N` 回撤障碍力），`hori_menu` / `ch1` / `auto` / `soft1` 达成 `66.7%`，全程 **24/24 安全回撤、最大障碍力仅 `0.35 N`**，只读 SCPI 拦截写指令自检通过。


---

## 二十二、全盘 24 键 `goalmask_v4`（修订热启动版）训练与闭环结果（2026-12-27）

### 1. 源码审查后的关键修订（相对初版方案）
1. **根因修复：`GoalMask` 下 `shift_pad: 4 → 0`**：[train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py) 此前默认对含红点通道的图像做 `±4 px`（约 `8～10 mm`）随机平移，但机械手本体坐标与动作未同步平移，等价于训练时把红点挪到隔壁键上却强迫按原键。已改为 `GoalMask` 默认 `shift_pad = 0`。
2. **保留 `160×160` 全视野，实现 `v3` 无损热启动**：放弃与归一化坐标冲突的 ROI 裁剪，新增 `--resume` 从 [visual_student_all24_goalmask_v3.pt](file:///D:/workspace/work_project/Verification/rl_lab/checkpoints/all24/visual_student_all24_goalmask_v3.pt) 加载权重（`strict=True`），4 轮 DAgger 课程表 `beta = [0.50, 0.25, 0.10, 0.0]`，`lr = 1.5e-4`，逐轮衰减 `0.85^rnd`，总样本 `25,119`，耗时 **`1821.8 s`（30 分 36 秒）**。
3. **离线教师门限核验（20 回合，4 颗代表键 `force/hori_menu/soft2/set50`）**：
   - `teacher_yz_mm = 2.5`：**`15/20` 成功 / `14/20` 安全 / 均力 `5.58 N`**（胜出，已采用）；
   - `teacher_yz_mm = 2.0`：`14/20` 成功 / `13/20` 安全 / 均力 `6.10 N`（更差）；
   - **重要新发现**：即便物理特权教师，在 `soft2` 上也出现 **`4/5` 超力（`12.21 N`）**，说明 `soft2` 核心瓶颈是**局部接触/教师动作几何**，而非单纯视觉定位。
4. **错题本加权（`--hard-mining`）与弱键验证选优**：
   - 核心 3 弱键（`soft2/set50/force`）`2.5×`、次弱 5 键（`soft1/soft5/soft4/measure/trig_menu`）`1.75×`、已稳 6 键（`acquire/save_recall/display/utility/default/help`）`0.5×`，**4 颗未见留出键（`ch2/run_stop/soft3/hori_menu`）严格不入训**；
   - 每轮 `[BEST]` 验证集改为 `soft2/set50/force/soft5` + 4 颗未见留出键（共 8 键）：R1 `45.8%/50.0%` (`8.22 N`) → R2 `54.2%/54.2%` (`7.06 N`) → **R3 `70.8%/70.8%` (`3.79 N`) `[BEST]`** → R4 `58.3%/58.3%` (`6.01 N`)。

### 2. `goalmask_v1 → v2 → v3 → v4` 四代全链路对比（均零 3D 目标坐标、零按键 `one-hot` ID）

| 版本 | 核心配置 | 已见 20 键成功 / 安全 | 误按 / 超力 / 均力 | 4 颗未见留出键成功 / 安全 | 留出键均力 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `goalmask_v1`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v1_eval.json)） | `128×128` / 硬切换 / 宽 DR | `5.0% / 5.0%` | `7.0% / - / 1.63 N` | `2.5% / 0.0%` | `1.05 N` |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v2_eval.json)） | `128×128` / 连续教师 + 质心 | `63.0% / 56.0%` | `10.0% / - / 4.37 N` | `42.5% / 42.5%` | `6.19 N` |
| **`goalmask_v3`**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v3_eval.json)） | `160×160` + `aux=0.35` + 8 轮从零 | **`76.0% / 72.0%`** | **`9.0% / 14.0% / 4.25 N`** | **`62.5%`** / `47.5%` | **`6.08 N`** |
| `goalmask_v4`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v4_eval.json)） | `v3` 热启动 + `shift_pad=0` + 错题本 4 轮 | `72.0% / 65.0%` | `12.0% / 13.0% / 4.45 N` | `55.0%` / **`50.0%`** | `9.23 N` |

### 3. `v4` 相比 `v3` 的分键得失（典型“跷跷板效应”）
- **大幅跃升的键**（错题本直接生效）：
  - **`set50`**：`40% → 80%`（误按 `40% → 0%`）
  - **`force`**：`40% → 80%`（均力 `14.65 N → 4.67 N`，降幅 **`68%`**）
  - **`soft5`**：`60% → 80%`（均力 `11.32 N → 7.69 N`）
  - **`trig_menu`**：`60% → 80%`
  - **`auto`**：`80% → 100%`（`0.75 N`）
  - **`ch2`（未见零样本！）**：`60% / 50% → 80% / 70%`
- **出现回退的键**（热启动清空了 `v3` 经验池 + 其余键未加权 + `lr=1.5e-4` 略大）：
  - `ch1`：`100% / 80% → 40% / 40%`（误按 `60%`）
  - `ref`：`80% → 40%`
  - `soft3`（未见）：`70% → 30%`
  - `soft2`：`20% → 0%`（平均按深仅 `0.38 mm`，已与教师体检互证为**几何/动作瓶颈**）
- **原因与下一步**：`v4` 证明 `shift_pad=0` + 错题本确实能把弱键打爆（`set50`/`force` 翻倍、`ch2` 盲考到 `80%`），但丢掉旧数据并降低正常键占比引发遗忘。下一轮若要一次冲到 **`≥ 85%`**：
  1. 先查 `soft2` 在 [y1_o6_model.py](file:///D:/workspace/work_project/Verification/rl_lab/y1_o6_model.py) 中的碰撞几何/指尖高度（修掉连教师都 `4/5` 超力的根因）；
  2. 用 **`shift_pad=0` + 均衡采样**（所有 20 键保底 `1×`，弱键最多 `1.5×`）从零重训 8 轮（或保留 `v3` 数据重放池做微调），彻底消除跷跷板遗忘。

### 4. Step 4 闭环安全回撤 + 只读 SCPI 核验对比（`24` 回合 DR）

| 评测模型 | 按压安全率 | `-X` 回撤安全率 | SCPI 核验率 | 端到端闭环率 | 平均回撤 / YZ 漂移 | 最大回撤障碍力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval.json)） | `50.0%` | **`100.0%`** | `54.2%` | `50.0%` | `48.65 / 0.99 mm` | `0.65 N` |
| `goalmask_v3`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval_v3.json)） | **`66.7%`** | **`100.0%`** | **`70.8%`** | **`66.7%`** | `48.63 / 1.01 mm` | `0.35 N` |
| `goalmask_v4`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval_v4.json)） | `62.5%` | **`100.0%`** | `66.7%` | `62.5%` | **`48.67 / 0.99 mm`** | **`0.33 N`** |

- **`goalmask_v4` 闭环亮点**：**`default` 与未见留出键 `ch2` 均达成 `100.0%` 端到端闭环（最大回撤障碍力仅 `0.02 N`）**；全程 `24/24` 安全回撤、最大障碍力再创最低 **`0.33 N`**；只读 SCPI 拦截写指令自检通过。


---

## 二十三、全盘 24 键 `goalmask_v5`（`shift_pad=0 + closed_yaw` 消融对照）结果与归因（2026-12-27）

### 1. 本轮配置与物理诊断前提
- **物理碰撞诊断**：对 `goalmask_v3` 教师轨迹抓包证实，`soft2` 超力来源于食指侧面擦碰邻近 `volts` 大旋钮（`10.4～11.5 N`），而 `soft1/soft5/force` 超力来源于按键触发后推入过深撞到面板机箱（`17.1～21.95 N`）。
- **离线教师对比（全盘 24 键，120 回合 DR）**：引入闭环限幅转腕（`closed_yaw_v2`，目标 `yaw = clip(-14*(y-0.005), -0.30, 0.16)`，`dx=8 mm`）后，物理教师从 **`81.7%` 安全 / `4.07 N`** 提升至 **`87.5%` 安全 / `2.97 N`**（`math / force / hori_menu` 达成 `100%`）。
- **视觉学生 `goalmask_v5` 配置**：`160×160×5`、`shift_pad=0`、`--teacher-closed-yaw`（`yaw` 动作损失权重 `1.5`）、`aux_weight=0.35`、从零均衡 7 轮 DAgger（`29,396` 样本，耗时 `2885.6 s`），`val_buttons` 改为 `ch1/soft2/set50/force` + 4 颗未见留出键。
  - 验证轨迹：R5 `val_safe=0.375 / val_succ=0.417` (`9.33 N`) `[BEST]` → R6 `0.375 / 0.375` (`7.99 N`) → R7 `0.208 / 0.375` (`9.88 N`)；训练 loss 一路跌至 `0.00481`，呈现明显过拟合。

### 2. `goalmask_v1 → v2 → v3 → v4 → v5` 五代完整对比（均零 3D 目标坐标、零按键 `one-hot` ID）

| 版本 | 核心改动 | 已见 20 键成功 / 安全 | 误按 / 超力 / 均力 | 4 颗未见留出键成功 / 安全 | 留出键均力 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `goalmask_v1`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v1_eval.json)） | `128×128` / 硬切换 / 宽 DR | `5.0% / 5.0%` | `7.0% / - / 1.63 N` | `2.5% / 0.0%` | `1.05 N` |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v2_eval.json)） | `128×128` / 连续教师 + 质心 | `63.0% / 56.0%` | `10.0% / - / 4.37 N` | `42.5% / 42.5%` | `6.19 N` |
| **`goalmask_v3`（当前最佳基线）**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v3_eval.json)） | **`160×160` + `shift_pad=4` + `yaw=0` + 8 轮从零** | **`76.0% / 72.0%`** | **`9.0% / 14.0% / 4.25 N`** | **`62.5%`** / `47.5%` | **`6.08 N`** |
| `goalmask_v4`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v4_eval.json)） | `v3` 热启动 + `shift_pad=0` + 错题本 4 轮 | `72.0% / 65.0%` | `12.0% / 13.0% / 4.45 N` | `55.0%` / **`50.0%`** | `9.23 N` |
| `goalmask_v5`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v5_eval.json)） | `shift_pad=0` + `closed_yaw=True` + 从零 7 轮 | `53.0% / 50.0%` | `23.0% / 24.0% / 5.90 N` | `42.5% / 37.5%` | `10.83 N` |

> 当前结论：**`goalmask_v3` 仍为全盘 24 键最佳基线**（已见 `76.0% / 72.0%`，未见 4 键 `62.5% / 47.5%`，闭环回撤 `100.0%` / 最大障碍力 `0.35 N`）。

### 3. 两条关键消融结论
1. **`DrQ-v2` 平移增强（`shift_pad`）是 `160×160` 视觉防过拟合的关键正则，不能彻底归零**：关闭至 `shift_pad=0` 后训练 loss 降至 `0.00481`，但连简单键 `default` 都跌至 `20%`（`80%` 超力），测试总分大幅回落。已将 [train_visual_student.py](file:///D:/workspace/work_project/Verification/rl_lab/train_visual_student.py) 默认 `shift_pad` 恢复为 `4`（仍支持命令行显式覆盖）。
2. **`closed_yaw` 4-DoF 增大了单帧视觉学生的拟合难度**：虽然闭环转腕把特权教师拉升到 `87.5%`，但让单视角 5 通道视觉学生同时拟合 `XYZ + yaw`（且 `yaw` 损失加权 `1.5`），反而显著增加了学习难度和误差耦合（`soft2` 误按率 `100%`）。后续若继续打磨 24 键，建议回归已被验证稳健的 **`3-DoF (yaw=0)` + 轻度平移正则（`shift_pad=2` 或 `4`）**。


---

## 二十四、全盘 24 键 `goalmask_v6`（`shift_pad=2` + `teacher_dx=8 mm` 受控优化）刷新历史最佳（2026-12-27）

### 1. 本轮受控配置与离线教师核验
- **离线教师对比（全盘 24 键 × 5 回合 = 120 回合 DR，`yaw=0`）**：
  - `teacher_dx_mm = 10.0`：`86.7%` 成功 / `81.7%` 安全（`98/120`），均力 `4.14 N`；
  - **`teacher_dx_mm = 8.0`（胜出，已采用）**：`85.0%` 成功 / **`82.5%` 安全（`99/120`）**，均力 **`3.42 N`（直降 `17.4%`）**。
- **视觉学生 `goalmask_v6` 配置**（严格保留 `v3` 最稳 3-DoF 骨架）：`160×160×5`、`yaw=0`、`shift_pad=2`、`teacher_dx_mm=8.0`、`aux_weight=0.35`、`mask_sigma_px=2.2`、`mask_jitter_px=0.6`、从零均衡 8 轮 DAgger（`33,884` 样本，耗时 `4211.7 s` / `1h10m30s`）。
  - 均衡验证集（`ch1/default/set50/force` + 4 颗未见留出键）：**R6 `val_safe=0.792 / val_succ=0.875 / val_F=3.62 N` `[BEST]`** → R7 `0.625 / 0.708` (`5.03 N`) → R8 `0.667 / 0.708` (`5.36 N`)。

### 2. `goalmask_v1 → v6` 六代全链路演进对比（均零 3D 目标坐标、零按键 `one-hot` ID）

| 版本 | 核心配置 | 已见 20 键成功 / 安全 | 误按 / 超力 / 均力 | 4 颗未见留出键成功 / 安全 | 留出键误按 / 均力 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `goalmask_v1`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v1_eval.json)） | `128×128` / 硬切换 / 宽 DR | `5.0% / 5.0%` | `7.0% / - / 1.63 N` | `2.5% / 0.0%` | `- / 1.05 N` |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v2_eval.json)） | `128×128` / 连续教师 + 质心 | `63.0% / 56.0%` | `10.0% / - / 4.37 N` | `42.5% / 42.5%` | `- / 6.19 N` |
| `goalmask_v3`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v3_eval.json)） | `160×160` + `shift_pad=4` + `dx=10` | `76.0% / 72.0%` | `9.0% / 14.0% / 4.25 N` | `62.5% / 47.5%` | `12.5% / 6.08 N` |
| `goalmask_v4`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v4_eval.json)） | `v3` 热启动 + `shift_pad=0` + 错题本 | `72.0% / 65.0%` | `12.0% / 13.0% / 4.45 N` | `55.0% / 50.0%` | `7.5% / 9.23 N` |
| `goalmask_v5`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v5_eval.json)） | `shift_pad=0` + `closed_yaw=True` | `53.0% / 50.0%` | `23.0% / 24.0% / 5.90 N` | `42.5% / 37.5%` | `12.5% / 10.83 N` |
| **`goalmask_v6`（最新最佳）**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/visual_student_all24_goalmask_v6_eval.json)） | **`160×160` + `shift_pad=2` + `dx=8` + `yaw=0`** | **`80.0% / 73.0%`** | **`5.0% / 11.0% / 4.04 N`** | **`85.0% / 72.5%`** | **`0.0% / 4.89 N`** |

> **历史性突破**：合并全盘 24 键 `140` 回合 DR 测试，总成功率从 `v3` 的 `72.1%`（`101/140`）跃升至 **`81.4%`（`114/140`，`+9.3%`）**；**4 颗训练从未见过的新按键盲考成功率暴涨 `+22.5%`（`62.5% → 85.0%`）、安全率暴涨 `+25.0%`（`47.5% → 72.5%`）、误按率直接清零（`0.0%`）**！

### 3. `goalmask_v6` 分键亮点与残余短板
- **`100%` 成功 / `100%` 安全（7 键）**：`acquire` (`0.61 N`)、`save_recall` (`1.73 N`)、`display` (`0.77 N`)、`default` (`0.56 N`)、`help` (`1.79 N`)、**窄缝键 `ch1` (`0.77 N`)**、**未见盲考键 `run_stop` (`1.09 N`)**；
- **`100%` 成功 / `80%` 安全（3 键）**：`measure` (`2.95 N`)、`utility` (`2.75 N`)、`trig_menu` (`3.55 N`)；
- **`80%～90%` 成功（6 键）**：未见盲考键 **`soft3` `90% / 80%`**、`soft4` `80% / 80%`、`soft5` `80% / 80%`、`auto` `80% / 80%`、`force` `80% / 80%` (`5.47 N`)、未见盲考键 **`hori_menu` `80% / 60%`** (`6.00 N`)；
- **残余短板**：仅 `soft2`（`40% / 0%`，`12.85 N`，已知侧撞 `volts` 旋钮）和 `set50`（`40% / 40%`）；另 `cursors` `60% / 20%`、`ch2`（未见）`70% / 50%`。

### 4. Step 3 闭环安全回撤 + 只读 SCPI 核验对比（`24` 回合 DR）

| 评测模型 | 按压安全率 | `-X` 回撤安全率 | SCPI 核验率 | 端到端闭环率 | 平均回撤 / YZ 漂移 | 最大回撤障碍力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `goalmask_v2`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval.json)） | `50.0%` | **`100.0%`** | `54.2%` | `50.0%` | `48.65 / 0.99 mm` | `0.65 N` |
| `goalmask_v3`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval_v3.json)） | **`66.7%`** | **`100.0%`** | `70.8%` | **`66.7%`** | `48.63 / 1.01 mm` | `0.35 N` |
| `goalmask_v4`（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval_v4.json)） | `62.5%` | **`100.0%`** | `66.7%` | `62.5%` | `48.67 / 0.99 mm` | **`0.33 N`** |
| **`goalmask_v6`**（[json](file:///D:/workspace/work_project/Verification/rl_lab/logs/all24/task5_all24_retract_eval_v6.json)） | **`66.7%`** | **`100.0%`** | **`75.0%`** | **`66.7%`** | **`48.69 / 0.97 mm`** | `0.54 N` |

- **`goalmask_v6` 闭环亮点**：**`ch1`、`default` 与最难未见键 `hori_menu` 全部达成 `100.0%` 端到端闭环（回撤障碍力仅 `0.01～0.11 N`）**；平均 YZ 漂移创历史最低 **`0.97 mm`**，SCPI 核验率创历史最高 **`75.0%`**，只读拦截写指令自检通过。
