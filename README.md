# Y1 六轴机械臂 + LinkerHand O6 灵巧手 示波器视觉定位与力安全操作算法展示

> 本仓库聚焦 **灵巧操作、视觉伺服、强化学习与控制算法设计**，按演进顺序完整呈现 **V1（VLM 语义定位 + 深度校验 + 手眼标定 + SCPI 反思闭环）→ V2（操作空间控制 `DLS-OSC` + 力安全强化学习 + 端到端 RGB-D 视觉策略蒸馏 + 纯雅可比安全回撤）** 的核心建模公式、实验数据、源代码与演示视频。

![Y1 + O6 三键按压与直线安全回撤演示](assets/videos/demo_press_retract_3btns.gif)

- **高清演示视频（MP4, 640×400, 25 fps）**：[`assets/videos/demo_press_retract_3btns.mp4`](assets/videos/demo_press_retract_3btns.mp4)
- **演示策略**：**桌面鲁棒平滑版视觉模型（最终推荐版）**（代号：`visual_student_bench_smooth_robust_v2.pt`；依次执行 `CH1` → `Default Setup` → `Auto` 按压，每次触发后冻结手指并沿 **`-X` 直线安全回撤 50 mm**，再平滑退回原点）

---

## 核心算法指标总览

| 维度 | 关键指标 |
| :--- | :--- |
| **力安全教师模型（`r10f_ppo_press_smooth`）** | 30 回合 **`96.7%` 成功 / `90.0%` 安全 / `2.91 N`**（对比早期无力控基线 `315.84 N` 下降超 **99%**） |
| **标称平滑版视觉模型（`bench_smooth_v1`）** | 标称 60 回合 **`95.0% / 95.0%`（`0.0%` 误按 / `2.63 N`）**；180 回合多随机种子 **`90.6 ± 3.4%`** 成功 / **`87.8 ± 5.2%`** 安全 |
| **桌面鲁棒平滑版视觉模型（`robust_v2`）** | 小偏差+传感器劣化 **`93.3% / 90.0%`（`3.06 N`）**；相机小偏差（`±2 cm/±3°`）**`93.3% / 90.0%`（`2.85 N`）** |
| **端到端实时性（RTX 4060 / CPU）** | CUDA 单帧推理 `1.0536 ms` + `DLS-OSC` `0.0797 ms` = **`1.1333 ms`（`882.4 Hz`）**；CPU **`2.3538 ms`（`424.8 Hz`）** |
| **闭环安全回撤与核验（Task 5）** | 纯位置雅可比 `Jp` 直线 `-X` 回撤安全率 **`100.0%`（30/30）**，最大障碍擦碰力 **`1.34～1.73 N`**；只读 SCPI 阻断全部写指令 |

### 常见英文模型与术语对照表

| 中文说明 | 文件 / 代码里的英文代号 | 一句话解释 |
| :--- | :--- | :--- |
| **早期无力控基线教师** | `r1b_ppo_press_all` | 最早跑通的版本，但没限制按压力，峰值飙到 `315.84 N` |
| **力安全教师（平滑前）** | `r10d_ppo_press_boost` | 加上力安全与防积分饱和后的教师，但动作仍偏抖 |
| **力安全教师（平滑后）** | `r10f_ppo_press_smooth` | 加入动作平滑惩罚（`jerk=-0.12`）的最优教师，`2.91 N` |
| **第三视角优化版视觉模型（平滑前）** | `visual_student_bench_opt_v2` | 用旧教师 `r10d` 蒸馏的视觉模型，成功率高但动作偏抖 |
| **第三视角平滑版视觉模型（标称最优）** | `visual_student_bench_smooth_v1` | 用新教师 `r10f` 蒸馏，动作平滑且标称机位精度最高（`95.0%`） |
| **第三视角超宽视角鲁棒版（`±5 cm / ±8°`）** | `visual_student_bench_smooth_robust_v1` | 训练时把相机晃动范围放宽 10 倍，抗大范围摆歪最强 |
| **第三视角桌面鲁棒版（最终推荐）** | `visual_student_bench_smooth_robust_v2` | 训练范围聚焦实用 `±3 cm / ±5°`（8 轮），常规桌面安装综合第一 |
| **腕部相机旧版视觉模型（未重标定）** | `visual_student_wrist_rgbd_level_v2` | 早期用未标定腕部外参训的旧模型，更新真实手眼参数后已停用 |
| **第三视角桌面相机（奥比中光）** | `cam_bench_d435i` | 固定在桌面右上方俯看示波器和机械手的第三视角相机 |
| **腕部相机（D435i）** | `cam_wrist_d435i` | 装在机械臂第 6 轴腕部、已同步真实手眼标定的相机 |

---

## 一、V1 阶段：VLM 语义定位 + 深度校验 + 手眼标定 + SCPI 反思闭环

在引入强化学习（V2）前，先构建了面向任意仪表面板的 **“大模型语义理解 → 局部精修 → 深度三维反投影 → 手眼标定 → 3 段安全轨迹 IK → 只读 SCPI 核验 → 失败反思重试”** 闭环链路（源码见 [`vlm_pipeline/`](vlm_pipeline/)）：

```text
RGB-D 抓拍
  → VLM 0～1000 归一化粗定位（紧贴按键帽边缘，过滤显示屏/背景/软键误检）
  → 局部放大裁剪二次精修（REFINE_CROP_PROMPT）
  → 冻结本地深度帧三维反投影校验（button_depth / region_depth / region_geometry）
  → Eye-in-Hand AX=XB 手眼标定坐标变换（handeye_calibration.py）
  → 3 段安全轨迹 IK（standoff 40 mm → press 2 mm → retreat）
  → 独立只读 SCPI 状态核验（C1:TRA? / C2:TRA? / TDIV? 等）
  → 失败反思重试与 JSON 证据归档（y1_visual_press.py）
```

### 手眼标定 $AX=XB$ 解耦最小二乘求解
对满足相对旋转角 $> 2^\circ$ 的位姿对 $(i, j)$，构造机械臂运动 $A_{ij} = G_j^{-1} G_i$ 与标定板运动 $B_{ij} = C_j C_i^{-1}$，先采用鲁棒损失 `soft_l1` 在 $\mathrm{SO}(3)$ 上求解旋转矩阵 $R_X$，再线性解算平移 $t_X$（见 [`vlm_pipeline/handeye_calibration.py`](vlm_pipeline/handeye_calibration.py)）：

```math
\min_{\omega \in \mathbb{R}^3} \sum_{(i,j)} \rho_{\mathrm{soft\_l1}}\left(\left\| R_{A_{ij}} \exp([\omega]_\times) - \exp([\omega]_\times) R_{B_{ij}} \right\|_F^2\right)
```

### V1（VLM 定位）vs V2（力安全 RL + 视觉伺服）对比

| 对比维度 | **V1：VLM + 深度校验 + 3 段 IK** | **V2：力安全 RL + 端到端 RGB-D 视觉伺服** |
| :--- | :--- | :--- |
| **定位泛化能力** | 强语义理解，支持自然语言指代与新面板按键 | 专注示波器高频核心键（`CH1` / `Default` / `Auto`） |
| **实时性与频率** | 依赖大模型 API（秒级响应），开环 3 段 IK | **CUDA `1.13 ms`（`882 Hz`）/ CPU `2.35 ms`（`425 Hz`）** 闭环 |
| **接触力安全与避障** | 依赖标定与位置精度，狭窄夹缝易擦碰 | 原生力控约束（均值 **`2.6～3.1 N`**）、平滑正则化与纯 `Jp` 安全回撤 |
| **上下游互补** | 负责**语义规划、首次定位与 SCPI 核验** | 负责**柔顺、平滑、防碰撞的灵巧手闭环执行** |

---

## 二、操作空间控制与防积分饱和算法（`DLS-OSC`）

在 MuJoCo 中按实测尺寸建模 Y1 六轴臂 + LinkerHand O6 右手 + **SIGLENT SDS 1102A** 示波器（`ch1` 位于上下旋钮 `volts` / `pos` 夹缝中，极具避障挑战），并完成双视角相机标定（`cam_bench_d435i` 优选 `right_side_high`，`< 25 cm` 盲区降至 `0.0%～0.9%`）。

控制器采用 **阻尼最小二乘操作空间控制（`DLS-OSC`）+ 精确零空间水平姿态投影 + 防积分饱和限幅**（见 [`code/oscilloscope_env.py`](code/oscilloscope_env.py)）：

### 1. 主任务：食指指尖位置阻尼最小二乘逆解
```math
J_p^\dagger = J_p^\top (J_p J_p^\top + \lambda^2 I_3)^{-1}, \qquad \Delta q_{\mathrm{pos}} = J_p^\dagger (0.012 a_{0:3})
```
其中阻尼系数 $\lambda = 0.035$，有效抑制接近奇异位形时的关节速度爆炸。

### 2. 零空间次任务：水平切入姿态与舒适构型
定义 `link6` 前向轴 $x_{\text{link6}}$ 与世界 $+X$ 方向（垂直面板方向）的姿态误差 $e_{\text{ori}} = x_{\text{link6}} \times [1, 0, 0]^\top$，在精确零空间投影矩阵 $N = I_6 - J_p^{\text{exact}} J_p$（$J_p^{\text{exact}} = J_p^\top(J_p J_p^\top + 10^{-6}I_3)^{-1}$）内叠加水平对齐、默认构型回归与腕部微调：

```math
\Delta q_{\mathrm{arm}} = \mathrm{clip}\left(\Delta q_{\mathrm{pos}} + N \left(0.35 J_r^\top e_{\mathrm{ori}} + 0.05 (q_{\mathrm{home}} - q_{\mathrm{arm}}) + \Delta q_{\mathrm{user}}\right),\; -\delta_{\max},\; \delta_{\max}\right)
```
（其中 $0.35 J_r^\top e_{\mathrm{ori}}$ 为水平姿态对齐项，$0.05 (q_{\mathrm{home}} - q_{\mathrm{arm}})$ 为舒适构型回归项。）

### 3. 防积分饱和（Anti-Windup）
每次直接相对于**当前实际关节角** $q_{\text{arm}}, q_{\text{hand}}$ 限幅下发目标指令，避免指尖抵住面板后指令持续累加把接触力顶爆：

```math
q_{\mathrm{arm}}^{\mathrm{cmd}} = q_{\mathrm{arm}} + \Delta q_{\mathrm{arm}}, \qquad q_{\mathrm{hand}}^{\mathrm{cmd}} = \mathrm{clip}\left(q_{\mathrm{point}} + 0.22 a_{6:12},\; q_{\mathrm{hand}} - 0.18,\; q_{\mathrm{hand}} + 0.18\right)
```

其中臂关节单步限幅 $\delta_{\max} = [0.025, 0.025, 0.028, 0.036, 0.040, 0.045]\text{ rad}$。

| 完整仿真装配环境 | 示波器真实面板贴图 |
| :---: | :---: |
| ![完整仿真装配环境](assets/rl/y1_o6_sim_preview.png) | ![示波器真实面板贴图](assets/vision/sds1102a_panel.png) |

| 标定后双相机视角预览 | 腕部 D435i 仿真视角 |
| :---: | :---: |
| ![标定后双相机视角预览](assets/vision/cameras_calibrated_preview.png) | ![腕部 D435i 仿真视角](assets/vision/d435i_sim_view.png) |

---

## 三、力安全强化学习教师策略设计（PPO）

针对早期基线（`r1b_ppo_press_all`）因 `tanh` 惩罚封顶导致峰值接触力飙升至 **`315.84 N`**、以及 `ch1` 夹缝成功率仅 `30%` 的问题，重新设计了 **走廊势能塑形（PBRS）+ 无封顶力控惩罚 + 障碍力拆分 + 原生平滑正则化** 奖励体系：

### 1. 两阶段走廊势能塑形（先对准再垂直压入）
在目标按键正前方 `4.8 cm` 处设置过渡锚点 $p_{\text{st}} = p_{\text{tgt}} - [0.048, 0, 0]^\top$，按面内偏差 $\|p_{\text{idx},yz} - p_{\text{tgt},yz}\|_2$ 平滑切换“先绕行对准 $p_{\text{st}}$”与“再直插目标 $p_{\text{tgt}}$”：

```math
\begin{aligned}
d_{\mathrm{direct}} &= \|p_{\mathrm{idx}} - p_{\mathrm{tgt}}\|_2, \qquad d_{\mathrm{via}} = \|p_{\mathrm{idx}} - p_{\mathrm{st}}\|_2 + \|p_{\mathrm{st}} - p_{\mathrm{tgt}}\|_2 \\
\alpha &= \mathrm{clip}\left(\frac{\|p_{\mathrm{idx},yz} - p_{\mathrm{tgt},yz}\|_2 - 0.004}{0.006},\; 0,\; 1\right) \\
\Phi(s) &= -\left(\alpha d_{\mathrm{via}} + (1 - \alpha) d_{\mathrm{direct}}\right), \qquad r_{\mathrm{pbrs}} = 55.0 (\Phi(s') - \Phi(s))
\end{aligned}
```

### 2. 无封顶接触力惩罚与障碍力拆分
将总接触力拆分为 **目标按键力** $F_n$ 与 **机箱/旋钮/误触键障碍力** $F_{\text{obs}}$：

```math
\begin{aligned}
r_{\mathrm{force}} &= \max\left(-20,\; -0.25 \max(0, F_n - 4.0) - 1.2 \max(0, F_n - 8.0)\right) \\
r_{\mathrm{obs}} &= \max\left(-10,\; -0.80 F_{\mathrm{obs}}\right)
\end{aligned}
```
一旦 $F_n > 40\text{ N}$ 或 $F_{\text{obs}} > 12\text{ N}$，立即提前终止回合并施加 $r_{\text{term}} = -25.0$ 重罚；触发深度奖励为 $r_{\text{depth}} = 90.0 \, \frac{d_{\text{tgt}} - d_{\text{prev}}}{0.0045}$，姿态倾斜惩罚为 $r_{\text{ori}} = -2.0 (1 - R_{\text{link6},00})$。

### 3. 训练期原生动作平滑正则化
实测证明推理端事后加 EMA 低通滤波会引发状态分布偏移（安全率 `86.7% → 45.0%`），因此在奖励函数中直接加入动作幅度与二阶抖动（Jerk）惩罚：

```math
r_{\mathrm{smooth}} = -0.02 \|a_t\|_2^2 - 0.12 \|a_t - a_{t-1}\|_2^2
```

- **演进结果**：
  - 早期无力控基线（`r1b_ppo_press_all`）：`70.0%` 成功 / **`315.84 N`**（`ch1` 仅 `30%`）；
  - 力安全教师・平滑前（`r10d_ppo_press_boost`）：`96.7%` 成功 / `86.7%` 安全 / `2.82 N`；
  - **力安全教师・平滑后（`r10f_ppo_press_smooth`）**：**`96.7%` 成功 / `90.0%` 安全 / `3.3%` 超力 / `2.91 N`**（`ch1` **`100% / 100% 安全 / 2.15 N`**），动作抖动降低 `61%～69%`。

---

## 四、端到端 RGB-D 视觉策略蒸馏与抗干扰设计

学生网络仅输入 **`128×128×4` RGB-D 图像 + 32 维本体/正运动学状态 + 3 维按键指令**（**无任何 3D 目标特权坐标**），通过 **在线 DAgger** 从平滑教师 `r10f_ppo_press_smooth` 蒸馏（见 [`code/train_visual_student.py`](code/train_visual_student.py)）。

### 1. 可微二维空间 Softmax 关键点提取（`SpatialSoftmax2D`）
对卷积特征图 $f \in \mathbb{R}^{C \times H \times W}$ 沿空间维度归一化，输出亚像素级二维关键点期望坐标：

```math
p_{c,h,w} = \frac{\exp(f_{c,h,w} / \tau)}{\sum_{h',w'} \exp(f_{c,h',w'} / \tau)}, \qquad \hat{x}_c = \sum_{h,w} p_{c,h,w} x_w, \qquad \hat{y}_c = \sum_{h,w} p_{c,h,w} y_h
```
配合 DrQ-v2 风格的 **`±4 px` 随机平移增广**（`--shift-pad 4`），逼迫网络学习“指尖—按键”相对视觉伺服而非死记绝对像素坐标。

### 2. 加权动作蒸馏 + 3D 相对坐标辅助监督损失
```math
\mathcal{L} = \frac{1}{12} \sum_{k=1}^{12} w_k \left(\mathrm{SmoothL1}_{\beta=0.05}(\hat{a}_k, a_k^*) + 0.5(\hat{a}_k - a_k^*)^2\right) + \lambda_{\mathrm{aux}} \mathrm{SmoothL1}_{\beta=0.1}\left(\hat{\Delta p},\; \frac{p_{\mathrm{tgt}} - p_{\mathrm{idx}}}{0.05}\right)
```
其中动作权重 $w = [2.5, 2.5, 2.5, 1, 1, 1, 0.5, \dots, 0.5]$（优先保住末端 `XYZ` 精度），辅助权重 $\lambda_{\text{aux}} = 0.1$，每轮余弦退火学习率按 $\eta_r = \eta_0 \cdot 0.85^r$ 衰减。

### 3. 多随机种子 180 回合封表评测（`seeds = 2026 / 2027 / 2028`）
数据来源：[`results/paper_multiseed_180ep.json`](results/paper_multiseed_180ep.json)

| 模型（中文说明 / 英文代号） | 相机视角 | 成功率（均值±标准差） | 安全成功率（均值±标准差） | 超力率 | 误按率 | 平均峰值力 (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **第三视角平滑版**（`bench_smooth_v1`） | 桌面右上方 | `90.6 ± 3.4%` | `87.8 ± 5.2%` | `9.4 ± 3.4%` | **`0.0%`** | `3.62 ± 0.66` |
| **第三视角优化版・平滑前**（`bench_opt_v2`） | 桌面右上方 | `93.9 ± 2.1%` | `87.8 ± 1.6%` | `6.1 ± 2.1%` | **`0.0%`** | `2.84 ± 0.14` |
| **腕部旧版・未重标定**（`wrist_rgbd_level_v2`）* | 腕部相机 | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0%` | `0.0%` | `0.00` |

> \*`wrist_rgbd_level_v2` 为真实手眼标定更新前旧模型（历史标定前成绩 `56.7%`）。

### 4. 端到端实时性基准（`N = 200`）
数据来源：[`results/paper_latency_bench.json`](results/paper_latency_bench.json)

| 链路 | 设备 | 均值 (ms) | P95 (ms) | 理论最高频率 |
| :--- | :---: | :---: | :---: | :---: |
| 单帧 RGB-D (`128×128×4`) 推理 | CUDA | `1.0536` | `1.3151` | — |
| 单帧 RGB-D (`128×128×4`) 推理 | CPU | `2.2741` | `2.7570` | — |
| `DLS-OSC` 单步求解 | CPU | `0.0797` | `0.1002` | — |
| **策略推理 + `DLS-OSC` 闭环** | **CUDA** | **`1.1333`** | — | **`882.4 Hz`** |
| **策略推理 + `DLS-OSC` 闭环** | **CPU** | **`2.3538`** | — | **`424.8 Hz`** |

### 5. 三代视觉学生 7 工况域外压力对比（每工况 30 回合，`seed = 2026`）
引入宽范围域随机化（`--robust-dr`：相机位置/姿态/视场角扰动 + 深度高斯 `σ=3 mm` / 系统偏置 `±4 mm` / `5%` 随机孔洞 + RGB 亮度/对比度 `±20%`）。
数据来源：[`paper_stress_test.json`](results/paper_stress_test.json) / [`paper_stress_test_robust_v1.json`](results/paper_stress_test_robust_v1.json) / [`paper_stress_test_robust_v2.json`](results/paper_stress_test_robust_v2.json)

| 测试工况（中文 / 英文代号） | 标称平滑版<br>(`bench_smooth_v1`) | 超宽鲁棒版<br>(`robust_v1`, `±5cm/±8°`) | 桌面鲁棒版<br>(`robust_v2`, `±3cm/±5°`) | 最优 |
| :--- | :---: | :---: | :---: | :---: |
| 标称精准机位（`nominal`, `±0.5cm/±0.7°`） | **`96.7% / 93.3%`** (`2.39 N`) | `86.7% / 86.7%` (`3.47 N`) | `83.3% / 83.3%` (`5.55 N`) | 标称平滑版 |
| 相机小偏差（`cam_small`, `±2.0cm/±3°`） | `80.0% / 76.7%` (`5.77 N`) | `90.0% / 86.7%` (`3.56 N`) | **`93.3% / 90.0%`** (`2.85 N`) | **桌面鲁棒版** |
| 相机大幅随手摆（`cam_wide`, `±5cm/±8°`） | `56.7% / 56.7%` (`10.04 N`) | **`76.7% / 73.3%`** (`6.80 N`) | `66.7% / 66.7%` (`6.93 N`) | **超宽鲁棒版** |
| 示波器摆歪 3°（`scope_yaw_3deg`） | `80.0% / 76.7%` (`6.07 N`) | `76.7% / 73.3%` (`6.44 N`) | **`83.3% / 80.0%`** (`5.46 N`) | **桌面鲁棒版** |
| 示波器摆歪 5°（`scope_yaw_5deg`） | `63.3% / 63.3%` (`7.71 N`) | `73.3% / 73.3%` (`8.24 N`) | **`76.7% / 73.3%`** (`6.90 N`) | **桌面鲁棒版** |
| 深度噪点/孔洞+变光（`sensor_degrade`） | **`93.3% / 90.0%`** (`3.80 N`) | `86.7% / 83.3%` (`4.28 N`) | `90.0% / 86.7%` (`3.97 N`) | 标称平滑版 |
| 小偏差+传感器劣化组合（`combined_realistic`） | `90.0% / 90.0%` (`4.05 N`) | `90.0% / 90.0%` (`3.49 N`) | **`93.3% / 90.0%`** (`3.06 N`) | **桌面鲁棒版** |

> **平滑效果**：标称 `||Δa_xyz||` 均值：`CH1` `0.748 → 0.089`（**-88.1%**）、`Default` `0.871 → 0.198`（**-77.3%**）、`Auto` `0.767 → 0.092`（**-88.0%**）。

| 平滑正则化前后接触力与动作变化对比 | 标称平滑版三键按压效果 |
| :---: | :---: |
| ![平滑前后对比](assets/rl/paper_opt_vs_smooth_traces.png) | ![三键按压效果](assets/rl/best_visual_press_3btns.png) |

**桌面鲁棒版**（`robust_v2`）闭环测试轨迹帧序列（`CH1` / `Default` / `Auto`）：

![robust_v2 闭环轨迹帧](assets/rl/rollout_robust_v2.png)

---

## 五、闭环安全回撤算法与只读 SCPI 核验（Task 5）

实现独立闭环模块 [`code/deploy_closed_loop.py`](code/deploy_closed_loop.py)，打通 **“视觉接近按压 → 沿 `-X` 直线安全回撤 → 平滑归位 → 只读远程 SCPI 核验”**：

### 纯位置阻尼雅可比 `-X` 直线回撤
初版直接复用 `DLS-OSC` 回撤时，零空间姿态拉回导致 `4.6～5.9 mm` 侧向漂移并擦碰周边旋钮（`10.6～17.7 N`）。改为**冻结手指关节 + 纯位置阻尼雅可比 $J_p$（移除零空间偏移）**：

```math
\Delta x = \mathrm{clip}(p_{\mathrm{wp}} - p_{\mathrm{idx}},\; -0.0025,\; 0.0025), \qquad \Delta q_{\mathrm{arm}} = \mathrm{clip}\left(J_p^\top (J_p J_p^\top + 0.04^2 I_3)^{-1} \Delta x,\; -0.025,\; 0.025\right)
```
其中 $p_{\text{wp}} = p_{\text{start}} - [0.050, 0, 0]^\top$，$q_{\text{hand}}^{\text{cmd}} = q_{\text{hand}}^{\text{hold}}$。实测侧向漂移降至 **`1.48～1.54 mm`**，回撤安全率达 **`100.0%`（30/30）**。

| 评测模型（中文说明 / 英文代号） | 按压安全率 | `-X` 回撤安全率 | SCPI 核验率 | 平均回撤距离 | 平均 YZ 漂移 | 回撤最大障碍力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **标称平滑版**（`bench_smooth_v1`, [`json`](results/task5_closed_loop_retract_eval.json)） | `90.0%` | **`100.0%`** | `90.0%` | `48.79 mm` | `1.48 mm` | **`1.73 N`** |
| **桌面鲁棒版**（`robust_v2`, [`json`](results/task5_closed_loop_retract_eval_robust_v2.json)） | `83.3%` | **`100.0%`** | `83.3%` | `48.92 mm` | `1.54 mm` | **`1.34 N`** |

- **严格只读 SCPI 核验**：查询白名单拦截全部写指令与分号拼接（阻断 `*RST`、`C1:TRA ON`、`C1:TRA?;*RST`），支持仿真 Mock 与实机 TCP `5025` 查询。
- **路线 2 兜底接口**：预留 `ArucoExtrinsicCalibrator`（`ArUco` 外参自标定）与 `WristRGBCentroidRefiner`（腕部 D435i 纯 RGB 像素偏移 → 限幅毫米级 `[dY, dZ]` 微调）。

---

## 六、仓库目录结构

```text
Project-Showcase/
├── README.md                                      # 算法设计、核心公式与结果总览（本文件）
├── vlm_pipeline/                                  # V1：VLM 语义定位、深度校验、手眼标定与 SCPI 编译
│   ├── button_localization.py                     # VLM 0-1000 粗定位 + 局部放大精修
│   ├── button_depth.py / region_depth.py          # 冻结深度帧三维反投影校验
│   ├── region_geometry.py / rgbd_analysis.py      # 几何计算与 RGB-D 分析
│   ├── handeye_calibration.py                     # Eye-in-Hand AX=XB 手眼标定
│   ├── y1_visual_press.py / y1_motion_preview.py  # 3 段 IK + SCPI 核验与反思重试
│   ├── scpi_compiler.py                           # 参数绑定、单位换算与 SCPI 编译
│   └── prompts_templates.py / prompts_contracts.py
├── code/                                          # V2：DLS-OSC、力安全 RL、视觉蒸馏、评测与安全回撤
│   ├── y1_o6_model.py                             # 仿真模型装配
│   ├── oscilloscope_env.py                        # DLS-OSC + PBRS 走廊势能 + 力安全环境
│   ├── train_rl.py                                # 力安全 PPO 教师训练
│   ├── train_visual_student.py                    # Spatial-Softmax + DAgger + --robust-dr 蒸馏
│   ├── eval_paper_suite.py                        # 180 回合封表、实时性、压力测试与出图
│   ├── deploy_closed_loop.py                      # 纯 Jp -X 回撤 + 只读 SCPI + 兜底接口
│   └── view_robot.py                              # 125 Hz 平滑可视化回放（默认桌面鲁棒版）
├── assets/
│   ├── videos/                                    # 三键按压 + -X 安全回撤演示 MP4 / GIF
│   ├── vision/                                    # 双相机标定预览、腕部视角、面板贴图
│   └── rl/                                        # 仿真环境、平滑对比图、按压效果图、rollout 帧
├── results/                                       # 全部评测原始 JSON 数据
└── docs/
    └── EXPERIMENT_LOG.md                          # 完整 16 节实验日志与演进记录
```

### 快速说明
- 本仓库聚焦 **算法、公式、核心代码与实验数据展示**，不包含任何凭证、数据库或大体积模型权重。
- 本地具备仿真环境与模型资产时，运行可视化回放（默认加载**桌面鲁棒平滑版** `robust_v2` 并带 `-X` 安全回撤与归位）：
  ```bash
  python code/view_robot.py --visual-model
  ```
