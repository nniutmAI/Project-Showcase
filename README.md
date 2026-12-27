# Y1 六轴机械臂 + LinkerHand O6 灵巧手 示波器视觉力安全按压项目展示

> 本仓库按工程演进顺序系统汇总了 **V1（VLM 语义视觉定位 + 深度校验 + 手眼标定 + SCPI 反思重试）→ V2（硬件转接件 CAD/DFM → 1:1 物理仿真与视觉相机标定 → 力安全强化学习教师策略 → 端到端 RGB-D 视觉学生蒸馏与抗干扰升级 → 真机闭环安全回撤与只读 SCPI 核验）** 全链路成果、核心代码、评测数据、工程图纸与演示视频。

![Y1 + O6 三键按压与直线安全回撤演示](assets/videos/demo_press_retract_3btns.gif)

- **高清演示视频（MP4, 640×400, 25 fps）**：[`assets/videos/demo_press_retract_3btns.mp4`](assets/videos/demo_press_retract_3btns.mp4)
- **演示策略**：**桌面鲁棒平滑版视觉模型（最终推荐版）**（代号：`visual_student_bench_smooth_robust_v2.pt`；按压目标依次为 `CH1` → `Default Setup` → `Auto`；每次触发后冻结手指并沿 **`-X` 直线安全回撤 50 mm**，再平滑退回原点）

---

## 核心指标总览

| 维度 | 关键指标 |
| :--- | :--- |
| **硬件转接法兰（Ø57 齐平）** | 总高 `46.0 mm`，净腔 `37.0 mm`，**布尔/紧固件干涉 `0.0 mm³`**，DFM 全检壁厚 **`≥ 0.982 mm`**（结构承力壁 `≥ 1.148 mm`） |
| **力安全教师模型（`r10f_ppo_press_smooth`）** | 30 回合 **`96.7%` 成功 / `90.0%` 安全 / `2.91 N`**（对比早期无力安全约束基线 `315.84 N` 降低超 **99%**） |
| **标称平滑版视觉模型（`bench_smooth_v1`）** | 标称 60 回合 **`95.0% / 95.0%`（`0.0%` 误按 / `2.63 N`）**；180 回合多随机种子 **`90.6 ± 3.4%`** 成功 / **`87.8 ± 5.2%`** 安全 |
| **桌面鲁棒平滑版视觉模型（`robust_v2`）** | 真实小偏+传感器劣化 **`93.3% / 90.0%`（`3.06 N`）**；相机小偏差（`±2 cm/±3°`）**`93.3% / 90.0%`（`2.85 N`）** |
| **端到端实时性（RTX 4060 / CPU）** | CUDA 单帧推理 `1.0536 ms` + `DLS-OSC` `0.0797 ms` = **`1.1333 ms`（`882.4 Hz`）**；CPU **`2.3538 ms`（`424.8 Hz`）** |
| **Task 5 闭环回撤与核验** | 纯位置雅可比 `Jp` 直线 `-X` 回撤安全率 **`100.0%`（30/30）**，最大障碍擦碰力 **`1.34～1.73 N`**；只读 SCPI 阻断全部写指令 |

### 常见英文模型与术语对照表（方便对照日志/JSON）

| 中文说明 | 文件 / 代码里的英文代号 | 一句话解释 |
| :--- | :--- | :--- |
| **早期无力控基线教师** | `r1b_ppo_press_all` | 最早跑通的版本，但没限制按压力，峰值飙到 `315.84 N` |
| **力安全教师（平滑前）** | `r10d_ppo_press_boost` | 加上力安全与防积分饱和后的教师，但动作仍有点抖 |
| **力安全教师（平滑后）** | `r10f_ppo_press_smooth` | 加入动作平滑惩罚（`jerk=-0.12`）的最优教师，`2.91 N` |
| **第三视角优化版视觉模型（平滑前）** | `visual_student_bench_opt_v2` | 用旧教师 `r10d` 蒸馏出来的视觉模型，成功率高但动作偏抖 |
| **第三视角平滑版视觉模型（标称最优）** | `visual_student_bench_smooth_v1` | 用新教师 `r10f` 蒸馏，动作平滑且标称机位精度最高（`95.0%`） |
| **第三视角超宽视角鲁棒版（`±5 cm / ±8°`）** | `visual_student_bench_smooth_robust_v1` | 训练时把相机随手晃的范围放宽 10 倍，抗大范围摆歪最强 |
| **第三视角桌面鲁棒版（最终推荐）** | `visual_student_bench_smooth_robust_v2` | 训练范围聚焦实用 `±3 cm / ±5°`（8 轮），常规桌面安装综合第一 |
| **腕部相机旧版视觉模型（未重标定）** | `visual_student_wrist_rgbd_level_v2` | 早期用未标定腕部外参训的旧模型，更新真实手眼参数后已停用 |
| **第三视角桌面相机（奥比中光）** | `cam_bench_d435i` | 仿真里固定在桌面右上方俯看示波器和机械手的第三视角相机 |
| **腕部相机（D435i）** | `cam_wrist_d435i` | 装在机械臂第 6 轴腕部、已同步真实手眼标定的相机 |

---

## 一、V1 版本：VLM 语义定位 + 深度校验 + 手眼标定 + SCPI 反思闭环

在引入强化学习（V2）之前，先搭建了面向真实仪器的 **“大模型语义理解 + 几何深度校验 + 确定性 SCPI 编译与核验”** 完整自主按压与计量检定链路（核心源码见 [`vlm_pipeline/`](vlm_pipeline/)）：

```text
RGB-D 抓拍
  → VLM 0～1000 归一化粗定位（紧贴按键帽边缘，过滤背景/显示屏/软键误检）
  → 局部放大裁剪二次精修（REFINE_CROP_PROMPT）
  → 冻结本地深度帧三维反投影校验（button_depth / region_depth / region_geometry）
  → Eye-in-Hand AX=XB 手眼标定坐标变换（handeye_calibration.py）
  → 3 段安全轨迹 IK（standoff 40 mm → press 2 mm → retreat）
  → 独立只读 SCPI 状态核验（C1:TRA? / C2:TRA? / TDIV? 等）
  → 失败反思重试与 JSON 证据归档（y1_visual_press.py）
```

- **文档 RAG / VLM 提示词与响应契约**：[`vlm_pipeline/prompts_templates.py`](vlm_pipeline/prompts_templates.py)、[`vlm_pipeline/prompts_contracts.py`](vlm_pipeline/prompts_contracts.py) 与确定性参数/单位/范围编译器 [`vlm_pipeline/scpi_compiler.py`](vlm_pipeline/scpi_compiler.py)。
- **V1（VLM）vs V2（力安全 RL + 端到端 RGB-D 视觉学生）对比**：

| 对比维度 | **V1：VLM + 深度校验 + 3 段 IK** | **V2：力安全 RL + 端到端 RGB-D 视觉伺服** |
| :--- | :--- | :--- |
| **定位泛化能力** | 强语义理解，支持任意自然语言指代与新面板按键 | 专注示波器高频核心键（`CH1` / `Default` / `Auto`） |
| **实时性与频率** | 依赖大模型 API（秒级响应），开环 3 段 IK 执行 | **CUDA `1.13 ms`（`882 Hz`）/ CPU `2.35 ms`（`425 Hz`）** 闭环 |
| **接触力安全与避障** | 依赖标定与位置精度，狭窄夹缝易擦碰 | 原生接触力约束（均值 **`2.6～3.1 N`**）、平滑正则化与纯 `Jp` `-X` 安全回撤 |
| **互补关系** | 作为上游**语义规划、首次定位与 SCPI 核验** | 作为下游**柔顺、平滑、防碰撞的灵巧手闭环执行器** |

---

## 二、硬件结构设计（Y1 `link6` ↔ LinkerHand O6 右手转接件）

针对 Y1 末端法兰与 LinkerHand O6 右手无法直接装配、且底部 `XT30(2+2)` 电源信号插头需要走线冗余空间的问题，设计了两段式齐平转接组件（详见 [`docs/ADAPTER_README.md`](docs/ADAPTER_README.md)）：

- **外径与高度**：外径 **`Ø57.0 mm`** 与 Y1 `link6` 完全齐平；件 A（`10.0 mm`）+ 件 B（`36.0 mm`）总叠加高度 **`46.0 mm`**（较初版缩短 `10 mm`），内部预留 **`37.0 mm`** 净腔，`-X` 侧 **`22.0 × 21.5 mm`（R5）** 出线窗下方无螺钉。
- **DFM 可制造性全检修复**：排查并修复 3 处 `< 0.8 mm` 薄壁/刀口问题：
  1. 件 A 外圈倒角 `0.8 → 0.4 mm`：底面 M3 螺母槽外角到倒角边壁厚 `0.748 → 1.148 mm`；
  2. 件 B 顶面 XT30 走线槽调整为 `12.5 × 15.6 mm`（R3.0）：左侧 O6 避让窝到走线槽从 `-0.008 mm`（刀口）提升至 **`1.177 mm`**；
  3. 件 B `-X` 侧出线窗切削深度延伸至 `X = -12.5 mm`：彻底切穿圆筒内壁并多切 **`0.982 mm`**，消除渐薄唇边。
- **打印材料建议**：首选 **PA12 尼龙（SLS/MJF）**（韧性高、各向同性、螺母槽不易崩裂）；次选高韧性树脂（SLA）或 PC/PETG；直接发厂文件位于 [`cad/`](cad/)。

| 爆炸装配与螺丝方向图 | Y1 `link6` 螺栓剖面接触图 |
| :---: | :---: |
| ![爆炸装配与螺丝方向图](assets/cad/adapter_assembly_guide.png) | ![Y1 link6 螺栓剖面接触图](assets/cad/link6_bolt_section.png) |

| 四视图中文工程图 | 3D 装配渲染图 |
| :---: | :---: |
| ![四视图中文工程图](assets/cad/adapter_blueprint.png) | ![3D 装配渲染图](assets/cad/adapter_assembly_render.png) |

---

## 三、物理仿真建模与视觉相机标定

在 MuJoCo 中集成 Y1 六轴机械臂、Ø57 转接件 STL、LinkerHand O6 右手 URDF（6 主动关节 + 5 联动约束），按实测尺寸建模 **SIGLENT SDS 1102A** 示波器物理面板（抬高 `14.5 cm`）与真实弹簧滑块按键（`ch1`、`default`、`auto`）：

- **`ch1` 夹缝难题**：`ch1` 位于 `volts`（上凸约 `19 mm`）与 `pos`（下凸约 `15 mm`）旋钮正中间的竖直夹缝内，极大考验避障与正对切入精度。
- **双视角相机真实标定**：
  - 腕部相机 `cam_wrist_d435i` 同步真实 D435i 手眼标定参数（`fovy = 43.02°`）；
  - 第三视角桌面相机 `cam_bench_d435i`（Orbbec Gemini Max）在 9 组候选机位中优选 `right_side_high`，将 `< 25 cm` 近距盲区占比从 `11.3%` 降至 **`0.0%～0.9%`**。

| 完整仿真装配环境 | 示波器真实面板贴图 |
| :---: | :---: |
| ![完整仿真装配环境](assets/rl/y1_o6_sim_preview.png) | ![示波器真实面板贴图](assets/vision/sds1102a_panel.png) |

| 标定后双相机视角预览 | 腕部 D435i 仿真视角 |
| :---: | :---: |
| ![标定后双相机视角预览](assets/vision/cameras_calibrated_preview.png) | ![腕部 D435i 仿真视角](assets/vision/d435i_sim_view.png) |

---

## 四、力安全强化学习教师策略演进

采用 12 维连续动作（机械臂阻尼最小二乘操作空间控制 `DLS-OSC` + 6 个主动手指增量）与域随机化（DR）训练 PPO 教师策略，核心解决了 **力控失真、积分饱和、姿态倾斜与高频震颤** 四大问题（完整迭代记录见 [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)）：

1. **早期无力控基线（`r1b_ppo_press_all`）**：虽达 `70%` 成功率，但因 `tanh` 惩罚封顶与 `data.ctrl` 积分饱和，平均峰值接触力高达 **`315.84 N`**，且 `ch1` 仅 `30%`。
2. **力安全 + 防积分饱和 + 障碍力拆分**：解除惩罚封顶、增加超力硬终止与 `qpos ± 限幅` 防积分饱和，并区分目标按键力与面板/旋钮障碍擦碰力。
3. **平滑正则化微调（平滑前 `r10d` → 过度平滑 `r10e` → 最优 `r10f`）**：通过 `act_pen = -0.02, jerk_pen = -0.12` 原生训练期平滑惩罚（验证推理端事后 EMA 滤波会破坏分布使安全率暴跌），最终**力安全平滑教师**（`r10f_ppo_press_smooth`）达到 **`96.7%` 成功 / `90.0%` 安全 / `3.3%` 超力 / `2.91 N`**（`ch1` **`100% / 100% 安全 / 2.15 N`**），动作抖动降低 `61%～69%`。

---

## 五、端到端 RGB-D 视觉学生蒸馏与抗干扰升级

采用 **Spatial-Softmax CNN + 32 维本体/FK + 目标 one-hot** 网络（**无任何特权 3D 目标坐标输入**），配合 **在线 DAgger**、`--shift-pad 4`（DrQ-v2 图像平移增广）与 `--aux-weight 0.1`（训练期 3D 相对坐标辅助监督）蒸馏视觉学生策略。

### 1. 多随机种子 180 回合封表评测（`seeds = 2026 / 2027 / 2028`）
数据来源：[`results/paper_multiseed_180ep.json`](results/paper_multiseed_180ep.json)

| 模型（中文说明 / 英文代号） | 相机视角 | 成功率（均值±标准差） | 安全成功率（均值±标准差） | 超力率 | 误按率 | 平均峰值力 (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **第三视角平滑版**（`bench_smooth_v1`） | 桌面右上方 | `90.6 ± 3.4%` | `87.8 ± 5.2%` | `9.4 ± 3.4%` | **`0.0%`** | `3.62 ± 0.66` |
| **第三视角优化版・平滑前**（`bench_opt_v2`） | 桌面右上方 | `93.9 ± 2.1%` | `87.8 ± 1.6%` | `6.1 ± 2.1%` | **`0.0%`** | `2.84 ± 0.14` |
| **腕部旧版・未重标定**（`wrist_rgbd_level_v2`）* | 腕部相机 | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0%` | `0.0%` | `0.00` |

> \*`wrist_rgbd_level_v2` 为真实手眼标定更新前旧模型（历史标定前成绩 `56.7%`）。

### 2. 端到端实时性基准（`N = 200`）
数据来源：[`results/paper_latency_bench.json`](results/paper_latency_bench.json)

| 链路 | 设备 | 均值 (ms) | P95 (ms) | 理论最高频率 |
| :--- | :---: | :---: | :---: | :---: |
| 单帧 RGB-D (`128×128×4`) 推理 | CUDA | `1.0536` | `1.3151` | — |
| 单帧 RGB-D (`128×128×4`) 推理 | CPU | `2.2741` | `2.7570` | — |
| `DLS-OSC` 单步求解 | CPU | `0.0797` | `0.1002` | — |
| **策略推理 + `DLS-OSC` 闭环** | **CUDA** | **`1.1333`** | — | **`882.4 Hz`** |
| **策略推理 + `DLS-OSC` 闭环** | **CPU** | **`2.3538`** | — | **`424.8 Hz`** |

### 3. 三代视觉学生 7 工况域外压力对比（每工况 30 回合，`seed = 2026`）
针对真机第三视角相机外参偏差与结构光深度劣化，新增宽范围抗干扰训练（代码参数 `--robust-dr`：位置/姿态/视场角扰动 + 深度 `σ=3 mm` / 系统偏置 `±4 mm` / `5%` 随机孔洞 + RGB 亮度/对比度 `±20%`）。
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

> **选型结论**：**桌面鲁棒版**（`robust_v2`）在 4 项最贴近真机的工况下全面领先（“小偏差+传感器劣化”达 **`93.3% / 90.0%`、`3.06 N`**），已设为 [`code/view_robot.py`](code/view_robot.py) 的默认视觉策略。

| 平滑正则化前后接触力与动作变化对比 | 标称平滑版三键按压效果 |
| :---: | :---: |
| ![平滑前后对比](assets/rl/paper_opt_vs_smooth_traces.png) | ![三键按压效果](assets/rl/best_visual_press_3btns.png) |

**桌面鲁棒版**（`robust_v2`）闭环测试轨迹帧序列（`CH1` / `Default` / `Auto`）：

![robust_v2 闭环轨迹帧](assets/rl/rollout_robust_v2.png)

---

## 六、真机闭环安全落地（Task 5）

实现独立隔离模块 [`code/deploy_closed_loop.py`](code/deploy_closed_loop.py)，打通 **“接近按压 → 沿 `-X` 直线安全回撤 → 只读远程 SCPI 核验”** 全流程：

- **两段式安全回撤 + 归位**：初版复用 `DLS-OSC` 回撤时因零空间姿态漂移产生 `4.6～5.9 mm` 侧偏并擦碰障碍（`10.6～17.7 N`）；改为**冻结手指 + 纯位置阻尼雅可比 `Jp`** 后，侧偏降至 **`1.48～1.54 mm`**，回撤安全率达 **`100.0%`（30/30）**。
- **严格只读远程 SCPI 核验**：查询白名单 + 拦截所有无 `?` 写指令及分号拼接命令（实测阻断 `*RST`、`C1:TRA ON`、`C1:TRA?;*RST`），支持仿真 Mock 与实机 TCP `5025` 查询。
- **路线 2 真机兜底接口**：预留 `ArucoExtrinsicCalibrator`（`ArUco` 10 秒外参自标定）与 `WristRGBCentroidRefiner`（腕部 D435i 纯 RGB 像素偏移 → 限幅毫米级 `[dY, dZ]` 微调）。

| 评测模型（中文说明 / 英文代号） | 按压安全率 | `-X` 回撤安全率 | SCPI 核验率 | 平均回撤距离 | 平均 YZ 漂移 | 回撤最大障碍力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **标称平滑版**（`bench_smooth_v1`, [`json`](results/task5_closed_loop_retract_eval.json)） | `90.0%` | **`100.0%`** | `90.0%` | `48.79 mm` | `1.48 mm` | **`1.73 N`** |
| **桌面鲁棒版**（`robust_v2`, [`json`](results/task5_closed_loop_retract_eval_robust_v2.json)） | `83.3%` | **`100.0%`** | `83.3%` | `48.92 mm` | `1.54 mm` | **`1.34 N`** |

---

## 七、仓库目录结构

```text
Project-Showcase/
├── README.md                                  # 项目全链路总结（本文件）
├── vlm_pipeline/                              # V1 版本：VLM 视觉定位、深度校验、手眼标定、SCPI 编译与闭环按压
│   ├── button_localization.py                 # VLM 0-1000 粗定位 + 局部放大精修
│   ├── button_depth.py / region_depth.py      # 冻结深度帧三维反投影校验
│   ├── region_geometry.py / rgbd_analysis.py  # 几何计算与 RGB-D 分析
│   ├── handeye_calibration.py                 # Eye-in-Hand AX=XB 手眼标定
│   ├── y1_visual_press.py / y1_motion_preview.py  # 3 段安全轨迹 IK + SCPI 核验与反思重试
│   ├── scpi_compiler.py                       # 参数绑定、单位换算与 SCPI 编译
│   └── prompts_templates.py / prompts_contracts.py # 文档 RAG/VLM 提示词与响应契约
├── assets/
│   ├── videos/                                # 三键按压 + -X 安全回撤演示 MP4 / GIF
│   ├── cad/                                   # 爆炸装配图、剖面图、工程图、3D 渲染
│   ├── vision/                                # 相机标定预览、腕部视角、示波器面板贴图
│   └── rl/                                    # 仿真环境、平滑对比图、按压效果图、rollout 帧
├── cad/                                       # 可直接 3D 打印的独立 STEP 模型与参数化脚本
│   ├── y1_base_flange.step
│   ├── o6_riser_mount.step
│   └── generate_adapter.py
├── code/                                      # 仿真、RL、视觉蒸馏、评测、部署与可视化核心代码
│   ├── y1_o6_model.py
│   ├── oscilloscope_env.py
│   ├── train_rl.py
│   ├── train_visual_student.py
│   ├── eval_paper_suite.py
│   ├── deploy_closed_loop.py
│   └── view_robot.py
├── results/                                   # 全部评测原始 JSON 数据
└── docs/
    ├── EXPERIMENT_LOG.md                      # 完整 16 节实验日志与审阅记录
    └── ADAPTER_README.md                      # 转接件 BOM 与紧固件核验表
```

### 快速说明
- 本仓库为 **成果展示与复现核心代码包**，不包含真实硬件控制凭证、数据库或大体积模型权重/SDK。
- 在具备完整本地环境与机器人/示波器模型资产时，可视化回放命令：
  ```bash
  python code/view_robot.py --visual-model
  ```
