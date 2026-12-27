# Y1 六轴机械臂 ↔ LinkerHand O6 右手 转接法兰组件（Ø57 齐平优化版）

目录已精简整理为 `models/`、`docs/`、`scripts/` 三类（历史废稿已清理）。

```text
cad/y1_o6_adapter/
├─ README.md                        本说明与 BOM / 螺钉核验表
├─ models/                          直接用于 SolidWorks / 3D 打印 / 仿真的模型
│  ├─ y1_o6_adapter_assembly.step   完整装配体（件 A + 件 B + 16 件紧固件包络）
│  ├─ y1_base_flange.step / .stl    件 A（Y1 底座法兰，Ø57 齐平）
│  ├─ o6_riser_mount.step / .stl    件 B（O6 加高转接筒，顶部收锥 Ø37）
│  ├─ y1_link6_ref_mm.stl           Y1 第 6 轴毫米级参考网格
│  └─ o6_hand_base_ref_mm.stl       O6 右手底座毫米级参考网格
├─ docs/                            中文工程图与装配示意图
│  ├─ adapter_assembly_guide.png    ①→④ 爆炸装配与螺丝方向图（推荐先看）
│  ├─ link6_bolt_section.png        Y1 link6 实测剖面与螺栓接触图
│  ├─ adapter_blueprint.png         四视图中文尺寸工程图
│  └─ adapter_assembly_render.png   3D 装配渲染图
└─ scripts/                         参数化重建与出图脚本
   ├─ generate_adapter.py
   ├─ render_assembly_guide.py
   └─ render_link6_section.py
```

## 关键尺寸与最终复核结果

- **外径齐平**：`Ø57.0 mm`（与 Y1 `link6` 完全齐平）
- **总叠加高度**：**`46.0 mm`**（件 A `10.0 mm` + 件 B `36.0 mm`；O6 底面凸台 `2 mm` 嵌入避让窝，实际 `link6` 原点到 `rh_hand_base_link` 轴向偏置为 **`19.0 + 46.0 - 2.0 = 63.0 mm`**）
- **插头净腔深度**：**`37.0 mm`**（O6 底面到 `3 mm` 绝缘底面 `43.0 mm`）；`-X` 侧出线窗 **`22.0 × 21.5 mm`（R5）**，正下方无螺钉
- **自检结果**：`A/B` 布尔干涉 `0.0 mm³`，16 件紧固件包络干涉 **`0.0 mm³`**，总重约 **`55.8 g`（PLA）/ `121.5 g`（6061 铝）**

## 紧固件清单（BOM — 已二次复核螺纹深度）

| 位置 | 推荐规格（DIN 912 / 934） | 数量 | 实测啮合与余量 |
| :--- | :--- | :---: | :--- |
| 件 A → Y1 `link6` | **M4 × 10** 内六角圆柱头 | 4 | 吃满 `4 mm` 螺纹，尾端距后壁底 `2.5 mm`（**最长勿超 M4×12**） |
| 件 B → 件 A | **M3 × 16** + **M3 六角螺母** | 4 | 螺母内缩 `0.4 mm` 藏入件 A 底槽，**不刮 Y1 端面**；`±18°/±108°` 避开出线窗 |
| 件 B → O6 右手 | **M3 × 8**（带 `2 mm` 凸台）<br>**M3 × 10**（平底无凸台） | 4 | O6 底座数模 M3 螺孔壁分段在 `Z=0..5 mm`（总孔深可达 `16.9 mm`）；带凸台用 `M3×8` 稳妥吃入 `4 mm` |

> **3D 打印提醒**：PLA+/PETG，层高 `0.2 mm`，壁厚 `≥ 4` 圈，填充 `≥ 40%`。若要看包含此转接环的完整机械臂 + 灵巧手 3D 交互仿真，直接运行项目根目录下的 `rl_lab/view_robot.py`。
