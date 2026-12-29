# 系统架构与计算边界：离线预计算 vs 实时重算

一句话概括：**底层神经网络评测与静态全局分析已一次性离线跑完并固化保存；网页交互时，浏览器只根据当前选中的传感器组合做极轻量的查表取最小值（`< 1 ms`）与 WebGL 渲染，不会在浏览器端重跑神经网络。**

关联代码：[web_export.py](../imuplace/imuplace/web_export.py) · [metrics.ts](../imuplace/web/src/lib/metrics.ts) · [imuplace_advisor.html](../imuplace/out/imuplace_advisor.html)

---

## 一、离线预计算产物（已固化在仓库中）

所有页面所需数据由 [web_export.py](../imuplace/imuplace/web_export.py) 统一整理、压缩并内联到 `imuplace_advisor.html` 的 `<script id="payload">` 标签中，分为两类：

### 1. GPU 神经网络实测结果（最重、最耗时）

- **Phase 1 实测基准**（[phase1_summary.json](../imuplace/out/phase1/phase1_summary.json)）：使用官方 `IMUCoCo + Poser(DTP)` 在 **354 条真实测试序列**上跑出的 18 组官方复现结果、28 组传感器数量消融数据，以及 CPU / RTX 4090 延迟与显存基准。
- **Phase 3 动作推理轨迹**（[replay_3d.json](../imuplace/out/phase3/replay_3d.json)，约 473 KB）：对 `P10` 的深蹲（`Squats`）和高尔夫挥杆（`Golf Swing`）两段真实 IMU 数据推理出的 **4 种方案 × 80 帧 × 24 关节的 3D 坐标**与误差指标。

### 2. Python 静态矩阵与几何分析结果

- **单点转移损失小表（`transfers`）**：从官方 `24 × 6890` 损失表 `all_error_loss_map.pth` 中提取左右主导手各 18 个候选点位对应的列（每侧仅 `24 × 18 = 432` 个浮点数）。
- **D1 容差表**（[tolerance_2cm_5cm.json](../imuplace/out/tolerance_2cm_5cm.json)）：18 个候选点在 SMPL 网格上偏移 `2 cm / 5 cm` 后的平均/最大损失增幅与最受影响关节。
- **D2 边际收益与 P5 场景预设**（[marginal_gain.json](../imuplace/out/marginal_gain.json) / [preset_recommendations.json](../imuplace/out/preset_recommendations.json)）：`k = 1..6` 全组合精确最优排名与 4 套场景加权排名。
- **静态 3D 人体网格（`smpl_mesh`）**：仅烘焙在离线演示成品 `imuplace_advisor.html` 中，用于 3D 舞台渲染（开发夹具 `dev-payload.json` 不含该网格）。

---

## 二、每次交互时实时重算的内容

### 1. 网页端交互（`< 1 ms`）

打开 `imuplace_advisor.html` 后，在 **Tab 1「佩戴实验室」** 中每次开关传感器、切换左右主导手或场景预设，浏览器内的 [metrics.ts](../imuplace/web/src/lib/metrics.ts) 都会现场重算：

1. 遍历 24 个关节，在**当前勾选的传感器集合**中取最小转移损失（`min`）并记录归属传感节点（`argmin`）；
2. 对 17 个评估关节求均值并线性映射为 **`0–100` 全身可信度评分**；
3. 按 `0.06 / 0.12` 阈值实时划分 **绿（强支撑）/ 黄（弱覆盖）/ 红（盲区）**，更新最弱关节与盲区列表；
4. 触发 Three.js 重绘 3D 骨架配色与传感器连线。

> **注**：Tab 2 的曲线/容差表与 Tab 3 的 3D 动作回放**不重算模型**，仅响应筛选、倍速、播放与视角控制。

### 2. Python 命令行重算（约 `0.1–0.5 s`，纯 CPU）

修改候选点、阈值或场景权重后，运行 `python -m imuplace.cli analyze` 或 `analyze-v2`，Python 会在 `24 × 6890` 损失表和 `6890 × 3` 顶点坐标上重新执行矩阵取最小值、欧氏邻域筛选与向量化组合枚举，同样无需启动神经网络。

---

## 三、为什么交互计算如此轻量？

1. **降维为静态查表**：IMUCoCo 的 `Matchmaker` 按关节选用最小损失传感器。判断任意一种佩戴搭配的好坏，在数学上等价于在 `24 × 18` 小表中挑出若干列、按行取 `min` 并求均值——仅需几百次浮点比较。
2. **前端不做全组合枚举**：18 个点位共有 $2^{18}-1 = 262,143$ 种组合，但最优排名已由 Python 离线枚举完成（NumPy 向量化跑完 `k = 1..6` 约 `0.13 s`），前端每次只算用户当前勾选的 1 种组合。
3. **推理与渲染解耦**：3D 动作回放已预先完成模型推理与正运动学解算，浏览器仅按帧索引读取坐标并调用 WebGL 绘制线段。

---

## 四、何时才需要后台 GPU 实时推理？

- **当前离线架构**适合基于已知测试集与静态模型的事前选位、预算规划、容差分析与对比演示。
- **仅在接入未知动态输入时**——例如手机/ESP32 实时上传新录波，或允许用户在人体表面任意连续位置拖拽并现场推理全身姿态——才需要部署带 GPU 的 Python 后端实时运行 `imucoco_best.pth` 与 `poser_dtp_best.pth`。
