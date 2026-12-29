# imuplace · IMUCoCo 任意位置 IMU 姿态感知与 3D 佩戴顾问

基于 UIST 2025 论文 **IMUCoCo: Enabling Flexible On-Body IMU Placement for Human Pose Estimation and Activity Recognition**（[arXiv:2508.01894](https://arxiv.org/abs/2508.01894) · [官方仓库](https://github.com/cmusmashlab/IMUCoCo)）实现的**佩戴位置分析引擎、实测评估套件与离线 3D 交互式佩戴顾问**。

> **合规声明**：本项目基于上游 `cmusmashlab/IMUCoCo`（**GPL-3.0**）开展学术复现与扩展开发，仓库同样采用 [GPL-3.0](LICENSE)。官方大模型权重、实采数据集与原始 SMPL 模型（`*.pkl`）均已通过 `.gitignore` 排除，详见文末「致谢与许可」。

---

## 一、相对原论文的扩展工作

原论文交付了模型权重与全身 `24 × 6890` 转移损失表（`loss_map`），但未提供面向佩戴选型与盲区诊断的工程工具。本项目完成了以下工作：

1. **论文实测复现与边缘基准（Phase 1）**：在 RTX 4090 上使用官方 `IMUCoCo + Poser(DTP)` 评测 **354 条真实测试序列**，完成 18 组官方配置复现、28 组传感器数量消融、静态指标与真实 GAE 相关性验证（`r = 0.9647`），以及 CPU / GPU 推理延迟与显存实测。
2. **佩戴分析引擎 `imuplace`（Phase 2）**：基于 `loss_map` 与 SMPL 静息网格顶点，实现 18 个候选点位精确组合搜索、关节盲区诊断、**D1 佩戴漂移容差（`2 cm / 5 cm`）**、**D2 边际收益曲线（`k = 1..6`）**与 **4 套场景预设**。
3. **3D 动作对比回放与离线单页顾问（Phase 3–4）**：导出真实动作 `P10`（深蹲、高尔夫挥杆）的 80 帧 3D 骨架对比轨迹与 MP4，并将交互式佩戴顾问构建为双击即开的离线单页 [imuplace/out/imuplace_advisor.html](imuplace/out/imuplace_advisor.html)。

---

## 二、快速体验（10 秒查看交互界面）

> **提示**：GitHub 网页端直接点击 `.html` 会显示源码。请先**克隆仓库或下载单个文件到本地**，再用 Chrome / Edge / Safari / Firefox 双击打开：
>
> **[imuplace/out/imuplace_advisor.html](imuplace/out/imuplace_advisor.html)**（1.80 MB，零后端、零外网依赖）

打开后建议按 3 个页签顺序体验：

- **Tab 1「佩戴实验室」**：自由开关 18 个体表候选点、切换主导手与 4 种场景预设，浏览器 `< 1 ms` 实时重算全身可信度与关节盲区，并驱动 Three.js 3D 人体着色。
- **Tab 2「预算与防偏」**：查看 `k = 1..6` 边际收益拐点（D2）与 `2 cm / 5 cm` 佩戴偏移容差（D1），支持一键套用推荐方案。
- **Tab 3「真实动作证据」**：播放 `Squats` 与 `Golf Swing` 的 4 路并排 / 聚焦叠影 3D 骨架对比（灰虚线为动捕真值），下方附 Phase 1 相关性散点图与算力基准。

仓库内同时提供离线对比视频：[深蹲对比 MP4](imuplace/out/phase3/imucoco_p10_torso_squats_comparison.mp4) · [高尔夫挥杆对比 MP4](imuplace/out/phase3/imucoco_p10_upper_golf_swing_comparison.mp4)

---

## 三、核心实验结果一览

| 结论维度 | 关键指标（右主导手 / 全集） | 数据来源 |
|---|---|---|
| 单传感最优点 | 上胸 `a2_torso` 转移损失 **`0.0870`**（实测 `31.02°`），显著优于手腕 `wrist` **`0.1493`**（`46.76°–49.51°`） | [ablation_real_gae.csv](imuplace/out/phase1/ablation_real_gae.csv) |
| 预算拐点（D2） | **`k = 3`** 最优 `pocket+a4_upper+a2_torso` 为 **`0.0688`**，较论文默认三点（`0.0797`）降低 **13.7%**；`k ≥ 4` 单颗收益 `< 5%` | [marginal_gain.json](imuplace/out/marginal_gain.json) |
| 静态–真实相关性 | 354 条真实序列、28 组消融上，`mean_loss` 与真实 `GAE` 的 Pearson **`r = 0.9647`** | [phase1_summary.json](imuplace/out/phase1/phase1_summary.json) |
| 漂移容差（D1, `5 cm`） | 最稳：`a2_torso`（`+0.44%`）、`a4_upper` / `pocket`（`+0.95%`）；最敏感：`a1_lower`（`+49.76%`）、`a3_upper`（`+31.25%`）、`wrist`（`+21.16%`） | [tolerance_2cm_5cm.json](imuplace/out/tolerance_2cm_5cm.json) |
| 边缘推理基准（`T = 60`） | 4 线程 CPU **`515–553 FPS`**；RTX 4090 **`1,493–1,496 FPS`**、峰值显存 **`10.5 MB`**，几乎不随 `k` 增长 | [edge_benchmark.csv](imuplace/out/phase1/edge_benchmark.csv) |

<p align="center">
  <img src="imuplace/out/marginal_gain.png" alt="D2 边际收益曲线" width="49%" />
  <img src="imuplace/out/loss_heatmap.png" alt="18 候选点 × 24 关节转移损失热力图" width="49%" />
</p>

更多分项表格、场景预设结果与动作回放误差见 **[docs/results.md](docs/results.md)**。

---

## 四、项目结构

```text
.
├── README.md                          # 本文件：项目总览与快速入口
├── LICENSE                            # GPL-3.0 协议与第三方资产声明
├── docs/
│   ├── architecture.md                # 离线预计算 vs 前端实时重算边界说明
│   ├── results.md                     # Phase 1–3 与 D1/D2/P5 完整实测结果
│   └── reproduction.md                # 分级复现（Level 1–3）、前端开发与 CLI 手册
└── imuplace/
    ├── pyproject.toml                 # Python 包与依赖配置
    ├── imuplace/                      # 核心分析与导出包（10 个模块）
    ├── scripts/                       # setup_vendor / run_phase1_eval / render_skeleton_replay
    ├── vendor_patch/path_config.py    # 上游 IMUCoCo 本地路径覆写补丁
    ├── tests/                         # 4 套单元测试（test_v1 / test_v2 / test_html / test_phase3_script）
    ├── web/                           # Vite 7 + React 19 + TS + Tailwind v4 + Three.js + GSAP 前端工程
    └── out/                           # 轻量化实验输出（离线 HTML、CSV/JSON、PNG、对比 MP4）
```

---

## 五、快速开始（Level 1 · 纯 CPU）

```bash
cd imuplace
pip install -e ".[analysis]"

# 拉取官方公开转移损失表（663 KB，无需 GPU / SMPL）并运行基础分析
python -m imuplace.cli download --tier v1
python -m imuplace.cli analyze --dominant right

# 运行单元测试（缺失的可选外部资产会自动跳过）
python tests/test_v1.py
python tests/test_v2.py
python tests/test_html.py
python tests/test_phase3_script.py
```

Level 2（含 SMPL 容差与重新烘焙 HTML）、Level 3（官方权重全量复现与 3D 动作导出）及前端本地开发指引请见 **[docs/reproduction.md](docs/reproduction.md)**。

---

## 六、文档导航

- [docs/architecture.md](docs/architecture.md) — **计算边界说明**：哪些由 GPU/Python 离线预计算，哪些在浏览器 `< 1 ms` 实时重算
- [docs/results.md](docs/results.md) — **完整实验结果**：官方 HPE 复现、消融、边缘基准、D1/D2/P5 与动作回放指标
- [docs/reproduction.md](docs/reproduction.md) — **复现与开发手册**：Level 1–3 步骤、前端开发/打包命令、CLI 参数速查
- [imuplace/web/DESIGN.md](imuplace/web/DESIGN.md) — 前端视觉与交互设计规范

---

## 七、致谢与许可

- **上游项目与论文**：[CMU SMASH Lab / IMUCoCo](https://github.com/cmusmashlab/IMUCoCo)（Haozhe Zhou, Riku Arakawa, Yuvraj Agarwal, Mayank Goel, UIST 2025），采用 **GNU GPL v3.0**。本仓库中 [imuplace/imuplace/vids.py](imuplace/imuplace/vids.py)（SMPL 顶点索引表，摘自 `utils/imu_config.py`）与 [imuplace/vendor_patch/path_config.py](imuplace/vendor_patch/path_config.py) 源自上游仓库，其余工程代码与文档同样以 [GPL-3.0](LICENSE) 发布。
- **SMPL 人体模型**：受 [MPI SMPL License](https://smpl.is.tue.mpg.de/) 约束（仅限非商业学术研究）。本仓库不包含 `SMPL_MALE.pkl` 等原始模型文件；离线演示成品 [imuplace_advisor.html](imuplace/out/imuplace_advisor.html) 仅内联静息网格（`v_template` 与三角面索引）用于本地课程展示，开发夹具 `dev-payload.json` 不包含 SMPL 网格。公开再分发前请确认符合 MPI 许可条款。
- **视觉参考**：[imuplace/web/DESIGN.md](imuplace/web/DESIGN.md) 参考了 `VoltAgent/awesome-design-md` 中的 Oura 设计语言规范。
