# imuplace · IMUCoCo 任意位置 IMU 姿态感知与 3D 佩戴顾问

基于论文 **IMUCoCo: Enabling Flexible On-Body IMU Placement for Human Pose Estimation and Activity Recognition**（UIST 2025 · [arXiv:2508.01894](https://arxiv.org/abs/2508.01894) · [官方仓库](https://github.com/cmusmashlab/IMUCoCo)）实现的**佩戴位置分析引擎、实测评估套件与离线 3D 交互式佩戴顾问**。

本仓库仅包含项目本身的核心代码、测试、前端工程与轻量化实验输出；大模型权重、实采数据集、受许可约束的 SMPL 模型与构建缓存均已通过 `.gitignore` 剥离，可按下方指引直接体验或分级复现。

---

## 一、前端界面使用说明

### 1. 直接使用离线成品（零环境要求）

直接用任意现代浏览器（Chrome / Edge / Safari / Firefox）双击打开：

- [imuplace/out/imuplace_advisor.html](imuplace/out/imuplace_advisor.html)

该文件已将 SMPL 6,890 顶点 3D 人体网格、转移损失矩阵、D1/D2 分析表、Phase 1 实测数据与 Phase 3 的 80 帧 3D 动作回放全部内联，**不需要启动任何后端或本地服务器**。

### 2. 界面操作指南

- **顶部结论卡与「指标科普」**：顶部展示 4 项核心结论；点击右上角 **「指标科普」** 可打开术语抽屉（解释转移损失、可信度评分、17 评估关节 vs 7 忽略关节、D1 漂移与 GAE）。
- **Tab 1「佩戴实验室」**（交互式 3D 选位）：
  - **左侧控制栏**：切换 **「主导手」**（左/右手腕表所在侧）、**「智能服装场景」**（通用全天 / 跑步步态 / 上肢健身 / 上肢康复），或使用 **「快速切换」**（`标准 3 位` / `最优 k=1` / `最优 k=2` / `最优 k=3` / `全选 18 位` / `清空`）及 18 个 **「候选点位」** 开关。
  - **中间 3D 舞台**：鼠标左键拖拽 360° 旋转、滚轮缩放；点击右下角 **`正面` / `背面` / `侧面` / `复位`** 平滑切换视角；可直接点击人体体表传感节点开关或点击关节查看归属。
  - **右侧诊断面板**：实时显示 `0–100` **「全身可信度」**、**「最弱环节」**、**「点位诊断」** 与 **「当前盲区」** 列表。
- **Tab 2「预算与防偏」**（D2 边际收益 + D1 漂移容差）：
  - 上方展示 `k=1..6` 设备数量与平均转移损失拐点曲线，支持一键将最优搭配套用到 3D 实验室；
  - 下方支持切换 `2 cm / 5 cm` 佩戴偏移半径，对比 **抗漂移推荐区** 与 **高敏感警告区**。
- **Tab 3「真实动作证据」**（Phase 3 3D 回放 + Phase 1 实测）：
  - **3D 动作对比剧场**：可切换 `Squats`（深蹲）与 `Golf Swing`（高尔夫挥杆），支持播放/暂停、进度条拖拽、`0.5x / 1x / 1.5x` 倍速、**4 路并排 / 聚焦叠影** 模式切换及鼠标拖拽旋转视角（灰虚线为 OptiTrack 真值，彩色实线为各方案预测）。
  - 下方展示 Phase 1 `mean_loss` 与真实 `GAE` 相关性散点图（`r = 0.9647`）及 CPU / RTX 4090 边缘推理基准（可展开原始数据表）。

---

## 二、前端界面本地开发与重新打包

前端工程位于 `imuplace/web/`（技术栈：`Vite 7 + React 19 + TypeScript + Tailwind CSS v4 + Three.js + GSAP + vite-plugin-singlefile`），需要 **Node.js >= 20**。

### 1. 安装依赖

```bash
cd imuplace/web
npm ci          # 按 package-lock.json 精确安装（或 npm install）
```

### 2. 开发模式运行（热重载，无需 Python 后端）

```bash
cd imuplace/web
npm run dev
```

- 启动后访问终端输出的本地地址（通常为 `http://localhost:5173`）。
- 在 `dev` 模式下，[payload.ts](imuplace/web/src/data/payload.ts) 会自动加载内置的 `src/data/dev-payload.json` 与合成 3D 回放轨迹，方便修改界面、样式与 3D 交互并实时预览。

### 3. 类型检查、构建与单文件烘焙

> **注意**：直接执行 `npm run build` 生成的 `imuplace/web/dist/index.html` 是带有 `__PAYLOAD__` 占位符的空壳模板（单独打开会提示“这个 HTML 还没有烘焙实验数据”）。必须再用 Python `export-html` 命令把真实实验数据内联进去，才能生成最终可独立分发的 `imuplace/out/imuplace_advisor.html`。

```bash
# 1. 类型检查（可选）
cd imuplace/web
npm run typecheck

# 2. 编译单文件前端模板 -> dist/index.html
npm run build

# 3. （可选）本地预览构建产物
npm run preview

# 4. 使用 Python 将真实实验数据烘焙进最终单文件 HTML（需先准备 Level 2 所需资产）
cd ..
python -m imuplace.cli export-html
# 输出：imuplace/out/imuplace_advisor.html
```

---

## 三、Python 核心命令行使用说明

在 `imuplace/` 目录下安装环境后即可调用 `python -m imuplace.cli`（或安装后直接使用 `imuplace` 命令）：

```bash
cd imuplace
pip install -e ".[analysis]"   # 基础分析与图表导出（numpy, pandas, matplotlib）
pip install -e ".[full]"       # 完整功能与全套测试（+ torch, scipy, tqdm, opencv-python-headless）
```

| 子命令 | 作用 | 常用参数与说明 |
|---|---|---|
| `check` | 检查 `artifacts/` 与 `SMPL_MALE.pkl` 就绪状态 | `python -m imuplace.cli check` |
| `download` | 下载并校验官方公开资产到 `imuplace/artifacts/` | `--tier v1`（仅 `all_error_loss_map.pth`, 663 KB）或 `--tier hpe`（含权重与数据集, ~954 MB）；网络需代理时加 `--proxy http://127.0.0.1:7890` |
| `analyze` | v1 位置组合排名、关节覆盖与盲区分析 | `--dominant {right,left}` `--k 1 2 3` `--top 10`；输出 CSV 与 PNG 到 `out/` |
| `analyze-v2` | D1 位置容差（`2cm/5cm`）+ D2 边际收益 + 场景预设 | `--dominant {right,left,both}` `--k 1 2 3 4 5 6` `--top 5`；输出 `tolerance_2cm_5cm.*`、`marginal_gain.*`、`preset_recommendations.*` |
| `export-html` | 将 `web/dist/index.html` 与真实数据烘焙为离线单文件 HTML | `--out out/imuplace_advisor.html` `--phase1-summary out/phase1/phase1_summary.json` |

---

## 四、核心结论摘要

1. **单传感最优在躯干，不在手腕**：上胸 `a2_torso` 平均转移损失 `0.0870`（实测 GAE `31.02°`），裤袋 `pocket` 实测 `30.08°–30.48°`，显著优于手腕 `wrist` 的 `0.1493`（`46.76°–49.51°`）。
2. **`k = 3` 是性价比拐点**：`pocket + a4_upper + a2_torso` 平均转移损失 `0.0688`，较论文默认三点（`wrist + pocket + ear`, `0.0797`）降低 **13.7%**。
3. **静态指标与真实模型高度一致**：354 条真实序列上，静态 `mean_loss` 与真实 `GAE` 的 Pearson 相关系数达 **`r = 0.9647`**。
4. **位置漂移容差（D1）**：上胸 `a2_torso`（`+0.44%`）与裤袋 `pocket`（`+0.95%`）在 `5 cm` 偏移下最稳；大腿上段 `a1_lower`（`+49.76%`）与 `wrist`（`+21.16%`）最敏感。
5. **边缘推理延迟与设备数无关**：`k=1..8` 在 4 线程 CPU（`T=60`）耗时 `108.5–116.5 ms`（`515–553 FPS`），在 RTX 4090 上约 `40.1–40.2 ms`（`1493–1496 FPS`，显存 `10.5 MB`）。

---

## 五、分级完整复现指引（从零还原全部实验）

### Level 1 · 零注册、纯 CPU 快速复现（约 1 分钟）

仅拉取 **663 KB** `all_error_loss_map.pth`，无需 SMPL 账号与 GPU：

```bash
cd imuplace
python -m imuplace.cli download --tier v1
python -m imuplace.cli analyze --dominant right

# 运行单元测试（未放置 SMPL 时依赖 SMPL 的用例会自动跳过）
python tests/test_v1.py
python tests/test_v2.py
python tests/test_phase3_script.py
```

### Level 2 · 完整 D1 容差分析与 3D 前端重新烘焙（纯 CPU，需 SMPL）

前往 [SMPL 官网](https://smpl.is.tue.mpg.de/) 注册并下载 **SMPL for Python**，将 `SMPL_MALE.pkl` 放置到 `imuplace/vendor/IMUCoCo/smpl/SMPL_MALE.pkl`（Python 3.10+ 环境需预先去除文件内的 `chumpy` 对象，转换为纯 NumPy 数组）：

```bash
cd imuplace
python -m imuplace.cli analyze-v2 --dominant both

cd web && npm ci && npm run build && cd ..
python -m imuplace.cli export-html

# 运行全部 4 套单元测试（26/26）
python tests/test_v1.py
python tests/test_v2.py
python tests/test_html.py
python tests/test_phase3_script.py
```

### Level 3 · 官方模型 354 样本评测与 3D 动作回放重生成（建议 GPU）

```bash
cd imuplace

# 1. 下载公开预训练权重与 12 人实采数据集（约 954 MB）
python -m imuplace.cli download --tier hpe

# 2. 一键克隆官方 IMUCoCo 仓库（固定 commit d7dd17c7）、应用 path_config.py 并解压数据集
python scripts/setup_vendor.py

# 3. 确认 SMPL_MALE.pkl 就绪后，预处理生成 .pt 测试集
cd vendor/IMUCoCo
python data_generation.py
cd ../..

# 4. 运行 Phase 1 真实 GAE 消融与边缘延迟/显存基准（输出至 out/phase1/）
python scripts/run_phase1_eval.py --mode all

# 5. 导出 Phase 3 动作对比视频与前端 3D 回放轨迹（输出至 out/phase3/）
python scripts/render_skeleton_replay.py \
  --clips Squats "Golf Swing" --max-frames 240 --stride 3 --device cuda \
  --export-3d-json out/phase3/replay_3d.json
```

---

## 六、目录结构

```text
.
├── .gitignore
├── README.md
└── imuplace/
    ├── .gitignore
    ├── pyproject.toml                  # 包配置与核心/可选依赖
    ├── imuplace/                       # 核心 Python 包（10 个模块）
    ├── scripts/
    │   ├── setup_vendor.py             # 官方 IMUCoCo 仓库克隆、补丁与数据集解压脚本
    │   ├── run_phase1_eval.py          # Phase 1 真实 GAE 消融与 CPU/GPU 边缘基准
    │   └── render_skeleton_replay.py   # Phase 3 动作对比 MP4/GIF 与 3D JSON 导出
    ├── vendor_patch/
    │   └── path_config.py              # 适配本地相对路径的官方配置覆写文件
    ├── tests/                          # test_v1 / test_v2 / test_html / test_phase3_script
    ├── web/                            # Vite + React 19 + TS + Tailwind + Three.js + GSAP 前端工程
    └── out/                            # 轻量化已验真产物（单文件 HTML、Phase 1/3 数据与对比 MP4）
```

---

## 致谢与许可

- 上游论文与模型权重版权归 [CMU SMASH Lab / IMUCoCo](https://github.com/cmusmashlab/IMUCoCo) 作者所有；
- SMPL 模型受 [MPI SMPL License](https://smpl.is.tue.mpg.de/) 约束，本仓库不包含任何 SMPL 模型文件；
- 前端视觉系统参考 `Oura` 风格派生（详见 [imuplace/web/DESIGN.md](imuplace/web/DESIGN.md)）。
