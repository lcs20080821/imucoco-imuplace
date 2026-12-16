# imuplace · IMUCoCo 任意位置 IMU 姿态感知与 3D 佩戴顾问

基于论文 **IMUCoCo: Enabling Flexible On-Body IMU Placement for Human Pose Estimation and Activity Recognition**（UIST 2025 · [arXiv:2508.01894](https://arxiv.org/abs/2508.01894) · [官方仓库](https://github.com/cmusmashlab/IMUCoCo)）实现的**佩戴位置分析引擎、实测评估套件与离线 3D 交互式佩戴顾问**。

本仓库仅包含项目本身的核心代码、测试、前端工程与轻量化实验输出；大模型权重、实采数据集、受许可约束的 SMPL 模型与构建缓存均已通过 `.gitignore` 剥离，可按下方分级指引按需还原。

---

## 快速体验（无需任何运行环境）

- **离线 3D 交互式佩戴顾问**：直接用浏览器打开 [imuplace/out/imuplace_advisor.html](imuplace/out/imuplace_advisor.html)（单文件，零网络请求）。
  - **佩戴实验室**：在 6,890 顶点 3D SMPL 人体与 24 关节骨架上交互点选 18 个传感位置，实时查看全身可信度评分、关节盲区与场景推荐。
  - **预算与防偏**：可视化 `k=1..6` 边际收益拐点（D2）与 `2 cm / 5 cm` 佩戴漂移容差（D1）。
  - **真实动作证据**：内置 `P10` 深蹲与高尔夫挥杆的 3D 四路骨架对比剧场、Phase 1 相关性散点图（`r = 0.9647`）及边缘端延迟/显存实测。
- **对比渲染视频**：[深蹲对比 MP4](imuplace/out/phase3/imucoco_p10_torso_squats_comparison.mp4) · [高尔夫挥杆对比 MP4](imuplace/out/phase3/imucoco_p10_upper_golf_swing_comparison.mp4)

---

## 核心功能与实测结论

1. **转移损失分析与组合搜索（`v1` / `advice.py`）**：
   - 基于官方 `24 × 6890` 转移损失矩阵，在 18 个体表候选点位上做 `argmin` 关节分配与精确组合搜索。
   - **单传感最优在躯干**：上胸 `a2_torso` 平均转移损失 `0.0870`（实测 GAE `31.02°`）、裤袋 `pocket` 实测 `30.08°–30.48°`，大幅优于手腕 `wrist` 的 `0.1493`（`46.76°–49.51°`）。
   - **`k = 3` 性价比拐点**：`pocket + a4_upper + a2_torso` 平均转移损失 `0.0688`，较论文默认三点（`wrist + pocket + ear`, `0.0797`）降低 **13.7%**。
2. **几何漂移容差与场景预设（`v2` / `tolerance.py` & `presets.py`）**：
   - 纯 `pickle + numpy` 读取 SMPL rest-pose 网格，量化 `2 cm / 5 cm` 半径内偏移的最坏/平均损失增幅：`a2_torso`（`+0.44%`）与 `pocket`（`+0.95%`）抗漂移最强，大腿上段 `a1_lower`（`+49.76%`）与 `wrist`（`+21.16%`）最敏感。
   - 支持 `all_day`、`running_gait`、`upper_fitness`、`upper_rehab` 四套关节权重预设。
3. **官方 HPE 复现与边缘性能基准（Phase 1 & Phase 3）**：
   - 在 354 条真实多位置测试序列上验证了静态 `mean_loss` 与真实全身角度误差 `GAE` 的 Pearson 相关性达 **`r = 0.9647`**。
   - 推理耗时与传感器数量 `k=1..8` 无关：4 线程 CPU（`T=60`）约 `108.5–116.5 ms`（`515–553 FPS`）；RTX 4090 上约 `40.1–40.2 ms`（`1493–1496 FPS`，显存 `10.5 MB`）。

---

## 目录结构

```text
.
├── .gitignore
├── README.md
└── imuplace/
    ├── .gitignore
    ├── pyproject.toml                  # 包配置与核心/可选依赖
    ├── imuplace/                       # 核心 Python 包
    │   ├── vids.py                     # 18 个体表候选位置顶点映射与 17 评估关节
    │   ├── lossmap.py                  # 转移损失载入、Matchmaker argmin 与打分
    │   ├── advice.py                   # 位置组合排名、逐关节覆盖、k=1..6 边际收益 (D2)
    │   ├── tolerance.py                # SMPL 2cm/5cm 几何位置容差 (D1)
    │   ├── presets.py                  # 四套场景化关节权重预设与加权排序
    │   ├── report.py                   # CSV / JSON / Matplotlib 图表导出
    │   ├── artifacts.py                # 官方公开资产拉取与字节校验
    │   ├── web_export.py               # 单文件离线 3D HTML 烘焙器
    │   └── cli.py                      # 命令行入口 (check/download/analyze/analyze-v2/export-html)
    ├── scripts/
    │   ├── setup_vendor.py             # 官方 IMUCoCo 仓库克隆、补丁与数据集解压脚本
    │   ├── run_phase1_eval.py          # Phase 1 真实 GAE 消融与 CPU/GPU 边缘基准
    │   └── render_skeleton_replay.py   # Phase 3 动作对比 MP4/GIF 与 3D JSON 导出
    ├── vendor_patch/
    │   └── path_config.py              # 适配本地相对路径的官方配置覆写文件
    ├── tests/                          # 单元测试 (test_v1 / test_v2 / test_html / test_phase3_script)
    ├── web/                            # Vite + React 19 + TS + Tailwind + Three.js + GSAP 前端工程
    └── out/                            # 轻量化已验真产物（单文件 HTML、Phase 1/3 数据与对比 MP4）
```

---

## 环境安装与分级复现

### 环境要求

- **Python**：`>= 3.10`
- **Node.js**：`>= 20`（仅重新编译 `imuplace/web/` 前端时需要）

```bash
cd imuplace
pip install -e ".[analysis]"   # 基础分析与出图 (numpy, pandas, matplotlib)
pip install -e ".[full]"       # 完整功能与全套测试 (+ torch, scipy, tqdm, opencv-python-headless)
```

### Level 1 · 零注册、纯 CPU 快速复现（约 1 分钟）

仅拉取 **663 KB** 官方 `all_error_loss_map.pth`，无需 SMPL 账号与 GPU：

```bash
cd imuplace

# 1. 下载 v1 所需 loss map（需要代理时加 --proxy http://127.0.0.1:7890）
python -m imuplace.cli download --tier v1

# 2. 运行位置排名、关节覆盖与盲区分析
python -m imuplace.cli analyze --dominant right

# 3. 运行单元测试
python tests/test_v1.py
python tests/test_v2.py
python tests/test_phase3_script.py
```

### Level 2 · 完整 D1 容差分析与 3D 前端重新烘焙（纯 CPU，需 SMPL）

由于 `SMPL_MALE.pkl` 受官方授权协议约束，需自行在 [SMPL 官网](https://smpl.is.tue.mpg.de/) 注册下载 **SMPL for Python**，并将 `SMPL_MALE.pkl` 放置到 `imuplace/vendor/IMUCoCo/smpl/SMPL_MALE.pkl`（Python 3.10+ 环境需将文件内的 `chumpy` 数组解包为纯 NumPy 数组）：

```bash
cd imuplace

# 1. 运行 D1 容差、D2 边际收益与场景预设分析
python -m imuplace.cli analyze-v2 --dominant both

# 2. 重新编译前端并烘焙为离线单文件 HTML
cd web
npm ci
npm run build
cd ..
python -m imuplace.cli export-html

# 3. 运行全部 4 套单元测试（26/26）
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

# 2. 一键初始化官方 IMUCoCo 仓库（固定 commit d7dd17c7）、应用 path_config.py 并解压数据集
python scripts/setup_vendor.py

# 3. 确认 SMPL_MALE.pkl 就绪后，预处理生成 .pt 测试集
cd vendor/IMUCoCo
python data_generation.py
cd ../..

# 4. 运行 Phase 1 真实 GAE 消融与边缘延迟/显存基准
python scripts/run_phase1_eval.py --mode all

# 5. 导出 Phase 3 动作对比视频与前端 3D 回放轨迹
python scripts/render_skeleton_replay.py \
  --clips Squats "Golf Swing" --max-frames 240 --stride 3 --device cuda \
  --export-3d-json out/phase3/replay_3d.json
```

---

## 致谢与许可

- 上游论文与模型权重版权归 [CMU SMASH Lab / IMUCoCo](https://github.com/cmusmashlab/IMUCoCo) 作者所有；
- SMPL 模型受 [MPI SMPL License](https://smpl.is.tue.mpg.de/) 约束，本仓库不包含任何 SMPL 模型文件；
- 前端视觉系统参考 `Oura` 风格派生（详见 [imuplace/web/DESIGN.md](imuplace/web/DESIGN.md)）。
