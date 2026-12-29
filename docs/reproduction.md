# 复现、前端开发与 CLI 手册

本文汇总从零复现全部实验（Level 1–3）、本地开发/重新烘焙前端页面，以及 `imuplace` 命令行参数的完整说明。

---

## 一、环境准备

在 `imuplace/` 目录下安装 Python 包（需要 Python >= 3.10）：

```bash
cd imuplace
pip install -e ".[analysis]"   # 基础分析与图表导出（numpy, pandas, matplotlib）
pip install -e ".[full]"       # 完整评测与全套自测（+ torch, scipy, tqdm, opencv-python-headless）
```

如需开发或重新打包 `imuplace/web/` 前端，需要 **Node.js >= 20**。

---

## 二、分级复现指引

### Level 1 · 零注册、纯 CPU 快速复现（约 1 分钟）

仅拉取官方公开的 `all_error_loss_map.pth`（**663 KB**），无需 GPU 或 SMPL 账号：

```bash
cd imuplace
python -m imuplace.cli download --tier v1   # 需要代理时追加 --proxy http://127.0.0.1:7890
python -m imuplace.cli analyze --dominant right

# 运行单元测试（缺失的可选外部资产会自动 skip）
python tests/test_v1.py
python tests/test_v2.py
python tests/test_html.py
python tests/test_phase3_script.py
```

### Level 2 · D1 容差分析与 3D 前端重新烘焙（纯 CPU，需 SMPL）

1. 前往 [SMPL 官网](https://smpl.is.tue.mpg.de/) 注册并下载 **SMPL for Python**。
2. 将 `SMPL_MALE.pkl` 放到 `imuplace/vendor/IMUCoCo/smpl/SMPL_MALE.pkl`（Python 3.10+ 环境需提前剥离其中的 `chumpy` 对象，保存为纯 NumPy 数组）。
3. 执行分析、编译前端并烘焙单文件 HTML：

```bash
cd imuplace
python -m imuplace.cli analyze-v2 --dominant both

cd web && npm ci && npm run build && cd ..
python -m imuplace.cli export-html
# 输出：imuplace/out/imuplace_advisor.html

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

# 2. 克隆官方 IMUCoCo（固定 commit d7dd17c7）、应用 path_config.py 补丁并解压数据集
python scripts/setup_vendor.py

# 3. 确认 SMPL_MALE.pkl 就绪后，生成 .pt 测试集
cd vendor/IMUCoCo
python data_generation.py
cd ../..

# 4. 运行 Phase 1 真实 GAE 消融与 CPU/GPU 边缘基准（输出至 out/phase1/）
python scripts/run_phase1_eval.py --mode all

# 5. 导出 Phase 3 对比视频与 3D 回放轨迹（输出至 out/phase3/）
python scripts/render_skeleton_replay.py \
  --clips Squats "Golf Swing" --max-frames 240 --stride 3 --device cuda \
  --export-3d-json out/phase3/replay_3d.json
```

---

## 三、前端界面本地开发与打包

前端工程位于 `imuplace/web/`（`Vite 7 + React 19 + TypeScript + Tailwind CSS v4 + Three.js + GSAP + vite-plugin-singlefile`）：

```bash
cd imuplace/web
npm ci              # 精确安装依赖
npm run dev         # 启动热重载开发服务器（默认 http://localhost:5173）
npm run typecheck   # TypeScript 类型检查
npm run build       # 构建单文件模板 -> dist/index.html
npm run preview     # 预览构建产物
```

- **开发模式数据**：`npm run dev` 下，[payload.ts](../imuplace/web/src/data/payload.ts) 会自动读取内置的 `src/data/dev-payload.json` 与合成 3D 回放轨迹（**不含 SMPL 网格**），方便无 Python 后端时直接调整界面与交互。
- **单文件烘焙提醒**：`npm run build` 生成的 `imuplace/web/dist/index.html` 只是带有 `__PAYLOAD__` 占位符的空壳模板，单独打开会提示尚未烘焙数据；必须在 Level 2 资产就绪后执行 `python -m imuplace.cli export-html` 生成最终可双击打开的 `imuplace/out/imuplace_advisor.html`。

---

## 四、CLI 命令速查

在 `imuplace/` 下调用 `python -m imuplace.cli <子命令>`（可编辑安装后也可直接用 `imuplace <子命令>`）：

| 子命令 | 作用 | 常用参数 |
|---|---|---|
| `check` | 检查 `artifacts/` 与 `SMPL_MALE.pkl` 就绪状态 | 无 |
| `download` | 下载并校验官方公开资产到 `imuplace/artifacts/` | `--tier {v1,hpe}` `--proxy URL` |
| `analyze` | v1 位置组合排名、关节覆盖与盲区分析 | `--dominant {right,left}` `--k 1 2 3` `--top 10` |
| `analyze-v2` | D1 位置容差（`2cm/5cm`）+ D2 边际收益 + P5 场景预设 | `--dominant {right,left,both}` `--k 1 2 3 4 5 6` `--top 5` |
| `export-html` | 将 `web/dist/index.html` 与真实数据烘焙为离线单文件 HTML | `--out PATH` `--phase1-summary PATH` |
