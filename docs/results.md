# 实验结果汇总

本文汇总仓库内已保存的实测数据与静态分析结果，所有数字均可直接追溯至 `imuplace/out/` 下的对应 CSV/JSON 文件。

---

## 一、Phase 1：官方 HPE 复现、消融与相关性验证

测试集为 IMUCoCo 12 人实采数据预处理得到的 **354 条序列**（`Upper`: 114，`Lower`: 120，`Torso`: 120），评估设备为 RTX 4090（PyTorch `2.7.1+cu128`），汇总文件见 [phase1_summary.json](../imuplace/out/phase1/phase1_summary.json)。

### 1. 官方 18 组 HPE 配置复现平均 GAE

来源：[hpe_official_results.csv](../imuplace/out/phase1/hpe_official_results.csv)

| Focus | 平均 GAE (°) | 基准配置 `wrist+pocket+ear` GAE (°) |
|---|---:|---:|
| Upper | 26.55 | 26.28 |
| Lower | 27.50 | 26.36 |
| Torso | 28.29 | 27.18 |

### 2. 静态转移损失与真实误差相关性（28 组消融）

来源：[ablation_real_gae.csv](../imuplace/out/phase1/ablation_real_gae.csv)、[phase1_summary.json](../imuplace/out/phase1/phase1_summary.json)

| 范围 | 组数 `n` | Pearson(`mean_loss`, GAE) | Spearman(`mean_loss`, GAE) | Pearson(`mean_loss`, MPJPE) |
|---|---:|---:|---:|---:|
| **All** | 28 | **0.9647** | 0.7721 | 0.9434 |
| Upper | 9 | 0.9864 | 0.8452 | 0.9534 |
| Lower | 11 | 0.9801 | 0.7260 | 0.9522 |
| Torso | 8 | 0.9775 | 0.8095 | 0.9609 |

### 3. 典型消融对照（单传感 vs 默认三点 vs 密集）

| Focus | `k` | 配置 | `mean_loss` | 实测 GAE (°) | MPJPE (m) |
|---|---:|---|---:|---:|---:|
| Upper | 1 | `wrist` | 0.1492 | 46.76 | 0.1183 |
| Upper | 1 | `pocket` | 0.0994 | 30.08 | 0.1018 |
| Upper | 3 | `wrist+pocket+ear` | 0.0797 | 26.28 | 0.0898 |
| Upper | 3 | `pocket+ear+a4_upper` (`imuplace`) | 0.0793 | 25.83 | 0.0903 |
| Upper | 6 | `wrist+pocket+ear+a1..a3_upper` | 0.0746 | 25.87 | 0.0888 |
| Torso | 1 | `wrist` | 0.1491 | 49.51 | 0.1225 |
| Torso | 1 | `a2_torso` | 0.0870 | 31.02 | 0.0943 |
| Torso | 2 | `pocket+a2_torso` | 0.0764 | 30.45 | 0.0931 |
| Torso | 3 | `wrist+pocket+a2_torso` (`imuplace`) | 0.0691 | 28.00 | 0.0930 |
| Torso | 3 | `wrist+pocket+ear` | 0.0796 | 27.18 | 0.0928 |

### 4. 边缘推理性能基准

来源：[edge_benchmark.csv](../imuplace/out/phase1/edge_benchmark.csv)

| 设备 | 序列长度 `T` | `k` 范围 | 单序列延迟 (ms) | 有效 FPS | 峰值显存 (MB) |
|---|---:|---:|---:|---:|---:|
| CPU（4 线程） | 60 | 1–8 | 108.5 – 116.5 | 515 – 553 | — |
| CPU（4 线程） | 300 | 1–8 | 407.1 – 407.8 | 736 – 737 | — |
| RTX 4090 | 60 | 1–8 | 40.1 – 40.2 | 1,493 – 1,496 | 10.5 |
| RTX 4090 | 300 | 1–8 | 127.8 – 128.9 | 2,328 – 2,348 | 21.1 |

> 延迟与显存基本不随设备数量 `k` 增长，印证了固定 24 关节输出空间在边缘部署上的可扩展性。

---

## 二、Phase 2：D1 容差、D2 边际收益与 P5 场景预设

### 1. D2 边际收益（右主导手，`k = 1..6`）

来源：[marginal_gain.json](../imuplace/out/marginal_gain.json)（论文默认 3 点 `wrist+pocket+ear` 的 `mean_loss = 0.0797`）

| `k` | 最优组合 | `mean_loss` | 相对 `k-1` 降幅 | 相对默认 3 点 |
|---:|---|---:|---:|---:|
| 1 | `a2_torso` | 0.0870 | — | +9.1%（更差） |
| 2 | `pocket+a2_torso` | 0.0764 | 12.2% | **-4.2%** |
| **3** | **`pocket+a4_upper+a2_torso`** | **0.0688** | **10.0%** | **-13.7%** |
| 4 | `pocket+a4_upper+a4_lower+a2_torso` | 0.0655 | 4.7% | -17.8% |
| 5 | `pocket+wrist+a2_upper+a4_lower+a2_torso` | 0.0625 | 4.7% | -21.6% |
| 6 | `ear+pocket+wrist+a2_upper+a4_lower+a2_torso` | 0.0602 | 3.6% | -24.5% |

> 从 `k = 1` 到 `k = 3` 累计下降 `20.9%`；从 `k = 4` 起每新增一颗传感器的收益均低于 `5%`。

### 2. D1 位置漂移容差（右主导手，代表性点位）

来源：[tolerance_2cm_5cm.json](../imuplace/out/tolerance_2cm_5cm.json)

| 分类 | 候选点 | `2 cm` 最大增幅 | `5 cm` 平均增幅 | `5 cm` 最大增幅 | 最受影响关节（`5 cm`） |
|---|---|---:|---:|---:|---|
| 最稳 | `a2_torso` | +0.33% | +0.18% | **+0.44%** | `j5` |
| 最稳 | `a4_upper` | +0.11% | +0.17% | **+0.95%** | `j8` |
| 最稳 | `pocket` | +0.00% | +0.19% | **+0.95%** | `j1` |
| 最敏感 | `wrist` | +2.15% | +4.27% | **+21.16%** | `j19` |
| 最敏感 | `a4_torso` | +0.00% | +4.91% | **+26.24%** | `j3` |
| 最敏感 | `a3_upper` | +7.19% | +4.83% | **+31.25%** | `j17` |
| 最敏感 | `a1_lower` | +0.00% | +9.13% | **+49.76%** | `j7` |

### 3. P5 场景预设推荐（右主导手，`k = 3` 最优）

来源：[preset_recommendations.json](../imuplace/out/preset_recommendations.json)

| 预设 | 最优 3 点组合 | 加权损失 | 未加权 `mean_loss` |
|---|---|---:|---:|
| `all_day` | `pocket+a4_upper+a2_torso` | 0.0688 | 0.0688 |
| `running_gait` | `pocket+a4_lower+a2_torso` | 0.0722 | 0.0732 |
| `upper_fitness` | `pocket+a4_upper+a2_torso` | 0.0668 | 0.0688 |
| `upper_rehab` | `pocket+a4_upper+a1_torso` | 0.0713 | 0.0689 |

### 4. 可视化图表

- [marginal_gain.png](../imuplace/out/marginal_gain.png) — `k = 1..6` 边际收益曲线
- [loss_heatmap.png](../imuplace/out/loss_heatmap.png) — 18 个候选点 × 24 个关节转移损失热力图
- [joint_losses.png](../imuplace/out/joint_losses.png) — 逐关节误差对比柱状图

---

## 三、Phase 3：真实动作 3D 回放窗口指标

每段取高运动能量窗口 240 帧（60 Hz），按步长 3 采样为 80 帧导出。来源：[replay_metrics.json](../imuplace/out/phase3/replay_metrics.json)

| 动作（被试 / Focus / 帧窗） | 1-IMU `wrist` | 3-IMU 默认 `wrist+pocket+ear` | 3-IMU `imuplace` | 8-IMU 密集 | 离线视频 |
|---|---:|---:|---:|---:|---|
| Squats (`P10` / torso / `[898, 1138]`) | 38.30° | 31.57° | **28.91°**（`wrist+pocket+a2_torso`） | 25.38° | [MP4](../imuplace/out/phase3/imucoco_p10_torso_squats_comparison.mp4) |
| Golf Swing (`P10` / upper / `[308, 548]`) | 49.19° | 36.91° | **36.10°**（`pocket+ear+a4_upper`） | 36.92° | [MP4](../imuplace/out/phase3/imucoco_p10_upper_golf_swing_comparison.mp4) |
