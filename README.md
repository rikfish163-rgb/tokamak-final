# PhysTT-WM v11：J-TEXT 到 EAST 托卡马克破裂预警的因果迁移与双时间尺度在线适配

**简体中文（默认）** · [English](README_EN.md)

[![CI](https://github.com/rikfish163-rgb/tokamak-final/actions/workflows/ci.yml/badge.svg)](https://github.com/rikfish163-rgb/tokamak-final/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transfer](https://img.shields.io/badge/Transfer-J--TEXT%20%E2%86%92%20EAST-009E73?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-0072B2?style=flat-square)

本仓库仅保留当前主线 `PhysTT-WM v11`（预设 `v11_fix3_tail_rank`，简称 `v11_v5`）的核心代码、测试套件与经审计的实验结果。系统以冻结的 J-TEXT 物理因果 Transformer 为源域底座，在 EAST 严格按炮序推进的放电数据流上融合炮内世界模型测试时自适应（WM-TTT）、炮间慢速 TriView 重拟合与因果 T6 PID 动态阈值控制。

## 核心文档导航

- [架构设计与模块分层](docs/ARCHITECTURE_V11.md)
- [`phys_sota` 命令行运行与测试指南](phys_sota/README.md)
- [v11 实验总报告（消融、Phase A2、Phase B 与统计审计）](phys_sota/results_transformer_v11_sota/INTERNAL_SOTA_REPORT_V11.md)
- [Pure-EAST 15 块从零重训与 `AdvancedTime` 标注报告](phys_sota/results_transformer_v11_sota/EAST_BLOCK_RETRAIN_REPORT.md)
- [v11 审计产物索引](phys_sota/results_transformer_v11_sota/README.md)
- [HDF5 数据合同](DATA_CONTRACT.md)

## 核心实验结果（EAST `S2_ext2593`，2,593 炮）

主线评测在 EAST `S2_ext2593`（1,018 炮破裂、1,575 炮安全）上执行严格因果回放，提前超过 30 ms 触发告警记为及时检测（使用 `Decimal` 精确判定）。以下 12 组实验均在同一 7 文件代码快照 `1507beed1e...` 下完成，并经 Codex 两轮独立红队复算（指标误差 `<= 3.33e-16`，31,116 条封存回执与 24 份账本哈希全部通过）。

### 1. `v11_v5` 3 种子组件消融（`seeds = 137, 2025, 777`）

| 窗口 | 分支 | OpTPR (`>30 ms`) | NearTPR | FPR | Timely F1 | MaxEraFPR | Raw pAUC10 | Margin pAUC10 | Rank AUROC | Rank pAUC10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full `[0, 2593)` | `M0_frozen` | `67.39±0.00%` | `57.27%` | `16.38%` | `0.6993` | `22.03%` | `0.43851` | `0.43777` | `0.8259` | `0.43717±0.00000` |
| Full `[0, 2593)` | `M1_intra_only` | `71.12±0.00%` | `60.71%` | `16.25%` | `0.7247` | `27.12%` | `0.45815` | `0.45007` | `0.8433` | `0.44516±0.00000` |
| Full `[0, 2593)` | `M2_inter_only` | `90.21±0.30%` | `63.23%` | `17.84%` | `0.8283` | `21.98%` | `0.71128` | `0.71503` | `0.9344` | `0.72746±0.00344` |
| Full `[0, 2593)` | `M3_full_dual` | **`90.34±0.46%`** | **`63.39%`** | `17.65%` | **`0.8301`** | `21.90%` | **`0.71467`** | **`0.72094`** | **`0.9381`** | **`0.73124±0.00032`** |
| `Cold-50` `[0, 50)` | `M2 / M3` | `44.44 / 66.67%` | — | `9.76 / 9.76%` | — | — | `0.33062 / 0.31075` | `0.32069 / 0.23577` | `0.7814 / 0.8853` | `0.30262 / 0.23577` |
| `Cold-100` `[0, 100)` | `M2 / M3` | `70.83 / 80.21%` | — | `11.27 / 12.25%` | — | — | `0.42188 / 0.34743` | `0.54228 / 0.48070` | `0.8667 / 0.8994` | `0.56955 / 0.53278` |
| `Post-100` `[100, 2593)` | `M2 / M3` | `90.84 / 90.67%` | — | `18.14 / 17.89%` | — | — | `0.72083 / 0.72470` | `0.72536 / 0.73134` | `0.9380 / 0.9398` | `0.73490 / 0.73824` |

### 2. 两两全流统计对照（`n_boot = 2000`）

| 对照 | `Δ OpTPR`（逐种子精确 McNemar `p`） | `Δ FPR` | `Δ Rank AUROC` | `Δ Raw pAUC10` | `Δ Rank pAUC10`（3 种子 `blk100` 包络） |
|---|---|---:|---|---|---|
| `M1 - M0`（单炮内） | **`+3.73pp`**（`1.37e-08`，3/3） | `-0.13pp` | **`+0.01739`**（3/3 CI > 0） | **`+0.01964`**（3/3 CI > 0） | `+0.00799`（`[-0.01185, +0.02462]`） |
| `M2 - M0`（单炮间） | **`+22.82pp`**（max `3.09e-54`，3/3） | `+1.46pp` | **`+0.10851`**（3/3 CI > 0） | **`+0.27277`**（3/3 CI > 0） | **`+0.29029`**（`[+0.24541, +0.33239]`） |
| `M3 - M2`（炮间叠加炮内） | `+0.13pp`（`0.0931, 0.2295, 0.6476`） | `-0.19pp` | `+0.00371`（shot 2/3 CI > 0） | `+0.00339`（3/3 跨 0） | `+0.00378`（`[-0.00923, +0.01677]`） |
| `M3 - M0`（完整双适应） | **`+22.95pp`**（max `2.98e-55`，3/3） | `+1.27pp` | **`+0.11222`**（3/3 CI > 0） | **`+0.27616`**（3/3 CI > 0） | **`+0.29407`**（`[+0.25066, +0.33467]`） |

### 3. 结论边界与同期研究结论

- **炮内与炮间贡献边界。** 独立启用炮内（`M1 - M0`）和炮间（`M2 - M0`）均显著提升操作灵敏度，炮间占主导（其中约 `16.86pp` 来自 `>3000 ms` 早期触发，`+5.96pp` 来自 `30–3000 ms` 近破裂触发）。在炮间之上叠加快速炮内包（`M3 - M2`）在 `Cold-50` 稳定多挽回 2/9 个及时报警，并将全流 `Rank pAUC10` 跨种子标准差收紧 10.8 倍（`0.00344` 至 `0.00032`），但全流 9 个单种子 `pAUC10` 置信区间均跨零，极低误报点 `TPR@1% FPR` 略低于 `M2`，且该对比评估耦合快速包而非单独梯度更新。
- **Phase A2 晋级门（`KEEP_V11_V5`）。** `v11_v6_e3_hybrid` 在 `S2_ext2593` 上 3/3 种子占优，但在独立 `balanced360` 开发集 `seed 777` 上跌破预设 `-0.015` 下限（`-0.02068`），按严格 fail-closed 规则维持 `v11_v5` 为唯一主线。
- **Phase B 两阶段 `#86873` 切换与跨阶段校准（探索性）。** 该研究锚定在修复 OOF 前的旧快照，回顾性选定分界点 `#86873`（index 1900）；在线自动切换器在 6 组运行中 0/6 次触发，跨阶段因果重标定（`C1`）在 `E3_hybrid` 上 3/3 种子点估计略正但区间跨零。

## 架构与因果协议

每炮严格执行五步串行协议，预测阶段严禁读取未揭示结局或 `adv_time_ms`。

```text
lock 阈值 (T6 PID)
  -> score_shot (冻结 J-TEXT 骨干 + 慢速 TriView + 可选炮内 WM-TTT)
  -> seal 预测回执并 fsync 落盘 (.jsonl.gz)
  -> reveal 读取 HDF5 权威真值 (/meta/IsDisrupt, /meta/DownTime)
  -> update 更新已揭示记忆并按周期执行慢速重拟合与 OOF 阈值重标定
```

详细模块职责、双快照哈希与工程边界见 [docs/ARCHITECTURE_V11.md](docs/ARCHITECTURE_V11.md)。

## 仓库目录结构

```text
.github/workflows/ci.yml               # GitHub Actions CI（ruff、仓库合同与 v11 CPU 单测）
Makefile                               # 统一开发命令（lint / test-contract / test-v11 / test-all / verify-v11）
pyproject.toml                         # Python 3.11 依赖、pytest 与 ruff 配置
DATA_CONTRACT.md                       # J-TEXT / EAST 原始 HDF5 字段与切分合同
docs/ARCHITECTURE_V11.md               # PhysTT-WM v11 架构、因果协议与模块分层
adaptive_transfer/                     # 共享数据加载（data_io.py）与精确 Decimal 评估（protocol_eval.py）
phys_sota/                             # PhysTT-WM v11 主线模型、Phase A2/B 引擎与核心单测
  README.md                            # 命令行复现指南
  phys_transformer_wm_v11.py           # v11 主线配置、模型、引擎与 CLI 入口
  results_transformer_v11_sota/        # Codex 终审后的主线报告、摘要 JSON 与压缩账本
config/                                # 固定 EAST 切分清单（只读合同）
configs/                               # 预注册模板（只读合同）
splits/                                # 固定 J-TEXT train/val/test 炮号清单
shot_list/                             # 装置炮号元数据
tests/test_v11_repo_contract.py        # 仓库合同、死链、大文件与主线汇总测试
```

## 环境安装与数据准备

本仓库使用 Python 3.11 与 `uv` 管理依赖。原始 HDF5 托卡马克放电数据不随 Git 分发，运行完整回放时通过 `FUSION_DATA_ROOT` 指向本地数据根目录。

```bash
# 1. CPU 审计与单元测试环境（与 GitHub Actions CI 一致）
uv sync --frozen --only-group ci --no-install-project
uv pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python ruff

# 2. GPU 训练与完整流回放环境（Linux + NVIDIA CUDA）
uv sync --frozen --extra dev

# 3. 绑定外部原始 HDF5 数据目录
export FUSION_DATA_ROOT=/absolute/path/to/data
```

数据目录约定如下。

```text
$FUSION_DATA_ROOT/
├── J-TEXT/unified_hdf5/<shot//100*100>/<shot>.hdf5
└── EAST/unified_hdf5/<shot//100*100>/<shot>.hdf5
```

## 快速校验与复现命令

```bash
# 运行 lint、仓库合同测试与全部 v11 单元测试
make test-all

# 快速核验 12 组主线汇总指标与 <100 MB 文件合同
make verify-v11

# 在 EAST S2_ext2593 上复现 v11_v5 主线（M3_full_dual，seed 137）
.venv/bin/python -m phys_sota.phys_transformer_wm_v11 \
  --preset v11_fix3_tail_rank \
  --mode M3_full_wm_dual \
  --cohort s2 \
  --seed 137 \
  --device cuda \
  --no-use-cache-only \
  --deterministic \
  --out-dir phys_sota/results_transformer_v11_sota/custom_m3_seed137
```

更多 Phase A2 晋级门、Pure-EAST 分块重训、Phase B 两阶段切换与跨阶段校准命令见 [phys_sota/README.md](phys_sota/README.md)。

## 引用与许可证

引用信息见 [CITATION.cff](CITATION.cff)，代码采用 [MIT 许可证](LICENSE)。
