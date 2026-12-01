# 全流实验与复核

- [WP1 基线与 WP2 首版历史审核](WP12_REVIEW.md)
- [WP2 修正后开发集结果](wp2_dev_results.json)
- [Track 1 输入对齐](tracks/track1_alignment/REPORT.md)和 [Track 3 在线决策](tracks/track3_online_decision/REPORT.md)
- [Round 2 阈值回放](round2/r2_threshold/REPORT.md)
- [WP3 全流结果](wp3/WP3_REPORT.md)
- [WP3 运行产物清单](wp3/WP3_MANIFEST.json)
- [WP3 冻结输入](wp3/WP3_FROZEN.json)和 [Round 2 阈值实验冻结输入](round2/r2_threshold/FROZEN.json)

## 协议修正

及时窗使用十进制时标计算并严格排除恰好 30 ms 的首报。J-TEXT 双头按逐炮训练窗分样，窗长取 `max(25 ms, AdvancedTime)`，缺失时为 25 ms。早头使用窗内提前超过 30 ms 的样本，晚头使用窗内提前大于 0 且不超过 30 ms 的样本。窗外较早样本为背景。EAST 训练窗为 125 ms。

WP2 修正后，J-TEXT 训练与验证采样网格分别有 29 与 17 炮提供早头正样本，晚头分别为 188 与 80 炮。融合 B 在 dev421 的固定源阈值下为 109/115 及时、199/306 误报（65.03%）。按及时窗峰值事后排序，在 8% 误报预算下为 69/115 及时，原七路 B 为 55/115。固定工作点的误报仍超预算。

Round 2 的“双源”和“学习与换版”目录保留淘汰路线的历史报告。原运行源码、封存和检查点已随路线清理移除，这两份报告仍对应修正前的权重。重跑本轮可执行链使用了原有队列，已经用于开发或评估的炮不能视为新取得的独立验证集。

## 封存复核

新冻结清单的路径以包含 `code/`、`data/` 和 `shot_list/` 的工作区为根。按清单核对 SHA-256。原始 HDF5、J-TEXT `AdvancedTime` 清单和模型权重需在本地准备。

WP3 随仓库提供 `S1` 至 `S4` 的封存、发布、评分和计时记录，以及总表、摘要和报告插图。两份汇总表的重建摘要见 `wp3/byte_verification.json`。

从本目录运行以下命令，可以用已封存账本重建总表和摘要。需要实验使用的 Python 环境。命令把结果写到临时目录，随后逐字节比较两份表。

```bash
out=$(mktemp -d)
python wp3/summarize_wp3.py --tables-only --output-dir "$out"
cmp wp3/wp3_master_table.tsv "$out/wp3_master_table.tsv"
cmp wp3/wp3_summary.json "$out/wp3_summary.json"
```
