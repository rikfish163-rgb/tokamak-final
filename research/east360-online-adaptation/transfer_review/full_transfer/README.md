# 全流实验与复核

- [WP1 / WP2 首版审核](WP12_REVIEW.md)
- [WP3 全流结果](wp3/WP3_REPORT.md)
- [WP3 运行产物清单](wp3/WP3_MANIFEST.json)
- [WP3 冻结输入](wp3/WP3_FROZEN.json)和 [Round 2 阈值实验冻结输入](round2/r2_threshold/FROZEN.json)

冻结清单保留实验时记录的绝对路径和原始字节。校验时，将路径中截至 `Fuison-final/code/` 的前缀替换为当前仓库根目录，将 `Fuison-final/data/` 对应到本地原始数据目录，再按清单校验 SHA-256。原始 HDF5 和模型权重需在本地准备。

WP3 随仓库提供 `S1` 至 `S4` 的封存、发布、评分和计时记录，以及总表、摘要和报告插图。运行产物清单还记录了实验机上的 `.log`、`__pycache__/` 和 `_verification/` 文件。两份 `_verification/` 表是汇总复核时生成的副本，其摘要见 `byte_verification.json`。

从本目录运行以下命令，可以用已封存账本重建总表和摘要。需要实验使用的 Python 环境。命令把结果写到临时目录，随后逐字节比较两份表。

```bash
out=$(mktemp -d)
python wp3/summarize_wp3.py --tables-only --output-dir "$out"
cmp wp3/wp3_master_table.tsv "$out/wp3_master_table.tsv"
cmp wp3/wp3_summary.json "$out/wp3_summary.json"
```
