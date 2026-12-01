# 方向 2 文献与机制依据：权重适配与阈值反馈耦合

核查日期：2026-11-27。只纠正本文件，审查 [合并后的单次开发回放协议](coupled_threshold.md)。区分**原文陈述、本地已保存证据、方法学推论和未核验数字**；未执行模型、GPU、训练或新回放，未读取额外炮或 2593 结果资产。

## 1. 对合并协议的投票

**YES：赞成这一项已暴露 EAST 360 的开发回放，不是现场保护批准或性能承诺。**

- **自主供样**：各臂只用自己的实发首报生成正常炮见证，其余填充规则、时刻、类别／炮权重和上限共同固定；不共享其它臂报警、池或后续状态。单臂／全套轨迹一致检查验证这个自主算法。独立池和不同反馈会改变训练数据，所以层位阶梯比较是**完整学习算法差异**，不是严格只换参数位置的纯架构消融。无需为未主张的后一个命题强制共享池。
- **五项接受约束**：决策裕量、启动 logit、每炮未限幅中位数、MAD 尺度、参照后实际报警线的 RMS 位移均 ≤`0.05 + 1e-5`，并重算候选历史前缀、端点与父保护点。可限制参照和风险头同时漂移而表面抵消的退化；RMS 不是逐点最大界，也不保证未来或多步累计位移。历史目标下降与参数／Adam状态一起回滚只是数值优化合约。
- **参照与启动**：录波首点为 `elapsed=0`，只用实测 `<100 ms` 前缀，前缀未到齐仍保留源阈值且首报锁存；偶数中位数和未限幅中心的 MAD 定义明确。这是观测参照，不是已认证健康平顶。上限与启动兜底不能自动排除前兆污染。
- **冻结源锚影子**：相同当前风险曲线下比较实际自锚与冻结源锚首报，能暴露自锚掩盖的报警；不是另一个线上保护器、物理根因鉴定或跨评分坐标安全保证。影子不回馈主臂。
- **270分叉**：在第270炮反馈与相应权重更新完成后、271炮信号读取前复制状态；末90炮分别冻结权重但继续阈值反馈、或权重与Δ双冻结。主流照常更新，分叉不供样，比较相同组成的末段。这是开发内继续学习诊断，不是独立留出或收敛证明。
- **实测验收**：仍按封存首报判 `FP≤35`、及时 `>135` 且 `(30,3000] ms` 及时 `>120`；对父 `135/31` 的 Pareto 改善另外判断。下述文献和代数均不能代替三项实测。

## 2. Ai 2025 与 Ai 2026：不同论文、不同阈值策略

### [A25] Ai, X. K., Zheng, W., Zhang, M. et al. (2025)

*Adaptive anomaly detection disruption prediction starting from first discharge on tokamak*. **Nuclear Fusion 65, 036011**，正式发表于 2025-02-11。2024 年的 arXiv 记录注明因提交时的授权问题撤回。阈值细节以期刊版 §4.1、图 5 为准。[出版方原文](https://doi.org/10.1088/1741-4326/ada9a9) · [预印本状态](https://arxiv.org/abs/2404.08241)

- **原文支持**：§2、式(2-2)与年龄权重支持在已结束炮上重训练，再预测下一炮；模型与训练集变化会改变同炮 RCE 分布。E-CAAD 可以只用正常样本启动，也使用已标注前兆样本提高其重建误差，完整方法不能统称纯无监督。
- **阈值策略**：§4.1／图5由上一炮正常时段 RCE 给参考线与相似区间；本炮**首个平顶切片**若越参考线先报警，若低于参考线但不在相似区间，才启用100 ms初始运行段（原文混用 IRP／IPR）估计均值和标准差。该段仍用旧参考线报警，之后再算新线。**不是每炮无条件以录波首100 ms重置阈值。**
- **边界**：RCE不是破裂概率／logit；均值／标准差不是本轮中位数／MAD。原文未给出本轮 `ref_cap` 或CQT系数；350炮是抽选后排序的回顾性部署模拟，最小预警20 ms，不能搬作本轮360炮严格>30 ms的成绩。

### [A26] Ai, X., Zhong, Y., Zheng, W. et al. (2026)

*From cold start to sustainable operation: a strategy for disruption prediction across the tokamak lifecycle*. **Nuclear Fusion 66, 086034**。DOI：[10.1088/1741-4326/ae7e03](https://doi.org/10.1088/1741-4326/ae7e03)；[本地原文](/home/dianrobot/Fuison-final/literature/Ai_2026_Nucl._Fusion_66_086034.pdf)。直接读打印页1–7，重点§4、式(2)、图4–6。

- **原文支持**：合成冷启动异常检测、随场景变化的适配、DBC运行／风险管理；§4仍联合重训练、近期加权／淘汰旧炮和动态阈值。图6注明重用2025文献的实验图，不能将两篇算作两个独立验证样本。
- **关键区别**：2026 §4／图5用本炮**首片RCE与上一炮均值的比例**缩放参考线；首片越线仍先报警。只有设备配置核实正常、后续相同配置炮已确认稳定，才将该次报警解释为场景变化并修订之后参考。**这一版本不是 A25 的100 ms IPR分支，不能混引。**
- **边界**：缺少相同配置、平顶资格和控制／干预记录时，不能从本轮FP或高开头logit宣布健康、配置改变或物理根因。论文不隔离“单一时序块＋CQT”的贡献，不提供本轮常数或误报保证。

## 3. Shen 与 Zheng：统计对齐与参数迁移分开

### [S24] Shen, C., Zheng, W., Guo, B. et al. (2024)

正式题名 *Cross-tokamak disruption prediction based on domain adaptation*，**Nuclear Fusion**，DOI：[10.1088/1741-4326/ad3e12](https://doi.org/10.1088/1741-4326/ad3e12)。**arXiv:2309.05361**的完整早期题名为 *Cross-tokamak Disruption Prediction based on Physics-Guided Feature Extraction and domain adaptation*，首次提交2023-09-11：[原预印本](https://arxiv.org/abs/2309.05361)。直接核对题录、预印本摘要和出版摘要：PGFE与有监督类别条件S-CORAL是不同步骤；少量目标标签不是无标签逐炮反馈。这不是下列2026 EFD论文的同一题名／版本。

### [S26] Shen, C., Zheng, W., Xue, F. et al. (2026)

*The role of data quality and alignment in cross-tokamak disruption prediction*. **Plasma Physics and Controlled Fusion 68, 085055**。DOI：[10.1088/1361-6587/ae9985](https://doi.org/10.1088/1361-6587/ae9985)；[本地原文](/home/dianrobot/Fuison-final/literature/Shen_2026_Plasma_Phys._Control._Fusion_68_085055.pdf)。直接读题录及打印页6–9（§3.2–3.5、表1–2）。PGFE-U先处理几何／语义，FLS处理标签边界，EFD提供归一化统计；实际EFD供体是 **10个已知破裂EAST炮**，零样本指EAST不进入分类器训练，不是零目标观测或无结局供体。分类器是DART，不是神经时序块微调。首次有效报警窗口为 **40–500 ms**，不能按百分比直接比较本轮。数值尺度相似不等于物理标定或前兆因果认证。

### [Z23] Zheng, W., Xue, F., Chen, Z. et al. (2023)

*Disruption prediction for future tokamaks using parameter-based transfer learning*. **Communications Physics 6, 181**。完整DOI：[10.1038/s42005-023-01296-9](https://doi.org/10.1038/s42005-023-01296-9)；[出版方全文](https://www.nature.com/articles/s42005-023-01296-9)；相关早期预印本 [arXiv:2208.09594](https://arxiv.org/abs/2208.09594) 题名 *Transferable Cross-Tokamak Disruption Prediction with Deep Hybrid Neural Network Feature Extractor*。

直接核对正文与表2：**10破裂＋10正常的20个目标标签炮**微调J-TEXT预训练FFE，对照1896炮从头训练。支持选择性参数迁移研究，不证明首炮单步在线更新收敛、哪一Transformer块最优或本轮必达标。最佳迁移FAR **40.56%**、大数据基线FAR **30.00%**，都不满足本轮严格<20%；摘要“similar”不是等效检验。报警还采用连续5点、30 ms下限与3 s过早处罚，与本轮单点首报不同。

## 4. 在线阈值反馈：原始定理与本轮代数的边界

### [G21／G24] Gibbs, I. & Candès, E. J.

*Adaptive Conformal Inference Under Distribution Shift*, **NeurIPS 2021**，[arXiv:2106.00170](https://arxiv.org/abs/2106.00170)。后续的另一篇论文是 *Conformal Inference for Online Prediction with Arbitrary Distribution Shifts*, **JMLR 25(162):1–36, 2024**，[官方页](https://jmlr.org/papers/v25/22-1218.html)，不是2021论文只改年份的同一题名。ACI用误覆盖反馈更新内部误差水平，2024另有自适应步长与局部遗憾控制。所控对象是各自预测集合的误覆盖，不能直接改名为本轮正常炮FPR，也不保证每块90炮低于15%或20%。

### [APID23] Angelopoulos, A. N., Candès, E. J. & Tibshirani, R. J. (2023)

*Conformal PID Control for Time Series Prediction*. **NeurIPS 2023**，[arXiv:2307.16895](https://arxiv.org/abs/2307.16895)；[正式会议原文](https://proceedings.neurips.cc/paper_files/paper/2023/file/47f2fad8c1111d07f83c91be7870f8db-Paper-Conference.pdf)。直接核对§2.1、式(7)、命题1及误差积分条件。允许任意因果评分器，但纯quantile tracker路径界要求 **有界分数序列、`err=1{s>q}`与未硬投影的更新**；常数界也涉及初始化／分数坐标。论文的积分饱和条件不等于本轮把Δ裁到固定盒子。

**本轮可直接核对的是更新恒等式，不需要共形假设。** 对已揭示正常炮子序列，记 `e_j=1{实际已封存首报}`、`α=0.15`、`η=0.45`，定义投影残差

$$r_j=
\Delta_{j+1}-[\Delta_j+\eta(e_j-\alpha)].$$

则对任意前缀正常炮数 $N_-$，包括启动首报与触边步骤，精确有

$$\mathrm{FP}_{N_-}=\alpha N_-+
\frac{\Delta_{N_-+1}-\Delta_1-\sum_{j=1}^{N_-}r_j}{\eta}.$$

该式只是本地更新规则的伸缩求和，**不是独立性能上界**。上界投影产生负`r_j`，可以继续累计FP；启动源阈值与参照后报警线上限还可使报警无法通过增大Δ消除。即使logit有界，这些分支也不满足纯tracker“阈值超过分数即必不错误”的反馈结构。正常身份在炮末才知道，可以因果地影响下一炮，但不是提前知道负类的共形选择器。

因此删除旧稿“Δ上移3 logit，所以总FP≈34≤35”的理论承诺。`0.15`与`0.45`只是登记的工程目标和步长，不是论文推导的最优值。无投影残差的已实现路径可用恒等式核对整数FP，但不能因此承诺未来全流、每90炮阶段、及时召回或耦合模型收敛。

### [H25] Humbert, P., Gazin, U., Heller, R. & Roquain, E. (2025)

*Online selective conformal inference: adaptive scores, convergence rates and optimality*. **arXiv:2508.10336**，首次提交2025-08-14；[v1原文](https://arxiv.org/html/2508.10336v1)，[版本题录](https://arxiv.org/abs/2508.10336)（另有2026-08-30 v3）。本次直接读v1摘要、§1、§1.1–1.3与贡献说明；不填造期刊DOI、不混用版本定理号。

OnlineSCI支持研究不断更新评分器的推断，但**选择后FCP／测试FDP的分母是被选中推断／报警的数量**，本轮FPR分母是全部未破裂炮。其选择依当前协变量与过去，不依尚未揭示的当前结局。路径控制属于该算法自己的反馈／边界设计，不能只引“adaptive scores”便赋给CQT。IER、最优性与速率还要求分布、评分器稳定／估计正则性和选择数量条件；固定步长、任意漂移、180负炮不能自动得到这些结论。

## 5. 本地证据：数值事实、元数据与物理原因分开

- **同父和Round 2归档**：[anchored_block_r2.md §5](anchored_block_r2.md#5-round-2-实测结果独立-cpu-计分与账本核验通过新进程重跑逐字节一致)、[anchored_block_r2.json](anchored_block_r2.json)记录父 `135/31`（近窗120）、`age_only H_B1=134/27`、`H_B2=134/31`；父 `ph15=124, ph10=114`，两块的对应事后排序为 `133/125`、`134/125`。另只读 `temporal_parent_check.json` 的 `all360.parent` 核对父及时135、晚报23、未报22、FP31、TN149和两个180分母。**本次未重跑成绩。** Round 2用父线上报警线，排序改善不等于自锚与反馈必能兑现。
- **阶段差异不是工况根因**：同报告父四段 `22/5,39/5,40/12,34/9`（及时／FP），正常分母 `60,33,40,47`，第三段12/40确为30%。[engine.py:354–370](/home/dianrobot/Fuison-final/code/zero_cold_start/engine.py:354)的 `REF_CONTAMINATED`、`ALIGNMENT_SHIFT`、`THRESHOLD_MISMATCH`是数值门／同炮反事实**策略标签**，不是物理诊断。[engine.py:440–462](/home/dianrobot/Fuison-final/code/zero_cold_start/engine.py:440)旧门控没有TN回落或显式目标FPR；不能只由末倍率偏高断言下一阶段必过冲。
- **录波／元数据时钟**：[迁移方案的失败第2项](迁移方案与停线条件.md#失败告诉了我们什么)已有“325炮起点不同、差值中位1.399 s”的检查记录，本次未读HDF5重算。它说明录波窗口与元数据放电起点不能等同，**不证明偏移造成各炮漏报、首100 ms已有前兆或元数据错误**。新协议参照零点取录波首点；破裂评分仍只认该破裂炮HDF5 `DownTime`。
- **旧 `130/35` 与未追溯数字**：原本文件曾报全局常数Δ `130/35`、正常峰值80%分位 `2.47→3.43→5.56→5.45`、若干末倍率和参照截断计数。**本次未定位对应可复算封存产物，不列为已核验硬事实。** `130/35`只标记为旧稿的**回顾性常数工作点诊断**，常数选定来历未独立核验；不是新协议“固定Δ、每炮当前模型重算参照”对照的在线成绩，不能据它断言动态阈值的因果收益。其余未追溯数字不作本轮论据。
- **时间诊断可借现有方法，不借成绩**：[技术方案70320与67900时序](../EAST360_TECHNICAL_PROPOSAL_20261114.md#3-第-5-步具体做了什么)分开实测到账、写入生效、首报；67900首报早于第5步生效，70320救回依赖单点越线。[forensics_sources.md §3–4](forensics_sources.md#3-可观察与当前不可观察)给出采样／提取／收包／写入时标、PCS目标与执行读回、磁探头和辐射视线的证据清单。这些属于另一条五阶段路线，**其数值／机制不能搬入当前64维头**。可借审计方法，不增加本轮输入或新实验；缺少独立事件链和配置记录时写“物理原因未知”。

## 6. 阅读与写入说明

外部请求仅含公开论文题名／链接，没有发送私有研究文稿、炮数据或路径。直接读取A25出版全文／预印本，A26和S26本地指定页，S24题录／摘要，Z23正文／表2，APID23相关定理，G21／G24题录摘要，H25 v1上述章节。未把未读定理细节或旧稿估算标为验证。环境无原生 `apply_patch`，以同名shell函数调用已有GNU `patch`，仅对本文件应用统一差异；没有创建其它研究文件、提交、推送或发布页面。
