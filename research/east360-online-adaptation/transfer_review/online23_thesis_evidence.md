# 原23路在线适应的学位论文证据边界

目标是核清原论文能为 J-TEXT 到 EAST 的炮内及时微调、炮末结局监督和炮间纠错提供什么直接证据。核查日期为2026-11-28。本报告只读文献及研究约束，不运行模型、训练、GPU、HDF5或新实验。

原文是沈呈硕2024年博士论文《基于托卡马克物理特征的机器学习跨装置破裂预测研究》。身份见[原文第12–21行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:12)。以下行号按文件的换行符 `\n`、从1计数，与 `rg -n` 一致。页码均为正文印刷页，不是PDF文件页。主读第4–5章及§6.1、§6.3，补查目录和全文实时、微调、自适应关键词。

## 1. 三个问题的判定

| 问题 | 本论文实际提供的证据 | 不能据此宣称的结果 |
|---|---|---|
| 炮内及时微调 | §5.2按时刻分析固定模型的SHAP贡献；§2综述其他工作的自适应训练和分类头微调。 | 第4–5章没有边预测边用后到观测更新权重、炮内快回路、炮末重置或实时更新延迟实验。 |
| 炮末结局监督 | S-CORAL利用已标注正负样本分别对齐；FLS说明前兆时间标签质量影响训练。 | 没有先封存预测、炮末揭晓结局、再更新的在线协议。整炮结局不等于整炮每时刻的风险真值。 |
| 炮间纠错 | 少量已标注EAST炮可改善离线迁移；第2章另有AUG漏报后重训练的外部先例。 | 没有逐炮到达顺序、固定反馈预算、错误触发更新或更新仅影响下一炮的本论文实证。 |

核心实现是先做特征对齐，再训练DART，最后在目标域测试并做SHAP分析，见§4.2.1，p.61，[第2165–2170行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2165)。§4.3.1采用随机分集，并明确“一旦训练完成”再测试，pp.66–67，[第2331–2339行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2331)、[第2372–2380行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2372)。这是离线迁移实证，不是当前在线快慢回路。

## 2. EFD、FLS、S-CORAL与权重更新必须分开

### EFD是输入边际统计，不是实时权重微调

§4.5.1用逐特征均值和标准差做z-score。设计参数、模拟、数字孪生和合成诊断是未来估计途径，p.82，[第2834–2847行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2834)。实际EAST验证“使用了EAST的10炮破裂炮来计算均值和标准差，但并未将这些数据用于模型的训练”，p.83，[第2853–2857行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2853)。

因此“零炮迁移”指零EAST分类器训练炮，不是零EAST观测，也不是无结局筛选的早期到达前缀。零炮路径仅用J-TEXT训练验证，再将PGFE-U和EFD处理后的EAST输入既有模型，§4.5.2，p.83，[第2861–2867行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2861)。表4-9，p.84，给出基线0.974、少样本迁移0.947、零炮0.892，[第2895–2906行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2895)。§6.1，p.114，另写0.893，[第3674–3678行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3674)。本报告采用结果表0.892，保留原文不一致。

§5.3.3，pp.109–111，是对标准化参数做离线扰动后检查测试AUC。原文将单特征敏感性低归因于特征信息耦合，随后扫描所有特征共同改变，[第3560–3601行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3560)。第3578–3579行原句为“若想保证性能下降在90%以内”，并列均值变化率−100%至200%、标准差50%至500%。措辞及比例口径不宜据文字擅自修正。本报告不把这些区间当作当前稳健IQR映射的限步值、逐炮误报保证或及时率容差。它只支持研究粗略目标边际尺度是否足够，未验证因果在线估计、漂移更新或原23路父模型。

### FLS是离线前兆标签构造，不是当前风险的自监督真值

§4.4.2，pp.78–79，指出固定窗之前也可能已有前兆，所以旧训练不使用破裂炮的早段负例。团队用异常检测获得前兆起点，并明确新装置少量数据不足以训练异常检测模型，只能人工标注，[第2701–2716行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2701)。论文没有给出仅凭 `IsDisrupt`、`DownTime` 重现其目标FLS起点的算法。

FLS将J-TEXT“破裂标签”的前50 ms、EAST前200 ms设为灰区，§4.4.2，p.79，[第2739–2746行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2739)。这里承接前兆标签，不等于破裂时刻前200 ms。不能在本项目125 ms正窗中直接减掉200 ms，也不能把更早时刻全标成健康。该节报告J-TEXT的低误报区改善，不是原23路EAST炮内监督成绩。

### S-CORAL是带标签的类条件离线变换，再训练DART

§4.2.3，pp.64–65，先计算协方差、白化源特征并按目标重着色，然后训练变换后的源样本，[第2262–2268行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2262)。U-CORAL对齐总体协方差；S-CORAL分别对齐破裂和非破裂样本，pp.65–66，[第2303–2313行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2303)。“CORAL无需训练超参数”不等于分类器无需训练，也不等于冻结非线性父模型前加一层反向映射能复制结果。

表4-4，p.70，[第2460–2467行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2460)，同一110炮目标预算含10破裂，混合、U-CORAL、S-CORAL的AUC分别为0.764、0.797、0.890。目标标准化也使用110个已知炮，§4.3.1，p.68，[第2391–2393行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2391)。

表4-5，p.72，[第2515–2530行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2515)，S-CORAL成功76.7%、晚报5.6%、早报13.3%、漏报4.4%、误报25.56%。该文将大于3 s另列早报，小于30 ms列晚报，§4.3.3，p.71，[第2484–2499行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2484)。文中TPR90%包含成功与早报两项，不等于表4-5的成功列，也不是AUC0.89。当前及时指标只设大于30 ms下限，不能只搬76.7%而丢掉早报项；不同首次报警规则仍须统一重计。25.56%误报超过本项目20%主要求。阈值按性能选择，不是预先冻结在线阈值的证据。

少样本扫描使用1、3、5、8个已知破裂炮，并按10破裂炮版本相同比例配正常炮，§4.3.3，pp.73–74，[第2551–2565行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2551)。1破裂炮AUC0.726，5炮后改善放缓。这里不是五个任意无标签到达炮，也未证明学习收敛。PGFE-U与FLS联合后，表4-7和4-8，pp.80–81，仅10个EAST破裂训练炮得到AUC0.947，[第2760–2806行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2760)。这是多因素联合结果，不能单独归因为标签、通道校准或微调。

### 实时推理和漏报重训练在综述中有先例，当前回路仍没有实现证据

§2.2，p.17，确实综述AUG/JET自适应网络。原句是漏报后“根据已经积累的数据重新训练”，[第770–779行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:770)。其参考文献[50]是Cannas等2010年AUG自适应实时预测器，p.120，[第3928–3929行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3928)。这里只读到论文综述，不把外部实现细节或性能视作已独立核验。

§2.3，p.22，也综述J-TEXT到EAST冻结特征提取器、微调下游全连接分类器的工作[81]，[第920–923行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:920)。这支持目标标签微调的研究先例，不给出炮内更新、炮末揭晓或逐炮因果协议。综述中的实时系统证明运行时推理，不自动证明运行时权重更新。

§5.2使用测试集中ECRH/RMP典型炮结合最终破裂时间做SHAP解释，p.93，[第3169–3187行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3169)。§5.2.3的UFO例只提前8 ms，被判漏报；实时贡献度帮助避免破裂仍写作“若可以”且“需要更进一步的深入研究”，p.102，[第3362–3387行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3362)。§6.3实时解释反馈及生成预训练模型再微调也属展望，p.116，[第3747–3760行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3747)。原文没有证明信号预测误差变小必然提高及时破裂判别，也没有把迟报回写成先前及时报。

## 3. 原23路与来源边界

表4-6，p.77，[第2651–2687行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2651)，包含原阵列加工后的MNM、SXR均值、XUV比值和无量纲代理。§4.4.1的SVD依赖时间乘探针通道矩阵及整个极向截面的布置，p.76，[第2624–2633行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2624)；XUV比值和SXR均值依赖0.7a弦心距分区，p.77，[第2645–2649行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2645)。仅有已提取23路不能重建原阵列、视线几何或缺失MNM。可借逐路单位和 `ne/nG`、`qa_proxy`、位移归一化的核查原则，pp.77–78，[第2677–2697行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:2677)，但不能再叠加一次已完成的归一化。

§5.3.1，pp.104–105，报告PGFE加归一化对齐非破裂14/25路、破裂9/25路，S-CORAL将破裂增到17/25路，[第3424–3448行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3424)。不是所有路都能对齐。§5.3.2，p.109，`dr`及三种阵列偏度在三个迁移模型中都与EAST基准不一致，作者联系J-TEXT向低场侧、EAST向高场侧的差异，[第3535–3546行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:3535)。这提示只学健康尺度不能保证修好破裂边界，不能直接推出应翻转原23路某一符号；通道对应及更新效果仍待本地验证。

来源必须分账。

- [multifeature_prior_sources.md第7–12行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/transfer_review/multifeature_prior_sources.md:7)核查的是Shen等2026年PPCF、DOI `10.1088/1361-6587/ae9985`。它与本篇2024学位论文不是同一版本。本报告的表号、预算及敏感性文字只引本学位论文；不倒灌2026年敏感性阈值或有效报警区间。
- 本论文FLS引用的Ai等[122]是2024年半监督异常检测前兆起点研究，p.125，[第4124–4126行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/references/paper_131.txt:4124)。它不是Ai等2026年参考线更新论文。指定的 `multifeature_prior_sources.md` 没有Ai2026条目；本次未独立核读Ai2026原文，不替它提供原文背书，也不把上一炮正常参考线、本炮首平顶切片校正归到本学位论文。

## 4. 最窄行动建议与一个可否证点

建议只保留一个待验证命题：已揭晓结局能否为既有23路风险头提供有用的炮间限幅纠错。不是重做PGFE-U/FLS/S-CORAL，也不据本论文授权增加炮内权重微调。若主线程已完成这一命题的同合同对照，先使用现有结果，不重复实验。本报告没有执行该对照。

按[AGENTS.md第5–10行](/home/dianrobot/Fuison-final/code/research/east360-online-adaptation/AGENTS.md:5)固定原360成员、到达顺序、前20炮和反馈预算。两臂保留同一父模型、炮内过程、输入、阈值和报警器。只比较是否加入预先固定范围与步长上限的炮间风险头监督纠错，不同时改尺度或报警线。每个端点只读已到样本；后到实测只能监督更早预测。炮末清掉临时炮内状态，先封存再读取 `meta/IsDisrupt` 和破裂炮 `meta/DownTime`，新版本只能预测后续炮。

监督仅来自预算允许的已结束炮。破裂正例使用既定破裂前125 ms窗，明确称弱监督，不称FLS认证起点；不要将破裂炮更早时刻强标健康。未破裂炮可供负例，但HDF5结局不证明因果健康或干预有效。各类及各炮均衡，不因长炮点多加权，不删除错例，不追改当前或过去首报。缺少人工前兆标签不阻断此弱监督检验，也不要求外部诊断。

唯一可否证点是这类标签驱动纠错是否增加真实及时首报。用同炮封存结果统计“新增及时减丢失及时”及新增、消除误报；及时严格大于30 ms。若净及时增益不大于0，或全流 FPR 达到或超过20%（180个正常炮最多允许35次误报），则否定该具体候选并停线。另列严格15%、10%既定档位以及 `(30,3000] ms` 近窗及时数，完整报告晚报、未报和逐炮翻转，不事后重新选线。这里否定的是具体候选，不是全部目标标签迁移；原360已暴露，只能构成开发证据，不能称独立新炮或现场验证。

**现有结果已覆盖只改头的基本命题。** [方向2的已封存对照](coupled_threshold_results.md#360-炮预先登记的方法)在保留父输入与反事实倍率规则时，冻结父为135及时／31误报，只改既有风险头为131／33。同父数值线、另一套历史见证池的两种 [Round 2](anchored_block_r2.md#5-round-2-实测结果独立-cpu-计分与账本核验通过新进程重跑逐字节一致) 策略也只得到132／34、134／31。不能将这些负结果改写为“所有炮间纠错无效”，也无需重复实现本节建议的基本对照。用户需要的炮内即时微调仍应在不依赖新原始数据的前提下独立验证。

