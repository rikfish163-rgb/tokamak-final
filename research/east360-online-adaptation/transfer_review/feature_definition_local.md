# ne_nG 与 dx_a：本地定义取证

2026-11-27；仅本地源码、现有合同和名单内 HDF5 元属性。`code/` HEAD：`9ced9abd603597ee186599c0c0caa04d235c56f3`。本次不运行模型、不委托、不读取波形值或任何结局值，不改其他文件。

## 结论先行

**未恢复两装置任一路的上游精确提取公式。不能认定仅有标尺差，也不能认定确为不同物理量；`ne_nG` 的分母／偏置及 `dx_a` 的零位／极性都未认证。** 能恢复的是“同名 HDF5 数值列 → 下游掩码 → 数值归一化／适配”的消费链，不是诊断生成链。

- **停止物理先验配对**：不得把当前 `ne_nG` 自动写作认证的 Greenwald fraction，把 `dx_a` 写作 cm 或认证的 dr/a；不得认领跨装置同方向、同零位。特别停止依据 `dx_a` 正负判定向内／向外的迁移。
- **可另立一次纯数值代理的统计回放假设**：两路只能叫 `ne_nG_raw`、`dx_a_raw`，单位为“文件数值坐标，未认证”；是否有效由既定配对回放检验，而非定义取证预先批准。必须锁定父loader A的mask：`ne_nG=isfinite`，`dx_a=isfinite & abs(x)<=1000`，不能改用B的有限性规则；正尺度、不取绝对值、不自动翻转极性。M `multifeature_prior_design.md:20–22`要求核准通道合同、未通过保留父行为、不足两路停止或修订合同；**当前二路尚未核准，不能以原设计已过准入直接开跑**。纯数值代理回放须明确是修订后的统计假设，不是物理认证。
- **“保留符号”必须说清**：`y=g*x, g>0` 保留文件零点与原数值正负，但把两边零点对应作为未经证实的假设；`y=c_s+g*(x-c_t), g>0` 仅保留相对所选中心的顺序／偏离方向，**不保留原零点或原正负**。两种关系均未物理认证。现有收缩对齐属于后者并带裁剪，不能把它宣传为原符号保持映射。若要求严格原符号／原零点保持，必须采用无偏置正增益的另一个明确假设，不能偷换成现有中心／IQR初始化。

## 四行证据表

这里的“单位未知”针对当前 HDF5，不否认论文中候选定义应为无量纲。证据编号对应下节精确路径、行号及 SHA-256。

| 装置／字段 | 精确公式能否恢复 | 单位／零点／极性 | 下游 mask | 确定证据 | 缺失证据与独立判断 |
|---|---|---|---|---|---|
| J-TEXT `ne_nG`（列12，0起算） | **不能**；直接消费 `/data/ne_nG`，没有除以 nG 的本地生成步骤 | 文件单位未知；零是否零密度、分母和是否已有偏置未知；读取端未翻符号，不等于物理极性已认证 | `isfinite`；零值及有限负值仍有效；无本路哨兵规则；无效填0但 mask=False | A:12–14、35–68；B:35–38、61–95；H：1051500、1051501 | 缺原密度弦／弦长处理、Ip单位进入公式的位置、a的定义及提取版本；**仅尺度 vs 不同量不可识别** |
| EAST `ne_nG`（列12） | **不能**；没有原密度／a／nG分量可从 sibling datasets 重建 | 同上；不能根据名称和数量级改写为 `10^19 m^-3` 或 Greenwald比值；本次未读数值，亦未证明非负 | 同J-TEXT；EAST的MNM禁用不涉及本路 | A:35–68、122–129；B:61–95；H：54157、54160；D:41–43 | 缺EAST原密度及提取源码；与J-TEXT是否同分母、同量尚未证实；**仅尺度结论停止** |
| J-TEXT `dx_a`（列7） | **不能**；直接消费 `/data/dx_a`；未见R位置、R_ref、a生成式 | 文件单位未知；零是室中心、磁轴、控制目标还是其他参考未知；正向内／外未知；消费端未翻号 | A路径：`isfinite & abs(x)<=1000`，零及范围内负值有效；B路径仅`isfinite`，**两条路径mask不相同** | A:35–68；B:61–95；H：1051500、1051501；D:32–36 | 缺位置重建诊断、参考中心、a单位／是否时变和方向约定；**零点／符号不明** |
| EAST `dx_a`（列7） | **不能**；无本地几何转换式，不能从已有23列恢复缺失原件 | 同上；没有证据同J-TEXT零位或极性；不能标cm | 同J-TEXT；读取端阈值1000是数值规则，不是已认证物理安全边界 | A:35–68；B:61–95；H：54157、54160；D:32–36 | 缺EAST位置提取及跨campaign变更记录；**停止物理方向／同零位先验配对** |

## 提取链与来源边界

1. **真实可执行父消费链**：A `zero_cold_start/data.py:35–68` 读取原列，唯一单位转换是J-TEXT `ip *=1000`，不是这两路；C `backbone.py:29–34,45–56` 使用正源尺度，`z=asinh((x-center)/scale)`，缺测以center代入使数值输入为0，并另拼availability。模型的 `z=0` 是源统计中心，**不是物理零位**。
2. **另一reader不是上游生成器**：B `io23.py:61–95` 只读现成列、检查长度及采样属性、float32化、有限性mask和零填。其 `simple_data.py:15–29` 只转Ip并屏蔽EAST MNM；它不能认证这两路的单位。F `reproducibility/data_contract.py:16–21,71–83` 只验证schema存在，不验证公式／单位／极性。
3. **现有中心对齐不保持原符号**：I `engine.py:189–231` 的one_shot为 `y=c_s+clip(s_s/s_t)*(x-c_t)`；shrinkage路径为 `y=c_s+s_s*clip((x-c_t)/s_eff,-z_clip,z_clip)`，中心、正尺度随既定历史／前缀生成。它保留局部数值顺序但可平移零点、裁平变化，不等于物理标定。
4. **feature_affine也不是单位公式**：E文件首段直接称其为数值适配；`:59–66,78–104` 在asinh坐标做正增益 `exp(log(2)*tanh(g))` 与偏置 `2*tanh(b)`，再反变换。增益为正不意味着原值符号不变（非零bias足以改变）；`:93–104` 缺测/完全未见通道仍保留既定处理。引用中的`.simple23`不是本`references/`内已提供的文件；该参考片段不是当前父消费链的导入证书。
5. **旧“signed diagnostics”审计不覆盖本题**：G `paired_channel_data_contract.json:2–12` 的examined是Mirnov、n1、XUV与ip，**没有ne_nG或dx_a**；`:36–40,61–65` 的属性名和联合零模式不能外推到这两路，更不能认证其符号。目录中的protocol为实验配置，不是HDF5生成源码。
6. **论文只定义候选，不绑定本HDF5**：J `paper_131.txt:2651–2697` 表4-6及正文给出 `ne0/nG`、`dr/a,dz/a`；`:448–449` 提到 `nG[10^20 m^-3]=Ip[MA]/(pi*a[m]^2)`。要把当前列认证为该量，仍需原ne（是弦积分、弦平均还是芯部量）、半径、Ip单位和源码／版本。K `data/指标详细说明.md:39–44,59–68` 写cm和`10^19 m^-3`，与D已更正说明冲突；它没有提取脚本，**不采为物理证书**。
7. **本地检索范围与缺口**：搜索`code/`的`.py/.m/.ipynb`（排除结果目录）中HDF5写入、`create_dataset/h5write`、Greenwald、MDSplus及生成器文件名；命中写入主要为合成测试，不存在可恢复这两路原始生成过程的生产脚本。`data/`下未找到提取源码。文档中的旧`src/data/build_dataset.py`和外部`Feature_extraction.py`引用不是当前存在的生成源码。L `EXTERNAL_ASSETS.md`实际只有外部资产缺包说明，**没有**D宣称可跳转的完整23路认证表。本结论限定为已查本地范围，不声称装置方不存在原件。

## H：名单内 HDF5 元属性实查

名单来自A的`artifacts/manifests.json`：J-TEXT TRAIN中的1051500、1051501；EAST360中的54157、54160。没有调用reader、元数据全库缓存或标签函数；`h5py.File(...,'r')`只看keys、shape、dtype、attrs；`/meta`只枚举名字及空属性，**不读取任何dataset值**。

| 文件（相对工作区） | 两路shape／dtype | 两路全部attrs | root/data/meta attrs |
|---|---|---|---|
| `data/J-TEXT/unified_hdf5/1051500/1051500.hdf5` | `(449,) / float64` | `SampleRate=1000, StartTime=0.15` | 均空 |
| `data/J-TEXT/unified_hdf5/1051500/1051501.hdf5` | `(233,) / float64` | 同上 | 均空 |
| `data/EAST/unified_hdf5/54100/54157.hdf5` | `(3697,) / float64` | `SampleRate=1000, StartTime=3` | 均空 |
| `data/EAST/unified_hdf5/54100/54160.hdf5` | `(3697,) / float64` | 同上 | 均空 |

四文件`/data`只有RAW23列；没有额外原`ne`、`nG`、`a`、`R`、`R_ref`、`dx`。未见单位、极性、零位、提取版本、缺测哨兵属性。**这是四文件的证据，不是全库存认证**。时间起点不同也不证明前200点对应同一物理运行阶段。为了不读取整炮字节，不计算HDF5全文件哈希；下面记录实际元属性摘要哈希。

元属性摘要按以下JSON对象顺序（J1051500、J1051501、E54157、E54160），每行键为`device,shot,n,dtype,SampleRate,StartTime,channel_attribute_names,dx_same_shape_dtype_and_attrs,root_attrs_empty,data_attrs_empty,meta_attrs_empty`；四个empty/same字段均true，属性名`["SampleRate","StartTime"]`；`n`为JSON整数，`SampleRate`与`StartTime`按float序列化（`1000.0`、`0.15`或`3.0`），`dtype="float64"`；以 `json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':'))` 编码UTF-8。SHA-256：`ad2cbe41c9da1cd04d5a1a7f531d5fa33e87774e2397009cefe72699c787199e`。

## 证据文件 SHA-256

路径相对`code/`，K例外相对工作区。行号采用文件标准1起算。

| 证据 | 路径 | SHA-256 |
|---|---|---|
| A | `zero_cold_start/data.py` | `fca4f55951c0de2787718fccc268a48924e3222cba42ec0daef7d873aafa2445` |
| A名单 | `zero_cold_start/artifacts/manifests.json` | `6172e47994b4cb465a7ae8b03ab2632afd8889749aaa3c15e3596a42212b96c5` |
| B | `research/east360-online-adaptation/experiments/risk_aligned_online/io23.py` | `5a26ba79e9fbc7bd9480ef03fe914f83878d108b11257a9e88b3ea4f6f8020e8` |
| B后续 | `research/east360-online-adaptation/experiments/risk_aligned_online/simple_data.py` | `0d9b1e5f2caf5dc63cb227f79150ad0743d653d3b6f75546cc4df8277886f046` |
| C | `zero_cold_start/backbone.py` | `94b14727e1c179630b32e100ce5248229ce3ffdb81970094f2c3bc9824ea7674` |
| D | `research/east360-online-adaptation/references/east_hdf5_data_dictionary.md` | `7cf20139af2f87d58ebfb8b1ae39813a14c96114930f9fd2d1ca8bd4edc5ee69` |
| E | `research/east360-online-adaptation/references/feature_affine.py` | `a4491dac74dc4fec48bc73c0e0cf9ea099b019bcf62cb8a99410b3af953988ca` |
| F | `reproducibility/data_contract.py` | `34f6daadbe68478db1134fd1273829b3b789219af0936aaa2c8aae9b93982172` |
| G | `research/east360-online-adaptation/probe_outputs/commissioning_signed_diagnostics_east360_20261112_v1/paired_channel_data_contract.json` | `b4c498894a0f1fa21c9a7077853b560076cb5c1de143d8057235d2c968090a1e` |
| I | `zero_cold_start/engine.py` | `c0dd605e8ed9eef72cd48719c5f2660182d489899d1f69e105d6dd890326911f` |
| J | `research/east360-online-adaptation/references/paper_131.txt` | `959af25d16b6f6bf551abb685e02d5d3676be5aacee99ec45ac35923eecc216b` |
| K | `data/指标详细说明.md`（工作区） | `c4d5f54aef278be320463f04f2469f597ed007f42ae53e2765fe4630bf5d21bb` |
| L | `research/east360-online-adaptation/EXTERNAL_ASSETS.md` | `439000a863068a9e0af9649696ac5223d9526b81682085c12b4ab3aa265c9cb1` |
| M | `research/east360-online-adaptation/transfer_review/multifeature_prior_design.md` | `1a3755e453d677cbb806bad8a3e3a092ecd4a0d90ec4d4644c68dce48a294c72` |

**解锁物理配对所需原件**：两装置生成`unified_hdf5`的对应源码／commit与生效炮号；密度原信号、弦长处理、nG分母／a／Ip单位；位置原信号、参考零位、正方向、半径定义；各步单位、哨兵值／失败值及滤波到账时钟。仅补论文或统计中位数不能解除该缺口。

写入说明：本环境没有`apply_patch`可执行文件或专用工具；未伪装同名命令，使用原生Write仅创建本报告。这是写入方式的偏离，不是执行实验的授权。
