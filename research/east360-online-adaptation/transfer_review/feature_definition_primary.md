# 原 HDF5 密度／水平位移定义：出版原文与上游源码证据

核查：2026-11-27。**能认证论文的物理意图，不能认证当前两机 HDF5 的实际计算式、密度倍率或位移方向；不据成绩翻符号。**仅追 Shen／Ai 的直接上游。未训练、评估、推理、委托，未读取原 HDF5 `/meta`、第201点以后或 `qa`。另一席的本地链不作为本报告的公式证据。

## 1. 两路出版原文

页码为正文打印页、IOP封面不计；区分出版版／预印本。

| 原文／直接上游 | 直接看到的证据 | 认证边界 |
|---|---|---|
| Shen 2026, PPCF 68 085055，DOI [10.1088/1361-6587/ae9985](https://doi.org/10.1088/1361-6587/ae9985)；[本地出版PDF](/home/dianrobot/Fuison-final/literature/Shen_2026_Plasma_Phys._Control._Fusion_68_085055.pdf)，§3.1 pp.4–5、§3.2 p.6、表1 p.7 | J-TEXT `R=1.05 m,a=0.25 m`，EAST `R=1.85 m,a=0.45 m`；FIR垂直、POINT水平视线。PGFE-U只留中央弦，计算 line-averaged density 和 `ne0/nG`。表1称 `dr/a,dz/a` 为径向／垂直位移、`qa_proxy` 为边缘安全因子代理。 | 认证中央弦密度分数和归一化位移的**意图**。不是 `ne_nG`／`dx_a` 导出代码；没有弦长、原密度单位、倍率、abs/clip、`dr`零点和正向。名义`a`不证明实际用了固定`a`。数据声明因法律限制不公开、可应合理请求提供；未看到生成代码链接。 |
| Shen 2023, NF 63 046024，DOI [10.1088/1741-4326/acbe0f](https://doi.org/10.1088/1741-4326/acbe0f)；S26引用[37]；实读[作者预印本2208.13197](https://arxiv.org/pdf/2208.13197)，§2.1／表1 pp.3–4、§2.2 | 旧PGFE密度是中央FIR `ne0`、数组统计和`sum_ne`；位置是`dr,dz`，非`dr/a`。对中央量出现“core line integral density”和“line average density”并列表述。 | 不能把旧版直接当本地归一化列；没有本地两列的换算式。出版PDF抓取失败，本行引用预印本，不冒充出版全文。 |
| Shen 2024, NF 64 066036，DOI [10.1088/1741-4326/ad3e12](https://doi.org/10.1088/1741-4326/ad3e12)；S26引用[24]；实读[作者预印本2309.05361](https://arxiv.org/pdf/2309.05361)，§2.1／表1 | 两机表仍是`ne0`、`dr,dz`和`Bt/IP`；作者说明同物理量可能需要不同装置提取算法。 | `Bt/IP`不能自动等同后来的`qa_proxy`，`ne0`不能自动等同本地`ne_nG`；未找到本地两列生成式。 |
| Ai 2026, NF 66 086034，DOI [10.1088/1741-4326/ae7e03](https://doi.org/10.1088/1741-4326/ae7e03)；[本地出版PDF](/home/dianrobot/Fuison-final/literature/Ai_2026_Nucl._Fusion_66_086034.pdf)，§3／图2 pp.4–5、引用[41][56] | E-CAAD多模态示意包括`Ip,Bt,Mirnov Array`；图3密度轴标`ne × 10^19 [m^-2]`，属于线积分单位；没有`ne_nG`／`dx_a`生成式。 | 冷启动／适应阈值文章不是本地两列的单位认证；诊断图也不是映射证明。 |
| Ai 2025, NF 65 036011，DOI [10.1088/1741-4326/ada9a9](https://doi.org/10.1088/1741-4326/ada9a9)；A26引用[41]；实读[出版PDF文本](https://iopscience.iop.org/article/10.1088/1741-4326/ada9a9/pdf)，§2–3 | 诊断与切片沿用其引用[34] Ai2024 *Cross-tokamak deployment study of plasma disruption predictors based on convolutional autoencoder*, PPCF66 085015（A26引用[56]）。 | 取得的文本未认证本地两列表达式／生成脚本；不能由阈值算法反推输入单位。Ai2024只核实引用，未取得全文，不冒充已读。 |

## 2. 真正上游源码追踪

GitHub检索限定特征名／作者团队，不克隆或执行外来代码；无搜索命中不是全网不存在的证明。

1. 团队发布 [jtext-103/itu_dode_demo](https://github.com/jtext-103/itu_dode_demo/tree/dbcfd91e8eed47a0695899cbdef369d9542bc664)，固定提交`dbcfd91e8eed47a0695899cbdef369d9542bc664`：
   - [`data/readme.md:30–40`](https://github.com/jtext-103/itu_dode_demo/blob/dbcfd91e8eed47a0695899cbdef369d9542bc664/data/readme.md#L30-L40)区分中央弦`polaris_den_v09`线积分与`ne0`线平均密度；`dx`只称水平位移，无单位／方向。
   - [`data/readme.md:51–54`](https://github.com/jtext-103/itu_dode_demo/blob/dbcfd91e8eed47a0695899cbdef369d9542bc664/data/readme.md#L51-L54)称`qa_proxy`为边缘安全因子，`ne_nG`为Greenwald分数。**标签文档不是表达式。**
   - [`freq_main_processing.py:29–38`](https://github.com/jtext-103/itu_dode_demo/blob/dbcfd91e8eed47a0695899cbdef369d9542bc664/freq_main_processing.py#L29-L38)从已有仓库选择原列，后续Mirnov FFT／重采样／重命名，不生成两列。CSV区分raw `dx`和extracted `ne_nG`；机器列J-TEXT/C-Mod/HL-2A，没有EAST。未找到`dx_a`。
2. [jtext-103/PhyDANet_jtext](https://github.com/jtext-103/PhyDANet_jtext/tree/615e2423bc2ebee4dbf8f4a8e080ddc052ae01c6)，固定提交`615e2423bc2ebee4dbf8f4a8e080ddc052ae01c6`：
   - [`data/dataset.py:13–18,23–27`](https://github.com/jtext-103/PhyDANet_jtext/blob/615e2423bc2ebee4dbf8f4a8e080ddc052ae01c6/data/dataset.py#L13-L27)只读预制`.npy`并返回`inputs,features,sxr,tor_mirnov,pol_mirnov`。树中无原诊断→HDF5生成脚本。
   - 题名与S26引用[34] Xue2026, DOI [10.1088/1741-4326/ae55b7](https://doi.org/10.1088/1741-4326/ae55b7)匹配；实读§2.2／表1、§2.3、§3.1：`dr,dz,q_proxy,Greenwald fraction`，密度先验`n/nGW≈0.6–0.7`，J-TEXT名义`a=0.255 m`。**论文→此仓库→本地版本的谱系未认证**，只当候选上游；物理损失不能代替特征生成式，也不混用0.25与0.255m。
3. [jtext-103/jddb](https://github.com/jtext-103/jddb/tree/24229bce4a200c8634550163940d0144047053b0)，固定提交`24229bce4a200c8634550163940d0144047053b0`：查目录树、提取基类／示例，未找到两列生成式。[`Examples/code/basic_data_processing.py:121–127`](https://github.com/jtext-103/jddb/blob/24229bce4a200c8634550163940d0144047053b0/Examples/code/basic_data_processing.py#L121-L127)的average density是数组均值`polaris_den_mean`，不是弦长换算或Greenwald分数。

**未找到真正生成当前`ne_nG`／`dx_a`的作者表达式。**读取器／同名标签不能填补缺失链，不得称源码已证明两机同式或某机漏`×1000`。

## 3. 量纲关系与可识别性

### Greenwald单位，与本地字段是两件事

直接物理来源：[Greenwald et al.1988, NF28 2199](https://doi.org/10.1088/0029-5515/28/12/009)，实读[原论文PDF大学存档](https://courses.physics.ucsd.edu/2021/Spring/physics218c/AA_Greenwald_1988_Nucl._Fusion_28_2199.pdf)，§2.2／式(1)及其后文字。原式`n=κJ`，`J`为电流除横截面积、单位MA/m²；椭圆截面写成`nG[10^20 m^-3]=Ip[MA]/(π a[m]^2)`。这是经验标度，不是每炮必须满足的严格上限。

**若**存储列确为校准线平均密度的物理分数`f=nbar/nG`，则由单位换算推导：

```text
f = nbar[m^-3] * π a[m]^2 / (10^14 * Ip[A])
  = 0.1 * nbar[10^19 m^-3] * π a[m]^2 / Ip[MA]
  = 100 * nbar[10^19 m^-3] * π a[m]^2 / Ip[kA].
```

线积分`N=∫ne dl[m^-2]`须先`nbar=N/L[m]`；不能直接当`m^-3`。EAST非圆形／移动截面不能未经证明取`L=2a`。这些推导**不认证**HDF5进行了相应转换，或用了`Ip`还是`|Ip|`。

- 假设存储列`y=K*n/Istored`，则`y*Istored=K*n`。四路中缺独立校准密度，`K→cK,n→n/c`不改变观测：`ne_nG*ip`**无法拆分**A/kA/MA、10^19/10^20、弦长、几何／固定增益。平滑／相关／范围合理都不是公式证明。
- 若有偏置`y=K*n/I+b`，乘积多出`b*I`，但未知`n`仍使偏置不可唯一识别。正电流时负密度特征只否证“始终非负的理想分数”，不证明负值的噪声／零点／处理／故障来源。

### `qa/Bt`与`qa*ip/Bt`（仅理论，未读qa）

圆形、高纵横比、低beta近似`qa=5*a²*Bt/(R*Ip[MA])`，Greenwald原文§2.2也提醒此类q近似的适用条件。`qa/Bt`仍含`1/Ip`，不是常数判据；固定几何时`qa*Ip[MA]/Bt=5*a²/R`，以kA／A存储则常数分别乘`10^3`／`10^6`。

机器精度常数也只支持**测得数据的数值依赖**，不唯一证明生成源码、真实几何／单位、或密度用了同一电流转换；共模错误／等价构造仍可能。不恒定也可能来自时变几何、滤波、错时或截断，不能直接否证代理。旧实验约0.687756的比例不当上游认证。

### `dx_a`

`dr/a`要求长度单位一致；`dr[cm]/a[m]`还需`0.01`。`(R-R0)/a`、`(Rtarget-R)/a`、`dx_raw/a`或百分数都不能凭名排除。四路无固定径向方向的恒等式；正向、PCS误差／实际位置、名义／EFIT半径均未认证。范围／相关／模型成绩**不能决定翻号**。

## 4. 严格四路首段检查

成员仅[固定清单](/home/dianrobot/Fuison-final/code/zero_cold_start/artifacts/manifests.json) `jtext_splits.train` 1353炮与文件名严格`<54157`的11个EAST名单外炮；清单SHA256 `6172e47994b4cb465a7ae8b03ab2632afd8889749aaa3c15e3596a42212b96c5`。11炮：**53825,54003,54006,54014,54017,54068,54078,54094,54098,54099,54105**，与原360无交集，未据结局选取。

读取只`h5py.File(path,'r')['data/'+key][:200]`，`key∈{ne_nG,dx_a,ip,Bt}`；不导入项目读取器、不访问HDF5属性／meta、不读取VAL/TEST或后续点。J-TEXT66炮不足200点、最短32点，实际265385点；EAST各200点，共2200点。不把短记录称安全／破裂，不把200点称经认证的200ms。

表为**各炮首段中位数的中位数**；括号是允许点的`[min,max]`。只报原存储数值，不附未经认证的单位。

| 列／逐点乘积 | J-TEXT TRAIN | 11个更早EAST |
|---|---:|---:|
| `ne_nG` | 0.00226260 (-0.00233913,0.00792869) | 4.022644 (0.409972,8.833763) |
| `dx_a` | 0.283799 (-16.272787,18.533496) | 14.048967 (8.253461,20.188424) |
| `ip` | 162.651586 (60.604973,229.642726) | 300606.889272 (249342.306307,400715.955364) |
| `Bt` | 1.792037 (0.990290,2.201367) | 3.469326 (3.465180,3.473146) |
| `ne_nG*ip` | 0.360218 (-0.430511,1.413715) | 1200319.506333 (123266.865023,3531546.549262) |

四路允许点均有限，无零或`-10`。J-TEXT `ne_nG`402负点：1054926／1054927各200点、1055735／1058040各1点，`ip`仍正；`dx_a`101374负点。EAST四路均正。两机`ip`全正且远离零，`ip`与`|ip|`完全相同，**不能检验有符号分母区别或零电流截断**。差异不证明恰好千倍错误；未用11炮拟合先验或择方向。

## 5. 尚缺认证／所需新增证据（未读取）

| 尚缺项 | 真正需要的证据，不是本次读取权限 |
|---|---|
| `ne_nG`原式、两机倍率、abs/clip／偏置 | 作者诊断→特征→统一HDF5脚本，固定版本／哈希／生效炮号；原密度、原ip单位与转换记录。 |
| 线积分→线平均、弦长／截面 | FIR／POINT中央通道、各炮视线与实际交长度、原值标定单位；需原密度／几何时序时先另授权。 |
| `dx_a`正向、零点、cm/m／半径 | 两机位置信号来源／仪器正向文档，原`dx`／`R`／PCS target与`a(t)`；当前四路无法完成。 |
| `qa`是否固定几何代理 | 另授权首段`/data/qa_proxy`（先核实名字），结合生成式、单位、几何／滤波时标检查；常数不是物理认证。 |
| 论文／候选作者仓库／当前文件谱系 | 作者数据说明、导出清单与处理版本对应，不能用同名标签／读取器替代。 |

写入：无原生`apply_patch`，同名shell函数转换新增文件diff并调用GNU `patch`；首个绝对路径尝试被拒且未写入，改相对路径成功。仅保存本报告，未修改信号、模型、其它文本，未提交／推送／发布。
