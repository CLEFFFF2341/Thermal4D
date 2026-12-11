# IR辅助动态RGB高斯重建：文献核验与选题边界

核验日期：2026-11-10。本文依据论文原文、作者项目与官方仓库；“事实”指来源明确记载，“判断”指本次研究建议。代码公开不等于本机复现成功，数据入口公开不等于数据完整性已验证。本文不包含训练实测。

## 1. 最接近的工作与重叠

| 工作 | 已核验事实 | 对当前方向的约束 |
|---|---|---|
| [Dynamic Thermal Gaussians（DTG）](https://arxiv.org/html/2609.24531v1)，2026-09预印本 | 联合重建动态RGB、热外观和几何；采用模态嵌入与共享/专属高斯路由；公开动态RGB-T数据 | “IR监督动态RGB高斯”已被覆盖，必须作为强对照 |
| [ThermalGaussian](https://arxiv.org/abs/2409.07200)，ICLR 2025 | 静态RGB-T联合表示及跨模态正则；公开RGBT-Scenes | 适合静态部件参考，不适合作为动态主基线 |
| [Beyond Darkness（DTGS）](https://arxiv.org/html/2511.13011v1)，2025预印本 | 将Retinex增强与热监督3DGS联合优化，针对极低照静态RGB新视角合成 | 低照加热监督本身不能构成新颖性；本次未核实可用代码下载入口 |
| [NIRGB-GS](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.202501258)，2026 | 以近红外辅助低照RGB，使用NIR主导密度控制与外观编码 | NIR与LWIR热红外成像机制不同，不能直接移用其假设 |
| [GTSM](https://arxiv.org/html/2610.26918v1)，2026-10预印本 | 将连续热状态动力学接入3D/4D高斯，面向热场重建及预测 | 独立建模热变化也已有工作；本次未找到官方代码入口 |
| [ThermoSplat](https://arxiv.org/html/2601.15897v1)，2026预印本 | 静态RGB-T特征调制、显式/隐式混合RGB渲染、独立热透明度；论文单3090、30k | 共享特征、FiLM和热opacity分离都已有先例，不能将这些组件本身称为新贡献 |

**DTG是决定选题边界的核心文献。** 原文§5.4已将快速运动、低对比度流水作为RGB受益案例，§3包含模态路由，结论讨论几何运动与模态变化的分离。因此，仅将题目改成“热引导低纹理动态区域”或“加入门控”仍有明显重叠。它当前是预印本，本文不推断其正式录用状态。

DTG表1报告的RGB结果中，HairDryer的E-D3DGS/DTG分别为15.66/17.92 dB，HairDryerDark分别为31.73/31.96 dB。这是作者协议下的结果，不能与本地不同划分直接比较，也提示不能按“Dark”名称挑选难例。暗背景可能使全图指标较高，前景细节仍需单独核查。

## 2. 工程基线的准确区分

| 基线与官方入口 | 表示及用途 | 工程判断 |
|---|---|---|
| [E-D3DGS](https://github.com/JeongminB/E-D3DGS)，ECCV 2024 | 每高斯嵌入与时间嵌入驱动粗细形变；DTG直接建立在其上 | 最接近DTG的RGB-only对照；注意不要与同缩写的Event-boosted D3DGS混淆 |
| [4DGaussians](https://github.com/hustvl/4DGaussians)，Wu等，CVPR 2024 | 规范空间3D高斯结合时空特征和形变 | 成熟经典对照，不能作为唯一竞争方法 |
| [Deformable 3D Gaussians](https://github.com/ingra14m/Deformable-3D-Gaussians)，CVPR 2024 | 规范高斯及连续形变场 | 结构清晰；主分支已整合轻量版本，论文对应版本须核对paper分支 |
| [Faster-GS / FasterGS4D](https://github.com/nerficg-project/faster-gaussian-splatting)，CVPR 2026 | FasterGS4D扩展自Yang等的真正4D高斯表示，改进优化与光栅化效率 | 适合快速工程迭代；不是Wu等的HexPlane式4DGaussians，也不是同名其他FasterGS项目 |
| [DTG](https://github.com/LinLif1869/DTG) | E-D3DGS上的动态多模态扩展，提供训练、渲染与评估入口 | 与目标和数据最贴近，应优先建立可信对照 |

[E-D3DGS论文](https://arxiv.org/abs/2404.03613)将复杂动态场景的不足归因于坐标驱动形变的限制，改用每高斯嵌入。其官方环境仍为Python 3.7、PyTorch 1.13.1/cu116。DTG仓库给出的环境为Python 3.10.18、PyTorch 2.4.1/cu121，且CUDA扩展需要本地nvcc。版本差异意味着迁移要验证，不能只凭显卡型号判断可直接安装。

## 3. 资源证据及其适用范围

[DTG官方说明](https://raw.githubusercontent.com/LinLif1869/DTG/main/README.md)给出单A5000、30,000次迭代，RGB和热图均320×240，并提供12个场景的[数据入口](https://drive.google.com/drive/folders/18LlZhhpanqZk8iEi-a00o7Bhiabx3c7g?usp=drive_link)。这是24GB显卡开展初步实验的正面证据，但没有提供此电脑上的峰值显存或训练时长。

[Faster-GS论文](https://fhahlbohm.github.io/faster-gaussian-splatting/assets/hahlbohm2026fastergs.pdf)表5报告D-NeRF上6分22秒、1.2 GiB；附录C.5报告三个真实N3V场景平均18分57秒、3.7 GiB。后者采用1352×1014、30,000次迭代、batch size 4。**这些仅是论文设置下的统计，不能作为本机双模态动态训练预算。** 额外热分支、数据驻留、高斯数量和Windows环境均可能改变成本。

综合本地负结果与本轮源码审计后的判断：E-D3DGS为首选研究底座，先通过本机编译与短训门槛；已有FasterGS4D作工程保底。DTG当前发布版本存在renderer与随库光栅器接口不匹配，需要修复核验后再作为强对照，不能视为开箱即用。固定版本和具体冲突见[完整方案](EXPERIMENT_PLAN_zh.md)。不要同时更换表示、光栅器与监督策略。

## 4. 可继续验证的研究空间

建议将研究问题表述为“RGB优先的可靠热监督”：在RGB约束弱而热结构可信时，IR能否修复动态前景的轮廓、位置和时序一致性；在热变化、空间错位或不同步时，能否限制其对RGB的负迁移。

这是**待验证假设，不是已确认的新颖性或效果**。区别应落实到监督的接收条件、作用参数及失败情形，而不只是再建一个热分支。热亮度变化不必然对应物体运动；红外也不能提供消失的可见光颜色。由此，跨模态光度直接相等、把所有热边缘当几何边界，都缺少充分依据。

DTG数据包含运动、遮挡、热变化与低照，但论文描述人工同步，并将RGB估计的相机及稀疏点赋予同步热帧。因此，应先检查真实配准与同步误差，不能假设它提供精确的独立热相机标定。若缺乏几何真值，RGB指标改善只能支持新视角质量提升，不能直接证明几何更准确。

拟议方向至少需回答三个问题：收益是否超过DTG；收益是否来自热结构而非额外容量或计算；错误热信号是否能被有效拒绝。只有这三项成立，才有理由将其发展为独立方法。

## 5. 阅读优先级

1. DTG全文、官方训练与数据加载逻辑：明确已有方法上限和可比较协议。
2. E-D3DGS与Faster-GS动态部分：理解形变表示、参数共享和梯度路径。
3. ThermalGaussian与Beyond Darkness：区分静态多模态、低照增强和动态重建任务。
4. ThermoSplat、NIRGB-GS与GTSM：检查特征融合、模态差异及热动力学方向的创新重叠。GTSM动态实验先用RGB预训练几何再学习热状态，不能把其热预测提升解释成IR改善RGB几何的证据。

本轮复用7篇已有核心PDF，并新下载ThermoSplat与GTSM原文。文件位置、来源URL和SHA256见[参考文件清单](references_manifest.json)。DTG的PDF第6页表格已渲染核对；E-D3DGS附录训练设置也已查阅。并未下载或宣称复现所有列出论文的代码和数据。

本文仅对上述已读来源作阶段性判断，不声称完成所有最新文献的穷尽检索。
