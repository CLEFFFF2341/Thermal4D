# 红外监督 RGB 重建：文献核验与算法候选

日期：2026-11-14。此文是研究设计建议，没有运行新训练，也没有根据测试图选参数。只读检查了现有 DTG 与 FasterGS4D 代码；工作区未找到适用 AGENTS.md。

## 已核实的文献边界

- **Dynamic Thermal Gaussians: Multimodal 4D Gaussian Splatting**，arXiv 2609.24531，2026-09-21。DTG 使用共享规范几何、模态相关形变、独立外观与不透明度，以及共享/专用高斯路由。目标是 RGB 与热外观的动态联合重建。论文涵盖暗光，但没有把暗区 RGB 细节定义为独立优化目标。不能将“所有模态被迫使用完全相同外观或 opacity”当作 DTG 的问题。[论文](https://arxiv.org/html/2609.24531v1) [官方代码](https://github.com/LinLif1869/DTG)
- **Faster-GS: Analyzing and Improving Gaussian Splatting Optimization**，CVPR 2026，arXiv 2602.09999。其 FasterGS4D 是显式 4D Gaussian 变体，核心价值包括训练和显存效率。本文方案应保留该结构及 RGB 推理路径。[作者项目页](https://fhahlbohm.github.io/faster-gaussian-splatting/)
- **Leveraging Thermal Modality to Enhance Reconstruction in Low-Light Conditions**，ECCV 2024。已有利用热观测帮助暗光 RGB 边界和纹理恢复的研究；其输入包含 RAW，不能直接声称结论适用于本场景 8-bit PNG。官方代码仓库目前只见 README/LICENSE 和数据链接。[论文](https://arxiv.org/abs/2403.14053) [官方仓库](https://github.com/XuJiacong/Thermal-NeRF)
- **ThermalGaussian: Thermal 3D Gaussian Splatting**。已有联合 RGB/热外观及多模态正则；加入热 L1 本身不构成新的研究贡献。[论文](https://arxiv.org/abs/2409.07200)
- **MMOne: Representing Multiple Modalities in One Scene**，ICCV 2025。已有基于模态冲突的表示分解；“分开外观、保持共享几何”本身也不是新概念。[CVF 论文](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Gu_MMOne_Representing_Multiple_Modalities_in_One_Scene_ICCV_2025_paper.pdf)
- **TGA-GS: Thermal Geometrically Accurate Gaussian Splatting**，Applied Sciences 2025。已有热梯度用于暗光几何，以及低光损失；不能宣称首次采用热边缘或暗区加权。[期刊原文](https://www.mdpi.com/2076-3417/15/9/4666)
- **Gradient Surgery for Multi-Task Learning**，NeurIPS 2020。已有负内积时投影冲突梯度的方法。若采用，需要明确作为已知优化组件而非新算法来源。[论文](https://arxiv.org/abs/2001.06782)

## 当前代码中的真实切入点

以下是本地实现观察，不是论文声称：

1. `FasterGS4D_DTG_Aligned/src/Methods/FasterGS4D/Trainer.py` 每个 batch 做 4 次 RGB 渲染，仅首个视图做热 L1；热渲染明确传入 `update_densification_info=False`。因此热梯度能改变共享几何，却不直接进入增密统计。
2. `Renderer.py` 的 RGB 与热渲染共用位置、4D 协方差和 opacity；热颜色有单独 `thermal_dc`。动态开关使用 `[1, 2t-1, sin(pi*t), sin(2*pi*t)]` 四项基。热变化解释不足可能推动几何/opacity 拟合温度变化，此为待验证假设。
3. 两个 FasterGS 组约 145 万高斯，已有 150 万容量上限。若背景占据增密预算，弱 RGB 前景会缺少足够分配；需要记录不同区域误差、增密分数分布后确认。
4. DTG 的本地 `train.py` 以 RGB 损失加热 L1 为主，默认没有暗区 RGB 额外权重；`HairDryerDark.py` 启用 `change_thermal_geo`、模态增密。DTG 与 FasterGS 的结构差异不能简化为有无热监督。
5. 本地历史 round10/11 结果显示更复杂热外观并未稳定改进 RGB；在旧裁切/验证口径下 round10 IR 相对其 RGB 对照约 -0.0078 dB，暗区 MAE 更差。该数字不能与当前 DTG 对齐结果横向排名，但提醒我们不要重复无消融的大型热头改造。

## 候选一：由热结构支持的暗区 RGB 细节分配（优先）

**待检验问题**：低光 RGB 的局部误差和梯度过弱，训练与增密主要服务大面积背景，导致动态物体轮廓/细节模糊；DTG 全局 PSNR 好并不保证该类细节最优。

只用训练真值计算固定权重：先对 RGB 亮度做小范围均值，得到暗区置信度 `d`；热图用三通道空间梯度的范数得到结构强度 `e`，避免把伪彩亮度直接解释为温度。热边缘可做固定 3×3 膨胀容忍配准误差。权重 `w = 1 + alpha * d * e`，按整图均值归一化且限制上限。RGB 损失保留全局 L1/DSSIM，增加小权重 `w` 加权 RGB 误差或 RGB 梯度误差。目标始终来自 RGB 真值；热信号只提供位置重要性，不把温度边缘画进 RGB。

实现只需新增 CPU 预计算权重缓存和 `Trainer.py` 的 RGB 损失项，无需更改 CUDA 或推理模型。加权梯度自然进入现有 RGB 增密统计。建议先从均值归一化权重、`alpha=1`、固定暗阈值开始，权重上限和任何阈值仅在训练划出的验证集上决定。热图存在动态温度边界与伪彩跳变，必须将训练热图乱序作为负对照。

必要消融：普通 IR；只有暗区权重；只有热结构权重；暗区×热结构；完整方法去掉热 L1；乱序热图。完整方法若只在全局 SSIM/LPIPS 胜 DTG，却不能胜当前 IR 基线和相同 RGB 加权对照，就不能证明红外贡献。

## 候选二：RGB 优先的受约束热几何更新

**待检验问题**：温度/伪彩变化通过共享几何或 opacity 反传，可能伤害 RGB。将热外观拟合与几何辅助分开：热头正常拟合；共享几何保留 RGB 梯度 `gR`，只加入经约束的热梯度 `gT`。发生冲突时使用 `gT' = gT - min(0, <gT,gR>) / (||gR||²+eps) * gR`，再限制热梯度范数。首先作用于位置与协方差，是否允许热梯度更新 opacity 作为单独消融。

可在 PyTorch optimizer step 前实施，不需要改变 RGB 推理。必须记录投影比例与范数，而不是只输出最终指标；零 RGB 梯度区不能依靠该约束保证不伤害。投影是已有 PCGrad 思路的非对称应用，Adam 下也不是严格保证 RGB 损失下降。较候选一有额外显存/反向时间，建议只有在实测冲突明显时采用。

必要消融：普通加权 IR、仅范数裁剪、投影、投影+仅几何；热头容量保持相同。历史已有投影/消元实验，先检查配置和失败原因以免重复。

## 候选三：热结构引导的双统计增密预算

**待检验问题**：已有实现完全不用热渲染的增密统计，而固定容量已接近占满。每个 batch 的首个热渲染开启密度统计，分别累计 RGB 和热分数；按各自可见性归一化，热统计优先由高置信结构损失产生。使用训练统计尺度归一化后的融合分数，或固定小额热候选配额，替代单一 RGB top-k。

该改动可复用现有 rasterizer 的统计接口，但必须保持 150 万容量、训练步数、采样、裁剪策略一致。不要直接把 RGB 与热梯度幅值相加，量纲/损失权重会支配排名；不要给热异常区域无限预算。建议先采用增密候选排序改变、保持其他参数与模型不变的受控实验。

必要消融：RGB-only 统计、热-only 统计、未归一化融合、归一化融合；报告总高斯数、训练时间、显存和 RGB 指标。该候选与一共享“容量分配”假设，宜先各自验证，再决定是否组合。

## 评估建议

先诊断冻结的旧模型，诊断结果必须标为探索性。正式方法选择在官方训练集内固定时间块 holdout 上完成，既有官方测试数据不得用于挑阈值/迭代择优；可在选定后用全训练集重训并报告官方测试，但由于此前已查看旧模型测试，该场景仍应披露探索性研究背景，最终稳健结论需要新场景或未看过的划分。

主要问题建议预注册为“暗区热结构附近的 RGB 重建误差”，以真值与固定算子生成 ROI，报告 ROI 覆盖率、全部帧聚合误差以及逐帧均值，不挑个别赢的视角。若同时关心高频细节，可预注册 RGB 边缘误差为次要指标；保留全图 DTG PSNR/SSIM/LPIPS 以及没有任何 ROI 的完整逐帧结果。推荐三种子，按时间块做 paired bootstrap，避免将紧邻视频帧视为独立样本。任何复杂方法必须同时超过当前普通 IR 和公平 RGB 对照，才能支持红外算法带来的改进。
