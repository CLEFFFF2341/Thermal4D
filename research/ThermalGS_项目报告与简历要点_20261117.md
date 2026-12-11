# ThermalGS｜热红外辅助的低光动态场景重建

**项目报告与简历要点 · 2026-11-17**

在 HairDryerDark 上建立了 DTG、FasterGS4D RGB-only、FasterGS4D + IR 三组可追溯的动态重建基线。使用 **736 对训练帧、736 对官方测试帧**和统一图像评估口径，FasterGS4D + IR 相对同底座 RGB-only 实现 **RGB PSNR +0.337 dB、SSIM +0.0034、LPIPS-VGG 降低 2.00%**。在三组模型中，FasterGS4D + IR 取得最低 RGB LPIPS 和暗区热结构梯度误差，DTG 取得最高 RGB PSNR 和最好的热红外重建指标。已完成的正式结果来自单场景、单种子。 [统一评估结果](../FasterGS4D_DTG_Aligned/RESULTS_zh.md) · [固定区域评估](ir_rgb_20261114_diagnosis/DIAGNOSIS_zh.md)

## 一、问题与技术路线

项目检验配对热红外图像能否在训练阶段为低光 RGB 新视角合成提供补充监督。RGB 分支拟合可见光图像，IR 分支拟合发布的三通道热伪彩图。两路共享时空高斯的均值、尺度、旋转和不透明度，IR 使用单独的每高斯静态 DC 外观参数，RGB 使用自己的球谐外观。RGB 推理使用训练完成的高斯及目标相机、时间参数，无需目标视角的 IR 图像。 [模型参数](../FasterGS4D_DTG_Aligned/src/Methods/FasterGS4D/Model.py) · [渲染器](../FasterGS4D_DTG_Aligned/src/Methods/FasterGS4D/Renderer.py)

- **联合优化。** 每步采样 4 个 RGB 视图，平均 `0.8 × L1 + 0.2 × DSSIM`，首个视图额外加入权重为 `0.1` 的正确配对 IR L1。IR 梯度回传到热外观与共享参数，增密统计由 RGB 渲染收集。热外观参数随 clone、split 和 prune 保持逐行对应。 [训练器](../FasterGS4D_DTG_Aligned/src/Methods/FasterGS4D/Trainer.py) · [IR 配置](../FasterGS4D_DTG_Aligned/configs/ir.yaml)
- **统一数据协议。** 沿用官方划分和 14,316 个 COLMAP 初始化点，使用相同相机投影与归一化时间戳 `warp_id / 736`，将 640×480 原图按统一方式缩放到 320×240。RGB 和 IR 两种模态各有 736 张测试真值通过逐像素一致性检查。三组均为 30,000 步、batch 4、有效 seed 0。两个 FasterGS4D 运行采用相同的优化配置及 150 万高斯上限，DTG 沿用其自身的模态路由与增密策略。 [统一协议](../FasterGS4D_DTG_Aligned/README_zh.md) · [数据核验](../FasterGS4D_DTG_Aligned/deployment/data_validation.json)
- **全图与暗区评估。** 全图使用同一 DTG 脚本从 8-bit PNG 计算逐帧 PSNR、SSIM、LPIPS-VGG 和 LPIPS-Alex，并取帧均值。固定 ROI 是 RGB 真值 Rec.709 亮度低于 0.2 的区域，与热伪彩三通道 Sobel 梯度前 20% 的正梯度位置经 5×5 膨胀后取交集。RGB 梯度 MAE 只统计两端都位于 ROI 内的像素边，按所有帧、方向和通道的有效样本汇总。热图作为图像监督使用，物理测温与三维几何精度均未测量。 [评估器](../FasterGS4D_IR_Research/deployment/evaluate.py) · [指标来源核对](../FasterGS4D_IR_Research/reports/shg_waiting_review/OFFICIAL_METRIC_PROVENANCE_zh.md)

## 二、目前最佳的完整测试结果

### RGB 重建

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ | 暗区热结构梯度 MAE ↓ |
|---|---:|---:|---:|---:|---:|
| DTG | **32.430893** | 0.893412 | 0.241552 | 0.099562 | 0.010725785 |
| FasterGS4D RGB-only | 31.196186 | 0.893376 | 0.222831 | 0.084598 | 0.010279855 |
| **FasterGS4D + IR（权重 0.1）** | 31.533087 | **0.896790** | **0.218367** | **0.082140** | **0.010255151** |

- **相对同底座 RGB-only**，IR 组 PSNR 提高 **0.336901 dB**，SSIM 提高 **0.003414**，LPIPS-VGG 下降 **0.004464（2.00%）**，LPIPS-Alex 下降 **0.002458（2.91%）**。固定 ROI 梯度 MAE 下降 **0.24%**，736 帧中有 468 帧更低。 [全图指标 JSON](../FasterGS4D_DTG_Aligned/deployment/comparison.json) · [逐帧配对统计](ir_rgb_20261114_diagnosis/paired_descriptive.json)
- **相对 DTG**，IR 组的 LPIPS-VGG 低 **9.60%**，暗区热结构梯度 MAE 低 **4.39%**，736 帧中有 599 帧的区域误差更低。该 ROI 覆盖约 31.02% 的测试像素。DTG 的全图 PSNR 高 **0.898 dB**，同一 ROI 的 pooled PSNR 也更高（32.835 对 32.526 dB）。梯度误差反映邻域的变化重建，PSNR 反映像素值误差，两者衡量不同属性。FasterGS4D RGB-only 的区域误差已经低于 DTG，因此 IR 的增量应使用同底座的 **0.24%**。 [固定区域结果](ir_rgb_20261114_diagnosis/DIAGNOSIS_zh.md) · [配对统计](ir_rgb_20261114_diagnosis/paired_descriptive.json)

全图 LPIPS 沿用 DTG 的 `[0,1]` 输入约定，`normalize=False`。全图指标与后来补算的固定区域指标来自两批评估，所用测试真值已经核对。相对降幅按 `1 − IR 指标 / 对照指标` 计算。 [指标来源核对](../FasterGS4D_IR_Research/reports/shg_waiting_review/OFFICIAL_METRIC_PROVENANCE_zh.md)

### 热红外重建与训练资源

| 方法 | IR PSNR ↑（dB） | IR SSIM ↑ | IR LPIPS-VGG ↓ | IR LPIPS-Alex ↓ | 最终高斯数 | 峰值已分配显存（GiB） |
|---|---:|---:|---:|---:|---:|---:|
| DTG | **31.316963** | **0.926621** | **0.184923** | **0.066665** | 30,606 | 3.582 |
| FasterGS4D RGB-only | — | — | — | — | 1,451,508 | 4.453 |
| FasterGS4D + IR | 24.446268 | 0.850543 | 0.266653 | 0.143580 | 1,453,844 | 4.602 |

DTG 的热红外 PSNR 高 **6.871 dB**。两组 FasterGS4D 的训练循环分别约为 7 分 08 秒、8 分 09 秒，DTG 约为 36 分 17 秒。各方法使用不同算子、增密方式和最终模型容量，时间和显存是这些 Windows / RTX 4090 运行的实测记录，跨框架缺少受控性能测试。 [DTG 运行报告](../DTG/deployment/RESULTS_zh.md) · [FasterGS4D 运行报告](../FasterGS4D_DTG_Aligned/RESULTS_zh.md) · [RGB 运行记录](../FasterGS4D_DTG_Aligned/deployment/rgb_run.json) · [IR 运行记录](../FasterGS4D_DTG_Aligned/deployment/ir_run.json)

### 定性证据

对比图使用固定的第 0、184、368、552、735 帧，依次展示 RGB 真值、热红外真值、DTG、FasterGS4D RGB-only 和 FasterGS4D + IR。面试可用这组图说明背景线条、棋盘格和暗部人物轮廓的表现，以及为何同时报告区域指标和全图指标。 [固定取帧说明](ir_rgb_20261114_diagnosis/DIAGNOSIS_zh.md)

![HairDryerDark 五个固定时间点的 RGB、热图与三组模型对照](E:/ThermalGS/research/ir_rgb_20261114_diagnosis/fixed_time_contact_sheet.jpg)

## 三、内部验证与候选实验

后续研究从官方训练侧固定留出 92 帧，其余 644 帧参与优化。RGB-only 和 IR 在两个种子上分别完成 30k，使用同一数据、ROI 和评估规则。 [两种子基线矩阵](../FasterGS4D_IR_Research/reports/BASELINE_MATRIX_zh.md)

| Seed | RGB-only PSNR | + IR PSNR | IR 带来的 PSNR 增量 | ROI 梯度 MAE 改善率及 95% 时间块区间 |
|---|---:|---:|---:|---|
| 0 | 30.959372 | 31.399952 | **+0.440580 dB** | +0.736%，[+0.384%，+1.147%] |
| 1 | 31.170874 | 31.367798 | **+0.196924 dB** | +0.197%，[−0.163%，+0.465%] |

两次全图 PSNR 增益方向一致。seed 1 的暗区改善区间跨 0，结构收益证据较弱。区间用 4 帧一块、2,000 次配对重采样估计固定模型在该序列中的波动。现有训练仅包含两个 seed 和一个场景。 [配对口径与来源限制](../FasterGS4D_IR_Research/reports/BASELINE_MATRIX_zh.md)

| 候选方向 | 结果与决策 |
|---|---|
| 热结构损失重加权 | 强引导将主 ROI 梯度误差降低 0.595%，全图 PSNR 同时下降 0.232 dB，VGG 恶化。后续弱引导和淡出方案也未通过全部质量门槛。 [R1–R3 对照](../FasterGS4D_IR_Research/reports/round3_validation.md) |
| 四视图 IR 平均 | 两个种子相对原 IR 的 PSNR 分别增加 0.052 和 0.087 dB。加入错时对照后，seed 1 的正确配对主 ROI 误差比错时组高 0.022%，候选未晋级。错时置换同时改变时间、姿态与图像内容对应。 [错时对照终局](../FasterGS4D_IR_Research/reports/PHASE05_FINAL_zh.md) |
| Adam 二阶矩解耦与条件空间增密判据 | 两种二阶矩方案的主 ROI 均未超过 uniform 对照。条件空间大小方案通过全部全图护栏，主 ROI 未达到预定要求，合计通过 12/16 项。 [二阶矩终局](../FasterGS4D_IR_Research/reports/PHASE08_FINAL_zh.md) · [条件空间终局](../FasterGS4D_IR_Research/reports/PHASE10_FINAL_zh.md) |
| IR 可见贡献引导的容量分配 | 六组各完成 30k 和 92 帧评估，使用同一高斯数量日程。候选通过 12/19 项，主 ROI 误差比既有 IR 高 0.672%，因此关闭该候选。 [容量实验与复算](../FasterGS4D_IR_Research/reports/capacity_training_seed0_review/README_zh.md) |
| 条件空间位置球谐渲染 | 可微颜色链、原生浮点分支与 checkpoint 恢复完成工程验证，实际覆盖 4 种训练配置的 8 个 fresh/resume 进程。正式七组矩阵最近一份本地回执记录完成 4/7 组，第 5 组异常后从 15k 状态恢复启动。尚无完整质量判定。 [工程验证](../FasterGS4D_IR_Research/reports/SH_GUARD_TRAINER_C_ATTEMPT1_zh.md) · [最近保存的队列回执](../FasterGS4D_IR_Research/reports/shg_training_pipeline_seed0_attempt2/status.json) |

目前没有新候选在完整官方测试中证明超过 DTG 和既有 FasterGS4D + IR。正式成绩用第二节的统一测试结果，内部验证支持说明消融设计、局部与全图指标之间的取舍，以及停止未通过方案的依据。

## 四、工程交付与可复核证据

- **端到端复现。** 在 Windows / RTX 4090 上完成 DTG 的 CUDA 光栅器接口适配、30k 训练、双模态测试渲染、指标计算与最终检查点核验。另在同一场景完成 E-D3DGS RGB 流程适配，独立记录其 batch 2 和指标输入约定。 [DTG 复现命令](../DTG/README_REPRODUCTION_zh.md) · [E-D3DGS 复现说明](../E-D3DGS/README_REPRODUCTION_zh.md)
- **资源约束与增密。** 无上限的 FasterGS4D 试跑约在 3,800 步时显存满载停滞。两组正式运行沿用项目的 150 万高斯上限，按梯度得分分配剩余增密容量，均完成 30k 训练与模型重载。 [容量约束与正式流程](../FasterGS4D_DTG_Aligned/README_zh.md)
- **来源审计与恢复。** 保存配置、逐帧指标、实际退出状态和权重哈希。研究工程进一步保存源码与数据绑定、Adam 参数和矩、RNG 与采样器状态，以及本地 Git LFS 终态权重。验证恢复状态后从已完成步数续训，并保留失败回执。较早 FasterGS4D 正式基线的训练期源码绑定不完整。 [正式工件清单](../FasterGS4D_IR_Research/reports/OFFICIAL_BASELINE_ARTIFACTS.md) · [恢复验证](../FasterGS4D_IR_Research/reports/SH_GUARD_TRAINER_C_ATTEMPT1_zh.md)

证据边界为单场景、原公开相机与初始化点云。相机和配对沿用数据集发布的元数据，传感器物理配准精度未单独测量。官方测试图也曾用于定位研究问题。跨场景泛化、等算力模型排名及论文全数据集数值复现均未验证。 [原始元数据核对](../FasterGS4D_IR_Research/reports/shg_waiting_review/CAMERA_METADATA_SCOPE_zh.md) · [研究协议](../FasterGS4D_IR_Research/reports/PROTOCOL_01.md)

## 五、可直接放进简历

**ThermalGS｜热红外辅助低光 4D Gaussian Splatting**  
**技术栈** · Python / PyTorch / CUDA / 4D Gaussian Splatting / Git LFS

- 基于 FasterGS4D 搭建 RGB–热红外联合训练流程，使用共享时空高斯和独立热外观参数，完成 **30,000 步训练**与 **736 对官方测试帧**评估。相对同底座 RGB-only，**RGB PSNR 提升 0.337 dB，LPIPS-VGG 降低 2.00%**。
- 复现 DTG 并统一三组基线的官方划分、相机投影、初始化点云和评估脚本。实现暗区热结构 ROI 评估，FasterGS4D + IR 的 **RGB 梯度 MAE 较 DTG 低 4.39%**，全图 LPIPS-VGG 低 **9.60%**。
- 设计 **RGB-only／正确配对 IR／错时 IR** 对照与配对时间块分析，在同场景 92 帧留出集上验证两个 seed 的 IR 基线，RGB PSNR 分别提高 **0.441 / 0.197 dB**。用预设主指标与全图质量门槛筛选候选方案。

**面向图形或 GPU 工程岗，可用这条替换第三条。**

- 在 **Windows / RTX 4090** 上适配 CUDA 光栅器与动态高斯训练链路，验证 **150 万高斯上限**下的 30k 训练、模型重载和批量评估。实现并验证跨进程恢复，覆盖 Adam、采样器、RNG 状态与权重校验。

简历动词按个人实际职责选用。若只留两条，第一条保留同底座量化结果，第二条按岗位选择统一评估、消融设计或 CUDA 与恢复工程。`4.39%` 的对照是 DTG，指标是**暗区热结构 RGB 梯度 MAE**。`+0.337 dB` 的对照是 FasterGS4D RGB-only，指标是**全图 RGB PSNR**。

## 六、面试讲述要点

- **为什么先做对照？** 图像裁剪、分辨率和 LPIPS 输入约定都会改变分数。统一划分和评估后，使用同底座 RGB-only 与 +IR 的差值回答红外监督的增量，再报告和 DTG 的指标取舍。
- **怎样避免把暗部锐化当成成功？** ROI 由固定真值规则生成，检查梯度 MAE 的同时跟踪全图 PSNR 和 LPIPS。强热结构重加权在验证集上改善了局部梯度误差，但全图质量下降，体现了多指标筛选的必要性。
- **哪个消融最能说明判断过程？** 四视图 IR 平均提高了两个 seed 的全图 PSNR，但 seed 1 未通过正确配对对错时的区域门槛。这个例子说明如何用训练前定义的对照检验收益，并保留失败证据。
