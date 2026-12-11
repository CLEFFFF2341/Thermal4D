# FasterGS4D 红外监督研究代码与历史审计

日期：2026-11-14。只读检查现有训练代码和历史报告；没有初始化 CUDA、训练模型或修改原实验。未找到工作区 AGENTS.md。

## 当前底座实际做了什么

- 原生表示是联合时空 4D Gaussian，每个原语有空间/时间中心、空间/时间尺度、两个等斜四元数、opacity 与 RGB SH；运动来自联合协方差，不是形变 MLP。`FasterGS4D_DTG_Aligned/src/Methods/FasterGS4D/Model.py:153` 的协方差和 `:166` 的初始化明确了此点。
- 对齐版本默认热外观是每高斯独立三通道静态 SH0；`THERMAL_DYNAMIC=True` 才启用 `[1,2t-1,sin(pi t),sin(2pi t)]` 四项全局时间基。见 `Model.py:223`、`Renderer.py:69`。这是伪彩色图拟合，不能称为物理温度重建。
- IR 图像梯度直接到达空间/时间中心、空间/时间尺度、两个四元数、共享 opacity 和热 SH0；不会直接更新 RGB SH。见 `Renderer.py:75`–`:85`。只 detach SH_rest 并不会保护几何或 opacity。
- 每 RGB minibatch 有 4 个视图，仅第一个视图额外计算一次 `0.1 * mean(abs(IR-IRgt))`；RGB loss 已除以 batch size。IR 的一次损失不再除以 4 是既有定义，不是遗漏。见 `Trainer.py:197`–`:208`。
- IR 渲染 `update_densification_info=False`。当前增密统计仅由 RGB 回传产生；cap 满时按 RGB 屏幕梯度统计限额选择，IR 只通过改变几何间接影响此轨迹。见 `Trainer.py:124`–`:135`、`:201`、`:212`–`:216`。
- 任何逐高斯新增参数都要处理 split/clone/prune/sort 和 Adam 状态；当前热系数已有相应路径。尤其本地时间坐标热头在 split 改变时间中心/尺度后不能直接复制系数。见 `Model.py:245`、`:265`、`:332`，历史 R6 已实现精确多项式传输。
- 当前 sampler 的 `torch.randperm` 共用全局随机流；增密中 `torch.randn_like` 会改变后续采样。相同 seed 不保证相同实际训练视图序列。见 `src/Optim/Samplers/utils.py:34`、`Model.py:313`。新控制实验宜用独立生成器并保存实际视图 hash。

## 数据与单位核验

当前 `prepare.py:44` 从 640×480 原图 Pillow resize 到 320×240，`:59` 用 `warp_id/736` 时间戳，`:60` focal 除 2，`:63` 使用原始输入点云。与旧的 296×216 裁剪去畸变实验不同，历史绝对指标不能直接比较。

对 736 个官方训练配对相机 JSON 做了 CPU 全量数值比较。RGB 与对应 thermal 的 focal、principal point、orientation、position、radial distortion、tangential distortion 的最大差均为 0。这说明发布元数据一致，不证明真实跨模态像素精确配准；不应据此硬搬运热边缘到 RGB 像素。

从当前 alignment.json 计算训练相机 extent 为 7.246510569626097，时间范围为 [0,0.998641304347826]。`Model.py:213` 的时间中心学习率也乘 camera extent，初值为 0.00115944169；`:237` 仅空间中心执行衰减，时间中心 LR 保持不变。这是对任意场景坐标单位不变性值得隔离的优化因素，但当前没有实验证据证明它是误差原因。若修正，RGB/IR 控制必须同时修正，不能把底座优化收益归为红外收益。

## 历史负结果应避免重复包装

以下全部为旧 640/96 研究划分、296×216，不能当本次 DTG 对齐结果。

| 历史方案 | 相对匹配 RGB 的结果 | 证据 |
|---|---|---|
| R3 早期共享几何/opacity | RGB PSNR -0.0791 dB | `archive/reports/thermal_v2/round3_final.md:4` |
| R3 IR 联合增密 / 冲突投影 | -0.0529 / -0.0986 dB，暗部 MAE 也恶化 | 同文件 `:5`–`:6` |
| R5 时变观测配准 | -0.0425 dB；IR 拟合改善未转为 RGB 改善 | `round5_final.md:4`、`README.md` |
| R6 局部 Hermite 热头 | +0.0762 dB，暗部 MAE 降 2.13% | `round6_final.md:5` |
| R7 共享连续热场 | 尺度积分 -0.1203 dB；点查询 +0.0366 dB 但暗部 MAE 恶化 | `round7_final.md:5`–`:6` |
| R9 持久骨架共享/私有 IR opacity | +0.0754 / -0.1431 dB，暗部未改善 | `round9_final.md:4`–`:5` |
| R10 共享特征/FiLM | IR 29.6366 vs 同架构 RGB 29.6444；暗部 MAE 3.3761 vs 3.1998 | `round10_anchor_comparison.md:5`–`:6` |
| R11 非线性空间 IR 配准 | 相对同架构 RGB -0.122432 dB，暗部 MAE +5.2158% | `round11_analysis.md:3` |

额外教训：历史 temporal_coverage 分析表明距离同相机最近优化帧从 2 帧变 4 帧时损失约 2.77 dB；热监督没有解决。IR 提高射线累积 opacity 不自动意味着更好 RGB，简单除以 opacity 反而明显恶化。IR 光流/跨模态硬轨迹监督的训练内可靠性也不足。这些均支持保留原生 4D 拟合能力、避免未经验证的硬几何伪标签。

## 对拟议 thermal-supported RGB structure allocation 的建议

在已审计 R2–R11 文档与当前训练实现中，未见等价实现。历史 R3 用 IR 重建的屏幕梯度参与 growth；本方案用 IR 结构决定真实 RGB 残差和 RGB 梯度损失的空间权重，反传仍针对 RGB 真值，因此信息路径不同。不能仅由此宣称文献新颖性。

1. 权重宜每帧归一 `mean(w)=1`，限制最大增益，并保留全图基础 RGB 项。否则增密量和全局有效学习率上升可能解释结果。所有消融保持相同损失系数与增密预算。
2. 伪彩 IR 使用三通道空间梯度范数，不取单通道亮度当温度；小尺度平滑/邻域扩张能降低噪点及轻微错位敏感性。热边缘是结构置信线索，不是真实 RGB 边缘监督目标。
3. 静态 IR 头保持正确配对。打乱实验只打乱 guidance 来源，按同相机固定时间置换并存索引/hash；若同时打乱 IR 重建目标，消融会混入错误几何监督。
4. RGB-derived guidance 对照使用同一暗度函数、同样的归一规则、相同总权重质量，最好匹配权重分布。应另外包含 uniform guidance + 新增 RGB 梯度损失对照，否则新增梯度损失本身的收益会误算为 IR 信息增益。
5. RGB 梯度损失应匹配 RGB 目标梯度而非最大化边缘强度，避免锐化噪声。Sobel 的常数归一、padding、RGB/sRGB 域必须固定记录。
6. 权重图可以只由训练 GT 预计算并保存在 CPU，训练索引必须保留原始 frame_idx；研究 holdout 之后若重新编号，不能直接索引旧 thermal_targets。推理不使用目标 RGB/IR、权重图或测试掩码。
7. 归一只能控制全图平均，不保证像素梯度尺度、容量分配或几何保持一致。报告实际高斯数、训练耗时和训练序列 hash；需要真实匹配训练才能归因。

## 主指标与保护条件建议（尚未批准为实际协议）

先在训练划分冻结 mask 公式和阈值，之后完全相同地用于验证/测试评估：低光 RGB 区域与热结构邻域的交集。低光可用固定 sRGB luminance 阈值；热结构阈值可以用训练 IR 梯度分布固定分位数。邻域宽度应根据 320×240 成像像素固定，并记录面积覆盖。掩码只能由目标图定义，不能根据某个模型的残差/赢家区域选择。

建议以该区域逐帧 RGB MAE 为主、区域 PSNR 和 RGB 梯度 MAE 为辅；同时保留全图 DTG PSNR/SSIM/LPIPS。逐帧与像素汇总不能混报；若有空 mask，记录统一排除数，不能各模型分别挑帧。RGB 梯度 mask 需约定邻域中心及 padding，避免误读为真实几何轮廓误差。由于 mask 用热图定义，名称应为“低光热结构区域”，不称“精确动态物体边界”。

建议正式目标同时要求胜过 DTG 和最强的现有 IR=.1 控制，并在新方法的同损失 uniform/RGB-derived/shuffled 控制中显示 IR 的增益。可预注册区域 MAE 降至少 10%，全图 PSNR 相对现有 IR 控制下降不超过 0.1 dB，LPIPS 不恶化；这些数值是研究设计建议，尚未根据新训练结果调整。若 DTG 在该 mask 上本来很好，应诚实记录并重新定位问题，不能通过查看测试赢家后移动 mask。

独立种子与时间块 paired bootstrap 分开报告：时间块 bootstrap 不是跨种子显著性。官方 test 已有探索性旧模型结果，应承认它并非完全未见；新候选选择只用官方训练内留出的验证集，冻结后再做官方 test 确认。
