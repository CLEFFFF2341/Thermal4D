# HairDryerDark 统一评估结果

2026-11-13 完成 FasterGS4D 纯 RGB 和 FasterGS4D 加红外监督的两次从头训练，各 30,000 步。三个模型按同一 DTG 指标脚本评估，使用相同的 736 张测试真值和 320×240 分辨率。两组 FasterGS 的模型重载、参数有限值检查和全部测试渲染均已通过。复用已有的 DTG 30,000 步模型渲染，统一评估与原 DTG 结果一致。

## RGB 重建

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| DTG | **32.430893** | 0.893412 | 0.241552 | 0.099562 |
| FasterGS4D 纯 RGB | 31.196186 | 0.893376 | 0.222831 | 0.084598 |
| FasterGS4D + IR 0.1 | 31.533087 | **0.896790** | **0.218367** | **0.082140** |

FasterGS4D 加红外监督后，RGB PSNR 提升 **0.336901 dB**，SSIM 提升 **0.003414**，LPIPS-VGG 降低 **0.004464**。DTG 的 RGB PSNR 比 FasterGS4D + IR 高 **0.897806 dB**，FasterGS4D + IR 的 RGB SSIM 和两项 LPIPS 更优。

## 热红外重建

| 方法 | PSNR ↑ (dB) | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| DTG | **31.316963** | **0.926621** | **0.184923** | **0.066665** |
| FasterGS4D + IR 0.1 | 24.446268 | 0.850543 | 0.266653 | 0.143580 |

DTG 在本次热红外评估的四项指标均领先，PSNR 差值为 **6.870695 dB**。纯 RGB 模型只产生 RGB 渲染。

两个 FasterGS 模型使用与 DTG 相同的 736 对训练帧、原相机投影和 14,316 个初始点。三组均为 seed 0、batch 4 和 30,000 步。FasterGS 两组共享 **150 万高斯容量上限**，这是无上限试跑在约 3,800 步显存满载停滞后采用的项目既有容量设置。IR 组采用历史静态热外观权重 0.1。各方法沿用自己的优化和增密方式。以上为单场景、单种子的结果。LPIPS 使用 DTG 的 [0,1] 输入约定。

| 训练组 | 训练循环 | 最终高斯数 |
|---|---:|---:|
| FasterGS4D 纯 RGB | 7 分 8 秒 | 1,451,508 |
| FasterGS4D + IR | 8 分 9 秒 | 1,453,844 |

- [完整指标 JSON](deployment/comparison.json) · [流程退出状态](deployment/pipeline_status.json) · [数据一致性核验](deployment/data_validation.json)
- [FasterGS4D 纯 RGB 最终检查点](output/FasterGS4D/rgb_2026-11-13-01-02-20/checkpoints/final.pt) · [FasterGS4D + IR 最终检查点](output/FasterGS4D/ir_2026-11-13-01-10-08/checkpoints/final.pt)
- [复现配置和命令](README_zh.md) · [统一评估日志](deployment/compare.log)
