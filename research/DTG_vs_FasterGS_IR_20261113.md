# DTG 与 FasterGS4D 红外监督：本地证据对照

核对日期：2026-11-13。只整理本目录已有源码与实测结果，本次没有重新训练或统一评估。

## 是否实现过

**已经实现，并完成过多轮真实 HairDryerDark 训练。**

- 原生训练入口：[Trainer.py](../FasterGS4D_IR/src/Methods/FasterGS4D/Trainer.py)。`THERMAL_WEIGHT>0` 加载配对热图，并对每个 RGB minibatch 的第一张配对视图施加热图损失；投影模式走独立的 `fusion_step`。
- 热外观参数：[Model.py](../FasterGS4D_IR/src/Methods/FasterGS4D/Model.py)。独立 `thermal_dc`，支持静态/四基函数动态外观及增密后的参数传递。
- 热图渲染：[Renderer.py](../FasterGS4D_IR/src/Methods/FasterGS4D/Renderer.py)；预处理及划分检查：[Thermal.py](../FasterGS4D_IR/src/Methods/FasterGS4D/Thermal.py)。
- 30k、IR 权重 0.03 配置：[fastergs4d_hairdryer_ir003.yaml](../FasterGS4D_IR/configs/fastergs4d_hairdryer_ir003.yaml)。另有 dynamic/joint/projected 配置，以及共享特征等研究训练脚本。
- 历史完整训练指标在 `archive/output/FasterGS4D` 和 `archive/reports/thermal_v2`；当前 `FasterGS4D_IR/output` 只找到 30 步迁移 smoke 模型，不能把它称为新目录下重跑完成的 30k 模型。迁移说明也明确大型历史检查点未保留。

## 736 张官方测试图上的 RGB 历史记录

所有行均为 30k、单场景、seed 0；但 **DTG 与 FasterGS 预处理和部分指标实现不同，下表不是公平排名**。
FasterGS 指标文件只保留到 PSNR 两位、SSIM/LPIPS 三位小数，下列差值按这些记录计算。

| 方法 | RGB PSNR ↑ | RGB SSIM ↑ | LPIPS-VGG ↓（原口径） | 相对 FasterGS RGB-only 的 PSNR |
|---|---:|---:|---:|---:|
| DTG 本次复现 | 32.4309 | 0.8934 | 0.2416，未归一化 | 不作因果对照 |
| FasterGS RGB-only | 32.49 | 0.909 | 0.208，标准归一化 | 0 |
| FasterGS + 静态 IR，权重 0.1 | 32.55 | 0.914 | 0.204，标准归一化 | +0.06 dB |
| FasterGS + 静态 IR，权重 0.03 | 32.07 | 0.907 | 0.210，标准归一化 | −0.42 dB |
| FasterGS + dynamic IR | 32.19 | 0.903 | 0.212，标准归一化 | −0.30 dB |
| FasterGS + joint IR | 32.10 | 0.906 | 0.211，标准归一化 | −0.39 dB |
| FasterGS + projected IR | 32.12 | 0.907 | 0.211，标准归一化 | −0.37 dB |

仅作数字相减：DTG 相对 IR=0.03 为 +0.3609 dB，相对 IR=0.1 为 −0.1191 dB，相对 projected 为 +0.3109 dB。
这些差值不能分离方法、预处理和训练协议的贡献。

原始来源：

- [DTG 结果](../DTG/deployment/results.json)
- [FasterGS RGB-only](../archive/output/FasterGS4D/fastergs4d_hairdryer_dark_2026-11-03-15-08-07/test_30000/metrics_8bit.txt)
- [IR=0.1](../archive/output/FasterGS4D/fastergs4d_hairdryer_ir_2026-11-03-19-43-41/test_30000/metrics_8bit.txt)
- [IR=0.03](../archive/output/FasterGS4D/fastergs4d_hairdryer_ir003_2026-11-03-23-16-03/test_30000/metrics_8bit.txt)
- [dynamic/joint/projected 汇总](../archive/reports/hairdryer_fusion_v1/RESULTS.md)

## 为什么不能直接排名

1. **像素与视野不同**：DTG 从原 640×480 图缩至 320×240；FasterGS 使用去畸变并裁边后的 296×216。简单缩放 DTG 渲染不能替代相同相机与像素协议的重新渲染。
2. **LPIPS 不同**：DTG 的 `lpips.LPIPS` 接收 [0,1]，没有 `normalize=True`；FasterGS 的 TorchMetrics VGG 使用 `normalize=True`，转到标准 [-1,1]。不能把 0.2416 与 0.204 当作同口径优劣。
3. **SSIM 不同**：DTG 使用本地卷积实现；FasterGS 的完整测试评估使用 TorchMetrics `StructuralSimilarityIndexMeasure`。边界等实现细节需要统一。
4. **研究验证集不同**：后续 thermal_v2 实验使用原训练侧 736 图中的 640 张优化、96 张时间块验证，不能与 DTG 的 736 张官方测试分数混排。DTG 此次已训练过这 96 张训练侧图，不能拿它们直接充当 DTG 的未见验证集。
5. 本次 DTG 使用了记录在案的光栅器接口兼容修复；不能描述为零改动官方运行。

## 更能判断“红外是否有帮助”的已有受控结果

下表只列各自实验内部的 RGB-only 对照与 IR 分支；不同底座之间不直接排高低。
均为 30k、96 张内部验证图，单场景单 seed。

| 配对实验 | RGB-only PSNR | IR 分支 PSNR | IR 增量 |
|---|---:|---:|---:|
| round6 局部 Hermite 热外观 | 29.2362 | 29.3124 | +0.0762 dB |
| round9 共享 opacity | 29.4223 | 29.4977 | +0.0754 dB |
| round9 私有 opacity | 29.4223 | 29.2792 | −0.1431 dB |
| round10 共享动态特征 | 29.6444 | 29.6366 | −0.0078 dB |
| round11 空间观测映射 + 共享特征 | 29.6444 | 29.5220 | −0.1224 dB |

round10 的暗区 MAE 从 3.1998 增至 3.3761，约恶化 5.51%。
现有记录支持“做过实现和消融，但尚未证实显著、稳定的 RGB 收益”，不支持“红外必然无效”。
项目原筛选门槛为 +0.5 dB 或暗区 MAE 降低 10%，这些分支没有达到该门槛。

来源：[round6](../archive/reports/thermal_v2/round6_final.md)、[round9](../archive/reports/thermal_v2/round9_final.md)、[round10](../archive/reports/thermal_v2/round10_final.md)、[round11](../archive/reports/thermal_v2/round11_final.md)。

## 红外重建自身的指标

- DTG：736 张官方测试热图，PSNR **31.3170 dB**、SSIM **0.9266**、LPIPS-VGG **0.1849**（上游未归一化口径）。
- 找到的 round10 IR 观测结果：96 张内部验证图，PSNR **19.8749 dB**、SSIM **0.7772**；还使用安全裁剪，`crop_padding_xy=[48,40]`。它是伪彩色观测拟合，不是温度误差。
- 在保留的早期 FasterGS 736 图测试输出中，未找到可直接配对的完整热图 PSNR/SSIM/LPIPS 结果文件。虽然存在热图评估脚本，不能将“有脚本”等同于“有已完成同协议结果”。

来源：[round10 观测指标](../archive/reports/thermal_v2/round10_feature_ir_s0/observation_metrics.json)。上述两组不可相减来声称 DTG 领先多少。

要获得公平结论，应固定同一训练/测试划分、相机与预处理、分辨率、图像量化和统一指标脚本，再比较 FasterGS RGB-only、FasterGS+IR 与 DTG；IR 的收益主要看同底座 RGB-only/IR 配对差值。当前历史大模型未在该工程输出目录中保留，可能需要恢复检查点或按统一协议重训。
