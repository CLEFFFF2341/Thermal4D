# FasterGS4D 红外监督

工程位于 `E:\thermalGS\FasterGS4D_IR`。源码来自 `E:\4D_Gaussian` 的本地工作树，包含 NeRFICG、FasterGS4D 的本地红外实现、CUDA 源码、DTG 训练配置、红外观测算子和 ThermalGaussian 独立解码器。主工程版本为 `a4d4bab`，FasterGS4D 版本为 `3094cc7`。复制文件的 SHA-256、完整提交号和本地 ThermalGaussian 文件记录在 [源码清单](deployment/source_snapshot.json)。

## 在本机运行

独立 Conda 环境位于本工程 `.conda/nerficg`，使用 Python 3.11、PyTorch 2.8.0 和 CUDA 12.8，包含 FasterGS4D 光栅器、MortonEncoding、fused-SSIM 和 simple-knn。LPIPS 所需的 VGG16 缓存也位于本工程中。训练、渲染和评估从此目录执行。

```powershell
Set-Location -LiteralPath 'E:\thermalGS\FasterGS4D_IR'
conda run --no-capture-output -p '.conda\nerficg' python scripts/train.py -c configs/hairdryer_fusion_smoke.yaml
```

上述配置跑 30 步。`configs/fastergs4d_hairdryer_ir003.yaml` 是原 30,000 步、IR 权重 0.03 的配置。新训练的结果写入本工程 `output/`。归档的实验指标仍可从 [实验归档](../archive/README_zh.md) 查阅。

## 数据路径

工程的 `dataset` 是指向 `E:\thermalGS\dataset` 的目录联接，YAML 和训练脚本沿用原有相对路径。

| 配置项 | 实际位置 |
|---|---|
| `DATASET.PATH` | `E:\thermalGS\dataset\dtg_prepared\HairDryerDark` |
| `TRAINING.THERMAL_ROOT` | `E:\thermalGS\dataset\dtg\HairDryerDark\thermal` |
| 训练与测试划分 | 各 736 对 RGB/IR 帧。沿用原划分和 296×216 预处理尺寸。 |

`fastergs4d_coffee_martini.yaml` 和 `fastergs4d_thermalgaussian.yaml` 随源码保留。运行这些实验需要另行提供对应数据。ThermalGaussian 的单场景入口是 `deployment/train_thermalgaussian.py --scene <数据场景目录> --out <输出目录>`。依赖历史检查点、Git 状态和队列记录的旧续训脚本作为实验源码保留。

## 迁移验证

在新目录和新 Conda 环境中完成 30 步 HairDryerDark 红外训练，两次投影更新均通过。新模型已重载并渲染测试帧，保存的训练状态也已读取。RGB/IR 配对、依赖检查和空间观测算子校验见 [验证结果](deployment/alignment-verification.json) 和 [训练日志](deployment/alignment-smoke.log)。
