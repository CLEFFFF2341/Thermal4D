# HairDryerDark 统一协议对比

两组 FasterGS4D 训练及三组统一评估均已完成，见 [结果报告](RESULTS_zh.md)。

本目录保存两组 FasterGS4D 重训的源码、配置、数据、检查点和统一评估结果。DTG 使用已有的 30,000 步模型和测试渲染。

两组 FasterGS4D 从同一个 DTG 初始点云开始，训练各 30,000 步，batch 4，seed 0。RGB 组关闭热图损失，IR 组采用历史 FasterGS4D 静态热外观配置的权重 0.1。两组使用同一份训练帧清单和相机设置，优化器和增密配置相同。DTG 保留其自身的模型、损失、采样和增密实现。

无容量上限的首次 RGB 试跑在约 3,800 步显存满载时停滞。两组正式 FasterGS4D 运行均采用项目已有的 150 万高斯容量约束，并从头训练。触及容量时优先保留梯度得分最高的增密候选，按原逻辑执行剪枝。首次试跑日志在 `deployment/train_rgb_uncapped_stalled.log`。

数据来自 DTG 复现使用的原始 HairDryerDark 文件。沿用 DTG 的 736 对训练帧与 736 对测试帧，读取 640×480 原图并使用同样的 PIL resize 生成 320×240 图像。RGB 和热红外使用同一 RGB 相机位姿及针孔投影，时间坐标沿用 DTG 的 warp ID / 736。初始点云为 DTG 输入 PLY 的副本。两种模态的全部测试真值均与现有 DTG 渲染目录中的真值逐像素核对。

评估对三个模型使用同一个 DTG 指标脚本和相同的 8-bit 测试真值，按帧平均 PSNR、SSIM、LPIPS-VGG 和 LPIPS-Alex。LPIPS 沿用 DTG 的 [0,1] 输入且不额外归一化。纯 RGB 组只评估 RGB。所有结果都是同一个场景和种子的观测。

在 PowerShell 中运行以下命令，复用相邻 FasterGS4D_IR 的 CUDA/PyTorch 环境和相邻 DTG 的评估依赖。

```powershell
Set-Location E:/ThermalGS/FasterGS4D_DTG_Aligned
$python = '../FasterGS4D_IR/.conda/nerficg/python.exe'
& $python -B deployment/prepare.py
& $python -B -u deployment/pipeline.py --smoke
& $python -B -u deployment/pipeline.py
```

进度见 [pipeline_status.json](deployment/pipeline_status.json)。两组模型目录记录于 [RGB 运行记录](deployment/rgb_run.json) 与 [IR 运行记录](deployment/ir_run.json)。统一指标见 [comparison.json](deployment/comparison.json)，数据核验见 [data_validation.json](deployment/data_validation.json)。
