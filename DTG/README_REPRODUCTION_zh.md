# DTG HairDryerDark 复现

**已完成**：30,000 步训练、736 对测试帧渲染/评估和最终模型审计。
RGB PSNR **32.4309 dB** / SSIM **0.8934**；热红外 PSNR **31.3170 dB** / SSIM **0.9266**。
详见 [完整结果报告](deployment/RESULTS_zh.md) 和 [最终模型](output/hairdryer_dark_30k_s0/)。

上游：https://github.com/LinLif1869/DTG ，固定提交
`70768baf6e6a3d6e62c5e718f3ea876b5cdbf3ab`。

本目录包含独立源码、数据副本、额外依赖、编译产物、日志和训练输出。
基础 Python/PyTorch 解释器复用旁边 FasterGS4D_IR 的环境，没有向该基础环境安装或覆盖包。
Python 3.11.17 / PyTorch 2.8.0 / CUDA 12.8 / RTX 4090；与上游 Python 3.10 / Torch 2.4.1 / A5000 环境不同。

## 数据与配置

使用本地完整的官方 HairDryerDark 场景，原始数据复制到 `data/HairDryerDark`。
RGB 与热红外各 736 张训练图、736 张测试图；保留原始划分、相机、COLMAP 点云。
原始图像 640×480，官方参数 `-r 2` 训练到 320×240。
不使用另一个工程的 296×216 裁剪数据；初始点云由原 `points3D.bin` 转换，共 14,316 点。
这是单场景训练流程复现，不是全部 12 场景论文表格复现。

正式配置 `arguments/MeetingRoom/HairDryerDark.py` 和其继承的 `default.py` 保持上游原样：
30,000 步、batch 4、双模态损失相加（`dynamic_loss_th=False`）、模态路由四阶段和模态感知增密。
上游先调用 seed 6666，随后 `safe_state` 重置为 **有效 seed 0**；单次训练不代表多 seed 统计。

## 本机执行

在本目录打开 PowerShell：

```powershell
$dtgPython = 'E:\ThermalGS\FasterGS4D_IR\.conda\nerficg\python.exe'
& $dtgPython deployment/run.py deployment/prepare_data.py
& $dtgPython deployment/run.py deployment/preflight.py
& $dtgPython deployment/pipeline.py
```

`pipeline.py` 依次执行正式训练、736 对测试图渲染、RGB/热红外评估、最终检查点审计。
输出为 `output/hairdryer_dark_30k_s0`，已有同名目录时脚本拒绝覆盖。
进度见 `deployment/pipeline_status.json`、`deployment/train.log` 和模型目录下的 TensorBoard 文件。
只有 status 为 `complete` 且 `deployment/results.json` 存在时才表示全部阶段成功。

模型单独重载与评估：

```powershell
& $dtgPython deployment/run.py render.py --model_path output/hairdryer_dark_30k_s0 --configs arguments/MeetingRoom/HairDryerDark.py --iteration 30000 --skip_train --skip_video
& $dtgPython deployment/run.py metrics.py --model_paths output/hairdryer_dark_30k_s0
& $dtgPython deployment/run.py deployment/audit_result.py --model output/hairdryer_dark_30k_s0
```

## 兼容修复与复现边界

1. 上游 `gaussian_renderer/__init__.py` 调用两次标准 `GaussianRasterizer(... shs=...)`，但附带
   `submodules/diff-gaussian-rasterization` 的接口要求 `thermal_shs/color_shs/thermal_opacities`。
   原样运行在第 1 步出现 `unexpected keyword argument 'shs'`，记录在 `deployment/smoke.log`。
   现使用 E-D3DGS 提交 `a68543ed76e6627df2b8ec07a450c4632eb86f94` 中对应的标准光栅器源码，放入 `submodules/standard-gaussian-rasterization`，
   在本工程重新编译。保留上游两次光栅化、各自 opacity 和路由逻辑；原附带源码保留。
   1,549 个文件与该固定上游提交逐一核对（仅允许 Windows CRLF 换行差异），详见 `deployment/source_manifest.json`。
   因存在此上游接口问题，不声称是零改动或逐位一致的官方运行。
2. 用轻量 Python 字典配置加载器替代 MMCV，仅支持本项目使用的 `_base_` 继承和字典合并。
3. Open3D 缺少可选 Dash UI 时使用已加载的原生 `open3d.cpu.pybind`，邻域仍由 KDTreeFlann 计算。
4. 本地可信训练检查点恢复指定 `weights_only=False` 兼容 PyTorch 2.8；不承诺中断续训逐位一致。
5. 正式指标沿用上游 `metrics.py`：LPIPS-VGG/ALEX 输入为 [0,1]、`normalize=False`。
   不能与标准 [-1,1] 输入 LPIPS 数值混用。权重使用真实预训练权重，哈希见 `deployment/environment.json`。

600 步 smoke 使用缩短的阶段切换和增密时间，专门检查四阶段、反向传播、保存与重载；不计入正式结果。
短跑第 600 步仅激活零阶球谐，PLY 默认加载最终三阶；短跑重载对比时对齐为检查点阶数。
首帧/中间帧/末帧的两种模态渲染与检查点重载结果最大绝对误差均为 0。
验证见 `deployment/smoke_validation.json`；正式模型从头训练。
保留上游和第三方许可，适用于非商业研究/评估。
