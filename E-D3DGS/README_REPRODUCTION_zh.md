# E-D3DGS Windows / RTX4090 复现

上游：[JeongminB/E-D3DGS](https://github.com/JeongminB/E-D3DGS)，固定
`a68543ed76e6627df2b8ec07a450c4632eb86f94`；保留原论文README及LICENSE.md。

本工程复现E-D3DGS训练/保存/渲染/评估流程，在DTG HairDryerDark上建立RGB基线：
736训练图、736测试图、320×240、30k步、batch2。**这不是原ECCV论文数据与表格的数值复现，
不代表IR收益或超过DTG。** 原HyperNeRF/N3V/Technicolor配置仍保留在arguments中。

## 环境

Windows、RTX4090、CUDA Toolkit12.8.61、MSVC2022、Python3.11.17、Torch2.8.0/cu128。
复用已有基础PyTorch环境，新增依赖与编译产物隔离在`.runtime`；未覆盖旧项目。
完整基础包版本在`deployment/base_versions.json`，源码版本锁在`deployment/dependency_sources.json`。

正常网络下可用独立Python3.11环境安装官方Torch2.8/cu128及`requirements-windows.txt`。
本机PyPI代理返回403，使用以下官方GitHub源码/wheel回退路径：

```powershell
$py = 'E:\4D_Gaussian\.conda\nerficg\python.exe' # 换成自己的兼容环境
& $py deployment/bootstrap_sources.py
./deployment/build_windows.ps1 -PythonExe $py
```

需安装FFmpeg，并用`IMAGEIO_FFMPEG_EXE`环境变量指定；也可写入忽略的
`.runtime/local_paths.json`。LPIPS使用原始ImageNet VGG16权重，缓存位置为
`.runtime/torch/hub/checkpoints/vgg16-397923af.pth`；本机权重来源/哈希见deployment。

## 数据与执行

[DTG数据入口](https://github.com/LinLif1869/DTG)。默认原始RGB位置为本仓库旁
`../dataset/dtg/HairDryerDark/rgb`。准备程序复制官方2x图像、相机及原始划分，将提供的
COLMAP稀疏点转换为PLY，14,316点全部保留，不随机补点、不裁剪。
全序列SfM初始化是已知条件，不能声称仅用训练图恢复点云/相机。

```powershell
& $py deployment/run.py deployment/prepare_hairdryer.py
& $py deployment/run.py train.py -s data/HairDryerDark --configs arguments/hypernerf/hairdryer_smoke.py --model_path output/hairdryer_smoke -r 1 --save_iterations 1000 --checkpoint_iterations 1000
& $py deployment/run.py train.py -s data/HairDryerDark --configs arguments/hypernerf/hairdryer_dark.py --model_path output/hairdryer_dark_native_s6666 -r 1 --save_iterations 30000 --checkpoint_iterations 30000
& $py deployment/run.py render.py --model_path output/hairdryer_dark_native_s6666 --configs arguments/hypernerf/hairdryer_dark.py --skip_train --skip_video
& $py deployment/run.py deployment/evaluate_streaming.py --model output/hairdryer_dark_native_s6666
& $py deployment/run.py deployment/validate_local.py
```

`--skip_video`跳过额外螺旋视角，测试序列仍生成MP4。上游入口先setup_seed(6666)，随后
safe_state将Python/NumPy/Torch种子重置为0。因此虽然目录标签为s6666，**有效种子是0**。
这不是多seed统计，GPU原子操作也不保证逐位确定。

## 改动与验证边界

- 两个原始CUDA扩展重新编译，算法源码未改。
- 轻量配置读取替代MMCV，仅支持本仓库使用的Python字典、`_base_`继承与递归合并；24个配置可加载，不声称支持完整MMCV语法。
- 缺Dash等UI依赖时，使用Open3D已初始化的原始native core，正式训练保持KDTreeFlann。早期SciPy诊断有等距离排序差异，已放弃并中止，未纳入正式结果。
- 启动器补Conda DLL目录，解决LPIPS/cuDNN加载。
- 修复上游capture/restore字段顺序与形变state_dict恢复。PyTorch2.8训练恢复仅对本地可信检查点使用weights_only=False；不承诺恢复未保存的RNG/采样器逐步轨迹。
- 流式评估使用原PSNR/SSIM函数；LPIPS-VGG同时报告标准[-1,1]和上游[0,1]输入约定。禁止混用；未使用随机权重。

正式完成依据为`deployment/RESULTS_zh.md`和`deployment/results.json`。
数据、权重、模型、图像/视频、下载缓存、登录信息不进Git；源码、配置、命令、环境及指标进入仓库。
此分支只含RGB基线，没有新增IR监督。遵守上游非商业研究/评估许可和第三方各自许可证。
