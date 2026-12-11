"""Write a human-readable report from the completed, audited pipeline."""
import datetime
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
status = json.loads((root / 'deployment/pipeline_status.json').read_text())
assert status['state'] == 'complete'
result = json.loads((root / 'deployment/results.json').read_text())
runtime = result['runtime']
time_lines = (root / status['model'] / 'training_time.txt').read_text().splitlines()
train_seconds = float(next(line for line in time_lines if line.startswith('Iteration 30000:')).split(': ')[1].split(' seconds')[0])
rows = []
for modality, label in [('rgb', 'RGB'), ('thermal', '热红外')]:
    metric = result['metrics'][modality]
    rows.append(f"| {label} | {metric['PSNR']:.6f} | {metric['SSIM']:.6f} | {metric['LPIPS_VGG']:.6f} | {metric['LPIPS_ALEX']:.6f} |")
stage_rows = '\n'.join(f"| {s['name']} | {s['returncode']} | {s['seconds']:.2f} |" for s in status['stages'])
stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
report = f'''# DTG HairDryerDark 已完成训练与评估

完成核验时间：{stamp}（Asia/Shanghai）。

使用官方 HairDryerDark 配置从头训练 **30,000 步**，有效 seed 0，batch 4，320×240。
训练集 736 对 RGB/热红外帧；独立测试集 736 对，全部完成渲染与评估。
最终高斯点：**{result['gaussians']:,}**。

## 完整测试集指标

| 模态 | PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-ALEX ↓ |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

沿用上游 `metrics.py`，指标对所有测试帧取算术平均。LPIPS 输入约定为上游的 [0,1]、
`normalize=False`，不能与标准 [-1,1] LPIPS 数值直接混用。VGG/AlexNet 使用真实预训练权重。

## 产物

- [最终模型目录](../output/hairdryer_dark_30k_s0/)
- [第 30,000 步检查点](../output/hairdryer_dark_30k_s0/chkpnt30000.pth)
- [高斯点云](../output/hairdryer_dark_30k_s0/point_cloud/iteration_30000/point_cloud.ply)
- [形变网络](../output/hairdryer_dark_30k_s0/point_cloud/iteration_30000/deformation.pth)
- [全部测试渲染](../output/hairdryer_dark_30k_s0/test/ours_30000/)
- [机器可读结果](results.json)、[训练日志](train.log)、[测试渲染日志](render.log)、[评估日志](metrics.log)
- [环境与权重哈希](environment.json)、[源码清单](source_manifest.json)、[兼容性补丁](upstream_compatibility.patch)

检查点 SHA-256：`{result['checkpoint_sha256']}`。

## 耗时与验证

训练循环耗时 {train_seconds:.2f} 秒（约 {train_seconds/60:.2f} 分钟）；含数据加载的入口耗时 {runtime['wall_seconds_including_loading']:.2f} 秒。
PyTorch 峰值已分配显存 {runtime['peak_allocated_gib']:.3f} GiB，峰值缓存显存 {runtime['peak_reserved_gib']:.3f} GiB；
不含桌面进程、驱动等额外占用。

| 阶段 | 退出码 | 墙钟秒数 |
|---|---:|---:|
{stage_rows}

首次审计在将需要梯度的张量转为 NumPy 时漏写 `detach()`，审计脚本修正后单独重跑通过；
训练、渲染和评估没有重跑，也没有修改模型。原失败日志保留为 `audit-attempt1.log`。

最终检查点迭代数为 30,000，参数与优化器状态全部有限，PLY 所有字段均有限，
点云坐标与检查点完全一致，导出形变网络与检查点逐张量一致。
RGB/热红外各 736 张渲染与对应真值齐全，四项指标全部有限。
最终路由数量（共享 / RGB 专用 / 热红外专用）：{result['routing_counts']}。

600 步预检覆盖四阶段与增密；首、中、末三帧的两种模态在 PLY/网络和检查点重载之间，
最大像素绝对差均为 0。该短跑没有混入正式训练或上述测试指标。

## 复现范围

固定 DTG 上游 `70768baf6e6a3d6e62c5e718f3ea876b5cdbf3ab`。
官方附带光栅器与其 Python 渲染调用接口不匹配，使用固定 E-D3DGS 上游中匹配的标准光栅器，
保留两次光栅化及全部官方训练超参数；详见[复现说明](../README_REPRODUCTION_zh.md)。
本次是 Windows / RTX 4090 上的 **HairDryerDark 单场景流程复现**，不是全部 12 场景或论文表格的数值复现。
基础解释器复用旁边 FasterGS4D_IR 的 Python/PyTorch 环境，额外依赖、源码、数据与输出均在 DTG 目录。
'''
(root / 'deployment/RESULTS_zh.md').write_text(report, encoding='utf-8')
print(root / 'deployment/RESULTS_zh.md')
