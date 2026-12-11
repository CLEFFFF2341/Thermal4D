"""Publish measured local results only after completed training/evaluation."""
from pathlib import Path
import json
import hashlib
import re
from plyfile import PlyData

root=Path(__file__).resolve().parents[1]
model=root/'output/hairdryer_dark_native_s6666'
runtime=json.loads((model/'runtime.json').read_text())
metrics=json.loads((model/'metrics_streaming.json').read_text())
validation=json.loads((root/'deployment/validation.json').read_text())
assert metrics['count']==736 and validation['checkpoint_iteration']==30000
assert validation['checkpoint_restore_parameters_and_optimizer']
cloud=model/'point_cloud/iteration_30000/point_cloud.ply'
count=len(PlyData.read(cloud)['vertex'])
text=(root/'deployment/train-native.log').read_text(errors='replace')
assert 'Training complete.' in text
timing=re.search(r'training time: (\d+)h (\d+)m ([\d.]+)sec',text)
seconds=int(timing[1])*3600+int(timing[2])*60+float(timing[3])
artifacts={}
for file in [cloud,cloud.parent/'deformation.pth',model/'chkpnt30000.pth',model/'test/ours_30000/video_rgb.mp4']:
    assert file.exists()
    artifacts[str(file.relative_to(root))]={'bytes':file.stat().st_size,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
result={'status':'completed_local_training_rendering_evaluation','scene':'HairDryerDark',
        'protocol':'E-D3DGS RGB-only adaptation to DTG; not original ECCV table reproduction',
        'iterations':30000,'effective_seed':0,'resolution':[320,240],'batch_size':2,
        'training_views':736,'test_views':736,'gaussians':count,'training_seconds':seconds,
        'runtime':runtime,'metrics':metrics,'validation':validation,'artifacts':artifacts}
(root/'deployment/results.json').write_text(json.dumps(result,indent=2))
report=f'''# E-D3DGS 本机 RGB 基线结果

已完成：30,000步训练、模型重载、全部736测试图渲染、MP4生成、逐帧指标、检查点有限值和恢复检查。

| 项目 | 实测 |
|---|---:|
| 场景 | HairDryerDark |
| 分辨率 | 320×240 |
| 有效随机种子 | 0 |
| RGB PSNR | {metrics['PSNR']:.6f} dB |
| SSIM | {metrics['SSIM']:.6f} |
| LPIPS-VGG，标准[-1,1]输入 | {metrics['LPIPS_VGG_normalized']:.6f} |
| LPIPS-VGG，上游[0,1]输入约定 | {metrics['LPIPS_VGG_upstream_0_1']:.6f} |
| 训练时间，不含数据加载/评估 | {seconds/60:.2f} 分钟 |
| 峰值 allocated / reserved | {runtime['peak_allocated_gib']:.3f} / {runtime['peak_reserved_gib']:.3f} GiB |
| 最终高斯数 | {count} |

原E-D3DGS架构、原CUDA光栅器、原Open3D KDTreeFlann。训练使用提供的RGB相机和全部14,316个稀疏点，
官方交替左右划分保持不变，没有使用测试侧IR。入口seed6666被上游safe_state重设为0，保留原行为。
早期SciPy诊断因邻居同距离排序差异而中止，未作为正式结果；1000步只用于工程检查。

这是DTG数据上的RGB基线适配，不是ECCV原论文完整数据集/指标表的数值复现；没有加入IR监督，
不证明任何IR增益。LPIPS两个输入约定不能混用。正式模型与视频在本地output目录，被Git忽略。
完整参数、原文来源、环境与执行命令见README_REPRODUCTION_zh.md；模型和视频哈希见results.json。
'''
(root/'deployment/RESULTS_zh.md').write_text(report,encoding='utf8')
print(json.dumps({k:result[k] for k in ['status','training_seconds','gaussians','metrics']},indent=2))
