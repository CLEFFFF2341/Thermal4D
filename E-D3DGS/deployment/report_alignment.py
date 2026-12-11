"""Summarize both completed fixed-endpoint runs, including non-matching outcomes."""
from pathlib import Path
import json

root=Path(__file__).resolve().parents[1]
old=json.loads((root/'deployment/results.json').read_text())
hair=json.loads((root/'deployment/hairdryer_units30k_s0_v4_results.json').read_text())
native=json.loads((root/'deployment/chicken_paper60k_s0_results.json').read_text())
assert hair['status']==native['status']=='completed'
paper={'Chicken_PSNR':28.75,'Chicken_SSIM':.836,
       'source':'https://arxiv.org/html/2404.03613v5#A2.SS4'}
summary={'v1':old['metrics'],'v4':hair['metrics'],'native_chicken':native['metrics'],
         'hairdryer_delta_psnr':hair['metrics']['PSNR']-old['metrics']['PSNR'],
         'paper_chicken':paper,'chicken_delta_psnr':native['metrics']['PSNR']-28.75,
         'chicken_delta_ssim':native['metrics']['SSIM']-.836,
         'scope':'Single-seed results. DTG adaptation and native benchmark reported separately.'}
(root/'deployment/alignment_comparison.json').write_text(json.dumps(summary,indent=2))
lines=['# 对齐后重训结果','',
       '两项固定终点均已完成训练、重载、全部测试图渲染、LPIPS与有限值检查。',
       '配置、预处理差异与中止诊断见ALIGNMENT_PROTOCOL_zh.md。',
       '', '| 实验 | 步数 | 测试图 | PSNR | SSIM | LPIPS-VGG标准输入 |',
       '|---|---:|---:|---:|---:|---:|']
for label,steps,metric in [('HairDryerDark v1（历史）',30000,old['metrics']),('HairDryerDark v4（单位换算、系数0.1）',30000,hair['metrics']),('原生Chicken（稠密初始化）',60000,native['metrics'])]:
    lines.append(f"| {label} | {steps} | {metric['count']} | {metric['PSNR']:.6f} | {metric['SSIM']:.6f} | {metric['LPIPS_VGG_normalized']:.6f} |")
lines.extend(['',f"HairDryerDark相对历史v1的PSNR变化为 {summary['hairdryer_delta_psnr']:+.6f} dB。",
    '该对照同时改变正则系数与距离单位，不能将差值归因于单一因素；没有因分数改配置或删除负结果。',
    '',f"[原论文表S4]({paper['source']})的Chicken为28.75 dB / SSIM 0.836；本次差值分别为 {summary['chicken_delta_psnr']:+.6f} dB / {summary['chicken_delta_ssim']:+.6f}。",
    '单个种子和单场景不能证明全部原论文数值已经复现；预处理、依赖版本和评估口径差异必须随结果披露。',
    '', 'HairDryerDark仍使用稀疏初始化和官方针孔近似；原生Chicken使用已知位姿COLMAP稠密初始化。',
    '两种数据的分数和耗时不直接混排；当前有其他GPU程序运行，不将耗时差异解释为算法效率提升。',
    '完整参数、运行显存、正则梯度诊断和检查点哈希见对应_results.json。'])
(root/'deployment/ALIGNMENT_RESULTS_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps(summary,indent=2))
