"""Plot the actual validation curves for the completed controlled branches."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]/'reports/thermal_v2'
modes = ['rgb','delayed','aligned','aligned_guard']
labels = ['RGB','Delayed IR','IR + affine','IR + affine + gradient guard']
colors = ['#202a44','#1c9a9a','#e89c39','#9a62ba']
traces = {}
for mode in modes:
    rows = []
    for name in [f'round2_{mode}_s0',f'round2_{mode}_30k_s0']:
        rows += [json.loads(line) for line in (root/name/'validation.jsonl').read_text().splitlines()]
    traces[mode] = rows
fig,axes = plt.subplots(2,2,figsize=(10,6),layout='constrained')
base = {r['step']:r for r in traces['rgb']}
for mode,label,color in zip(modes,labels,colors):
    rows = traces[mode]
    x = np.array([r['step']/1000 for r in rows])
    axes[0,0].plot(x,[r['psnr'] for r in rows],label=label,color=color)
    axes[0,1].plot(x,[r['dark_mae'] for r in rows],color=color)
    axes[1,0].plot(x,[r['psnr']-base[r['step']]['psnr'] for r in rows],color=color)
    axes[1,1].plot(x,[100*(1-r['dark_mae']/base[r['step']]['dark_mae']) for r in rows],color=color)
titles = ['Validation PSNR (higher is better)','Dark MAE, 8-bit (lower is better)',
          'PSNR change from same-step RGB (dB)','Dark-MAE reduction from RGB (%)']
for ax,title in zip(axes.flat,titles):
    ax.set_title(title,fontsize=10)
    ax.set_xlabel('Training step (thousands)')
    ax.grid(alpha=.2)
for ax in axes[1]:
    ax.axhline(0,color='#666666',lw=.6)
axes[0,0].legend(fontsize=8,frameon=False)
fig.suptitle('HairDryerDark / round 2: 96 held-out temporal views, one seed',fontsize=12)
fig.savefig(root/'round2_curves.png',dpi=180)
fig.savefig(root/'round2_curves.svg')
print(root/'round2_curves.png')
