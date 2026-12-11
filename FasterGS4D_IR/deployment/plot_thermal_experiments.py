"""Plot complete, fixed-protocol RGB reconstruction curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument('--runs',nargs='+',required=True)
p.add_argument('--labels',nargs='+',required=True)
p.add_argument('--out',required=True)
p.add_argument('--title',default='HairDryerDark: 96 held-out temporal views, one seed')
args=p.parse_args()
assert len(args.runs)==len(args.labels)
root=Path(__file__).resolve().parents[1]/'reports/thermal_v2'
traces=[]
for name in args.runs:
    assert (root/name/'complete.json').exists()
    traces.append([json.loads(line) for line in (root/name/'validation.jsonl').read_text().splitlines()])
base={r['step']:r for r in traces[0]}
fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
colors=['#25314f','#009c91','#db8b2e','#a05c9c']
for rows,label,color in zip(traces,args.labels,colors):
    x=np.array([r['step']/1000 for r in rows])
    axes[0,0].plot(x,[r['psnr'] for r in rows],label=label,color=color,lw=1.5)
    axes[0,1].plot(x,[r['dark_mae'] for r in rows],color=color,lw=1.5)
    axes[1,0].plot(x,[r['psnr']-base[r['step']]['psnr'] for r in rows],color=color,lw=1.5)
    axes[1,1].plot(x,[100*(1-r['dark_mae']/base[r['step']]['dark_mae']) for r in rows],color=color,lw=1.5)
titles=['Validation PSNR (dB; higher is better)','Dark MAE (8-bit; lower is better)',
        'PSNR change from same-step RGB (dB)','Dark-MAE reduction from RGB (%)']
for ax,title in zip(axes.flat,titles):
    ax.set_title(title,fontsize=10)
    ax.set_xlabel('Training step (thousands)')
    ax.grid(alpha=.2)
for ax in axes[1]:
    ax.axhline(0,color='#666',lw=.6)
axes[0,0].legend(fontsize=8,frameon=False)
fig.suptitle(args.title,fontsize=12)
fig.savefig(root/(args.out+'.png'),dpi=180)
fig.savefig(root/(args.out+'.svg'))
print(root/(args.out+'.png'))
