"""Plot saved per-frame IR-only diagnostic metrics without loading a model."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'reports/thermal_v2/ir_shared_feature_private_opacity_reviewed2000_20261106'
OUT=ROOT/'reports/thermal_v2/ir_shared_feature_private_opacity_reviewed2000_changes_20261106.png'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
a,b=read(RUN/'initial_metrics.json'),read(RUN/'final_metrics.json')
fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,constrained_layout=True)
for subset,color,label,size in [('fit','#8e9aa7','Fit (544)',10),('check','#cf5c23','Internal check (96)',21)]:
    ra,rb=a[subset]['frame_rows'],b[subset]['frame_rows']
    assert [r['frame'] for r in ra]==[r['frame'] for r in rb]
    frames=np.array([r['frame'] for r in ra])
    psnr=np.array([y['psnr']-x['psnr'] for x,y in zip(ra,rb)])
    loss=np.array([.8*(y['mae']-x['mae'])/255-.2*(y['ssim']-x['ssim']) for x,y in zip(ra,rb)])
    axes[0].scatter(frames,psnr,s=size,c=color,label=label,alpha=.85)
    axes[1].scatter(frames,loss,s=size,c=color,label=label,alpha=.85)
for ax in axes:
    ax.axhline(0,color='#28313e',lw=1)
    ax.grid(alpha=.15)
    for edge in range(0,736,64): ax.axvspan(edge,edge+7,color='#cf5c23',alpha=.06)
axes[0].set_ylabel('IR PSNR change (dB)\nHigher is better')
axes[1].set_ylabel('Derived IR loss change\nLower is better')
axes[1].set_xlabel('Original training-frame index (no main validation or official test)')
axes[0].legend(loc='lower right')
fig.suptitle('Frozen R10 + private IR opacity: 2,000 updates\nInternal check was held out only from this new-parameter fit',fontsize=13)
fig.savefig(OUT,dpi=160)
plt.close(fig)
print(json.dumps(dict(output=str(OUT),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Saved continuous IR metrics only; derived loss is 0.8 MAE/255 + 0.2 (1-SSIM).')))
