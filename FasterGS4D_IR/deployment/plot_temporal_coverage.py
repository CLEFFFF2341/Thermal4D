"""Plot measured temporal coverage and fixed-scale opacity maps from real renders."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]/'reports/thermal_v2'
names=['round5_rgb_s0','round6_local_hermite_s0']
labels=['RGB 4DGS','IR local-Hermite 4DGS']
colors=['#263958','#009f8e']
records=[json.loads((ROOT/n/'temporal_coverage_metrics.json').read_text()) for n in names]
phase=np.arange(64)
counts=np.bincount(np.arange(736)%64,minlength=64)
metadata=json.loads((ROOT.parents[1]/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
times=np.array([round(frame['time']*735) for frame in metadata])
rigs=np.array([int('_right_' in frame['file_path']) for frame in metadata])
summaries={}
for record,name in zip(records,names):
    training=np.array([r['frame'] for r in record['frames'] if r['subset']=='optimization'])
    checked=[r for r in record['frames'] if r['subset']=='validation']
    distances={}
    for row in checked:
        i=row['frame'];eligible=training[rigs[training]==rigs[i]]
        d=int(np.min(abs(times[eligible]-times[i])))
        distances.setdefault(d,[]).append(row)
    mass=np.array(record['temporal_gaussians']['center_opacity_mass_by_phase'])/counts
    hole=(phase>=24)&(phase<32)
    summaries[name]=dict(
        same_camera_nearest_training_time_distance={d:dict(frames=len(rows),
            **{key:float(np.mean([r[key] for r in rows])) for key in ['psnr','center_psnr','center_opacity_mean']})
            for d,rows in sorted(distances.items())},
        temporal_center_mass_per_available_time_hole_to_optimization_ratio=float(mass[hole].mean()/mass[~hole].mean()),
        conditional_color_psnr_delta={s:record['subsets'][s]['normalized_color_psnr']-record['subsets'][s]['psnr']
            for s in ['optimization','validation']})
(ROOT/'temporal_coverage_summary.json').write_text(json.dumps(dict(
    official_test_used=False,summary=summaries,
    caveat='Same-camera distances use actual timestamps and rig names. The final held-out interval has no future training frames; its 6/8-frame groups contain only two views each. No primary split or metric was changed.'),indent=2))
print(json.dumps(summaries,indent=2))
fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
keys=['psnr','center_psnr','center_opacity_mean']
titles=['RGB PSNR (dB)','Center-region RGB PSNR (dB)','Center-region mean accumulated opacity']
for record,label,color in zip(records,labels,colors):
    for ax,key,title in zip(axes.flat,keys,titles):
        ax.plot(phase,[record['by_phase'][str(p)][key] for p in phase],color=color,label=label,lw=1.8)
        ax.set_title(title)
    mass=np.array(record['temporal_gaussians']['center_opacity_mass_by_phase'])/counts
    axes[1,1].plot(phase,mass/mass.mean(),label=label,color=color,lw=1.8)
axes[1,1].set_title('Gaussian-center opacity mass / phase mean\n(not image visibility or rendered opacity)')
for ax in axes.flat:
    ax.axvspan(23.5,31.5,color='#b27a19',alpha=.15)
    ax.set_xlabel('Time index modulo 64; shaded frames were held out')
    ax.set_xlim(0,63);ax.grid(alpha=.2)
axes[0,0].legend(fontsize=10)
fig.suptitle('Fixed 30k checkpoints: temporal diagnostics, one scene / seed',fontsize=15)
fig.savefig(ROOT/'temporal_coverage_curves.png',dpi=150)
fig.savefig(ROOT/'temporal_coverage_curves.svg')
plt.close(fig)

frames=[24,280,664]
fig,axes=plt.subplots(len(frames),5,figsize=(14.8,7.3),constrained_layout=True)
headers=['RGB reference, gamma .55','RGB-only render, gamma .55','RGB-only opacity A',
         'IR model render, gamma .55','IR model opacity A']
for row,index in enumerate(frames):
    gt=np.array(Image.open(ROOT/names[0]/'diagnostics'/f'{index:04d}_0.png'))/255
    gt2=np.array(Image.open(ROOT/names[1]/'diagnostics'/f'{index:04d}_0.png'))/255
    assert np.array_equal(gt,gt2)
    axes[row,0].imshow(gt**.55)
    for n,col in zip(names,[1,3]):
        rgb=np.array(Image.open(ROOT/n/'diagnostics'/f'{index:04d}_1.png'))/255
        opacity=np.array(Image.open(ROOT/n/'temporal_coverage'/f'{index:04d}_opacity.png'))/255
        axes[row,col].imshow(rgb**.55)
        heat=axes[row,col+1].imshow(opacity,vmin=0,vmax=1,cmap='magma')
    for col in range(5):
        axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
        if row==0:
            axes[row,col].set_title(headers[col],fontsize=10)
    axes[row,0].set_ylabel(f'Time {index}',fontsize=11)
fig.colorbar(heat,ax=axes[:,[2,4]],shrink=.8,label='Accumulated opacity A, fixed [0,1]')
fig.suptitle('Actual held-out renders: opacity has no ground-truth mask here',fontsize=14)
fig.savefig(ROOT/'temporal_coverage_maps.jpg',dpi=150,pil_kwargs={'quality':95})
plt.close(fig)
print(ROOT/'temporal_coverage_curves.png')
print(ROOT/'temporal_coverage_maps.jpg')
