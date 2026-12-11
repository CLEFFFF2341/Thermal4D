"""Diagnostic for unresolved thermal-image bandwidth on a frozen model.

Blur is evaluated only as a forward-observation hypothesis. No RGB output or
training target is changed; no reconstruction benefit is implied.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets

torch.set_num_threads(4)
cv2.setNumThreads(4)
Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
run=ROOT/'reports/thermal_v2/round5_calibrated_palette_s0'
protocol=json.loads((run/'protocol.json').read_text())
dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
views={v.frame_idx:v for v in dataset.data['train']}
targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
trainer=torch.load(run/'prefix.train',weights_only=False)
trainer.model.eval()
px,py=protocol['arguments']['ir_crop_x'],protocol['arguments']['ir_crop_y']
rows=[]
with torch.no_grad():
    for subset,indices in [('optimization',protocol['training_indices'][::7]),('validation',protocol['validation_indices'])]:
        for i in indices:
            v=views[i]
            pred,_=trainer.renderer.render_image_training(v,False,v.camera.background_color,thermal=True)
            image=pred.clamp(0,1).permute(1,2,0).cpu().numpy()
            gt=targets[i].permute(1,2,0).numpy()/255
            for sigma in (0.,.5,1.,1.5,2.,3.,4.):
                blurred=image if sigma==0 else cv2.GaussianBlur(image,(0,0),sigma,borderType=cv2.BORDER_REFLECT)
                error=blurred[py:-py,px:-px]-gt[py:-py,px:-px]
                rows.append(dict(subset=subset,frame=i,sigma=sigma,psnr=float(-10*np.log10(np.mean(error**2))),mae=float(np.abs(error).mean()*255)))
summary=[]
for sigma in (0.,.5,1.,1.5,2.,3.,4.):
    result={'sigma':sigma}
    for subset in ('optimization','validation'):
        selection=[r for r in rows if r['sigma']==sigma and r['subset']==subset]
        result[subset]={metric:float(np.mean([r[metric] for r in selection])) for metric in ('psnr','mae')}
    summary.append(result)
selected=max(summary,key=lambda r:r['optimization']['psnr'])['sigma']
result=dict(run=str(run),official_test_used=False,selection_uses='optimization frames only, every seventh view, both rigs',
            limitation='Post-pseudocolor image blur on a fixed model is a bandwidth diagnostic, not an independently measured optical PSF and not improved RGB reconstruction.',
            selected_sigma=selected,summary=summary,frames=rows)
(ROOT/'reports/thermal_v2/thermal_psf_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'selected_sigma':selected,'summary':summary},indent=2))
Framework.teardown()
