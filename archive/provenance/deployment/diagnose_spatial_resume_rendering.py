"""Investigate a one-view resume metric discrepancy without optimizer steps."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.SpatialFeatureObservation import SpatialFeatureBranch
from Methods.FasterGS4D.Renderer import FasterGS4DRenderer
from train_spatial_shared_features import evaluate


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state(trainer):
    return {k:digest(v) for k,v in trainer.model.state_dict().items()}


def difference(a,b):
    keys=['psnr','ssim','dark_mae','edge_mae','dark_edge_mae','dryer_roi_edge_mae']
    return dict(metrics={k:b[k]-a[k] for k in keys},
        changed_frames=[x['frame'] for x,y in zip(a['frames'],b['frames']) if x!=y],
        max_frame_psnr_difference=max(abs(x['psnr']-y['psnr']) for x,y in zip(a['frames'],b['frames'])))


def main():
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    root=ROOT/'reports/thermal_v2';run=root/'round11_spatial_feature_smoke_s0'
    after=root/'round11_spatial_feature_resume1250_s0';out=root/'round11_resume_rendering_diagnostic'
    out.mkdir(exist_ok=False)
    old=json.loads((run/'validation.jsonl').read_text().splitlines()[-1])
    resumed=json.loads((after/'initial.json').read_text())
    result=dict(official_test_used=False,optimizer_steps=0,original_strict_check_passed=False,
        historical_resume_difference=difference(old,resumed),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'result.json').write_text(json.dumps(result,indent=2))
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    validation=[v for v in dataset.data['train'] if 24<=round(v.timestamp*735)%64<32]
    dataset.data['train']=[v for v in dataset.data['train'] if v not in validation]
    dataset.data['test']=validation
    for view in dataset.data['train']+validation:view._rgb.prefetch(to_default_device=True)
    trainer=torch.load(run/'checkpoint.pt',weights_only=False)['trainer']
    prefix=torch.load(run/'prefix.train',weights_only=False)
    initial_state=state(trainer)
    assert initial_state==state(prefix)
    result['checkpoint_and_prefix_all_state_tensors_identical']=True
    result['state_tensor_count']=len(initial_state)
    result['evaluations']={}
    for label,instance in [('checkpoint',trainer),('prefix',prefix)]:
        for repeat in range(2):
            metrics=evaluate(instance,validation)
            key=f'{label}_{repeat}'
            (out/f'{key}.json').write_text(json.dumps(metrics,indent=2))
            result['evaluations'][key]=dict(vs_training_final=difference(old,metrics),vs_resume_initial=difference(resumed,metrics))
    protocol=json.loads((run/'protocol.json').read_text())
    args=argparse.Namespace(**protocol['arguments']);args.observation_directory=Path(args.observation_directory)
    trainer.output_directory=out
    SpatialFeatureBranch(trainer,dataset,args,1200)
    assert initial_state==state(trainer)
    result['branch_reinstallation_all_state_tensors_identical']=True
    metrics=evaluate(trainer,validation)
    (out/'reinstalled.json').write_text(json.dumps(metrics,indent=2))
    result['evaluations']['reinstalled']=dict(vs_training_final=difference(old,metrics),vs_resume_initial=difference(resumed,metrics))
    view=next(v for v in validation if v.frame_idx==221)
    trainer.model.eval();result['fixed_view_repeats']={}
    base=FasterGS4DRenderer(trainer.model)
    with torch.no_grad():
        for label,render in [
            ('full_rgb',lambda:trainer.renderer.render_image_inference(view,True)['rgb']),
            ('sh_base',lambda:base.render_image_training(view,False,view.camera.background_color)[0]),
            ('latent_features',lambda:trainer.renderer.latent_image(view))]:
            first=render().clone();rows=[]
            for repeat in range(40):
                image=render()
                rows.append(dict(repeat=repeat,sha256=digest(image),max_abs_difference=float((image-first).abs().max()),
                    mean_abs_difference=float((image-first).abs().mean())))
            result['fixed_view_repeats'][label]=dict(reference_sha256=digest(first),
                distinct_hashes=len(set([digest(first)]+[r['sha256'] for r in rows])),rows=rows)
    assert initial_state==state(trainer)
    result['no_model_state_changes']=True
    result['scope']='Checks state restoration and repeated frozen rendering. Does not prove uninterrupted CUDA training bitwise reproducibility.'
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='fixed_view_repeats'},indent=2))
    print(json.dumps({k:{'distinct_hashes':v['distinct_hashes'],'max_abs_difference':max(r['max_abs_difference'] for r in v['rows'])} for k,v in result['fixed_view_repeats'].items()}))
    Framework.teardown()


if __name__=='__main__':main()
