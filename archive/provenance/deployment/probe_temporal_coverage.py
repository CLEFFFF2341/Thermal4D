"""Diagnose temporal gaps with actual accumulated-opacity renders, without training."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.utils import rgb_to_sh0,build_4d_rotation


@torch.no_grad()
def render_constant(gs,view,coefficients,background):
    return diff_rasterize(spatial_means=gs.spatial_means,temporal_means=gs.temporal_means,
        spatial_scales=gs.raw_spatial_scales,temporal_scales=gs.raw_temporal_scales,
        left_isoclinic_rotations=gs.raw_left_isoclinic_rotations,
        right_isoclinic_rotations=gs.raw_right_isoclinic_rotations,opacities=gs.raw_opacities,
        sh_coefficients_0=coefficients,sh_coefficients_rest=gs.sh_coefficients_rest,
        densification_info=torch.empty(0),rasterizer_settings=extract_settings(view,1,background))


def aggregate(rows):
    keys=['psnr','border_psnr','center_psnr','opacity_mean','border_opacity_mean',
        'center_opacity_mean','opacity_below_95_fraction','center_opacity_below_95_fraction',
        'normalized_color_psnr']
    return {key:float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    args=parser.parse_args();sys.argv=[sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    for view in views.values():
        view._rgb.prefetch(to_default_device=True)
    for run in args.runs:
        complete=json.loads((run/'complete.json').read_text())
        assert complete['completed_steps']==30000
        protocol=json.loads((run/'protocol.json').read_text())
        assert protocol['official_test_used'] is False
        train=set(protocol['training_indices']);validation=set(protocol['validation_indices'])
        assert len(train)==640 and len(validation)==96 and train.isdisjoint(validation)
        trainer=torch.load(run/'prefix.train',weights_only=False);trainer.model.eval()
        assert trainer.model.num_iterations_trained==30000
        gs=trainer.model.gaussians
        white=torch.full_like(gs.sh_coefficients_0,rgb_to_sh0(1.))
        zero_bg=gs.spatial_means.new_zeros(3)
        height,width=views[100].camera.height,views[100].camera.width
        y,x=torch.meshgrid(torch.arange(height,device=white.device),torch.arange(width,device=white.device),indexing='ij')
        border=(x<48)|(x>248)|(y<20)|(y>198);center=~border
        rows=[];out=run/'temporal_coverage';out.mkdir(exist_ok=True)
        selected={24,152,280,408,536,664,728}
        with torch.no_grad():
            # White primitives/black background give A; black primitives/white
            # background give T. Verify the interpretation on an optimization view.
            accumulated=render_constant(gs,views[100],white,zero_bg)
            black=torch.full_like(white,rgb_to_sh0(0.))
            transmitted=render_constant(gs,views[100],black,zero_bg+1)
            closure=float((accumulated+transmitted-1).abs().max())
            assert closure<2e-5,closure
            del black,accumulated,transmitted
            for index in sorted(train|validation):
                view=views[index]
                pred=trainer.renderer.render_image_inference(view,True)['rgb']
                gt=view.rgb.mul(255).round()/255
                opacity=render_constant(gs,view,white,zero_bg).mean(0).clamp(0,1)
                error=pred.mul(255).round()/255-gt
                squared=error.square().mean(0)
                psnr=lambda a:float(-10*a.mean().clamp_min(1e-12).log10())
                # Fixed counterfactual only: condition premultiplied color on a
                # ray hit. It is not fitted or adopted as a rendering algorithm.
                conditioned=(pred/opacity.clamp_min(1e-4)[None]).clamp(0,1).mul(255).round()/255
                rows.append(dict(frame=index,phase=index%64,subset='optimization' if index in train else 'validation',
                    psnr=psnr(squared),border_psnr=psnr(squared[border]),center_psnr=psnr(squared[center]),
                    opacity_mean=float(opacity.mean()),border_opacity_mean=float(opacity[border].mean()),
                    center_opacity_mean=float(opacity[center].mean()),opacity_below_95_fraction=float((opacity<.95).float().mean()),
                    center_opacity_below_95_fraction=float((opacity[center]<.95).float().mean()),
                    normalized_color_psnr=psnr((conditioned-gt).square())))
                if index in selected:
                    Image.fromarray(np.uint8(np.round(255*opacity.cpu().numpy()))).save(out/f'{index:04d}_opacity.png')
            # Exact temporal marginal parameters from every Gaussian. The following
            # mass is not visibility/transmittance weighted and is only descriptive.
            mus=[];sigmas=[];weights=[]
            for begin in range(0,len(gs.spatial_means),100000):
                sl=slice(begin,begin+100000)
                rotation=build_4d_rotation(gs.raw_left_isoclinic_rotations[sl],gs.raw_right_isoclinic_rotations[sl])
                variance=torch.cat([gs.raw_spatial_scales[sl],gs.raw_temporal_scales[sl]],1).mul(2).exp()
                sigma=(rotation[:,3].square()*variance).sum(1).sqrt()
                mus.append(gs.temporal_means[sl,0].cpu().numpy());sigmas.append(sigma.cpu().numpy())
                weights.append(gs.raw_opacities[sl,0].sigmoid().cpu().numpy())
            mu=np.concatenate(mus);sigma=np.concatenate(sigmas);weight=np.concatenate(weights)
            valid=(mu>=0)&(mu<=1)&(weight>1/255)
            phase=np.rint(mu[valid]*735).astype(int)%64
            center_mass=np.bincount(phase,weights=weight[valid],minlength=64)
            count=np.bincount(phase,minlength=64)
        subset={s:aggregate([r for r in rows if r['subset']==s]) for s in ['optimization','validation']}
        by_phase={p:aggregate([r for r in rows if r['phase']==p]) for p in range(64)}
        result=dict(run=str(run),completed_steps=30000,official_test_used=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            opacity_complement_train_frame=100,opacity_complement_max_error=closure,
            mask='Fixed border x<48 or x>248 or y<20 or y>198; center is its complement. These are not segmentation masks.',
            normalized_color_counterfactual='I / max(A,1e-4), clipped and rounded, with no fitted parameter. This is an opacity diagnostic, not IR benefit or an adopted model.',
            caveats='Time/scene-content distributions differ by subset and phase. Opacity has no ground-truth target here. Temporal center mass ignores visibility, projected size and occlusion. These correlations do not identify a causal mechanism.',
            subsets=subset,by_phase=by_phase,frames=rows,
            temporal_gaussians=dict(count=len(mu),in_time_range_and_opacity_gt_1over255=int(valid.sum()),
                sigma_frames_quantiles=np.quantile(sigma[valid]*735,[.1,.5,.9]).tolist(),
                center_opacity_mass_by_phase=center_mass.tolist(),center_count_by_phase=count.tolist()))
        existing=json.loads((run/'validation.jsonl').read_text().splitlines()[-1])
        assert abs(subset['validation']['psnr']-existing['psnr'])<1e-5
        (run/'temporal_coverage_metrics.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(run=str(run),subsets=subset,opacity_complement_max_error=closure,
            sigma_frames_quantiles=result['temporal_gaussians']['sigma_frames_quantiles'])),flush=True)
        del trainer,gs,white
        gc.collect();torch.cuda.empty_cache()
    Framework.teardown()


if __name__=='__main__':
    main()
