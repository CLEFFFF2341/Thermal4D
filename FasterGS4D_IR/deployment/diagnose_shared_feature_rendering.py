"""Frozen-model rendering ablations and optimization-view cross-modal gradients."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Renderer import FasterGS4DRenderer
from Methods.FasterGS4D.Thermal import load_targets
from Optim.Losses.DSSIM import fused_dssim
from train_shared_features import evaluate


class AblatedRenderer:
    def __init__(self,source,mode):
        self.source,self.mode=source,mode

    @torch.no_grad()
    def render_image_inference(self,view,to_chw=False):
        if self.mode=='full':
            return self.source.render_image_inference(view,to_chw)
        image,_=FasterGS4DRenderer.render_image_training(self.source,view,False,view.camera.background_color,thermal=False)
        if self.mode=='no_film':
            features=self.source.latent_image(view)
            decoder=self.source.model.shared_spectral_decoder
            h,_=decoder.features(features)
            image=image+features[5:6]*decoder.rgb(h).tanh().permute(2,0,1)
        else:
            assert self.mode=='sh_only'
        image=image.clamp(0,1)
        return dict(rgb=image if to_chw else image.permute(1,2,0))


def gradient_diagnostic(trainer,views,indices,targets,protocol,count):
    decoder=trainer.model.shared_spectral_decoder
    groups={'features':[trainer.model.gaussians.thermal_dc],
            'shared_encoder':list(decoder.shared.parameters()),'shared_prior':list(decoder.prior.parameters())}
    params=sum(groups.values(),[])
    seed=protocol['arguments']['seed'];weight=protocol['arguments']['thermal_weight']
    px=protocol['arguments']['ir_crop_x'];py=protocol['arguments']['ir_crop_y']
    rows=[]
    trainer.model.train();trainer.loss.train()
    for batch in range(count):
        selected=[]
        for position in range(120000+4*batch,120004+4*batch):
            epoch,offset=divmod(position,len(indices))
            order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(indices))
            selected.append(indices[int(order[offset])])
        rgb_grad=None;rgb_loss=0.
        for frame in selected:
            view=views[frame]
            image,_=trainer.renderer.render_image_training(view,False,view.camera.background_color)
            loss=trainer.loss(image,view.rgb)/4
            values=torch.autograd.grad(loss,params)
            if rgb_grad is None:
                rgb_grad=[v.detach() for v in values]
            else:
                for accumulator,value in zip(rgb_grad,values):
                    accumulator.add_(value)
            rgb_loss+=float(loss.detach())
            del image,loss,values
        view=views[selected[0]]
        image,_=trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
        a=image[:,py:-py,px:-px];b=targets[selected[0],:,py:-py,px:-px].to(image)/255
        loss=.8*(a-b).abs().mean()+.2*fused_dssim(a,b)
        ir_grad=torch.autograd.grad(loss,params)
        assert all(torch.isfinite(g).all() for g in rgb_grad+list(ir_grad))
        statistics={};offset=0
        for name,group in groups.items():
            rgb=rgb_grad[offset:offset+len(group)];ir=ir_grad[offset:offset+len(group)]
            nr=sum(float(g.square().sum()) for g in rgb)**.5
            ni=sum(float(g.square().sum()) for g in ir)**.5
            dot=sum(float((x*y).sum()) for x,y in zip(rgb,ir))
            statistics[name]=dict(rgb_norm=nr,ir_norm=ni,weighted_ir_over_rgb_norm=weight*ni/max(nr,1e-30),
                cosine=dot/max(nr*ni,1e-30),dot_product=dot)
            offset+=len(group)
        rows.append(dict(frames=selected,rgb_loss=rgb_loss,ir_loss=float(loss.detach()),groups=statistics))
        del image,a,b,loss,ir_grad,rgb_grad
    assert all(p.grad is None for p in params)
    return dict(batches=rows,shared_ir_weight=weight,optimizer_step_performed=False,
        sampling='Fixed replay draws 120000 onward from the 640 optimization views; four RGB views and the first paired IR view per batch.',
        scope='Local gradient relationship in a small fixed optimization-view sample. It is not validation-target training, causal proof, or a whole-sequence gradient estimate.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--gradient-batches',type=int,default=4)
    args=parser.parse_args();sys.argv=[sys.argv[0]]
    assert 1<=args.gradient_batches<=16
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    for view in views.values():
        view._rgb.prefetch(to_default_device=True)
    targets=None
    for run in args.runs:
        complete=json.loads((run/'complete.json').read_text())
        protocol=json.loads((run/'protocol.json').read_text())
        assert not protocol['official_test_used']
        trainer=torch.load(run/'prefix.train',weights_only=False)
        assert trainer.model.num_iterations_trained==complete['completed_steps']
        assert len(protocol['training_indices'])==640 and len(protocol['validation_indices'])==96
        assert set(protocol['training_indices']).isdisjoint(protocol['validation_indices'])
        validation=[views[i] for i in protocol['validation_indices']]
        results={}
        for mode in ['full','sh_only','no_film']:
            adapter=SimpleNamespace(model=trainer.model,renderer=AblatedRenderer(trainer.renderer,mode))
            results[mode]=evaluate(adapter,validation)
        saved=json.loads((run/'validation.jsonl').read_text().splitlines()[-1])
        keys=['psnr','ssim','dark_mae','edge_mae','dark_edge_mae','dryer_roi_edge_mae']
        errors={k:abs(results['full'][k]-saved[k]) for k in keys}
        assert max(errors.values())<1e-5,errors
        gradients=None
        if trainer.shared_feature_thermal:
            if targets is None:
                targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
            gradients=gradient_diagnostic(trainer,views,protocol['training_indices'],targets,protocol,args.gradient_batches)
        result=dict(run=str(run),completed_steps=complete['completed_steps'],official_test_used=False,
            frozen_rendering_ablations=results,full_metric_reload_errors=errors,cross_modal_gradients=gradients,
            note='Ablations disable components only at rendering time in the already-trained model. SH-only and no-FiLM outputs are not separately trained controls and cannot isolate the causal benefit of IR. No-FiLM still retains the shared encoder.',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (run/'feature_diagnostics.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(run=str(run),completed_steps=complete['completed_steps'],
            metrics={m:{k:v for k,v in r.items() if k!='frames'} for m,r in results.items()},
            gradient_batches=0 if gradients is None else len(gradients['batches']))),flush=True)
        del trainer,adapter
        gc.collect();torch.cuda.empty_cache()
    Framework.teardown()


if __name__=='__main__':
    main()
