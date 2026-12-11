"""Fixed-split, replay-sampled canonical RGB/IR research experiment."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from canonical_thermal_units import (ROOT,REFERENCE,REVISION,RASTERIZER_REVISION,CanonicalModel,CanonicalRenderer,
    create_gaussians,restore_gaussians,parameters,observation_buffers,named_parameters,
    thermal_private,density_step)
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.ResearchSampling import ReplayViewSampler
from Methods.FasterGS4D.Thermal import load_targets
from Optim.Losses.DSSIM import fused_dssim
from train_thermal_field import evaluate,rng_state,restore_rng


def save_checkpoint(out,trainer,hidden,optim,extent,args):
    state=dict(gaussians=trainer.model.gaussians.capture(),hidden=vars(hidden),optim=vars(optim),
        step=trainer.model.num_iterations_trained,extent=extent,mode=args.mode,rng=rng_state(),
        seed=args.seed,reference_revision=REVISION,observation=trainer.renderer.observation,
        thermal_warmup_until=trainer.thermal_warmup_until)
    torch.save(state,out/'checkpoint.tmp.pt')
    (out/'checkpoint.tmp.pt').replace(out/'canonical.pt')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--mode',choices=['rgb','shared_opacity','private_opacity'],default='rgb')
    p.add_argument('--resume',type=Path)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--end',type=int,default=30000)
    p.add_argument('--eval-every',type=int,default=1000)
    p.add_argument('--max-gaussians',type=int,default=200000)
    p.add_argument('--warmup',type=int,default=500)
    p.add_argument('--thermal-weight',type=float,default=.03)
    args=p.parse_args()
    sys.argv=[sys.argv[0]]
    revision=subprocess.check_output(['git','-C',str(REFERENCE),'rev-parse','HEAD'],text=True).strip()
    assert revision==REVISION
    raster_revision=subprocess.check_output(['git','-C',str(ROOT/'resources/GS3D_rasterizer_reference'),'rev-parse','HEAD'],text=True).strip()
    assert raster_revision==RASTERIZER_REVISION
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    Framework.config.GLOBAL.RANDOM_SEED=args.seed
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    original=list(dataset.data['train'])
    validation=[v for v in original if 24<=round(v.timestamp*735)%64<32]
    dataset.data['train']=[v for v in original if not 24<=round(v.timestamp*735)%64<32]
    dataset.data['test']=validation
    dataset.train()
    out=ROOT/'reports/thermal_v2'/args.name
    out.mkdir(parents=True,exist_ok=False)
    hidden,optim=parameters()
    sources=[Path(__file__),ROOT/'deployment/canonical_thermal.py',ROOT/'deployment/canonical_thermal_units.py',
        REFERENCE/'scene/gaussian_model.py',REFERENCE/'scene/deformation.py',
        ROOT/'src/Methods/FasterGS4D/ResearchSampling.py',ROOT/'deployment/train_thermal_field.py',
        ROOT/'reports/thermal_v2/observation_calibration.json',ROOT/'reports/thermal_v2/validation_regions.json',
        ROOT/'reports/thermal_v2/train_only_thermal_palette.npy',ROOT/'configs/fastergs4d_hairdryer_dark.yaml']
    protocol=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        training_indices=[v.frame_idx for v in dataset.data['train']],validation_indices=[v.frame_idx for v in validation],
        official_test_used=False,reference_revision=REVISION,rasterizer_revision=RASTERIZER_REVISION,
        hidden=vars(hidden),optimization=vars(optim),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        note='Unit-normalized canonical backbone on the established 296x216 research split; not an official DTG reproduction. RGB-only and IR arms share initialization, spline representation, capacity and RGB sampling.',
        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if args.resume:
        checkpoint=torch.load(args.resume/'canonical.pt',weights_only=False)
        assert checkpoint['seed']==args.seed and checkpoint['reference_revision']==REVISION
        assert checkpoint['hidden']==vars(hidden) and checkpoint['optim']==vars(optim)
        gs=restore_gaussians(checkpoint['gaussians'],hidden,optim)
        start=checkpoint['step'];extent=checkpoint['extent']
        observation=checkpoint['observation']
        if checkpoint['mode']!='rgb':
            assert checkpoint['mode']==args.mode
        restore_rng(checkpoint['rng'])
        previous_mode=checkpoint['mode']
        warmup_until=checkpoint['thermal_warmup_until'] if previous_mode!='rgb' else start+args.warmup
        del checkpoint
    else:
        gs,extent=create_gaussians(hidden,optim,dataset)
        start=0;observation=None;previous_mode='rgb';warmup_until=args.warmup
    assert args.end>start
    for view in dataset.data['train']+validation:
        view._rgb.prefetch(to_default_device=True)
    targets=None
    if args.mode!='rgb':
        targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
        if observation is None:
            observation=observation_buffers(dataset)
        if previous_mode=='rgb':
            ids=protocol['training_indices']
            mean=(targets[ids].float()/255*torch.tensor([.2126,.7152,.0722],device=targets.device)[None,:,None,None]).sum(1).mean()
            with torch.no_grad():
                gs._thermal_dc.zero_();gs._thermal_rest.zero_()
                gs._thermal_dc[:,0,0]=(mean-.5)/.28209479177387814
                gs._thermal_opacity.copy_(gs._opacity)
    model=CanonicalModel(gs,start)
    renderer=CanonicalRenderer(model,args.mode,observation)
    trainer=SimpleNamespace(model=model,renderer=renderer,thermal_warmup_until=warmup_until)
    sampler=ReplayViewSampler(args.seed,start*4,len(dataset.data['train']))
    (out/'initial.json').write_text(json.dumps(evaluate(trainer,validation),indent=2))
    started=time.monotonic()
    for iteration in range(start,args.end):
        step=iteration+1
        gs.update_learning_rate(step)
        if step%1000==0:
            gs.oneupSHdegree()
        rgb_loss=0.
        for sample in range(4):
            view=sampler.get(dataset=dataset)['view']
            if sample==0:
                first_view=view
            image,screen,radii=renderer.render(view)
            loss=(.8*(image-view.rgb).abs().mean()+.2*fused_dssim(image,view.rgb))/4
            loss.backward();rgb_loss+=float(loss.detach())
            if step<20000:
                with torch.no_grad():
                    # Undo batch averaging before the density decision. Only
                    # RGB screen gradients can allocate model capacity.
                    visible=radii>0
                    gs.add_densification_stats(screen.grad*4,visible)
            del image,screen,radii,loss
        ir_loss=None;gradient_audit={}
        if targets is not None:
            image,_,_=renderer.render(first_view,thermal=True)
            target=targets[first_view.frame_idx].to(image)/255
            a,b=image[:,40:-40,48:-48],target[:,40:-40,48:-48]
            loss=.8*(a-b).abs().mean()+.2*fused_dssim(a,b)
            names,params=zip(*named_parameters(gs))
            gradients=torch.autograd.grad(loss,params,allow_unused=True)
            allow_shared=iteration>=warmup_until
            for name,param,gradient in zip(names,params,gradients):
                if gradient is None:
                    continue
                private=thermal_private(name)
                if not private and not allow_shared:
                    continue
                weight=1. if private else args.thermal_weight
                if step%100==0 and name in ('xyz','embedding','opacity','deformation.weight'):
                    rgb_grad=param.grad if param.grad is not None else torch.zeros_like(param)
                    rn=rgb_grad.norm();tn=gradient.norm()
                    gradient_audit[name]=dict(rgb_norm=float(rn),thermal_norm=float(tn),
                        cosine=float((rgb_grad*gradient).sum()/(rn*tn).clamp_min(1e-20)))
                if param.grad is None:
                    param.grad=weight*gradient
                else:
                    param.grad.add_(gradient,alpha=weight)
            ir_loss=float(loss.detach())
            del gradients,params,names,loss,image,a,b,target
        gs.optimizer.step();gs.optimizer.zero_grad(set_to_none=True)
        if 500<step<20000 and step%100==0:
            density_step(gs,extent,args.max_gaussians)
        model.num_iterations_trained=step
        if step%100==0:
            record=dict(step=step,rgb_loss=rgb_loss,ir_loss=ir_loss,gaussians=len(gs._xyz),
                elapsed=time.monotonic()-started,gradient_audit=gradient_audit)
            with (out/'training.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            if step%200==0:
                print(json.dumps({k:v for k,v in record.items() if k!='gradient_audit'}),flush=True)
        if step%args.eval_every==0 or step==args.end:
            result=evaluate(trainer,validation)
            result.update(step=step,elapsed=time.monotonic()-started)
            with (out/'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(result)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k!='frames'}),flush=True)
        if step%5000==0 or step==args.end:
            save_checkpoint(out,trainer,hidden,optim,extent,args)
    assert sampler.position==args.end*4
    (out/'sampling_audit.json').write_text(json.dumps(dict(draws=len(sampler.trace),start_position=sampler.start_position,
        end_position=sampler.position,trace_sha256=hashlib.sha256(np.asarray(sampler.trace,dtype='<i4').tobytes()).hexdigest(),
        first_16=sampler.trace[:16],last_16=sampler.trace[-16:]),indent=2))
    (out/'complete.json').write_text(json.dumps(dict(completed_steps=args.end,elapsed=time.monotonic()-started)))
    Framework.teardown()


if __name__=='__main__':
    main()
