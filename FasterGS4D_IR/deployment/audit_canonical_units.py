"""Independent spline math and real-CUDA coupling/reload checks, training views only."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.interpolate import BSpline

from canonical_thermal_units import (ROOT,CanonicalModel,CanonicalRenderer,parameters,
    restore_gaussians,spline_code)
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets


def load_trainer(checkpoint):
    hidden,optim=parameters()
    gs=restore_gaussians(checkpoint['gaussians'],hidden,optim)
    model=CanonicalModel(gs,checkpoint['step'])
    return SimpleNamespace(model=model,renderer=CanonicalRenderer(model,checkpoint['mode'],checkpoint['observation']))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();sys.argv=[sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    view=dataset.data['train'][100]
    view._rgb.prefetch(to_default_device=True)
    assert not 24<=round(view.timestamp*735)%64<32
    targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
    target=targets[100].cuda().float()/255
    checkpoint=torch.load(args.run/'canonical.pt',weights_only=False)
    assert checkpoint['mode']=='shared_opacity'
    trainer=load_trainer(checkpoint)
    gs=trainer.model.gaussians;renderer=trainer.renderer
    def objective():
        error=renderer.render(view,thermal=True)[0][:,40:-40,48:-48]-target[:,40:-40,48:-48]
        return error.double().square().mean()

    named=[('thermal_bias',gs._deformation.thermal_deform_c[-1].bias),
           ('motion_bias',gs._deformation.pos_deform_c[-1].bias),
           ('shared_time_state',gs._deformation.weight),('canonical_centers',gs._xyz),
           ('canonical_motion_codes',gs._embedding),('rgb_sh',gs._features_dc),
           ('rgb_head',gs._deformation.rgb_deform_c[-1].weight)]
    gradients=torch.autograd.grad(objective(),[p for _,p in named],allow_unused=True)
    result=dict(run=str(args.run),step=checkpoint['step'],gaussians=len(gs._xyz),official_test_used=False,
        frame=100,audit_loss='MSE on train IR safe crop, isolating the renderer adjoint',
        gradient_norms={n:None if g is None else float(g.norm()) for (n,_),g in zip(named,gradients)})
    assert gradients[-1] is None and gradients[-2] is None
    assert all(g is not None and g.norm()>0 for g in gradients[:5])
    result['finite_differences']={}
    for (name,param),gradient in zip(named[:3],gradients[:3]):
        index=int(gradient.abs().flatten().argmax())
        flat=param.view(-1)
        analytic=float(gradient.flatten()[index])
        before=float(flat[index])
        rows=[]
        with torch.no_grad():
            for eps in [e/float(gs._deformation.position_unit) if name=='motion_bias' else e for e in [3e-4,1e-4,3e-5]]:
                flat[index]=before+eps;plus=float(objective())
                flat[index]=before-eps;minus=float(objective())
                flat[index]=before
                fd=(plus-minus)/(2*eps)
                rows.append(dict(epsilon=eps,analytic=analytic,finite_difference=fd,
                    relative_error=abs(fd-analytic)/max(abs(fd),abs(analytic),1e-8)))
        assert min(r['relative_error'] for r in rows)<.05,(name,rows)
        result['finite_differences'][name]=rows

    with torch.no_grad():
        original_rgb=renderer.render_image_inference(view,True)['rgb']
        original_ir=renderer.render(view,thermal=True)[0]
        before=gs._thermal_dc.clone()
        gs._thermal_dc[:,0,0].add_(.1)
        rgb_change=float((renderer.render_image_inference(view,True)['rgb']-original_rgb).abs().max())
        ir_change=float((renderer.render(view,thermal=True)[0]-original_ir).abs().max())
        gs._thermal_dc.copy_(before)
        assert rgb_change==0 and ir_change>1e-5
        result['thermal_only_perturbation']=dict(rgb_max_change=rgb_change,ir_max_change=ir_change)
        second=load_trainer(torch.load(args.run/'canonical.pt',weights_only=False))
        rgb_reload=float((second.renderer.render_image_inference(view,True)['rgb']-original_rgb).abs().max())
        ir_reload=float((second.renderer.render(view,thermal=True)[0]-original_ir).abs().max())
        assert rgb_reload==0 and ir_reload==0
        result['reload_max_error']=dict(rgb=rgb_reload,ir=ir_reload)
        optimizer_steps=[int(v['step']) for v in second.model.gaussians.optimizer.state.values() if 'step' in v]
        result['optimizer_step_range']=[min(optimizer_steps),max(optimizer_steps)]
        result['absolute_thermal_warmup_until']=checkpoint['thermal_warmup_until']

    rng=np.random.default_rng(891)
    weights=rng.normal(size=(74,5))
    times=np.r_[0.,1.,rng.uniform(0,1,100)]
    scipy_spline=BSpline(np.arange(-3,77),np.concatenate([weights[:1],weights,weights[-1:]]),3)
    wt=torch.tensor(weights,dtype=torch.float64,device='cpu')
    calculated=np.stack([spline_code(wt,float(t)).numpy() for t in times])
    error=float(np.max(np.abs(calculated-scipy_spline(times*73))))
    assert error<1e-10
    test_weight=torch.tensor(rng.normal(size=(7,2)),dtype=torch.float64,device='cpu',requires_grad=True)
    test_time=torch.tensor(.413,dtype=torch.float64,device='cpu',requires_grad=True)
    check=torch.autograd.gradcheck(spline_code,(test_weight,test_time))
    assert check
    result['spline_math']=dict(scipy_max_error=error,double_gradcheck=check)
    (args.run/'implementation_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    Framework.teardown()


if __name__=='__main__':
    main()
