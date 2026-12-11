"""Real-CUDA coupling, transport and reload audit for dynamic shared features."""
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
from Methods.FasterGS4D.ResearchTemporalBasis import hermite_values,transport_hermite
from Methods.FasterGS4D.Thermal import load_targets


def read(path):
    return json.loads(path.read_text())


def main():
    root=ROOT/'reports/thermal_v2'
    rgb=root/'round10_feature_rgb_verify1200_s0';ir=root/'round10_feature_ir_verify1200_s0'
    for run in [rgb,ir]:
        assert read(run/'complete.json')['completed_steps']==1200
    manifests=[read(run/'protocol.json') for run in [rgb,ir]]
    assert manifests[0]['source_sha256']==manifests[1]['source_sha256']
    for path,digest in manifests[0]['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    reference=read(root/'round5_rgb_s0/initial.json')
    initial_errors={name:{k:abs(v-reference[k]) for k,v in read(run/'initial.json').items() if k!='frames'}
                    for name,run in [('rgb',rgb),('ir',ir)]}
    assert max(max(e.values()) for e in initial_errors.values())==0
    sampling=[read(run/'sampling_audit.json') for run in [rgb,ir]]
    assert sampling[0]==sampling[1]
    indices=manifests[0]['training_indices'];trace=[]
    for position in range(2000,4800):
        epoch,offset=divmod(position,len(indices))
        order=np.random.default_rng(np.random.SeedSequence([0,epoch])).permutation(len(indices))
        trace.append(indices[order[offset]])
    assert hashlib.sha256(np.asarray(trace,dtype='<i4').tobytes()).hexdigest()==sampling[0]['trace_sha256']

    # Independent five-channel polynomial evaluation checks the split coordinate law.
    gen=torch.Generator(device='cpu').manual_seed(901)
    coefficients=torch.randn((37,4,5),generator=gen,dtype=torch.float64,device='cpu')
    shift=torch.rand((37,1),generator=gen,dtype=torch.float64,device='cpu')-.5
    scale=torch.rand((37,1),generator=gen,dtype=torch.float64,device='cpu')*.5+.5
    child=transport_hermite(coefficients,shift,scale)
    errors=[]
    for t in np.linspace(-1,1,13):
        u=torch.full((37,1),t,dtype=torch.float64,device='cpu')
        a=(coefficients*hermite_values(scale*u+shift)).sum(1)
        b=(child*hermite_values(u)).sum(1)
        errors.append(float((a-b).abs().max()))
    assert max(errors)<1e-12

    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    view=dataset.data['train'][100];assert 100 in indices;view._rgb.prefetch(to_default_device=True)
    target=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')[100].cuda().float()/255
    trainer=torch.load(ir/'prefix.train',weights_only=False);trainer.model.eval()
    gs=trainer.model.gaussians;decoder=trainer.model.shared_spectral_decoder
    assert gs.thermal_dc.shape==(len(gs.spatial_means),4,5)
    assert len(gs.spatial_means)>14316,'Smoke must exercise density growth'
    group=next(g for g in gs.optimizer.param_groups if g['name']=='thermal_dc')
    assert group['params'][0] is gs.thermal_dc
    feature_state=gs.optimizer.state[gs.thermal_dc]
    for k in ['exp_avg','exp_avg_sq']:
        assert feature_state[k].shape==gs.thermal_dc.shape
        assert torch.isfinite(feature_state[k]).all()
    def objective():
        image,_=trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
        return (image[:,40:-40,48:-48]-target[:,40:-40,48:-48]).double().square().mean()
    forbidden=[('spatial_means',gs._spatial_means),('temporal_means',gs._temporal_means),
        ('spatial_scales',gs._spatial_scales),('temporal_scales',gs._temporal_scales),
        ('left_rotations',gs._left_isoclinic_rotations),('right_rotations',gs._right_isoclinic_rotations),
        ('opacity',gs._opacities),('rgb_sh0',gs._sh_coefficients_0),('rgb_sh_rest',gs._sh_coefficients_rest),
        ('rgb_output_weight',decoder.rgb.weight),('film_weight',decoder.film.weight)]
    shared=[('feature_coefficients',gs.thermal_dc),('shared_encoder',decoder.shared[0].weight),
            ('prior_head',decoder.prior[0].weight),('private_ir_bias',decoder.thermal.bias)]
    named=forbidden+shared
    gradients=torch.autograd.grad(objective(),[p for _,p in named],allow_unused=True)
    assert all(g is None for g in gradients[:len(forbidden)])
    assert all(g is not None and g.norm()>0 for g in gradients[len(forbidden):])
    fd={}
    for (name,param),gradient in [(shared[0],gradients[len(forbidden)]),(shared[-1],gradients[-1])]:
        index=int(gradient.abs().flatten().argmax());flat=param.view(-1)
        analytic=float(gradient.flatten()[index]);before=float(flat[index]);rows=[]
        with torch.no_grad():
            for eps in [1e-3,3e-4,1e-4]:
                flat[index]=before+eps;plus=float(objective())
                flat[index]=before-eps;minus=float(objective());flat[index]=before
                numeric=(plus-minus)/(2*eps)
                rows.append(dict(epsilon=eps,analytic=analytic,numeric=numeric,
                    relative_error=abs(analytic-numeric)/max(abs(analytic),abs(numeric),1e-10)))
        assert min(r['relative_error'] for r in rows)<.05,(name,rows)
        fd[name]=rows
    with torch.no_grad():
        render=lambda:trainer.renderer.render_image_inference(view,True)['rgb']
        ir_render=lambda:trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)[0]
        original_rgb,original_ir=render(),ir_render()
        saved=decoder.thermal.bias.clone();decoder.thermal.bias.add_(.1)
        private_changes=dict(rgb=float((render()-original_rgb).abs().max()),ir=float((ir_render()-original_ir).abs().max()))
        decoder.thermal.bias.copy_(saved)
        assert private_changes['rgb']==0 and private_changes['ir']>1e-5
        saved=decoder.prior[0].bias.clone();decoder.prior[0].bias.add_(.1)
        shared_changes=dict(rgb=float((render()-original_rgb).abs().max()),ir=float((ir_render()-original_ir).abs().max()))
        decoder.prior[0].bias.copy_(saved)
        assert shared_changes['rgb']>1e-7 and shared_changes['ir']>1e-5,shared_changes
        checkpoint=torch.load(ir/'checkpoint.pt',weights_only=False)
        reloaded=checkpoint['trainer'];reloaded.model.eval()
        assert checkpoint['step']==1200 and reloaded.shared_feature_warmup_until==1000
        re_rgb=reloaded.renderer.render_image_inference(view,True)['rgb']
        re_ir=reloaded.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)[0]
        reload_errors=dict(rgb=float((re_rgb-original_rgb).abs().max()),ir=float((re_ir-original_ir).abs().max()))
        assert max(reload_errors.values())==0,reload_errors
    result=dict(checks_passed=True,official_test_used=False,audit_frame=100,
        initial_rgb_metric_errors=initial_errors,replay_sampling=sampling[0],
        feature_split_polynomial_max_error=max(errors),gaussians_after_density_growth=len(gs.spatial_means),
        feature_shape=list(gs.thermal_dc.shape),feature_optimizer_shapes_valid=True,
        ir_gradient_norms={n:None if g is None else float(g.norm()) for (n,_),g in zip(named,gradients)},
        finite_differences=fd,private_ir_head_perturbation=private_changes,shared_prior_perturbation=shared_changes,
        atomic_checkpoint_reload_errors=reload_errors,absolute_warmup_until=1000,
        smoke_peak_vram_mb={name:read(run/'complete.json')['peak_allocated_vram_mb'] for name,run in [('rgb',rgb),('ir',ir)]},
        limitations='Implementation/coupling audit, not reconstruction improvement or independent-seed evidence. Shader visibility/order boundaries remain discrete. Smoke timings overlap canonical training.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'round10_implementation_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));Framework.teardown()


if __name__=='__main__':
    main()
