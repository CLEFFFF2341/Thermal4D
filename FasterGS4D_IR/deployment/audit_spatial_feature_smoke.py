"""Real training, gradient and checkpoint checks for spatial feature observation."""
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.SpatialFeatureObservation import SpatialFeatureRenderer


def read(p):return json.loads(p.read_text())


def main():
    root=ROOT/'reports/thermal_v2';run=root/'round11_spatial_feature_smoke_s0'
    reference=root/'round10_feature_ir_verify1200_s0'
    assert read(run/'complete.json')['completed_steps']==1200
    assert read(root/'round11_preflight.json')['checks_passed']
    protocol=read(run/'protocol.json');old=read(reference/'protocol.json')
    for path,digest in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    common=set(old['source_sha256'])&set(protocol['source_sha256'])
    assert all(old['source_sha256'][p]==protocol['source_sha256'][p] for p in common)
    assert protocol['training_indices']==old['training_indices'] and protocol['validation_indices']==old['validation_indices']
    initial=read(run/'initial.json');baseline=read(reference/'initial.json')
    errors={k:abs(v-baseline[k]) for k,v in initial.items() if k!='frames'}
    assert max(errors.values())==0 and initial['frames']==baseline['frames']
    replay=read(run/'sampling_audit.json');assert replay==read(reference/'sampling_audit.json')
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    view=dataset.data['train'][100];assert view.frame_idx in protocol['training_indices']
    target=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')[100].cuda().float()/255
    trainer=torch.load(run/'prefix.train',weights_only=False);trainer.model.eval()
    assert isinstance(trainer.renderer,SpatialFeatureRenderer)
    gs=trainer.model.gaussians;decoder=trainer.model.shared_spectral_decoder
    assert len(gs.spatial_means)>14316 and gs.thermal_dc.shape==(len(gs.spatial_means),4,5)
    group=next(g for g in gs.optimizer.param_groups if g['name']=='thermal_dc')
    assert group['params'][0] is gs.thermal_dc
    for key in ['exp_avg','exp_avg_sq']:
        value=gs.optimizer.state[gs.thermal_dc][key]
        assert value.shape==gs.thermal_dc.shape and torch.isfinite(value).all()
    buffers={n:b for n,b in trainer.model.named_buffers() if n.startswith('spatial_observation_')}
    assert len(buffers)==4 and all(b.dtype==torch.float64 and not b.requires_grad and torch.isfinite(b).all() for b in buffers.values())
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
    assert all(g is not None and torch.isfinite(g).all() and g.norm()>0 for g in gradients[len(forbidden):])
    fd={}
    for (name,param),gradient in [(shared[0],gradients[len(forbidden)]),(shared[-1],gradients[-1])]:
        index=int(gradient.abs().flatten().argmax());flat=param.view(-1)
        analytic=float(gradient.flatten()[index]);before=float(flat[index]);rows=[]
        with torch.no_grad():
            for epsilon in [1e-3,3e-4,1e-4]:
                flat[index]=before+epsilon;plus=float(objective())
                flat[index]=before-epsilon;minus=float(objective());flat[index]=before
                numeric=(plus-minus)/(2*epsilon)
                rows.append(dict(epsilon=epsilon,analytic=analytic,numeric=numeric,
                    relative_error=abs(analytic-numeric)/max(abs(analytic),abs(numeric),1e-10)))
        assert min(r['relative_error'] for r in rows)<.05,(name,rows)
        fd[name]=rows
    checkpoint=torch.load(run/'checkpoint.pt',weights_only=False);loaded=checkpoint['trainer'];loaded.model.eval()
    assert checkpoint['step']==1200 and loaded.shared_feature_warmup_until==1000
    assert loaded.model.spatial_observation_sha256==trainer.model.spatial_observation_sha256
    with torch.no_grad():
        a=trainer.renderer.render_image_inference(view,True)['rgb'];b=loaded.renderer.render_image_inference(view,True)['rgb']
        c=trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)[0]
        d=loaded.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)[0]
        reload_errors=dict(rgb=float((a-b).abs().max()),ir=float((c-d).abs().max()),
            grid=float((trainer.renderer.observation_grid(view)-loaded.renderer.observation_grid(view)).abs().max()))
    assert max(reload_errors.values())==0,reload_errors
    result=dict(checks_passed=True,official_test_used=False,initial_metric_errors=errors,all_initial_frame_rows_identical=True,
        replay_sampling=replay,unchanged_common_source_paths=sorted(common),gaussians_after_growth=len(gs.spatial_means),
        feature_shape=list(gs.thermal_dc.shape),feature_optimizer_shape_and_binding_valid=True,
        spatial_buffers_frozen_float64=True,observation_trainable_parameters=0,
        gradient_norms={name:None if g is None else float(g.norm()) for (name,_),g in zip(named,gradients)},
        finite_differences=fd,atomic_checkpoint_reload_errors=reload_errors,
        absolute_warmup_until=loaded.shared_feature_warmup_until,
        peak_vram_mb=read(run/'complete.json')['peak_allocated_vram_mb'],
        scope='Implementation check at 1200 steps, not a full-budget reconstruction benefit or independent-seed result.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'round11_smoke_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));Framework.teardown()


if __name__=='__main__':
    main()
