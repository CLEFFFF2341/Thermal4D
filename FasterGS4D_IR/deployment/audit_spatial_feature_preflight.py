"""Actual-CUDA coordinate, RGB-invariance and inherited-loop preflight."""
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.interpolate import BSpline
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.SharedSpectralFeatures import SharedFeatureBranch,SharedFeatureRenderer
from Methods.FasterGS4D.SpatialFeatureObservation import SpatialFeatureBranch,SpatialFeatureRenderer,install_spatial_operator


def main():
    out=ROOT/'reports/thermal_v2/round11_preflight.json';assert not out.exists()
    before=ast.parse((ROOT/'deployment/train_shared_features.py').read_text())
    after=ast.parse((ROOT/'deployment/train_spatial_shared_features.py').read_text())
    common={}
    for name in ['rng_state','restore_rng','evaluate']:
        a=next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name==name)
        b=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(a)==ast.dump(b),name
        common[name]=hashlib.sha256(ast.dump(a).encode()).hexdigest()
    loops=[]
    for tree in [before,after]:
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        loops.append(next(n for n in main.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='iteration'))
    assert ast.dump(loops[0])==ast.dump(loops[1])
    assert SpatialFeatureBranch.step is SharedFeatureBranch.step
    assert SpatialFeatureBranch.save is SharedFeatureBranch.save
    assert SpatialFeatureRenderer.latent_image is SharedFeatureRenderer.latent_image
    common['iteration_loop']=hashlib.sha256(ast.dump(loops[0]).encode()).hexdigest()

    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    run=ROOT/'reports/thermal_v2/round10_feature_ir_verify1200_s0'
    protocol=json.loads((run/'protocol.json').read_text());indices=set(protocol['training_indices'])
    trainer=torch.load(run/'prefix.train',weights_only=False);trainer.model.eval();original=trainer.renderer
    state_cpu=torch.get_rng_state().clone();state_cuda=torch.cuda.get_rng_state().clone()
    directory=ROOT/'reports/thermal_v2/spatial_observation_v1'
    digest=install_spatial_operator(trainer.model,directory)
    assert torch.equal(state_cpu,torch.get_rng_state()) and torch.equal(state_cuda,torch.cuda.get_rng_state())
    renderer=SpatialFeatureRenderer(trainer.model)
    for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:setattr(renderer,name,getattr(original,name))
    frame_ids=[0,1,64,65,128,129,320,321,512,513,704,705];rgb_errors={}
    with torch.no_grad():
        for frame in frame_ids:
            assert frame in indices
            a=original.render_image_inference(views[frame],True)['rgb']
            b=renderer.render_image_inference(views[frame],True)['rgb']
            rgb_errors[frame]=float((a-b).abs().max())
    assert max(rgb_errors.values())==0,rgb_errors

    data=np.load(directory/'operator.npz');k=6;kt=48
    def knot(n):return np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)]
    yy,xx=np.mgrid[40:176,48:248];xy=np.c_[xx.ravel()+.5,yy.ravel()+.5]
    # Evaluate splines directly, independently of the renderer's design-matrix builder.
    bx=BSpline(knot(k),np.eye(k),3)(xy[:,0]/296)
    by=BSpline(knot(k),np.eye(k),3)(xy[:,1]/216)
    sp=np.einsum('ni,nj->nij',by,bx).reshape(len(xy),k*k)
    S=np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
    identity=S[:2].reshape(6);times=np.arange(736)/735
    ry,rx=torch.meshgrid(torch.arange(216,device='cuda'),torch.arange(296,device='cuda'),indexing='ij')
    ramp=torch.stack([rx,ry,torch.ones_like(rx)])[None].float()
    coordinates={}
    with torch.no_grad():
        for rig in [0,1]:
            example=next(v for v in views.values() if int(trainer.model.thermal_observation_rigs[v.global_frame_idx])==rig)
            af=(BSpline(knot(kt),data[f'rig{rig}_affine_coefficients_float64'],3)(times)+identity).reshape(-1,2,3)@np.linalg.inv(S)
            ct=BSpline(knot(kt),data[f'rig{rig}_residual_coefficients_float64'].reshape(kt,-1),3)(times).reshape(736,k*k,2)
            max_error=0.;minimum_margin=float('inf');outside=0;max_ramp=0.
            for t in range(736):
                view=SimpleNamespace(timestamp=t/735,global_frame_idx=example.global_frame_idx)
                grid=renderer.observation_grid(view)
                mapped=(grid[0,40:-40,48:-48].double()+1)*grid.new_tensor([296,216]).double()/2
                cpu=mapped.cpu().numpy().reshape(-1,2)
                inv=cv2.invertAffineTransform(af[t]);reference=xy@inv[:,:2].T+inv[:,2]+sp@ct[t]
                max_error=max(max_error,float(np.abs(cpu-reference).max()))
                margin=np.minimum(cpu-[.5,.5],[295.5,215.5]-cpu)
                minimum_margin=min(minimum_margin,float(margin.min()));outside+=int(np.any(margin<0,axis=1).sum())
                if t in [0,64,128,256,384,512,640,735]:
                    image=F.grid_sample(ramp,grid,align_corners=False)[0,:,40:-40,48:-48].permute(1,2,0).cpu().numpy().reshape(-1,3)
                    expected=np.c_[reference-.5,np.ones(len(reference))]
                    max_ramp=max(max_ramp,float(np.max(np.abs(image-expected))))
            assert outside==0 and max_error<2e-4 and max_ramp<2e-4
            coordinates[rig]=dict(times=736,points_per_time=len(xy),total_points=736*len(xy),out_of_bounds_points=outside,
                min_rgb_boundary_margin_px=minimum_margin,max_cuda_coordinate_error_px=max_error,max_cuda_grid_sample_ramp_error_px=max_ramp)
            print(json.dumps(dict(rig=rig,grid=coordinates[rig])),flush=True)
    result=dict(checks_passed=True,official_test_used=False,observation_artifact_sha256=digest,
        inherited_core_ast_sha256=common,optimizer_step_inherited=True,latent_renderer_inherited=True,
        install_preserves_torch_rng=True,rgb_same_trained_weights_render_errors=rgb_errors,cuda_coordinate_checks=coordinates,
        observation_buffer_bytes=sum(v.numel()*v.element_size() for n,v in trainer.model.named_buffers() if n.startswith('spatial_observation_')),
        scope='Implementation and fixed observation-operator checks, using synthetic ramp images and optimization-view camera metadata. No new reconstruction quality claim.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),
            ROOT/'deployment/train_spatial_shared_features.py',ROOT/'src/Methods/FasterGS4D/SpatialFeatureObservation.py',
            ROOT/'deployment/train_shared_features.py',ROOT/'src/Methods/FasterGS4D/SharedSpectralFeatures.py',directory/'protocol.json']})
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));Framework.teardown()


if __name__=='__main__':
    main()
