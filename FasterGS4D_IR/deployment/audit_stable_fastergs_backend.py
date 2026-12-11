"""Independent ordering, alpha-compositing, gradient and frozen-model checks."""
import contextlib
import hashlib
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'.conda/stable4d_extra'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize as original, RasterizerSettings
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.utils import rgb_to_sh0
from StableFasterGS4DCudaBackend.torch_bindings.rasterization import diff_rasterize as stable
from StableFasterGS4DCudaBackend import _C as stable_native
from FasterGS4DCudaBackend import _C as original_native


def sha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def tensors(n,tied=False):
    means=torch.zeros(n,3,device='cuda')
    means[:,2]=2. if tied else torch.linspace(1.5,2.5,n,device='cuda')
    if not tied:
        means[:,0]=torch.linspace(-.2,.2,n,device='cuda')
        means[:,1]=torch.sin(torch.arange(n,device='cuda'))*.12
    colors=torch.stack([torch.linspace(.1,.8,n,device='cuda'),torch.linspace(.8,.2,n,device='cuda'),torch.full((n,),.3,device='cuda')],dim=1)
    quat=torch.zeros(n,4,device='cuda');quat[:,0]=1
    opacity=torch.full((n,1),.025 if tied else .3,device='cuda').logit()
    arrays=[means,torch.full((n,1),.5,device='cuda'),torch.full((n,3),.12,device='cuda').log(),
        torch.full((n,1),.3,device='cuda').log(),quat.clone(),quat.clone(),opacity,
        rgb_to_sh0(colors)[:,None].contiguous(),torch.zeros(n,15,3,device='cuda')]
    return [a.detach().requires_grad_() for a in arrays],colors


def settings():
    return RasterizerSettings(torch.eye(4,device='cuda'),torch.zeros(3,device='cuda'),torch.zeros(3,device='cuda'),
        1,64,48,45.,45.,32.5,24.5,.01,100.,.5)


def render(renderer,params,view):
    return renderer(*params,torch.empty(0),view)


def synthetic_checks():
    params,_=tensors(12);view=settings()
    weight=torch.linspace(.3,1.2,3*48*64,device='cuda').reshape(3,48,64)
    images=[];gradients=[]
    for renderer in [original,stable]:
        image=render(renderer,params,view);images.append(image.detach())
        objective=(image.double()*weight).square().mean()
        gradients.append(torch.autograd.grad(objective,params))
    image_error=float((images[0]-images[1]).abs().max())
    assert image_error<1e-6,image_error
    gradient_errors=[]
    for a,b in zip(*gradients):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        relative=float((a-b).norm()/torch.maximum(a.norm(),b.norm()).clamp_min(1e-10))
        assert relative<1e-3,relative
        gradient_errors.append(relative)
    fd={}
    for name,j in [('spatial_mean',0),('color_sh0',7)]:
        param=params[j];g=gradients[1][j]
        index=int(g.abs().flatten().argmax());flat=param.view(-1);value=float(flat[index]);analytic=float(g.flatten()[index]);rows=[]
        with torch.no_grad():
            for eps in [1e-3,3e-4,1e-4]:
                flat[index]=value+eps;plus=float((render(stable,params,view).double()*weight).square().mean())
                flat[index]=value-eps;minus=float((render(stable,params,view).double()*weight).square().mean());flat[index]=value
                numeric=(plus-minus)/(2*eps)
                rows.append(dict(epsilon=eps,analytic=analytic,numeric=numeric,relative_error=abs(analytic-numeric)/max(abs(analytic),abs(numeric),1e-10)))
        assert min(r['relative_error'] for r in rows)<.03,(name,rows)
        fd[name]=rows
    params,colors=tensors(40,tied=True)
    with torch.no_grad():
        alpha=params[6].sigmoid()[:,0]
        transmittance=torch.cat([alpha.new_ones(1),(1-alpha).cumprod(0)[:-1]])
        expected=(colors*(alpha*transmittance)[:,None]).sum(0)
        hashes=[];max_error=0.
        for _ in range(40):
            image=render(stable,params,view)
            max_error=max(max_error,float((image[:,24,32]-expected).abs().max()))
            hashes.append(sha(image))
        assert len(set(hashes))==1 and max_error<1e-6,(len(set(hashes)),max_error)
    return dict(unique_depth_forward_max_error=image_error,unique_depth_gradient_relative_errors=gradient_errors,
        finite_differences=fd,equal_depth_40_primitive_compositing_error=max_error,
        equal_depth_repeat_image_hash_count=len(set(hashes)),backward_bitwise_determinism_claimed=False)


def take(blob,offset,count,dtype):
    offset=(offset+127)//128*128
    a=np.frombuffer(blob,dtype=dtype,count=count,offset=offset).copy()
    return a,offset+a.nbytes


def native_order(native,params,view,stable_keys):
    output=native.forward(*params,*view.as_tuple())
    image,p,_,instances,_,ni,_,selector=output
    p=p.cpu().numpy().tobytes();b=instances.cpu().numpy().tobytes();n=len(params[0])
    nv=int(np.frombuffer(p,dtype='<u4',count=1,offset=len(p)-132)[0])
    assert int(np.frombuffer(p,dtype='<u4',count=1,offset=len(p)-4)[0])==ni
    depth0,offset=take(p,0,n,'<u8' if stable_keys else '<u4')
    _,offset=take(p,offset,n,'<u8' if stable_keys else '<u4')
    index0,offset=take(p,offset,n,'<u4')
    ids=index0[:nv];keys=depth0[:nv]
    assert len(np.unique(ids))==nv and ids.max()<n
    if stable_keys:
        assert np.array_equal(keys&np.uint64(0xffffffff),ids)
        keys=(keys>>32).astype(np.uint32)
    depth=np.zeros(n,dtype=np.uint32);depth[ids]=keys
    offset=0;tile=[];index=[]
    for _ in range(2):a,offset=take(b,offset,ni,'<u2');tile.append(a)
    for _ in range(2):a,offset=take(b,offset,ni,'<u4');index.append(a)
    order=index[selector];tile=tile[selector];dep=depth[order]
    same=tile[1:]==tile[:-1];ties=same&(dep[1:]==dep[:-1])
    assert np.all(tile[1:]>=tile[:-1]) and np.all(dep[1:][same]>=dep[:-1][same])
    if stable_keys:assert np.all(order[1:][ties]>order[:-1][ties])
    return dict(image=image.detach(),depth=depth,order=order,tile=tile,visible=nv,instances=ni,ties=int(ties.sum()))


@contextlib.contextmanager
def shared_renderer_backend(renderer):
    modules=[importlib.import_module('Methods.FasterGS4D.Renderer'),importlib.import_module('Methods.FasterGS4D.SharedSpectralFeatures')]
    previous=[m.diff_rasterize for m in modules]
    try:
        for m in modules:m.diff_rasterize=renderer
        yield
    finally:
        for m,f in zip(modules,previous):m.diff_rasterize=f


def actual_checkpoint_checks(dataset):
    trainer=torch.load(ROOT/'reports/thermal_v2/round11_spatial_feature_smoke_s0/checkpoint.pt',weights_only=False)['trainer']
    trainer.model.eval();before={k:sha(v) for k,v in trainer.model.state_dict().items()}
    result={'full_rgb_repeats':{}}
    with torch.no_grad():
        for label,renderer in [('original',original),('stable',stable)]:
            with shared_renderer_backend(renderer):
                rows={}
                for frame in [100,221]:
                    view=dataset.data['train'][frame];first=trainer.renderer.render_image_inference(view,True)['rgb'].clone();hashes=[sha(first)];maximum=0.
                    for _ in range(40):
                        image=trainer.renderer.render_image_inference(view,True)['rgb'];hashes.append(sha(image));maximum=max(maximum,float((image-first).abs().max()))
                    rows[str(frame)]=dict(distinct_image_hashes=len(set(hashes)),max_abs_repeat_difference=maximum)
                    if label=='stable':assert maximum==0 and len(set(hashes))==1,rows[str(frame)]
                result['full_rgb_repeats'][label]=rows
        gs=trainer.model.gaussians;view=dataset.data['train'][221]
        params=[gs.spatial_means,gs.temporal_means,gs.raw_spatial_scales,gs.raw_temporal_scales,
            gs.raw_left_isoclinic_rotations,gs.raw_right_isoclinic_rotations,gs.raw_opacities,gs.sh_coefficients_0,gs.sh_coefficients_rest]
        camera=extract_settings(view,gs.active_sh_bases,view.camera.background_color)
        baseline=native_order(original_native,params,camera,False);rows=[];first=None
        for _ in range(40):
            current=native_order(stable_native,params,camera,True)
            assert np.array_equal(current['tile'],baseline['tile']) and np.array_equal(current['depth'],baseline['depth'])
            assert current['visible']==baseline['visible'] and current['instances']==baseline['instances']
            changed=current['order']!=baseline['order']
            assert np.array_equal(current['depth'][current['order'][changed]],baseline['depth'][baseline['order'][changed]])
            if first is None:first=current
            assert np.array_equal(current['order'],first['order']) and torch.equal(current['image'],first['image'])
            rows.append(dict(changed_instance_positions_vs_original=int(changed.sum()),instance_order_sha256=hashlib.sha256(current['order'].tobytes()).hexdigest()))
        result['native_buffers']=dict(visible=first['visible'],instances=first['instances'],adjacent_equal_depth_pairs=first['ties'],
            changed_order_only_at_equal_depth=True,all_ties_sorted_by_primitive_id=True,stable_across_repeats=True,rows=rows)
    assert before=={k:sha(v) for k,v in trainer.model.state_dict().items()}
    result['model_state_unchanged']=True
    return result


def main():
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    report=ROOT/'reports/thermal_v2/stable_backend_v1'
    manifest=json.loads((report/'source_manifest.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in manifest['original_source_sha256'].items())
    result=dict(official_test_used=False,optimizer_steps=0,synthetic=synthetic_checks())
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    result['actual_checkpoint']=actual_checkpoint_checks(dataset)
    result.update(checks_passed=True,original_backend=str(original_native.__file__),stable_backend=str(stable_native.__file__),
        original_native_sha256=hashlib.sha256(Path(original_native.__file__).read_bytes()).hexdigest(),
        stable_native_sha256=hashlib.sha256(Path(stable_native.__file__).read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='An isolated deterministic forward-ordering correction for future paired experiments. No active training changes, no claim of deterministic gradient atomics or improved RGB quality.')
    (report/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));Framework.teardown()


if __name__=='__main__':main()
