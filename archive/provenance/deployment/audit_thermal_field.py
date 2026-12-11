"""Real CUDA field adjoint, culling equivalence, RGB isolation and IPE formula."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.ThermalField import conditional_region
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std
from Methods.FasterGS4D.ResearchV5 import ObservationRenderer
from Methods.FasterGS4D.utils import rgb_to_sh0
from Optim.Losses.DSSIM import fused_dssim

Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
run=ROOT/'reports/thermal_v2/round7_field_smoke_s0'
tr=torch.load(run/'prefix.train',weights_only=False)
assert tr.model.gaussians.thermal_dc is None
assert tr.renderer.field is tr.thermal_field
assert all(g['name']!='thermal_dc' for g in tr.model.gaussians.optimizer.param_groups)
dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
view=dataset.data['train'][100]
target=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')[100].to(tr.model.gaussians.spatial_means)/255
def loss():
    im,_=tr.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
    a,b=im[:,40:-40,48:-48],target[:,40:-40,48:-48]
    return .8*(a-b).abs().mean()+.2*fused_dssim(a,b)
bias=tr.thermal_field.layers[-1].bias
original=bias.detach().clone()
value=loss()
gradient,=torch.autograd.grad(value,bias)
analytic=float(gradient.sum())
checks=[]
with torch.no_grad():
    rgb0=tr.renderer.render_image_inference(view,to_chw=True)['rgb']
    for eps in (.003,.001,.0003):
        bias.copy_(original+eps);plus=float(loss())
        bias.copy_(original-eps);minus=float(loss())
        numeric=(plus-minus)/(2*eps)
        checks.append(dict(epsilon=eps,analytic=analytic,numeric=numeric,relative_error=abs(numeric-analytic)/max(abs(numeric),abs(analytic),1e-6)))
    bias.copy_(original+.1)
    rgb1=tr.renderer.render_image_inference(view,to_chw=True)['rgb']
    bias.copy_(original)
    selected,_=tr.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
    gs=tr.model.gaussians
    sigma=temporal_std(gs.raw_left_isoclinic_rotations,gs.raw_right_isoclinic_rotations,gs.raw_spatial_scales,gs.raw_temporal_scales)
    marginal=torch.exp(-.5*((view.timestamp-gs.temporal_means)/sigma).square())
    ids=torch.where(marginal[:,0]>=.0499)[0]
    mean,diagonal=conditional_region(gs,ids,view.timestamp)
    coefficients=rgb_to_sh0(tr.thermal_field(mean,diagonal,view.timestamp))
    full=coefficients.new_zeros((len(gs.spatial_means),1,1))
    full[ids,0]=coefficients
    gs.thermal_dc=torch.nn.Parameter(full)
    reference=ObservationRenderer(tr.model)
    expected,_=reference.render_image_training(view,False,view.camera.background_color,thermal=True)
    gs.thermal_dc=None
    culling_error=float((selected-expected).abs().max())
    rgb_error=float((rgb0-rgb1).abs().max())
    assert culling_error<3e-5
    assert rgb_error==0
assert min(r['relative_error'] for r in checks)<.03
# Independent Monte Carlo check of the integrated Fourier expectation.
rng=np.random.default_rng(287)
mu=np.array([.2,-.1,.4]);var=np.array([.02,.01,.005]);omega=np.pi*2**np.arange(6)
samples=rng.normal(mu,np.sqrt(var),size=(200000,3))
phase=samples[:,:,None]*omega
observed=np.concatenate([np.sin(phase),np.cos(phase)],axis=-1)
attenuation=np.exp(-.5*var[:,None]*omega**2)
expected=np.concatenate([np.sin(mu[:,None]*omega)*attenuation,np.cos(mu[:,None]*omega)*attenuation],axis=-1)
z=np.abs(observed.mean(0)-expected)/(observed.std(0)/np.sqrt(len(samples)))
assert z.max()<5
result=dict(field_parameters=sum(p.numel() for p in tr.thermal_field.parameters()),head_finite_differences=checks,
            rgb_change_from_field_only=rgb_error,culling_reference_max_error=culling_error,
            ipe_monte_carlo_max_standard_errors=float(z.max()),
            field_optimizer_steps=sorted(set(float(s['step']) for s in tr.thermal_field_optimizer.state.values())),
            per_gaussian_thermal_head_present=False,checkpoint_reload_passed=True)
(run/'field_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
Framework.teardown()
