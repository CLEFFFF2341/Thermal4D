"""Measure appearance-basis conditioning on the fixed RGB-only geometry."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from Methods.FasterGS4D.utils import build_4d_rotation

torch.set_num_threads(4)
base=ROOT/'reports/thermal_v2/round5_rgb_s0'
state=torch.load(base/'final.pt',map_location='cpu',weights_only=False)['model_state_dict']
valid=torch.where(state['gaussians._opacities'][:,0].sigmoid()>1/255)[0]
rng=np.random.default_rng(29)
indices=valid[torch.from_numpy(rng.choice(len(valid),min(4096,len(valid)),replace=False))]
left=state['gaussians._left_isoclinic_rotations'][indices]
right=state['gaussians._right_isoclinic_rotations'][indices]
R=build_4d_rotation(left,right)
scales=torch.cat([state['gaussians._spatial_scales'][indices],state['gaussians._temporal_scales'][indices]],dim=1)
sigma=(R[:,3].square()*scales.mul(2).exp()).sum(1).sqrt().double().numpy()
mu=state['gaussians._temporal_means'][indices,0].double().numpy()
ids=json.loads((base/'protocol.json').read_text())['training_indices']
t=np.array(ids)/735
u=(t[None]-mu[:,None])/sigma[:,None]
w=np.exp(-.5*u*u)
w[w<.05]=0
counts=(w>0).sum(1)
global_basis=np.stack([np.ones_like(t),2*t-1,np.sin(np.pi*t),np.sin(2*np.pi*t)],axis=1)
local_basis=np.stack([np.ones_like(u),u,(u*u-1)/np.sqrt(2),(u**3-3*u)/np.sqrt(6)],axis=-1)
G=np.einsum('nt,ti,tj->nij',w,global_basis,global_basis)
H=np.einsum('nt,nti,ntj->nij',w,local_basis,local_basis)
use=counts>=8
def stats(matrix):
    eig=np.linalg.eigvalsh(matrix[use])
    cond=eig[:,-1]/np.maximum(eig[:,0],eig[:,-1]*1e-15)
    return dict(condition_quantiles=dict(zip(['p10','median','p90'],map(float,np.quantile(cond,[.1,.5,.9])))),
                fraction_condition_over_1e6=float((cond>1e6).mean()))
result=dict(checkpoint=str(base/'final.pt'),sampled_gaussians=len(indices),support_at_least_8=int(use.sum()),
            official_test_or_main_validation_used=False,
            temporal_sigma_frame_quantiles=dict(zip(['p10','median','p90'],map(float,np.quantile(sigma*735,[.1,.5,.9])))),
            supported_training_view_count_quantiles=np.quantile(counts,[.1,.5,.9]).tolist(),
            global_basis=stats(G),local_hermite_basis=stats(H),
            caveat='Temporal Gram matrices weighted by each Gaussian marginal only; spatial visibility, blending and color derivatives are not included. This is a conditioning diagnostic, not a reconstruction result.')
(ROOT/'reports/thermal_v2/temporal_basis_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
