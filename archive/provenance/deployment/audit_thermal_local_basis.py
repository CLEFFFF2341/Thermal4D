"""Numerical checks for local thermal coordinates and Gaussian split transport."""
import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std,hermite_values,transport_hermite
from Methods.FasterGS4D.utils import build_4d_rotation

torch.manual_seed(38)
left=torch.randn(40,4,dtype=torch.double)
right=torch.randn(40,4,dtype=torch.double)
scales=torch.randn(40,4,dtype=torch.double)-2
R=build_4d_rotation(left,right)
cov=(R*scales.mul(2).exp()[:,None,:])@R.transpose(1,2)
actual=temporal_std(left,right,scales[:,:3],scales[:,3:])
std_error=(actual[:,0]-cov[:,3,3].sqrt()).abs().max().item()
assert std_error<1e-12
h=torch.randn(40,4,1,dtype=torch.double)
shift=torch.randn(40,1,dtype=torch.double)
scale=torch.rand(40,1,dtype=torch.double)*.7+.2
u=torch.randn(40,1,dtype=torch.double)
new=transport_hermite(h,shift,scale)
parent=(h*hermite_values(scale*u+shift)).sum(1)
child=(new*hermite_values(u)).sum(1)
transport_error=(parent-child).abs().max().item()
assert transport_error<1e-11
left.requires_grad_(True)
right.requires_grad_(True)
scales.requires_grad_(True)
gradient_check=torch.autograd.gradcheck(lambda l,r,s:temporal_std(l,r,s[:,:3],s[:,3:]),(left[:2],right[:2],scales[:2]),eps=1e-6,atol=1e-5,rtol=1e-4)
result=dict(std_vs_full_covariance_max_error=std_error,split_transport_max_error=transport_error,temporal_std_gradcheck=gradient_check)
(ROOT/'reports/thermal_v2/local_basis_math_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
