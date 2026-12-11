"""Validate native KNN, config inheritance, and saved local checkpoint tensors."""
import json
from pathlib import Path
import torch
import numpy as np
from utils.extra_utils import o3d_knn
from utils.python_config import load_python_config

rng=np.random.default_rng(0)
points=rng.normal(size=(128,3))
d,ix=o3d_knn(points,20)
reference=((points[:,None]-points[None,:])**2).sum(-1)
expected=np.argsort(reference,axis=1)[:,1:21]
assert np.array_equal(ix,expected)
assert np.allclose(d,np.take_along_axis(reference,expected,axis=1))
configs={str(p):load_python_config(p) for p in Path('arguments').rglob('*.py') if p.name!='__init__.py'}
assert configs[str(Path('arguments/hypernerf/hairdryer_dark.py'))]['OptimizationParams']['iterations']==30000
result={'native_knn_matches_dense_reference':True,'configs_loaded':len(configs)}
from argparse import ArgumentParser
from arguments import OptimizationParams, ModelHiddenParams
from utils.params_utils import merge_hparams
from scene.gaussian_model import GaussianModel
parser=ArgumentParser()
opt_group=OptimizationParams(parser)
hidden_group=ModelHiddenParams(parser)
args=merge_hparams(parser.parse_args([]),load_python_config('arguments/hypernerf/hairdryer_dark.py'))
smoke=Path('output/hairdryer_smoke/chkpnt1000.pth')
if smoke.exists():
    saved,it=torch.load(smoke,map_location='cuda',weights_only=False)
    restored=GaussianModel(3,hidden_group.extract(args))
    restored._deformation.cuda()
    restored.restore(saved,opt_group.extract(args))
    captured=restored.capture()
    for i in [1,3,4,5,6,7,8,9,10,11]:
        assert torch.equal(saved[i],captured[i]),i
    for key,value in saved[2].items():
        assert torch.equal(value,captured[2][key]),key
    assert len(saved[12]['state'])==len(captured[12]['state'])
    result['checkpoint_restore_parameters_and_optimizer']=True
for path in Path('output').glob('hairdryer_dark_native_s6666/chkpnt30000.pth'):
    # These are locally generated trusted checkpoints, not arbitrary downloads.
    state,iteration=torch.load(path,map_location='cpu',weights_only=False)
    tensors=[]
    def walk(x):
        if torch.is_tensor(x): tensors.append(x)
        elif isinstance(x,dict):
            for v in x.values(): walk(v)
        elif isinstance(x,(tuple,list)):
            for v in x: walk(v)
    walk(state)
    assert iteration==30000 and all(torch.isfinite(t).all() for t in tensors)
    result.update(checkpoint_iteration=iteration,finite_tensors=len(tensors))
Path('deployment/validation.json').write_text(json.dumps(result,indent=2))
print(result)
