"""Render, evaluate and validate a fixed endpoint; never select a checkpoint by score."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import hashlib
import torch
from plyfile import PlyData

parser=argparse.ArgumentParser()
parser.add_argument('--model',required=True)
parser.add_argument('--config',required=True)
parser.add_argument('--iteration',type=int,required=True)
parser.add_argument('--test-count',type=int,required=True)
args=parser.parse_args()
model=Path(args.model)
runtime=json.loads((model/'runtime.json').read_text())
checkpoint=model/f'chkpnt{args.iteration}.pth'
state,step=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert step==args.iteration
tensors=[]
def visit(x):
    if torch.is_tensor(x):tensors.append(x)
    elif isinstance(x,dict):
        for v in x.values():visit(v)
    elif isinstance(x,(list,tuple)):
        for v in x:visit(v)
visit(state)
assert all(torch.isfinite(t).all() for t in tensors)
del state
def run(stage,*command):
    with (model/(stage+'.log')).open('w') as log:
        subprocess.run([sys.executable,'deployment/run.py',*command],check=True,stdout=log,stderr=subprocess.STDOUT)
run('render','render.py','--model_path',str(model),'--configs',args.config,'--skip_train','--skip_video','--iteration',str(args.iteration))
run('evaluate','deployment/evaluate_streaming.py','--model',str(model),'--iteration',str(args.iteration))
metrics=json.loads((model/'metrics_streaming.json').read_text())
assert metrics['count']==args.test_count and metrics['lpips_identity']==0
cloud=model/f'point_cloud/iteration_{args.iteration}/point_cloud.ply'
result={'status':'completed','model':str(model),'config':args.config,'iteration':step,
        'finite_checkpoint_tensors':len(tensors),'gaussians':len(PlyData.read(cloud)['vertex']),
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'runtime':runtime,'metrics':metrics,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
audit=model/'regularization_audit.jsonl'
if audit.exists():
    records=[json.loads(x) for x in audit.read_text().splitlines()]
    assert all(x['local_reg_gradient_finite'] for x in records)
    result['regularization_audit']=records
(model/'completed_results.json').write_text(json.dumps(result,indent=2))
Path('deployment/'+model.name+'_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
