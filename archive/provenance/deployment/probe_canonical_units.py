"""Train-checkpoint-only audit of scene-unit dependence in canonical MLP updates.

This is an algebraic optimization diagnostic, not a reconstruction-quality experiment.
All network copies are in memory on CPU; the running training process is untouched.
"""
import copy
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from canonical_thermal import ROOT,parameters,SplineDeformation,spline_code


torch.set_num_threads(4)
run=ROOT/'reports/thermal_v2/round8_canonical_rgb_s0'
snapshot=ROOT/'reports/thermal_v2/canonical_unit_audit_source.pt'
if not snapshot.exists():
    shutil.copyfile(run/'canonical.pt',snapshot)
checkpoint=torch.load(snapshot,weights_only=False,map_location='cpu')
hidden,_=parameters()
module=SplineDeformation(W=hidden.net_width,D=hidden.defor_depth,
    min_embeddings=74,max_embeddings=74,num_frames=736,args=hidden).double().cpu()
module.load_state_dict(checkpoint['gaussians'][2])
data=json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())
frame=data['frames'][100]
assert not 24<=round(frame['time']*735)%64<32
world=np.array([[1.,0,0,0],[0,0,-1.,0],[0,1.,0,0],[0,0,0,1.]])
flip=np.diag([1.,-1.,-1.,1.])
w2c=torch.tensor(np.linalg.inv(world@np.array(frame['transform_matrix'])@flip),dtype=torch.float64)
xyz=checkpoint['gaussians'][1].detach().double()
code=checkpoint['gaussians'][12].detach().double()
timestamp=float(frame['time'])
extent=checkpoint['extent']
base_lr=next(g['lr'] for g in checkpoint['gaussians'][21]['param_groups'] if g['name']=='deformation')/extent


def offset(network,z):
    e=spline_code(network.weight,timestamp).expand(len(z),-1)
    return network.pos_deform_c(network.feature_out_c_1(torch.cat([e,z],1)))


def project(points,scale):
    camera=points@w2c[:3,:3].T+scale*w2c[:3,3]
    return camera[:,:2]/camera[:,2:3]*points.new_tensor([data['fl_x'],data['fl_y']])+points.new_tensor([data['cx'],data['cy']])


with torch.no_grad():
    initial=xyz+offset(module,code)
    camera=initial@w2c[:3,:3].T+w2c[:3,3]
    pixels=project(initial,1.)
    valid=(camera[:,2]>.02)&(pixels[:,0]>12)&(pixels[:,0]<284)&(pixels[:,1]>12)&(pixels[:,1]<204)
    ids=torch.where(valid)[0]
    ids=ids[torch.from_numpy(np.random.default_rng(892).choice(len(ids),min(256,len(ids)),replace=False))]
    xyz,code=xyz[ids],code[ids]
    original_pixels=project(xyz+offset(module,code),1.)
    # A fixed synthetic pixel residual probes optimizer equivariance. It contains
    # no validation/test image and is not counted as a reconstruction improvement.
    target=original_pixels+torch.stack([.3*torch.sin(torch.arange(len(ids),dtype=torch.float64)),
                                     .2*torch.cos(torch.arange(len(ids),dtype=torch.float64))],1)

records={}
for mode in ['legacy_world_output','unit_normalized_output']:
    rows=[]
    outputs={}
    for scale in [.1,1.,10.]:
        net=copy.deepcopy(module)
        with torch.no_grad():
            factor=scale if mode=='legacy_world_output' else 1/extent
            net.pos_deform_c[-1].weight.mul_(factor)
            net.pos_deform_c[-1].bias.mul_(factor)
        unit=1. if mode=='legacy_world_output' else extent*scale
        lr=base_lr*extent*scale if mode=='legacy_world_output' else base_lr
        optimizer=torch.optim.Adam(net.parameters(),lr=lr,eps=1e-15)
        before=project(xyz*scale+unit*offset(net,code),scale)
        initial_error=float((before-original_pixels).abs().max().detach())
        assert initial_error<1e-9
        for step in range(5):
            prediction=project(xyz*scale+unit*offset(net,code),scale)
            loss=(prediction-target).square().mean()
            loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            after=project(xyz*scale+unit*offset(net,code),scale)
        outputs[scale]=after
        rows.append(dict(scene_scale=scale,learning_rate=lr,initial_projected_max_error=initial_error))
    for row in rows:
        delta=outputs[row['scene_scale']]-outputs[1.]
        row['after_five_updates_pixel_max_difference_from_unit_scale']=float(delta.abs().max())
        row['after_five_updates_pixel_rms_difference_from_unit_scale']=float(delta.square().mean().sqrt())
    records[mode]=rows
assert max(r['after_five_updates_pixel_max_difference_from_unit_scale'] for r in records['unit_normalized_output'])<1e-8
scene=json.loads((ROOT/'dataset/dtg/HairDryerDark/rgb/scene.json').read_text())
result=dict(source_checkpoint=str(snapshot),checkpoint_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    upstream_run=str(run),checkpoint_step=checkpoint['step'],frame=100,
    selected_gaussians=len(ids),prepared_camera_extent=extent,
    dataset_normalization_scale=scene['scale'],implied_original_camera_extent=extent/scene['scale'],
    current_dimensionless_lr_candidate=base_lr,official_test_or_validation_targets_used=False,
    diagnostic='In-memory CPU, same initial projected points under .1/1/10 coordinate-unit changes; five fresh Adam steps on a synthetic fixed pixel residual. No running model is changed.',
    interpretation='The inherited scalar LR multiplies dimensionless hidden/state parameters by scene extent. Scaling only the output displacement by extent and keeping their LR dimensionless restores this algebraic equivariance. This does not establish a reconstruction gain or isolate the cause of round8 convergence.',
    results=records)
(ROOT/'reports/thermal_v2/canonical_unit_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
