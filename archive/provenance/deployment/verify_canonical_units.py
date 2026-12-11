"""Check the completed unit-canonical smoke runs before launching long experiments."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from audit_canonical_units import load_trainer
from canonical_thermal_units import ROOT
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets


def read(path):
    return json.loads(path.read_text())


def main():
    root=ROOT/'reports/thermal_v2'
    names=['round9_unit_prefix500_s0','round9_unit_shared_smoke_s0',
           'round9_unit_shared_resume_s0','round9_unit_private_smoke_s0']
    endpoints=[500,1200,1250,1200]
    states={};result={'runs':{}}
    manifests=[]
    for name,end in zip(names,endpoints):
        run=root/name
        complete=read(run/'complete.json');assert complete['completed_steps']==end
        protocol=read(run/'protocol.json');assert protocol['official_test_used'] is False
        manifests.append(protocol['source_sha256'])
        state=torch.load(run/'canonical.pt',weights_only=False,map_location='cpu')
        assert state['step']==end
        assert float(state['gaussians'][2]['position_unit'])==state['extent']
        groups=state['gaussians'][21]['param_groups']
        deformation_lr=next(g['lr'] for g in groups if g['name']=='deformation')
        expected_lr=state['optim']['deformation_lr_init']*(
            state['optim']['deformation_lr_final']/state['optim']['deformation_lr_init'])**(end/30000)
        assert abs(deformation_lr-expected_lr)<1e-12
        states[name]=state
        result['runs'][name]=dict(complete=complete,sampling=read(run/'sampling_audit.json'),
            gaussians=len(state['gaussians'][1]),position_unit=state['extent'],deformation_lr=deformation_lr)
    assert all(m==manifests[0] for m in manifests)
    for name,digest in manifests[0].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    assert read(root/names[0]/'initial.json')==read(root/'round8_canonical_prefix500_retry_s0/initial.json')
    shared=states[names[1]];resumed=states[names[2]]
    for state in [shared,resumed,states[names[3]]]:
        assert state['thermal_warmup_until']==1000
    original_optimizer=shared['gaussians'][21]['state']
    resumed_optimizer=resumed['gaussians'][21]['state']
    assert original_optimizer.keys()==resumed_optimizer.keys()
    for key,value in original_optimizer.items():
        if 'step' in value:
            assert int(resumed_optimizer[key]['step'])==int(value['step'])+50
    last_validation=json.loads((root/names[1]/'validation.jsonl').read_text().splitlines()[-1])
    for key,value in read(root/names[2]/'initial.json').items():
        assert value==last_validation[key],key
    assert result['runs'][names[1]]['sampling']==result['runs'][names[3]]['sampling']
    assert result['runs'][names[1]]['sampling']==read(root/'round8_canonical_shared_smoke_s0/sampling_audit.json')
    assert result['runs'][names[2]]['sampling']==read(root/'round8_canonical_resume_smoke_s0/sampling_audit.json')
    steps=[int(v['step']) for v in resumed_optimizer.values() if 'step' in v]
    result.update(initial_render_equals_round8=True,resume_initial_equals_previous_final=True,
        all_optimizer_steps_advanced_by=50,resume_optimizer_step_range=[min(steps),max(steps)],
        absolute_warmup_until=1000,sources_match_verified_prefix=True)
    del states,shared,resumed,original_optimizer,resumed_optimizer,state

    # Exercise the separate opacity path with the real CUDA renderer and a training view.
    sys.argv=[sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    view=dataset.data['train'][100];view._rgb.prefetch(to_default_device=True)
    assert not 24<=round(view.timestamp*735)%64<32
    state=torch.load(root/names[3]/'canonical.pt',weights_only=False)
    assert state['mode']=='private_opacity'
    trainer=load_trainer(state);gs=trainer.model.gaussians;renderer=trainer.renderer
    targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
    pred=renderer.render(view,thermal=True)[0]
    residual=pred[:,40:-40,48:-48]-targets[100,:,40:-40,48:-48].to(pred)/255
    parameters=[gs._opacity,gs._thermal_opacity,gs._xyz,gs._deformation.weight,gs._features_dc]
    gradients=torch.autograd.grad(residual.square().mean(),parameters,allow_unused=True)
    assert gradients[0] is None and gradients[-1] is None
    assert all(g is not None and g.norm()>0 for g in gradients[1:4])
    with torch.no_grad():
        rgb=renderer.render_image_inference(view,True)['rgb']
        ir=renderer.render(view,thermal=True)[0]
        gs._thermal_opacity.add_(.1)
        rgb_difference=float((renderer.render_image_inference(view,True)['rgb']-rgb).abs().max())
        ir_difference=float((renderer.render(view,thermal=True)[0]-ir).abs().max())
        assert rgb_difference==0 and ir_difference>1e-5
    result['private_opacity_audit']=dict(frame=100,
        ir_gradient_norms={n:None if g is None else float(g.norm()) for n,g in zip(
            ['rgb_opacity','thermal_opacity','centers','time_state','rgb_sh'],gradients)},
        ir_opacity_perturbation=dict(rgb_max_difference=rgb_difference,ir_max_difference=ir_difference))
    result['shared_implementation_audit']=read(root/names[1]/'implementation_audit.json')
    result.update(checks_passed=True,official_test_used=False,
        note='Implementation and continuation checks only. Short runs overlapped round8, so their wall times are not comparable throughput measurements.')
    (root/'round9_smoke_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ['runs','shared_implementation_audit']},indent=2))
    Framework.teardown()


if __name__=='__main__':
    main()
