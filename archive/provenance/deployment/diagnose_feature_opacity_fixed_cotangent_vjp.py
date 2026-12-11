"""Frozen-q0 latent VJP diagnosis; no optimization or automatic gate acceptance."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import diagnose_feature_opacity_directional_gradients as previous

base,six,reviewed=previous.base,previous.six,previous.reviewed
ROOT,REPORTS,SOURCE=previous.ROOT,previous.REPORTS,previous.SOURCE
sha,read,write,digest=previous.sha,previous.read,previous.write,previous.digest
array,float_record=previous.array,previous.float_record
OUT=REPORTS/'ir_feature_opacity_fixed_cotangent_vjp_20261106'
DESIGN=REPORTS/'ir_feature_opacity_fixed_cotangent_vjp_design_20261106.md'
DESIGN_SHA='3e0780f169803e17c39772eab7886c98966ecdea4f8f899a2b165f44ec9049ab'
PREVIOUS_SHA='b4c45a68863213bed71e71863c98127377fe0d6ae4c2ca1ac788f0145f77503e'
PREVIOUS_RESULT_SHA='5f8af4d01bdc0cae0865a572488b5ae47cba182abfe9bffc49a4a2cb2666a631'
MICRO=REPORTS/'native_opacity_smooth_reference_20261106'
MICRO_COMPLETE_SHA='dcf0b3e0eda08707e3fb684f4315cc5b8a2d20427ce11e5d01c7a387b6b8643e'
MICRO_AUDIT=REPORTS/'native_opacity_smooth_reference_audit_20261106.json'
MICRO_AUDIT_SHA='02361e4a51a9eebc52027469fb616c989464c3952bbbf33b432900bfe8dae8a2'
MICRO_ANALYSIS=REPORTS/'native_opacity_smooth_reference_analysis_20261106.md'
MICRO_ANALYSIS_SHA='ca6d598d4954302d99d5eed13a80d9fc6c35dd46de56a2441033000db3c3019e'
MICRO_AUDIT_SCRIPT=ROOT/'deployment/audit_native_opacity_smooth_reference.py'
OBJECTIVE='fixed_q0_linear_latent_sum'


def linear_objective(latent,cotangent):
    assert latent.shape==cotangent.shape and latent.dtype==cotangent.dtype
    assert not cotangent.requires_grad
    return (latent.double()*cotangent.double()).sum()


def difference_record(value,reference):
    actual,expected=array(value),array(reference)
    result=float_record(actual,expected)
    result.update(shape=list(actual.shape),dtype=str(actual.dtype),
        l2_difference=float(np.linalg.norm(actual.astype(np.float64)-expected.astype(np.float64))),
        l2_norm=float(np.linalg.norm(actual.astype(np.float64))))
    return result


def saved_state_metadata(images):
    """Read identity/layout/version only. Never inspect or hash opaque bytes."""
    result=[]
    for image in images:
        node=image.grad_fn
        assert node is not None and hasattr(node,'saved_tensors')
        result.append(dict(node_type=type(node).__name__,tensors=[dict(
            layout=previous.structure(tensor),data_ptr=tensor.data_ptr(),
            storage_data_ptr=tensor.untyped_storage().data_ptr(),version=tensor._version,
            opaque_bytes_not_inspected=tensor.dtype==torch.uint8) for tensor in node.saved_tensors]))
    return result


def micro_evidence(audit_path,audit_sha):
    """Bind root-selected independent audit as well as every actual native case."""
    assert audit_path is not None and audit_sha is not None and len(audit_sha)==64
    assert audit_path.resolve()==MICRO_AUDIT.resolve() and audit_sha==MICRO_AUDIT_SHA
    assert sha(audit_path)==audit_sha,'Independent CPU audit file changed'
    audit=read(audit_path)
    assert audit['status']=='completed_independent_cpu_audit'
    assert audit['audit_checks_passed'] and audit['native_numerical_checks_passed'] and not audit['failures']
    assert audit['counts']['groups']==126 and audit['counts']['native_evaluations']==1890
    assert audit['counts']['fd_replicates']==630 and audit['complete_sha256']==MICRO_COMPLETE_SHA
    assert sha(MICRO_ANALYSIS)==MICRO_ANALYSIS_SHA and sha(MICRO_AUDIT_SCRIPT)==audit['audit_script_sha256']
    assert sha(MICRO/'complete.json')==MICRO_COMPLETE_SHA
    complete=read(MICRO/'complete.json')
    assert complete['status']=='complete' and complete['checks_passed'] and complete['all_fixed_tests_completed']
    assert complete['native_calls']==1890 and complete['total_groups']==126 and complete['optimizer_steps']==0
    assert not complete['failed_groups'] and complete['protected_evidence_before_after_identical']
    assert complete['original_r10_failure_unchanged_and_not_replaced']
    files={previous.rel(MICRO/'complete.json'):MICRO_COMPLETE_SHA,previous.rel(audit_path):audit_sha,
        previous.rel(MICRO_ANALYSIS):MICRO_ANALYSIS_SHA,previous.rel(MICRO_AUDIT_SCRIPT):audit['audit_script_sha256']}
    expected_names={f'n{n}_{loss}_{direction}_eps{epsilon}.json' for n in [2,3] for loss in ['linear','mse']
        for direction in [*[f'raw_{i}' for i in range(n)],'raw_global',*[f'beta_{i}' for i in range(6)],'beta_mixed']
        for epsilon in [.01,.003,.001]}
    assert len(complete['outputs'])==126 and {r['path'] for r in complete['outputs']}==expected_names
    cases=[]
    for record in complete['outputs']:
        path=MICRO/record['path'];assert sha(path)==record['sha256']
        assert audit['artifacts'][previous.rel(path)]['sha256']==record['sha256']
        case=read(path)
        assert case['checks_passed'] and case['required_repeats']==len(case['rows'])==5
        assert all(row['checks_passed'] and set(row['evaluations'])=={'base','plus','minus'}
            and all(value['checks_passed'] for value in row['evaluations'].values()) for row in case['rows'])
        files[previous.rel(path)]=record['sha256'];cases.append(record)
    for path in [MICRO/'protocol.json',MICRO/'runtime.json']:
        files[previous.rel(path)]=sha(path)
    protocol=read(MICRO/'protocol.json')
    previous.verify_files(protocol['source_sha256']);previous.verify_files(protocol['protected_evidence_sha256'])
    files.update(protocol['source_sha256']);files.update(protocol['protected_evidence_sha256'])
    assert audit['artifacts'][previous.rel(MICRO/'complete.json')]['sha256']==MICRO_COMPLETE_SHA
    assert audit['protocol_sha256']==sha(MICRO/'protocol.json')
    files.update({name:record['sha256'] for name,record in audit['artifacts'].items()})
    files.update(audit['source_sha256']);files.update(audit['protected_evidence_sha256'])
    previous.verify_files(files)
    return dict(independent_cpu_audit_path=previous.rel(audit_path),independent_cpu_audit_sha256=audit_sha,
        complete_sha256=MICRO_COMPLETE_SHA,cases=cases,files_sha256=files,
        scope='Exact root-selected independent CPU audit and all actual case hashes; passing micro-scene does not replace the real-scene gate.')


def dependencies(audit_path,audit_sha):
    assert sha(DESIGN)==DESIGN_SHA and sha(Path(previous.__file__))==PREVIOUS_SHA
    assert sha(previous.OUT/'result.json')==PREVIOUS_RESULT_SHA
    previous.verify_failure();previous.unchanged_backend()
    plan=read(previous.OUT/'protocol.json');result=read(previous.OUT/'result.json')
    assert result['status']=='complete' and result['checks_passed'] and result['optimizer_steps']==0
    assert result['native_forward_calls']==278 and not result['old_smoke_gate_passed']
    assert result['native_observer_restored'] and result['source_input_native_files_unchanged']
    previous.verify_files(plan['source_sha256']);previous.verify_files(plan['input_sha256'])
    micro=micro_evidence(audit_path,audit_sha)
    return plan,result,micro


def summarize(chain,captures,replays,old_result):
    """Only fixed-q0 J enters finite differences. MSE remains explicitly separate."""
    analytic=chain[0]['local_vjp']['g_beta']
    states={}
    for spec in previous.parameter_states():
        key=spec['id'];rows=[captures[key]]+[r for r in replays if r['state']==key]
        values=[r['linear_j'] for r in rows]
        states[key]=dict(objective=OBJECTIVE,observations=len(rows),objective_min=min(values),objective_max=max(values),
            objective_span=max(values)-min(values),latent_hashes=sorted({r['latent']['float_sha256'] for r in rows}),
            maximum_latent_difference_from_first=max(r['latent']['maximum_float_difference'] for r in rows),
            counts=[dict(pass_index=p,**{name+'_'+suffix:op(r['counts'][p][name] for r in rows)
                for name in ['n_instances','n_buckets'] for suffix,op in [('min',min),('max',max)]}) for p in [0,1]])
    groups=[]
    old={(r['coordinate'],r['epsilon']):r for r in old_result['measurements']['directional_groups']}
    for coordinate in previous.DIRECTIONS:
        for epsilon in previous.EPSILONS:
            triplets=[]
            for repeat in range(3):
                rows=[r for r in replays if r['coordinate']==coordinate and r['epsilon']==epsilon and r['repeat']==repeat]
                assert len(rows)==3
                values={r['label']:r['linear_j'] for r in rows}
                plus=(values['plus']-values['zero'])/epsilon;minus=(values['zero']-values['minus'])/epsilon
                central=(values['plus']-values['minus'])/(2*epsilon)
                denominator=max(abs(central),abs(analytic[coordinate]))
                triplets.append(dict(repeat=repeat,order=[r['label'] for r in rows],linear_j=values,
                    slope_plus=plus,slope_minus=minus,central=central,plus_minus_gap=plus-minus,
                    central_minus_first_graph_fixed_q0_analytic=central-analytic[coordinate],
                    relative_error_vs_first_graph_fixed_q0=abs(central-analytic[coordinate])/denominator if denominator else None))
            z=states['zero'];p=states[previous.state_id(coordinate,epsilon,1)];m=states[previous.state_id(coordinate,epsilon,-1)]
            groups.append(dict(objective=OBJECTIVE,coordinate=coordinate,epsilon=epsilon,
                original_gate_epsilon=epsilon in previous.ORIGINAL_EPS,
                first_graph_fixed_q0_analytic=analytic[coordinate],first_graph_mse_analytic=chain[0]['mse']['g_beta'][coordinate],
                triplets=triplets,empirical_slope_ranges=dict(
                    plus=[(p['objective_min']-z['objective_max'])/epsilon,(p['objective_max']-z['objective_min'])/epsilon],
                    minus=[(z['objective_min']-m['objective_max'])/epsilon,(z['objective_max']-m['objective_min'])/epsilon],
                    central=[(p['objective_min']-m['objective_max'])/(2*epsilon),(p['objective_max']-m['objective_min'])/(2*epsilon)]),
                previous_end_to_end_mse=old[(coordinate,epsilon)]))
    return dict(objective=OBJECTIVE,analytic_baseline='First same-graph local VJP using q0 only; never average q_j across graphs.',
        state_ranges=states,directional_groups=groups,
        interpretation='Observed finite min/max envelopes, not CI or an acceptance gate. Previous MSE and current fixed-q J derivatives are separate reported quantities.')


def cpu_check():
    assert not torch.cuda.is_initialized()
    raw=torch.tensor([-.4,.2,-.1],dtype=torch.float64,device='cpu')
    features=torch.arange(15,dtype=torch.float64,device='cpu').reshape(3,5)/20+.2
    extended=torch.cat([features,torch.ones_like(features[:,:1])],1)
    z=torch.zeros(3,1,dtype=torch.float64,device='cpu',requires_grad=True)
    beta=torch.zeros(6,dtype=torch.float64,device='cpu',requires_grad=True)
    def latent(a,b):
        opacity=(raw[:,None]+a+six.conditioned_delta(features,b)).sigmoid().flatten()
        transmittance=torch.cat([torch.ones_like(opacity[:1]),(1-opacity).cumprod(0)[:-1]])
        return ((opacity*transmittance)[:,None]*extended).sum(0).reshape(6,1,1)
    Z=latent(z,beta)
    image=(Z[:3]+.2*Z[3:].square()).sigmoid()
    loss=(image-image.new_tensor([.2,.4,.6])[:,None,None]).square().mean()
    q=torch.autograd.grad(loss,Z,retain_graph=True)[0]
    q0=q.detach().clone();q0_before=q0.clone()
    gm=torch.autograd.grad(loss,(z,beta),retain_graph=True)
    gv=torch.autograd.grad(linear_objective(Z,q.detach()),(z,beta),retain_graph=True)
    assert all(torch.equal(a,b) for a,b in zip(gm,gv))
    assert torch.equal(gv[1],torch.cat([gv[0].sum().reshape(1),(features*gv[0]).sum(0)]))
    assert torch.autograd.gradcheck(lambda a,b:linear_objective(latent(a,b),q0),(z,beta),eps=1e-6,atol=1e-7,rtol=1e-5)
    assert torch.equal(q0,q0_before) and not q0.requires_grad and z.grad is beta.grad is None
    assert len(previous.parameter_states())==25 and len(previous.replay_schedule())==108
    class SavedOutput(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):
            output=x*2;ctx.save_for_backward(output);return output
        @staticmethod
        def backward(ctx,gradient):return gradient*2
    leaf=torch.tensor([1.,2.],device='cpu',requires_grad=True)
    output=SavedOutput.apply(leaf)
    saved_before=saved_state_metadata([output])
    torch.autograd.grad(output.sum(),leaf,retain_graph=True)
    assert saved_state_metadata([output])==saved_before
    assert not torch.cuda.is_initialized()
    return dict(checks_passed=True,cuda_initialized=False,same_graph_mse_and_local_vjp_exact=True,
        fixed_q0_double_gradcheck=True,q0_stays_detached_and_unchanged=True,chain_formula_exact=True,
        original_grad_fields_none=True,states=25,replays=108,native_calls=0,
        saved_tensor_rewrapping_does_not_fake_mutation=True,
        scope='Independent smooth CPU toy only, not a native or real-scene VJP result.')


def prepare(audit_path,audit_sha):
    assert not torch.cuda.is_initialized() and not OUT.exists(),'Preserve prior execution'
    old_plan,old_result,micro=dependencies(audit_path,audit_sha)
    source=dict(old_plan['source_sha256'])
    for path in [Path(__file__),DESIGN,Path(previous.__file__)]:source[previous.rel(path)]=sha(path)
    inputs=dict(old_plan['input_sha256']);inputs.update(micro['files_sha256'])
    for path in previous.OUT.iterdir():
        if path.is_file():inputs[previous.rel(path)]=sha(path)
    plan=dict(status='fixed_before_GPU',source_sha256=source,input_sha256=inputs,design_sha256=DESIGN_SHA,
        previous_directional_result_sha256=PREVIOUS_RESULT_SHA,micro_evidence=micro,
        objective=OBJECTIVE,linear_reduction='sum(Z.double()*q0.double()); never mean or normalization',
        q0_rule='Detached independent copy of q from the first differentiable zero graph, dtype/shape unchanged; fixed for every capture/replay.',
        analytic_baseline_rule='First graph local-q0 VJP g_beta only; other q_j are same-graph consistency observations.',
        local_graph_checks='Three zero graphs: q_j=grad(MSE,Z), then same saved native forward for grad(MSE,(z,beta)) and grad(sum(Z*q_j.detach()),(z,beta)).',
        numeric_policy='Report actual equality/differences without a new tolerance; retain all scheduled observations for root review. Input/state mutation stops immediately; never train.',
        opaque_saved_state_policy='Saved tensor identities/layouts/versions recorded, public native output/input bytes guarded; opaque buffer bytes never read or hashed, therefore their bytewise immutability is not claimed.',
        frame=8,directions=previous.DIRECTIONS,epsilons=previous.EPSILONS,original_gate_epsilons=previous.ORIGINAL_EPS,
        parameter_states=previous.parameter_states(),replay_schedule=previous.replay_schedule(),
        chain_graphs=3,chain_reference_images=3,cache_captures=25,replay_images=108,expected_native_forward_calls=278,
        original_gate_threshold=.05,old_gate_passed=False,new_gate_or_training_authorization=False,
        minimum_free_vram_mib=8192,runtime_expected=old_plan['runtime_expected'],
        native_binary_sha256=old_plan['native_binary_sha256'],checkpoint_sha256=base.CHECKPOINT_SHA,
        only_frame8_target_decoded=True,cpu_checks=cpu_check())
    previous.verify_files(source);previous.verify_files(inputs)
    assert not torch.cuda.is_initialized()
    OUT.mkdir();write(OUT/'protocol.json',plan)
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(OUT/'protocol.json'),source_sha256=sha(Path(__file__)),cuda_initialized=False)),flush=True)


def gradient_measurement(g_z,g_beta,features):
    assert torch.isfinite(g_z).all() and torch.isfinite(g_beta).all()
    return dict(g_z=base.nested_record(g_z),g_z_norm=float(g_z.double().norm()),g_beta=g_beta.detach().cpu().tolist(),
        projections=previous.projection_record(features,g_z,g_beta))


def run():
    plan=read(OUT/'protocol.json');plan_sha=sha(OUT/'protocol.json')
    assert not (OUT/'execution.json').exists(),'Preserve an earlier execution'
    assert plan['objective']==OBJECTIVE and plan['parameter_states']==previous.parameter_states()
    assert plan['replay_schedule']==previous.replay_schedule()
    previous.verify_files(plan['source_sha256']);previous.verify_files(plan['input_sha256'])
    audit=plan['micro_evidence']
    _,old_result,_=dependencies(ROOT/audit['independent_cpu_audit_path'],audit['independent_cpu_audit_sha256'])
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free>=plan['minimum_free_vram_mib']
    write(OUT/'execution.json',dict(protocol_sha256=plan_sha,objective=OBJECTIVE,free_vram_mib=free,optimizer_steps=0))
    stage='setup';trainer=field=z=q0=None;arrays={};chain=[];captures={};replays=[];cache={};observer=None
    started=time.monotonic()
    try:
        sys.argv=[sys.argv[0]]
        base.Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
        torch.set_num_threads(2)
        assert reviewed.runtime_record()==plan['runtime_expected']
        assert sha(Path(previous.native_module.__file__))==plan['native_binary_sha256']
        dataset=base.Datasets.get_dataset(dataset_type=base.Framework.config.GLOBAL.DATASET_TYPE,path=base.Framework.config.DATASET.PATH)
        view=next(v for v in dataset.data['train'] if v.frame_idx==8)
        target=previous.target_frame8()
        trainer=torch.load(SOURCE/'prefix.train',weights_only=False)
        assert trainer.model.num_iterations_trained==30000 and trainer.renderer.model is trainer.model
        frozen=base.complete_snapshot(trainer)
        assert frozen['gradients_all_none'] and frozen==read(six.SMOKE/'frozen_state_before.json')
        field=six.FeatureConditionedOpacity(trainer);features=field.frozen_features(view)
        assert not features.requires_grad and features.shape==(len(trainer.model.gaussians.raw_opacities),5)
        rng_hash=digest(base.rng_state());beta_hash=digest(field.beta)
        write(OUT/'state_before.json',dict(model=frozen,rng_sha256=rng_hash,beta_sha256=beta_hash,
            decoder_sha256=field.decoder_initial_hash,features=base.nested_record(features),target=base.nested_record(target)))
        observer=previous.ForwardObserver(log_path=OUT/'native_counts.jsonl')
        q0_guard=None;q0_record=None
        def guards():
            assert base.complete_snapshot(trainer)==frozen and digest(base.rng_state())==rng_hash
            assert digest(field.beta)==beta_hash and field.beta.grad is None
            assert z is None or (z.grad is None and torch.count_nonzero(z)==0)
            if q0 is not None:
                q0_guard.check();assert base.nested_record(q0)==q0_record and not q0.requires_grad and q0.grad is None
            field.assert_decoder_frozen();previous.unchanged_backend()
        stage='same_graph_mse_local_vjp'
        for repeat in range(3):
            pool=previous.InputPool()
            with observer.active():
                ref=previous.capture(field,view,features,observer,pool,'chain_reference',f'chain{repeat}')
                z=torch.zeros_like(trainer.model.gaussians.raw_opacities,requires_grad=True)
                offset=z+six.conditioned_delta(features,field.beta)
                opacity=trainer.model.gaussians.raw_opacities.detach()+offset
                arguments=previous.make_arguments(field,view,features,opacity)
                checks=[previous.exact_inputs(a,b) for a,b in zip(arguments,ref['arguments'])]
                assert all(all(change['path']=='kwargs/opacities' for change in item['requires_grad_differences']) for item in checks)
                input_guards=[previous.InputGuard(a,pool) for a in arguments];images=[];counts=[]
                for p,args in enumerate(arguments):
                    image,count=observer.call(args,dict(stage='chain_graph',repeat=repeat,pass_index=p))
                    input_guards[p].check();images.append(image);counts.append(count)
                latent=torch.cat(images,0)
                output_guard=previous.InputGuard({'pass0':images[0],'pass1':images[1],'latent':latent},pool)
                saved_before=saved_state_metadata(images)
                image,_=field.observe(latent,view)
                with torch.no_grad():
                    common,_=field.observe(latent.detach(),view)
                    assert torch.equal(common,image.detach())
                loss=previous.mse(image,target)
                q_j=torch.autograd.grad(loss,latent,retain_graph=True)[0]
                assert q_j.shape==latent.shape and q_j.dtype==latent.dtype==torch.float32
                assert torch.isfinite(q_j).all() and not q_j.requires_grad
                if repeat==0:
                    q0=q_j.detach().clone();q0_record=base.nested_record(q0)
                    q0_guard=previous.InputGuard({'q0':q0},previous.InputPool())
                    arrays['q0']=array(q0)
                    write(OUT/'q0.json',dict(**q0_record,norm_float64=float(q0.double().norm()),
                        source='first differentiable zero graph (repeat=0)',detached=True,
                        latent=base.nested_record(latent),mse=float(loss.detach()),objective=OBJECTIVE))
                q_j_guard=previous.InputGuard({'q_j':q_j},pool)
                gm_z,gm_beta=torch.autograd.grad(loss,(z,field.beta),retain_graph=True)
                for guard in input_guards+ref['guards']+[output_guard,q_j_guard,q0_guard]:guard.check()
                saved_after_mse=saved_state_metadata(images);assert saved_after_mse==saved_before
                local_j=linear_objective(latent,q_j.detach())
                gv_z,gv_beta=torch.autograd.grad(local_j,(z,field.beta),retain_graph=True)
                for guard in input_guards+ref['guards']+[output_guard,q_j_guard,q0_guard]:guard.check()
                saved_after_vjp=saved_state_metadata(images);assert saved_after_vjp==saved_before
                assert z.grad is None and field.beta.grad is None and torch.count_nonzero(z)==0
            previous.unchanged_backend()
            row=dict(repeat=repeat,mse_loss=float(loss.detach()),local_q_j_linear_sum=float(local_j.detach()),
                q_j=base.nested_record(q_j),q_j_vs_fixed_q0=difference_record(q_j,q0),
                q0_bytes_sha256=q0_record['sha256'],mse=gradient_measurement(gm_z,gm_beta,features),
                local_vjp=gradient_measurement(gv_z,gv_beta,features),
                gradient_comparison=dict(g_z=difference_record(gv_z,gm_z),g_beta=difference_record(gv_beta,gm_beta)),
                native_inputs=checks,counts=counts,reference_counts=ref['counts'],
                common_latent_decoder_exact=True,z_zero_and_leaf_grad_fields_none=True,
                saved_tensor_metadata_versions_preserved=True,opaque_saved_bytes_inspected=False,
                saved_tensor_metadata=saved_before,
                independent_image=float_record(array(image),array(ref['image'])),
                baseline_for_fixed_q0_replays=repeat==0)
            chain.append(row)
            arrays[f'chain{repeat}_q_j']=array(q_j);arrays[f'chain{repeat}_latent']=array(latent)
            arrays[f'chain{repeat}_reference_latent']=array(ref['latent'])
            write(OUT/'chain.json',chain)
            del offset,opacity,arguments,checks,input_guards,images,counts,args,image,common,latent,output_guard,q_j_guard,loss,q_j,gm_z,gm_beta,local_j,gv_z,gv_beta,ref,pool,z,guard
            z=None;guards()
        stage='cache_capture';pool=previous.InputPool()
        with observer.active(),torch.no_grad():
            for spec in previous.parameter_states():
                field.beta.zero_()
                if spec['sign']:field.beta[spec['coordinate']]=spec['sign']*spec['epsilon']
                item=previous.capture(field,view,features,observer,pool,'cache_capture',spec['id'])
                q0_guard.check();latent_array=array(item['latent']);arrays['capture_'+spec['id']]=latent_array
                captures[spec['id']]=dict(state=spec['id'],parameter=spec,beta=field.beta.detach().cpu().tolist(),
                    objective=OBJECTIVE,linear_j=float(linear_objective(item['latent'],q0)),
                    q0_bytes_sha256=q0_record['sha256'],latent=float_record(latent_array,latent_array),
                    native_inputs=item['checks'],delta=item['delta_record'],counts=item['counts'],
                    capture_decoder_called_only_for_original_field_controls=True)
                del item['image'],item['latent'];cache[spec['id']]=item
                write(OUT/'captures.json',captures)
            field.beta.zero_()
        for item in cache.values():
            for guard in item['guards']:guard.check()
        guards()
        cache_info=dict(states=len(cache),gpu_reference_clone_bytes=pool.bytes,distinct_reference_clones=len(pool.clones),
            allocated_vram_mib_after_cache=torch.cuda.memory_allocated()/2**20,same_objects_retained=True)
        write(OUT/'cache_info.json',cache_info)
        stage='fixed_q0_native_only_replays'
        with observer.active(),torch.no_grad():
            for number,spec in enumerate(previous.replay_schedule()):
                item=cache[spec['state']];images=[];counts=[];q0_guard.check()
                for p,args in enumerate(item['arguments']):
                    item['guards'][p].check()
                    image,count=observer.call(args,dict(stage='fixed_object_replay',replay=number,pass_index=p,**spec))
                    item['guards'][p].check();images.append(image);counts.append(count)
                latent=torch.cat(images,0)
                value=float(linear_objective(latent,q0));q0_guard.check()
                latent_array=array(latent);arrays[f'replay{number:03d}']=latent_array
                row=dict(number=number,**spec,objective=OBJECTIVE,linear_j=value,
                    q0_bytes_sha256=q0_record['sha256'],latent=float_record(latent_array,arrays['capture_'+spec['state']]),
                    counts=counts,decoder_palette_warp_crop_called=False)
                replays.append(row)
                with (OUT/'replays.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
                if (number+1)%9==0:print(json.dumps(dict(stage=stage,replays=number+1,coordinate=spec['coordinate'],epsilon=spec['epsilon'])),flush=True)
        stage='final_guards';guards()
        for item in cache.values():
            for guard in item['guards']:guard.check()
        previous.verify_files(plan['source_sha256']);previous.verify_files(plan['input_sha256'])
        assert sha(OUT/'protocol.json')==plan_sha and reviewed.runtime_record()==plan['runtime_expected']
        assert len(chain)==3 and len(captures)==25 and len(replays)==108 and len(observer.records)==278
        write(OUT/'native_counts.json',observer.records)
        write(OUT/'state_after.json',dict(model=base.complete_snapshot(trainer),rng_sha256=digest(base.rng_state()),
            beta_sha256=digest(field.beta),q0=base.nested_record(q0)))
        np.savez_compressed(OUT/'latents_and_cotangents_local.npz',**arrays)
        comparisons=[all(row['gradient_comparison'][name]['strict_bitwise_equal'] for name in ['g_z','g_beta']) for row in chain]
        result=dict(status='complete',checks_passed=True,
            checks_scope='Input/state/source controls only; numerical VJP equality and FD agreement are measured, never automatically accepted.',
            objective=OBJECTIVE,optimizer_steps=0,old_gate_passed=False,new_acceptance_tolerance=False,
            requires_root_review=True,automatic_training_authorization=False,protocol_sha256=plan_sha,
            micro_evidence=plan['micro_evidence'],previous_directional_result_sha256=PREVIOUS_RESULT_SHA,
            q0=q0_record,analytic_baseline_first_graph_only=dict(local_vjp=chain[0]['local_vjp']['g_beta'],mse=chain[0]['mse']['g_beta']),
            same_graph_gradients_strictly_equal=comparisons,chain=chain,measurements=summarize(chain,captures,replays,old_result),
            native_forward_calls=len(observer.records),native_forward_restored=True,
            original_model_optimizer_sampler_flags_grad_rng_unchanged=True,decoder_unchanged=True,
            q0_bytewise_unchanged=True,beta_and_z_zero=True,caches_bytewise_unchanged=True,
            public_native_saved_images_bytewise_unchanged=True,saved_tensor_metadata_versions_preserved=True,
            opaque_saved_bytes_inspected=False,source_input_files_unchanged=True,only_target_frame8_decoded=True,
            replay_decoder_palette_warp_crop_calls=0,cache=cache_info,
            local_arrays=dict(path='latents_and_cotangents_local.npz',sha256=sha(OUT/'latents_and_cotangents_local.npz'),count=len(arrays)),
            peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-started)
        write(OUT/'result.json',result)
        print(json.dumps(dict(status='complete',result=str(OUT/'result.json'),native_calls=278,old_gate_passed=False,same_graph_gradients_strictly_equal=comparisons)),flush=True)
        base.Framework.teardown()
    except BaseException as error:
        failure=dict(stage=stage,error_type=type(error).__name__,error=str(error),optimizer_steps=0,old_gate_passed=False,
            chain=chain,captured_states=list(captures),replay_count=len(replays),automatic_retry=False,
            native_forward_restored=previous.native_module.forward is previous.ORIGINAL_FORWARD)
        if field is not None:
            failure['beta_before_cleanup']=field.beta.detach().cpu().tolist()
            with torch.no_grad():field.beta.zero_()
            failure['beta_zero_after_cleanup']=bool(torch.count_nonzero(field.beta)==0)
        if z is not None:failure['z_still_zero']=bool(torch.count_nonzero(z)==0)
        if q0 is not None:
            try:q0_guard.check();failure['q0_guard_passed']=True
            except Exception as guard_error:failure['q0_guard_error']=str(guard_error)
        if trainer is not None:
            try:
                failure['model_state_equal']=base.complete_snapshot(trainer)==frozen
                failure['rng_equal']=digest(base.rng_state())==rng_hash
            except Exception as guard_error:failure['state_guard_error']=str(guard_error)
        write(OUT/'partial_captures.json',captures);write(OUT/'partial_replays.json',replays)
        if arrays:
            np.savez_compressed(OUT/'partial_latents_local.npz',**arrays)
            failure['partial_arrays_sha256']=sha(OUT/'partial_latents_local.npz')
        write(OUT/'execution_failure.json',failure)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu-check',action='store_true');mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    parser.add_argument('--micro-audit',type=Path);parser.add_argument('--micro-audit-sha')
    args=parser.parse_args()
    if args.cpu_check:print(json.dumps(cpu_check(),indent=2),flush=True)
    elif args.prepare:prepare(args.micro_audit,args.micro_audit_sha)
    else:run()
