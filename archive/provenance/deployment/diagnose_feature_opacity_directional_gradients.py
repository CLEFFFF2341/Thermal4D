"""Read-only fixed-direction diagnosis of the preserved six-beta FD failure."""
import argparse
from contextlib import contextmanager
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import probe_ir_feature_conditioned_opacity as six
from audit_shared_opacity_ir_repeatability import array, float_record, structure, tensors_in

base, reviewed = six.base, six.reviewed
ROOT, REPORTS, SOURCE = six.ROOT, six.REPORTS, six.SOURCE
sha, read, write, digest = six.SHA, six.READ, six.WRITE, six.DIGEST
OUT = REPORTS/'ir_feature_opacity_directional_diagnostic_20261106'
DESIGN = REPORTS/'ir_feature_opacity_directional_diagnostic_design_20261106.md'
DESIGN_SHA = 'd80b1434a01446253a54a815f967c6f304418ca0d4b066764e5f8abe039b8c42'
SIX_SHA = '89c25f16e5149d0d194ae1fba215b2645997b6f3ac67675e56237edf0c9f7a3b'
FAIL_AUDIT = REPORTS/'ir_feature_conditioned_opacity_smoke_failure_audit_20261106.json'
NATIVE_REVIEW = REPORTS/'ir_feature_conditioned_opacity_native_gradient_review_20261106.json'
DIRECTIONS, EPSILONS, ORIGINAL_EPS = [0,2], [.03,.01,.003,.001,.0003,.0001], [.01,.003,.001]
ORDERS = [['zero','plus','minus'],['zero','minus','plus'],['zero','plus','minus']]
native_fn = base.diff_rasterize
rasterization = importlib.import_module(native_fn.__module__)
native_module = rasterization._C
ORIGINAL_FORWARD = native_module.forward
FRAME = 8


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace('\\','/')


def verify_files(files):
    for path,expected in files.items():
        assert sha(ROOT/path) == expected,path


def state_id(coordinate,epsilon,sign):
    return 'zero' if sign == 0 else f'beta{coordinate}_eps{epsilon:g}_{"plus" if sign>0 else "minus"}'


def parameter_states():
    return [dict(id='zero',coordinate=None,epsilon=0.,sign=0)]+[
        dict(id=state_id(c,e,s),coordinate=c,epsilon=e,sign=s)
        for c in DIRECTIONS for e in EPSILONS for s in [1,-1]]


def replay_schedule():
    return [dict(coordinate=c,epsilon=e,original_gate_epsilon=e in ORIGINAL_EPS,
        repeat=r,within_group=k,label=label,state=state_id(c,e,{'zero':0,'plus':1,'minus':-1}[label]))
        for c in DIRECTIONS for e in EPSILONS for r,order in enumerate(ORDERS) for k,label in enumerate(order)]


def unchanged_backend():
    assert base.diff_rasterize is base.spectral.diff_rasterize is native_fn
    assert rasterization._C is native_module and native_module.forward is ORIGINAL_FORWARD


class InputPool:
    """GPU reference clones shared across states, never substitute real inputs."""
    def __init__(self):
        self.clones = {}

    def key(self,value):
        return (value.device,value.data_ptr(),tuple(value.shape),tuple(value.stride()),value.storage_offset(),value.dtype)

    def reference(self,value):
        key = self.key(value)
        if key not in self.clones:
            self.clones[key] = value.detach().clone()
        return self.clones[key]

    @property
    def bytes(self):
        return sum(v.numel()*v.element_size() for v in self.clones.values())


class InputGuard:
    def __init__(self,arguments,pool):
        self.arguments = arguments
        self.identity = structure(arguments,identity=True)
        self.entries = [(path,value,pool.reference(value),value._version) for path,value in tensors_in(arguments)]

    def check(self):
        assert structure(self.arguments,identity=True) == self.identity,'Input object/pointer/layout changed'
        for path,value,reference,version in self.entries:
            assert value._version == version,path
            assert torch.equal(value.contiguous().view(torch.uint8),reference.contiguous().view(torch.uint8)),path


def exact_inputs(actual,expected):
    """Compare byte values/layout, recording only intended derivative-flag changes."""
    assert base.same_value(actual,expected)
    changes = []
    def compare(a,b,path):
        if torch.is_tensor(a):
            assert torch.is_tensor(b)
            aa,bb = structure(a),structure(b)
            if aa['requires_grad'] != bb['requires_grad']:
                changes.append(dict(path=path,actual=aa['requires_grad'],reference=bb['requires_grad']))
            aa.pop('requires_grad'); bb.pop('requires_grad')
            assert aa == bb,path
            assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)),path
        elif isinstance(a,dict):
            assert a.keys() == b.keys()
            for k in a: compare(a[k],b[k],path+'/'+str(k))
        elif isinstance(a,(tuple,list)):
            assert type(a) is type(b) and len(a) == len(b)
            for i,(x,y) in enumerate(zip(a,b)): compare(x,y,path+'/'+str(i))
        else:
            assert type(a) is type(b) and a == b,path
    compare(actual,expected,'kwargs')
    return dict(byte_values_equal=True,layouts_equal_except_recorded_flags=True,
        requires_grad_differences=changes,actual_layout=structure(actual),reference_layout=structure(expected))


class ForwardObserver:
    """Observe only public scalar counts; return the exact original return object."""
    def __init__(self,module=native_module,log_path=None):
        self.module,self.original = module,module.forward
        self.records,self.context,self.log_path = [],None,log_path

    @contextmanager
    def active(self):
        def wrapped(*args,**kwargs):
            returned = self.original(*args,**kwargs)
            assert isinstance(returned,tuple) and len(returned) == 8
            assert self.context is not None
            assert isinstance(returned[5],int) and isinstance(returned[6],int)
            self.records.append(dict(**self.context,n_instances=returned[5],n_buckets=returned[6]))
            if self.log_path is not None:
                with self.log_path.open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(self.records[-1])+'\n')
            return returned
        assert self.module.forward is self.original
        self.module.forward = wrapped
        try:
            yield self
        finally:
            self.module.forward = self.original
        assert self.module.forward is self.original

    def call(self,arguments,context):
        self.context = context
        before = len(self.records)
        try:
            image = native_fn(**arguments)
        finally:
            self.context = None
        assert len(self.records) == before+1
        return image,self.records[-1]


def projection_record(features,g_z,g_beta):
    products = [g_z]+[features[:,j:j+1]*g_z for j in range(5)]
    rows=[]
    for j,contribution in enumerate(products):
        p32 = contribution.sum()
        c64 = g_z.double() if j==0 else features[:,j-1:j].double()*g_z.double()
        p64 = c64.sum(); a = float(g_beta[j]); b = float(p32); c = float(p64)
        def relative(x,y):
            denominator = max(abs(x),abs(y))
            return abs(x-y)/denominator if denominator else None
        rows.append(dict(coordinate=j,analytic=a,projection_original_dtype=b,projection_float64=c,
            abs_error_original_dtype=abs(a-b),relative_error_original_dtype=relative(a,b),
            abs_error_float64=abs(a-c),relative_error_float64=relative(a,c),
            original_dtype_minus_float64=b-c,
            cancellation_original_dtype=float(contribution.abs().sum())/abs(b) if b else None,
            cancellation_float64=float(c64.abs().sum())/abs(c) if c else None,
            zero_projection_original_dtype=b==0,zero_projection_float64=c==0,
            sum_absolute_contributions_original_dtype=float(contribution.abs().sum()),
            sum_absolute_contributions_float64=float(c64.abs().sum())))
    return rows


def cpu_check():
    assert not torch.cuda.is_initialized()
    f = torch.arange(20,dtype=torch.float64,device='cpu').reshape(4,5)/20-.3
    z = torch.zeros(4,1,dtype=torch.float64,device='cpu',requires_grad=True)
    beta = torch.zeros(6,dtype=torch.float64,device='cpu',requires_grad=True)
    def objective(a,b):
        offset = a+six.conditioned_delta(f,b)
        return ((offset+f[:,:1]).sigmoid().square()).sum()
    assert torch.autograd.gradcheck(objective,(z,beta),eps=1e-6,atol=1e-7,rtol=1e-5)
    gz,gb = torch.autograd.grad(objective(z,beta),(z,beta))
    projected = torch.cat([gz.sum().reshape(1),(f*gz).sum(0)])
    assert torch.equal(gb,projected) and z.grad is beta.grad is None
    x = torch.arange(12.,device='cpu').reshape(3,4).t()
    pool=InputPool(); guard=InputGuard({'x':x},pool); second=InputGuard({'x':x.detach()},pool)
    assert len(pool.clones)==1;guard.check();second.check()
    x.data[0,0] = -0.
    try: guard.check()
    except AssertionError: pass
    else: raise AssertionError('Byte guard missed signed-zero mutation')
    returned = (object(),object(),object(),object(),object(),7,3,object())
    def fake(*args,**kwargs): return returned
    module=SimpleNamespace(forward=fake);observer=ForwardObserver(module)
    with observer.active():
        observer.context={'stage':'cpu'}
        assert module.forward() is returned
    assert module.forward is fake and observer.records[0]['n_instances']==7
    try:
        with observer.active(): raise RuntimeError('restore test')
    except RuntimeError: pass
    assert module.forward is fake
    assert len(parameter_states())==25 and len(replay_schedule())==108
    assert len({s['id'] for s in parameter_states()})==25
    # Independent quadratic objective has exact central slopes and known curvature.
    slopes={0:.2,2:-.3}
    records={}
    for state in parameter_states():
        e,s=state['epsilon'],state['sign']
        records[state['id']]=dict(mse=1.+s*e*slopes.get(state['coordinate'],0.)+3*e*e,
            image=dict(float_sha256=state['id'],maximum_float_difference=0.),
            counts=[dict(n_instances=5,n_buckets=2) for _ in range(2)])
    replay=[dict(**spec,**records[spec['state']]) for spec in replay_schedule()]
    analytic=[dict(g_beta=[.2,0.,-.3,0.,0.,0.]) for _ in range(3)]
    summary=summarize_measurements(analytic,records,replay)
    for group in summary['directional_groups']:
        for triplet in group['triplets']:
            assert abs(triplet['central']-slopes[group['coordinate']])<1e-10
            assert abs(triplet['plus_minus_gap']-6*group['epsilon'])<1e-10
        assert all(abs(v-slopes[group['coordinate']])<1e-10 for v in group['empirical_slope_ranges']['central'])
    assert summary['state_ranges']['zero']['observations']==37
    assert not torch.cuda.is_initialized()
    return dict(checks_passed=True,double_chain_gradcheck=True,same_graph_chain_exact=True,
        original_grad_fields_none=True,shared_clone_pool_deduplicates=True,byte_guard_detects_signed_zero=True,
        observer_returns_same_object_and_restores_on_exception=True,states=25,replays=108,
        quadratic_one_sided_and_central_slopes_and_observed_ranges_correct=True,
        cuda_initialized=False,scope='CPU algebra/bookkeeping only; not validation of native backward.')


def verify_failure():
    assert sha(Path(six.__file__)) == SIX_SHA and sha(DESIGN) == DESIGN_SHA
    reviewed.reviewed_evidence()
    protocol=read(six.SMOKE/'protocol.json'); fd=read(six.SMOKE/'native_gradient_audit.json')
    assert fd['coordinates']==DIRECTIONS and fd['frame']==FRAME and not fd['checks_passed'] and fd['optimizer_steps']==0
    assert fd['beta_reset_zero'] and fd['rng_restored'] and fd['frozen_model_gradients_all_none']
    assert not (six.SMOKE/'complete.json').exists() and not (six.SMOKE/'training.jsonl').exists()
    for group in fd['coordinate_tests']:
        assert [r['epsilon'] for r in group['finite_differences']]==ORIGINAL_EPS
        assert not group['checks_passed'] and not any(r['relative_error']<.05 for r in group['finite_differences'])
    failure=read(FAIL_AUDIT); native_review=read(NATIVE_REVIEW)
    assert failure['audit_checks_passed'] and not failure['smoke_passed'] and failure['optimizer_steps']==0
    assert native_review['checks_passed'] and not native_review['smoke_gate_passed']
    assert native_review['native_sha256']==protocol['native_binary_sha256']
    verify_files(native_review['input_sha256'])
    verify_files(protocol['source_sha256']);verify_files(protocol['reviewed_input_sha256'])
    return protocol,fd,native_review


def prepare():
    assert not torch.cuda.is_initialized() and not OUT.exists(),'Preserve old diagnostic evidence'
    original,fd,native_review=verify_failure()
    source=dict(original['source_sha256'])
    files=[Path(__file__),DESIGN,FAIL_AUDIT,NATIVE_REVIEW,NATIVE_REVIEW.with_suffix('.md'),
           ROOT/'deployment/audit_shared_opacity_ir_repeatability.py',Path(rasterization.__file__),
           ROOT/'src/Datasets/PlenopticVideoBlender.py',ROOT/'src/Datasets/Base.py',ROOT/'src/Datasets/utils.py']
    for evidence in native_review['source_evidence']:
        assert sha(ROOT/evidence['file'])==evidence['sha256']
        source[evidence['file']]=evidence['sha256']
    source.update({rel(p):sha(p) for p in files})
    inputs=dict(original['reviewed_input_sha256'])
    inputs.update(native_review['input_sha256'])
    inputs.update({rel(p):sha(p) for p in six.SMOKE.iterdir() if p.is_file()})
    rgb_root=ROOT/'dataset/dtg_prepared/HairDryerDark';ir_root=ROOT/'dataset/dtg/HairDryerDark/thermal'
    metadata=read(rgb_root/'transforms_train.json')
    name=Path(metadata['frames'][FRAME]['file_path']).name.replace('_rgb_','_thermal_')
    data=[rgb_root/'transforms_train.json',rgb_root/'transforms_test.json',rgb_root/'points3d.ply',
        rgb_root/(metadata['frames'][0]['file_path']+'.png'),ir_root/'dataset.json',
        ir_root/'camera'/(name+'.json'),ir_root/'images/2x'/(name+'.png'),Path(native_module.__file__),SOURCE/'prefix.train']
    inputs.update({rel(p):sha(p) for p in data})
    verify_files(source);verify_files(inputs)
    plan=dict(status='fixed_before_GPU',design_sha256=DESIGN_SHA,source_sha256=source,input_sha256=inputs,
        frame=FRAME,directions=DIRECTIONS,epsilons=EPSILONS,original_gate_epsilons=ORIGINAL_EPS,
        original_gate_relative_threshold=.05,old_gate_passed=False,new_threshold_or_automatic_acceptance=False,
        parameter_states=parameter_states(),replay_schedule=replay_schedule(),chain_repeats=3,
        cache_capture_images=25,chain_reference_images=3,chain_graph_images=3,replay_images=108,
        expected_native_forward_calls=278,minimum_free_vram_mib=8192,
        runtime_expected=original['runtime'],native_binary_sha256=original['native_binary_sha256'],
        original_failure=fd,checkpoint_sha256=base.CHECKPOINT_SHA,optimizer_steps=0,
        target='Only rectified official train IR frame8; crop x48/y40; double-reduced MSE exactly as failed gate.',
        zero_graph='independent z[N,1] + conditioned_delta(frozen_f, beta[6]); autograd.grad(loss,(z,beta)) once per graph',
        native_observer='Transparent temporary _C.forward wrapper; return original tuple unchanged; only n_instances and n_buckets observed; no opaque buffer hashes.',
        clone_pool='Shared GPU clone references for identical storage/layout; every actual kwargs object retained and byte/identity checked after each pass.',
        empirical_interval='Observed min/max of each state only; slope bounds by interval subtraction; not CI or exhaustive stochastic range.',
        decoder_boundary='End-to-end objective includes frozen nonlinear decoder and piecewise palette floor/interpolation; FD differences cannot automatically be attributed to native.',
        no_main_validation_or_test_pixels=True,no_training_or_backend_change=True,no_full_authorization=True,
        cpu_checks=cpu_check())
    assert not torch.cuda.is_initialized()
    OUT.mkdir();write(OUT/'protocol.json',plan)
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(OUT/'protocol.json'),source_sha256=sha(Path(__file__)),cuda_initialized=False)),flush=True)


def target_frame8():
    rgb_root=ROOT/'dataset/dtg_prepared/HairDryerDark';ir_root=ROOT/'dataset/dtg/HairDryerDark/thermal'
    frame=read(rgb_root/'transforms_train.json')['frames'][FRAME]
    name=Path(frame['file_path']).name.replace('_rgb_','_thermal_')
    assert name in set(read(ir_root/'dataset.json')['train_ids'])
    cam=read(ir_root/'camera'/(name+'.json'));f=cam['focal_length']/2
    cx,cy=np.array(cam['principal_point'])/2
    K=np.array([[f,cam['skew']/2,cx],[0,f*cam['pixel_aspect_ratio'],cy],[0,0,1.]])
    k1,k2,k3=cam['radial_distortion']
    im=cv2.imread(str(ir_root/'images/2x'/(name+'.png')))
    im=cv2.undistort(im,K,np.array([k1,k2,*cam['tangential_distortion'],k3]))[12:-12,12:-12]
    return torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1)[:,40:-40,48:-48]


def mse(image,target):
    return (image.double()-target.to(image).double()/255).square().mean()


def make_arguments(field,view,features,opacity):
    gs=field.trainer.model.gaussians;g=lambda v:v.detach()
    extended=torch.cat([features,torch.ones_like(features[:,:1])],1)
    return [dict(spatial_means=g(gs.spatial_means),temporal_means=g(gs.temporal_means),
        spatial_scales=g(gs.raw_spatial_scales),temporal_scales=g(gs.raw_temporal_scales),
        left_isoclinic_rotations=g(gs.raw_left_isoclinic_rotations),right_isoclinic_rotations=g(gs.raw_right_isoclinic_rotations),
        opacities=opacity,sh_coefficients_0=base.rgb_to_sh0(extended[:,start:start+3])[:,None].contiguous(),
        sh_coefficients_rest=g(gs.sh_coefficients_rest),densification_info=torch.empty(0),
        rasterizer_settings=base.extract_settings(view,1,extended.new_zeros(3))) for start in [0,3]]


@torch.no_grad()
def capture(field,view,features,observer,pool,stage,state):
    arguments,outputs,guards,counts=[],[],[],[]
    delta=six.conditioned_delta(features,field.beta)
    expected=make_arguments(field,view,features,field.trainer.model.gaussians.raw_opacities.detach()+delta)
    checks=[]
    def call(**kwargs):
        number=len(arguments)
        checks.append(exact_inputs(kwargs,expected[number]))
        assert not checks[-1]['requires_grad_differences']
        guard=InputGuard(kwargs,pool)
        output,count=observer.call(kwargs,dict(stage=stage,state=state,pass_index=number))
        guard.check();arguments.append(kwargs);outputs.append(output);guards.append(guard);counts.append(count)
        return output
    with patch.object(base,'diff_rasterize',side_effect=call):
        image,*_=field.render(view)
    assert base.diff_rasterize is native_fn and len(arguments)==2
    assert arguments[0]['opacities'] is arguments[1]['opacities']
    latent=torch.cat(outputs,0);common,_=field.observe(latent,view)
    assert torch.equal(common,image)
    return dict(arguments=arguments,guards=guards,image=image,latent=latent,counts=counts,
        checks=checks,delta_record=base.nested_record(delta),common_decoder_exact=True)


def summarize_measurements(chain_rows,captures,replays):
    state_ranges={}
    for state in parameter_states():
        key=state['id'];rows=[captures[key]]+[r for r in replays if r['state']==key]
        values=[r['mse'] for r in rows]
        state_ranges[key]=dict(observations=len(rows),mse_min=min(values),mse_max=max(values),
            mse_span=max(values)-min(values),image_hashes=sorted({r['image']['float_sha256'] for r in rows}),
            maximum_image_difference_from_first=max(r['image']['maximum_float_difference'] for r in rows),
            counts=[dict(pass_index=p,n_instances_min=min(r['counts'][p]['n_instances'] for r in rows),
                n_instances_max=max(r['counts'][p]['n_instances'] for r in rows),
                n_buckets_min=min(r['counts'][p]['n_buckets'] for r in rows),
                n_buckets_max=max(r['counts'][p]['n_buckets'] for r in rows)) for p in [0,1]])
    groups=[]
    for c in DIRECTIONS:
        analytic=[row['g_beta'][c] for row in chain_rows]
        for epsilon in EPSILONS:
            triplets=[]
            for repeat in range(3):
                selected=[r for r in replays if r['coordinate']==c and r['epsilon']==epsilon and r['repeat']==repeat]
                assert len(selected)==3
                losses={r['label']:r['mse'] for r in selected}
                plus=(losses['plus']-losses['zero'])/epsilon
                minus=(losses['zero']-losses['minus'])/epsilon
                central=(losses['plus']-losses['minus'])/(2*epsilon)
                triplets.append(dict(repeat=repeat,order=[r['label'] for r in selected],losses=losses,
                    slope_plus=plus,slope_minus=minus,central=central,plus_minus_gap=plus-minus,
                    central_minus_chain_analytic=[central-a for a in analytic]))
            zero=state_ranges['zero'];pos=state_ranges[state_id(c,epsilon,1)];neg=state_ranges[state_id(c,epsilon,-1)]
            groups.append(dict(coordinate=c,epsilon=epsilon,original_gate_epsilon=epsilon in ORIGINAL_EPS,
                analytic_same_graph_repeats=analytic,triplets=triplets,
                empirical_slope_ranges=dict(plus=[(pos['mse_min']-zero['mse_max'])/epsilon,(pos['mse_max']-zero['mse_min'])/epsilon],
                    minus=[(zero['mse_min']-neg['mse_max'])/epsilon,(zero['mse_max']-neg['mse_min'])/epsilon],
                    central=[(pos['mse_min']-neg['mse_max'])/(2*epsilon),(pos['mse_max']-neg['mse_min'])/(2*epsilon)])))
    return dict(state_ranges=state_ranges,directional_groups=groups,
        range_scope='Captured first reference plus all scheduled replays of each state; zero is shared across all groups. Finite observed ranges, not confidence intervals or automatic acceptance.')


def run():
    plan=read(OUT/'protocol.json');plan_sha=sha(OUT/'protocol.json')
    assert not (OUT/'execution.json').exists(),'Preserve a previous execution attempt'
    assert plan['parameter_states']==parameter_states() and plan['replay_schedule']==replay_schedule()
    verify_files(plan['source_sha256']);verify_files(plan['input_sha256']);verify_failure();unchanged_backend()
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free>=plan['minimum_free_vram_mib']
    write(OUT/'execution.json',dict(protocol_sha256=plan_sha,free_vram_mib=free,optimizer_steps=0))
    trainer=field=z=None;arrays={};chain_rows=[];captures={};replays=[];cache={};stage='setup'
    original_forward=native_module.forward;started=time.monotonic()
    try:
        sys.argv=[sys.argv[0]]
        base.Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
        torch.set_num_threads(2)
        assert reviewed.runtime_record()==plan['runtime_expected']
        assert sha(Path(native_module.__file__))==plan['native_binary_sha256']
        dataset=base.Datasets.get_dataset(dataset_type=base.Framework.config.GLOBAL.DATASET_TYPE,path=base.Framework.config.DATASET.PATH)
        view=next(v for v in dataset.data['train'] if v.frame_idx==FRAME)
        target=target_frame8()
        trainer=torch.load(SOURCE/'prefix.train',weights_only=False)
        assert trainer.model.num_iterations_trained==30000 and trainer.renderer.model is trainer.model
        frozen=base.complete_snapshot(trainer)
        assert frozen['gradients_all_none'] and frozen==read(six.SMOKE/'frozen_state_before.json')
        field=six.FeatureConditionedOpacity(trainer);features=field.frozen_features(view)
        assert not features.requires_grad and features.shape==(len(trainer.model.gaussians.raw_opacities),5)
        beta_hash=digest(field.beta);rng_hash=digest(base.rng_state())
        write(OUT/'state_before.json',dict(model=frozen,rng_sha256=rng_hash,beta_sha256=beta_hash,
            decoder_sha256=field.decoder_initial_hash,features=base.nested_record(features),target=base.nested_record(target)))
        def guards():
            assert base.complete_snapshot(trainer)==frozen
            assert digest(base.rng_state())==rng_hash and digest(field.beta)==beta_hash and field.beta.grad is None
            assert z is None or (z.grad is None and torch.count_nonzero(z)==0)
            field.assert_decoder_frozen();unchanged_backend()
        observer=ForwardObserver(log_path=OUT/'native_counts.jsonl')
        stage='same_graph_chain'
        for repeat in range(3):
            # This transient pool belongs only to the chain graph/reference.
            pool=InputPool()
            with observer.active():
                reference=capture(field,view,features,observer,pool,'chain_reference',f'chain{repeat}')
                z=torch.zeros_like(trainer.model.gaussians.raw_opacities,requires_grad=True)
                offset=z+six.conditioned_delta(features,field.beta)
                opacity=trainer.model.gaussians.raw_opacities.detach()+offset
                arguments=make_arguments(field,view,features,opacity)
                checks=[exact_inputs(a,b) for a,b in zip(arguments,reference['arguments'])]
                assert all(all(change['path']=='kwargs/opacities' for change in c['requires_grad_differences']) for c in checks)
                local_guards=[InputGuard(a,pool) for a in arguments];images=[];counts=[]
                for p,args in enumerate(arguments):
                    image,count=observer.call(args,dict(stage='chain_graph',repeat=repeat,pass_index=p))
                    local_guards[p].check();images.append(image);counts.append(count)
                latent=torch.cat(images,0);image,_=field.observe(latent,view)
                with torch.no_grad():
                    common,_=field.observe(reference['latent'],view)
                    assert torch.equal(common,reference['image'])
                    common_chain,_=field.observe(latent.detach(),view)
                    assert torch.equal(common_chain,image.detach())
                loss=mse(image,target)
                g_z,g_beta=torch.autograd.grad(loss,(z,field.beta))
                assert torch.isfinite(g_z).all() and torch.isfinite(g_beta).all()
                assert z.grad is None and field.beta.grad is None and torch.count_nonzero(z)==0
                for guard in local_guards+reference['guards']:guard.check()
            unchanged_backend()
            arr=array(image);ref=array(reference['image'])
            arrays[f'chain{repeat}_image']=arr;arrays[f'chain{repeat}_reference']=ref
            row=dict(repeat=repeat,mse=float(loss.detach()),g_beta=g_beta.cpu().tolist(),
                g_z=base.nested_record(g_z),g_z_norm=float(g_z.double().norm()),
                projections=projection_record(features,g_z,g_beta),counts=counts,
                reference_counts=reference['counts'],native_inputs=checks,common_latent_decoder_exact=True,
                z_still_zero_and_original_leaf_grad_fields_none=True,
                independent_image=float_record(arr,ref),no_chain_tolerance_or_acceptance=True)
            chain_rows.append(row);write(OUT/'chain.json',chain_rows)
            del offset,opacity,arguments,local_guards,images,counts,latent,image,loss,g_z,g_beta,reference,pool,z,guard,args,common,common_chain
            z=None;guards()
        stage='cache_capture';pool=InputPool()
        with observer.active():
            for state in parameter_states():
                with torch.no_grad():
                    field.beta.zero_()
                    if state['sign']:field.beta[state['coordinate']]=state['sign']*state['epsilon']
                item=capture(field,view,features,observer,pool,'cache_capture',state['id'])
                arr=array(item['image']);arrays['capture_'+state['id']]=arr
                captures[state['id']]=dict(state=state['id'],parameter=state,beta=field.beta.detach().cpu().tolist(),
                    mse=float(mse(item['image'],target)),image=float_record(arr,arr),counts=item['counts'],
                    native_inputs=item['checks'],delta=item['delta_record'],latent=base.nested_record(item['latent']),
                    common_decoder_exact=item['common_decoder_exact'])
                del item['image'],item['latent']
                cache[state['id']]=item
                write(OUT/'captures.json',captures)
            with torch.no_grad():field.beta.zero_()
        for item in cache.values():
            for guard in item['guards']:guard.check()
        guards();write(OUT/'captures.json',captures)
        cache_info=dict(states=len(cache),gpu_reference_clone_bytes=pool.bytes,
            distinct_reference_clones=len(pool.clones),allocated_vram_mib_after_cache=torch.cuda.memory_allocated()/2**20,
            same_cached_objects_retained=True,not_counted_in_108_replays=True)
        write(OUT/'cache_info.json',cache_info)
        stage='fixed_object_replays'
        with observer.active(),torch.no_grad():
            for number,spec in enumerate(replay_schedule()):
                item=cache[spec['state']];images=[];counts=[]
                for p,args in enumerate(item['arguments']):
                    item['guards'][p].check()
                    image,count=observer.call(args,dict(stage='fixed_object_replay',replay=number,pass_index=p,**spec))
                    item['guards'][p].check();images.append(image);counts.append(count)
                latent=torch.cat(images,0);image,_=field.observe(latent,view);arr=array(image)
                arrays[f'replay{number:03d}']=arr
                row=dict(number=number,**spec,mse=float(mse(image,target)),counts=counts,
                    image=float_record(arr,arrays['capture_'+spec['state']]))
                replays.append(row)
                with (OUT/'replays.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
                if (number+1)%9==0:print(json.dumps(dict(stage=stage,replays=number+1,coordinate=spec['coordinate'],epsilon=spec['epsilon'])),flush=True)
        stage='final_guards';guards()
        for item in cache.values():
            for guard in item['guards']:guard.check()
        verify_files(plan['source_sha256']);verify_files(plan['input_sha256']);verify_failure()
        assert sha(OUT/'protocol.json')==plan_sha and native_module.forward is original_forward
        assert len(chain_rows)==3 and len(captures)==25 and len(replays)==108 and len(observer.records)==278
        write(OUT/'native_counts.json',observer.records)
        write(OUT/'state_after.json',dict(model=base.complete_snapshot(trainer),rng_sha256=digest(base.rng_state()),beta_sha256=digest(field.beta)))
        np.savez_compressed(OUT/'images_local.npz',**arrays)
        summary=summarize_measurements(chain_rows,captures,replays)
        result=dict(status='complete',checks_passed=True,checks_scope='Control/state/input consistency only; not proof of native backward correctness or old smoke acceptance.',
            optimizer_steps=0,old_smoke_gate_passed=False,old_gate_threshold=.05,automatic_training_authorization=False,
            protocol_sha256=plan_sha,chain=chain_rows,measurements=summary,cache=cache_info,
            native_forward_calls=len(observer.records),native_observer_restored=True,opaque_buffers_hashed=False,
            original_model_optimizer_sampler_flags_grad_rng_unchanged=True,decoder_unchanged=True,beta_and_z_zero=True,
            source_input_native_files_unchanged=True,only_ir_frame8_pixels_decoded=True,
            image_arrays_local_only=dict(path='images_local.npz',sha256=sha(OUT/'images_local.npz'),arrays=len(arrays)),
            peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-started,
            interpretation=plan['decoder_boundary'],no_new_chain_or_fd_acceptance_tolerance=True)
        write(OUT/'result.json',result)
        print(json.dumps(dict(status='complete',result=str(OUT/'result.json'),replays=108,old_gate_passed=False)),flush=True)
        base.Framework.teardown()
    except BaseException as error:
        # Preserve partial observations and record guards individually; never rerun.
        failure=dict(stage=stage,error_type=type(error).__name__,error=str(error),optimizer_steps=0,
            complete_written=(OUT/'result.json').exists(),old_smoke_gate_passed=False,
            native_forward_restored=native_module.forward is original_forward,
            chain_rows=chain_rows,captured_states=list(captures),replay_count=len(replays))
        if field is not None:
            failure['beta_before_cleanup']=field.beta.detach().cpu().tolist()
            with torch.no_grad():field.beta.zero_()
            failure['beta_after_cleanup_zero']=bool(torch.count_nonzero(field.beta)==0)
        if z is not None:failure['z_zero']=bool(torch.count_nonzero(z)==0)
        if trainer is not None:
            try:
                failure['state_equal']=base.complete_snapshot(trainer)==frozen
                failure['rng_equal']=digest(base.rng_state())==rng_hash
            except Exception as guard_error:failure['guard_error']=str(guard_error)
        write(OUT/'partial_captures.json',captures)
        write(OUT/'partial_replays.json',replays)
        if arrays:
            np.savez_compressed(OUT/'partial_images_local.npz',**arrays)
            failure['partial_images_sha256']=sha(OUT/'partial_images_local.npz')
        write(OUT/'execution_failure.json',failure)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu-check',action='store_true');mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.cpu_check:print(json.dumps(cpu_check(),indent=2),flush=True)
    elif args.prepare:prepare()
    else:run()
