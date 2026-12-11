"""Fixed-budget forward-only six-beta coordinate probe; never accepts the old FD gate."""
import argparse
from contextlib import contextmanager
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import diagnose_feature_opacity_fixed_cotangent_vjp as vjp

previous,base,six,reviewed=vjp.previous,vjp.base,vjp.six,vjp.reviewed
ROOT,REPORTS,SOURCE=vjp.ROOT,vjp.REPORTS,vjp.SOURCE
sha,read,write,digest=vjp.sha,vjp.read,vjp.write,vjp.digest
OUT=REPORTS/'ir_feature_opacity_derivative_free_coordinate_v2_20261106'
V1_OUT=REPORTS/'ir_feature_opacity_derivative_free_coordinate_20261106'
V2_FIX=REPORTS/'ir_feature_opacity_derivative_free_v2_fix_20261106.json'
V2_FIX_SHA='fba9e3173d4f01b67e91a9810b3b02925478554640b5692844db914424f9675e'
DESIGN=REPORTS/'ir_feature_opacity_derivative_free_coordinate_design_20261106.md'
DESIGN_SHA='3c1adda72e5bc9a7b353b5aafbde3f980ff9e1a8f6708f7debf23091fbbf59cc'
IMPLEMENTATION_REVIEW=REPORTS/'ir_feature_opacity_derivative_free_implementation_review_20261106.json'
IMPLEMENTATION_REVIEW_SHA='289a9971fc4e466d73dafbdfd24fb1a7c455f5ca3ab2419652aaa0b032f26ee1'
VJP_SHA='a1262fdd115d34673a340c3b7829fa422ac164a8c27aada50e35c73c42882b87'
VJP_RESULT_SHA='ea9ce0cb8d5b9c9f63d0b01c6ce5fbadf78fbc5920ab4d5ad11b23caf732ae11'
VJP_REVIEW=REPORTS/'ir_feature_opacity_fixed_cotangent_vjp_root_review_20261106.json'
VJP_ANALYSIS=REPORTS/'ir_feature_opacity_fixed_cotangent_vjp_analysis_20261106.json'
VJP_ANALYSIS_SHA='564e35efb23d0eb9648778172e7b7ea84205e201e801891d2a4384741faf112b'
VJP_ANALYSIS_MD_SHA='9eeda39e57fa3e73f689f611d107f19f64cd5252a944ca7d0d82b85a3a48a82d'
VJP_ANALYSIS_SOURCE=ROOT/'deployment/analyze_feature_opacity_fixed_cotangent_vjp.py'
RGB_ROOT=ROOT/'dataset/dtg_prepared/HairDryerDark'
IR_ROOT=ROOT/'dataset/dtg/HairDryerDark/thermal'
STEPS=[.05,.025,.0125,.00625]
OBJECTIVE='.8 * mean(abs(unclamped_prediction-target)) + .2 * fused_DSSIM(unclamped_prediction,target)'


def canonical_beta(beta):
    value=np.asarray(beta,dtype=np.float32)
    assert value.shape==(6,) and np.isfinite(value).all()
    return value.copy().tolist()


def displaced(center,coordinate,step,sign):
    value=np.asarray(center,dtype=np.float32).copy()
    value[coordinate]+=np.float32(sign*step)
    return canonical_beta(value)


def select(incumbent,plus,minus):
    values=[float(x) for x in [incumbent,plus,minus]]
    assert all(math.isfinite(x) for x in values),'Non-finite candidate objective'
    minimum=min(values)
    winner='incumbent' if values[0]==minimum else ('plus' if values[1]==minimum else 'minus')
    return winner,dict(exact_minimum=minimum,incumbent_tied_for_minimum=values[0]==minimum and values.count(minimum)>1,
        plus_minus_exact_tie=values[1]==values[2],no_tolerance=True)


def search(evaluate,on_decision):
    """Pure fixed schedule. Evaluation callbacks may persist observations but cannot choose candidates."""
    center=canonical_beta([0]*6)
    initial=evaluate(center,dict(index=0,label='initial_fit',sweep=None,coordinate=None,step=None,sign=0,center=center))
    incumbent=initial;decisions=[];index=1
    for sweep,step in enumerate(STEPS):
        for coordinate in range(6):
            old_center=center.copy();old=incumbent
            plus_beta=displaced(old_center,coordinate,step,1)
            minus_beta=displaced(old_center,coordinate,step,-1)
            plus=evaluate(plus_beta,dict(index=index,label=f'candidate_{index:02d}',sweep=sweep,coordinate=coordinate,
                step=step,sign=1,center=old_center));index+=1
            minus=evaluate(minus_beta,dict(index=index,label=f'candidate_{index:02d}',sweep=sweep,coordinate=coordinate,
                step=step,sign=-1,center=old_center));index+=1
            winner,tie=select(old['objective'],plus['objective'],minus['objective'])
            center={'incumbent':old_center,'plus':plus_beta,'minus':minus_beta}[winner].copy()
            incumbent={'incumbent':old,'plus':plus,'minus':minus}[winner]
            row=dict(number=len(decisions),sweep=sweep,coordinate=coordinate,step=step,center=old_center,
                candidates=dict(plus=plus_beta,minus=minus_beta),evaluation_ids=dict(incumbent=old['id'],plus=plus['id'],minus=minus['id']),
                observed_objectives=dict(incumbent=old['objective'],plus=plus['objective'],minus=minus['objective']),
                selected=winner,tie=tie,accepted=winner!='incumbent',result_beta=center.copy(),
                cached_objective=incumbent['objective'],cached_evaluation_id=incumbent['id'])
            decisions.append(row);on_decision(row,center.copy())
    assert index==49 and len(decisions)==24
    return dict(initial=initial,incumbent=incumbent,beta=center,decisions=decisions,evaluations=index)


def split_metadata():
    original=read(SOURCE/'protocol.json');constant=read(base.CONSTANT_REPORT)
    old=read(reviewed.OLD_SMOKE/'protocol.json');ids=original['training_indices']
    assert len(ids)==len(set(ids))==640 and not original['official_test_used']
    assert set(ids).isdisjoint(original['validation_indices'])
    subsets={'fit':sorted(i for i in ids if i%64>=8),'check':sorted(i for i in ids if i%64<8)}
    assert [len(subsets[x]) for x in ['fit','check']]==[544,96]
    for name,indices in subsets.items():
        assert indices==constant['split'][name+'_indices']==old[name+'_indices']
    assert original['arguments']['ir_crop_x']==48 and original['arguments']['ir_crop_y']==40
    assert all(i in subsets['fit'] for i in six.DIAGNOSTIC_FRAMES)
    frames=read(RGB_ROOT/'transforms_train.json')['frames']
    permitted=set(read(IR_ROOT/'dataset.json')['train_ids'])
    names={i:Path(frames[i]['file_path']).name.replace('_rgb_','_thermal_') for i in ids}
    assert len(set(names.values()))==640 and all(n in permitted for n in names.values())
    return subsets,names


def dependencies():
    assert sha(V2_FIX)==V2_FIX_SHA
    fix=read(V2_FIX);previous.verify_files(fix['protected_file_sha256'])
    failed=read(V1_OUT/'execution_failure.json')
    assert failed['stage']=='setup' and failed['error_type']=='AttributeError'
    assert failed['frame_evaluations']==failed['native_calls']==failed['coordinate_decisions']==0
    assert not failed['completed_evaluations'] and not (V1_OUT/'complete.json').exists()
    prior_exit=read(REPORTS/'ir_feature_opacity_derivative_free_exit_20261106.json')
    assert prior_exit['pid']==23432 and prior_exit['exit_code']==1
    assert sha(DESIGN)==DESIGN_SHA and sha(IMPLEMENTATION_REVIEW)==IMPLEMENTATION_REVIEW_SHA
    assert sha(Path(vjp.__file__))==VJP_SHA and sha(vjp.OUT/'result.json')==VJP_RESULT_SHA
    decision=read(IMPLEMENTATION_REVIEW);result=read(vjp.OUT/'result.json');plan=read(vjp.OUT/'protocol.json')
    approval=read(VJP_REVIEW)
    assert decision['status']=='approved_implementation_and_cpu_checks_only'
    assert decision['fixed_q_result_sha256']==VJP_RESULT_SHA and decision['old_smoke_gate_remains_failed']
    assert decision['design_sha256']==DESIGN_SHA and decision['planned_fit_evaluations']==27200
    assert decision['planned_final_check_evaluations']==192
    assert approval['source_sha256']==VJP_SHA and approval['protocol_sha256']==sha(vjp.OUT/'protocol.json')
    assert result['status']=='complete' and result['checks_passed'] and result['native_forward_calls']==278
    assert result['optimizer_steps']==0 and not result['old_gate_passed'] and result['source_input_files_unchanged']
    assert result['original_model_optimizer_sampler_flags_grad_rng_unchanged'] and result['q0_bytewise_unchanged']
    assert sha(VJP_ANALYSIS)==VJP_ANALYSIS_SHA and sha(VJP_ANALYSIS.with_suffix('.md'))==VJP_ANALYSIS_MD_SHA
    analysis=read(VJP_ANALYSIS)
    assert analysis['status']=='independent_scalar_recomputation' and analysis['checks_passed']
    assert analysis['driver_sha256']==VJP_SHA and analysis['protocol_sha256']==sha(vjp.OUT/'protocol.json')
    assert analysis['input_files'][previous.rel(vjp.OUT/'result.json')]['sha256']==VJP_RESULT_SHA
    assert sha(VJP_ANALYSIS_SOURCE)==analysis['analysis_source_sha256']
    assert analysis['counts']==dict(chain_graphs=3,captures=25,replays=108,native_calls_reported=278)
    assert len(analysis['directional_groups'])==12 and len(analysis['chain'])==3 and len(analysis['state_ranges'])==25
    assert analysis['state_model_rng_beta_identical'] and analysis['zero_optimizer_steps'] and not analysis['old_gate_passed']
    vjp.dependencies(vjp.MICRO_AUDIT,vjp.MICRO_AUDIT_SHA)
    previous.verify_files(plan['source_sha256']);previous.verify_files(plan['input_sha256'])
    return plan,split_metadata()


def assert_rgb_unloaded(groups):
    """Inspect lazy storage only: View.rgb would load pixels and transfer the Tensor."""
    for group in groups:
        for view in group:
            image_data=view._rgb
            assert image_data is None or image_data._data is None


def cpu_check():
    assert not torch.cuda.is_initialized()
    assert select(1.,1.,2.)[0]=='incumbent' and select(1.,2.,1.)[0]=='incumbent'
    assert select(2.,1.,1.)[0]=='plus' and select(2.,1.5,1.)[0]=='minus'
    assert select(1.,np.nextafter(1.,0.),2.)[0]=='plus'
    try:select(1.,float('nan'),2.)
    except AssertionError:pass
    else:raise AssertionError('Non-finite selection did not stop')
    calls=[];states=[]
    def evaluate(beta,meta):
        assert beta==canonical_beta(beta)
        calls.append(dict(beta=beta.copy(),meta=meta))
        return dict(id=meta['label'],objective=float(np.square(np.asarray(beta,dtype=np.float64)-.017).sum()))
    result=search(evaluate,lambda row,beta:states.append(beta))
    assert len(calls)==49 and len(states)==24 and result['beta']==states[-1]
    for j,row in enumerate(result['decisions']):
        plus,minus=calls[1+j*2:3+j*2]
        assert plus['meta']['center']==minus['meta']['center']==row['center']
        assert plus['beta']==displaced(row['center'],row['coordinate'],row['step'],1)
        assert minus['beta']==displaced(row['center'],row['coordinate'],row['step'],-1)
        assert row['sweep']==j//6 and row['coordinate']==j%6 and row['step']==STEPS[j//6]
    held=[]
    unchanged=search(lambda beta,meta:dict(id=meta['label'],objective=1.),lambda row,beta:held.append(beta))
    assert all(row['selected']=='incumbent' for row in unchanged['decisions']) and held==[[0.]*6]*24
    denied=Targets({'fit':[8],'check':[0]}, {})
    try:denied.decode('check')
    except AssertionError:pass
    else:raise AssertionError('Check decoding was allowed without a saved endpoint')
    assert denied.decoded=={'fit':[],'check':[]}
    with torch.no_grad(),patch.object(base,'fused_dssim',new=lambda image,target:image.new_tensor(.25)):
        objective=actual_objective(torch.full((3,2,2),2.,device='cpu'),torch.zeros((3,2,2),device='cpu'))
    assert objective['l1']==2. and objective['fused_dssim']==.25
    assert objective['objective']==float(.8*torch.tensor(2.,device='cpu')+.2*torch.tensor(.25,device='cpu'))
    assert 49*544+544==27200 and 27200+2*96==27392 and 27392*2==54784
    from Datasets.utils import ImageData,View
    loader_calls=[]
    def loader_trap(path):
        loader_calls.append(str(path))
        raise RuntimeError('RGB loader trap before pixel decoding or Tensor transfer')
    image_data=ImageData(path=Path(__file__),n_channels=3,load_fn=loader_trap)
    view=View(camera=None,camera_index=0,frame_idx=0,global_frame_idx=0,c2w=np.eye(4,dtype=np.float64),rgb=image_data)
    no_rgb=View(camera=None,camera_index=0,frame_idx=1,global_frame_idx=1,c2w=np.eye(4,dtype=np.float64))
    assert_rgb_unloaded([[view,no_rgb]])
    assert not loader_calls
    image_data._data=torch.zeros(1,device='cpu')
    try:assert_rgb_unloaded([[view]])
    except AssertionError:pass
    else:raise AssertionError('Loaded RGB cache was not rejected')
    image_data._data=None
    try:view.rgb
    except RuntimeError as error:assert str(error)=='RGB loader trap before pixel decoding or Tensor transfer'
    else:raise AssertionError('Real View.rgb did not invoke the loader trap')
    assert loader_calls==[str(Path(__file__))]
    assert_rgb_unloaded([[view,no_rgb]])
    assert len(loader_calls)==1
    assert not torch.cuda.is_initialized()
    return dict(checks_passed=True,cuda_initialized=False,same_center_both_sides=True,exact_tie_rules=True,
        strict_nextafter_improvement_not_rounded=True,nonfinite_stops=True,incumbent_restoration_callback=True,
        check_decode_denied_before_endpoint=True,unclamped_objective_arithmetic_with_cpu_dssim_stub=True,
        actual_view_private_cache_guard_without_loading=True,loaded_cache_rejected=True,
        explicit_view_rgb_getter_reaches_predecode_loader_trap=True,
        fixed_order_49_candidates_24_decisions=True,fit_frames=27200,check_frames=192,native_calls=54784,
        backward_calls=0,new_optimizers=0)


def prepare():
    assert not torch.cuda.is_initialized() and not OUT.exists(),'Preserve previous experiment'
    old,(subsets,names)=dependencies()
    source=dict(old['source_sha256']);inputs=dict(old['input_sha256'])
    inputs[previous.rel(V2_FIX)]=V2_FIX_SHA
    inputs.update(read(V2_FIX)['protected_file_sha256'])
    for path in [Path(__file__),DESIGN,IMPLEMENTATION_REVIEW,VJP_REVIEW,Path(vjp.__file__),VJP_ANALYSIS_SOURCE]:source[previous.rel(path)]=sha(path)
    for path in [VJP_ANALYSIS,VJP_ANALYSIS.with_suffix('.md')]:inputs[previous.rel(path)]=sha(path)
    for path in vjp.OUT.iterdir():
        if path.is_file():inputs[previous.rel(path)]=sha(path)
    for path in [SOURCE/'protocol.json',base.CONSTANT_REPORT,reviewed.OLD_SMOKE/'protocol.json',
            RGB_ROOT/'transforms_train.json',IR_ROOT/'dataset.json']:
        inputs[previous.rel(path)]=sha(path)
    for name in names.values():
        for path in [IR_ROOT/'camera'/(name+'.json'),IR_ROOT/'images/2x'/(name+'.png')]:inputs[previous.rel(path)]=sha(path)
    plan=dict(status='fixed_before_GPU',source_sha256=source,input_sha256=inputs,design_sha256=DESIGN_SHA,
        implementation_review_sha256=IMPLEMENTATION_REVIEW_SHA,vjp_result_sha256=VJP_RESULT_SHA,v2_fix_sha256=V2_FIX_SHA,
        fit_indices=subsets['fit'],check_indices=subsets['check'],split_sha256=digest(subsets),
        frame_names={str(k):v for k,v in names.items()},steps=STEPS,coordinate_order=list(range(6)),
        beta_arithmetic='float32 candidate copied from same center; one coordinate += float32(sign*h)',
        selection='Exact minimum: incumbent tie first; otherwise plus tie first. Cache observed score; no tolerance.',
        objective=OBJECTIVE,frame_reduction='Float64 arithmetic mean of 544 stored actual per-frame float32 objective scalars in sorted frame order.',
        initial_fit_evaluations=544,candidate_fit_evaluations=48*544,final_fit_recheck_evaluations=544,
        fit_frame_evaluations=27200,check_frame_evaluations=192,frame_evaluations=27392,native_forward_calls=54784,
        other_control_native_calls=0,metrics='Original metric_row: float rendering, clamp only for metrics, 8-bit MAE/MSE, mean per-frame PSNR and SSIM.',
        check_rule='Only decode 96 internal check frames after search endpoint, 24 decisions and final beta/hash are saved; beta0 then final, no selection.',
        no_main_validation_or_official_test_pixels=True,old_gate_passed=False,new_tolerance=False,
        runtime_expected=old['runtime_expected'],native_binary_sha256=old['native_binary_sha256'],
        checkpoint_sha256=base.CHECKPOINT_SHA,minimum_free_vram_mib=8192,
        backward_calls=0,optimizer_steps=0,new_optimizers=0,cpu_checks=cpu_check(),requires_root_review=True)
    previous.verify_files(source);previous.verify_files(inputs)
    assert not torch.cuda.is_initialized()
    OUT.mkdir();write(OUT/'protocol.json',plan)
    print(json.dumps(dict(prepared=True,source_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'protocol.json'),cuda_initialized=False)),flush=True)


class Targets:
    """Decode only explicitly permitted split; check access requires a persisted search endpoint."""
    def __init__(self,subsets,names):
        self.subsets,self.names=subsets,names
        self.decoded={'fit':[],'check':[]};self.values={};self.endpoint_sha=None

    def allow_check(self,endpoint_sha):
        assert sha(OUT/'search_endpoint.json')==endpoint_sha
        endpoint=read(OUT/'search_endpoint.json')
        assert endpoint['search_evaluations']==49 and endpoint['coordinate_decisions']==24
        assert sha(OUT/'final_beta.npy')==endpoint['final_beta_file_sha256']
        assert sha(OUT/'decisions.json')==endpoint['decisions_sha256']
        assert sha(OUT/'search_evaluation_index.json')==endpoint['search_evaluation_index_sha256']
        assert len(read(OUT/'search_evaluation_index.json'))==49
        self.endpoint_sha=endpoint_sha

    def decode(self,subset):
        assert subset in ['fit','check'] and not self.decoded[subset]
        if subset=='check':
            assert self.endpoint_sha is not None and sha(OUT/'search_endpoint.json')==self.endpoint_sha
        for frame in self.subsets[subset]:
            name=self.names[frame];cam=read(IR_ROOT/'camera'/(name+'.json'))
            f=cam['focal_length']/2;cx,cy=np.array(cam['principal_point'])/2
            K=np.array([[f,cam['skew']/2,cx],[0,f*cam['pixel_aspect_ratio'],cy],[0,0,1.]])
            k1,k2,k3=cam['radial_distortion']
            image=cv2.imread(str(IR_ROOT/'images/2x'/(name+'.png')))
            assert image is not None and image.dtype==np.uint8
            image=cv2.undistort(image,K,np.array([k1,k2,*cam['tangential_distortion'],k3]))[12:-12,12:-12]
            target=torch.from_numpy(image[:,:,::-1].copy()).permute(2,0,1)[:,40:-40,48:-48]
            assert target.device.type=='cpu' and target.dtype==torch.uint8 and target.shape[0]==3
            self.values[frame]=target;self.decoded[subset].append(frame)
        assert self.decoded[subset]==self.subsets[subset]
        write(OUT/'target_decode_audit.json',dict(decoded=self.decoded,endpoint_sha256_before_check=self.endpoint_sha,
            no_main_validation_or_official_test_pixels=True))


class NativeCounter:
    def __init__(self):self.calls=0

    @contextmanager
    def active(self):
        previous.unchanged_backend()
        def call(**kwargs):
            assert not torch.is_grad_enabled()
            output=previous.native_fn(**kwargs)
            self.calls+=1
            return output
        try:
            # A plain replacement avoids Mock retaining 1,088 large kwargs per evaluation.
            with patch.object(base,'diff_rasterize',new=call):yield
        finally:previous.unchanged_backend()


def actual_objective(image,target):
    l1=(image-target).abs().mean();dssim=base.fused_dssim(image,target)
    value=.8*l1+.2*dssim
    assert all(bool(torch.isfinite(x)) for x in [l1,dssim,value])
    return dict(objective=float(value),l1=float(l1),fused_dssim=float(dssim))


def paired(before,after):
    keys=['objective','psnr','ssim','mae','mse']
    assert before['indices']==after['indices']
    rows=[dict(frame=a['frame'],**{k:b[k]-a[k] for k in keys}) for a,b in zip(before['frame_rows'],after['frame_rows'])]
    return dict(frames=len(rows),difference={k:after[k]-before[k] for k in keys},frame_rows=rows,
        improved_frames={k:sum(r[k]>0 if k in ['psnr','ssim'] else r[k]<0 for r in rows) for k in keys})


@torch.no_grad()
def run():
    plan=read(OUT/'protocol.json');plan_sha=sha(OUT/'protocol.json')
    assert not (OUT/'execution.json').exists(),'Never overwrite an earlier run'
    assert plan['steps']==STEPS and plan['coordinate_order']==list(range(6)) and plan['objective']==OBJECTIVE
    previous.verify_files(plan['source_sha256']);previous.verify_files(plan['input_sha256'])
    _,(subsets,names)=dependencies()
    assert plan['split_sha256']==digest(subsets) and plan['fit_indices']==subsets['fit'] and plan['check_indices']==subsets['check']
    assert plan['frame_names']=={str(k):v for k,v in names.items()}
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free>=8192
    write(OUT/'execution.json',dict(protocol_sha256=plan_sha,free_vram_mib=free,optimizer_steps=0,backward_calls=0))
    started=time.monotonic();stage='setup';trainer=field=targets=None;counter=NativeCounter();evaluations=[];decisions=[];frame_evaluations=0
    expected_beta=canonical_beta([0]*6);endpoint_sha=None
    try:
        sys.argv=[sys.argv[0]]
        base.Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
        torch.set_num_threads(2)
        assert not torch.is_grad_enabled() and reviewed.runtime_record()==plan['runtime_expected']
        assert sha(Path(previous.native_module.__file__))==plan['native_binary_sha256']
        dataset=base.Datasets.get_dataset(dataset_type=base.Framework.config.GLOBAL.DATASET_TYPE,path=base.Framework.config.DATASET.PATH)
        views={v.frame_idx:v for v in dataset.data['train']}
        assert all(i in views for ids in subsets.values() for i in ids)
        assert_rgb_unloaded(dataset.data.values())
        trainer=torch.load(SOURCE/'prefix.train',weights_only=False)
        assert trainer.model.num_iterations_trained==30000 and trainer.renderer.model is trainer.model
        frozen=base.complete_snapshot(trainer)
        assert frozen['gradients_all_none'] and frozen==read(six.SMOKE/'frozen_state_before.json')
        field=six.FeatureConditionedOpacity(trainer);rng_hash=digest(base.rng_state())
        assert field.beta.dtype==torch.float32 and field.beta.shape==(6,) and not torch.count_nonzero(field.beta)
        write(OUT/'state_before.json',dict(model=frozen,rng_sha256=rng_hash,decoder_sha256=field.decoder_initial_hash,beta=base.nested_record(field.beta)))
        (OUT/'evaluations').mkdir()
        def assign(beta):
            nonlocal expected_beta
            expected_beta=canonical_beta(beta);field.beta.copy_(field.beta.new_tensor(expected_beta))
            assert field.beta.detach().cpu().tolist()==expected_beta and field.beta.grad is None
        def guard(label):
            state=base.complete_snapshot(trainer)
            assert state==frozen and digest(base.rng_state())==rng_hash
            assert field.beta.grad is None and field.beta.detach().cpu().tolist()==expected_beta and torch.isfinite(field.beta).all()
            assert_rgb_unloaded(dataset.data.values())
            field.assert_decoder_frozen();previous.unchanged_backend()
            write(OUT/f'state_{label}.json',dict(model=state,rng_sha256=rng_hash,beta=base.nested_record(field.beta)))
        targets=Targets(subsets,names);targets.decode('fit');stage='initial_diagnostics'
        six.parameter_diagnostics(field,views,0,OUT,'derivative_free_initial')
        guard('after_initial_diagnostics')

        def evaluate(beta,meta,subset='fit',metrics=False):
            nonlocal frame_evaluations,stage
            stage=meta['label'];assign(beta);rows=[];native_before=counter.calls
            path=OUT/'evaluations'/(meta['label']+'.json')
            assert not path.exists() and targets.decoded[subset]==subsets[subset]
            assert subset!='check' or endpoint_sha is not None
            beta_hash=digest(field.beta)
            with (path.with_suffix('.jsonl')).open('x',encoding='utf-8') as stream,counter.active():
                for position,frame in enumerate(subsets[subset]):
                    image,*_=field.render(views[frame])
                    target=targets.values[frame].to(image)/255
                    assert image.shape==target.shape and torch.isfinite(image).all() and not image.requires_grad
                    row=dict(frame=frame,**actual_objective(image,target))
                    if metrics:row.update(base.metric_row(image,target,frame))
                    assert all(math.isfinite(value) for value in row.values())
                    rows.append(row);frame_evaluations+=1
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                    if (position+1)%128==0 or position+1==len(subsets[subset]):
                        stream.flush();print(json.dumps(dict(stage=stage,frames=position+1,total=len(subsets[subset]),native_calls=counter.calls,elapsed=time.monotonic()-started)),flush=True)
                    del image,target
            assert digest(field.beta)==beta_hash and counter.calls-native_before==2*len(rows)
            result=dict(id=meta['label'],meta=meta,beta=expected_beta.copy(),beta_record=base.nested_record(field.beta),subset=subset,
                indices=subsets[subset],frame_rows=rows,frames=len(rows),objective=float(np.mean([r['objective'] for r in rows],dtype=np.float64)),
                objective_expression=OBJECTIVE,metrics_recorded=metrics,native_calls=counter.calls-native_before,
                elapsed=time.monotonic()-started,frame_rows_jsonl_sha256=sha(path.with_suffix('.jsonl')))
            if metrics:result.update({key:float(np.mean([r[key] for r in rows],dtype=np.float64)) for key in ['psnr','ssim','mae','mse']})
            assert math.isfinite(result['objective'])
            write(path,result);evaluations.append(dict(id=result['id'],path=previous.rel(path),sha256=sha(path),subset=subset,
                beta=result['beta'],objective=result['objective'],frames=len(rows),native_calls=result['native_calls']))
            write(OUT/'evaluation_index.json',evaluations)
            return result

        def on_decision(row,beta):
            assign(beta);decisions.append(row);write(OUT/'decisions.json',decisions)
            print(json.dumps(dict(stage='coordinate_decision',**row,elapsed=time.monotonic()-started)),flush=True)
            if row['coordinate']==5:guard(f'after_sweep{row["sweep"]}')

        result=search(lambda beta,meta:evaluate(beta,meta,metrics=meta['index']==0),on_decision)
        final_beta=result['beta'];assign(final_beta)
        assert len(evaluations)==49 and frame_evaluations==26656 and counter.calls==53312
        assert result['decisions']==decisions and targets.decoded['check']==[]
        stage='save_search_endpoint'
        np.save(OUT/'final_beta.npy',np.asarray(final_beta,dtype=np.float32))
        write(OUT/'search_evaluation_index.json',evaluations)
        endpoint=dict(status='search_complete_before_check_decode',search_evaluations=49,coordinate_decisions=24,
            final_beta=final_beta,beta_record=base.nested_record(field.beta),final_beta_file_sha256=sha(OUT/'final_beta.npy'),
            cached_objective=result['incumbent']['objective'],cached_evaluation_id=result['incumbent']['id'],
            decisions_sha256=sha(OUT/'decisions.json'),search_evaluation_index_sha256=sha(OUT/'search_evaluation_index.json'),
            frame_evaluations=frame_evaluations,native_calls=counter.calls,check_decoded_frames=0)
        write(OUT/'search_endpoint.json',endpoint);endpoint_sha=sha(OUT/'search_endpoint.json')
        guard('search_endpoint')
        final_fit=evaluate(final_beta,dict(label='final_fit_recheck',purpose='Independent report only; does not select or update final beta'),metrics=True)
        assert frame_evaluations==27200 and targets.decoded['check']==[]
        six.parameter_diagnostics(field,views,24,OUT,'derivative_free_final')
        guard('before_check_decode')
        targets.allow_check(endpoint_sha);targets.decode('check')
        check_zero=evaluate([0]*6,dict(label='check_zero',purpose='Post-search internal holdout; never used for decisions'),subset='check',metrics=True)
        guard('after_check_zero')
        check_final=evaluate(final_beta,dict(label='check_final',purpose='Post-search internal holdout; never used for decisions'),subset='check',metrics=True)
        assign(final_beta);guard('after')
        assert len(evaluations)==52 and frame_evaluations==27392 and counter.calls==54784
        assert sha(OUT/'search_endpoint.json')==endpoint_sha and sha(OUT/'final_beta.npy')==endpoint['final_beta_file_sha256']
        assert np.array_equal(np.load(OUT/'final_beta.npy',allow_pickle=False),np.asarray(final_beta,dtype=np.float32))
        assert sha(OUT/'decisions.json')==endpoint['decisions_sha256'] and targets.decoded==subsets
        assert sha(OUT/'search_evaluation_index.json')==endpoint['search_evaluation_index_sha256']
        comparisons=dict(fit=paired(result['initial'],final_fit),check=paired(check_zero,check_final))
        write(OUT/'paired_metrics.json',comparisons)
        previous.verify_files(plan['source_sha256']);previous.verify_files(plan['input_sha256'])
        assert sha(OUT/'protocol.json')==plan_sha and reviewed.runtime_record()==plan['runtime_expected']
        complete=dict(status='complete',checks_passed=True,checks_scope='Fixed schedule, finite observations, sources and frozen-state controls; no performance acceptance threshold.',
            protocol_sha256=plan_sha,source_sha256=sha(Path(__file__)),search_endpoint_sha256=endpoint_sha,
            final_beta=final_beta,final_beta_file_sha256=endpoint['final_beta_file_sha256'],
            cached_final_fit_objective=result['incumbent']['objective'],recomputed_final_fit_objective=final_fit['objective'],
            final_recheck_minus_cached=final_fit['objective']-result['incumbent']['objective'],
            initial_fit_objective=result['initial']['objective'],check_zero_objective=check_zero['objective'],check_final_objective=check_final['objective'],
            paired={key:{k:v for k,v in value.items() if k!='frame_rows'} for key,value in comparisons.items()},
            accepted_coordinates=sum(r['accepted'] for r in decisions),search_evaluations=49,final_fit_rechecks=1,check_evaluations=2,
            fit_frame_evaluations=27200,check_frame_evaluations=192,frame_evaluations=frame_evaluations,native_forward_calls=counter.calls,other_control_native_calls=0,
            backward_calls=0,optimizer_steps=0,new_optimizers=0,old_gate_passed=False,new_tolerance=False,
            original_model_optimizer_sampler_flags_grad_rng_unchanged=True,decoder_copy_unchanged=True,source_input_files_unchanged=True,
            check_decoded_only_after_saved_search_endpoint=True,no_main_validation_or_official_test_pixels=True,
            peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-started,
            requires_root_review=True,automatic_joint_training=False,
            scope='Finite local six-beta forward-only search on frozen R10. Cached observed scores do not prove monotonic true objective; no RGB or SOTA evidence.')
        write(OUT/'complete.json',complete)
        print(json.dumps(dict(status='complete',complete=str(OUT/'complete.json'),frame_evaluations=frame_evaluations,native_calls=counter.calls,old_gate_passed=False)),flush=True)
        base.Framework.teardown()
    except BaseException as error:
        failure=dict(stage=stage,error_type=type(error).__name__,error=str(error),frame_evaluations=frame_evaluations,
            native_calls=counter.calls,completed_evaluations=evaluations,coordinate_decisions=len(decisions),automatic_retry=False,
            optimizer_steps=0,backward_calls=0,old_gate_passed=False)
        if targets is not None:failure['decoded_frames']=targets.decoded
        if field is not None:failure['actual_beta']=field.beta.detach().cpu().tolist()
        if trainer is not None:
            try:
                failure['model_state_equal']=base.complete_snapshot(trainer)==frozen
                failure['rng_equal']=digest(base.rng_state())==rng_hash
            except Exception as guard_error:failure['state_guard_error']=str(guard_error)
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
