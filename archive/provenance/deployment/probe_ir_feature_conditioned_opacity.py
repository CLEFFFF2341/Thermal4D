"""Six external beta coefficients for frozen-R10 feature-conditioned IR opacity."""
import argparse
import copy
import gc
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import probe_shared_feature_private_opacity as base
import probe_shared_feature_private_opacity_reviewed as reviewed
from audit_shared_opacity_ir_repeatability import structure

ROOT, REPORTS, SOURCE = base.ROOT, base.REPORTS, base.SOURCE
DESIGN = REPORTS/'ir_feature_conditioned_opacity_design_20261106.md'
DESIGN_SHA = 'dc3ae467274f35ea1329a958e5dc959969b06937c80673b45c8e80dfe7a1c783'
SMOKE = REPORTS/'ir_feature_conditioned_opacity_smoke_20261106'
FULL = REPORTS/'ir_feature_conditioned_opacity2000_20261106'
DIAGNOSTIC_FRAMES = [8,200,392,584]
SHA, READ, WRITE, DIGEST = base.sha, base.read, base.write, base.digest
ACTIVE_OUT = None
STAGE = 'not_started'


def conditioned_delta(features, beta):
    """Original unnormalized five features; a single six-vector owns all gradients."""
    assert features.ndim == 2 and features.shape[1] == 5 and beta.shape == (6,)
    return beta[0] + (features * beta[None,1:]).sum(dim=1,keepdim=True)


def gram_record(features):
    """All-row unweighted Gram, reduced on CPU float64; never used to train/scale."""
    f = features.detach().to(device='cpu',dtype=torch.float64)
    assert f.ndim == 2 and f.shape[1] == 5 and torch.isfinite(f).all()
    x = torch.cat([torch.ones_like(f[:,:1]),f],dim=1)
    gram = x.T @ x
    eigenvalues = torch.linalg.eigvalsh(gram)
    tolerance = float(6*torch.finfo(torch.float64).eps*eigenvalues.abs().max())
    rank = int((eigenvalues > tolerance).sum())
    condition = float(eigenvalues[-1]/eigenvalues[0]) if rank == 6 else None
    return dict(gram_unweighted=gram.tolist(), eigenvalues_ascending=eigenvalues.tolist(),
        numerical_gram_rank=rank, rank_threshold=tolerance,
        rank_rule='positive eigenvalues above 6*float64_epsilon*max(abs(eigenvalue)); no regularization',
        gram_eigenvalue_condition=condition,
        design_condition_from_gram=float(condition**.5) if condition is not None else None,
        rows=len(f), columns=['bias','f1','f2','f3','f4','f5'],
        sample_scope='All Gaussian rows including invisible points; no sensor/visibility weighting. Not an identifiability proof.',
        arithmetic='CPU float64 X.T@X, X=[1,f], no division by N; Gram is diagnostic only.')


def distribution(value):
    array = value.detach().to(device='cpu',dtype=torch.float64).reshape(-1)
    assert torch.isfinite(array).all() and array.numel()>0
    return dict(count=len(array), min=float(array.min()), max=float(array.max()),
        mean=float(array.mean()), std_population=float(array.std(unbiased=False)),
        absolute_mean=float(array.abs().mean()),
        quantiles_0_10_50_90_100=torch.quantile(array,array.new_tensor([0,.1,.5,.9,1])).tolist())


def cpu_math():
    assert not torch.cuda.is_initialized()
    raw = torch.tensor([-.4,.2,-.1,.35],dtype=torch.float64,device='cpu')
    features = F.softplus(torch.arange(20,dtype=torch.float64,device='cpu').reshape(4,5)/10-.5)
    latent_features = torch.cat([features,torch.ones_like(features[:,:1])],dim=1)
    decoder1 = torch.arange(24,dtype=torch.float64,device='cpu').reshape(6,4)/30-.3
    decoder2 = torch.tensor([.2,-.5,.3,.7],dtype=torch.float64,device='cpu')

    def objective_delta(delta):
        alpha = (raw+delta.flatten()).sigmoid()
        transmittance = torch.cat([torch.ones_like(alpha[:1]),(1-alpha).cumprod(0)[:-1]])
        latent = ((alpha*transmittance)[:,None]*latent_features).sum(0)
        return (F.silu(latent@decoder1)@decoder2).sigmoid()

    def objective_beta(beta):
        return objective_delta(conditioned_delta(features,beta))

    errors = []
    for initial in [torch.zeros(6,dtype=torch.float64),torch.tensor([.1,-.15,.05,.02,-.03,.04],dtype=torch.float64)]:
        beta = initial.clone().requires_grad_()
        assert torch.autograd.gradcheck(objective_beta,(beta,),eps=1e-6,atol=1e-7,rtol=1e-5)
        analytic = torch.autograd.grad(objective_beta(beta),beta)[0]
        delta = conditioned_delta(features,beta).detach().requires_grad_()
        g_delta = torch.autograd.grad(objective_delta(delta),delta)[0]
        chain = torch.cat([g_delta.sum().reshape(1),(features*g_delta).sum(0)])
        error = float((analytic-chain).abs().max())
        assert torch.isfinite(analytic).all() and analytic.norm()>0 and error<1e-12
        errors.append(dict(beta=initial.tolist(),analytic=analytic.tolist(),chain=chain.tolist(),max_abs_error=error))
    zero = conditioned_delta(features,torch.zeros(6,dtype=torch.float64))
    assert torch.count_nonzero(zero)==0 and torch.equal(raw[:,None]+zero,raw[:,None])
    full_rank = gram_record(torch.cat([torch.zeros(1,5),torch.eye(5)],dim=0))
    deficient = gram_record(torch.ones(8,5))
    assert full_rank['numerical_gram_rank']==6 and deficient['numerical_gram_rank']==1
    assert deficient['gram_eigenvalue_condition'] is None
    assert not torch.cuda.is_initialized()
    return dict(checks_passed=True,cuda_initialized=False,optimizer_steps=0,
        full_six_coordinate_double_gradcheck=True,chain_rule='g_beta = sum_i [1,f_i]^T g_delta_i',
        chain_tests=errors,zero_beta_zero_delta_and_exact_raw=True,
        full_rank_gram_test=full_rank,rank_deficient_gram_test=deficient,
        no_feature_normalization_or_parameter_regularization=True)


class FeatureConditionedOpacity(base.ExternalOpacity):
    def __init__(self,trainer):
        # Reuse the immutable parent decoder construction/observe/render, without an N-delta.
        self.trainer = trainer
        self.beta = torch.nn.Parameter(trainer.model.gaussians.raw_opacities.new_zeros(6))
        self.delta = self.beta  # evaluate() uses this ONLY as a dtype/device anchor.
        self.decoder = copy.deepcopy(trainer.model.shared_spectral_decoder)
        self.decoder.requires_grad_(False); self.decoder.eval()
        assert base.same_value(self.decoder.state_dict(),trainer.model.shared_spectral_decoder.state_dict())
        self.decoder_initial_hash = DIGEST(self.decoder.state_dict())
        self.decoder_training_flags = {k:m.training for k,m in self.decoder.named_modules()}
        self.layout_comparisons = 0
        self.failure_directory = None

    def frozen_features(self,view):
        gs=self.trainer.model.gaussians
        g=lambda value:value.detach()
        sigma=base.temporal_std(g(gs.raw_left_isoclinic_rotations),g(gs.raw_right_isoclinic_rotations),
            g(gs.raw_spatial_scales),g(gs.raw_temporal_scales))
        u=((float(view.timestamp)-g(gs.temporal_means))/sigma).clamp(-3,3)
        raw=(g(gs.thermal_dc)*base.hermite_values(u)).sum(1)
        return F.softplus(raw)

    def latent(self,view,expected_arguments=None):
        gs=self.trainer.model.gaussians; g=lambda value:value.detach()
        feature=self.frozen_features(view)
        offset=conditioned_delta(feature,self.beta)
        opacity=g(gs.raw_opacities)+offset
        feature=torch.cat([feature,torch.ones_like(feature[:,:1])],dim=1)
        images=[]
        for number,start in enumerate([0,3]):
            coefficients=base.rgb_to_sh0(feature[:,start:start+3])[:,None].contiguous()
            arguments=dict(spatial_means=g(gs.spatial_means),temporal_means=g(gs.temporal_means),
                spatial_scales=g(gs.raw_spatial_scales),temporal_scales=g(gs.raw_temporal_scales),
                left_isoclinic_rotations=g(gs.raw_left_isoclinic_rotations),
                right_isoclinic_rotations=g(gs.raw_right_isoclinic_rotations),
                opacities=opacity,sh_coefficients_0=coefficients,
                sh_coefficients_rest=g(gs.sh_coefficients_rest),densification_info=torch.empty(0),
                rasterizer_settings=base.extract_settings(view,1,feature.new_zeros(3)))
            if expected_arguments is not None:
                assert not torch.is_grad_enabled(),'Exact zero-init input gate runs under no_grad only'
                values_equal=base.same_value(arguments,expected_arguments[number])
                layout_equal=structure(arguments)==structure(expected_arguments[number])
                if not values_equal or not layout_equal:
                    failure=dict(frame=view.frame_idx,native_pass=number,values_equal=values_equal,
                        layout_equal=layout_equal,expected_layout=structure(expected_arguments[number]),
                        actual_layout=structure(arguments),optimizer_steps=0)
                    if self.failure_directory is not None:
                        WRITE(self.failure_directory/'native_input_equivalence_failure.json',failure)
                    raise AssertionError(f'Zero-beta native values/layout differ: frame {view.frame_idx}, pass {number}')
                self.layout_comparisons+=1
            images.append(base.diff_rasterize(**arguments))
        return torch.cat(images,dim=0)


@torch.no_grad()
def parameter_diagnostics(field,views,step,out,phase):
    rng_before=DIGEST(base.rng_state())
    records=[]
    for frame in DIAGNOSTIC_FRAMES:
        features=field.frozen_features(views[frame])
        delta=conditioned_delta(features,field.beta)
        record=dict(frame=frame,feature_tensor_sha256=DIGEST(features),
            feature_channels=[distribution(features[:,i]) for i in range(5)],
            implicit_delta=distribution(delta),gram=gram_record(features))
        records.append(record)
    assert DIGEST(base.rng_state())==rng_before
    field.assert_decoder_frozen()
    result=dict(step=step,phase=phase,beta_bias_then_weights=field.beta.detach().cpu().tolist(),frames=records,
        frame_ids=DIAGNOSTIC_FRAMES,scope='All Gaussians including invisible ones; unweighted design Gram only. Delta depends on time through frozen f(t), not a subset of static N-delta.',
        diagnostic_only=True,affects_optimizer_or_features=False,rng_unchanged=True)
    WRITE(out/f'parameter_diagnostics_step{step:04d}.json',result)
    return result


def native_gradient_check(trainer,view,target,out):
    rng=base.rng_state(); field=FeatureConditionedOpacity(trainer)
    result=dict(frame=view.frame_idx,optimizer_steps=0,parameterization='six beta coefficients, bias then original five features')
    try:
        def objective():
            image,*_=field.render(view)
            return (image.double()-target.to(image).double()/255).square().mean()
        loss=objective(); gradient=torch.autograd.grad(loss,field.beta)[0]
        assert gradient.shape==(6,) and torch.isfinite(gradient).all() and gradient.norm()>0
        coordinate=1+int(gradient[1:].abs().argmax())
        result.update(gradient=gradient.detach().cpu().tolist(),gradient_norm=float(gradient.norm()),
            coordinates=[0,coordinate],diagnostic_objective='double-reduced crop MSE; fitting remains .8 L1 + .2 fused_DSSIM')
        groups=[]
        for index in [0,coordinate]:
            analytic=float(gradient[index]); rows=[]
            with torch.no_grad():
                for epsilon in [.01,.003,.001]:
                    field.beta[index]=epsilon; plus=float(objective())
                    field.beta[index]=-epsilon; minus=float(objective())
                    field.beta[index]=0
                    numerical=(plus-minus)/(2*epsilon)
                    rows.append(dict(epsilon=epsilon,analytic=analytic,numerical=numerical,
                        relative_error=abs(analytic-numerical)/max(abs(analytic),abs(numerical),1e-12)))
            groups.append(dict(coordinate=index,role='bias' if index==0 else 'max_abs_initial_weight_gradient',
                finite_differences=rows,checks_passed=any(r['relative_error']<.05 for r in rows)))
        result.update(coordinate_tests=groups,checks_passed=all(g['checks_passed'] for g in groups),
            beta_reset_zero=bool(torch.count_nonzero(field.beta)==0),
            frozen_model_gradients_all_none=all(p.grad is None for p in trainer.model.parameters()))
        field.assert_decoder_frozen()
    except Exception as error:
        result.update(checks_passed=False,error_type=type(error).__name__,error=str(error))
        raise
    finally:
        base.restore_rng(rng)
        result['rng_restored']=DIGEST(base.rng_state())==DIGEST(rng)
        WRITE(out/'native_gradient_audit.json',result)
        del field
        gc.collect(); torch.cuda.empty_cache()
    assert result['checks_passed'] and result['beta_reset_zero'] and result['rng_restored'] and result['frozen_model_gradients_all_none']
    return result


def validate_fd(fd):
    assert fd['checks_passed'] and fd['frame']==8 and fd['optimizer_steps']==0 and fd['rng_restored']
    assert fd['beta_reset_zero'] and fd['frozen_model_gradients_all_none']
    assert len(fd['gradient'])==6 and fd['coordinates']==[0,1+int(np.argmax(np.abs(fd['gradient'][1:])))]
    assert [g['coordinate'] for g in fd['coordinate_tests']]==fd['coordinates']
    for group in fd['coordinate_tests']:
        assert [r['epsilon'] for r in group['finite_differences']]==[.01,.003,.001]
        assert group['checks_passed'] and any(r['relative_error']<.05 for r in group['finite_differences'])


def run(phase,reviewed_smoke,full_review,math_output):
    global ACTIVE_OUT,STAGE
    torch.set_num_threads(2)
    assert SHA(DESIGN)==DESIGN_SHA
    review=reviewed.reviewed_evidence()
    math=cpu_math()
    if phase=='math':
        assert not torch.cuda.is_initialized()
        result=dict(**math,design_sha256=DESIGN_SHA,source_sha256={str(p.relative_to(ROOT)):SHA(p) for p in [Path(__file__),DESIGN,Path(base.__file__),Path(reviewed.__file__)]},
            prior_repeatability_review_verified=True,old_strict_failure_preserved=True,
            implementation_choices=dict(offset_arithmetic='beta[0]+sum(f*beta[1:], axis=1), no scaling',
                gram_rank='6*float64_epsilon*maximum_absolute_Gram_eigenvalue',
                diagnostic_frames=DIAGNOSTIC_FRAMES,full_requires='explicit root full-review JSON bound to new smoke hashes'))
        assert not math_output.exists(),'Preserve previous CPU checks; specify a fresh --math-output for a changed implementation'
        WRITE(math_output,result);print(json.dumps(result,indent=2));return
    manifest=READ(base.CONSTANT_REPORT);base.verify_initialization_inputs(manifest)
    source_protocol=READ(SOURCE/'protocol.json'); old_protocol=READ(reviewed.OLD_SMOKE/'protocol.json')
    ids=source_protocol['training_indices']
    subsets={'fit':[i for i in ids if i%64>=8],'check':[i for i in ids if i%64<8]}
    assert [len(subsets['fit']),len(subsets['check'])]==[544,96]
    assert all(subsets[s]==manifest['split'][s+'_indices']==old_protocol[s+'_indices'] for s in subsets)
    assert set(ids).isdisjoint(source_protocol['validation_indices']) and not source_protocol['official_test_used']
    assert all(frame in subsets['fit'] for frame in DIAGNOSTIC_FRAMES)
    assert source_protocol['arguments']['ir_crop_x']==48 and source_protocol['arguments']['ir_crop_y']==40
    steps=2 if phase=='smoke' else 2000; trace=base.replay(subsets['fit'],steps)
    assert base.trace_hash(base.replay(subsets['fit'],2000))==base.FULL_TRACE_SHA and trace[:2]==[151,589]
    paths=[Path(__file__),DESIGN,Path(reviewed.__file__),reviewed.REVIEW,reviewed.AUDIT/'result.json',reviewed.AUDIT/'protocol.json',reviewed.OLD_SMOKE/'protocol.json',reviewed.OLD_SMOKE/'strict_equivalence_failure.json']
    sources=dict(review['audited_source_sha256']);sources.update({str(p.relative_to(ROOT)).replace('\\','/'):SHA(p) for p in paths})
    protocol=dict(phase=phase,steps=steps,seed=0,fit_indices=subsets['fit'],check_indices=subsets['check'],
        source_sha256=sources,checkpoint_sha256=base.CHECKPOINT_SHA,design_sha256=DESIGN_SHA,
        review_sha256=reviewed.REVIEW_SHA,reviewed_input_sha256=review['audited_input_sha256'],
        input_file_sha256=manifest['input_file_sha256'],input_manifest_sha256=manifest['input_manifest_sha256'],
        expected_sampling_sha256=base.trace_hash(trace),full_sampling_sha256=base.FULL_TRACE_SHA,
        parameterization='beta=[b,w1..w5], delta_i(t)=b+sum_j w_j*f_ij(t), unnormalized original features',
        external_parameter_shape=[6],initialization='All-zero beta and empty Adam; independent of previous probes.',
        adam=dict(lr=.05,betas=[.9,.999],eps=1e-8,weight_decay=0),loss='.8 L1 + .2 fused_DSSIM',crop_xy=[48,40],
        diagnostic_frames=DIAGNOSTIC_FRAMES,diagnostic_steps=[0,1,steps],
        diagnostic_scope='All Gaussian rows including invisible points. Unweighted Gram is not sensor identifiability. Time-dependent offsets are not a strict subset of static N-delta.',
        main_validation_evaluated=False,official_test_pixels_loaded=False,check_scope=old_protocol['check_scope'],
        original_strict_failure_preserved=True,numerical_tolerance_added=False,
        equivalence_policy='Exact zero-beta native values/layout and common-input decoder/observation; independent strict image flag remains separate under the prior reviewed structural policy.')
    if phase=='full':
        assert reviewed_smoke is not None and reviewed_smoke.resolve()==SMOKE.resolve()
        assert full_review is not None,'Full requires an explicit root review bound to the NEW six-parameter smoke'
        approval=READ(full_review)
        assert approval['reviewer']=='root' and approval['checks_passed'] and approval['status']=='reviewed_for_fixed_2000_step_probe'
        assert (ROOT/approval['smoke_directory']).resolve()==SMOKE.resolve()
        assert approval['driver_sha256']==SHA(Path(__file__)) and approval['design_sha256']==DESIGN_SHA
        required={'complete.json','protocol.json','native_gradient_audit.json','structural_equivalence_decision.json',
            'external_parameters.pt','parameter_diagnostics_step0000.json','parameter_diagnostics_step0001.json','parameter_diagnostics_step0002.json'}
        assert required.issubset(approval['smoke_output_sha256'])
        for name,value in approval['smoke_output_sha256'].items():assert SHA(SMOKE/name)==value,name
        smoke=READ(SMOKE/'complete.json');smoke_protocol=READ(SMOKE/'protocol.json')
        assert smoke['checks_passed'] and smoke['steps']==2 and smoke['phase']=='smoke'
        assert smoke['native_gradient_gate_passed'] and smoke['structural_equivalence_accepted']
        for key in protocol:
            if key not in {'phase','steps','expected_sampling_sha256','diagnostic_steps'}:
                assert protocol[key]==smoke_protocol[key],key
        validate_fd(READ(SMOKE/'native_gradient_audit.json'))
        protocol.update(full_review_path=str(full_review),full_review_sha256=SHA(full_review),reviewed_smoke_sha256=approval['smoke_output_sha256'])
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free>=base.MIN_FREE_MIB
    protocol['launch_free_vram_mib']=free
    out=SMOKE if phase=='smoke' else FULL;out.mkdir(exist_ok=False);ACTIVE_OUT=out
    WRITE(out/'protocol.json',protocol);WRITE(out/'cpu_math_audit.json',math)
    STAGE='load_frozen_model';sys.argv=[sys.argv[0]]
    base.Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    assert reviewed.runtime_record()==review['runtime_expected']
    dataset=base.Datasets.get_dataset(dataset_type=base.Framework.config.GLOBAL.DATASET_TYPE,path=base.Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    targets=base.load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
    trainer=torch.load(SOURCE/'prefix.train',weights_only=False)
    assert trainer.model.num_iterations_trained==30000 and isinstance(trainer.renderer,base.spectral.SharedFeatureRenderer)
    assert trainer.renderer.model is trainer.model
    frozen=base.complete_snapshot(trainer);assert frozen==READ(reviewed.OLD_SMOKE/'frozen_state_before.json') and frozen['gradients_all_none']
    WRITE(out/'frozen_state_before.json',frozen)
    opacity=[g for g in trainer.model.gaussians.optimizer.param_groups if g['name']=='opacities']
    assert len(opacity)==1 and float(opacity[0]['lr'])==.05
    import FasterGS4DCudaBackend._C as native
    native_sha=SHA(Path(native.__file__));assert native_sha==review['native_binary_sha256']
    protocol.update(native_binary_sha256=native_sha,runtime=reviewed.runtime_record(),frozen_state_initial_sha256=DIGEST(frozen),gaussian_count=len(trainer.model.gaussians.raw_opacities))
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rng_hash=DIGEST(base.rng_state());field=FeatureConditionedOpacity(trainer);field.failure_directory=out
    beta_initial=DIGEST(field.beta)
    protocol.update(initial_rng_sha256=rng_hash,initial_beta_sha256=beta_initial,decoder_copy_sha256=field.decoder_initial_hash)
    assert rng_hash==old_protocol['initial_rng_sha256'] and field.decoder_initial_hash==old_protocol['decoder_copy_sha256']
    if phase=='full':
        for key in ['native_binary_sha256','runtime','frozen_state_initial_sha256','gaussian_count','initial_rng_sha256','initial_beta_sha256','decoder_copy_sha256']:
            assert protocol[key]==smoke_protocol[key],key
    WRITE(out/'protocol.json',protocol)

    def guard_files():
        assert SHA(DESIGN)==DESIGN_SHA
        reviewed.reviewed_evidence();reviewed.verify_manifest(sources);base.verify_initialization_inputs(manifest)
        assert SHA(SOURCE/'prefix.train')==base.CHECKPOINT_SHA and SHA(Path(native.__file__))==native_sha
        if phase=='full':
            assert SHA(full_review)==protocol['full_review_sha256']
            for name,value in protocol['reviewed_smoke_sha256'].items():assert SHA(SMOKE/name)==value,name

    def guard_state(suffix):
        after=base.complete_snapshot(trainer);WRITE(out/f'frozen_state_{suffix}.json',after)
        assert after==frozen and DIGEST(base.rng_state())==rng_hash
        field.assert_decoder_frozen()

    STAGE='initial_evaluation';assert torch.count_nonzero(field.beta)==0
    initial,equality=base.evaluate(field,subsets,views,targets,out,'initial',compare_original=True)
    guard_state('after_initial');guard_files()
    assert equality['images']==640 and equality['native_calls_with_all_arguments_compared']==field.layout_comparisons==1280
    assert equality['native_arguments_bitwise_equal'] and equality['common_input_decoder_observation_bitwise_equal']
    WRITE(out/'structural_equivalence_decision.json',dict(structural_equivalence_accepted=True,review_sha256=reviewed.REVIEW_SHA,
        exact_native_values_and_layout=True,native_layout_comparisons=field.layout_comparisons,
        layout_fields=['shape','dtype','device','stride','storage_offset','requires_grad','is_contiguous'],
        common_input_decoder_observation_equal=True,complete_frozen_state_equal=True,
        current_strict_bitwise_equal=equality['strict_bitwise_equal'],current_changed_frames=equality['changed_frames'],
        current_maximum_float_difference=equality['maximum_float_difference'],original_strict_failure_preserved=True,
        numerical_tolerance_added=False,finite_repeatability_range_used_as_acceptance=False))
    STAGE='native_gradient_gate'
    if phase=='smoke':validate_fd(native_gradient_check(trainer,views[8],targets[8,:,40:-40,48:-48],out))
    else:WRITE(out/'inherited_native_gradient_gate.json',dict(checks_passed=True,reviewed_smoke=str(SMOKE),audit_sha256=SHA(SMOKE/'native_gradient_audit.json'),same_representation_dependencies_native_runtime=True))
    guard_state('after_preflight');assert DIGEST(field.beta)==beta_initial and field.beta.grad is None
    diagnostics=[parameter_diagnostics(field,views,0,out,phase)]
    guard_state('after_initial_diagnostics')
    optimizer=torch.optim.Adam([field.beta],lr=.05,betas=(.9,.999),eps=1e-8,weight_decay=0);assert not optimizer.state
    actual=[];started=time.monotonic();STAGE='fit'
    for step,frame in enumerate(trace,1):
        optimizer.zero_grad(set_to_none=True)
        image,*_=field.render(views[frame]);target=targets[frame,:,40:-40,48:-48].to(image)/255
        loss=.8*(image-target).abs().mean()+.2*base.fused_dssim(image,target);loss.backward()
        assert field.beta.grad is not None and torch.isfinite(field.beta.grad).all()
        optimizer.step();actual.append(frame)
        assert torch.isfinite(field.beta).all()
        if step<=2 or step%100==0 or step==steps:
            row=dict(step=step,frame=frame,loss=float(loss.detach()),beta_gradient=field.beta.grad.detach().cpu().tolist(),beta=field.beta.detach().cpu().tolist(),elapsed=time.monotonic()-started)
            with (out/'training.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        del image,target,loss
        if step in {1,steps}:diagnostics.append(parameter_diagnostics(field,views,step,out,phase))
    optimizer.zero_grad(set_to_none=True);state=optimizer.state[field.beta]
    assert actual==trace and int(state['step'])==steps
    assert all(torch.isfinite(state[k]).all() and state[k].shape==(6,) for k in ['exp_avg','exp_avg_sq'])
    assert len(optimizer.param_groups)==1 and len(optimizer.param_groups[0]['params'])==1 and optimizer.param_groups[0]['params'][0] is field.beta
    guard_state('after_fit');STAGE='final_evaluation'
    final,_=base.evaluate(field,subsets,views,targets,out,'final');guard_state('after')
    for diagnostic in diagnostics[1:]:
        for a,b in zip(diagnostics[0]['frames'],diagnostic['frames']):
            assert a['feature_tensor_sha256']==b['feature_tensor_sha256'] and a['gram']==b['gram'] and a['feature_channels']==b['feature_channels']
    torch.save(dict(beta=field.beta.detach(),optimizer=optimizer.state_dict(),step=steps,source_checkpoint_sha256=base.CHECKPOINT_SHA,parameterization=protocol['parameterization']),out/'external_parameters.pt')
    WRITE(out/'sampling_audit.json',dict(draws=len(actual),frames=actual,trace_sha256=base.trace_hash(actual)))
    paired={};objective={}
    for subset in subsets:
        rows=[dict(frame=a['frame'],**{k:b[k]-a[k] for k in ['psnr','ssim','mae','mse']}) for a,b in zip(initial[subset]['frame_rows'],final[subset]['frame_rows'])]
        paired[subset]=dict(frame_rows=rows,positive_psnr_frames=sum(r['psnr']>0 for r in rows),difference={k:final[subset][k]-initial[subset][k] for k in ['psnr','ssim','mae','mse']})
        objective[subset]={label:.8*metrics[subset]['mae']/255+.2*(1-metrics[subset]['ssim']) for label,metrics in [('initial',initial),('final',final)]}
        objective[subset]['frame_rows']=[]
        for a,b in zip(initial[subset]['frame_rows'],final[subset]['frame_rows']):
            before=.8*a['mae']/255+.2*(1-a['ssim'])
            after=.8*b['mae']/255+.2*(1-b['ssim'])
            objective[subset]['frame_rows'].append(dict(frame=a['frame'],initial=before,final=after,delta=after-before))
        objective[subset]['difference']=objective[subset]['final']-objective[subset]['initial']
        objective[subset]['improved_frames']=sum(r['delta']<0 for r in objective[subset]['frame_rows'])
    WRITE(out/'paired_metrics.json',paired);WRITE(out/'derived_evaluation_objective.json',dict(subsets=objective,scope='Computed from saved clamped evaluation MAE/SSIM, not an additional unclamped native training loss.'))
    STAGE='final_file_guards';guard_files()
    result=dict(checks_passed=True,phase=phase,steps=steps,external_parameter_count=6,
        beta_bias_then_weights=field.beta.detach().cpu().tolist(),parameterization=protocol['parameterization'],
        strict_initial_image_equality=equality['strict_bitwise_equal'],structural_equivalence_accepted=True,native_gradient_gate_passed=True,
        frozen_model_optimizer_sampler_flags_unchanged=True,frozen_model_gradients_all_none=True,decoder_copy_unchanged=True,rng_unchanged=True,
        original_strict_failure_preserved=True,numerical_tolerance_added=False,review_sha256=reviewed.REVIEW_SHA,
        source_sha256=SHA(Path(__file__)),design_sha256=DESIGN_SHA,checkpoint_sha256=base.CHECKPOINT_SHA,native_binary_sha256=native_sha,
        external_parameters_sha256=SHA(out/'external_parameters.pt'),peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,
        sampling_sha256=base.trace_hash(actual),diagnostic_steps=[r['step'] for r in diagnostics],
        initial={s:{k:v for k,v in initial[s].items() if k!='frame_rows'} for s in subsets},final={s:{k:v for k,v in final[s].items() if k!='frame_rows'} for s in subsets},
        evaluation_objective={s:{k:v for k,v in d.items() if k!='frame_rows'} for s,d in objective.items()},scope='IR-only development probe; source R10 saw all 640 frames. Six coefficients also introduce time-conditioned offsets, not simply a subset of static N-delta. No RGB or physical-occlusion benefit measured.')
    WRITE(out/'complete.json',result);print(json.dumps(result,indent=2),flush=True)
    base.Framework.teardown();STAGE='complete'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['math','smoke','full'],default='math')
    parser.add_argument('--reviewed-smoke',type=Path)
    parser.add_argument('--full-review',type=Path)
    parser.add_argument('--math-output',type=Path,default=REPORTS/'ir_feature_conditioned_opacity_cpu_checks_20261106.json')
    args=parser.parse_args()
    try:run(args.phase,args.reviewed_smoke,args.full_review,args.math_output)
    except Exception as error:
        if ACTIVE_OUT is not None and not (ACTIVE_OUT/'complete.json').exists():
            WRITE(ACTIVE_OUT/'execution_failure.json',dict(stage=STAGE,error_type=type(error).__name__,error=str(error),complete_written=False))
        raise
