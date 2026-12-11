"""New runner bound to the explicit IR repeatability review; original probe remains immutable."""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import probe_shared_feature_private_opacity as original
from probe_shared_feature_private_opacity import (
    ROOT, REPORTS, SOURCE, CONSTANT_REPORT, DESIGN, CHECKPOINT_SHA, FULL_TRACE_SHA, SEED, MIN_FREE_MIB,
    sha, digest, read, write, replay, trace_hash, verify_initialization_inputs,
    complete_snapshot, ExternalOpacity, evaluate, native_gradient_check, cpu_math, rng_state,
    Framework, Datasets, load_targets, spectral, fused_dssim,
)

REVIEW = REPORTS/'ir_shared_opacity_repeatability_review_20261106.json'
REVIEW_SHA = 'df5cb3f49c4844de586be61bed32f106989f4a6b8e6918b5651bcf20b0976abd'
AUDIT = REPORTS/'ir_shared_opacity_ir_repeatability_20261106'
OLD_SMOKE = REPORTS/'ir_shared_feature_private_opacity_smoke_20261106'


def verify_manifest(values):
    for name, expected in values.items():
        assert sha(ROOT/name) == expected, name


def reviewed_evidence():
    """Validate the exact reviewed evidence, never derive an output-error tolerance."""
    assert sha(REVIEW) == REVIEW_SHA
    review = read(REVIEW)
    assert review['status'] == 'reviewed_for_new_independent_smoke' and review['reviewer'] == 'root'
    assert review['original_strict_failure_preserved'] and not review['strict_bitwise_initial_equivalence_accepted']
    assert not review['numerical_tolerance_added'] and not review['finite_repeatability_range_used_as_acceptance']
    assert sha(Path(original.__file__)) == review['original_driver_sha256']
    assert sha(SOURCE/'prefix.train') == review['original_checkpoint_sha256'] == CHECKPOINT_SHA
    for path, expected in [(AUDIT/'result.json',review['audit_result_sha256']),
            (AUDIT/'protocol.json',review['audit_protocol_sha256']),
            (OLD_SMOKE/'protocol.json',review['old_smoke_protocol_sha256']),
            (OLD_SMOKE/'strict_equivalence_failure.json',review['old_failure_sha256'])]:
        assert sha(path) == expected, path
    audit = read(AUDIT/'result.json'); plan = read(AUDIT/'protocol.json')
    assert audit['status'] == 'complete' and audit['checks_passed']
    assert not audit['accepted_strict_mismatch'] and audit['optimizer_steps'] == audit['gradient_tests'] == 0
    assert audit['original_model_optimizer_flags_sampler_rng_unchanged'] and audit['external_delta_still_zero']
    assert audit['input_source_data_native_files_unchanged']
    assert audit['stages']['end_to_end']['input_values_and_layouts_equal']
    assert audit['stages']['end_to_end']['common_input_decoder_all_equal']
    assert audit['stages']['fixed_native']['inputs_same_objects_strides_values']
    assert review['audited_source_sha256'] == plan['source_sha256']
    assert review['audited_input_sha256'] == plan['input_sha256']
    verify_manifest(review['audited_source_sha256']); verify_manifest(review['audited_input_sha256'])
    for name, record in audit['output_files'].items():
        assert sha(AUDIT/name) == record['sha256'], name
    old_failure = read(OLD_SMOKE/'strict_equivalence_failure.json')
    assert not old_failure['strict_bitwise_equal'] and old_failure['optimizer_steps'] == 0
    assert not (OLD_SMOKE/'complete.json').exists() and not (OLD_SMOKE/'training.jsonl').exists()
    assert review['fixed_protocol'] == dict(steps_full=2000,steps_smoke=2,fit_frames=544,check_frames=96,
        lr=.05,loss='.8 L1 + .2 fused_DSSIM',trace_sha256=FULL_TRACE_SHA)
    return review


def runtime_record():
    return dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,gpu=torch.cuda.get_device_name(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        default_dtype=str(torch.get_default_dtype()),deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def run(phase, reviewed_smoke):
    review = reviewed_evidence()
    math = cpu_math()
    if phase == 'math':
        assert not torch.cuda.is_initialized()
        print(json.dumps(dict(review_gate_passed=True,review_sha256=REVIEW_SHA,
            original_strict_failure_preserved=True,numerical_tolerance_added=False,cuda_initialized=False)),flush=True)
        return
    manifest = read(CONSTANT_REPORT)
    verify_initialization_inputs(manifest)
    source_protocol = read(SOURCE/'protocol.json')
    old_protocol = read(OLD_SMOKE/'protocol.json')
    assert not source_protocol['official_test_used']
    ids = source_protocol['training_indices']
    subsets = {'fit':[i for i in ids if i%64 >= 8],'check':[i for i in ids if i%64 < 8]}
    assert [len(subsets['fit']),len(subsets['check'])] == [544,96]
    assert subsets['fit'] == manifest['split']['fit_indices'] == old_protocol['fit_indices']
    assert subsets['check'] == manifest['split']['check_indices'] == old_protocol['check_indices']
    assert set(ids).isdisjoint(source_protocol['validation_indices']) and len(set(ids)) == 640
    assert trace_hash(replay(subsets['fit'],2000)) == FULL_TRACE_SHA
    assert source_protocol['arguments']['ir_crop_x'] == 48 and source_protocol['arguments']['ir_crop_y'] == 40
    steps = 2 if phase == 'smoke' else 2000
    trace = replay(subsets['fit'],steps)
    if phase == 'smoke':
        assert trace == [151,589]
    files = [Path(__file__),REVIEW,AUDIT/'result.json',AUDIT/'protocol.json',
        OLD_SMOKE/'protocol.json',OLD_SMOKE/'strict_equivalence_failure.json']
    sources = dict(review['audited_source_sha256'])
    sources.update({str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files})
    free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free >= MIN_FREE_MIB,free
    protocol = dict(phase=phase,steps=steps,seed=SEED,fit_indices=subsets['fit'],check_indices=subsets['check'],
        source_sha256=sources,checkpoint_sha256=CHECKPOINT_SHA,design_sha256=sha(DESIGN),
        review_sha256=REVIEW_SHA,audit_result_sha256=review['audit_result_sha256'],
        audit_protocol_sha256=review['audit_protocol_sha256'],old_failure_sha256=review['old_failure_sha256'],
        reviewed_input_sha256=review['audited_input_sha256'],
        input_file_sha256=manifest['input_file_sha256'],input_manifest_sha256=manifest['input_manifest_sha256'],
        initialization=old_protocol['initialization'],
        expected_sampling_sha256=trace_hash(trace),full_sampling_sha256=FULL_TRACE_SHA,
        adam=old_protocol['adam'],crop_xy=old_protocol['crop_xy'],loss=old_protocol['loss'],
        launch_free_vram_mib=free,main_validation_evaluated=False,official_test_pixels_loaded=False,
        original_strict_failure_preserved=True,numerical_tolerance_added=False,
        equivalence_policy='Exact native inputs, common-input decoder output and frozen state, bound to explicit repeatability review; observed independent strict equality is recorded separately.',
        check_scope=old_protocol['check_scope'])
    assert protocol['adam'] == dict(lr=.05,betas=[.9,.999],eps=1e-8,weight_decay=0)
    assert protocol['crop_xy'] == [48,40] and protocol['loss'] == review['fixed_protocol']['loss']
    if phase == 'full':
        assert reviewed_smoke is not None,'Full requires an explicitly selected root-reviewed new smoke'
        assert reviewed_smoke.resolve() == (REPORTS/review['new_smoke_directory']).resolve()
        smoke = read(reviewed_smoke/'complete.json'); smoke_protocol = read(reviewed_smoke/'protocol.json')
        assert smoke['checks_passed'] and smoke['phase'] == 'smoke' and smoke['steps'] == 2
        assert smoke['structural_equivalence_accepted'] and smoke['native_gradient_gate_passed']
        assert smoke['review_sha256'] == REVIEW_SHA and smoke['source_sha256'] == sha(Path(__file__))
        for key in ['source_sha256','checkpoint_sha256','design_sha256','review_sha256','audit_result_sha256',
                    'audit_protocol_sha256','old_failure_sha256','reviewed_input_sha256','input_file_sha256',
                    'input_manifest_sha256','fit_indices','check_indices','adam','crop_xy','loss','initialization',
                    'full_sampling_sha256','equivalence_policy']:
            assert protocol[key] == smoke_protocol[key],f'Full/smoke manifest mismatch: {key}'
        fd = read(reviewed_smoke/'native_gradient_audit.json')
        assert fd['checks_passed'] and fd['frame'] == 8 and fd['rng_restored'] and fd['optimizer_steps'] == 0
        assert [r['epsilon'] for r in fd['finite_differences']] == [.01,.003,.001]
        assert any(r['relative_error'] < .05 for r in fd['finite_differences'])
        protocol['reviewed_smoke_sha256'] = {name:sha(reviewed_smoke/name) for name in
            ['complete.json','protocol.json','structural_equivalence_decision.json','native_gradient_audit.json']}
    out = REPORTS/review['new_smoke_directory' if phase == 'smoke' else 'new_full_directory']
    assert out not in [OLD_SMOKE,AUDIT]
    out.mkdir(exist_ok=False)
    write(out/'protocol.json',protocol); write(out/'cpu_math_audit.json',math)
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    assert runtime_record() == review['runtime_expected']
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views = {v.frame_idx:v for v in dataset.data['train']}
    targets = load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
    trainer = torch.load(SOURCE/'prefix.train',weights_only=False)
    assert trainer.model.num_iterations_trained == 30000 and isinstance(trainer.renderer,spectral.SharedFeatureRenderer)
    assert trainer.renderer.model is trainer.model
    before = complete_snapshot(trainer)
    assert before['gradients_all_none'] and before == read(OLD_SMOKE/'frozen_state_before.json')
    write(out/'frozen_state_before.json',before)
    opacity = [g for g in trainer.model.gaussians.optimizer.param_groups if g['name']=='opacities']
    assert len(opacity)==1 and float(opacity[0]['lr']) == .05
    import FasterGS4DCudaBackend._C as native
    native_sha = sha(Path(native.__file__)); assert native_sha == review['native_binary_sha256']
    protocol.update(native_binary_sha256=native_sha,runtime=runtime_record(),
        frozen_state_initial_sha256=digest(before),gaussian_count=len(trainer.model.gaussians.raw_opacities))
    if phase == 'full':
        for key in ['native_binary_sha256','runtime','frozen_state_initial_sha256','gaussian_count']:
            assert protocol[key] == smoke_protocol[key],key
    write(out/'protocol.json',protocol)

    def verify_files_unchanged():
        reviewed_evidence()
        verify_manifest(sources)
        verify_initialization_inputs(manifest)
        assert sha(Path(native.__file__)) == native_sha
        if phase == 'full':
            for name,expected in protocol['reviewed_smoke_sha256'].items():
                assert sha(reviewed_smoke/name) == expected,name

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    initial_rng = digest(rng_state())
    field = ExternalOpacity(trainer)
    initial_delta = digest(field.delta)
    protocol.update(initial_rng_sha256=initial_rng,initial_delta_sha256=initial_delta,decoder_copy_sha256=field.decoder_initial_hash)
    for key in ['initial_rng_sha256','initial_delta_sha256','decoder_copy_sha256']:
        assert protocol[key] == old_protocol[key],key
        if phase == 'full':
            assert protocol[key] == smoke_protocol[key],key
    write(out/'protocol.json',protocol)
    assert torch.count_nonzero(field.delta)==0
    initial,equality = evaluate(field,subsets,views,targets,out,'initial',compare_original=True)
    after_initial = complete_snapshot(trainer)
    write(out/'frozen_state_after_initial.json',after_initial)
    assert before == after_initial
    field.assert_decoder_frozen()
    assert equality['images']==640 and equality['native_calls_with_all_arguments_compared']==1280
    assert equality['native_arguments_bitwise_equal'] and equality['common_input_decoder_observation_bitwise_equal']
    verify_files_unchanged()
    decision = dict(structural_equivalence_accepted=True,review_sha256=REVIEW_SHA,
        audit_result_sha256=review['audit_result_sha256'],original_strict_failure_preserved=True,
        current_strict_bitwise_equal=equality['strict_bitwise_equal'],
        current_changed_frames=equality['changed_frames'],current_maximum_float_difference=equality['maximum_float_difference'],
        exact_native_arguments=True,common_input_decoder_observation_equal=True,complete_frozen_state_equal=True,
        numerical_tolerance_added=False,finite_repeatability_range_used_as_acceptance=False,
        decision='Proceed on the exact structural controls explicitly reviewed by root; numerical differences remain observations, never relabeled equal.')
    write(out/'structural_equivalence_decision.json',decision)
    if phase == 'smoke':
        assert subsets['fit'][0] == 8
        fd = native_gradient_check(trainer,views[8],targets[8,:,40:-40,48:-48],out)
    else:
        write(out/'inherited_native_gradient_gate.json',dict(reviewed_smoke=str(reviewed_smoke),
            audit_sha256=protocol['reviewed_smoke_sha256']['native_gradient_audit.json'],
            checks_passed=True,same_representation_dependencies_native_runtime=True))
    after_preflight = complete_snapshot(trainer)
    write(out/'frozen_state_after_preflight.json',after_preflight)
    assert before == after_preflight and digest(rng_state()) == initial_rng
    field.assert_decoder_frozen()
    assert digest(field.delta) == initial_delta
    optimizer = torch.optim.Adam([field.delta],lr=.05,betas=(.9,.999),eps=1e-8,weight_decay=0)
    assert not optimizer.state
    actual,started = [],time.monotonic()
    for step,frame in enumerate(trace,1):
        optimizer.zero_grad(set_to_none=True)
        image,*_ = field.render(views[frame])
        target = targets[frame,:,40:-40,48:-48].to(image)/255
        loss = .8*(image-target).abs().mean()+.2*fused_dssim(image,target)
        loss.backward()
        assert field.delta.grad is not None and torch.isfinite(field.delta.grad).all()
        optimizer.step(); actual.append(frame)
        if step <= 2 or step%100 == 0 or step == steps:
            row = dict(step=step,frame=frame,loss=float(loss.detach()),delta_gradient_norm=float(field.delta.grad.norm()),elapsed=time.monotonic()-started)
            with (out/'training.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        del image,target,loss
    optimizer.zero_grad(set_to_none=True)
    assert actual == trace
    state = optimizer.state[field.delta]
    assert int(state['step']) == steps and torch.isfinite(field.delta).all()
    assert all(torch.isfinite(state[k]).all() and state[k].shape==field.delta.shape for k in ['exp_avg','exp_avg_sq'])
    after_fit = complete_snapshot(trainer); write(out/'frozen_state_after_fit.json',after_fit)
    assert before == after_fit
    field.assert_decoder_frozen()
    final,_ = evaluate(field,subsets,views,targets,out,'final')
    after = complete_snapshot(trainer); write(out/'frozen_state_after.json',after)
    assert before == after
    field.assert_decoder_frozen()
    assert digest(rng_state()) == initial_rng
    values = field.delta.detach().flatten()
    distribution = dict(min=float(values.min()),max=float(values.max()),mean=float(values.mean()),absolute_mean=float(values.abs().mean()),
        quantiles_0_10_50_90_100=torch.quantile(values,values.new_tensor([0,.1,.5,.9,1])).cpu().tolist())
    torch.save(dict(delta=field.delta.detach(),optimizer=optimizer.state_dict(),step=steps,
        source_checkpoint_sha256=CHECKPOINT_SHA),out/'external_parameters.pt')
    write(out/'sampling_audit.json',dict(draws=len(actual),frames=actual,trace_sha256=trace_hash(actual)))
    paired = {}
    for subset in subsets:
        rows = [dict(frame=a['frame'],**{k:b[k]-a[k] for k in ['psnr','ssim','mae','mse']}) for a,b in zip(initial[subset]['frame_rows'],final[subset]['frame_rows'])]
        paired[subset] = dict(frame_rows=rows,positive_psnr_frames=sum(r['psnr']>0 for r in rows),
            difference={k:final[subset][k]-initial[subset][k] for k in ['psnr','ssim','mae','mse']})
    write(out/'paired_metrics.json',paired)
    verify_files_unchanged()
    result = dict(checks_passed=True,phase=phase,steps=steps,
        strict_initial_image_equality=equality['strict_bitwise_equal'],structural_equivalence_accepted=True,
        original_strict_failure_preserved=True,numerical_tolerance_added=False,
        native_gradient_gate_passed=True,review_sha256=REVIEW_SHA,
        frozen_model_optimizer_sampler_flags_unchanged=True,frozen_model_gradients_all_none=True,
        decoder_copy_unchanged=True,rng_unchanged=True,checkpoint_sha256=CHECKPOINT_SHA,
        source_sha256=sha(Path(__file__)),original_driver_sha256=review['original_driver_sha256'],
        design_sha256=sha(DESIGN),native_binary_sha256=native_sha,
        sampling_sha256=trace_hash(actual),private_opacity_delta_distribution=distribution,
        initial={s:{k:v for k,v in initial[s].items() if k!='frame_rows'} for s in subsets},
        final={s:{k:v for k,v in final[s].items() if k!='frame_rows'} for s in subsets},
        peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,
        scope='Fixed-budget IR-only development diagnostic; strict numerical equality and reviewed structural equivalence remain separate; no RGB benefit measured.')
    write(out/'complete.json',result)
    print(json.dumps(result,indent=2),flush=True)
    Framework.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['math','smoke','full'],default='math')
    parser.add_argument('--reviewed-smoke',type=Path)
    args = parser.parse_args()
    run(args.phase,args.reviewed_smoke)
