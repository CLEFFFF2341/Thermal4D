"""Frozen original R10 IR representation; only an external raw-opacity offset is fitted."""
import argparse
import copy
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from probe_ir_private_warm_refit_v2 import (
    ROOT, REPORTS, SOURCE, CONSTANT_REPORT, sha, digest, read, write,
    replay, trace_hash, verify_initialization_inputs,
)
from diagnose_round10_resume_rendering import snapshot, nested_record, image_record
from train_shared_features import rng_state, restore_rng
import Framework
from Implementations import Datasets
import Methods.FasterGS4D.SharedSpectralFeatures as spectral
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std, hermite_values
from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.utils import rgb_to_sh0
from Optim.Losses.DSSIM import fused_dssim

DESIGN = REPORTS / 'ir_shared_feature_private_opacity_design_20261106.md'
CHECKPOINT_SHA = 'e5f86b0911b021f59d88794ea5399135610139c1f30c5591fa987829eb751e23'
FULL_TRACE_SHA = 'a1f7869362af88413213b9fdf13867fc8c421ba97373eba0c4d99e28262aaa81'
SEED, MIN_FREE_MIB = 0, 6369


def complete_snapshot(trainer):
    return dict(existing_snapshot=snapshot(trainer),
        requires_grad={k: p.requires_grad for k, p in trainer.model.named_parameters()},
        module_training={k: m.training for k, m in trainer.model.named_modules()},
        gradients_all_none=all(p.grad is None for p in trainer.model.parameters()),
        full_sampler_state=nested_record(vars(trainer.train_sampler)))


def same_value(a, b):
    if torch.is_tensor(a):
        return (torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
                and a.device == b.device and torch.equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def cpu_math():
    raw = torch.tensor([-.4, .2, -.1], dtype=torch.float64, device='cpu')
    delta = torch.tensor([.1, -.15, .05], dtype=torch.float64, device='cpu', requires_grad=True)
    features = F.softplus(torch.arange(15, dtype=torch.float64, device='cpu').reshape(3, 5) / 10 - .5)
    features = torch.cat([features, torch.ones((3, 1), dtype=torch.float64, device='cpu')], dim=1)
    weight1 = torch.arange(24, dtype=torch.float64, device='cpu').reshape(6, 4) / 30 - .3
    weight2 = torch.tensor([.2, -.5, .3, .7], dtype=torch.float64, device='cpu')

    def toy(offset):
        alpha = (raw + offset).sigmoid()
        weights = alpha * torch.cat([torch.ones_like(alpha[:1]), (1-alpha).cumprod(0)[:-1]])
        latent = (weights[:, None] * features).sum(0)
        return (F.silu(latent @ weight1) @ weight2).sigmoid()

    assert torch.autograd.gradcheck(toy, (delta,), eps=1e-6, atol=1e-7, rtol=1e-5)
    gradient = torch.autograd.grad(toy(delta), delta)[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    assert torch.equal(raw + torch.zeros_like(raw), raw)
    result = dict(checks_passed=True, double_gradcheck=True, gradient_norm=float(gradient.norm()),
        zero_delta_raw_opacity_bitwise_equal=True, cuda_initialized=torch.cuda.is_initialized(), optimizer_steps=0,
        expression='Native-style alpha compositing of five fixed features and 1, followed by a frozen nonlinear decoder; no normalization.')
    print(json.dumps(dict(stage='cpu_math', **result)), flush=True)
    return result


class ExternalOpacity:
    def __init__(self, trainer):
        self.trainer = trainer
        gs = trainer.model.gaussians
        self.delta = torch.nn.Parameter(torch.zeros_like(gs.raw_opacities))
        self.decoder = copy.deepcopy(trainer.model.shared_spectral_decoder)
        self.decoder.requires_grad_(False)
        self.decoder.eval()
        assert same_value(self.decoder.state_dict(), trainer.model.shared_spectral_decoder.state_dict())
        self.decoder_initial_hash = digest(self.decoder.state_dict())
        self.decoder_training_flags = {k: m.training for k, m in self.decoder.named_modules()}

    def assert_decoder_frozen(self):
        assert digest(self.decoder.state_dict()) == self.decoder_initial_hash
        assert all(not p.requires_grad and p.grad is None for p in self.decoder.parameters())
        assert {k: m.training for k, m in self.decoder.named_modules()} == self.decoder_training_flags

    def latent(self, view, expected_arguments=None):
        gs = self.trainer.model.gaussians
        g = lambda value: value.detach()
        sigma = temporal_std(g(gs.raw_left_isoclinic_rotations), g(gs.raw_right_isoclinic_rotations),
                             g(gs.raw_spatial_scales), g(gs.raw_temporal_scales))
        u = ((float(view.timestamp)-g(gs.temporal_means))/sigma).clamp(-3, 3)
        raw = (g(gs.thermal_dc)*hermite_values(u)).sum(1)
        feature = F.softplus(raw)
        feature = torch.cat([feature, torch.ones_like(feature[:, :1])], dim=1)
        images = []
        for number, start in enumerate([0, 3]):
            coefficients = rgb_to_sh0(feature[:, start:start+3])[:, None].contiguous()
            arguments = dict(spatial_means=g(gs.spatial_means), temporal_means=g(gs.temporal_means),
                spatial_scales=g(gs.raw_spatial_scales), temporal_scales=g(gs.raw_temporal_scales),
                left_isoclinic_rotations=g(gs.raw_left_isoclinic_rotations),
                right_isoclinic_rotations=g(gs.raw_right_isoclinic_rotations),
                opacities=g(gs.raw_opacities)+self.delta, sh_coefficients_0=coefficients,
                sh_coefficients_rest=g(gs.sh_coefficients_rest), densification_info=torch.empty(0),
                rasterizer_settings=extract_settings(view, 1, feature.new_zeros(3)))
            if expected_arguments is not None:
                assert same_value(arguments, expected_arguments[number]), f'Original native arguments differ: frame {view.frame_idx}, pass {number}'
            images.append(diff_rasterize(**arguments))
        return torch.cat(images, dim=0)

    def observe(self, features, view):
        model = self.trainer.model
        value = self.decoder.ir_scalar(features)*255
        index = value.floor().long().clamp(0, 254)
        fraction = value-index
        palette = model.thermal_palette.detach()
        image = (palette[index]*(1-fraction[..., None])+palette[index+1]*fraction[..., None]).permute(2, 0, 1).contiguous()
        rig = int(model.thermal_observation_rigs[view.global_frame_idx])
        theta = model.thermal_observation_affines[rig, round(view.timestamp*735)].detach()
        grid = F.affine_grid(theta[None], (1, *image.shape), align_corners=False)
        image = F.grid_sample(image[None], grid, align_corners=False)[0][:, 40:-40, 48:-48]
        return image, grid

    def render(self, view, expected_arguments=None):
        features = self.latent(view, expected_arguments)
        image, grid = self.observe(features, view)
        alpha = features[5]
        warped = F.grid_sample(alpha[None, None], grid, align_corners=False)[0, 0, 40:-40, 48:-48]
        return image, alpha, grid, warped, features


@torch.no_grad()
def original_capture(trainer, view):
    arguments, outputs = [], []
    original_native = spectral.diff_rasterize

    def capture(**kwargs):
        arguments.append(kwargs)
        result = original_native(**kwargs)
        outputs.append(result)
        return result

    with patch.object(spectral, 'diff_rasterize', side_effect=capture):
        image, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color, thermal=True)
    assert spectral.diff_rasterize is original_native and len(arguments) == len(outputs) == 2
    return image[:, 40:-40, 48:-48], arguments, torch.cat(outputs, dim=0)


def metric_row(prediction, target, frame):
    prediction = prediction.clamp(0, 1)
    error = (prediction-target)*255
    mse = error.square().mean()
    return dict(frame=frame, psnr=float(-10*(mse/255**2).clamp_min(1e-12).log10()),
        ssim=float(1-fused_dssim(prediction, target)), mae=float(error.abs().mean()), mse=float(mse))


def metric_summary(rows):
    return dict(frames=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in ['psnr', 'ssim', 'mae', 'mse']}, frame_rows=rows)


@torch.no_grad()
def evaluate(field, subsets, views, targets, out, label, compare_original=False):
    from ir_probe_support_stats import support_statistics, merge_support_statistics
    results, original_results, supports, comparisons = {}, {}, {}, []
    rng_before = rng_state()
    for subset, ids in subsets.items():
        rows, original_rows, support_rows = [], [], []
        for position, frame in enumerate(ids):
            view = views[frame]
            target = targets[frame, :, 40:-40, 48:-48].to(field.delta)/255
            arguments = None
            if compare_original:
                reference, arguments, original_features = original_capture(field.trainer, view)
                common, _ = field.observe(original_features, view)
                assert torch.equal(reference, common), f'Common-native-input decoder/observation mismatch on {frame}'
            image, alpha, grid, warped, features = field.render(view, arguments)
            row = metric_row(image, target, frame)
            rows.append(row)
            indicators = torch.stack([(alpha == 0).to(alpha), (alpha > 0).to(alpha), torch.ones_like(alpha)])
            source_support_weights = F.grid_sample(indicators[None], grid, align_corners=False)[0, :, 40:-40, 48:-48]
            support_rows.append(support_statistics(alpha, grid, image.clamp(0, 1), target,
                warped_alpha=warped, source_support_weights=source_support_weights))
            if compare_original:
                item = image_record(image.cpu().contiguous().numpy(), reference.cpu().contiguous().numpy())
                item.update(frame=frame, strict_bitwise_equal=torch.equal(image, reference),
                    reference_float_sha256=hashlib.sha256(reference.cpu().contiguous().numpy().tobytes()).hexdigest(),
                    reference_rounded_sha256=hashlib.sha256(np.rint(reference.cpu().numpy()*255).astype(np.uint8).tobytes()).hexdigest(),
                    native_arguments_bitwise_equal=True, common_input_decoder_observation_bitwise_equal=True)
                original_row = metric_row(reference, target, frame)
                item['metric_difference'] = {k: row[k]-original_row[k] for k in ['psnr','ssim','mae','mse']}
                comparisons.append(item)
                original_rows.append(original_row)
                del reference, arguments, original_features, common
            anomaly = int(torch.count_nonzero(features[:5, alpha == 0]))
            support_rows[-1]['feature_nonzero_channels_at_source_zero_alpha'] = anomaly
            if (position+1) % 128 == 0 or position+1 == len(ids):
                print(json.dumps(dict(stage=label, subset=subset, processed=position+1, total=len(ids))), flush=True)
        results[subset] = metric_summary(rows)
        supports[subset] = dict(aggregate=merge_support_statistics(support_rows),
            feature_nonzero_channels_at_source_zero_alpha=sum(r['feature_nonzero_channels_at_source_zero_alpha'] for r in support_rows),
            frame_rows=[dict(frame=i, statistics=r) for i,r in zip(ids, support_rows)])
        if compare_original:
            original_results[subset] = metric_summary(original_rows)
    assert digest(rng_state()) == digest(rng_before), 'Evaluation consumed RNG'
    write(out / f'{label}_metrics.json', results)
    write(out / f'{label}_support.json', supports)
    if compare_original:
        equality = dict(images=len(comparisons), strict_bitwise_equal=all(r['strict_bitwise_equal'] for r in comparisons),
            native_calls_with_all_arguments_compared=2*len(comparisons),
            changed_frames=[r['frame'] for r in comparisons if not r['strict_bitwise_equal']],
            native_arguments_bitwise_equal=True, common_input_decoder_observation_bitwise_equal=True,
            maximum_float_difference=max(r['max_float_difference'] for r in comparisons),
            frame_rows=comparisons, original_metrics=original_results,
            metric_differences={s: {k: results[s][k]-original_results[s][k] for k in ['psnr','ssim','mae','mse']} for s in subsets})
        write(out / 'initial_equivalence.json', equality)
        return results, equality
    return results, None


def native_gradient_check(trainer, view, target, out):
    state = rng_state()
    field = ExternalOpacity(trainer)

    def objective():
        image, *_ = field.render(view)
        return (image.double()-target.to(image).double()/255).square().mean()

    loss = objective()
    gradient = torch.autograd.grad(loss, field.delta)[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    index = int(gradient.abs().flatten().argmax())
    analytic = float(gradient.flatten()[index])
    rows = []
    with torch.no_grad():
        for epsilon in [.01, .003, .001]:
            field.delta.flatten()[index] = epsilon
            plus = float(objective())
            field.delta.flatten()[index] = -epsilon
            minus = float(objective())
            field.delta.flatten()[index] = 0
            numerical = (plus-minus)/(2*epsilon)
            rows.append(dict(epsilon=epsilon, analytic=analytic, numerical=numerical,
                relative_error=abs(analytic-numerical)/max(abs(analytic),abs(numerical),1e-12)))
    assert torch.count_nonzero(field.delta) == 0
    field.assert_decoder_frozen()
    result = dict(frame=view.frame_idx, parameter_flat_index=index, gradient_norm=float(gradient.norm()),
        finite_differences=rows, checks_passed=any(r['relative_error'] < .05 for r in rows), optimizer_steps=0,
        frozen_model_gradients_all_none=all(p.grad is None for p in trainer.model.parameters()),
        diagnostic_objective='double-reduced crop MSE; training objective remains .8 L1 + .2 DSSIM')
    del gradient, loss, field
    gc.collect(); torch.cuda.empty_cache()
    restore_rng(state)
    result['rng_restored'] = digest(rng_state()) == digest(state)
    write(out / 'native_gradient_audit.json', result)
    assert result['checks_passed'] and result['rng_restored'] and result['frozen_model_gradients_all_none'], result
    return result


def run(phase, reviewed_smoke):
    math = cpu_math()
    if phase == 'math':
        return
    manifest = read(CONSTANT_REPORT)
    verify_initialization_inputs(manifest)
    support_check_path = REPORTS/'ir_probe_support_stats_cpu_checks_20261106.json'
    support_check = read(support_check_path)
    assert support_check['checks_passed'] and not support_check['cuda_initialized']
    for name, expected in support_check['source_sha256'].items():
        assert sha(ROOT/name) == expected, name
    source_protocol = read(SOURCE / 'protocol.json')
    assert not source_protocol['official_test_used']
    ids = source_protocol['training_indices']
    subsets = {'fit': [i for i in ids if i%64 >= 8], 'check': [i for i in ids if i%64 < 8]}
    assert [len(subsets['fit']),len(subsets['check'])] == [544,96]
    assert subsets['fit'] == manifest['split']['fit_indices'] and subsets['check'] == manifest['split']['check_indices']
    assert set(ids).isdisjoint(source_protocol['validation_indices']) and len(set(ids)) == 640
    assert trace_hash(replay(subsets['fit'],2000)) == FULL_TRACE_SHA
    assert source_protocol['arguments']['ir_crop_x'] == 48 and source_protocol['arguments']['ir_crop_y'] == 40
    checkpoint_sha = sha(SOURCE/'prefix.train'); assert checkpoint_sha == CHECKPOINT_SHA
    files = [Path(__file__), DESIGN, CONSTANT_REPORT, SOURCE/'protocol.json', support_check_path,
        ROOT/'deployment/check_ir_probe_support_stats.py',
        ROOT/'deployment/probe_ir_private_warm_refit_v2.py', ROOT/'deployment/diagnose_round10_resume_rendering.py',
        ROOT/'deployment/train_shared_features.py', ROOT/'deployment/ir_probe_support_stats.py',
        ROOT/'src/Methods/FasterGS4D/Thermal.py', ROOT/'src/Methods/FasterGS4D/utils.py', ROOT/'src/Optim/Losses/DSSIM.py',
        ROOT/'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/torch_bindings/rasterization.py',
        ROOT/'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/torch_bindings/__init__.py',
        ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json', ROOT/'dataset/dtg/HairDryerDark/thermal/dataset.json']
    sources = {str(p.relative_to(ROOT)): sha(p) for p in files}
    sources.update(source_protocol['source_sha256'])
    for name, expected in sources.items():
        assert sha(ROOT/name) == expected, name
    free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free >= MIN_FREE_MIB, free
    steps = 2 if phase == 'smoke' else 2000
    trace = replay(subsets['fit'], steps)
    protocol = dict(phase=phase, steps=steps, seed=SEED, fit_indices=subsets['fit'], check_indices=subsets['check'],
        source_sha256=sources, checkpoint_sha256=checkpoint_sha, design_sha256=sha(DESIGN),
        input_file_sha256=manifest['input_file_sha256'], input_manifest_sha256=manifest['input_manifest_sha256'],
        initialization='External raw-opacity delta=0; unchanged original trained R10 representation.',
        expected_sampling_sha256=trace_hash(trace), full_sampling_sha256=FULL_TRACE_SHA,
        adam=dict(lr=.05,betas=[.9,.999],eps=1e-8,weight_decay=0), crop_xy=[48,40],
        loss='.8 L1 + .2 fused_DSSIM', launch_free_vram_mib=free,
        main_validation_evaluated=False, official_test_pixels_loaded=False,
        check_scope='Development-only new-parameter holdout; source R10 saw all 640 optimization images.')
    if phase == 'full':
        assert reviewed_smoke is not None
        smoke = read(reviewed_smoke/'complete.json'); smoke_protocol = read(reviewed_smoke/'protocol.json')
        assert smoke['checks_passed'] and smoke['phase'] == 'smoke' and smoke['steps'] == 2
        for key in ['source_sha256','checkpoint_sha256','design_sha256','input_file_sha256','input_manifest_sha256',
                    'fit_indices','check_indices','adam','crop_xy','loss','initialization','full_sampling_sha256']:
            assert protocol[key] == smoke_protocol[key], f'Full/smoke manifest mismatch: {key}'
    out = REPORTS/('ir_shared_feature_private_opacity_smoke_20261106' if phase == 'smoke' else 'ir_shared_feature_private_opacity2000_20261106')
    out.mkdir(exist_ok=False)
    write(out/'protocol.json',protocol); write(out/'cpu_math_audit.json',math)
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views = {v.frame_idx:v for v in dataset.data['train']}
    targets = load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
    trainer = torch.load(SOURCE/'prefix.train',weights_only=False)
    assert trainer.model.num_iterations_trained == 30000 and isinstance(trainer.renderer,spectral.SharedFeatureRenderer)
    assert trainer.renderer.model is trainer.model
    before = complete_snapshot(trainer)
    assert before['gradients_all_none']
    write(out/'frozen_state_before.json',before)
    opacity = [g for g in trainer.model.gaussians.optimizer.param_groups if g['name']=='opacities']
    assert len(opacity)==1 and float(opacity[0]['lr']) == .05
    import FasterGS4DCudaBackend._C as native
    protocol.update(native_binary_sha256=sha(Path(native.__file__)),
        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,gpu=torch.cuda.get_device_name(),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            default_dtype=str(torch.get_default_dtype()),deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
        frozen_state_initial_sha256=digest(before), gaussian_count=len(trainer.model.gaussians.raw_opacities))
    if phase == 'full':
        for key in ['native_binary_sha256','runtime','frozen_state_initial_sha256','gaussian_count']:
            assert protocol[key] == smoke_protocol[key], key
    write(out/'protocol.json',protocol)

    def verify_files_unchanged():
        verify_initialization_inputs(manifest)
        assert sha(SOURCE/'prefix.train') == checkpoint_sha
        assert sha(Path(native.__file__)) == protocol['native_binary_sha256']
        for name,expected in sources.items():
            assert sha(ROOT/name)==expected,name

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    initial_rng = digest(rng_state())
    field = ExternalOpacity(trainer)
    initial_delta = digest(field.delta)
    protocol.update(initial_rng_sha256=initial_rng, initial_delta_sha256=initial_delta, decoder_copy_sha256=field.decoder_initial_hash)
    if phase == 'full':
        for key in ['initial_rng_sha256','initial_delta_sha256','decoder_copy_sha256']:
            assert protocol[key] == smoke_protocol[key], key
    write(out/'protocol.json',protocol)
    assert torch.count_nonzero(field.delta)==0
    initial, equality = evaluate(field,subsets,views,targets,out,'initial',compare_original=True)
    after_initial = complete_snapshot(trainer)
    write(out/'frozen_state_after_initial.json',after_initial)
    assert before == after_initial
    field.assert_decoder_frozen()
    if not equality['strict_bitwise_equal']:
        verify_files_unchanged()
        write(out/'strict_equivalence_failure.json',dict(status='stopped_before_gradient_check_or_optimization',
            optimizer_steps=0, frozen_state_unchanged=True, strict_bitwise_equal=False,
            checkpoint_source_data_native_files_unchanged=True,
            changed_frames=equality['changed_frames'], maximum_float_difference=equality['maximum_float_difference'],
            next_step='Separate fixed-weight IR repeatability audit and explicit review; no automatic tolerance change.'))
        raise RuntimeError('Independent original/delta0 IR inference is not bitwise equal; retained strict failure, no fitting performed')
    if phase == 'smoke':
        native_gradient_check(trainer,views[subsets['fit'][0]],targets[subsets['fit'][0],:,40:-40,48:-48],out)
    after_preflight = complete_snapshot(trainer)
    write(out/'frozen_state_after_preflight.json',after_preflight)
    assert before == after_preflight and digest(rng_state()) == initial_rng
    field.assert_decoder_frozen()
    assert digest(field.delta) == initial_delta
    optimizer = torch.optim.Adam([field.delta],lr=.05,betas=(.9,.999),eps=1e-8,weight_decay=0)
    assert not optimizer.state
    actual, started = [], time.monotonic()
    for step, frame in enumerate(trace,1):
        optimizer.zero_grad(set_to_none=True)
        image, *_ = field.render(views[frame])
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
        source_checkpoint_sha256=checkpoint_sha),out/'external_parameters.pt')
    write(out/'sampling_audit.json',dict(draws=len(actual),frames=actual,trace_sha256=trace_hash(actual)))
    paired = {}
    for subset in subsets:
        rows = [dict(frame=a['frame'],**{k:b[k]-a[k] for k in ['psnr','ssim','mae','mse']}) for a,b in zip(initial[subset]['frame_rows'],final[subset]['frame_rows'])]
        paired[subset] = dict(frame_rows=rows,positive_psnr_frames=sum(r['psnr']>0 for r in rows),
            difference={k:final[subset][k]-initial[subset][k] for k in ['psnr','ssim','mae','mse']})
    write(out/'paired_metrics.json',paired)
    verify_files_unchanged()
    result = dict(checks_passed=True,phase=phase,steps=steps,strict_initial_image_equality=True,
        frozen_model_optimizer_sampler_flags_unchanged=True,frozen_model_gradients_all_none=True,
        decoder_copy_unchanged=True,rng_unchanged=True,checkpoint_sha256=checkpoint_sha,
        source_sha256=sha(Path(__file__)),design_sha256=sha(DESIGN),native_binary_sha256=protocol['native_binary_sha256'],
        sampling_sha256=trace_hash(actual),private_opacity_delta_distribution=distribution,
        initial={s:{k:v for k,v in initial[s].items() if k!='frame_rows'} for s in subsets},
        final={s:{k:v for k,v in final[s].items() if k!='frame_rows'} for s in subsets},
        peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,
        scope='Fixed-budget IR-only development diagnostic on previously seen R10 scenes; no RGB benefit measured.')
    write(out/'complete.json',result)
    print(json.dumps(result,indent=2),flush=True)
    Framework.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['math','smoke','full'],default='math')
    parser.add_argument('--reviewed-smoke',type=Path)
    args = parser.parse_args()
    run(args.phase,args.reviewed_smoke)
