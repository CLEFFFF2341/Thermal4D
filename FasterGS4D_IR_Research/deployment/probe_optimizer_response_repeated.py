"""Preregistered 04C repeated scalar response, separate from the failed strict probe.

Uses native saved-state Adam, four repetitions per state and twelve RGB references.
The empirical ten-range label has no confidence level and is not a quality gate.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import probe_optimizer_response as base
import probe_render_repeatability as repeat

ROOT = base.ROOT
N_REPEATS = 4
AGGREGATE_METRICS = ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled')
FRAME_METRICS = ('native_rgb_loss', 'gradient_MAE')


def stats(values):
    assert values and all(math.isfinite(value) for value in values)
    return {'count': len(values), 'mean': math.fsum(values) / len(values),
            'min': min(values), 'max': max(values), 'range': max(values) - min(values)}


def describe_scalar(reference_blocks, candidate, baseline_range, joint=None):
    assert len(reference_blocks) == 3 and all(len(block) == 4 for block in reference_blocks)
    assert len(candidate) == 4 and math.isfinite(baseline_range) and baseline_range >= 0
    reference = [value for block in reference_blocks for value in block]
    r, c = stats(reference), stats(candidate)
    means = [stats(block)['mean'] for block in reference_blocks]
    components = {'theta0_04b_range': baseline_range, 'rgb_reference_12_range': r['range'],
                  'candidate_4_range': c['range'], 'rgb_reference_block_mean_range': max(means) - min(means)}
    joint_comparison = None
    if joint is not None:
        assert len(joint) == 4
        j = stats(joint)
        components['assembled_and_true_joint_8_range'] = stats(candidate + joint)['range']
        joint_comparison = {'true_joint': j, 'assembled_minus_true_joint_mean': c['mean'] - j['mean']}
    e = max(components.values())
    difference = c['mean'] - r['mean']
    interval = [c['min'] - r['max'], c['max'] - r['min']]
    separated = interval[0] > 0 or interval[1] < 0
    resolved = separated and abs(difference) > 10 * e
    label = ('observable_increase' if difference > 0 else 'observable_decrease') if resolved else 'unresolved_at_observed_precision'
    return {'reference_12': r, 'candidate_4': c, 'signed_mean_difference': difference,
            'observed_difference_range': interval, 'reference_block_means_pre_alpha0_post': means,
            'empirical_noise_components': components, 'empirical_noise_e': e, 'ten_times_e': 10 * e,
            'zero_fluctuation_observed': e == 0, 'difference_range_excludes_zero': separated,
            'descriptive_label': label, 'label_is_significance_test': False,
            'no_probability_bound_claimed': True, 'joint_equivalent_state_comparison': joint_comparison}


def series(state, metric, frame=None):
    return [record['aggregate'][metric] if frame is None else record['frames'][str(frame)][metric]
            for record in state['records']]


def summarize_state(state, observers):
    return {'aggregate': {metric: stats(series(state, metric)) for metric in AGGREGATE_METRICS},
            'per_frame': {str(index): {metric: stats(series(state, metric, index)) for metric in FRAME_METRICS}
                          for index in observers}}


def compare_state(state, references, calibration, observers, joint=None):
    result = {'aggregate': {}, 'per_frame': {}}
    for metric in AGGREGATE_METRICS:
        b_range = calibration['summary']['aggregate_metric_ranges'][metric]['range']
        result['aggregate'][metric] = describe_scalar([series(item, metric) for item in references],
            series(state, metric), b_range, None if joint is None else series(joint, metric))
    for index in observers:
        result['per_frame'][str(index)] = {}
        for metric in FRAME_METRICS:
            b_metric = 'roi_gradient_MAE' if metric == 'gradient_MAE' else metric
            b_range = calibration['summary']['per_frame'][str(index)][b_metric]['range']
            result['per_frame'][str(index)][metric] = describe_scalar(
                [series(item, metric, index) for item in references], series(state, metric, index), b_range,
                None if joint is None else series(joint, metric, index))
    return result


def tracked_sources():
    names = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    return {name: base.sha256(ROOT / name) for name in names}


def load_calibrations(config_hash, manifest_hash, source_hashes, observers):
    """Fail closed unless both completed 04B runs bind to current immutable inputs."""
    results, bindings = {}, {}
    for iteration in (15000, 30000):
        directory = ROOT / 'reports' / f'render_repeatability_s1_{iteration}'
        files = {name: directory / name for name in ('protocol.json', 'result.json', 'input_image_sha256.json')}
        if not all(path.is_file() for path in files.values()):
            raise FileNotFoundError(f'Complete 04B calibration is required: {directory}')
        protocol = json.loads(files['protocol.json'].read_text())
        result = json.loads(files['result.json'].read_text())
        image_hashes = json.loads(files['input_image_sha256.json'].read_text())
        assert protocol['name'] == 'val_ir_s1' and protocol['observer_indices'] == observers
        assert protocol['repeats'] == 16 and result['complete'] and result['snapshot_iteration'] == iteration
        assert len(result['records']) == 16 and [r['repeat'] for r in result['records']] == list(range(16))
        assert result['parameter_optimizer_sha256_before'] == result['parameter_optimizer_sha256_after']
        for key in ('parameters_optimizer_gradients_unchanged_before_any_repair', 'other_trainer_state_unchanged',
                    'rng_unchanged', 'input_files_unchanged'):
            assert result['final_checks'][key] is True, (iteration, key)
        assert result['final_checks']['optimizer_steps_executed'] == 0
        assert result['final_checks']['backward_passes_executed'] == 0 and result['final_checks']['model_saved'] is False
        assert protocol['input_sha256']['config'] == config_hash and protocol['input_sha256']['manifest'] == manifest_hash
        assert protocol['source_sha256'] == source_hashes
        for key, path in {'script': Path(repeat.__file__), 'helper': Path(base.__file__),
                          'evaluator': ROOT / 'deployment/evaluate.py',
                          'repeat_protocol': ROOT / 'reports/PROTOCOL_04B_RENDER_REPEATABILITY.md',
                          'original_response_protocol': ROOT / 'reports/PROTOCOL_04_DIAGNOSTIC.md'}.items():
            assert protocol['input_sha256'][key] == base.sha256(path), (iteration, key)
        snapshot = Path(protocol['snapshot']).resolve()
        assert snapshot.is_relative_to(ROOT / 'output') and snapshot.name == f'recovery_{iteration:08d}.resume'
        assert base.sha256(snapshot) == protocol['input_sha256']['snapshot']
        assert len(image_hashes) == 16 and all(base.sha256(path) == value for path, value in image_hashes.items())
        assert result['native_binary_sha256'] and all(base.sha256(path) == value for path, value in result['native_binary_sha256'].items())
        for record in result['records']:
            assert record['rng_unchanged'] and list(record['frames']) == [str(i) for i in observers]
            for frame in record['frames'].values():
                assert frame['gradient_samples'] > 0
                assert all(math.isfinite(frame[key]) for key in FRAME_METRICS)
        # Recompute every baseline scalar range from its 16 raw repetitions.
        for metric in AGGREGATE_METRICS:
            expected = stats([record['aggregate'][metric] for record in result['records']])['range']
            assert result['summary']['aggregate_metric_ranges'][metric]['range'] == expected
        for index in observers:
            for metric in FRAME_METRICS:
                expected = stats([record['frames'][str(index)][metric] for record in result['records']])['range']
                key = 'roi_gradient_MAE' if metric == 'gradient_MAE' else metric
                assert result['summary']['per_frame'][str(index)][key]['range'] == expected
        results[iteration] = result
        bindings[iteration] = {'files': {str(path): base.sha256(path) for path in files.values()},
                               'snapshot': str(snapshot), 'snapshot_sha256': protocol['input_sha256']['snapshot'],
                               'image_sha256': image_hashes, 'native_binary_sha256': result['native_binary_sha256']}
    return results, bindings


def rgb_inputs(gaussians):
    """Exactly the nine tensor arguments selected by render_image_training(... thermal=False)."""
    return {'spatial_means': gaussians.spatial_means, 'temporal_means': gaussians.temporal_means,
            'spatial_scales': gaussians.raw_spatial_scales, 'temporal_scales': gaussians.raw_temporal_scales,
            'left_isoclinic_rotations': gaussians.raw_left_isoclinic_rotations,
            'right_isoclinic_rotations': gaussians.raw_right_isoclinic_rotations,
            'opacities': gaussians.raw_opacities, 'sh_coefficients_0': gaussians.sh_coefficients_0,
            'sh_coefficients_rest': gaussians.sh_coefficients_rest}


def exact_tensors(current, expected):
    torch = base.torch
    assert current.keys() == expected.keys()
    return all(a.shape == expected[name].shape and a.dtype == expected[name].dtype
               and a.stride() == expected[name].stride() and torch.equal(a, expected[name])
               for name, a in current.items())


def optimizer_hash(frozen):
    return base.tree_hash({group['name']: {
        'state': frozen.optimizer.state.get(group['params'][0], {}), 'gradient': group['params'][0].grad,
        'group': {key: value for key, value in group.items() if key != 'params'}} for group in frozen.groups})


def gradient_statistics(frozen, rgb_grads, ir_grads, theta_rgb, theta_joint):
    torch = base.torch
    result = {}
    for name in frozen.names:
        initial = frozen.saved[name]['parameter'].to(theta_rgb[name])
        dr, dj = theta_rgb[name] - initial, theta_joint[name] - initial
        change = theta_joint[name] - theta_rgb[name]
        result[name] = {'raw_rgb_vs_weighted_ir_gradients': base.vector_stats(rgb_grads[name], ir_grads[name]),
            'native_rgb_vs_joint_increment': base.vector_stats(dr, dj),
            'extra_ir_increment_norm': math.sqrt(base.dot64(change, change)),
            'rgb_gradient_dot_extra_ir_increment': base.dot64(rgb_grads[name], change),
            'rgb_gradient_dot_rgb_increment': base.dot64(rgb_grads[name], dr),
            'rgb_gradient_dot_joint_increment': base.dot64(rgb_grads[name], dj),
            'extra_ir_nonzero_elements': int(torch.count_nonzero(change).item())}
    return result


def cpu_check():
    import yaml
    strong = describe_scalar([[1.] * 4] * 3, [0.9] * 4, .001)
    assert strong['descriptive_label'] == 'observable_decrease'
    assert strong['empirical_noise_e'] == .001
    assert describe_scalar([[1.] * 4] * 3, [0.9] * 4, .02)['descriptive_label'] == 'unresolved_at_observed_precision'
    assert describe_scalar([[1.] * 4] * 3, [1.] * 4, 0)['descriptive_label'] == 'unresolved_at_observed_precision'
    assert describe_scalar([[1.] * 4] * 3, [.9] * 4, 0)['zero_fluctuation_observed']
    joint = describe_scalar([[1.] * 4] * 3, [.9] * 4, .001, joint=[.5] * 4)
    assert joint['empirical_noise_e'] == .4 and joint['descriptive_label'] == 'unresolved_at_observed_precision'
    assert joint['joint_equivalent_state_comparison']['assembled_minus_true_joint_mean'] == .4
    drift = describe_scalar([[1.] * 4, [1.1] * 4, [1.2] * 4], [.9] * 4, 0)
    assert abs(drift['empirical_noise_components']['rgb_reference_block_mean_range'] - .2) < 1e-15
    restoration = base.test_restoration(native=False)
    source = Path(__file__).read_text(encoding='utf-8')
    calls = [ast.unparse(n.func) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert 'torch.save' not in calls and 'trainer.run' not in calls and 'trainer.save' not in calls
    assert 'frozen.step' in calls
    config_path = ROOT / 'configs/val_ir_s1.yaml'
    config = yaml.safe_load(config_path.read_text())
    manifest_path = Path(config['DATASET']['PATH']) / 'alignment.json'
    calibrations, bindings = load_calibrations(base.sha256(config_path), base.sha256(manifest_path),
                                              tracked_sources(), base.select_frames()[1])
    assert not base.torch.cuda.is_initialized()
    return {'cpu_checks_passed': True, 'empirical_label_and_zero_noise_checks': True,
        'joint_union_range_and_reference_drift_checks': True, 'native_state_helper_cpu_check': restoration,
        'static_no_model_save_or_training_loop': True, 'cuda_initialized': False, 'native_gpu_tested_here': False,
        'actual_04b_both_calibrations_verified': True,
        'calibration_snapshot_sha256': {str(i): binding['snapshot_sha256'] for i, binding in bindings.items()},
        'calibration_aggregate_ranges': {str(i): value['summary']['aggregate_metric_ranges'] for i, value in calibrations.items()},
        'script_sha256': base.sha256(Path(__file__)), 'base_helper_sha256': base.sha256(Path(base.__file__)),
        'repeat_helper_sha256': base.sha256(Path(repeat.__file__))}


def run(args):
    torch, np = base.torch, base.np
    import yaml
    import Framework
    from Implementations import Datasets, Methods
    from PIL import Image

    assert args.name == 'val_ir_s1'
    config_path = ROOT / 'configs' / f'{args.name}.yaml'
    config = yaml.safe_load(config_path.read_text())
    manifest_path = Path(config['DATASET']['PATH']) / 'alignment.json'
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['train']) == 644 and (manifest['width'], manifest['height']) == (320, 240)
    batches, observers = base.select_frames()
    sources = tracked_sources()
    calibrations, calibration_bindings = load_calibrations(base.sha256(config_path), base.sha256(manifest_path), sources, observers)
    snapshot = args.snapshot.resolve()
    matching = [iteration for iteration, binding in calibration_bindings.items() if Path(binding['snapshot']).resolve() == snapshot]
    assert len(matching) == 1, 'Snapshot must match exactly one verified 04B input'
    iteration = matching[0]
    calibration = calibrations[iteration]
    out = args.out.resolve()
    assert out.is_relative_to(ROOT / 'reports')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite evidence: {out}')
    files = {'snapshot': snapshot, 'config': config_path, 'manifest': manifest_path, 'script': Path(__file__),
        'base_helper': Path(base.__file__), 'repeat_helper': Path(repeat.__file__), 'evaluator': ROOT / 'deployment/evaluate.py',
        'protocol_04c': ROOT / 'reports/PROTOCOL_04C_REPEATED_RESPONSE.md',
        'protocol_04': ROOT / 'reports/PROTOCOL_04_DIAGNOSTIC.md',
        'protocol_04b': ROOT / 'reports/PROTOCOL_04B_RENDER_REPEATABILITY.md'}
    hashes = {name: base.sha256(path) for name, path in files.items()}
    protocol = {'name': args.name, 'snapshot_iteration': iteration, 'input_sha256': hashes,
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_dirty': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).splitlines(),
        'source_sha256': sources, 'calibration_bindings': calibration_bindings,
        'rgb_batches': batches, 'thermal_indices': [b[0] for b in batches], 'observer_indices': observers,
        'repeats_per_state': N_REPEATS, 'reference_repeats': 12, 'groups': [*base.SHARED, 'all_shared'],
        'alphas': list(base.ALPHAS), 'order': ['rgb_pre', 'true_joint', 'alpha0', '7 groups then all_shared, each .5 then 1', 'rgb_post'],
        'state_base': 'theta_RGB + alpha P_group(theta_joint - theta_RGB); saved LR and shared gRGB',
        'scope': 'training-only conditional response; not continuation, validation, algorithm success or significance',
        'strict_04_and_04b_unchanged': True,
        'selected_frames': {str(i): manifest['train'][i] for i in [j for b in batches for j in b] + observers},
        'gradient_accumulation_note': 'Separate weighted IR derivative then sum with shared gRGB; differs in float addition order from original interleaved trainer',
        'raw_differences': 'within-state first repeat, RGB-pre first repeat, and true-joint first repeat for assembled all_shared alpha1'}
    base.write_json(out / 'protocol.json', protocol)
    Framework.setup(config_path=config_path, require_custom_config=True)
    cfg = Framework.config
    assert cfg.GLOBAL.RANDOM_SEED == 1 and cfg.TRAINING.GUIDANCE_MODE == 'none'
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    all_views = dataset.data['train']
    selected = [j for b in batches for j in b] + observers
    views = {i: all_views[i] for i in selected}
    dataset.data['train'] = [views[i] for i in selected]
    dataset.data['test'], dataset.data['val'] = [], []
    Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
    from Methods.FasterGS4D.Recovery import prepare_restored_trainer, restore_rng
    from Methods.FasterGS4D.FasterGS4DCudaBackend import FusedAdam
    bundle = torch.load(snapshot, weights_only=False)
    assert bundle['version'] == 1 and bundle['next_iteration'] == iteration
    assert bundle['config_sha256'] == hashes['config'] and bundle['manifest_sha256'] == hashes['manifest']
    trainer = prepare_restored_trainer(bundle)
    assert trainer.model.model_name == args.name and trainer.model.num_iterations_trained == iteration
    assert trainer.NUM_ITERATIONS == 30000 and trainer.BATCH_SIZE == 4 and trainer.GUIDANCE_MODE == 'none'
    assert trainer.THERMAL_WEIGHT == .1 and not trainer.THERMAL_PROJECT and not trainer.THERMAL_DYNAMIC
    assert trainer.LOSS.LAMBDA_L1 == .8 and trainer.LOSS.LAMBDA_DSSIM == .2
    assert not trainer.RUN_VALIDATION and not trainer.USE_RANDOM_BACKGROUND_COLOR and not trainer.DATA.PRECOMPUTE_RAYS
    assert trainer.DATA.FIELDS == ['rgb'] and trainer.research_launch['config_sha256'] == hashes['config']
    assert all(base.sha256(ROOT / name) == value for name, value in trainer.research_launch['source_hashes'].items())
    trainer._prepare_dataset(0, dataset)
    restore_rng(bundle)
    saved_rng = base.cpu_clone(base.get_rng())
    rng_hash = base.tree_hash(saved_rng)
    assert rng_hash == calibration['rng_sha256_before']
    frozen = base.FrozenOptimizer(trainer.model.gaussians.optimizer)
    assert isinstance(frozen.optimizer, FusedAdam)
    assert set(frozen.parameters.values()) == set(trainer.model.parameters()) and not list(trainer.model.named_buffers())
    assert all(isinstance(value['state']['step'], int) and value['gradient'] is None for value in frozen.saved.values())
    assert frozen.signature == calibration['parameter_optimizer_sha256_before']
    assert all(torch.isfinite(value['parameter']).all().item() and
        all(torch.isfinite(v).all().item() for v in value['state'].values() if torch.is_tensor(v)) for value in frozen.saved.values())
    assert trainer.model.gaussians.thermal_dc.shape[1:] == (1, 3)

    def other_state():
        return {'sampler': vars(trainer.train_sampler.id_sampler), 'density': trainer.model.gaussians.densification_info,
                'thermal': trainer.thermal_targets, 'count': trainer.model.num_iterations_trained,
                'sh_degree': trainer.model.gaussians.active_sh_degree, 'sh_bases': trainer.model.gaussians.active_sh_bases,
                'model_modes': {name: module.training for name, module in trainer.model.named_modules()},
                'loss_counters': [(item._running_sum, item._num_iters) for item in trainer.loss.loss_metrics + trainer.loss.quality_metrics]}

    other_hash = base.tree_hash(other_state())
    image_hashes, targets = {}, {}
    region_masks, gradient_error = base.fixed_region_functions()
    for index in selected:
        assert views[index].frame_idx == index and views[index].alpha is None
        frame = manifest['train'][index]
        for kind in ('rgb', 'thermal'):
            path = Path(frame[kind])
            if not path.is_absolute():
                path = Path(cfg.DATASET.PATH) / kind / path
            image_hashes[str(path.resolve())] = base.sha256(path)
            with Image.open(path) as opened:
                assert opened.size == (320, 240)
                pixels = torch.from_numpy(np.array(opened.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1)
            if kind == 'rgb':
                gt = views[index].rgb.detach().cpu()
                assert torch.equal(gt, pixels.float().div(255.))
            else:
                assert torch.equal(pixels, trainer.thermal_targets[index].cpu())
                thermal = pixels.permute(1, 2, 0).numpy().astype(np.float32) / 255.
        if index in observers:
            gt_array = gt.permute(1, 2, 0).numpy()
            targets[index] = {'gt': gt_array, 'mask': region_masks(gt_array, thermal)['dark_thermal_structure']}
    assert all(image_hashes[path] == value for path, value in calibration_bindings[iteration]['image_sha256'].items())
    base.write_json(out / 'input_image_sha256.json', image_hashes)
    native_binaries = {str(Path(module.__file__).resolve()): base.sha256(module.__file__)
        for name, module in sys.modules.copy().items() if getattr(module, '__file__', None)
        and Path(module.__file__).suffix.lower() in ('.pyd', '.so', '.dll') and ('FasterGS4D' in name or 'ssim' in name.lower())}
    assert native_binaries == calibration_bindings[iteration]['native_binary_sha256']
    view_settings = {str(i): {'w2c': views[i].w2c, 'position': views[i].position,
        'timestamp': views[i].timestamp, 'background': views[i].camera.background_color,
        'width': views[i].camera.width, 'height': views[i].camera.height,
        'focal_x': views[i].camera.focal_x, 'focal_y': views[i].camera.focal_y,
        'center_x': views[i].camera.center_x, 'center_y': views[i].camera.center_y,
        'near': views[i].camera.near_plane, 'far': views[i].camera.far_plane} for i in observers}
    settings_hash = base.tree_hash(view_settings)

    @torch.no_grad()
    def measure(label, expected_positions, rgb_anchor=None, joint_anchor=None):
        state = {'label': label, 'records': []}
        first = {}
        for repetition in range(N_REPEATS):
            assert exact_tensors(frozen.parameters, expected_positions), f'Parameter mismatch before {label}'
            base.put_rng(saved_rng)
            frames = {}
            for index in observers:
                view = views[index]
                prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                assert torch.isfinite(prediction).all().item()
                image = prediction.detach().cpu()
                if repetition == 0:
                    first[index] = image.clone()
                frame = {'native_rgb_loss': base.native_loss(prediction, view.rgb).item(),
                    **gradient_error(image.permute(1, 2, 0).numpy(), targets[index]['gt'], targets[index]['mask']),
                    'difference_from_first': repeat.image_difference(image, first[index])}
                assert frame['gradient_samples'] > 0 and all(math.isfinite(frame[k]) for k in FRAME_METRICS)
                if rgb_anchor is not None:
                    frame['difference_from_rgb_pre_first'] = repeat.image_difference(image, rgb_anchor[index])
                if joint_anchor is not None:
                    frame['difference_from_true_joint_first'] = repeat.image_difference(image, joint_anchor[index])
                frames[str(index)] = frame
            aggregated = repeat.aggregate(frames)
            for key in ('difference_from_rgb_pre_first', 'difference_from_true_joint_first'):
                if key in next(iter(frames.values())):
                    alternate = {index: {**frame, 'difference_from_first': frame[key]} for index, frame in frames.items()}
                    aggregated[key] = repeat.aggregate(alternate)['difference_from_first']
            assert base.tree_hash(base.get_rng()) == rng_hash
            assert exact_tensors(frozen.parameters, expected_positions), f'Rendering changed parameters: {label}'
            state['records'].append({'repeat': repetition, 'frames': frames, 'aggregate': aggregated, 'rng_exact': True})
        state['summary'] = summarize_state(state, observers)
        return state, first

    def grads():
        assert all(p.grad is None or torch.isfinite(p.grad).all().item() for p in frozen.parameters.values())
        return {name: None if p.grad is None else p.grad.detach().clone() for name, p in frozen.parameters.items()}

    result = {'complete': False, 'snapshot_iteration': iteration, 'batches': [],
        'frozen_parameter_optimizer_sha256': frozen.signature, 'frozen_rng_sha256': rng_hash,
        'view_settings_sha256': settings_hash, 'native_binary_sha256': native_binaries,
        'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()},
        'optimizer': {name: {'group': value['group'], 'step': value['state']['step'], 'shape': list(value['parameter'].shape)}
                      for name, value in frozen.saved.items()},
        'interpretation': 'Descriptive conditional response; all old strict failures stand; no algorithm decision or significance claim'}
    started, error = time.monotonic(), None
    try:
        frozen.restore(verify=True)
        theta0 = frozen.positions()
        result['theta0'], _ = measure('theta0', theta0)
        del theta0
        assert base.tree_hash(frozen.capture()) == frozen.signature
        for number, indices in enumerate(batches):
            print(f'Repeated native response batch {number + 1}/8: {indices}', flush=True)
            frozen.restore(verify=True)
            base.put_rng(saved_rng)
            frozen.optimizer.zero_grad(set_to_none=True)
            rgb_loss = 0.
            for index in indices:
                view = views[index]
                prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                loss = base.native_loss(prediction, view.rgb) / 4
                rgb_loss += loss.detach().item()
                loss.backward()
            gr = grads()
            frozen.optimizer.zero_grad(set_to_none=True)
            base.put_rng(saved_rng)
            view = views[indices[0]]
            thermal, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color, thermal=True)
            ir_loss = .1 * (thermal - trainer.thermal_targets[view.frame_idx].to(thermal).div(255.)).abs().mean()
            ir_loss.backward()
            gi = grads()
            assert gr['thermal_dc'] is None and gi['sh_coefficients_0'] is None and gi['sh_coefficients_rest'] is None
            gj = {name: gi[name] if gr[name] is None else gr[name] if gi[name] is None else gr[name] + gi[name]
                  for name in frozen.names}
            base.put_rng(saved_rng)
            theta_rgb, rgb_steps = frozen.step(gr)
            rgb_opt_hash = optimizer_hash(frozen)
            rgb_pre, rgb_anchor = measure('rgb_pre', theta_rgb)
            assert optimizer_hash(frozen) == rgb_opt_hash
            base.put_rng(saved_rng)
            theta_joint, joint_steps = frozen.step(gj)
            joint_opt_hash = optimizer_hash(frozen)
            joint_rgb_inputs = {name: tensor.detach().clone() for name, tensor in rgb_inputs(trainer.model.gaussians).items()}
            true_joint, joint_anchor = measure('true_joint', theta_joint, rgb_anchor=rgb_anchor)
            for name in ('sh_coefficients_0', 'sh_coefficients_rest'):
                assert torch.equal(theta_rgb[name], theta_joint[name])
            frozen.apply_positions(theta_rgb)
            assert exact_tensors(frozen.parameters, theta_rgb)
            alpha0, _ = measure('alpha0', theta_rgb, rgb_anchor=rgb_anchor)
            row = {'batch': number, 'rgb_indices': indices, 'thermal_index': indices[0],
                'rgb_loss_at_theta0': rgb_loss, 'weighted_ir_loss_at_theta0': ir_loss.item(),
                'rgb_optimizer_steps': rgb_steps, 'joint_optimizer_steps': joint_steps,
                'gradient_statistics': gradient_statistics(frozen, gr, gi, theta_rgb, theta_joint),
                'rgb_pre': rgb_pre, 'true_joint': true_joint, 'alpha0': alpha0,
                'alpha0_parameters_bitwise_equal_to_theta_rgb': True, 'interventions': {}}
            for group in (*base.SHARED, 'all_shared'):
                row['interventions'][group] = {}
                affected = base.SHARED if group == 'all_shared' else (group,)
                for alpha in base.ALPHAS:
                    positions = dict(theta_rgb)
                    for name in affected:
                        positions[name] = theta_joint[name] if alpha == 1 else theta_rgb[name] + alpha * (theta_joint[name] - theta_rgb[name])
                    frozen.apply_positions(positions)
                    assembled_joint = group == 'all_shared' and alpha == 1
                    if assembled_joint:
                        assert exact_tensors(rgb_inputs(trainer.model.gaussians), joint_rgb_inputs), 'Actual RGB raster inputs differ from joint'
                        assert base.tree_hash(view_settings) == settings_hash
                        row['all_shared_alpha1_actual_rgb_inputs_bitwise_equal_to_joint'] = True
                    state, _ = measure(f'{group}_alpha{alpha}', positions, rgb_anchor=rgb_anchor,
                                       joint_anchor=joint_anchor if assembled_joint else None)
                    row['interventions'][group][str(alpha)] = state
            frozen.apply_positions(theta_rgb)
            row['rgb_post'], _ = measure('rgb_post', theta_rgb, rgb_anchor=rgb_anchor)
            assert optimizer_hash(frozen) == joint_opt_hash, 'Rendering changed joint optimizer state or gradients'
            references = [row['rgb_pre'], row['alpha0'], row['rgb_post']]
            row['true_joint_vs_rgb_reference'] = compare_state(true_joint, references, calibration, observers)
            row['alpha0_vs_overlapping_rgb_reference'] = compare_state(alpha0, references, calibration, observers)
            row['alpha0_reference_overlap_note'] = 'Control is one of the three reference blocks; not an independent replicate comparison'
            row['reference_block_summaries'] = [item['summary'] for item in references]
            for group in (*base.SHARED, 'all_shared'):
                for alpha in base.ALPHAS:
                    state = row['interventions'][group][str(alpha)]
                    state['comparison_to_rgb_reference'] = compare_state(state, references, calibration, observers,
                        joint=true_joint if group == 'all_shared' and alpha == 1 else None)
            # Same-state controls are reported without pretending their overlaps with the reference are independent.
            row['alpha0_vs_pre_same_state_comparison'] = {
                'aggregate': {metric: {'alpha0_mean_minus_pre_mean': stats(series(alpha0, metric))['mean'] - stats(series(rgb_pre, metric))['mean'],
                                       'combined_8_range': stats(series(alpha0, metric) + series(rgb_pre, metric))['range']}
                              for metric in AGGREGATE_METRICS}}
            frozen.restore(verify=True)
            base.put_rng(saved_rng)
            assert base.tree_hash(other_state()) == other_hash
            assert base.tree_hash(base.get_rng()) == rng_hash
            row['restoration_exact'] = True
            result['batches'].append(row)
            base.write_json(out / 'partial_result.json', result)
            del gr, gi, gj, theta_rgb, theta_joint, joint_rgb_inputs, positions
        assert len(result['batches']) == 8
        result['complete'] = True
    except BaseException as caught:
        error = caught
        result['error'] = {'type': type(caught).__name__, 'message': str(caught), 'traceback': traceback.format_exc()}
    finally:
        try:
            frozen.restore(verify=True)
            base.put_rng(saved_rng)
            assert base.tree_hash(other_state()) == other_hash and base.tree_hash(base.get_rng()) == rng_hash
            assert all(base.sha256(path) == hashes[name] for name, path in files.items())
            assert all(base.sha256(ROOT / name) == value for name, value in sources.items())
            assert all(base.sha256(path) == value for path, value in image_hashes.items())
            assert all(base.sha256(path) == value for path, value in native_binaries.items())
            for binding in calibration_bindings.values():
                assert all(base.sha256(path) == value for path, value in binding['files'].items())
                assert base.sha256(binding['snapshot']) == binding['snapshot_sha256']
                assert all(base.sha256(path) == value for path, value in binding['image_sha256'].items())
            result['final_checks'] = {'parameters_optimizer_gradients_restored_exactly': True,
                'rng_and_other_trainer_state_exact': True, 'inputs_and_calibrations_unchanged': True,
                'original_strict_script_and_04b_unchanged': True, 'model_saved': False}
        except BaseException as check_error:
            result['complete'] = False
            result['final_check_error'] = {'type': type(check_error).__name__, 'message': str(check_error), 'traceback': traceback.format_exc()}
            if error is None:
                error = check_error
        result['seconds'] = time.monotonic() - started
        base.write_json(out / 'result.json', result)
        Framework.teardown()
    if error is not None:
        raise error
    print(json.dumps({'complete': True, 'snapshot_iteration': iteration, 'batches': 8,
                      'seconds': result['seconds'], 'output': str(out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='val_ir_s1')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--out', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--cpu-check', action='store_true')
    modes.add_argument('--self-test', action='store_true', help='Native helper GPU test; run only when GPU is idle')
    args = parser.parse_args()
    os.chdir(ROOT)
    base.runtime()
    if args.cpu_check:
        print(json.dumps(cpu_check(), indent=2))
    elif args.self_test:
        import Framework
        Framework.setup(config_path=ROOT / 'configs' / f'{args.name}.yaml', require_custom_config=True)
        result = base.test_restoration(native=True)
        result['repeated_script_sha256'] = base.sha256(Path(__file__))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / 'self_test.json'
            if path.exists():
                raise FileExistsError(path)
            base.write_json(path, result)
        print(json.dumps(result, indent=2))
        Framework.teardown()
    else:
        if args.snapshot is None or args.out is None:
            parser.error('--snapshot and --out are required')
        run(args)


if __name__ == '__main__':
    main()
