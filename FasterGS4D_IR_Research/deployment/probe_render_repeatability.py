"""Sixteen zero-update renders of the eight frozen optimization observers.

No optimizer step, backward pass, IR intervention, model save or threshold change.
Use --cpu-check without a GPU; the actual probe requires an idle CUDA device.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import probe_optimizer_response as base

ROOT = base.ROOT
REPEATS = 16


def image_difference(image, reference):
    """CPU CHW float images; exact nonzero counts, without a noise threshold."""
    difference = (image - reference).abs()
    quantized = image.clamp(0, 1).mul(255).round()
    reference_quantized = reference.clamp(0, 1).mul(255).round()
    qdifference = (quantized - reference_quantized).abs()
    channels, height, width = difference.shape
    maximum = difference.max().item()
    location = None
    if maximum > 0:
        flat = int(difference.reshape(-1).argmax().item())
        c, remainder = divmod(flat, height * width)
        y, x = divmod(remainder, width)
        location = {'channel': c, 'y': y, 'x': x,
                    'reference_raw_value': reference[c, y, x].item(),
                    'current_raw_value': image[c, y, x].item()}
    return {'channel_samples': image.numel(), 'pixels': height * width,
            'raw_abs_sum': difference.double().sum().item(),
            'raw_max_abs': maximum, 'raw_mean_abs': difference.double().mean().item(),
            'raw_nonzero_channels': int(difference.ne(0).sum().item()),
            'raw_nonzero_pixels': int(difference.ne(0).any(0).sum().item()),
            'raw_max_location': location,
            'quantized_abs_sum_levels': qdifference.double().sum().item(),
            'quantized_max_abs_levels': int(qdifference.max().item()),
            'quantized_mean_abs_levels': qdifference.double().mean().item(),
            'quantized_nonzero_channels': int(qdifference.ne(0).sum().item()),
            'quantized_nonzero_pixels': int(qdifference.ne(0).any(0).sum().item()),
            'bitwise_equal_to_first': maximum == 0.}


def aggregate(frames):
    count = sum(row['gradient_samples'] for row in frames.values())
    error = sum(row['gradient_abs_error_sum'] for row in frames.values())
    rows = [row['difference_from_first'] for row in frames.values()]
    samples = sum(row['channel_samples'] for row in rows)
    result = {'native_rgb_loss_mean': sum(row['native_rgb_loss'] for row in frames.values()) / len(frames),
              'roi_gradient_MAE_pooled': error / count, 'roi_gradient_samples': count,
              'difference_from_first': {'channel_samples': samples, 'pixels': sum(row['pixels'] for row in rows)}}
    difference = result['difference_from_first']
    for field in ('raw_abs_sum', 'raw_nonzero_channels', 'raw_nonzero_pixels', 'quantized_abs_sum_levels',
                  'quantized_nonzero_channels', 'quantized_nonzero_pixels'):
        difference[field] = sum(row[field] for row in rows)
    difference.update(raw_max_abs=max(row['raw_max_abs'] for row in rows),
                      raw_mean_abs=difference['raw_abs_sum'] / samples,
                      quantized_max_abs_levels=max(row['quantized_max_abs_levels'] for row in rows),
                      quantized_mean_abs_levels=difference['quantized_abs_sum_levels'] / samples,
                      bitwise_equal_to_first=all(row['bitwise_equal_to_first'] for row in rows))
    return result


def metric_range(values):
    lo, hi = min(values), max(values)
    return {'min': lo, 'max': hi, 'range': hi - lo, 'max_pairwise_difference': hi - lo,
            'first_min_repeat': values.index(lo), 'first_max_repeat': values.index(hi)}


def summarize(records, envelopes):
    frame_ids = list(records[0]['frames'])
    result = {'per_frame': {}, 'aggregate_metric_ranges': {}, 'aggregate_reference_difference_ranges': {}}
    for index in frame_ids:
        values = [record['frames'][index] for record in records]
        envelope = envelopes[int(index)]
        span = envelope['maximum'] - envelope['minimum']
        quantized_span = envelope['qmaximum'] - envelope['qminimum']
        result['per_frame'][index] = {
            'native_rgb_loss': metric_range([value['native_rgb_loss'] for value in values]),
            'roi_gradient_MAE': metric_range([value['gradient_MAE'] for value in values]),
            'difference_from_first_ranges': {
                field: metric_range([value['difference_from_first'][field] for value in values])
                for field in ('raw_max_abs', 'raw_mean_abs', 'raw_nonzero_channels', 'raw_nonzero_pixels',
                              'quantized_max_abs_levels', 'quantized_mean_abs_levels',
                              'quantized_nonzero_channels', 'quantized_nonzero_pixels')},
            'all_repeat_pixel_envelope': {
                'raw_max_channel_range': span.max().item(),
                'raw_mean_channel_range': span.double().mean().item(),
                'raw_varying_channels': int(span.ne(0).sum().item()),
                'raw_varying_pixels': int(span.ne(0).any(0).sum().item()),
                'quantized_max_channel_range_levels': int(quantized_span.max().item()),
                'quantized_mean_channel_range_levels': quantized_span.double().mean().item(),
                'quantized_varying_channels': int(quantized_span.ne(0).sum().item()),
                'quantized_varying_pixels': int(quantized_span.ne(0).any(0).sum().item())}}
    for metric in ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled'):
        result['aggregate_metric_ranges'][metric] = metric_range([record['aggregate'][metric] for record in records])
    for metric in ('raw_max_abs', 'raw_mean_abs', 'raw_nonzero_channels', 'raw_nonzero_pixels',
                   'quantized_max_abs_levels', 'quantized_mean_abs_levels',
                   'quantized_nonzero_channels', 'quantized_nonzero_pixels'):
        result['aggregate_reference_difference_ranges'][metric] = metric_range(
            [record['aggregate']['difference_from_first'][metric] for record in records])
    result['envelope_note'] = ('Pixel envelopes span all repeats. Their maximum is the maximum possible channel difference '
                              'between two repeats; their mean is a mean of pixelwise ranges, not a single pairwise image MAE.')
    return result


def cpu_check():
    torch = base.torch
    zero = torch.zeros((3, 2, 2), device='cpu')
    moved = zero.clone()
    moved[0, 0, 0], moved[1, 1, 1] = 2e-5, 1 / 255
    diff = image_difference(moved, zero)
    assert diff['raw_nonzero_channels'] == diff['raw_nonzero_pixels'] == 2
    assert diff['quantized_nonzero_channels'] == diff['quantized_nonzero_pixels'] == 1
    assert diff['quantized_max_abs_levels'] == 1
    assert abs(diff['raw_mean_abs'] - (2e-5 + 1 / 255) / 12) < 1e-10
    assert image_difference(zero, zero)['bitwise_equal_to_first']
    assert metric_range([1., 3., 2.]) == {'min': 1., 'max': 3., 'range': 2.,
        'max_pairwise_difference': 2., 'first_min_repeat': 0, 'first_max_repeat': 1}
    frames = {'a': {'gradient_samples': 9, 'gradient_abs_error_sum': 9., 'native_rgb_loss': .1,
                    'difference_from_first': diff},
              'b': {'gradient_samples': 3, 'gradient_abs_error_sum': 6., 'native_rgb_loss': .3,
                    'difference_from_first': image_difference(zero, zero)}}
    aggregated = aggregate(frames)
    assert aggregated['roi_gradient_MAE_pooled'] == 1.25
    assert aggregated['native_rgb_loss_mean'] == .2
    rows = []
    for value, image in ((.1, zero), (.3, moved)):
        frame = {'native_rgb_loss': value, 'gradient_MAE': value,
                 'gradient_samples': 12, 'gradient_abs_error_sum': 12 * value,
                 'difference_from_first': image_difference(image, zero)}
        rows.append({'frames': {'0': frame}, 'aggregate': aggregate({'0': frame})})
    envelope = {0: {'minimum': zero, 'maximum': moved, 'qminimum': zero,
                    'qmaximum': moved.clamp(0, 1).mul(255).round()}}
    summary = summarize(rows, envelope)
    assert abs(summary['per_frame']['0']['native_rgb_loss']['range'] - .2) < 1e-15
    assert summary['per_frame']['0']['all_repeat_pixel_envelope']['raw_varying_channels'] == 2
    assert summary['per_frame']['0']['all_repeat_pixel_envelope']['quantized_max_channel_range_levels'] == 1
    source = Path(__file__).read_text(encoding='utf-8')
    calls = [ast.unparse(node.func) for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    forbidden = [call for call in calls if call.endswith('.step') or call.endswith('.backward')
                 or call in ('torch.save', 'base.torch.save', 'trainer.run', 'trainer.save', 'torch.autograd.grad')]
    assert not forbidden, forbidden
    assert not torch.cuda.is_initialized()
    return {'cpu_checks_passed': True, 'difference_counts_and_quantization': True,
            'metric_range_and_pixel_weighted_pooling': True, 'no_optimizer_step_backward_or_model_save_calls': True,
            'cuda_initialized': False, 'gpu_probe_executed': False,
            'observer_indices': base.select_frames()[1], 'fixed_repeats': REPEATS,
            'script_sha256': base.sha256(Path(__file__)), 'helper_sha256': base.sha256(Path(base.__file__))}


def run(args):
    torch, np = base.torch, base.np
    import Framework
    from Implementations import Datasets, Methods
    from PIL import Image

    assert args.name == 'val_ir_s1'
    snapshot = args.snapshot.resolve()
    assert snapshot.suffix == '.resume' and snapshot.is_relative_to(ROOT / 'output')
    out = args.out.resolve()
    assert out.is_relative_to(ROOT / 'reports')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing evidence: {out}')
    config = ROOT / 'configs' / f'{args.name}.yaml'
    named_inputs = {'snapshot': snapshot, 'config': config, 'script': Path(__file__),
                    'helper': Path(base.__file__), 'evaluator': ROOT / 'deployment/evaluate.py',
                    'repeat_protocol': ROOT / 'reports/PROTOCOL_04B_RENDER_REPEATABILITY.md',
                    'original_response_protocol': ROOT / 'reports/PROTOCOL_04_DIAGNOSTIC.md'}
    hashes = {name: base.sha256(path) for name, path in named_inputs.items()}
    tracked = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    source_hashes = {name: base.sha256(ROOT / name) for name in tracked}
    Framework.setup(config_path=config, require_custom_config=True)
    cfg = Framework.config
    manifest_path = Path(cfg.DATASET.PATH) / 'alignment.json'
    named_inputs['manifest'] = manifest_path
    hashes['manifest'] = base.sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['train']) == 644 and (manifest['width'], manifest['height']) == (320, 240)
    observers = base.select_frames()[1]
    protocol = {'name': args.name, 'snapshot': str(snapshot), 'input_sha256': hashes,
        'source_sha256': source_hashes, 'observer_indices': observers, 'repeats': REPEATS,
        'frames': {str(index): manifest['train'][index] for index in observers},
        'render_order': '16 complete repetitions; same ordered eight observers in every repetition; repeat 0 is reference',
        'raw_metrics': 'unclamped native RGB .8 L1 + .2 fused DSSIM; fixed dark_thermal_structure float forward-gradient MAE',
        'aggregation': 'mean of 8 native losses; pooled ROI absolute gradient error / pooled valid RGB gradient sample count',
        'quantization': 'clamp raw RGB to [0,1], multiply by 255, torch.round; auxiliary comparison, not official saved-PNG metrics',
        'state': 'same frozen parameters and saved RNG before every repetition; no optimizer/backward/density updates',
        'thresholds': 'Descriptive ranges only; no tolerance was relaxed and no optimizer effect is evaluated',
        'images_read': 'only these 8 optimization RGB and 8 paired IR PNGs; no 92 validation or official test images',
        'scope': '15000/30000 recovery before final cleanup; repeats are not independent training seeds or a probability bound'}
    base.write_json(out / 'protocol.json', protocol)
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    views = {index: dataset.data['train'][index] for index in observers}
    # Retain original frame_idx values, but preload only the eight selected RGBs.
    dataset.data['train'] = [views[index] for index in observers]
    dataset.data['test'], dataset.data['val'] = [], []
    Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
    from Methods.FasterGS4D.Recovery import prepare_restored_trainer, restore_rng
    bundle = torch.load(snapshot, weights_only=False)
    assert bundle['version'] == 1 and bundle['next_iteration'] in (15000, 30000)
    assert bundle['config_sha256'] == hashes['config'] and bundle['manifest_sha256'] == hashes['manifest']
    trainer = prepare_restored_trainer(bundle)
    assert trainer.model.model_name == args.name and trainer.model.num_iterations_trained == bundle['next_iteration']
    assert trainer.GUIDANCE_MODE == 'none' and trainer.THERMAL_WEIGHT == .1 and trainer.NUM_ITERATIONS == 30000
    assert not trainer.RUN_VALIDATION and not trainer.DATA.PRECOMPUTE_RAYS and trainer.DATA.FIELDS == ['rgb']
    assert not trainer.USE_RANDOM_BACKGROUND_COLOR
    assert trainer.research_launch['config_sha256'] == hashes['config']
    assert all(base.sha256(ROOT / name) == value for name, value in trainer.research_launch['source_hashes'].items())
    trainer._prepare_dataset(0, dataset)
    restore_rng(bundle)
    saved_rng = base.cpu_clone(base.get_rng())
    rng_hash = base.tree_hash(saved_rng)
    frozen = base.FrozenOptimizer(trainer.model.gaussians.optimizer)
    assert set(frozen.parameters.values()) == set(trainer.model.parameters())
    assert not list(trainer.model.named_buffers())
    assert all(value['gradient'] is None for value in frozen.saved.values())
    assert all(isinstance(value['state']['step'], int) for value in frozen.saved.values())
    assert all(torch.isfinite(value['parameter']).all().item() and
               all(torch.isfinite(item).all().item() for item in value['state'].values() if torch.is_tensor(item))
               for value in frozen.saved.values()), 'Nonfinite input model/optimizer state'

    def other_state():
        return {'sampler': vars(trainer.train_sampler.id_sampler),
                'density': trainer.model.gaussians.densification_info,
                'thermal': trainer.thermal_targets, 'count': trainer.model.num_iterations_trained,
                'sh_degree': trainer.model.gaussians.active_sh_degree,
                'sh_bases': trainer.model.gaussians.active_sh_bases,
                'model_modes': {name: module.training for name, module in trainer.model.named_modules()},
                'loss_counters': [(item._running_sum, item._num_iters) for item in trainer.loss.loss_metrics + trainer.loss.quality_metrics]}

    other_hash = base.tree_hash(other_state())
    image_hashes, references = {}, {}
    region_masks, gradient_error = base.fixed_region_functions()
    for index in observers:
        frame = manifest['train'][index]
        assert views[index].frame_idx == index and views[index].alpha is None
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
        gt_array = gt.permute(1, 2, 0).numpy()
        references[index] = {'gt': gt_array, 'mask': region_masks(gt_array, thermal)['dark_thermal_structure']}
    assert len(image_hashes) == 16
    base.write_json(out / 'input_image_sha256.json', image_hashes)
    result = {'complete': False, 'snapshot_iteration': bundle['next_iteration'],
              'parameter_optimizer_sha256_before': frozen.signature, 'rng_sha256_before': rng_hash,
              'other_trainer_state_sha256_before': other_hash,
              'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()},
              'records': []}
    native_binaries = {str(Path(module.__file__).resolve()): base.sha256(module.__file__)
                       for name, module in sys.modules.copy().items()
                       if getattr(module, '__file__', None)
                       and Path(module.__file__).suffix.lower() in ('.pyd', '.so', '.dll')
                       and ('FasterGS4D' in name or 'ssim' in name.lower())}
    result['native_binary_sha256'] = native_binaries
    first_images, envelopes = {}, {}
    started, error = time.monotonic(), None
    try:
        with torch.no_grad():
            for repetition in range(REPEATS):
                base.put_rng(saved_rng)
                frames = {}
                for index in observers:
                    view = views[index]
                    prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                    assert torch.isfinite(prediction).all().item()
                    loss = base.native_loss(prediction, view.rgb).item()
                    image = prediction.detach().cpu()
                    quantized = image.clamp(0, 1).mul(255).round()
                    if repetition == 0:
                        first_images[index] = image.clone()
                        envelopes[index] = {'minimum': image.clone(), 'maximum': image.clone(),
                                            'qminimum': quantized.clone(), 'qmaximum': quantized.clone()}
                    else:
                        envelope = envelopes[index]
                        for key, values, operation in [('minimum', image, torch.minimum), ('maximum', image, torch.maximum),
                                                       ('qminimum', quantized, torch.minimum), ('qmaximum', quantized, torch.maximum)]:
                            envelope[key] = operation(envelope[key], values)
                    gradient = gradient_error(image.permute(1, 2, 0).numpy(), references[index]['gt'], references[index]['mask'])
                    assert gradient['gradient_samples'] > 0
                    frames[str(index)] = {'native_rgb_loss': loss, **gradient,
                        'difference_from_first': image_difference(image, first_images[index])}
                rng_unchanged = base.tree_hash(base.get_rng()) == rng_hash
                assert rng_unchanged, 'Rendering consumed RNG unexpectedly'
                result['records'].append({'repeat': repetition, 'frames': frames, 'aggregate': aggregate(frames),
                                          'rng_unchanged': rng_unchanged})
                base.write_json(out / 'partial_result.json', result)
                print(f'Render repeat {repetition + 1}/{REPEATS}; {time.monotonic() - started:.1f}s', flush=True)
        result['summary'] = summarize(result['records'], envelopes)
        result['complete'] = True
    except BaseException as caught:
        error = caught
        result['error'] = {'type': type(caught).__name__, 'message': str(caught), 'traceback': traceback.format_exc()}
    finally:
        try:
            # Verify BEFORE any repair: identical state must not be hidden by restore().
            after = base.tree_hash(frozen.capture())
            result['parameter_optimizer_sha256_after'] = after
            assert after == frozen.signature, 'Rendering changed parameters/Adam/gradients'
            assert base.tree_hash(other_state()) == other_hash, 'Rendering changed other trainer state'
            assert base.tree_hash(base.get_rng()) == rng_hash, 'RNG changed during zero-update rendering'
            assert all(base.sha256(path) == hashes[name] for name, path in named_inputs.items())
            assert all(base.sha256(ROOT / name) == value for name, value in source_hashes.items())
            assert all(base.sha256(path) == value for path, value in image_hashes.items())
            assert all(base.sha256(path) == value for path, value in native_binaries.items())
            result['final_checks'] = {'parameters_optimizer_gradients_unchanged_before_any_repair': True,
                'other_trainer_state_unchanged': True, 'rng_unchanged': True, 'input_files_unchanged': True,
                'optimizer_steps_executed': 0, 'backward_passes_executed': 0, 'model_saved': False}
        except BaseException as check_error:
            result['complete'] = False
            result['final_check_error'] = {'type': type(check_error).__name__, 'message': str(check_error),
                                           'traceback': traceback.format_exc()}
            # Failure remains failure even if this in-memory emergency repair succeeds.
            try:
                frozen.restore(verify=True)
                base.put_rng(saved_rng)
                result['emergency_in_memory_restore'] = 'succeeded; original failure retained'
            except BaseException as repair_error:
                result['emergency_in_memory_restore'] = {'type': type(repair_error).__name__,
                                                        'message': str(repair_error)}
            if error is None:
                error = check_error
        result['seconds'] = time.monotonic() - started
        base.write_json(out / 'result.json', result)
        Framework.teardown()
    if error is not None:
        raise error
    print(json.dumps({'complete': True, 'repeats': len(result['records']),
                      'snapshot_iteration': result['snapshot_iteration'], 'output': str(out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='val_ir_s1')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cpu-check', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    base.runtime()
    if args.cpu_check:
        print(json.dumps(cpu_check(), indent=2))
    else:
        if args.snapshot is None or args.out is None:
            parser.error('--snapshot and --out are required')
        run(args)


if __name__ == '__main__':
    main()
