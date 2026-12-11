"""Real short FasterGS training and fresh-process recovery equivalence checks.

Generated configs, logs and checkpoints live only below output/recovery_check_*.
No official test images or final reconstruction metrics are read.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def state_signature(trainer):
    """Exact data hashes before/after serialization; independent of pickle IDs."""
    import torch
    def digest(tensor):
        value = tensor.detach().contiguous().cpu()
        return {'shape': list(value.shape), 'dtype': str(value.dtype),
                'sha256': hashlib.sha256(value.numpy().tobytes()).hexdigest()}
    gaussians = trainer.model.gaussians
    optimizer = {}
    for group in gaussians.optimizer.param_groups:
        state = gaussians.optimizer.state[group['params'][0]]
        optimizer[group['name']] = {key: digest(value) if torch.is_tensor(value) else value
                                    for key, value in state.items()}
    return {'completed': trainer.model.num_iterations_trained,
            'model': {key: digest(value) for key, value in trainer.model.state_dict().items()},
            'optimizer': optimizer, 'densification': digest(gaussians.densification_info),
            'thermal': digest(trainer.thermal_targets),
            'guidance': {str(key): digest(value) for key, value in trainer.structure_guidance.maps.items()},
            'assignment': trainer.structure_guidance.assignment,
            'active_sh_degree': gaussians.active_sh_degree,
            'sampler_cursor': trainer.train_sampler.id_sampler.current_id,
            'sampler_indices': digest(trainer.train_sampler.id_sampler.indices)}


def runtime():
    dll = Path(sys.prefix) / 'Library/bin'
    handle = os.add_dll_directory(str(dll))
    os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    return handle, torch


def worker(args):
    handle, torch = runtime()
    import numpy as np
    import random
    import Framework
    from Implementations import Datasets, Methods
    from Optim.Samplers.DatasetSamplers import DatasetSampler
    Framework.setup(config_path=args.config, require_custom_config=True)
    cfg = Framework.config
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
    from Methods.FasterGS4D import Recovery
    target = args.target
    target.mkdir(parents=True, exist_ok=True)
    trace = []
    original_get = DatasetSampler.get

    def traced_get(self, *a, **kw):
        value = original_get(self, *a, **kw)
        trace.append(int(value['view'].frame_idx))
        return value

    DatasetSampler.get = traced_get
    original_save = Recovery.save_recovery
    terminal_bundle = target / 'terminal.resume'
    terminal_evidence = {}

    def capture(trainer):
        completed = trainer.model.num_iterations_trained
        interval = trainer.RECOVERY_INTERVAL
        if interval > 0 and (completed % interval == 0 or completed == trainer.NUM_ITERATIONS):
            signature = state_signature(trainer)
            (target / f'signature_{completed:08d}.json').write_text(json.dumps(signature, indent=2))
        if trainer.model.num_iterations_trained == trainer.NUM_ITERATIONS:
            bundle = Recovery.snapshot(trainer)
            Recovery.atomic_torch_save(bundle, terminal_bundle)
            gaussians = trainer.model.gaussians
            terminal_evidence['optimizer_steps_are_int'] = all(
                isinstance(state['step'], int) for state in gaussians.optimizer.state.values())
            attributes = dict(spatial_means='_spatial_means', temporal_means='_temporal_means',
                sh_coefficients_0='_sh_coefficients_0', sh_coefficients_rest='_sh_coefficients_rest',
                opacities='_opacities', spatial_scales='_spatial_scales', temporal_scales='_temporal_scales',
                left_isoclinic_rotations='_left_isoclinic_rotations',
                right_isoclinic_rotations='_right_isoclinic_rotations', thermal_dc='thermal_dc')
            terminal_evidence['optimizer_aliases_model_parameters'] = all(
                group['params'][0] is getattr(gaussians, attributes[group['name']])
                for group in gaussians.optimizer.param_groups)
            terminal_evidence['next_rng_probe'] = {
                'python': [random.random() for _ in range(4)],
                'numpy': np.random.randint(0, 1000000, size=8).tolist(),
                'torch_cpu': torch.randperm(32, device='cpu').tolist(),
                'torch_cuda': torch.randperm(32, device='cuda').cpu().tolist()}
            Recovery.restore_rng(bundle)
            terminal_evidence['completed'] = trainer.model.num_iterations_trained
            terminal_evidence['gaussians'] = len(gaussians.spatial_means)
            terminal_evidence['sampler_cursor'] = trainer.train_sampler.id_sampler.current_id
            terminal_evidence['sampler_indices'] = trainer.train_sampler.id_sampler.indices.cpu().tolist()
            terminal_evidence['parameters_finite'] = all(torch.isfinite(value).all().item()
                                                        for value in trainer.model.state_dict().values())
            terminal_evidence['optimizer_finite'] = all(torch.isfinite(value).all().item()
                for state in gaussians.optimizer.state.values() for value in state.values() if torch.is_tensor(value))
        original_save(trainer)

    Recovery.save_recovery = capture
    if args.resume:
        bundle = torch.load(args.resume, weights_only=False)
        assert bundle['config_sha256'] == hashlib.sha256(args.config.read_bytes()).hexdigest()
        assert bundle['manifest_sha256'] == hashlib.sha256((dataset.dataset_path / 'alignment.json').read_bytes()).hexdigest()
        trainer = Recovery.prepare_restored_trainer(bundle)
        signature_file = args.resume.parent.parent / f'signature_{bundle["next_iteration"]:08d}.json'
        terminal_evidence['serialization_restore_exact'] = (
            state_signature(trainer) == json.loads(signature_file.read_text()))
        assert terminal_evidence['serialization_restore_exact'], 'Serialized tensor/optimizer/sampler data changed'
        trainer._prepare_dataset(0, dataset)
        start = bundle['next_iteration']
        trainer.output_directory = target
        trainer.checkpoint_directory = target / 'checkpoints'
        trainer.model.output_directory = target
        trainer.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        Recovery.restore_rng(bundle)
    else:
        trainer = Methods.get_training_instance(cfg.GLOBAL.METHOD_TYPE)
        trainer.output_directory = target
        trainer.checkpoint_directory = target / 'checkpoints'
        trainer.model.output_directory = target
        trainer.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        start = 0
    trainer.run(dataset)
    terminal_evidence.update(start_iteration=start, trace=trace, terminal_bundle=str(terminal_bundle))
    (target / 'evidence.json').write_text(json.dumps(terminal_evidence, indent=2))
    Framework.teardown()


def compare(args):
    handle, torch = runtime()
    import Framework
    from Implementations import Methods
    Framework.setup(config_path=args.config, require_custom_config=True)
    Methods.import_method(Framework.config.GLOBAL.METHOD_TYPE)
    bundles = {name: torch.load(args.target / name / 'terminal.resume', map_location='cpu', weights_only=False)
               for name in ('no_mid_save', 'continuous', 'resumed')}
    evidence = {name: json.loads((args.target / name / 'evidence.json').read_text()) for name in bundles}
    base = bundles['continuous']['trainer']
    results = {}
    for name in ('no_mid_save', 'resumed'):
        other = bundles[name]['trainer']
        records = {}
        for key, tensor in base.model.state_dict().items():
            candidate = other.model.state_dict()[key]
            records[key] = {'shape_equal': tensor.shape == candidate.shape,
                            'bitwise_equal': torch.equal(tensor, candidate),
                            'max_abs': float((tensor - candidate).abs().max()) if tensor.shape == candidate.shape else None}
        optimizer_equal = True
        optimizer_max_abs = 0.0
        optimizer_shapes_equal = True
        for group, other_group in zip(base.model.gaussians.optimizer.param_groups, other.model.gaussians.optimizer.param_groups, strict=True):
            a = base.model.gaussians.optimizer.state[group['params'][0]]
            b = other.model.gaussians.optimizer.state[other_group['params'][0]]
            for key in a:
                if torch.is_tensor(a[key]):
                    optimizer_equal &= torch.equal(a[key], b[key])
                    optimizer_shapes_equal &= a[key].shape == b[key].shape
                    if a[key].shape == b[key].shape:
                        optimizer_max_abs = max(optimizer_max_abs, float((a[key] - b[key]).abs().max()))
                else:
                    optimizer_equal &= a[key] == b[key]
        offset = evidence[name]['start_iteration'] * 4
        densification_equal = torch.equal(base.model.gaussians.densification_info, other.model.gaussians.densification_info)
        guidance_equal = (base.structure_guidance.assignment == other.structure_guidance.assignment
                          and all(torch.equal(value, other.structure_guidance.maps[key])
                                  for key, value in base.structure_guidance.maps.items()))
        results[name] = {'model': records, 'optimizer_bitwise_equal': bool(optimizer_equal),
                         'optimizer_max_abs': optimizer_max_abs if optimizer_shapes_equal else None,
                         'optimizer_shapes_equal': optimizer_shapes_equal,
                         'densification_info_equal': densification_equal,
                         'thermal_targets_equal': torch.equal(base.thermal_targets, other.thermal_targets),
                         'guidance_maps_and_assignment_equal': guidance_equal,
                         'active_sh_degree_equal': base.model.gaussians.active_sh_degree == other.model.gaussians.active_sh_degree,
                         'trace_equal': evidence[name]['trace'] == evidence['continuous']['trace'][offset:],
                         'next_rng_equal': evidence[name]['next_rng_probe'] == evidence['continuous']['next_rng_probe'],
                         'sampler_indices_equal': evidence[name]['sampler_indices'] == evidence['continuous']['sampler_indices'],
                         'sampler_cursor_equal': evidence[name]['sampler_cursor'] == evidence['continuous']['sampler_cursor']}
    passed = all(all(record['bitwise_equal'] for record in item['model'].values())
                 and item['optimizer_bitwise_equal'] and item['trace_equal'] and item['next_rng_equal']
                 and item['sampler_indices_equal'] and item['sampler_cursor_equal']
                 and item['densification_info_equal'] and item['thermal_targets_equal']
                 and item['guidance_maps_and_assignment_equal'] and item['active_sh_degree_equal']
                 for item in results.values())
    passed &= all(item['optimizer_steps_are_int'] and item['optimizer_aliases_model_parameters'] for item in evidence.values())
    invariants = all(item['trace_equal'] and item['next_rng_equal'] and item['sampler_indices_equal']
                     and item['sampler_cursor_equal'] and item['thermal_targets_equal']
                     and item['guidance_maps_and_assignment_equal'] and item['active_sh_degree_equal']
                     for item in results.values())
    invariants &= all(item['optimizer_steps_are_int'] and item['optimizer_aliases_model_parameters']
                      and item.get('parameters_finite', True) and item.get('optimizer_finite', True)
                      and item['completed'] == base.model.num_iterations_trained for item in evidence.values())
    exact_restore = evidence['resumed'].get('serialization_restore_exact')
    if exact_restore is not None:
        invariants &= exact_restore
    result = {'passed_bitwise': bool(passed), 'passed_recovery_invariants': bool(invariants),
              'serialization_restore_exact': exact_restore,
              'interpretation': 'Native raster is not bitwise deterministic; no-mid-save versus continuous is the concurrent repeat reference.',
              'steps': base.model.num_iterations_trained,
              'split': evidence['resumed']['start_iteration'], 'comparisons': results,
              'evidence': {name: {k: v for k, v in item.items() if k not in ('trace', 'sampler_indices')}
                           for name, item in evidence.items()}}
    (args.target / 'comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'passed_bitwise': result['passed_bitwise'], 'steps': result['steps'], 'split': result['split']}))
    Framework.teardown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--split', type=int, default=20)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.compare:
        compare(args)
        return
    import yaml
    root = ROOT / 'output' / ('recovery_check_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True)
    template = yaml.safe_load((ROOT / 'configs/smoke_thermal.yaml').read_text())
    template['GLOBAL']['RANDOM_SEED'] = 0
    template['TRAINING'].update(MODEL_NAME='recovery_check', NUM_ITERATIONS=args.steps, RECOVERY_INTERVAL=args.split)
    config = root / 'config.yaml'
    config.write_text(yaml.safe_dump(template, sort_keys=False))
    without = root / 'no_mid_save.yaml'
    template['TRAINING']['RECOVERY_INTERVAL'] = 0
    without.write_text(yaml.safe_dump(template, sort_keys=False))
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    commands = [('continuous', ['--worker', '--config', str(config), '--target', str(root / 'continuous')]),
                ('no_mid_save', ['--worker', '--config', str(without), '--target', str(root / 'no_mid_save')]),
                ('resumed', ['--worker', '--config', str(config), '--target', str(root / 'resumed'),
                             '--resume', str(root / f'continuous/checkpoints/recovery_{args.split:08d}.resume')]),
                ('compare', ['--compare', '--config', str(config), '--target', str(root)])]
    for name, arguments in commands:
        with (root / f'{name}.log').open('w', encoding='utf-8') as stream:
            result = subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), *arguments],
                                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        print(name, result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {root / (name + ".log")}')
    result = json.loads((root / 'comparison.json').read_text())
    result.update(artifact_directory=str(root),
                  recovery_source_sha256=hashlib.sha256((ROOT / 'src/Methods/FasterGS4D/Recovery.py').read_bytes()).hexdigest())
    report_path = ROOT / 'reports/recovery_check.json'
    previous = json.loads(report_path.read_text()) if report_path.exists() else {'tests': []}
    previous['tests'].append(result)
    previous['all_passed_bitwise'] = all(test['passed_bitwise'] for test in previous['tests'])
    previous['all_passed_recovery_invariants'] = all(test.get('passed_recovery_invariants', False) for test in previous['tests'])
    report_path.write_text(json.dumps(previous, indent=2))
    print(json.dumps({'report': str(report_path), 'passed_bitwise': result['passed_bitwise']}))


if __name__ == '__main__':
    main()
