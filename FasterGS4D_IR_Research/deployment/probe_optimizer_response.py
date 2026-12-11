"""Train-only, saved-LR native Adam conditional response; never save a model.

Run --cpu-check without CUDA. Run --self-test on an idle GPU before a full probe.
The full probe uses a trusted local .resume file and restores its in-memory state.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SHARED = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
          'left_isoclinic_rotations', 'right_isoclinic_rotations', 'opacities')
SEED = 20261114
ALPHAS = (0.5, 1.0)
_DLL_HANDLES = []


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def runtime():
    global torch, np
    dll = Path(sys.prefix) / 'Library/bin'
    if os.name == 'nt' and dll.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
        os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    import numpy as np
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)


def select_frames():
    selected = random.Random(SEED).sample(range(644), 40)
    batches = [selected[i:i + 4] for i in range(0, 32, 4)]
    observers = selected[32:]
    assert len(set(selected)) == 40
    return batches, observers


def cpu_clone(value):
    if torch.is_tensor(value):
        return value.detach().to('cpu', copy=True)
    if isinstance(value, dict):
        return {key: cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_clone(item) for item in value)
    return copy.deepcopy(value)


def fingerprint(value):
    """Hash values, not pickle/storage identities. Tensor copies are CPU only."""
    if torch.is_tensor(value):
        tensor = value.detach().to('cpu').contiguous()
        return {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                'sha256': hashlib.sha256(memoryview(tensor.numpy()).cast('B')).hexdigest()}
    if isinstance(value, dict):
        return {str(key): fingerprint(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [fingerprint(item) for item in value]
    if isinstance(value, np.ndarray):
        return {'dtype': str(value.dtype), 'shape': list(value.shape),
                'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    return value


def tree_hash(value):
    encoded = json.dumps(fingerprint(value), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def get_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def put_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


class FrozenOptimizer:
    """Restore parameter values, grad=None semantics, moments, steps and group LR.

    Avoid load_state_dict: Adam deserialization converts native integer steps.
    CPU backups reduce VRAM; all live parameter object identities are preserved.
    """
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.groups = optimizer.param_groups
        self.names = [group['name'] for group in self.groups]
        assert len(set(self.names)) == len(self.names)
        assert all(len(group['params']) == 1 for group in self.groups)
        self.parameters = {group['name']: group['params'][0] for group in self.groups}
        self.saved = self.capture()
        self.signature = tree_hash(self.saved)

    def capture(self):
        return {group['name']: {
            'parameter': cpu_clone(group['params'][0]),
            'gradient': cpu_clone(group['params'][0].grad),
            'state': cpu_clone(self.optimizer.state.get(group['params'][0], {})),
            'group': cpu_clone({key: value for key, value in group.items() if key != 'params'})}
            for group in self.groups}

    def restore(self, *, verify=False):
        with torch.no_grad():
            for group in self.groups:
                name, parameter = group['name'], group['params'][0]
                assert parameter is self.parameters[name]
                saved = self.saved[name]
                parameter.copy_(saved['parameter'])
                parameter.grad = (None if saved['gradient'] is None else
                                  saved['gradient'].to(device=parameter.device, copy=True))
                for key in list(group):
                    if key != 'params':
                        del group[key]
                group.update(copy.deepcopy(saved['group']))
                live_state = self.optimizer.state[parameter]
                for key in list(live_state):
                    if key not in saved['state']:
                        del live_state[key]
                for key, value in saved['state'].items():
                    if torch.is_tensor(value):
                        live = live_state.get(key)
                        if torch.is_tensor(live) and live.shape == value.shape and live.dtype == value.dtype:
                            live.copy_(value)
                        else:
                            live_state[key] = value.to(device=parameter.device, copy=True)
                    else:
                        live_state[key] = copy.deepcopy(value)
        if verify:
            assert tree_hash(self.capture()) == self.signature, 'Parameter/Adam/gradient/LR restore mismatch'

    def positions(self):
        return {name: parameter.detach().clone() for name, parameter in self.parameters.items()}

    def apply_positions(self, positions):
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                parameter.copy_(positions[name])

    def step(self, gradients):
        self.restore(verify=True)
        for name, parameter in self.parameters.items():
            gradient = gradients.get(name)
            parameter.grad = None if gradient is None else gradient.detach().clone()
        self.optimizer.step()  # Actual native FusedAdam in full/GPU self-test mode.
        assert all(torch.isfinite(parameter).all().item() for parameter in self.parameters.values())
        assert all(torch.isfinite(value).all().item() for state in self.optimizer.state.values()
                   for value in state.values() if torch.is_tensor(value))
        result = self.positions()
        steps = {group['name']: self.optimizer.state[group['params'][0]].get('step')
                 for group in self.groups}
        steps = {name: int(value.item()) if torch.is_tensor(value) else value for name, value in steps.items()}
        for name, parameter in self.parameters.items():
            before = self.saved[name]['state'].get('step', 0)
            before = int(before.item()) if torch.is_tensor(before) else before
            expected = before + int(gradients.get(name) is not None and parameter.numel() > 0)
            assert steps[name] == expected, f'Unexpected optimizer step advance: {name}'
        return result, steps


def test_restoration(native):
    """Small actual optimizer updates, replay, grad=None and independent instance."""
    if native:
        from Methods.FasterGS4D.FasterGS4DCudaBackend import FusedAdam
        optimizer_type, device = FusedAdam, 'cuda'
    else:
        optimizer_type, device = torch.optim.Adam, 'cpu'
    initial = torch.linspace(-0.7, 0.8, 12, device=device).reshape(4, 3)

    def create():
        a = torch.nn.Parameter(initial.clone())
        b = torch.nn.Parameter(initial[:, :1].clone())
        optimizer = optimizer_type([{'params': [a], 'name': 'active', 'lr': .003},
                                    {'params': [b], 'name': 'inactive', 'lr': .007}], lr=.003, eps=1e-15)
        for group in optimizer.param_groups:
            parameter = group['params'][0]
            optimizer.state[parameter] = {'step': 7 if native else torch.tensor(7., device='cpu'),
                'exp_avg': torch.full_like(parameter, .02),
                'exp_avg_sq': torch.full_like(parameter, .03)}
        return optimizer

    optimizer = create()
    frozen = FrozenOptimizer(optimizer)
    g = torch.linspace(-.3, .4, 12, device=device).reshape(4, 3)
    first, steps = frozen.step({'active': g, 'inactive': None})
    first_state = tree_hash(frozen.capture())
    assert steps == {'active': 8, 'inactive': 7}
    assert torch.equal(first['inactive'], initial[:, :1])
    frozen.restore(verify=True)
    replay, _ = frozen.step({'active': g, 'inactive': None})
    assert all(torch.equal(first[name], replay[name]) for name in first)
    assert first_state == tree_hash(frozen.capture())
    independent = create()
    independent.param_groups[0]['params'][0].grad = g.clone()
    independent.param_groups[1]['params'][0].grad = None
    independent.step()
    assert torch.equal(first['active'], independent.param_groups[0]['params'][0])
    assert tree_hash(FrozenOptimizer(independent).capture()) == first_state
    joint, _ = frozen.step({'active': g + .02, 'inactive': torch.full((4, 1), .1, device=device)})
    assert not torch.equal(joint['active'], first['active'])
    with torch.no_grad():
        zero = first['active'] + 0. * (joint['active'] - first['active'])
        assert torch.equal(zero, first['active'])
    frozen.restore(verify=True)
    return {'backend': 'native FusedAdam' if native else 'CPU torch.optim.Adam (restore helper only)',
            'exact_restore': True, 'replay_exact': True, 'independent_native_or_cpu_instance_exact': True,
            'grad_none_skips_state_and_parameter_update': True, 'alpha0_exact': True,
            'steps_are_native_int': all(isinstance(s['state']['step'], int) for s in frozen.saved.values()) if native else None}


def dot64(a, b):
    if a is None or b is None:
        return 0.0
    left, right = a.detach().reshape(-1), b.detach().reshape(-1)
    total = torch.zeros((), dtype=torch.float64, device=left.device)
    for start in range(0, left.numel(), 1_048_576):
        x = left[start:start + 1_048_576].double()
        y = right[start:start + 1_048_576].double()
        total += (x * y).sum()
    return total.item()


def vector_stats(a, b):
    na2, nb2, dot = dot64(a, a), dot64(b, b), dot64(a, b)
    return {'left_norm': math.sqrt(na2), 'right_norm': math.sqrt(nb2), 'dot': dot,
            'cosine': dot / math.sqrt(na2 * nb2) if na2 > 0 and nb2 > 0 else None,
            'left_unused': a is None, 'right_unused': b is None}


def fixed_region_functions():
    from scipy.ndimage import binary_dilation, sobel
    source = (ROOT / 'deployment/evaluate.py').read_text(encoding='utf-8')
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in ('region_masks', 'gradient_error')]
    assert len(nodes) == 2
    namespace = dict(np=np, math=math, sobel=sobel, binary_dilation=binary_dilation)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<frozen-region-definitions>', 'exec'), namespace)
    return namespace['region_masks'], namespace['gradient_error']


def native_loss(prediction, target):
    from Optim.Losses.DSSIM import fused_dssim
    return .8 * torch.nn.functional.l1_loss(prediction, target) + .2 * fused_dssim(prediction, target)


def image_agreement(actual, expected):
    max_raw, max_quantized, total, count = 0., 0, 0., 0
    for index in expected:
        a, b = actual[index], expected[index]
        difference = (a - b).abs()
        max_raw = max(max_raw, difference.max().item())
        total += difference.double().sum().item()
        count += difference.numel()
        qa, qb = a.clamp(0, 1).mul(255).round(), b.clamp(0, 1).mul(255).round()
        max_quantized = max(max_quantized, int((qa - qb).abs().max().item()))
    # Frozen before any GPU probe: a single Adam effect can be far below 1 LSB.
    # The quantized comparison is only auxiliary; raw limits control acceptance.
    mean_raw = total / count
    return {'raw_max_abs': max_raw, 'raw_mean_abs': total / count,
            'quantized_8bit_max_levels': max_quantized, 'bitwise_equal': max_raw == 0.,
            'within_declared_tolerance': max_raw <= 1e-6 and mean_raw <= 1e-8 and max_quantized <= 1}


def probe(args):
    import Framework
    from Implementations import Datasets, Methods
    from PIL import Image

    assert args.name == 'val_ir_s1', 'This preregistered probe is for val_ir_s1 only'
    config_path = ROOT / 'configs' / f'{args.name}.yaml'
    snapshot_path = args.snapshot.resolve()
    assert snapshot_path.suffix == '.resume' and snapshot_path.is_relative_to(ROOT / 'output'), 'Trusted local recovery files only'
    out = args.out.resolve()
    assert out.is_relative_to(ROOT / 'reports'), 'Diagnostic output must be below reports/'
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing diagnostic evidence: {out}')
    input_hashes = {'config': sha256(config_path), 'snapshot': sha256(snapshot_path),
                    'probe_script': sha256(Path(__file__)),
                    'region_evaluator': sha256(ROOT / 'deployment/evaluate.py'),
                    'diagnostic_protocol': sha256(ROOT / 'reports/PROTOCOL_04_DIAGNOSTIC.md')}
    tracked = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    sources = {name: sha256(ROOT / name) for name in tracked}
    Framework.setup(config_path=config_path, require_custom_config=True)
    cfg = Framework.config
    assert cfg.GLOBAL.RANDOM_SEED == 1 and cfg.TRAINING.GUIDANCE_MODE == 'none'
    assert cfg.TRAINING.THERMAL_WEIGHT == .1 and cfg.TRAINING.BATCH_SIZE == 4
    manifest_path = Path(cfg.DATASET.PATH) / 'alignment.json'
    manifest = json.loads(manifest_path.read_text())
    input_hashes['manifest'] = sha256(manifest_path)
    assert len(manifest['train']) == 644 and (manifest['width'], manifest['height']) == (320, 240)
    batches, observer_ids = select_frames()
    frame_ids = [index for batch in batches for index in batch] + observer_ids
    protocol = {'name': args.name, 'snapshot': str(snapshot_path), 'input_sha256': input_hashes,
        'source_sha256': sources, 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'selection_seed': SEED, 'rgb_batches': batches, 'thermal_indices': [batch[0] for batch in batches],
        'response_indices': observer_ids, 'selected_frames': {str(index): manifest['train'][index] for index in frame_ids},
        'shared_groups': list(SHARED), 'response_groups': [*SHARED, 'all_shared'], 'alphas': list(ALPHAS),
        'response_base': 'theta_RGB + alpha * P_group(theta_joint - theta_RGB); RGB SH fixed at theta_RGB',
        'loss': 'unclamped native RGB .8 L1 + .2 fused DSSIM; four-view RGB average; first-view .1 thermal L1, not divided by four',
        'gradient_accumulation': 'RGB and weighted IR gradients separately at identical theta0, then sum; mathematically matches loss, floating addition order differs from interleaved original training',
        'first_order_direction': 'gRGB of the fixed four-view minibatch at theta0 dotted with native parameter increment; not the gradient of the disjoint response views',
        'regional_metric': 'unclamped float RGB forward-gradient MAE, fixed dark_thermal_structure mask; training-only response, not quantized PNG/official validation metric',
        'learning_rate': 'snapshot saved LR unchanged; no schedule advance; not a continuation iteration',
        'snapshot_scope': '15000/30000 complete state before final cleanup/pruning; not final.pt evaluation model',
        'restoration_tolerance': {'parameter_and_optimizer': 'bitwise exact', 'raw_rgb_max_abs': 1e-6,
                                  'raw_rgb_mean_abs': 1e-8, 'quantized_8bit_max_levels_auxiliary': 1,
                                  'all_differences_reported': True},
        'official_test_or_92_validation_images_used': False, 'state_updates_accumulate_between_batches': False}
    write_json(out / 'protocol.json', protocol)

    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    # These are lazy image descriptors. Remove held-out descriptors before any preload.
    dataset.data['test'] = []
    dataset.data['val'] = []
    Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
    from Methods.FasterGS4D.Recovery import prepare_restored_trainer, restore_rng
    from Methods.FasterGS4D.FasterGS4DCudaBackend import FusedAdam
    bundle = torch.load(snapshot_path, weights_only=False)
    assert bundle['version'] == 1 and bundle['config_sha256'] == input_hashes['config']
    assert bundle['manifest_sha256'] == input_hashes['manifest']
    assert bundle['next_iteration'] in (15000, 30000)
    trainer = prepare_restored_trainer(bundle)
    assert trainer.model.model_name == args.name and trainer.NUM_ITERATIONS == 30000
    assert trainer.model.num_iterations_trained == bundle['next_iteration']
    assert trainer.GUIDANCE_MODE == 'none' and trainer.THERMAL_WEIGHT == .1
    assert not trainer.THERMAL_PROJECT and not trainer.THERMAL_DYNAMIC
    assert trainer.LOSS.LAMBDA_L1 == .8 and trainer.LOSS.LAMBDA_DSSIM == .2
    assert not trainer.USE_RANDOM_BACKGROUND_COLOR and not trainer.RUN_VALIDATION
    assert trainer.DATA.FIELDS == ['rgb'] and not trainer.DATA.PRECOMPUTE_RAYS
    launch = trainer.research_launch
    assert launch['config_sha256'] == input_hashes['config']
    changed = [name for name, value in launch['source_hashes'].items() if sha256(ROOT / name) != value]
    assert not changed, f'Source differs from training snapshot launch: {changed}'
    trainer._prepare_dataset(0, dataset)  # Only its train loop; held-out descriptors removed.
    restore_rng(bundle)
    frozen_rng = cpu_clone(get_rng())
    frozen = FrozenOptimizer(trainer.model.gaussians.optimizer)
    assert isinstance(frozen.optimizer, FusedAdam), 'Expected actual native FusedAdam'
    assert set(SHARED).issubset(frozen.names)
    assert set(frozen.parameters.values()) == set(trainer.model.parameters())
    assert all(isinstance(value['state']['step'], int) for value in frozen.saved.values())
    assert all(value['gradient'] is None for value in frozen.saved.values()), 'Expected recovery after zero_grad'
    assert all(torch.isfinite(value['parameter']).all().item() and
               all(torch.isfinite(item).all().item() for item in value['state'].values() if torch.is_tensor(item))
               for value in frozen.saved.values()), 'Nonfinite input parameter/Adam state'
    assert not list(trainer.model.named_buffers()), 'Unexpected model buffers need explicit restoration support'
    assert trainer.model.gaussians.thermal_dc.shape[1:] == (1, 3)
    all_views = dataset.data['train']
    assert len(all_views) == 644
    assert all(view.frame_idx == index for index, view in enumerate(all_views))
    assert all(all_views[index].alpha is None for index in frame_ids)
    model_modes = {name: module.training for name, module in trainer.model.named_modules()}
    untouched = {'sampler': cpu_clone(vars(trainer.train_sampler.id_sampler)),
                 'densification': cpu_clone(trainer.model.gaussians.densification_info),
                 'thermal_targets': cpu_clone(trainer.thermal_targets),
                 'count': trainer.model.num_iterations_trained,
                 'active_sh_degree': trainer.model.gaussians.active_sh_degree,
                 'active_sh_bases': trainer.model.gaussians.active_sh_bases,
                 'loss_counters': cpu_clone([(item._running_sum, item._num_iters) for item in trainer.loss.loss_metrics + trainer.loss.quality_metrics])}
    untouched_hash = tree_hash(untouched)
    image_hashes = {}
    # Verify the snapshot thermal cache against its training PNGs. Only train paths are opened.
    for index, frame in enumerate(manifest['train']):
        for kind in ('rgb', 'thermal'):
            path = Path(frame[kind])
            if not path.is_absolute():
                path = Path(cfg.DATASET.PATH) / kind / path
            image_hashes[str(path.resolve())] = sha256(path)
            if kind == 'thermal':
                with Image.open(path) as opened:
                    image = torch.from_numpy(np.array(opened.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1)
                assert torch.equal(image, trainer.thermal_targets[index].cpu()), f'Thermal cache differs for {index}'
    write_json(out / 'input_image_sha256.json', image_hashes)
    region_masks, gradient_error = fixed_region_functions()
    responses = {}
    for index in observer_ids:
        gt = all_views[index].rgb.detach().cpu().permute(1, 2, 0).numpy()
        thermal = trainer.thermal_targets[index].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32) / 255.
        responses[index] = {'gt': gt, 'mask': region_masks(gt, thermal)['dark_thermal_structure']}

    @torch.no_grad()
    def observe():
        frames, images = {}, {}
        for index in observer_ids:
            view = all_views[index]
            prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
            assert torch.isfinite(prediction).all().item()
            loss = native_loss(prediction, view.rgb).item()
            cpu = prediction.detach().cpu()
            values = gradient_error(cpu.permute(1, 2, 0).numpy(), responses[index]['gt'], responses[index]['mask'])
            frames[str(index)] = {'native_rgb_loss': loss, **values}
            images[index] = cpu
        gradient_count = sum(value['gradient_samples'] for value in frames.values())
        gradient_sum = sum(value['gradient_abs_error_sum'] for value in frames.values())
        return {'native_rgb_loss_mean': sum(value['native_rgb_loss'] for value in frames.values()) / len(frames),
                'roi_gradient_MAE_pooled': gradient_sum / gradient_count,
                'roi_gradient_samples': gradient_count, 'frames': frames}, images

    def capture_grads():
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                   for parameter in frozen.parameters.values())
        return {name: None if parameter.grad is None else parameter.grad.detach().clone()
                for name, parameter in frozen.parameters.items()}

    def difference(first, second):
        return {name: first[name] - second[name] for name in first}

    result = {'complete': False, 'snapshot_iteration': bundle['next_iteration'],
        'frozen_state_sha256': frozen.signature, 'frozen_rng_sha256': tree_hash(frozen_rng),
        'optimizer_class': type(frozen.optimizer).__module__ + '.' + type(frozen.optimizer).__name__,
        'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()},
        'optimizer': {name: {'group': value['group'], 'state_step': value['state']['step'],
                            'parameter_shape': list(value['parameter'].shape),
                            'parameter_count': value['parameter'].numel()}
                      for name, value in frozen.saved.items()}, 'batches': [], 'restoration_checks': []}
    binaries = {str(Path(module.__file__).resolve()): sha256(module.__file__)
                for name, module in sys.modules.copy().items()
                if getattr(module, '__file__', None)
                and Path(module.__file__).suffix.lower() in ('.pyd', '.so', '.dll')
                and ('FasterGS4D' in name or 'ssim' in name.lower())}
    result['native_binary_sha256'] = binaries
    start = time.monotonic()
    error = None
    try:
        trainer.model.train()
        frozen.restore(verify=True)
        put_rng(frozen_rng)
        original, original_images = observe()
        result['theta0_response'] = original
        repeat, repeat_images = observe()
        agreement = image_agreement(repeat_images, original_images)
        result['initial_no_update_repeat'] = agreement
        assert agreement['within_declared_tolerance'], 'Initial native repeat exceeds frozen tolerance'
        for number, indices in enumerate(batches):
            print(f'Optimizer response batch {number + 1}/8: {indices}', flush=True)
            frozen.restore(verify=True)
            put_rng(frozen_rng)
            frozen.optimizer.zero_grad(set_to_none=True)
            rgb_loss = 0.
            for index in indices:
                view = all_views[index]
                prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                value = native_loss(prediction, view.rgb) / 4
                rgb_loss += value.detach().item()
                value.backward()
            rgb_grads = capture_grads()
            frozen.optimizer.zero_grad(set_to_none=True)
            # Identical frozen model and RNG for this separate derivative path.
            put_rng(frozen_rng)
            view = all_views[indices[0]]
            thermal, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color, thermal=True)
            target = trainer.thermal_targets[view.frame_idx].to(thermal).div(255.)
            ir_loss = .1 * (thermal - target).abs().mean()
            ir_loss.backward()
            ir_grads = capture_grads()  # Includes the .1 loss multiplier.
            for name in ('sh_coefficients_0', 'sh_coefficients_rest'):
                assert ir_grads[name] is None, 'IR unexpectedly affects RGB SH'
            assert rgb_grads['thermal_dc'] is None
            joint_grads = {name: (None if rgb_grads[name] is None and ir_grads[name] is None else
                          ir_grads[name] if rgb_grads[name] is None else
                          rgb_grads[name] if ir_grads[name] is None else rgb_grads[name] + ir_grads[name])
                           for name in frozen.names}
            put_rng(frozen_rng)
            theta_rgb, rgb_steps = frozen.step(rgb_grads)
            put_rng(frozen_rng)
            rgb_response, rgb_images = observe()
            put_rng(frozen_rng)
            theta_joint, joint_steps = frozen.step(joint_grads)
            put_rng(frozen_rng)
            joint_response, joint_images = observe()
            for name in ('sh_coefficients_0', 'sh_coefficients_rest'):
                assert torch.equal(theta_rgb[name], theta_joint[name]), 'SH updates differ between counterfactuals'
            delta_rgb = {name: value - frozen.saved[name]['parameter'].to(value) for name, value in theta_rgb.items()}
            delta_joint = {name: value - frozen.saved[name]['parameter'].to(value) for name, value in theta_joint.items()}
            ir_change = difference(theta_joint, theta_rgb)
            stats = {}
            for name in frozen.names:
                gr, gi = rgb_grads[name], ir_grads[name]
                stats[name] = {'raw_parameter_gradients_rgb_vs_weighted_ir': vector_stats(gr, gi),
                               'native_delta_rgb_vs_joint': vector_stats(delta_rgb[name], delta_joint[name]),
                               'extra_ir_update_norm': math.sqrt(dot64(ir_change[name], ir_change[name])),
                               'rgb_gradient_dot_extra_ir_update': dot64(gr, ir_change[name]),
                               'rgb_gradient_dot_rgb_update': dot64(gr, delta_rgb[name]),
                               'rgb_gradient_dot_joint_update': dot64(gr, delta_joint[name]),
                               'extra_ir_update_nonzero_elements': int(torch.count_nonzero(ir_change[name]).item()),
                               'extra_ir_update_nonzero_gaussians': int(ir_change[name].reshape(len(ir_change[name]), -1).ne(0).any(1).sum().item())}
            combined = {'note': 'Concatenated raw shared-parameter coordinates; units differ across groups',
                        'rgb_gradient_dot_extra_ir_update': sum(stats[name]['rgb_gradient_dot_extra_ir_update'] for name in SHARED),
                        'rgb_gradient_dot_rgb_update': sum(stats[name]['rgb_gradient_dot_rgb_update'] for name in SHARED),
                        'rgb_gradient_dot_joint_update': sum(stats[name]['rgb_gradient_dot_joint_update'] for name in SHARED),
                        'extra_ir_update_norm': math.sqrt(sum(stats[name]['extra_ir_update_norm'] ** 2 for name in SHARED))}
            for key in ('raw_parameter_gradients_rgb_vs_weighted_ir', 'native_delta_rgb_vs_joint'):
                left2 = sum(stats[name][key]['left_norm'] ** 2 for name in SHARED)
                right2 = sum(stats[name][key]['right_norm'] ** 2 for name in SHARED)
                dot = sum(stats[name][key]['dot'] for name in SHARED)
                combined[key] = {'left_norm': math.sqrt(left2), 'right_norm': math.sqrt(right2), 'dot': dot,
                                 'cosine': dot / math.sqrt(left2 * right2) if left2 and right2 else None}
            stats['all_shared'] = combined
            row = {'batch': number, 'rgb_indices': indices, 'thermal_index': indices[0],
                   'rgb_loss_at_theta0': rgb_loss, 'weighted_ir_loss_at_theta0': ir_loss.item(),
                   'rgb_optimizer_steps': rgb_steps, 'joint_optimizer_steps': joint_steps,
                   'groups': stats, 'theta_rgb': rgb_response, 'theta_joint': joint_response, 'responses': {}}
            # Alpha zero starts at theta_RGB, not theta0. Keep SH and thermal head at theta_RGB.
            frozen.apply_positions(theta_rgb)
            put_rng(frozen_rng)
            _, zero_images = observe()
            row['alpha0_agreement_with_theta_rgb'] = image_agreement(zero_images, rgb_images)
            assert row['alpha0_agreement_with_theta_rgb']['within_declared_tolerance']
            for group in (*SHARED, 'all_shared'):
                row['responses'][group] = {}
                affected = SHARED if group == 'all_shared' else (group,)
                for alpha in ALPHAS:
                    frozen.apply_positions(theta_rgb)
                    with torch.no_grad():
                        for name in affected:
                            # Endpoint copy avoids needless cancellation at alpha=1.
                            if alpha == 1:
                                frozen.parameters[name].copy_(theta_joint[name])
                            else:
                                frozen.parameters[name].copy_(theta_rgb[name] + alpha * ir_change[name])
                    put_rng(frozen_rng)
                    observed, observed_images = observe()
                    observed['delta_native_rgb_loss_vs_rgb_step'] = observed['native_rgb_loss_mean'] - rgb_response['native_rgb_loss_mean']
                    observed['delta_roi_gradient_MAE_vs_rgb_step'] = observed['roi_gradient_MAE_pooled'] - rgb_response['roi_gradient_MAE_pooled']
                    image_change = image_agreement(observed_images, rgb_images)
                    image_change.pop('within_declared_tolerance')
                    observed['raw_image_change_vs_rgb_step'] = image_change
                    zero_noise = row['alpha0_agreement_with_theta_rgb']['raw_mean_abs']
                    observed['raw_mean_change_over_measured_alpha0_mean_noise'] = (
                        image_change['raw_mean_abs'] / zero_noise if zero_noise > 0 else None)
                    for index, frame in observed['frames'].items():
                        frame['delta_native_rgb_loss_vs_rgb_step'] = frame['native_rgb_loss'] - rgb_response['frames'][index]['native_rgb_loss']
                        frame['delta_roi_gradient_MAE_vs_rgb_step'] = frame['gradient_MAE'] - rgb_response['frames'][index]['gradient_MAE']
                    row['responses'][group][str(alpha)] = observed
                    if group == 'all_shared' and alpha == 1:
                        row['all_shared_alpha1_agreement_with_joint'] = image_agreement(observed_images, joint_images)
                        assert row['all_shared_alpha1_agreement_with_joint']['within_declared_tolerance']
            result['batches'].append(row)
            frozen.restore(verify=True)
            put_rng(frozen_rng)
            _, restored_images = observe()
            check = image_agreement(restored_images, original_images)
            assert check['within_declared_tolerance'], 'Restored theta0 rendering exceeds frozen tolerance'
            result['restoration_checks'].append({'batch': number, 'state_bitwise_exact': True, 'render': check})
            put_rng(frozen_rng)
            assert tree_hash(get_rng()) == result['frozen_rng_sha256']
            write_json(out / 'partial_result.json', result)
            del rgb_grads, ir_grads, joint_grads, theta_rgb, theta_joint, delta_rgb, delta_joint, ir_change
        result['complete'] = True
    except BaseException as caught:
        error = caught
        result['error'] = {'type': type(caught).__name__, 'message': str(caught), 'traceback': traceback.format_exc()}
    finally:
        # Always restore in memory; never overwrite or save the input model.
        try:
            frozen.restore(verify=True)
            put_rng(frozen_rng)
            for name, module in trainer.model.named_modules():
                module.training = model_modes[name]
            current_untouched = {'sampler': vars(trainer.train_sampler.id_sampler),
                'densification': trainer.model.gaussians.densification_info, 'thermal_targets': trainer.thermal_targets,
                'count': trainer.model.num_iterations_trained,
                'active_sh_degree': trainer.model.gaussians.active_sh_degree,
                'active_sh_bases': trainer.model.gaussians.active_sh_bases,
                'loss_counters': [(item._running_sum, item._num_iters) for item in trainer.loss.loss_metrics + trainer.loss.quality_metrics]}
            assert tree_hash(current_untouched) == untouched_hash, 'Non-optimizer trainer state changed'
            assert tree_hash(get_rng()) == result['frozen_rng_sha256']
            assert sha256(snapshot_path) == input_hashes['snapshot']
            assert sha256(config_path) == input_hashes['config'] and sha256(manifest_path) == input_hashes['manifest']
            assert sha256(Path(__file__)) == input_hashes['probe_script']
            assert sha256(ROOT / 'deployment/evaluate.py') == input_hashes['region_evaluator']
            assert sha256(ROOT / 'reports/PROTOCOL_04_DIAGNOSTIC.md') == input_hashes['diagnostic_protocol']
            assert all(sha256(ROOT / name) == value for name, value in sources.items())
            assert all(sha256(path) == value for path, value in image_hashes.items())
            assert all(sha256(path) == value for path, value in binaries.items())
            result['final_checks'] = {'parameters_optimizer_gradients_exact': True, 'rng_exact': True,
                'sampler_density_thermal_loss_counters_exact': True, 'input_files_unchanged': True,
                'model_modes_restored': True, 'model_saved': False}
        except BaseException as restore_error:
            result['complete'] = False
            result['restoration_error'] = {'type': type(restore_error).__name__, 'message': str(restore_error),
                                            'traceback': traceback.format_exc()}
            if error is None:
                error = restore_error
        result['seconds'] = time.monotonic() - start
        write_json(out / 'result.json', result)
        Framework.teardown()
    if error is not None:
        raise error
    print(json.dumps({'complete': True, 'snapshot_iteration': result['snapshot_iteration'],
                      'batches': len(result['batches']), 'seconds': result['seconds'], 'output': str(out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='val_ir_s1')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test', action='store_true', help='Small native FusedAdam CUDA update/restore test; use an idle GPU.')
    mode.add_argument('--cpu-check', action='store_true', help='CPU-only state-helper and fixed-selection checks; no native/CUDA test.')
    args = parser.parse_args()
    os.chdir(ROOT)
    runtime()
    if args.cpu_check:
        result = test_restoration(native=False)
        zeros = {0: torch.zeros((3, 4, 4), device='cpu')}
        assert image_agreement(zeros, zeros)['within_declared_tolerance']
        assert not image_agreement({0: zeros[0] + 5e-8}, zeros)['within_declared_tolerance']
        one = zeros[0].clone()
        one[0, 0, 0] = 2e-6
        assert not image_agreement({0: one}, zeros)['within_declared_tolerance']
        result['strict_raw_render_tolerance_checks'] = True
        batches, observers = select_frames()
        result.update(rgb_batches=batches, response_indices=observers, cuda_initialized=torch.cuda.is_initialized(),
                      native_fused_adam_tested=False)
        assert not result['cuda_initialized']
        print(json.dumps(result, indent=2))
    elif args.self_test:
        import Framework
        Framework.setup(config_path=ROOT / 'configs' / f'{args.name}.yaml', require_custom_config=True)
        result = test_restoration(native=True)
        result.update(script_sha256=sha256(Path(__file__)), torch=torch.__version__,
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            path = args.out / 'self_test.json'
            if path.exists():
                raise FileExistsError(path)
            write_json(path, result)
        print(json.dumps(result, indent=2))
        Framework.teardown()
    else:
        if args.snapshot is None or args.out is None:
            parser.error('--snapshot and --out are required for the full probe')
        probe(args)


if __name__ == '__main__':
    main()
