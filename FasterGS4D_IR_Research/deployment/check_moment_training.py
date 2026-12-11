"""Phase08 integration checks. Default CPU only; --gpu is root's explicit action.

CPU executes the current Trainer method body with analytical synthetic rendering,
not a replacement optimizer proof. GPU uses temporary engineering configurations,
training-side inputs and a reduced initial point cloud; it never evaluates quality.
All output paths are exclusive, and failures retain their evidence.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager, nullcontext
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import traceback
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'src/Methods/FasterGS4D'
PROTOCOL = ROOT / 'reports/PROTOCOL_08_MOMENT_TRAINING.md'
GATE = ROOT / 'reports/moment_coupling_numerical_checks.json'
BASE_CONFIG = ROOT / 'configs/val_ir_s0.yaml'
MODES = ('native', 'joint_control', 'sumsq', 'noncancel')
SHARED = ('spatial_means', 'temporal_means', 'opacities', 'spatial_scales',
          'temporal_scales', 'left_isoclinic_rotations', 'right_isoclinic_rotations')
PRIVATE = ('sh_coefficients_0', 'sh_coefficients_rest', 'thermal_dc')
_DLL_HANDLES = []


def require(value, message):
    if not value:
        raise AssertionError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cpu_runtime():
    global torch, np
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '2'
    dll = Path(sys.prefix) / 'Library/bin'
    if os.name == 'nt' and dll.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
    import torch
    import numpy as np
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(), 'CPU entry initialized CUDA')


def bits(left, right):
    if left is None or right is None:
        return left is right
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(left.detach().contiguous().view(torch.uint8),
                       right.detach().contiguous().view(torch.uint8))


def clone_tree(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(clone_tree(item) for item in value)
    return copy.deepcopy(value)


def tree_equal(left, right):
    if torch.is_tensor(left) or torch.is_tensor(right):
        return torch.is_tensor(left) and torch.is_tensor(right) and bits(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(tree_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(tree_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    return left == right


def optimizer_snapshot(optimizer):
    return {group['name']: {'parameter': clone_tree(group['params'][0]),
        'gradient': clone_tree(group['params'][0].grad),
        'state': clone_tree(optimizer.state.get(group['params'][0], {})),
        'group': clone_tree({k: v for k, v in group.items() if k != 'params'})}
        for group in optimizer.param_groups}


def restore_optimizer(optimizer, snapshot):
    with torch.no_grad():
        optimizer.state.clear()
        for group in optimizer.param_groups:
            parameter = group['params'][0]
            saved = snapshot[group['name']]
            parameter.copy_(saved['parameter'])
            parameter.grad = clone_tree(saved['gradient'])
            for key in tuple(group):
                if key != 'params':
                    del group[key]
            group.update(clone_tree(saved['group']))
            if saved['state']:
                optimizer.state[parameter] = clone_tree(saved['state'])


def parameter_attr(name):
    return name if name == 'thermal_dc' else '_' + name


def no_hooks(optimizer):
    return all(not parameter._backward_hooks for group in optimizer.param_groups for parameter in group['params'])


def identities(model):
    return all(group['params'][0] is getattr(model, parameter_attr(group['name']))
               for group in model.optimizer.param_groups)


def extract_method(path, class_name, name, namespace):
    source = path.read_text(encoding='utf-8')
    cls = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    original = ast.get_source_segment(source, node)
    node = copy.deepcopy(node)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name], hashlib.sha256(original.encode()).hexdigest()


@contextmanager
def cpu_packages():
    """Avoid importing the GPU-bearing FasterGS4D package __init__ on CPU."""
    names = ('Methods', 'Methods.FasterGS4D', 'Optim')
    saved = dict(sys.modules)
    try:
        for name in names:
            module = ModuleType(name)
            module.__path__ = [str(ROOT / 'src' / name.replace('.', '/'))]
            sys.modules[name] = module
        coupling = load_file('Methods.FasterGS4D.MomentCoupling', METHOD / 'MomentCoupling.py')
        adapter = load_file('Methods.FasterGS4D.MomentTraining', METHOD / 'MomentTraining.py')
        adam = load_file('Optim.adam_utils', ROOT / 'src/Optim/adam_utils.py')
        recovery = load_file('Methods.FasterGS4D.Recovery', METHOD / 'Recovery.py')
        yield coupling, adapter, adam, recovery
    finally:
        for name in tuple(sys.modules):
            if name == 'Framework' or any(name == prefix or name.startswith(prefix + '.') for prefix in names):
                if name in saved:
                    sys.modules[name] = saved[name]
                else:
                    sys.modules.pop(name, None)


def synthetic_model(adam, count=6):
    model = torch.nn.Module()
    widths = dict(zip(SHARED, (3, 1, 1, 3, 1, 4, 4)))
    widths.update(sh_coefficients_0=3, sh_coefficients_rest=6, thermal_dc=3)
    groups = []
    for index, (name, width) in enumerate(widths.items()):
        value = torch.arange(count * width, dtype=torch.float32).reshape(count, width) * .001 + index * .01
        parameter = torch.nn.Parameter(value)
        model.register_parameter(parameter_attr(name), parameter)
        groups.append({'name': name, 'params': [parameter], 'lr': .001 + index * .0001})
    model.optimizer = torch.optim.Adam(groups, lr=.001, eps=1e-15)
    model._densification_info = torch.arange(2 * count, dtype=torch.float32).reshape(2, count)
    model.active_sh_degree, model.active_sh_bases, model.max_sh_degree = 0, 1, 3
    scope = {'torch': torch, **vars(adam)}
    for name in ('prune', 'sort', 'reset_opacities', 'increase_used_sh_degree'):
        fn, _ = extract_method(METHOD / 'Model.py', 'Gaussians', name, scope)
        setattr(model, name, fn.__get__(model))
    return model


def topology_cpu(adam, coupling):
    model = synthetic_model(adam)
    optimizer = model.optimizer
    for group in optimizer.param_groups:
        p = group['params'][0]
        optimizer.state[p] = {'step': 17, 'exp_avg': torch.arange(p.numel(), dtype=torch.float32).reshape_as(p),
                              'exp_avg_sq': torch.arange(p.numel(), dtype=torch.float32).reshape_as(p) + 1}
    before = optimizer_snapshot(optimizer)
    old_ids = {g['name']: id(g['params'][0]) for g in optimizer.param_groups}
    mask = torch.tensor([False, True, False, False, True, False])
    model.prune(mask)
    require(identities(model), 'Prune detached optimizer from model')
    for group in optimizer.param_groups:
        p, saved = group['params'][0], before[group['name']]
        require(id(p) != old_ids[group['name']], 'Prune did not replace parameter')
        require(bits(p, saved['parameter'][~mask]), 'Prune parameter values differ')
        for key in ('exp_avg', 'exp_avg_sq'):
            require(bits(optimizer.state[p][key], saved['state'][key][~mask]), 'Prune state rows differ')
        require(optimizer.state[p]['step'] == 17, 'Prune reset step')
    before = optimizer_snapshot(optimizer)
    extension = {g['name']: torch.ones_like(g['params'][0][:2]) * .2 for g in optimizer.param_groups}
    params = adam.extend_param_groups(optimizer, extension)
    for name, p in params.items():
        setattr(model, parameter_attr(name), p)
    model._densification_info = torch.zeros(2, 6)
    require(identities(model), 'Extend identity mismatch')
    for group in optimizer.param_groups:
        p, saved = group['params'][0], before[group['name']]
        require(bits(p[:4], saved['parameter']) and bits(p[4:], extension[group['name']]), 'Extend values differ')
        for key in ('exp_avg', 'exp_avg_sq'):
            require(bits(optimizer.state[p][key][:4], saved['state'][key]), 'Extend old state differs')
            require(torch.count_nonzero(optimizer.state[p][key][4:]).item() == 0, 'Extend state not zero')
        require(optimizer.state[p]['step'] == 17, 'Extend changed inherited group step')
    before = optimizer_snapshot(optimizer)
    ordering = torch.tensor([5, 1, 3, 0, 4, 2])
    model.sort(ordering)
    require(identities(model), 'Sort identity mismatch')
    for group in optimizer.param_groups:
        p, saved = group['params'][0], before[group['name']]
        require(bits(p, saved['parameter'][ordering]), 'Sort parameter differs')
        for key in ('exp_avg', 'exp_avg_sq'):
            require(bits(optimizer.state[p][key], saved['state'][key][ordering]), 'Sort state differs')
        require(optimizer.state[p]['step'] == 17, 'Sort reset step')
    opacity = model._opacities
    old_pointer = opacity.data_ptr()
    model.reset_opacities()
    require(model._opacities is opacity and opacity.data_ptr() != old_pointer, 'Reset storage/object semantics changed')
    require(optimizer.state[opacity]['step'] == 17, 'Opacity reset changed step')
    require(all(torch.count_nonzero(optimizer.state[opacity][key]).item() == 0 for key in ('exp_avg', 'exp_avg_sq')),
            'Opacity reset retained moments')
    optimizer.zero_grad(set_to_none=True)
    with coupling.TaskGradientCache(optimizer) as cache:
        require(all(cache.parameters[n] is getattr(model, parameter_attr(n)) for n in SHARED), 'Fresh hooks use stale model')
        with cache.phase('rgb'):
            sum(p.sum() for p in cache.parameters.values()).backward()
        bundle = cache.snapshot()
    require(no_hooks(optimizer) and all(bundle[n].parameter is getattr(model, parameter_attr(n)) for n in SHARED),
            'Fresh cache identities/hook cleanup failed')
    ids = [id(p) for p in model.parameters()]
    for _ in range(6):
        model.increase_used_sh_degree()
    require(model.active_sh_degree == 3 and model.active_sh_bases == 16 and ids == [id(p) for p in model.parameters()],
            'SH growth changed storage or exceeded max')
    return {'all_passed': True, 'scope': 'Synthetic CPU; actual Model prune/sort/reset/SH method bodies and adam_utils extend',
            'checked': ['prune', 'extend_zero_new_moments_inherited_step', 'sort', 'opacity_same_object_new_storage',
                        'model_optimizer_identity', 'fresh_cache_after_topology', 'SH_growth_no_resize'],
            'actual_density_split_cuda_not_executed': True}


def source_bindings(gpu):
    names = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    paths = {ROOT / name for name in names}
    paths.update((Path(__file__).resolve(), Path(__file__).with_name('moment_training_checks_gpu.py'),
                  METHOD / 'MomentTraining.py', METHOD / 'Trainer.py', ROOT / 'deployment/run.py', PROTOCOL, BASE_CONFIG))
    if gpu:
        gate = read_json(GATE)
        require(gate['all_passed'] and gate['gpu_requested'] and gate['native_bitwise_joint_control'], '07 numerical gate not passed')
        require(gate['original_bound_files_unchanged'], '07 numerical gate binding failure')
        for name, digest in gate['bindings'].items():
            require(sha(name) == digest, '07 numerical dependency changed: ' + name)
            paths.add(Path(name))
        paths.add(GATE)
    return {str(p.resolve()): sha(p) for p in sorted(paths)}


class SyntheticTrainer:
    """Picklable CPU fixture, never a production Trainer."""


class SyntheticSampler:
    def __init__(self, views):
        self.views, self.cursor = views, 0

    def get(self, dataset):
        value = self.views[self.cursor % len(self.views)]
        self.cursor += 1
        return {'view': value}


class SyntheticLoss:
    def train(self):
        return self

    def __call__(self, image, _target):
        return image


class SyntheticDataset:
    def train(self):
        return self


class SyntheticRenderer:
    def __init__(self, model):
        self.model, self.events = model, []

    def render_image_training(self, view, update_densification_info, bg_color, thermal=False):
        task = 'ir' if thermal else 'rgb'
        terms = []
        for index, group in enumerate(self.model.optimizer.param_groups):
            name, parameter = group['name'], group['params'][0]
            if name == 'thermal_dc' and not thermal or name.startswith('sh_') and thermal:
                continue
            coefficient = (index + 1) * (view.frame_idx + (2 if thermal else 1)) / (64 if thermal else 32)
            terms.append(parameter.sum() * coefficient)
        image = sum(terms) + 10.0  # positive IR residual, target zero
        image.register_hook(lambda gradient: self.events.append({
            'task': task, 'frame': int(view.frame_idx), 'backward_coefficient': float(gradient),
            'density': bool(update_densification_info)}))
        density = torch.ones_like(self.model._densification_info)
        density[1].mul_(view.frame_idx + 1)
        return image, density


def fixture(adam, output, mode):
    trainer = SyntheticTrainer()
    gaussians = synthetic_model(adam)
    gaussians.update_learning_rate = lambda iteration: setattr(gaussians, 'seen_lr_iteration', iteration)
    # The current Trainer reads the property; fixtures store the identical tensor.
    gaussians.densification_info = gaussians._densification_info
    gaussians._densification_info.zero_()
    trainer.model = SimpleNamespace(gaussians=gaussians, num_iterations_trained=0, train=lambda: None)
    trainer.output_directory = output
    output.mkdir(parents=True)
    trainer.MOMENT_MODE, trainer.NUM_ITERATIONS, trainer.RECOVERY_INTERVAL = mode, 30000, 5000
    trainer.BATCH_SIZE, trainer.THERMAL_WEIGHT, trainer.THERMAL_BATCH_MODE = 4, .1, 'first'
    trainer.THERMAL_DYNAMIC = trainer.THERMAL_PROJECT = trainer.RUN_VALIDATION = False
    trainer.GUIDANCE_MODE, trainer.USE_RANDOM_BACKGROUND_COLOR = 'none', False
    trainer.DENSIFICATION_END_ITERATION = 14900
    trainer.LOSS = SimpleNamespace(LAMBDA_L1=.8, LAMBDA_DSSIM=.2)
    trainer.WANDB = SimpleNamespace(ACTIVATE=False)
    trainer.GUI = SimpleNamespace(ACTIVATE=False)
    trainer.loss, trainer.renderer = SyntheticLoss(), SyntheticRenderer(gaussians)
    trainer.thermal_targets = torch.zeros(4)
    views = [SimpleNamespace(frame_idx=i, rgb=torch.tensor(0.), alpha=None,
                             camera=SimpleNamespace(background_color=torch.zeros(3))) for i in range(4)]
    trainer.train_sampler = SyntheticSampler(views)
    return trainer


def trainer_cpu_methods():
    source = (METHOD / 'Trainer.py').read_text(encoding='utf-8')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'FasterGS4DTrainer')
    # Helper names are discovered from self calls; execute actual current bodies,
    # removing decorators only, never rewriting calls or the training expressions.
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    pending, used = ['training_iteration'], set()
    while pending:
        name = pending.pop()
        if name in used:
            continue
        used.add(name)
        for node in ast.walk(methods[name]):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == 'self' and node.func.attr in methods and node.func.attr not in used:
                    pending.append(node.func.attr)
    scope = {'torch': torch, 'nullcontext': nullcontext, 'apply_background_color': lambda image, alpha, bg: image}
    hashes = {}
    for name in used:
        method, digest = extract_method(METHOD / 'Trainer.py', 'FasterGS4DTrainer', name, scope)
        setattr(SyntheticTrainer, name, method)
        hashes[name] = digest
    defaults = cls.decorator_list[0]
    native = next((x.value for x in defaults.keywords if x.arg == 'MOMENT_MODE'), None)
    require(isinstance(native, ast.Constant) and native.value == 'native', 'MOMENT_MODE default is not native')
    return hashes


def expect_failure(action, exception=Exception):
    try:
        action()
    except exception as exc:
        return {'type': type(exc).__name__, 'message': str(exc)}
    raise AssertionError('Invalid operation unexpectedly succeeded')


def cpu_trainer_checks(coupling, adapter, adam, recovery):
    import builtins
    hashes = trainer_cpu_methods()
    original_identity, original_worker = adapter.runtime_identity, coupling.step
    identity = {'backend_metadata': {'test_double': 'CPU identity only; no numerical kernel'},
                'scope': 'Synthetic CPU runtime identity, not accepted as GPU gate'}
    adapter.runtime_identity = lambda: clone_tree(identity)
    captured = []

    def record(optimizer, bundle=None, mode='native'):
        captured.append({'mode': mode, 'gradient': {g['name']: clone_tree(g['params'][0].grad) for g in optimizer.param_groups},
                         'bundle': bundle})
        return {'backend': identity['backend_metadata'], 'updated_groups': [g['name'] for g in optimizer.param_groups
                  if g['params'][0].grad is not None and g['params'][0].numel()], 'skipped_groups': []}

    coupling.step = record
    result = {'trainer_method_ast_sha256': hashes, 'synthetic_worker_updates_parameters': False,
              'real_Trainer_class_or_CUDA_renderer_loaded': False}
    try:
        with tempfile.TemporaryDirectory(prefix='moment_training_cpu_') as folder:
            folder = Path(folder)
            expected_gradient = None
            modes = []
            for mode in MODES:
                trainer = fixture(adam, folder / mode, mode)
                optimizer = trainer.model.gaussians.optimizer
                optimizer.step = lambda: record(optimizer)
                start = optimizer_snapshot(optimizer)
                original_import = builtins.__import__

                def native_import(name, *args, **kwargs):
                    require('MomentTraining' not in name and 'MomentCoupling' not in name, 'Default native imported moment module')
                    return original_import(name, *args, **kwargs)

                try:
                    if mode == 'native':
                        builtins.__import__ = native_import
                    trainer.training_iteration(0, SyntheticDataset())
                finally:
                    builtins.__import__ = original_import
                saved = captured[-1]
                require(saved['mode'] == mode, 'Trainer selected the wrong update mode')
                if expected_gradient is None:
                    expected_gradient = saved['gradient']
                else:
                    require(tree_equal(expected_gradient, saved['gradient']), 'Hook path altered native total gradients')
                events = trainer.renderer.events
                require([x['task'] for x in events] == ['rgb', 'ir', 'rgb', 'rgb', 'rgb'], 'Backward order differs')
                require([x['frame'] for x in events] == [0, 0, 1, 2, 3], 'IR pairing differs')
                require(all(x['backward_coefficient'] == float(torch.tensor(.1 if x['task'] == 'ir' else .25)) for x in events),
                        'Loss was weighted zero/multiple times')
                require([x['density'] for x in events] == [True, False, True, True, True], 'IR contributed density')
                require(no_hooks(optimizer) and all(g['params'][0].grad is None for g in optimizer.param_groups),
                        'Hooks or gradients persisted')
                require(trainer.model.gaussians.seen_lr_iteration == 1, 'Wrong LR iteration')
                require(torch.equal(trainer.model.gaussians._densification_info[0], torch.ones(6))
                        and torch.equal(trainer.model.gaussians._densification_info[1], torch.full((6,), 10.)),
                        'Density pooling changed')
                require(all(bits(g['params'][0], start[g['name']]['parameter']) for g in optimizer.param_groups),
                        'CPU worker unexpectedly updated parameters')
                if mode != 'native':
                    require(all(v.rgb_calls == 4 and v.ir_calls == 1 for v in saved['bundle'].values()), 'Wrong task capture count')
                    require(trainer.moment_training_audit['completed_steps'] == 1, 'Completed update not audited')
                    require(trainer.moment_training_audit['phase_counts'] == {'rgb': 4, 'ir': 1}, 'Wrong audit phase count')
                    require(not hasattr(trainer, 'cache') and not hasattr(trainer, 'bundle'), 'Transient cache persisted')
                    json.dumps(trainer.moment_training_audit, allow_nan=False)
                modes.append({'mode': mode, 'events': events, 'native_gradients_preserved': True})
            result['actual_method_body_synthetic_modes'] = modes

            def failed_iteration(label, fault):
                trainer = fixture(adam, folder / label, 'joint_control')
                before = optimizer_snapshot(trainer.model.gaussians.optimizer)
                fault(trainer)
                failure = expect_failure(lambda: trainer.training_iteration(0, SyntheticDataset()))
                require(no_hooks(trainer.model.gaussians.optimizer), 'Failure leaked hooks')
                require(all(bits(g['params'][0], before[g['name']]['parameter']) for g in trainer.model.gaussians.optimizer.param_groups),
                        'Pre-update failure mutated parameters')
                audit = getattr(trainer, 'moment_training_audit', {})
                require(audit.get('completed_steps', 0) == 0, 'Failed iteration counted as complete')
                return failure

            def inject_backward(trainer):
                def fail(*args, **kwargs):
                    raise RuntimeError('injected synthetic render/backward interruption')
                trainer.renderer.render_image_training = fail

            result['interruption_cleanup'] = failed_iteration('interrupt', inject_backward)
            result['dirty_private_gradient_rejected'] = failed_iteration('dirty_private',
                lambda t: setattr(t.model.gaussians.thermal_dc, 'grad', torch.ones_like(t.model.gaussians.thermal_dc)))
            result['native_rejects_moment_history'] = failed_iteration('native_history',
                lambda t: (setattr(t, 'MOMENT_MODE', 'native'), setattr(t, 'moment_training_audit', {'completed_steps': 0})))
            invalid = fixture(adam, folder / 'invalid_config', 'sumsq')
            invalid.THERMAL_WEIGHT = .2
            result['invalid_weight_rejected'] = expect_failure(lambda: adapter.validate_configuration(invalid))
            result['incompatible_configurations_rejected'] = []
            for name, value in (('MOMENT_MODE', 'unknown'), ('THERMAL_BATCH_MODE', 'paired'),
                    ('THERMAL_DYNAMIC', True), ('THERMAL_PROJECT', True), ('GUIDANCE_MODE', 'unexpected'), ('BATCH_SIZE', 2)):
                invalid = fixture(adam, folder / ('invalid_' + name.lower()), 'sumsq')
                setattr(invalid, name, value)
                result['incompatible_configurations_rejected'].append({'field': name,
                    **expect_failure(lambda: adapter.validate_configuration(invalid))})

            # Exercise identity checks at both entry/capture and capture/update.
            failures = []
            for label, mutate in (
                ('opacity_storage', lambda t: t.model.gaussians.reset_opacities()),
                ('sort_same_size', lambda t: t.model.gaussians.sort(torch.arange(5, -1, -1))),
                ('model_optimizer_alias', lambda t: setattr(t.model.gaussians, '_opacities', torch.nn.Parameter(torch.zeros(6, 1))))):
                t = fixture(adam, folder / label, 'sumsq')
                original_parameters = [g['params'][0] for g in t.model.gaussians.optimizer.param_groups]
                with_context = adapter.training_step(t, 0)
                def invalid_capture():
                    with with_context as step:
                        for task, frame, coefficient in (('rgb', 0, .25), ('ir', 0, .1), ('rgb', 1, .25), ('rgb', 2, .25), ('rgb', 3, .25)):
                            with step.phase(task, frame, coefficient):
                                sum(getattr(t.model.gaussians, parameter_attr(n)).sum() for n in SHARED).backward()
                        mutate(t)
                        step.finish_capture()
                failures.append({'case': label, **expect_failure(invalid_capture)})
                require(no_hooks(t.model.gaussians.optimizer), 'Identity failure leaked hooks')
                require(all(not p._backward_hooks for p in original_parameters), 'Old replaced parameter retained hook')
                require(t.moment_training_audit['completed_steps'] == 0 and t.moment_training_audit['failures'], 'Identity failure audit missing')
            result['identity_failure_checks'] = failures
            result['cpu_recovery'] = recovery_cpu(adapter, adam, recovery, folder)
    finally:
        adapter.runtime_identity, coupling.step = original_identity, original_worker
    return result


def recovery_cpu(adapter, adam, recovery, folder):
    """Full Recovery functions with CPU objects; only CUDA RNG access is stubbed."""
    config = folder / 'config.yaml'
    config.write_text('cpu_fixture: true\n', encoding='utf-8')
    (folder / 'alignment.json').write_text('{"cpu_fixture":true}', encoding='utf-8')
    framework = ModuleType('Framework')
    framework.config = SimpleNamespace(path=config, DATASET=SimpleNamespace(PATH=folder))
    previous_framework = sys.modules.get('Framework')
    sys.modules['Framework'] = framework
    get_cuda, set_cuda = torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all
    torch.cuda.get_rng_state_all = lambda: []
    torch.cuda.set_rng_state_all = lambda value: require(value == [], 'Unexpected CUDA RNG in CPU recovery')
    checks = []
    try:
        for mode in MODES[1:]:
            t = fixture(adam, folder / ('recover_' + mode), mode)
            adapter.initialize(t)
            # Remove synthetic callable/module fixtures; preserve the complete
            # model/optimizer alias graph, sampler, config and JSON mode audit.
            g = t.model.gaussians
            plain = SimpleNamespace(optimizer=g.optimizer)
            for group in g.optimizer.param_groups:
                p = group['params'][0]
                setattr(plain, parameter_attr(group['name']), p)
                g.optimizer.state[p] = {'step': 7, 'exp_avg': torch.ones_like(p), 'exp_avg_sq': torch.ones_like(p) * 2}
            t.model = SimpleNamespace(gaussians=plain, num_iterations_trained=0)
            del t.renderer, t.loss
            require(no_hooks(g.optimizer), 'Checkpoint has hooks')
            original = optimizer_snapshot(g.optimizer)
            bundle = recovery.snapshot(t)
            path = folder / (mode + '.resume')
            recovery.atomic_torch_save(bundle, path)
            restored = recovery.prepare_restored_trainer(torch.load(path, weights_only=False))
            require(identities(restored.model.gaussians), 'Recovery optimizer/model alias broken')
            require(tree_equal(original, optimizer_snapshot(restored.model.gaussians.optimizer)), 'CPU recovery state differs')
            require(restored.MOMENT_MODE == mode and no_hooks(restored.model.gaussians.optimizer), 'Mode/hooks not preserved')
            adapter.initialize(restored)
            probes = []
            for _ in range(2):
                recovery.restore_rng(bundle)
                probes.append((random.random(), np.random.rand(4), torch.rand(4), restored.train_sampler.cursor))
            require(tree_equal(probes[0], probes[1]), 'CPU RNG restoration differs')
            restored.MOMENT_MODE = 'noncancel' if mode != 'noncancel' else 'sumsq'
            expect_failure(lambda: adapter.initialize(restored))
            restored.MOMENT_MODE = mode
            adapter._VERIFIED.pop(restored, None)
            restored.moment_training_audit['identity']['scope'] = 'tampered'
            expect_failure(lambda: adapter.initialize(restored))
            restored.model.gaussians.optimizer = None
            expect_failure(lambda: recovery.prepare_restored_trainer({'trainer': restored, 'next_iteration': 0}))
            checks.append({'mode': mode, 'state_and_aliases_exact': True, 'rng_exact': True,
                           'mode_and_identity_change_rejected': True, 'cleanup_without_optimizer_rejected': True})
    finally:
        torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all = get_cuda, set_cuda
        if previous_framework is None:
            sys.modules.pop('Framework', None)
        else:
            sys.modules['Framework'] = previous_framework
    return {'all_passed': True, 'checks': checks, 'cuda_rng_stubbed_only_in_cpu_fixture': True}


def cpu_checks():
    cpu_runtime()
    with cpu_packages() as (coupling, adapter, adam, recovery):
        result = {'topology': topology_cpu(adam, coupling)}
        result.update(cpu_trainer_checks(coupling, adapter, adam, recovery))
        helper = load_file('_moment_training_cpu_traversal', Path(__file__).with_name('moment_training_checks_gpu.py'))
        helper.C, helper.torch = sys.modules[__name__], torch
        root = torch.nn.Module()
        root.model = SimpleNamespace(gaussians=synthetic_model(adam))
        root.moment_training_audit = {}
        root.cycle = {'root': root}
        helper.transient_free(root, adapter, coupling)
        for forbidden in (ModuleType('synthetic_jit'), coupling.TaskGradientCache(root.model.gaussians.optimizer),
                          adapter.TrainingStep(root, 0)):
            root.nested = {'value': forbidden}
            expect_failure(lambda: helper.transient_free(root, adapter, coupling), AssertionError)
        del root.nested
        parameter = root.model.gaussians.optimizer.param_groups[0]['params'][0]
        handle = parameter.register_hook(lambda value: value)
        try:
            expect_failure(lambda: helper.transient_free(root, adapter, coupling), AssertionError)
        finally:
            handle.remove()
        helper.transient_free(root, adapter, coupling)
        result['serialization_traversal_regression'] = {'nn_module_root_dict_traversed': True,
            'cycles_terminate': True, 'nested_cache_context_JIT_and_parameter_hook_rejected': True,
            'scope': 'CPU nn.Module fixture matching BaseTrainer inheritance; no arbitrary-object traversal'}
        require(coupling._BACKEND is None and not torch.cuda.is_initialized(), 'CPU checks touched CUDA/JIT')
    result.update(all_passed=True, cuda_initialized=False, compiled=False, real_images_or_models_loaded=False,
                  optimizer_numeric_cases_not_repeated='07 GPU gate owns None/zero/empty/LR0/missing-task/invalid-numeric/alias kernel tests; this CPU scope tests adapter lifecycle, not CUDA numerics')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base-config', type=Path, default=BASE_CONFIG)
    parser.add_argument('--cpu-report', type=Path, default=ROOT / 'reports/moment_training_cpu_checks_final.json')
    args = parser.parse_args()
    args.out = args.out.resolve()
    require(not args.out.exists(), 'Refusing to overwrite report')
    result = {'schema': 'moment_training.engineering_checks.v1', 'gpu_requested': args.gpu,
              'all_passed': False, 'quality_evaluated': False, 'training_eligibility': False,
              'scope': 'Phase08 implementation/lifecycle engineering; not reconstruction quality'}
    started = time.monotonic()
    bindings = {}
    try:
        bindings = source_bindings(args.gpu)
        result['bindings'] = bindings
        if args.gpu:
            cpu_report = read_json(args.cpu_report)
            require(cpu_report['schema'] == result['schema'] and cpu_report['all_passed']
                    and cpu_report['gpu_requested'] is False and cpu_report['original_bound_files_unchanged']
                    and cpu_report['cpu']['cuda_initialized'] is False, 'Matching completed CPU integration checks required')
            require(all(sha(p) == digest for p, digest in cpu_report['bindings'].items()), 'CPU integration binding changed')
            bindings[str(args.cpu_report.resolve())] = sha(args.cpu_report)
            result['cpu_report'] = {'path': str(args.cpu_report.resolve()), 'sha256': sha(args.cpu_report), 'all_passed': True}
            for path in (Path(__file__).resolve(), Path(__file__).with_name('moment_training_checks_gpu.py'),
                         METHOD / 'MomentTraining.py', PROTOCOL):
                subprocess.check_output(['git', 'ls-files', '--error-unmatch', str(path.relative_to(ROOT))], cwd=ROOT)
            dirty = subprocess.check_output(['git', 'diff', 'HEAD', '--name-only', '--', 'src', 'deployment',
                                             str(PROTOCOL.relative_to(ROOT))], cwd=ROOT, text=True)
            require(not dirty.strip(), 'Commit engineering implementation and protocol before GPU checks')
            helper = load_file('_moment_training_gpu_checks', Path(__file__).with_name('moment_training_checks_gpu.py'))
            result['gpu'] = helper.run(args, result)
            require(result['gpu']['all_passed'], 'GPU lifecycle checks failed')
        else:
            result['cpu'] = cpu_checks()
        result['original_bound_files_unchanged'] = all(sha(p) == digest for p, digest in bindings.items())
        require(result['original_bound_files_unchanged'], 'Bound sources changed during checks')
        result['all_passed'] = True
    except BaseException as exc:
        result['error'] = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
        result['original_bound_files_unchanged'] = bool(bindings) and all(sha(p) == digest for p, digest in bindings.items())
    finally:
        result['seconds'] = time.monotonic() - started
        write_new(args.out, result)
    print(json.dumps({'all_passed': result['all_passed'], 'gpu_requested': args.gpu, 'report': str(args.out),
                      'error': result.get('error', {}).get('message')}, ensure_ascii=False), flush=True)
    if not result['all_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
