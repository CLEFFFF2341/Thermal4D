"""Explicit-GPU half of check_moment_training; importing this file does not use CUDA."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODES = ('native', 'joint_control', 'sumsq', 'noncancel')
SMOKE_POINT_COUNT = 4096
CONTROL_ITERATIONS = 601


def fingerprint(value):
    if torch.is_tensor(value):
        x = value.detach().contiguous().cpu()
        return {'shape': list(x.shape), 'dtype': str(x.dtype), 'sha256': hashlib.sha256(x.numpy().tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(k): fingerprint(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [fingerprint(v) for v in value]
    if isinstance(value, np.ndarray):
        return {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    return value


def digest(value):
    return hashlib.sha256(json.dumps(fingerprint(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def trainer_signature(trainer):
    g = trainer.model.gaussians
    sampler = trainer.train_sampler.id_sampler
    return digest({'model': trainer.model.state_dict(), 'optimizer': C.optimizer_snapshot(g.optimizer),
        'density': g._densification_info, 'iteration': trainer.model.num_iterations_trained,
        'sh': [g.active_sh_degree, g.active_sh_bases],
        'sampler': [sampler.current_id, sampler.indices],
        'mode': getattr(trainer, 'MOMENT_MODE', 'native'),
        'audit': getattr(trainer, 'moment_training_audit', None)})


def transient_free(trainer, adapter, coupling):
    C.require(isinstance(trainer, torch.nn.Module), 'Expected real Trainer nn.Module for serialization traversal')
    visited = set()
    def visit(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        C.require(not isinstance(value, (adapter.TrainingStep, coupling.TaskGradientCache, ModuleType)),
                  'Transient cache/hook/JIT module attached to serialized object graph')
        if torch.is_tensor(value):
            C.require(not value._backward_hooks, 'Tensor has persistent backward hooks')
            return
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, (torch.nn.Module, torch.optim.Optimizer, SimpleNamespace)):
            visit(vars(value))
    # BaseTrainer inherits nn.Module. Traverse its instance fields explicitly;
    # nested traversal remains limited to the known containers/modules above.
    visited.add(id(trainer))
    visit(trainer.__dict__)
    json.dumps(getattr(trainer, 'moment_training_audit', {}), allow_nan=False)
    C.require(C.no_hooks(trainer.model.gaussians.optimizer), 'Optimizer still owns hooks')


@contextmanager
def image_boundary(manifest, data_root, thermal_root, loaded):
    """Reject every pixel read outside the optimization image paths."""
    from Datasets.utils import ImageData
    from PIL import Image
    rgb_allowed = {(data_root / 'rgb' / f['rgb']).resolve() for f in manifest['train']}
    ir_allowed = {(thermal_root / f['thermal']).resolve() for f in manifest['train']}
    original_load, original_open = ImageData._load, Image.open
    def record(path, allowed):
        p = Path(path).resolve()
        C.require(p in allowed, 'Attempted non-training pixel read: ' + str(p))
        if str(p) not in loaded:
            loaded[str(p)] = C.sha(p)
    def load(self):
        record(self.path, rgb_allowed)
        return original_load(self)
    def opened(path, *a, **kw):
        record(path, ir_allowed | rgb_allowed)
        return original_open(path, *a, **kw)
    ImageData._load, Image.open = load, opened
    try:
        yield
    finally:
        ImageData._load, Image.open = original_load, original_open


@contextmanager
def same_gradient_reference(coupling, result):
    """Intercept first actual adapter update, replay same S and exact gradients."""
    original = coupling.step
    def checked(optimizer, bundle, mode):
        before = C.optimizer_snapshot(optimizer)
        C.require(all(v.rgb_calls == 4 and v.ir_calls == 1 for v in bundle.values()), 'Real Trainer task count differs')
        record = original(optimizer, bundle, mode)
        actual = C.optimizer_snapshot(optimizer)
        C.restore_optimizer(optimizer, before)
        type(optimizer).step(optimizer)
        native = C.optimizer_snapshot(optimizer)
        for name in C.PRIVATE:
            C.require(C.tree_equal(actual[name], native[name]), 'Private head differs from native reference')
        for name in C.SHARED:
            for key in ('exp_avg', 'step'):
                C.require(C.tree_equal(actual[name]['state'][key], native[name]['state'][key]), 'Numerator/step differs')
        if mode == 'joint_control':
            C.require(C.tree_equal(actual, native), 'Actual Trainer control is not native bitwise equal for same S/grad')
        else:
            C.restore_optimizer(optimizer, before)
            original(optimizer, bundle, mode)  # unchanged phase07 strict implementation
            C.require(C.tree_equal(actual, C.optimizer_snapshot(optimizer)), 'Adapter candidate differs from 07 strict reference')
        C.restore_optimizer(optimizer, actual)
        result.update(all_passed=True, mode=mode, same_state_same_gradient=True,
            native_parameter_m_v_step_bitwise=mode == 'joint_control',
            candidate_matches_bound_phase07_strict_worker=mode != 'joint_control',
            private_heads_native_bitwise=True, shared_numerator_and_step_native_bitwise=True,
            parameter_optimizer_signature=digest(actual), gradient_signature=digest({k:v['gradient'] for k,v in before.items()}))
        return record
    coupling.step = checked
    try:
        yield
    finally:
        coupling.step = original


def execute_iteration(trainer, dataset, iteration, events):
    """Same callback selection/order as BaseTrainer.run, without final cleanup."""
    C.require(trainer.model.num_iterations_trained == iteration, 'Wrong actual iteration')
    callbacks = trainer._gather_callbacks(0)
    called = []
    for callback in callbacks:
        if ((callback.start_iteration is not None and iteration < callback.start_iteration)
                or (callback.end_iteration is not None and iteration > callback.end_iteration)
                or (callback.iteration_stride is not None and (iteration - (callback.start_iteration or 0)) % callback.iteration_stride)):
            continue
        callback(trainer, iteration, dataset)
        called.append(callback.__name__)
    trainer.model.num_iterations_trained += 1
    if iteration in (0, 1, 499, 500, 599, 600):
        events.append({'actual_iteration': iteration, 'callbacks': called,
                       'gaussians': len(trainer.model.gaussians.spatial_means)})
    return called


def recovery_checks(trainer, dataset, adapter, coupling, recovery, directory, runtime_directory):
    transient_free(trainer, adapter, coupling)
    initial = trainer_signature(trainer)
    bundle = recovery.snapshot(trainer)
    runtime_directory.mkdir(parents=True, exist_ok=False)
    path = runtime_directory / 'engineering_complete_state.resume'
    C.require(not path.exists(), 'Recovery fixture already exists')
    recovery.atomic_torch_save(bundle, path)
    restored_bundle = torch.load(path, weights_only=False)
    restored = recovery.prepare_restored_trainer(restored_bundle)
    C.require(C.identities(restored.model.gaussians), 'Real recovered parameter identities differ')
    C.require(trainer_signature(restored) == initial, 'Full Trainer state changed during serialization')
    transient_free(restored, adapter, coupling)
    restored.output_directory = directory / 'restored_inspection'
    restored.output_directory.mkdir(exist_ok=False)
    adapter.initialize(restored, dataset)
    def next_probe(t):
        sampler = copy.deepcopy(t.train_sampler)
        recovery.restore_rng(bundle)
        values = {'views': [int(t.train_sampler.get(dataset)['view'].frame_idx) for _ in range(4)],
                  'python': random.random(), 'numpy': np.random.rand(5),
                  'torch': torch.rand(5, device='cpu'), 'cuda_background': torch.rand(3, device='cuda')}
        t.train_sampler = sampler
        return values
    left, right = next_probe(trainer), next_probe(restored)
    C.require(C.tree_equal(left, right), 'Next sampler/RNG sequence differs after real recovery')
    recovery.restore_rng(bundle)
    C.require(trainer_signature(trainer) == initial, 'Recovery check altered live training state')
    old_mode = restored.MOMENT_MODE
    restored.MOMENT_MODE = 'noncancel' if old_mode != 'noncancel' else 'sumsq'
    mode_error = C.expect_failure(lambda: adapter.initialize(restored, dataset))
    restored.MOMENT_MODE = old_mode
    # Separate intentionally invalid restored fixture; never resume it afterwards.
    adapter._VERIFIED.pop(restored, None)
    restored.moment_training_audit['identity']['config_sha256'] = '0' * 64
    identity_error = C.expect_failure(lambda: adapter.initialize(restored, dataset))
    restored.model.gaussians.optimizer = None
    cleanup_error = C.expect_failure(lambda: recovery.prepare_restored_trainer(restored_bundle))
    result = {'all_passed': True, 'mode': old_mode, 'state_signature_before_and_after': initial,
        'parameter_identity_and_integer_steps': True, 'next_sampling_and_all_rng_exact': True,
        'next_view_indices': left['views'], 'transient_objects_absent': True,
        'mode_change_rejected': mode_error, 'config_identity_change_rejected': identity_error,
        'cleanup_without_optimizer_rejected': cleanup_error,
        'path': str(path), 'sha256': C.sha(path), 'git_ignored_runtime_artifact': True,
        'same_process_full_deserialization': True,
        'limits': 'No claim of bitwise future renders across separately regenerated CUDA gradients; mode/source revalidation runs on a newly deserialized Trainer.'}
    return result


def _topology_gpu_impl(trainer, dataset, trainer_class, coupling):
    """Explicit synthetic events on an isolated copy, never alter real schedules."""
    g = copy.deepcopy(trainer.model.gaussians)
    for state in g.optimizer.state.values():
        if torch.is_tensor(state.get('step')):
            state['step'] = int(state['step'].item())
    n = len(g.spatial_means)
    C.require(n >= 8, 'Engineering initialization left fewer than eight Gaussians')
    with torch.no_grad():
        keep = torch.arange(n, device='cuda') < 8
        before = C.optimizer_snapshot(g.optimizer)
        g.prune(~keep)
        for group in g.optimizer.param_groups:
            p, old = group['params'][0], before[group['name']]
            C.require(C.bits(p, old['parameter'][keep]), 'GPU prune parameter differs')
            for key in ('exp_avg', 'exp_avg_sq'):
                C.require(C.bits(g.optimizer.state[p][key], old['state'][key][keep]), 'GPU prune m/v differs')
        extent = g.training_cameras_extent
        g._spatial_scales[0].fill_(float(np.log(.001 * extent)))
        g._spatial_scales[1].fill_(float(np.log(.1 * extent)))
        g._opacities.fill_(0.)
        g.reset_densification_info()
        g._densification_info[0].fill_(1.)
        g._densification_info[1, :2] = trainer.DENSIFICATION_GRAD_THRESHOLD * 2
        test = SimpleNamespace(model=SimpleNamespace(gaussians=g), MAX_GAUSSIANS=trainer.MAX_GAUSSIANS,
             DENSIFICATION_GRAD_THRESHOLD=trainer.DENSIFICATION_GRAD_THRESHOLD,
             DENSIFICATION_END_ITERATION=trainer.DENSIFICATION_END_ITERATION,
             OPACITY_RESET_INTERVAL=trainer.OPACITY_RESET_INTERVAL, requires_empty_cache=False)
        steps = {group['name']: g.optimizer.state[group['params'][0]]['step'] for group in g.optimizer.param_groups}
        trainer_class.densify(test, 600, dataset)
        C.require(len(g.spatial_means) == 10 and C.identities(g), 'Forced clone/split did not create expected 10 rows')
        for group in g.optimizer.param_groups:
            state = g.optimizer.state[group['params'][0]]
            C.require(state['step'] == steps[group['name']], 'Density changed group step')
            C.require(all(torch.count_nonzero(state[key][-3:]).item() == 0 for key in ('exp_avg', 'exp_avg_sq')),
                      'Clone/split child moments not zero')
        before = C.optimizer_snapshot(g.optimizer)
        order = torch.arange(9, -1, -1, device='cuda')
        g.sort(order)
        for group in g.optimizer.param_groups:
            p, old = group['params'][0], before[group['name']]
            C.require(C.bits(p, old['parameter'][order]), 'GPU sort parameter differs')
            for key in ('exp_avg', 'exp_avg_sq'):
                C.require(C.bits(g.optimizer.state[p][key], old['state'][key][order]), 'GPU sort m/v differs')
        trainer_class.morton_ordering(test, 5000, dataset)
        C.require(C.identities(g), 'Morton callback broke model/optimizer aliases')
        p = g._opacities
        old_pointer, step = p.data_ptr(), g.optimizer.state[p]['step']
        trainer_class.reset_opacities(test, 3000, dataset)
        C.require(g._opacities is p and p.data_ptr() != old_pointer and g.optimizer.state[p]['step'] == step,
                  'GPU reset object/storage/step differs')
        C.require(all(torch.count_nonzero(g.optimizer.state[p][k]).item() == 0 for k in ('exp_avg', 'exp_avg_sq')),
                  'GPU reset did not zero m/v')
        ids = [id(p) for p in g.parameters()]
        trainer_class.increase_sh_degree(test, 1000, dataset)
        C.require(ids == [id(p) for p in g.parameters()] and g.active_sh_degree == 1 and g.active_sh_bases == 4,
                  'Synthetic SH callback changed allocation or degree incorrectly')
    g.optimizer.zero_grad(set_to_none=True)
    with coupling.TaskGradientCache(g.optimizer) as cache:
        for task in ('rgb', 'ir', 'rgb', 'rgb', 'rgb'):
            with cache.phase(task):
                terms = [group['params'][0].sum() * (.1 if task == 'ir' else .25) for group in g.optimizer.param_groups
                         if not (task == 'rgb' and group['name'] == 'thermal_dc' or task == 'ir' and group['name'].startswith('sh_'))]
                sum(terms).backward()
        bundle = cache.snapshot()
    coupling.step(g.optimizer, bundle, mode='joint_control')
    C.require(C.no_hooks(g.optimizer) and C.identities(g), 'Post-topology cache/update failed')
    return {'all_passed': True, 'scope': 'Explicit synthetic events on isolated copied model; not elapsed training iterations',
            'forced_clone_and_split': {'before': 8, 'after': 10, 'new_moments_zero': True, 'group_steps_preserved': True},
            'checked': ['prune', 'sort_m_v_exact', 'Morton_callback_identity', 'opacity_storage_and_state',
                        'SH_callback', 'fresh_hooks_and_strict_update_after_events'],
            'callback_labels_only': {'density': 600, 'opacity': 3000, 'Morton': 5000, 'SH': 1000}}


def topology_gpu(trainer, dataset, trainer_class, coupling):
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    before = trainer_signature(trainer)
    try:
        result = _topology_gpu_impl(trainer, dataset, trainer_class, coupling)
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in rng[3]])
        C.require(trainer_signature(trainer) == before, 'Synthetic topology events altered the actual training model')
    result['actual_trainer_and_all_rng_restored'] = True
    return result


def run(args, parent_result):
    global C, torch, np
    C = sys.modules['__main__']
    C.cpu_runtime()
    torch, np = C.torch, C.np
    import yaml
    sys.path.insert(0, str(ROOT / 'src'))
    dll = Path(sys.prefix) / 'Library/bin'
    os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')
    import Framework
    from Implementations import Datasets, Methods
    from Datasets.utils import BasicPointCloud

    directory = args.out.with_name(args.out.stem + '_artifacts')
    directory.mkdir(parents=True, exist_ok=False)
    runtime_root = (ROOT / '.runtime/moment_training_checks' / args.out.stem).resolve()
    C.require(runtime_root.is_relative_to((ROOT / '.runtime').resolve()), 'Recovery output escaped ignored runtime directory')
    C.require(subprocess.run(['git', 'check-ignore', '--quiet', '--', str(runtime_root)], cwd=ROOT).returncode == 0,
              'Engineering recovery directory must already be Git-ignored')
    C.require(not runtime_root.exists(), 'Refusing to reuse engineering recovery directory')
    C.require(args.base_config.resolve() == C.BASE_CONFIG.resolve(), 'Only the declared val_ir_s0 engineering base is supported')
    base = yaml.safe_load(args.base_config.read_text(encoding='utf-8'))
    C.require(base['TRAINING']['NUM_ITERATIONS'] == 30000 and base['TRAINING']['BATCH_SIZE'] == 4, 'Base training contract differs')
    manifest_path = Path(base['DATASET']['PATH']) / 'alignment.json'
    manifest = C.read_json(manifest_path)
    C.require(len(manifest['train']) == 644 and manifest['width'] == 320 and manifest['height'] == 240, 'Training data contract differs')
    data_bindings = {str(manifest_path.resolve()): C.sha(manifest_path),
                     str((manifest_path.parent / 'points3d.ply').resolve()): C.sha(manifest_path.parent / 'points3d.ply')}
    all_loaded, outputs = {}, []
    result = {'all_passed': False, 'actual_trainer_modes': [], 'mode_results': outputs,
        'engineering_only': True, 'validation_or_official_pixels_read': False, 'quality_metrics_reported': False,
        'point_count_cap': SMOKE_POINT_COUNT, 'schedule_not_modified': True,
        'metadata_and_initial_ply_sha256': data_bindings,
        'runtime_recovery_root': str(runtime_root),
        'temporary_configs': {}, 'input_image_sha256': all_loaded,
        'actual_vs_simulated': 'joint_control real iterations 0..600; other modes real 0..1; isolated synthetic callback events separately labelled'}
    parent_result['gpu'] = result  # preserve partial evidence on any raised failure
    for mode in MODES:
        config = copy.deepcopy(base)
        config['TRAINING']['MOMENT_MODE'] = mode
        config['TRAINING']['MODEL_NAME'] = 'engineering_moment_' + mode
        path = directory / (mode + '.yaml')
        with path.open('x', encoding='utf-8') as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        result['temporary_configs'][str(path)] = C.sha(path)
        Framework.setup(config_path=path, require_custom_config=True)
        Framework.Directories.OUTPUT_DIR = directory / 'models'
        dataset = Datasets.get_dataset(Framework.config.GLOBAL.DATASET_TYPE, Framework.config.DATASET.PATH)
        cloud = dataset.point_cloud
        indices = torch.linspace(0, cloud.n_points - 1, min(SMOKE_POINT_COUNT, cloud.n_points),
                                 dtype=torch.float64, device='cpu').round().long()
        C.require(len(indices.unique()) == len(indices) and len(indices) >= 8, 'Invalid fixed engineering point subset')
        dataset.point_cloud = BasicPointCloud(cloud.positions[indices], None if cloud.colors is None else cloud.colors[indices])
        item = {'mode': mode, 'actual_iterations': 0, 'point_indices': indices.tolist(), 'callback_events': [],
                'base_config_sha256': C.sha(args.base_config), 'temporary_config_sha256': C.sha(path),
                'in_memory_change': 'initial PLY subset only; callbacks/LR/loss/batch/iteration limit unchanged'}
        outputs.append(item)
        with image_boundary(manifest, Path(base['DATASET']['PATH']), Path(base['TRAINING']['THERMAL_ROOT']), all_loaded):
            trainer = Methods.get_training_instance(Framework.config.GLOBAL.METHOD_TYPE)
            C.require(not trainer.loss.activate_logging, 'Engineering run activated quality logging')
            Methods.import_method(Framework.config.GLOBAL.METHOD_TYPE)
            from Methods.FasterGS4D import MomentCoupling as coupling, MomentTraining as adapter, Recovery as recovery
            from Methods.FasterGS4D.Trainer import FasterGS4DTrainer
            # Sequential training-only prefetch avoids multiprocessing in this
            # small engineering harness. Formal data/config callbacks are untouched.
            for view in dataset.train():
                view._rgb.prefetch(True)
            trainer.create_sampler(0, dataset)
            trainer.setup_gaussians(0, dataset)
            reference = {}
            started = time.monotonic()
            if mode == 'native':
                C.require(coupling._BACKEND is None, 'Native initialization loaded new CUDA kernel')
                original = adapter.training_step
                adapter.training_step = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError('Native called moment adapter'))
                try:
                    execute_iteration(trainer, dataset, 0, item['callback_events'])
                finally:
                    adapter.training_step = original
                item['default_native_adapter_not_entered'] = True
                C.require(coupling._BACKEND is None, 'Native training loaded new CUDA kernel')
                item['default_native_new_kernel_not_loaded'] = True
            else:
                with same_gradient_reference(coupling, reference):
                    execute_iteration(trainer, dataset, 0, item['callback_events'])
                item['same_gradient_reference'] = reference
                first = trainer.moment_training_audit['first_eight_steps'][0]
                C.require(first['phase_order'] == ['rgb', 'ir', 'rgb', 'rgb', 'rgb'] and first['ir_loss_coefficients'] == [.1],
                          'Real Trainer order/IR weight audit differs')
                C.require(first['thermal_frame_indices'] == first['rgb_frame_indices'][:1], 'First IR mismatch')
                item['first_actual_phase_audit'] = first
            item['actual_iterations'] = 1
            execute_iteration(trainer, dataset, 1, item['callback_events'])
            item['actual_iterations'] = 2
            if mode != 'native':
                item['recovery'] = recovery_checks(trainer, dataset, adapter, coupling, recovery,
                                                   trainer.output_directory, runtime_root / mode)
            if mode == 'joint_control':
                item['synthetic_topology'] = topology_gpu(trainer, dataset, FasterGS4DTrainer, coupling)
                for iteration in range(2, CONTROL_ITERATIONS):
                    called = execute_iteration(trainer, dataset, iteration, item['callback_events'])
                    item['actual_iterations'] = iteration + 1
                    if iteration % 25 == 0 or iteration == CONTROL_ITERATIONS - 1:
                        print(f'ENGINEERING joint_control real iteration {iteration}; gaussians={len(trainer.model.gaussians.spatial_means)}', flush=True)
                C.require(any(e['actual_iteration'] == 600 and 'densify' in e['callbacks'] for e in item['callback_events']),
                          'Actual density-start callback was not covered')
                C.require(trainer.moment_training_audit['completed_steps'] == CONTROL_ITERATIONS, 'Real control loop count differs')
            torch.cuda.synchronize()
            item['seconds_including_engineering_checks'] = time.monotonic() - started
            item['terminal_state_signature'] = trainer_signature(trainer)
            item['gaussians_after_real_iterations'] = len(trainer.model.gaussians.spatial_means)
            item['parameters_and_state_finite'] = (all(torch.isfinite(p).all().item() for p in trainer.model.parameters())
                and all(torch.isfinite(v).all().item() for state in trainer.model.gaussians.optimizer.state.values()
                        for v in state.values() if torch.is_tensor(v)))
            C.require(item['parameters_and_state_finite'] and C.no_hooks(trainer.model.gaussians.optimizer), 'Real loop nonfinite state/hooks')
            if mode != 'native':
                item['audit_at_engineering_stop'] = copy.deepcopy(trainer.moment_training_audit)
            item['all_passed'] = True
            result['actual_trainer_modes'].append(mode)
            C.write_new(directory / (mode + '_receipt.json'), item)
        del trainer, dataset
        torch.cuda.empty_cache()
    C.require(result['actual_trainer_modes'] == list(MODES), 'Missing predefined mode')
    result.update(all_passed=True, same_gradient_reference_passed=True, recovery_checks_passed=True,
                  topology_checks_passed=True, real_iteration_range=[0, 600],
                  real_density_callback_iterations=[600], all_inputs_unchanged=all(C.sha(p) == h for p,h in all_loaded.items()),
                  compiler_and_backend_identity=coupling.backend_metadata(),
                  numerical_gate_sha256=C.sha(C.GATE), cuda_initialized=torch.cuda.is_initialized())
    C.require(result['all_inputs_unchanged'], 'Input pixels changed during checks')
    C.require(all(C.sha(p) == h for p,h in data_bindings.items()), 'Input manifest/initial point cloud changed')
    C.require(all(C.sha(p) == h for p,h in result['temporary_configs'].items()), 'Engineering configuration changed')
    result['metadata_ply_and_temporary_configs_unchanged'] = True
    return result
