"""Explicit GPU worker for protocol12; prepared before source installation.

No CUDA, Torch, dataset or model import occurs until --gpu and the preceding
response/synthetic gates are verified. Every attempt is exclusive and retained.
"""
from __future__ import annotations

import argparse
import ast
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'src/Methods/FasterGS4D'
PROTOCOL = ROOT / 'reports/PROTOCOL_12_CAPACITY_TRAINING.md'
PLAN = ROOT / 'reports/CAPACITY_NATIVE_ENGINEERING_PLAN.md'
ARMS = ('screen', 'error', 'dark', 'rgb', 'wrong', 'ir')
REFERENCE_COMMIT = '8d8323e'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
sys.path.insert(0, str(ROOT / 'deployment'))
sys.path.insert(0, str(ROOT / 'prototypes'))
import check_moment_training as C
import capacity_budget as population_reference
import prepare_capacity_configs as config_prepare


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def check_prerequisites():
    complete = C.read_json(ROOT / 'reports/ir_target_response_completion.json')
    require(complete['all_states_complete'] and complete['actual_parent_exit_code'] == 0 and complete['session_id'] == 82181,
            'Phase11 actual completion required')
    synthetic = C.read_json(ROOT / 'reports/visibility_attribution_gpu_attempt1/result.json')
    process = C.read_json(ROOT / 'reports/visibility_attribution_gpu_attempt1_process.json')
    require(synthetic['all_passed'] and synthetic['gpu_requested'] and synthetic['bindings_unchanged'] and
            len(synthetic['cases']) == 5 and process['actual_exit_code'] == 0, 'Fixed native adjoint prerequisite missing')
    for name in ('CapacityTraining.py', 'CapacityOps.py', 'CapacitySampling.py', 'Model.py', 'Trainer.py'):
        subprocess.check_output(['git', 'ls-files', '--error-unmatch', str((METHOD / name).relative_to(ROOT))], cwd=ROOT)
    subprocess.check_output(['git', 'ls-files', '--error-unmatch', str(Path(__file__).resolve().relative_to(ROOT))], cwd=ROOT)
    require(subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'src', 'prototypes', str(PROTOCOL.relative_to(ROOT)),
                            str(PLAN.relative_to(ROOT))], cwd=ROOT).returncode == 0, 'Commit implementation/worker/plans before GPU execution')


def source_bindings():
    tracked = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    paths = [ROOT / name for name in tracked]
    paths += [Path(__file__), Path(C.__file__), Path(population_reference.__file__), Path(config_prepare.__file__),
              ROOT / 'deployment/prepare_moment_training.py', ROOT / 'deployment/moment_training_checks_gpu.py',
              ROOT / 'deployment/probe_optimizer_response.py', PROTOCOL, PLAN,
              ROOT / 'configs/val_ir_s0.yaml', ROOT / 'configs/val_shape_raw_ir_s0.yaml',
              ROOT / 'reports/ir_target_response_completion.json',
              ROOT / 'reports/visibility_attribution_gpu_attempt1/result.json',
              ROOT / 'reports/visibility_attribution_gpu_attempt1_process.json',
              ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json',
              ROOT / 'reports/capacity_sampling_cpu_attempt1/seed0.json',
              ROOT / 'reports/capacity_sampling_cpu_attempt1/seed1.json',
              ROOT / 'reports/phase05_wrongtime_mapping.json',
              ROOT / 'data/validation/alignment.json', ROOT / 'data/validation/points3d.ply']
    return {str(path.resolve()): C.sha(path) for path in paths}


def optimizer_tree(g):
    # References are hashed directly, avoiding full GPU copies during the large
    # read-only adjoint check. No defaultdict lookup creates missing Adam state.
    return {group['name']: {'parameter': group['params'][0], 'gradient': group['params'][0].grad,
        'state': g.optimizer.state.get(group['params'][0], {}),
        'group': {key: value for key, value in group.items() if key != 'params'}} for group in g.optimizer.param_groups}


def gaussian_signature(g):
    return W.digest({'optimizer': optimizer_tree(g), 'density': g._densification_info,
        'capacity': getattr(g, '_capacity_scores', None), 'sh': [g.active_sh_degree, g.active_sh_bases],
        'extent': g.training_cameras_extent, 'percent_dense': g.percent_dense})


def trainer_signature(t):
    sampler = t.train_sampler.id_sampler
    return W.digest({'gaussians': gaussian_signature(t.model.gaussians), 'model': t.model.state_dict(),
        'iteration': t.model.num_iterations_trained, 'model_modes': {name: m.training for name, m in t.model.named_modules()},
        'loss': t.loss.state_dict(), 'loss_modes': {name: m.training for name, m in t.loss.named_modules()},
        'sampler': [sampler.current_id, sampler.indices, sampler.num_elements, getattr(sampler, 'sequence_sha256', None)],
        'sampler_mode': t.train_sampler.mode, 'mode': getattr(t, 'CAPACITY_MODE', 'none'),
        'maps': getattr(t, 'capacity_maps', None), 'audit': getattr(t, 'capacity_audit', None),
        'targets': getattr(t, 'capacity_targets', None), 'counts': getattr(t, 'capacity_counts', None),
        'prefix': getattr(t, 'capacity_budget_prefix', None),
        'input_paths': [getattr(t, 'CAPACITY_COUNT_PLAN', None), getattr(t, 'CAPACITY_SEQUENCE', None)]})


def identity_signature(g):
    return [(group['name'], id(p := group['params'][0]), p.data_ptr(), id(p.grad) if p.grad is not None else None,
             tuple((key, id(value), value.data_ptr()) for key, value in g.optimizer.state.get(p, {}).items() if torch.is_tensor(value)))
            for group in g.optimizer.param_groups]


def check_support_cache(t, dataset, manifest, arm):
    """Check target content and arm wiring independently of the cached maps.

    support() itself is intentionally the registered reused operator; this is
    not a second mathematical implementation of Sobel/top-quintile selection.
    Wrong-row lookup is derived from filenames, not the adapter's assignment.
    """
    from PIL import Image
    from Methods.FasterGS4D.StructureGuidance import support
    lookup = {Path(row['thermal']).name: i for i, row in enumerate(manifest['train'])}
    assigned = []
    for frame in manifest['train']:
        prefix, index = Path(frame['thermal']).stem.rsplit('_', 1)
        assigned.append(lookup[prefix + '_' + f'{(int(index) + 368) % 736:04d}' + '.png'])
    expected_assignment = assigned if arm == 'wrong' else list(range(644))
    require(t.capacity_audit['support_assignment'] == expected_assignment, 'Capacity support assignment differs from original-ID rule')
    signatures = {}
    with torch.no_grad():
        for i, view in enumerate(dataset.train()):
            with Image.open(manifest['train'][i]['thermal']) as im:
                pixels = np.asarray(im.convert('RGB')).copy()
            paired = torch.from_numpy(pixels).permute(2, 0, 1)
            require(C.bits(paired, t.thermal_targets[i].cpu()), 'Optimizer IR target cache is not the original correct PNG')
            y = (view.rgb * view.rgb.new_tensor([.2126, .7152, .0722])[:, None, None]).sum(0, keepdim=True)
            dark = (1. - y / .2).clamp(0., 1.)
            if arm in ('screen', 'error'):
                expected = torch.zeros_like(dark)
            elif arm == 'dark':
                expected = dark
            elif arm == 'rgb':
                expected = dark * support(view.rgb)
            else:
                expected = dark * support(t.thermal_targets[assigned[i] if arm == 'wrong' else i].to(view.rgb).div(255.))
            require(C.bits(expected.cpu(), t.capacity_maps[i]), 'Capacity support content differs from the registered arm')
            signatures[str(i)] = W.digest(paired)
    return {'all_passed': True, 'rows_checked': 644, 'optimizer_targets_all_correct_pngs': True,
            'support_content_exact': True, 'assignment_from_original_filename_rule': expected_assignment,
            'correct_ir_target_cache_sha256': signatures,
            'scope': 'independent target/assignment wiring check, using the registered support() definition'}


@contextmanager
def observe_renderer(renderer, observations):
    # Patch the class, not an instance: a local closure attached to the renderer
    # would invalidate the real end-of-loop complete-state serialization.
    cls, original = type(renderer), type(renderer).render_image_training
    def observed(self, *args, **kwargs):
        view = kwargs.get('view', args[0] if args else None)
        thermal = bool(kwargs.get('thermal', args[3] if len(args) > 3 else False))
        density = kwargs.get('update_densification_info', args[1] if len(args) > 1 else None)
        observations.append({'kind': 'ir' if thermal else 'rgb', 'frame': int(view.frame_idx), 'density': bool(density)})
        return original(self, *args, **kwargs)
    cls.render_image_training = observed
    try:
        yield
    finally:
        cls.render_image_training = original


@contextmanager
def check_first_auxiliary(ops, t, record):
    original = ops.visibility_adjoint
    def checked(g, view, maps):
        if record:
            return original(g, view, maps)
        before, identities, rng = trainer_signature(t), identity_signature(g), B.cpu_clone(B.get_rng())
        input_hash = W.digest(maps)
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = original(g, view, maps)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        require(trainer_signature(t) == before and identity_signature(g) == identities and C.identities(g),
                'Actual auxiliary changed model/gradient/Adam/cache/aliases')
        require(W.digest(B.get_rng()) == W.digest(rng) and W.digest(maps) == input_hash, 'Auxiliary changed RNG or upstream input')
        require(not value.requires_grad and value.shape == (len(g._spatial_means), 3), 'Bad detached auxiliary output')
        record.update(all_passed=True, state_sha256_before=before, state_sha256_after=trainer_signature(t),
                      frame_idx=int(view.frame_idx), upstream_sha256=input_hash, result_sha256=W.digest(value),
                      seconds_for_auxiliary_only=seconds, parameter_grad_adam_density_rng_unchanged=True)
        return value
    ops.visibility_adjoint = checked
    try:
        yield
    finally:
        ops.visibility_adjoint = original


def copy_gaussians(g, count=8):
    result = copy.deepcopy(g)
    for state in result.optimizer.state.values():
        if torch.is_tensor(state.get('step')):
            state['step'] = int(state['step'].item())
    with torch.no_grad():
        result.prune(torch.arange(len(result._spatial_means), device='cuda') >= count)
    require(C.identities(result), 'Isolated copy broke optimizer aliases')
    return result


def fixture(g):
    with torch.no_grad():
        extent = g.training_cameras_extent
        g._spatial_scales.fill_(math_log(.005 * extent))
        for index, scale in enumerate((.005, .02, .12, .2)):
            g._spatial_scales[index].fill_(math_log(scale * extent))
        g._temporal_scales.fill_(math_log(.2))
        g._spatial_means.copy_(torch.arange(24, dtype=torch.float32, device='cuda').reshape(8, 3) * .01)
        g._temporal_means.copy_(torch.arange(8, dtype=torch.float32, device='cuda')[:, None] * .1)
        for rotation in (g._left_isoclinic_rotations, g._right_isoclinic_rotations):
            rotation.zero_(); rotation[:, 0] = 1
        g._left_isoclinic_rotations[5].zero_(); g._right_isoclinic_rotations[6].zero_()
        g._opacities.zero_(); g._opacities[4] = -10
        g.reset_densification_info(); g._densification_info[0].fill_(1)
        g._densification_info[1].fill_(.0004)
        g._capacity_scores = None


def math_log(value):
    import math
    return math.log(value)


def old_methods():
    import Methods.FasterGS4D.Model as model_module
    text = subprocess.check_output(['git', 'show', REFERENCE_COMMIT + ':src/Methods/FasterGS4D/Model.py'], cwd=ROOT, text=True)
    cls = next(node for node in ast.parse(text).body if isinstance(node, ast.ClassDef) and node.name == 'Gaussians')
    nodes = [copy.deepcopy(node) for node in cls.body if isinstance(node, ast.FunctionDef) and
             node.name in ('adaptive_density_control', 'prune', 'sort')]
    require(len(nodes) == 3 and not any(node.decorator_list for node in nodes), 'Unexpected raw reference methods')
    namespace = dict(vars(model_module))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<frozen-old-raw>', 'exec'), namespace)
    return namespace, hashlib.sha256(text.encode()).hexdigest()


def topology_checks(t, ops):
    saved_rng, original = B.cpu_clone(B.get_rng()), trainer_signature(t)
    methods, reference_sha = old_methods()
    result = {'all_passed': False, 'reference_git_commit': REFERENCE_COMMIT, 'reference_source_sha256': reference_sha, 'cases': []}
    try:
        current = copy_gaussians(t.model.gaussians); fixture(current)
        reference = copy_gaussians(current)
        reference.prune = MethodType(methods['prune'], reference)
        initial_rng = B.cpu_clone(B.get_rng())
        with torch.no_grad():
            methods['adaptive_density_control'](reference, .0002, .005, True)
            reference_rng = B.cpu_clone(B.get_rng()); B.put_rng(initial_rng)
            current.adaptive_density_control(.0002, .005, True)
        require(C.tree_equal(C.optimizer_snapshot(current.optimizer), C.optimizer_snapshot(reference.optimizer)) and
                C.tree_equal(current._densification_info, reference._densification_info), 'Disabled capacity changed old raw behavior')
        require(W.digest(B.get_rng()) == W.digest(reference_rng), 'Disabled capacity changed raw RNG consumption')
        result['disabled_raw_reference_exact'] = True
        for target in (0, 2, 3, 4, 5, 6):
            g = copy_gaussians(t.model.gaussians); fixture(g)
            alive, small = ops.native_survival_and_size(g, True)
            require(alive.tolist() == [True, True, False, False, False, False, False, True], 'Fixed survival fixture differs')
            score = torch.tensor([2., 4., 100., 90., 80., 70., 60., 3.], device='cuda')
            screen = torch.arange(8, dtype=torch.float32, device='cuda')
            chosen = ops.select_population(alive, small, score, screen, g._opacities.flatten(), target)
            expected = population_reference.select_population(alive.tolist(), small.tolist(), score.tolist(), screen.tolist(),
                                                              g._opacities.flatten().tolist(), target)
            require(torch.nonzero(chosen['selected_mask']).flatten().tolist() == expected['selected'] and
                    torch.nonzero(chosen['extra_prune_mask']).flatten().tolist() == expected['extra_prune'], 'GPU selection differs from CPU oracle')
            reference = copy_gaussians(g); reference.prune = MethodType(methods['prune'], reference)
            reference._densification_info[1].copy_(chosen['selected_mask'].float() * .0004)
            initial_rng = B.cpu_clone(B.get_rng())
            with torch.no_grad():
                methods['adaptive_density_control'](reference, .0002, .005, True)
                if chosen['extra_prune_count']:
                    reference.prune(chosen['extra_prune_mask'][alive])
                reference_rng = B.cpu_clone(B.get_rng()); B.put_rng(initial_rng)
                before = C.optimizer_snapshot(g.optimizer)
                event = {}
                g.adaptive_density_control(.0002, .005, True, audit_event=event,
                    selection_mask=chosen['selected_mask'], additional_prune_mask=chosen['extra_prune_mask'])
            require(len(g._spatial_means) == target and C.identities(g), 'Native controlled target/aliases failed')
            require(C.tree_equal(C.optimizer_snapshot(g.optimizer), C.optimizer_snapshot(reference.optimizer)), 'Controlled native state differs from selected old raw reference')
            require(W.digest(B.get_rng()) == W.digest(reference_rng), 'Controlled split RNG differs from native reference')
            children = chosen['clone_count'] + 2 * chosen['split_parent_count']
            for group in g.optimizer.param_groups:
                p = group['params'][0]; state = g.optimizer.state[p]
                require(type(state['step']) is int and state['step'] == before[group['name']]['state']['step'], 'Topology changed group step')
                if children:
                    require(all(not bool(state[key][-children:].any()) for key in ('exp_avg', 'exp_avg_sq')), 'Child moments are not zero')
            result['cases'].append({'target': target, 'selected': expected['selected'], 'extra_prune': expected['extra_prune'],
                                    'native_event': event, 'state_and_rng_exact': True})
        g = copy_gaussians(t.model.gaussians); fixture(g)
        alive, small = ops.native_survival_and_size(g, True)
        rejected = False
        try:
            ops.select_population(alive, small, torch.ones(8, device='cuda'), torch.ones(8, device='cuda'), g._opacities.flatten(), 7)
        except ValueError:
            rejected = True
        require(rejected, 'Unreachable population target was accepted')
        g = copy_gaussians(t.model.gaussians); fixture(g)
        with torch.no_grad():
            g._temporal_means.copy_(torch.tensor([5., 7., 0., 6., 1., 4., 2., 3.], device='cuda')[:, None] * .1)
            g._capacity_scores = torch.arange(24, dtype=torch.float32, device='cuda').reshape(8, 3)
            before = C.optimizer_snapshot(g.optimizer)
            density, cache = g._densification_info.clone(), g._capacity_scores.clone()
            expected_order = torch.tensor([2, 4, 6, 7, 5, 0, 3, 1], device='cuda')
            g.apply_morton_ordering()
            for group in g.optimizer.param_groups:
                name, p = group['name'], group['params'][0]
                require(C.bits(p, before[name]['parameter'][expected_order]), 'Morton parameter row identity differs')
                require(all(C.bits(g.optimizer.state[p][key], before[name]['state'][key][expected_order]) for key in ('exp_avg', 'exp_avg_sq')), 'Morton moment identity differs')
            require(C.bits(g._capacity_scores, cache[expected_order]) and C.bits(g._densification_info, density[:, expected_order]), 'Morton cache identity differs')
            before_reset = C.optimizer_snapshot(g.optimizer); cache = g._capacity_scores.clone()
            pointer, object_id = g._opacities.data_ptr(), id(g._opacities)
            g.reset_opacities()
            require(id(g._opacities) == object_id and g._opacities.data_ptr() != pointer, 'Reset parameter object/storage semantics changed')
            after_reset = C.optimizer_snapshot(g.optimizer)
            for name in before_reset:
                if name != 'opacities':
                    require(C.tree_equal(before_reset[name], after_reset[name]), 'Opacity reset changed another group')
            require(C.bits(g._opacities, before_reset['opacities']['parameter'].clamp_max(-4.595119953155518)) and
                    C.bits(g._capacity_scores, cache), 'Opacity reset values/cache differ')
            require(all(not bool(after_reset['opacities']['state'][key].any()) for key in ('exp_avg', 'exp_avg_sq')) and
                    after_reset['opacities']['state']['step'] == before_reset['opacities']['state']['step'], 'Opacity reset moment/step semantics differ')
        result.update(all_passed=True, unreachable_rejected=True, actual_morton_row_identity=True, actual_opacity_reset_semantics=True)
    finally:
        B.put_rng(saved_rng)
        require(trainer_signature(t) == original, 'Isolated native tests changed the actual trainer')
    return result


def recovery_check(t, dataset, recovery):
    path = t.checkpoint_directory / 'recovery_00000601.resume'
    require(path.is_file(), 'Actual end-of-loop pre-cleanup recovery missing')
    original = trainer_signature(t)
    rng = B.cpu_clone(B.get_rng())
    bundle = torch.load(path, weights_only=False)
    restored = recovery.prepare_restored_trainer(bundle)
    require(bundle['next_iteration'] == 601 and restored.NUM_ITERATIONS == 601 and trainer_signature(restored) == original,
            'Complete serialized capacity state changed')
    require(C.identities(restored.model.gaussians) and all(type(s['step']) is int for s in restored.model.gaussians.optimizer.state.values()),
            'Recovered native Adam aliases/steps invalid')
    require(W.digest({'python': bundle['rng_python'], 'numpy': bundle['rng_numpy'], 'cpu': bundle['rng_torch'], 'cuda': bundle['rng_cuda']}) == W.digest(rng),
            'Saved RNG differs from the completed iteration')
    def preview(trainer):
        cursor = trainer.train_sampler.id_sampler.current_id
        recovery.restore_rng(bundle)
        try:
            return {'views': [int(trainer.train_sampler.get(dataset)['view'].frame_idx) for _ in range(4)],
                    'python': random.random(), 'numpy': np.random.rand(5),
                    'cpu': torch.rand(5, device='cpu'), 'cuda': torch.rand(5, device='cuda')}
        finally:
            trainer.train_sampler.id_sampler.current_id = cursor
    left, right = preview(t), preview(restored)
    require(W.digest(left) == W.digest(right), 'Next view/RNG preview differs after recovery')
    require(left['views'] == list(t.train_sampler.id_sampler.indices[2404:2408]), 'Recovered view stream changed')
    B.put_rng(rng)
    require(trainer_signature(t) == original and trainer_signature(restored) == original, 'Recovery preview changed state')
    return {'all_passed': True, 'path': str(path), 'sha256': C.sha(path), 'state_signature': original,
            'next_views': left['views'], 'cursor': 2404, 'same_process_full_deserialization': True,
            'limits': 'No continuation beyond the 601-step engineering configuration; no cross-process future CUDA determinism claim'}


def run_gpu(out, result):
    global torch, np, W, B
    C.cpu_runtime(); torch, np = C.torch, C.np
    W = C.load_file('_capacity_lifecycle_reused', ROOT / 'deployment/moment_training_checks_gpu.py')
    W.C, W.torch, W.np = C, torch, np
    B = C.load_file('_capacity_state_reused', ROOT / 'deployment/probe_optimizer_response.py')
    B.torch, B.np = torch, np
    import yaml
    sys.path.insert(0, str(ROOT / 'src'))
    os.environ['PATH'] = str(Path(sys.prefix) / 'Library/bin') + os.pathsep + os.environ.get('PATH', '')
    import Framework
    from Implementations import Datasets, Methods
    base = yaml.safe_load((ROOT / 'configs/val_ir_s0.yaml').read_text(encoding='utf-8'))
    manifest_path = ROOT / 'data/validation/alignment.json'
    manifest, loaded = C.read_json(manifest_path), {}
    runtime = ROOT / '.runtime/capacity_engineering' / out.name
    require(not runtime.exists(), 'Engineering runtime directory already exists')
    require(subprocess.run(['git', 'check-ignore', '--quiet', str(runtime)], cwd=ROOT).returncode == 0, 'Recovery runtime must be Git ignored')
    runtime.mkdir(parents=True)
    (out / 'configs').mkdir()
    result.update(modes=[], input_image_sha256=loaded, runtime_directory=str(runtime), temporary_config_sha256={})
    for arm in ARMS:
        config = config_prepare.config(0, arm, base)
        config['TRAINING'].update(MODEL_NAME='engineering_capacity_' + arm, NUM_ITERATIONS=601)
        config['TRAINING']['BACKUP']['FINAL_CHECKPOINT'] = False
        path = out / 'configs' / f'{arm}.yaml'
        with path.open('x', encoding='utf-8') as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        result['temporary_config_sha256'][str(path)] = C.sha(path)
        Framework.setup(config_path=path, require_custom_config=True)
        Framework.Directories.OUTPUT_DIR = runtime / 'models'
        Methods.import_method('FasterGS4D')
        from Methods.FasterGS4D import CapacityTraining as capacity, CapacityOps as ops, Recovery as recovery
        native = {str(Path(module.__file__).resolve()): C.sha(module.__file__) for name, module in list(sys.modules.items())
                  if getattr(module, '__file__', None) and Path(module.__file__).suffix.lower() == '.pyd'
                  and any(word in name.lower() for word in ('fastergs', 'morton', 'knn', 'ssim'))}
        require(any('fastergs' in name.lower() and digest == NATIVE_SHA for name, digest in native.items()), 'Installed native binary differs')
        result['bindings'].update(native)
        dataset = Datasets.get_dataset('DTGAligned', Framework.config.DATASET.PATH)
        require(dataset.point_cloud.n_points == 14316, 'Engineering initial PLY was reduced or changed')
        item = {'arm': arm, 'all_passed': False, 'actual_iterations': 0, 'callback_events': [], 'first_auxiliary': {},
                'rgb_observations': 0, 'correct_ir_observations': 0, 'first_eight_steps': []}
        result['modes'].append(item)
        started = time.perf_counter()
        with W.image_boundary(manifest, manifest_path.parent, Path(base['TRAINING']['THERMAL_ROOT']), loaded):
            trainer = Methods.get_training_instance('FasterGS4D')
            trainer.research_launch = {'kind': 'capacity_engineering', 'git_commit': result['git_commit']}
            require(not trainer.loss.activate_logging and not trainer.RUN_VALIDATION, 'Quality logging/validation active in engineering')
            # Sequential training-only prefetch preserves path instrumentation.
            # Actual Trainer callbacks/iteration bodies execute below; the host
            # loop follows BaseTrainer callback selection via the reused helper.
            for view in dataset.train():
                view._rgb.prefetch(True)
            trainer.create_sampler(0, dataset); trainer.setup_gaussians(0, dataset)
            item['support_wiring'] = check_support_cache(trainer, dataset, manifest, arm)
            observations, sequence = [], hashlib.sha256()
            with observe_renderer(trainer.renderer, observations), check_first_auxiliary(ops, trainer, item['first_auxiliary']):
                for iteration in range(601):
                    observations.clear()
                    W.execute_iteration(trainer, dataset, iteration, item['callback_events'])
                    trainer.save_recovery()
                    rows = list(trainer.train_sampler.id_sampler.indices[iteration * 4:(iteration + 1) * 4])
                    expected = [{'kind': 'rgb', 'frame': rows[0], 'density': True}, {'kind': 'ir', 'frame': rows[0], 'density': False}]
                    expected += [{'kind': 'rgb', 'frame': row, 'density': True} for row in rows[1:]]
                    require(observations == expected, 'Actual renderer task/frame/density sequence differs')
                    sequence.update(json.dumps([iteration, observations], sort_keys=True).encode())
                    item['rgb_observations'] += 4; item['correct_ir_observations'] += 1
                    item['actual_iterations'] = iteration + 1
                    if iteration < 8:
                        item['first_eight_steps'].append(copy.deepcopy(observations))
                    if iteration % 100 == 0:
                        print(f'CAPACITY_ENGINEERING {arm} iteration {iteration} N={len(trainer.model.gaussians._spatial_means)}', flush=True)
            audit = trainer.capacity_audit
            require(audit['completed_steps'] == 601 and audit['gaussian_steps'] == 8603223 and audit['auxiliary_calls'] == 601,
                    'Real lifecycle population/auxiliary budget differs')
            require(len(audit['density_events']) == 1 and audit['density_events'][0]['iteration'] == 600 and
                    audit['density_events'][0]['N_after'] == 13623, 'Real density callback/target missing')
            require(item['rgb_observations'] == audit['rgb_observations'] == 2404 and
                    item['correct_ir_observations'] == audit['correct_ir_observations'] == 601, 'Independent observation count differs')
            require(any(event['actual_iteration'] == 600 and 'densify' in event['callbacks'] for event in item['callback_events']),
                    'Actual iteration600 did not dispatch density callback')
            require(C.identities(trainer.model.gaussians) and C.no_hooks(trainer.model.gaussians.optimizer), 'Native aliases/hooks invalid')
            if arm == 'screen':
                item['native_topology_checks'] = topology_checks(trainer, ops)
            item['recovery'] = recovery_check(trainer, dataset, recovery)
            item['sequence_sha256'] = sequence.hexdigest()
            item['pre_cleanup_signature'] = trainer_signature(trainer)
            require(all(bool(torch.isfinite(p).all()) for p in trainer.model.parameters()), 'Nonfinite trained parameters')
            trainer.finalize(601, dataset)
            require(trainer.capacity_audit['complete'] and trainer.model.gaussians.optimizer is None and trainer.model.gaussians._capacity_scores is None,
                    'Final cleanup/audit did not complete')
            item.update(all_passed=True, audit=copy.deepcopy(trainer.capacity_audit),
                        seconds_including_engineering_checks=time.perf_counter() - started)
            write(out / f'{arm}_receipt.json', item)
        del trainer, dataset
        gc.collect(); torch.cuda.empty_cache()
    require(len({item['sequence_sha256'] for item in result['modes']}) == 1, 'Arm view/observation sequences differ')
    expected_paths = {str(Path(frame[kind]).resolve()) for frame in manifest['train'] for kind in ('rgb', 'thermal')}
    require(set(loaded) == expected_paths, 'Engineering image reads differ from all optimization RGB/IR paths')
    result['full_scale'] = full_scale_check(out, result, Framework, Datasets, Methods, ops, recovery, manifest, base)
    require(all(C.sha(path) == digest for mapping in (loaded, result['temporary_config_sha256']) for path, digest in mapping.items()),
            'Engineering input image/config changed')
    result.update(all_native_checks_passed=True, actual_modes=list(ARMS), source_images_unchanged=True,
                  cuda_initialized=torch.cuda.is_initialized(), torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  loop_scope='601 actual Trainer callback iterations per arm, with sequential train-only prefetch and explicit finalization; not BaseTrainer.run host loop')


def full_scale_check(out, result, Framework, Datasets, Methods, ops, recovery, manifest, base):
    inventory = C.read_json(ROOT / 'reports/ir_target_response_input_inventory.json')['files'][0]
    snapshot = Path(inventory['path'])
    require(inventory['sha256'] == '1d16dcac0dc42f5fd85585756098edf49a7bef7f0bcc2c660e38fb855c491b90' and C.sha(snapshot) == inventory['sha256'],
            'Fixed C15 full-scale input differs')
    result['bindings'][str(snapshot)] = inventory['sha256']
    result['bindings'][str(ROOT / 'reports/ir_target_response_input_inventory.json')] = C.sha(ROOT / 'reports/ir_target_response_input_inventory.json')
    Framework.setup(config_path=ROOT / 'configs/val_shape_raw_ir_s0.yaml', require_custom_config=True)
    dataset = Datasets.get_dataset('DTGAligned', Framework.config.DATASET.PATH)
    dataset.data['train'] = dataset.data['train'][:1]
    dataset.data['test'], dataset.data['val'] = [], []
    loaded = {}
    with W.image_boundary(manifest, ROOT / 'data/validation', Path(base['TRAINING']['THERMAL_ROOT']), loaded):
        bundle = torch.load(snapshot, weights_only=False)
        trainer = recovery.prepare_restored_trainer(bundle)
        require(trainer.model.num_iterations_trained == 15000 and C.identities(trainer.model.gaussians), 'Unexpected C15 state')
        view = dataset.train()[0]; view._rgb.prefetch(True)
        from PIL import Image
        with Image.open(manifest['train'][0]['thermal']) as im:
            pixels = np.asarray(im.convert('RGB')).copy()
        ir = torch.from_numpy(pixels).permute(2, 0, 1)
        require(C.bits(ir, trainer.thermal_targets[0].cpu()), 'Fixed train-row0 IR cache differs from actual PNG')
        recovery.restore_rng(bundle)
        initial, identities, rng = trainer_signature(trainer), identity_signature(trainer.model.gaussians), B.cpu_clone(B.get_rng())
        with torch.no_grad():
            prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
            from Methods.FasterGS4D.StructureGuidance import support
            luminance = (view.rgb * view.rgb.new_tensor([.2126, .7152, .0722])[:, None, None]).sum(0, keepdim=True)
            u = (1. - luminance / .2).clamp(0., 1.) * support(ir.to(view.rgb).div(255.))
            maps = ops.attribution_pixel_maps(prediction, view.rgb, u)
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        allocated_before = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        values = ops.visibility_adjoint(trainer.model.gaussians, view, maps)
        torch.cuda.synchronize()
        seconds, peak = time.perf_counter() - start, torch.cuda.max_memory_allocated()
        require(trainer_signature(trainer) == initial and identity_signature(trainer.model.gaussians) == identities and
                W.digest(B.get_rng()) == W.digest(rng), 'Large auxiliary/RGB read modified the fixed state or RNG')
        require(set(loaded) == {str(Path(manifest['train'][0][key]).resolve()) for key in ('rgb', 'thermal')}, 'Full-scale check read other rows')
        arrays = out / 'full_scale_arrays.npz'
        with arrays.open('xb') as stream:
            np.savez_compressed(stream, values=values.cpu().numpy(), maps=maps.cpu().numpy(), prediction=prediction.cpu().numpy())
        record = {'all_passed': True, 'snapshot': str(snapshot), 'snapshot_sha256': inventory['sha256'], 'training_row': 0,
            'N': len(trainer.model.gaussians._spatial_means), 'output_shape': list(values.shape), 'input_image_sha256': loaded,
            'state_signature_before_after': initial, 'state_grad_adam_rng_unchanged': True,
            'seconds_auxiliary_only': seconds, 'allocated_before_bytes': allocated_before, 'peak_allocated_bytes': peak,
            'raw_arrays': str(arrays), 'raw_arrays_sha256': C.sha(arrays),
            'quality_evaluated': False, 'new_model_saved': False,
            'scope': 'old fixed C15 parameters with new auxiliary operator; not a reproduction of its historical training source'}
    require(C.sha(snapshot) == inventory['sha256'] and all(C.sha(p) == h for p, h in loaded.items()), 'Full-scale protected input changed')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output/overwrite')
    out.mkdir(parents=True)
    result = {'schema': 'capacity.native_engineering.v1', 'all_passed': False, 'gpu_requested': True,
              'quality_evaluated': False, 'long_training_activated': False, 'bindings': {},
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    started = time.perf_counter()
    try:
        check_prerequisites()
        result['bindings'] = source_bindings()
        run_gpu(out, result)
        require(all(C.sha(p) == h for p, h in result['bindings'].items()), 'Engineering source/dependency/input changed')
        result.update(all_passed=True, bindings_unchanged=True)
    except BaseException as error:
        result['error'] = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
        result['bindings_unchanged'] = bool(result['bindings']) and all(Path(p).is_file() and C.sha(p) == h for p, h in result['bindings'].items())
    finally:
        result['elapsed_seconds'] = time.perf_counter() - started
        write(out / 'result.json', result)
    print(json.dumps({'all_passed': result['all_passed'], 'out': str(out), 'error': result.get('error', {}).get('message')}), flush=True)
    return 0 if result['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
