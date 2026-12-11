"""SH entry identity, immutable ancestry, and passive state checks.

No Framework/Torch import or training callback is installed by this module.
Tensor checks receive the already imported torch module from the caller.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]
RGB_GROUPS = ('spatial_means', 'temporal_means', 'sh_coefficients_0',
              'sh_coefficients_rest', 'opacities', 'spatial_scales',
              'temporal_scales', 'left_isoclinic_rotations', 'right_isoclinic_rotations')
NATIVE_OPTIONS = {'THERMAL_BATCH_MODE': 'first', 'THERMAL_DYNAMIC': False,
                  'THERMAL_PROJECT': False, 'MOMENT_MODE': 'native',
                  'CAPACITY_MODE': 'none', 'CAPACITY_COUNT_PLAN': None,
                  'CAPACITY_SEQUENCE': None, 'DENSIFICATION_SHAPE_MODE': 'raw',
                  'DENSIFICATION_SHAPE_AUDIT': False, 'GUIDANCE_MODE': 'none'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def source_hashes():
    names = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    require(bool(names), 'No tracked installed sources')
    return {name: sha(ROOT / name) for name in names}


def entry_sources():
    return {name: sha(ROOT / name) for name in
            ('deployment/run_sh.py', 'deployment/sh_entry_checks.py')}


def check_binding(binding, name):
    match = re.fullmatch(r'val_sh_(native_ir|(?:raw_bridge|conditional)_(?:rgb|ir|wrongtime))_s([01])', name)
    require(match is not None, 'Unregistered SH arm name')
    arm, seed = match.groups()
    mode, supervision = arm.rsplit('_', 1)
    require(binding['schema'] == 'sh_training.launch_binding.v1' and binding['name'] == name,
            'Unknown launch binding or wrong arm')
    require(binding['mode'] == mode and binding['supervision'] == supervision and
            type(binding['seed']) is int and binding['seed'] == int(seed), 'Mode/supervision/seed binding differs')
    require(binding['thermal_weight'] == (0.0 if supervision == 'rgb' else 0.1), 'Thermal weight differs')
    for stem in ('config', 'manifest', 'protocol'):
        require(sha(binding[stem + '_path']) == binding[stem + '_sha256'], f'{stem} binding changed')
    require('DRAFT' not in Path(binding['protocol_path']).name.upper(), 'Draft protocol cannot authorize training')
    require(Path(binding['config_path']).resolve() == ROOT / 'configs' / f'{name}.yaml', 'Wrong config path')
    require(binding['source_hashes'] == source_hashes(), 'Installed source binding differs')
    require(binding['entrypoint_sha256'] == sha(ROOT / 'deployment/run_sh.py') and
            binding['entry_sources'] == entry_sources(), 'Entry/dependency binding differs')


def check_renderer(renderer, binding):
    # Old pickle compatibility intentionally does not apply to registered trials.
    require('RGB_SH_MODE' in vars(renderer) and renderer.RGB_SH_MODE == binding['mode'],
            'Missing or mismatched explicit renderer SH mode')
    require(renderer._rgb_sh_mode() == binding['mode'], 'Renderer mode validator differs')
    require(renderer.SCALE_MODIFIER == 1.0 and renderer.RENDER_DIFFUSE is True and
            renderer.RENDER_SPECULAR is True, 'Renderer settings changed')


def check_training_options(options, binding):
    for key, expected in NATIVE_OPTIONS.items():
        actual = getattr(options, key)
        require(type(actual) is type(expected) and actual == expected, f'Unsupported intervention {key}')
    require(options.NUM_ITERATIONS == 30000 and options.BATCH_SIZE == 4 and
            options.MAX_GAUSSIANS == 1500000 and options.THERMAL_WEIGHT == binding['thermal_weight'],
            'Training duration/batch/cap/IR weight differs')
    require(options.RECOVERY_INTERVAL > 0, 'Final complete-state recovery is required')


def check_trainer(trainer, binding):
    check_training_options(trainer, binding)
    check_renderer(trainer.renderer, binding)
    require(trainer.model.model_name == binding['name'] and trainer.model.SH_DEGREE == 3,
            'Model identity/SH degree differs')
    require(trainer.renderer.model is trainer.model, 'Renderer/model alias differs')
    require(getattr(trainer, 'shape_topology_audit', None) is None and
            getattr(trainer, 'thermal_batch_audit', None) is None, 'Unexpected training audit intervention')
    output = Path(trainer.output_directory).resolve()
    require(output.is_relative_to(ROOT / 'output') and
            Path(trainer.model.output_directory).resolve() == output and
            Path(trainer.checkpoint_directory).resolve() == output / 'checkpoints', 'Output/checkpoint identity differs')


def finite_tensor(torch, tensor):
    # Bound temporary Boolean storage for large SH coefficient/moment arrays.
    return all(torch.isfinite(piece).all().item() for piece in tensor.detach().reshape(-1).split(1_000_000))


def check_optimizer(torch, trainer, binding, expected_step):
    check_trainer(trainer, binding)
    require(type(expected_step) is int and trainer.model.num_iterations_trained == expected_step,
            'Optimizer/model iteration differs')
    gaussians = trainer.model.gaussians
    optimizer = gaussians.optimizer
    require(optimizer is not None, 'Recovery lacks precleanup optimizer')
    expected = set(RGB_GROUPS) | ({'thermal_dc'} if binding['thermal_weight'] > 0 else set())
    names = [group['name'] for group in optimizer.param_groups]
    require(len(names) == len(expected) and set(names) == expected, 'Optimizer group set differs')
    counts = {}
    for group in optimizer.param_groups:
        name = group['name']
        require(len(group['params']) == 1, f'{name}: expected one Gaussian parameter')
        parameter = group['params'][0]
        attr = name if name == 'thermal_dc' else '_' + name
        require(parameter is getattr(gaussians, attr), f'{name}: parameter alias differs')
        require(parameter.numel() > 0 and finite_tensor(torch, parameter), f'{name}: nonfinite/empty parameter')
        state = optimizer.state.get(parameter, {})
        step = state.get('step')
        if isinstance(step, torch.Tensor):
            require(step.numel() == 1 and finite_tensor(torch, step), f'{name}: invalid step tensor')
            scalar = step.item()
            require(scalar == expected_step, f'{name}: Adam step tensor differs')
            step = int(scalar)  # torch Adam unpickling may produce a float32 scalar tensor.
        require(type(step) is int and step == expected_step, f'{name}: Adam step differs')
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = state.get(key)
            require(isinstance(moment, torch.Tensor) and moment.shape == parameter.shape and
                    moment.dtype == parameter.dtype and finite_tensor(torch, moment), f'{name}: invalid {key}')
        counts[name] = int(step)
    require(len(optimizer.state) == len(expected), 'Unexpected optimizer state entries')
    if expected_step == 30000:
        require(gaussians.active_sh_degree == 3 and gaussians.active_sh_bases == 16, 'Incomplete SH schedule')
    return {'schema': 'sh_training.optimizer_state.v1', 'group_steps': counts,
            'parameter_aliases_valid': True, 'parameters_and_moments_finite': True,
            'gaussians_before_cleanup': len(gaussians.spatial_means),
            'scope': 'saved complete-state snapshot; no independent per-step observation audit'}


def read_record(reference, report_dir):
    path = Path(reference['path']).resolve()
    require(path.parent == (report_dir / 'launches').resolve() and sha(path) == reference['sha256'],
            'Immutable launch record changed/escaped')
    return read_json(path)


def verify_lineage(reference, report_dir, expected):
    records, seen, child_start, root_id = [], set(), None, None
    while reference is not None:
        payload = read_record(reference, report_dir)
        lineage = payload['sh_lineage']
        require(payload['schema'] == 'sh_training.launch.v1' and
                lineage['schema'] == 'sh_training.lineage.v1', 'Unknown SH launch/lineage schema')
        identifier = lineage['launch_id']
        require(identifier not in seen and Path(reference['path']).stem == identifier, 'Cyclic/misnamed launch')
        seen.add(identifier)
        root_id = lineage['root_id'] if root_id is None else root_id
        require(lineage['root_id'] == root_id, 'Cold-start root identity changed')
        for key in ('sh_mode', 'config_sha256', 'source_hashes', 'entrypoint_sha256', 'entry_sources', 'sh_launch_binding'):
            require(payload[key] == expected[key], f'Resume lineage changed {key}')
        start = lineage['start_iteration']
        require(type(start) is int and 0 <= start <= 30000 and
                (child_start is None or start <= child_start), 'Nonmonotone resume iterations')
        records.append({'reference': reference, 'launch_id': identifier, 'start_iteration': start,
                        'initialization': lineage['initialization']})
        parent, checkpoint = lineage['parent_record'], lineage['resume_checkpoint']
        if lineage['initialization'] == 'dataset':
            require(parent is None and checkpoint is None and payload['resume'] is None and start == 0 and
                    identifier == root_id, 'Lineage did not begin from dataset initialization')
            break
        require(lineage['initialization'] == 'resume' and parent is not None and checkpoint is not None,
                'Incomplete recovery ancestry')
        path = Path(checkpoint['path']).resolve()
        require(path.is_relative_to(ROOT / 'output') and path.suffix == '.resume' and
                str(path) == str(Path(payload['resume']).resolve()) and checkpoint['next_iteration'] == start,
                'Recovery path/iteration differs')
        require(file_record(path) == {key: checkpoint[key] for key in ('path', 'bytes', 'sha256')},
                'Recorded recovery bytes changed')
        child_start, reference = start, parent
    require(records and records[-1]['initialization'] == 'dataset', 'Missing dataset cold-start root')
    return {'schema': 'sh_training.initialization.v1', 'root_from_dataset': True,
            'root_launch_id': root_id, 'current_launch_id': records[0]['launch_id'],
            'current_record': records[0]['reference'], 'segments': records,
            'resume_segment_count': sum(item['initialization'] == 'resume' for item in records)}


def register_segment(launch, report_dir, *, trainer, bundle=None, snapshot_path=None):
    require(report_dir.resolve().parent == ROOT / 'reports', 'Unexpected report directory')
    identifier = uuid.uuid4().hex  # OS randomness; leaves training RNG untouched.
    parent = checkpoint = None
    start, root_id, initialization = 0, identifier, 'dataset'
    if snapshot_path is not None:
        require(bundle is not None, 'Recovery bundle is required')
        previous = trainer.research_launch
        parent = previous['immutable_record']
        require(read_record(parent, report_dir) == {key: value for key, value in previous.items() if key != 'immutable_record'},
                'Restored launch differs from its immutable record')
        ancestry = verify_lineage(parent, report_dir, launch)
        root_id, initialization, start = ancestry['root_launch_id'], 'resume', bundle['next_iteration']
        require(type(start) is int and 0 < start <= 30000 and trainer.model.num_iterations_trained == start,
                'Recovery counter differs')
        checkpoint = dict(file_record(snapshot_path), next_iteration=start)
    else:
        require(bundle is None and launch['resume'] is None and trainer.model.num_iterations_trained == 0,
                'Fresh launch is not dataset initialization')
    payload = dict(launch, schema='sh_training.launch.v1', sh_lineage={
        'schema': 'sh_training.lineage.v1', 'launch_id': identifier, 'root_id': root_id,
        'initialization': initialization, 'start_iteration': start, 'parent_record': parent,
        'resume_checkpoint': checkpoint})
    directory = report_dir / 'launches'
    directory.mkdir(exist_ok=True)
    destination = directory / f'{identifier}.json'
    write_json(destination, payload)
    reference = {'path': str(destination), 'sha256': sha(destination)}
    result = dict(payload, immutable_record=reference)
    return result, verify_lineage(reference, report_dir, result)
