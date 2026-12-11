"""SHG identity, cold-start lineage and passive successful-state checks.

No Torch/Framework import or callback. Failed attempts retain their raw counters;
the successful-state validator must not be used to rewrite failure evidence.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re
import uuid

if __package__:
    from . import sh_entry_checks as legacy
else:
    import sh_entry_checks as legacy

ROOT = legacy.ROOT
RGB_GROUPS, NATIVE_OPTIONS = legacy.RGB_GROUPS, legacy.NATIVE_OPTIONS
require, sha, read_json, write_json = legacy.require, legacy.sha, legacy.read_json, legacy.write_json
file_record, source_hashes, finite_tensor = legacy.file_record, legacy.source_hashes, legacy.finite_tensor
POLICY = 'native_culled_exact_zero'
GUARD_KEYS = ('norm_failures', 'exact_zero_events', 'rejected_nonzero_events', 'probe_requests',
              'native_forward_attempts', 'native_forward_returns', 'native_probe_validations',
              'native_probe_gaussians', 'native_probe_instances', 'active_zero_rejections',
              'accepted_events', 'excluded_row_events', 'max_excluded_rows')


def entry_sources():
    return {name: sha(ROOT / name) for name in
            ('deployment/run_shg.py', 'deployment/shg_entry_checks.py', 'deployment/sh_entry_checks.py')}


def check_binding(binding, name):
    match = re.fullmatch(r'val_shg_(native_ir|(?:raw_bridge|conditional)_(?:rgb|ir|wrongtime))_s([01])', name)
    require(match is not None, 'Unregistered SHG arm name')
    arm, seed = match.groups()
    mode, supervision = arm.rsplit('_', 1)
    require(binding['schema'] == 'shg_training.launch_binding.v1' and binding['name'] == name,
            'Unknown launch binding or wrong arm')
    require(binding['mode'] == mode and binding['supervision'] == supervision and
            type(binding['seed']) is int and binding['seed'] == int(seed), 'Mode/supervision/seed differs')
    require(binding['thermal_weight'] == (0.0 if supervision == 'rgb' else .1) and
            binding['rgb_sh_direction_policy'] == POLICY, 'Thermal weight or explicit Guard policy differs')
    for stem in ('config', 'manifest', 'protocol'):
        require(sha(binding[stem+'_path']) == binding[stem+'_sha256'], stem+' binding changed')
    require(Path(binding['protocol_path']).resolve() == ROOT / 'reports/SH_GUARD_TRAINING_PROTOCOL.md',
            'Wrong formal protocol; draft/v1 cannot authorize SHG')
    require(Path(binding['config_path']).resolve() == ROOT / 'configs' / (name+'.yaml'), 'Wrong config path')
    require(binding['source_hashes'] == source_hashes(), 'Installed source binding differs')
    require(binding['entrypoint_sha256'] == sha(ROOT / 'deployment/run_shg.py') and
            binding['entry_sources'] == entry_sources(), 'Entry/dependency binding differs')


def check_guard_statistics(value):
    require(type(value) is dict and set(value) == {'schema', *GUARD_KEYS} and
            value['schema'] == 'sh_zero_direction_guard.statistics.v1' and
            all(type(value[key]) is int and value[key] >= 0 for key in GUARD_KEYS), 'Invalid Guard dictionary')
    equal = ('norm_failures', 'exact_zero_events', 'probe_requests', 'native_forward_attempts',
             'native_forward_returns', 'native_probe_validations', 'accepted_events')
    events = value['accepted_events']
    require(all(value[key] == events for key in equal) and value['rejected_nonzero_events'] == 0 and
            value['active_zero_rejections'] == 0, 'Incomplete/rejected Guard event in successful state')
    if events == 0:
        require(all(value[key] == 0 for key in GUARD_KEYS), 'Zero-event Guard dictionary has work')
    else:
        require(events <= value['excluded_row_events'] <= events*value['max_excluded_rows'] and
                1 <= value['max_excluded_rows'] <= value['excluded_row_events'] and
                value['native_probe_gaussians'] >= value['excluded_row_events'], 'Inconsistent Guard work counters')
    return copy.deepcopy(value)


def guard_progress(before, after):
    before, after = check_guard_statistics(before), check_guard_statistics(after)
    require(all(after[key] >= before[key] for key in GUARD_KEYS), 'Guard counters moved backwards')
    delta = {key: after[key]-before[key] for key in GUARD_KEYS if key != 'max_excluded_rows'}
    return {'schema': 'shg_training.guard_progress.v1', 'before': before, 'after': after,
            'additive_delta': delta, 'max_excluded_rows_at_start': before['max_excluded_rows'],
            'max_excluded_rows_at_end': after['max_excluded_rows'],
            'extra_native_sh0_forward_attempts': delta['native_forward_attempts'],
            'extra_native_sh0_forward_returns': delta['native_forward_returns']}


def check_renderer(renderer, binding):
    legacy.check_renderer(renderer, binding)
    require('RGB_SH_DIRECTION_POLICY' in vars(renderer) and renderer.RGB_SH_DIRECTION_POLICY == POLICY and
            binding['rgb_sh_direction_policy'] == POLICY and renderer._rgb_sh_direction_policy() == POLICY,
            'Missing or mismatched explicit renderer Guard policy')
    require('sh_direction_guard_statistics' in vars(renderer), 'Missing serialized Guard statistics')
    check_guard_statistics(renderer.sh_direction_guard_statistics)


def check_trainer(trainer, binding):
    legacy.check_trainer(trainer, binding)
    check_renderer(trainer.renderer, binding)


def check_optimizer(torch, trainer, binding, expected_step):
    check_trainer(trainer, binding)
    result = legacy.check_optimizer(torch, trainer, binding, expected_step)
    # Saved optimizer unpickling can produce scalar tensors before original
    # Recovery normalization. The unchanged helper checks their exact finite
    # value, rejects arbitrary Python floats, and reports integer step values.
    return dict(result, schema='shg_training.optimizer_state.v1')


def read_record(reference, report_dir):
    return legacy.read_record(reference, report_dir)


def verify_lineage(reference, report_dir, expected):
    records, seen, child_start, child_guard, root_id = [], set(), None, None, None
    while reference is not None:
        payload = read_record(reference, report_dir)
        lineage = payload['sh_lineage']
        require(payload['schema'] == 'shg_training.launch.v1' and
                lineage['schema'] == 'shg_training.lineage.v1', 'Unknown SHG launch/lineage schema')
        identifier = lineage['launch_id']
        require(identifier not in seen and Path(reference['path']).stem == identifier, 'Cyclic/misnamed launch')
        seen.add(identifier)
        root_id = lineage['root_id'] if root_id is None else root_id
        require(lineage['root_id'] == root_id, 'Cold-start root identity changed')
        for key in ('sh_mode', 'config_sha256', 'source_hashes', 'entrypoint_sha256', 'entry_sources', 'sh_launch_binding'):
            require(payload[key] == expected[key], 'Resume lineage changed '+key)
        start, guard = lineage['start_iteration'], check_guard_statistics(payload['guard_at_start'])
        require(type(start) is int and 0 <= start < 30000 and
                (child_start is None or start <= child_start), 'Nonmonotone/complete resume iterations')
        if child_guard is not None:
            guard_progress(guard, child_guard)
        records.append({'reference': reference, 'launch_id': identifier, 'start_iteration': start,
                        'initialization': lineage['initialization'], 'guard_at_start': guard})
        parent, checkpoint = lineage['parent_record'], lineage['resume_checkpoint']
        if lineage['initialization'] == 'dataset':
            require(parent is None and checkpoint is None and payload['resume'] is None and start == 0 and
                    identifier == root_id and guard['accepted_events'] == 0, 'Root was not fresh dataset initialization')
            break
        require(lineage['initialization'] == 'resume' and parent is not None and checkpoint is not None and start > 0,
                'Incomplete recovery ancestry')
        path = Path(checkpoint['path']).resolve()
        require(path.is_relative_to(ROOT / 'output') and path.suffix == '.resume' and
                str(path) == str(Path(payload['resume']).resolve()) and checkpoint['next_iteration'] == start,
                'Recovery path/iteration differs')
        require(file_record(path) == {key: checkpoint[key] for key in ('path', 'bytes', 'sha256')}, 'Recovery bytes changed')
        child_start, child_guard, reference = start, guard, parent
    require(records and records[-1]['initialization'] == 'dataset', 'Missing dataset cold-start root')
    return {'schema': 'shg_training.initialization.v1', 'root_from_dataset': True,
            'root_launch_id': root_id, 'current_launch_id': records[0]['launch_id'],
            'current_record': records[0]['reference'], 'segments': records,
            'resume_segment_count': sum(item['initialization'] == 'resume' for item in records)}


def register_segment(launch, report_dir, *, trainer, bundle=None, snapshot_path=None):
    require(report_dir.resolve().parent == ROOT / 'reports', 'Unexpected report directory')
    identifier = uuid.uuid4().hex
    parent = checkpoint = None
    start, root_id, initialization = 0, identifier, 'dataset'
    guard = check_guard_statistics(trainer.renderer.sh_direction_guard_statistics)
    if snapshot_path is not None:
        require(bundle is not None, 'Recovery bundle is required')
        previous = trainer.research_launch
        parent = previous['immutable_record']
        require(read_record(parent, report_dir) == {key: value for key, value in previous.items() if key != 'immutable_record'},
                'Restored launch differs from immutable record')
        ancestry = verify_lineage(parent, report_dir, launch)
        root_id, initialization, start = ancestry['root_launch_id'], 'resume', bundle['next_iteration']
        require(type(start) is int and 0 < start < 30000 and trainer.model.num_iterations_trained == start,
                'Recovery counter differs or already complete')
        guard_progress(previous['guard_at_start'], guard)
        checkpoint = dict(file_record(snapshot_path), next_iteration=start)
    else:
        require(bundle is None and launch['resume'] is None and trainer.model.num_iterations_trained == 0 and
                guard['accepted_events'] == 0, 'Fresh launch is not zero-counter dataset initialization')
    payload = dict(launch, schema='shg_training.launch.v1', guard_at_start=guard, sh_lineage={
        'schema': 'shg_training.lineage.v1', 'launch_id': identifier, 'root_id': root_id,
        'initialization': initialization, 'start_iteration': start, 'parent_record': parent,
        'resume_checkpoint': checkpoint})
    directory = report_dir / 'launches'
    directory.mkdir(exist_ok=True)
    destination = directory / (identifier+'.json')
    write_json(destination, payload)
    reference = {'path': str(destination), 'sha256': sha(destination)}
    result = dict(payload, immutable_record=reference)
    return result, verify_lineage(reference, report_dir, result)
