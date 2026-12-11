"""Immutable launch segments for a capacity trial's dataset-to-resume lineage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_record(reference, report_path):
    path = Path(reference['path']).resolve()
    require(path.parent == (report_path / 'launches').resolve(), 'Launch record escaped its experiment directory')
    require(path.is_file() and sha(path) == reference['sha256'], 'Immutable launch record changed or is missing')
    return json.loads(path.read_text(encoding='utf-8'))


def verify_lineage(reference, report_path, expected):
    """Read immutable records and actual resume bytes, without loading a model."""
    report_path = Path(report_path).resolve()
    records, seen, child_start, root_id = [], set(), None, None
    while reference is not None:
        payload = read_record(reference, report_path)
        lineage = payload['capacity_lineage']
        require(lineage['schema'] == 'capacity_training.lineage.v1', 'Unknown lineage schema')
        identifier = lineage['launch_id']
        require(identifier not in seen and Path(reference['path']).stem == identifier, 'Cyclic or misnamed launch record')
        seen.add(identifier)
        root_id = lineage['root_id'] if root_id is None else root_id
        require(lineage['root_id'] == root_id, 'Root launch identity changed')
        for key in ('capacity_mode', 'config_sha256', 'source_hashes', 'entrypoint_sha256', 'capacity_launch_binding'):
            require(payload[key] == expected[key], f'Resume lineage changed {key}')
        start = lineage['start_iteration']
        require(type(start) is int and start >= 0 and (child_start is None or start <= child_start),
                'Resume iterations are not monotone')
        records.append({'reference': reference, 'launch_id': identifier, 'start_iteration': start,
                        'initialization': lineage['initialization']})
        parent, checkpoint = lineage['parent_record'], lineage['resume_checkpoint']
        if lineage['initialization'] == 'dataset':
            require(parent is None and checkpoint is None and payload['resume'] is None and start == 0
                    and identifier == root_id, 'Lineage did not begin from dataset initialization')
            break
        require(lineage['initialization'] == 'resume' and parent is not None and checkpoint is not None,
                'Incomplete resume linkage')
        snapshot = Path(checkpoint['path']).resolve()
        require(snapshot.is_relative_to(ROOT / 'output') and snapshot.suffix == '.resume', 'Untrusted resume path')
        require(str(snapshot) == str(Path(payload['resume']).resolve()) and checkpoint['next_iteration'] == start,
                'Resume path/iteration differs')
        require(snapshot.stat().st_size == checkpoint['bytes'] and sha(snapshot) == checkpoint['sha256'],
                'Recorded resume bytes changed')
        child_start, reference = start, parent
    require(records and records[-1]['initialization'] == 'dataset', 'Missing dataset initialization root')
    return {'schema': 'capacity_training.initialization.v1', 'root_from_dataset': True,
            'root_launch_id': root_id, 'current_launch_id': records[0]['launch_id'],
            'current_record': records[0]['reference'], 'segments': records,
            'resume_segment_count': sum(item['initialization'] == 'resume' for item in records)}


def register_segment(launch, report_path, *, trainer, bundle=None, snapshot_path=None):
    report_path = Path(report_path).resolve()
    require(report_path.parent == ROOT / 'reports', 'Unexpected capacity report directory')
    require(launch['capacity_mode'] in ('screen', 'error', 'dark', 'rgb', 'wrong', 'ir'), 'Lineage is for enabled capacity trials')
    identifier = uuid.uuid4().hex  # OS randomness; does not consume training RNG.
    parent = checkpoint = None
    start, root_id, initialization = 0, identifier, 'dataset'
    if snapshot_path is not None:
        require(bundle is not None, 'Resume bundle is required')
        previous = trainer.research_launch
        parent = previous['immutable_record']
        previous_payload = read_record(parent, report_path)
        require(previous_payload == {key: value for key, value in previous.items() if key != 'immutable_record'},
                'Loaded trainer launch does not match its immutable record')
        ancestry = verify_lineage(parent, report_path, launch)
        root_id, initialization = ancestry['root_launch_id'], 'resume'
        start = bundle['next_iteration']
        require(type(start) is int and 0 <= start <= trainer.NUM_ITERATIONS
                and trainer.model.num_iterations_trained == start, 'Wrong restored iteration')
        path = Path(snapshot_path).resolve()
        require(path.is_relative_to(ROOT / 'output') and path.suffix == '.resume', 'Untrusted resume path')
        checkpoint = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path), 'next_iteration': start}
    else:
        require(bundle is None and launch['resume'] is None and trainer.model.num_iterations_trained == 0,
                'Fresh launch is not a new dataset initialization')
    payload = dict(launch)
    payload['capacity_lineage'] = {'schema': 'capacity_training.lineage.v1', 'launch_id': identifier,
            'root_id': root_id, 'initialization': initialization, 'start_iteration': start,
            'parent_record': parent, 'resume_checkpoint': checkpoint}
    directory = report_path / 'launches'
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f'{identifier}.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    reference = {'path': str(destination), 'sha256': sha(destination)}
    result = dict(payload, immutable_record=reference)
    return result, verify_lineage(reference, report_path, result)
