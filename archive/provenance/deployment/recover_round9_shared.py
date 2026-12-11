"""Preserve and recover the interrupted R9 shared-opacity arm without changing training."""
import argparse
import gc
import hashlib
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
ORIGINAL_NAME = 'round9_unit_shared_s0'
SEGMENT_NAME = 'round9_unit_shared_resume15000_s0'
ORIGINAL = REPORTS / ORIGINAL_NAME
SEGMENT = REPORTS / SEGMENT_NAME
ARCHIVE = ORIGINAL / 'recovery_before_shared_20261106'
AUDIT = REPORTS / 'round9_shared_resume_checkpoint_audit_20261106.json'
RECORD = ORIGINAL / 'recovery_shared_20261106.json'
FULL_TRACE_SHA256 = 'baa2bbc09b64ec3814170821411f18020e4ea5e56f276fdabdd9284d09371387'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def sources(protocol):
    assert len(protocol['source_sha256']) == 11
    assert len(protocol['training_indices']) == 640 and len(protocol['validation_indices']) == 96
    assert not set(protocol['training_indices']) & set(protocol['validation_indices'])
    assert not protocol['official_test_used']
    for path, expected in protocol['source_sha256'].items():
        assert sha(ROOT / path) == expected, path


def check_tensors(value):
    if torch.is_tensor(value):
        assert value.device.type == 'cpu' and torch.isfinite(value).all()
        return 1
    if isinstance(value, dict):
        return sum(check_tensors(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(check_tensors(v) for v in value)
    return 0


def audit_checkpoint(path, expected_step, protocol):
    before = path.stat()
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    file_hash = sha(path)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert checkpoint['step'] == expected_step
    assert checkpoint['mode'] == 'shared_opacity' and checkpoint['seed'] == 0
    assert checkpoint['reference_revision'] == protocol['reference_revision']
    assert checkpoint['hidden'] == protocol['hidden'] and checkpoint['optim'] == protocol['optimization']
    assert checkpoint['thermal_warmup_until'] == 1000
    assert checkpoint['observation'] is not None
    assert set(checkpoint['observation']) == {'affines', 'rigs', 'palette'}
    finite_count = check_tensors(checkpoint)
    rng = checkpoint['rng']
    assert set(rng) == {'python', 'numpy', 'cpu', 'cuda'}
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    torch.Generator(device='cpu').set_state(rng['cpu'])
    assert len(rng['cuda']) == 1 and rng['cuda'][0].dtype == torch.uint8 and rng['cuda'][0].numel() > 0
    values = checkpoint['gaussians']
    assert len(values) == 23 and values[0] == 3
    count = len(values[1]); assert 0 < count <= 200000
    deformation = values[2]
    assert abs(float(deformation['position_unit']) - checkpoint['extent']) < 1e-7
    slots = {'xyz': 1, 'f_dc': 3, 'f_rest': 4, 'thermal_dc': 5, 'thermal_rest': 6,
             'scaling': 7, 'rotation': 8, 'opacity': 9, 'thermal_opacity': 10,
             'logit_modality': 11, 'embedding': 12, 'thermal_embedding': 13}
    deformation_params = [(k, v) for k, v in deformation.items() if k not in {'position_unit', 'offsets'}]
    optimizer = values[21]; steps = {}; identifiers = set()
    for group in optimizer['param_groups']:
        name = group['name']
        params = deformation_params if name == 'deformation' else [('offsets', deformation['offsets'])] if name == 'offsets' else [(name, values[slots[name]])]
        assert len(group['params']) == len(params), name
        for identifier, (parameter_name, parameter) in zip(group['params'], params):
            assert identifier not in identifiers
            identifiers.add(identifier)
            state = optimizer['state'].get(identifier)
            key = name + '/' + parameter_name
            steps[key] = None
            if state is not None:
                assert all(state[k].shape == parameter.shape and torch.isfinite(state[k]).all() for k in ['exp_avg', 'exp_avg_sq']), key
                step = float(state['step'])
                assert step in {expected_step, expected_step - 500}, (key, step)
                steps[key] = step
    assert set(optimizer['state']).issubset(identifiers)
    for key in ['xyz', 'f_dc', 'f_rest', 'opacity', 'scaling', 'rotation', 'embedding']:
        assert steps[key + '/' + key] == expected_step
    assert steps['thermal_dc/thermal_dc'] == expected_step - 500
    record = dict(checks_passed=True, completed_steps=checkpoint['step'], mode=checkpoint['mode'], seed=0,
                  checkpoint_path=str(path.relative_to(ROOT)), checkpoint_sha256=file_hash, checkpoint_bytes=before.st_size,
                  gaussians=count, optimizer_steps=steps, all_parameters_and_moments_finite=True,
                  finite_cpu_tensor_count=finite_count, optimizer_state_shapes_valid=True,
                  absolute_warmup_until=1000, observation_buffers_present=True,
                  extent=checkpoint['extent'], position_unit=float(deformation['position_unit']),
                  rng_keys=sorted(rng), rng_saved=True, cpu_rng_state_valid=True,
                  tensor_load_location='cpu', checkpoint_unchanged_during_read=True,
                  source_manifest_entries=11, source_manifest_unchanged=True,
                  official_test_used=False, training_parameters_modified=False)
    del checkpoint
    gc.collect()
    return record


def expected_trace(indices, start, end, seed=0):
    result = []
    for epoch in range(start // len(indices), (end - 1) // len(indices) + 1):
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(indices))
        lo = max(start - epoch * len(indices), 0)
        hi = min(end - epoch * len(indices), len(indices))
        result.extend(int(indices[i]) for i in order[lo:hi])
    return np.asarray(result, dtype='<i4')


def copy_verified(source, target):
    temporary = target.with_name(target.name + '.recovery-copy')
    shutil.copy2(source, temporary)
    assert sha(source) == sha(temporary), str(source)
    temporary.replace(target)


def audit():
    assert not AUDIT.exists()
    protocol = read(ORIGINAL / 'protocol.json'); sources(protocol)
    record = audit_checkpoint(ORIGINAL / 'canonical.pt', 15000, protocol)
    record.update(source_sha256=sha(Path(__file__)), strict_uninterrupted_cuda_equivalence_claimed=False,
                  prefix_sampling_scope='Canonical checkpoint does not serialize sampler trace; source, seed and step define expected replay only.')
    write(AUDIT, record)
    print(json.dumps({k: v for k, v in record.items() if k != 'optimizer_steps'}, indent=2))


def prepare():
    assert not ARCHIVE.exists() and not SEGMENT.exists() and not RECORD.exists()
    assert not (ORIGINAL / 'complete.json').exists()
    audit_record = read(AUDIT); assert audit_record['checks_passed'] and audit_record['completed_steps'] == 15000
    sources(read(ORIGINAL / 'protocol.json'))
    assert sha(ORIGINAL / 'canonical.pt') == audit_record['checkpoint_sha256']
    files = [p for p in ORIGINAL.iterdir() if p.is_file()]
    ARCHIVE.mkdir()
    for path in files:
        copy_verified(path, ARCHIVE / path.name)
    copy_verified(REPORTS / 'round9_queue.json', ARCHIVE / 'queue_before.json')
    copy_verified(ROOT / 'deployment/thermal_v9_shared_opacity.log', ARCHIVE / 'worker_before.log')
    record = dict(status='prepared', created_utc=datetime.now(timezone.utc).isoformat(),
                  original=ORIGINAL_NAME, segment=SEGMENT_NAME, resume_step=15000,
                  archive_files={p.name: sha(p) for p in ARCHIVE.iterdir() if p.is_file()},
                  checkpoint_sha256=audit_record['checkpoint_sha256'], audit_sha256=sha(AUDIT),
                  source_sha256=sha(Path(__file__)), old_worker_exit_code=1073807364,
                  reason='Previously running shared-opacity worker ended; user authorized continuing existing experiments.',
                  abandoned_branch='Logged rows above 15000 remain archived and are excluded from the continued trajectory.',
                  prefix_sampling_scope='Expected replay only; canonical checkpoints do not store observed sampler trace.',
                  strict_uninterrupted_cuda_equivalence_claimed=False, official_test_used=False)
    write(RECORD, record)
    print(json.dumps(record, indent=2))


def consolidate():
    record = read(RECORD)
    assert record['status'] == 'prepared' and not (ORIGINAL / 'complete.json').exists()
    for name, expected in record['archive_files'].items():
        assert sha(ARCHIVE / name) == expected, name
    assert sha(AUDIT) == record['audit_sha256']
    assert sha(ARCHIVE / 'canonical.pt') == record['checkpoint_sha256']
    old, new = read(ARCHIVE / 'protocol.json'), read(SEGMENT / 'protocol.json')
    sources(old)
    for key in ['source_sha256', 'training_indices', 'validation_indices', 'official_test_used']:
        assert old[key] == new[key], key
    for key, value in old['arguments'].items():
        if key not in {'name', 'resume'}:
            assert new['arguments'][key] == value, key
    for name in ['initial.json', 'protocol.json']:
        assert sha(ORIGINAL / name) == sha(ARCHIVE / name)
    complete = read(SEGMENT / 'complete.json'); assert complete['completed_steps'] == 30000
    previous = next(r for r in rows(ARCHIVE / 'validation.jsonl') if r['step'] == 15000)
    initial = read(SEGMENT / 'initial.json')
    keys = ['psnr', 'ssim', 'dark_mae', 'edge_mae', 'dark_edge_mae', 'dryer_roi_edge_mae']
    initial_audit = dict(metric_absolute_errors={k: abs(initial[k] - previous[k]) for k in keys},
                         frame_rows_identical=initial['frames'] == previous['frames'])
    initial_audit['strict_passed'] = initial_audit['frame_rows_identical'] and max(initial_audit['metric_absolute_errors'].values()) == 0
    write(SEGMENT / 'resume_initial_audit.json', initial_audit)
    assert initial_audit['strict_passed'], 'Retain strict reload failure and investigate before consolidation'
    final_audit = audit_checkpoint(SEGMENT / 'canonical.pt', 30000, old)
    before_steps = read(AUDIT)['optimizer_steps']; after_steps = final_audit['optimizer_steps']
    assert before_steps.keys() == after_steps.keys()
    deltas = {}
    for name, value in before_steps.items():
        if value is None:
            assert after_steps[name] is None, name
            deltas[name] = None
        else:
            assert after_steps[name] - value == 15000, name
            deltas[name] = after_steps[name] - value
    sampling = read(SEGMENT / 'sampling_audit.json')
    expected = expected_trace(old['training_indices'], 60000, 120000)
    assert sampling['start_position'] == 60000 and sampling['end_position'] == 120000 and sampling['draws'] == 60000
    assert sampling['trace_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert sampling['first_16'] == expected[:16].tolist() and sampling['last_16'] == expected[-16:].tolist()
    assert hashlib.sha256(expected_trace(old['training_indices'], 2000, 120000).tobytes()).hexdigest() == FULL_TRACE_SHA256
    final_audit.update(optimizer_step_deltas=deltas, initial_reload_audit=initial_audit,
                       sampling=sampling, full_expected_trace_sha256=FULL_TRACE_SHA256,
                       full_actual_trace_verified=False, prefix_actual_trace_verified=False,
                       source_sha256=sha(Path(__file__)))
    write(REPORTS / 'round9_shared_recovered_training_audit_20261106.json', final_audit)
    combined_logs = {}
    for name, stride in [('validation.jsonl', 1000), ('training.jsonl', 100)]:
        original_rows = rows(ARCHIVE / name)
        before = [r for r in original_rows if r['step'] <= 15000]
        after = rows(SEGMENT / name)
        assert [r['step'] for r in after] == list(range(15000 + stride, 30001, stride))
        combined = before + after
        assert [r['step'] for r in combined] == list(range(1000 if stride == 1000 else 600, 30001, stride))
        for row in combined:
            row['recovery_segment'] = 'original_until_15000' if row['step'] <= 15000 else SEGMENT_NAME
            row['elapsed_scope'] = 'Seconds within the named training segment; excludes downtime and abandoned branch.'
        combined_logs[name] = combined
    # All audits finish before mutating logical artifacts; archive and segment are retained.
    copy_verified(SEGMENT / 'canonical.pt', ORIGINAL / 'canonical.pt')
    for name, combined in combined_logs.items():
        temporary = ORIGINAL / (name + '.recovery-copy')
        temporary.write_text(''.join(json.dumps(row) + '\n' for row in combined), encoding='utf-8')
        temporary.replace(ORIGINAL / name)
    write(ORIGINAL / 'sampling_audit.json', dict(**sampling, scope='Observed continuation only; prior 500-to-15000 replay is expected, not serialized.', continuation_segment=SEGMENT_NAME))
    record.update(status='consolidated', finished_utc=datetime.now(timezone.utc).isoformat(),
                  initial_reload_audit=initial_audit, final_checkpoint_sha256=sha(ORIGINAL / 'canonical.pt'),
                  final_state_audit='round9_shared_recovered_training_audit_20261106.json',
                  discarded_log_rows={name: sum(r['step'] > 15000 for r in rows(ARCHIVE / name)) for name in combined_logs},
                  original_initial_and_protocol_preserved=True, measured_continuation_sampling=sampling)
    write(RECORD, record)
    complete.update(recovery_manifest=RECORD.name, continuation_segment=SEGMENT_NAME,
                    elapsed=previous['elapsed'] + complete['elapsed'],
                    elapsed_scope='Approximate prefix-to-15000 validation time plus continuation; excludes downtime/abandoned branch; not a speed benchmark.')
    write(ORIGINAL / 'complete.json', complete)
    print(json.dumps(dict(status='consolidated', completed_steps=30000, initial_reload_audit=initial_audit, final_checkpoint_sha256=record['final_checkpoint_sha256'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'prepare', 'consolidate'])
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    {'audit': audit, 'prepare': prepare, 'consolidate': consolidate}[arguments.action]()
