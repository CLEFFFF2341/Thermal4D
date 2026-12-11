"""Archive a stopped run and publish a separately trained continuation without hiding lineage."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
RUNS = {9: ('round9_unit_rgb_s0', 'round9_unit_rgb_resume25000_s0', 'canonical.pt'),
        10: ('round10_feature_ir_s0', 'round10_feature_ir_resume25000_s0', 'checkpoint.pt')}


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


def check_sources(protocol):
    for path, expected in protocol['source_sha256'].items():
        assert sha(ROOT / path) == expected, path


def expected_trace(indices, start, end, seed):
    result = []
    for epoch in range(start // len(indices), (end - 1) // len(indices) + 1):
        permutation = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(indices))
        lo = max(start - epoch * len(indices), 0)
        hi = min(end - epoch * len(indices), len(indices))
        result.extend(int(indices[i]) for i in permutation[lo:hi])
    return np.asarray(result, dtype='<i4')


def copy_verified(source, target):
    temporary = target.with_name(target.name + '.recovery-copy')
    shutil.copy2(source, temporary)
    assert sha(source) == sha(temporary), str(source)
    temporary.replace(target)


def prepare(number):
    original_name, segment_name, checkpoint = RUNS[number]
    original, segment = REPORTS / original_name, REPORTS / segment_name
    archive = original / 'recovery_before_20261106'
    assert not segment.exists() and not archive.exists()
    assert not (original / 'complete.json').exists()
    audit_path = REPORTS / f'round{number}_pause_resume_checkpoint_audit_20261106.json'
    audit = read(audit_path)
    assert audit['checks_passed']
    assert audit.get('completed_steps', audit.get('step')) == 25000
    protocol = read(original / 'protocol.json')
    check_sources(protocol)
    files = [p for p in original.iterdir() if p.is_file()]
    archive.mkdir()
    for path in files:
        copy_verified(path, archive / path.name)
    assert sha(archive / checkpoint) == audit['checkpoint_sha256'], 'Audit must identify the archived checkpoint'
    copy_verified(REPORTS / f'round{number}_queue.json', archive / 'queue_before.json')
    record = dict(created_utc=datetime.now(timezone.utc).isoformat(), status='prepared',
                  original=original_name, segment=segment_name, resume_step=25000,
                  checkpoint=str((archive / checkpoint).relative_to(ROOT)),
                  checkpoint_sha256=sha(archive / checkpoint),
                  archive_files={p.name: sha(p) for p in archive.iterdir() if p.is_file()},
                  audit=str(audit_path.relative_to(ROOT)), audit_sha256=sha(audit_path),
                  discarded_in_memory_branch='Logged steps above 25000 are preserved in archive but are not the continuation source.',
                  reason='User requested resume; all four previously suspended Windows processes no longer exist.',
                  official_test_used=False, training_sources_modified=False,
                  bitwise_uninterrupted_cuda_equivalence_claimed=False)
    write(original / 'recovery_20261106.json', record)
    print(json.dumps(record, indent=2))


def consolidate(number, rendering_state_audit=None):
    original_name, segment_name, checkpoint = RUNS[number]
    original, segment = REPORTS / original_name, REPORTS / segment_name
    archive = original / 'recovery_before_20261106'
    record = read(original / 'recovery_20261106.json')
    assert record['status'] == 'prepared' and not (original / 'complete.json').exists()
    for name, expected in record['archive_files'].items():
        assert sha(archive / name) == expected, name
    assert sha(archive / checkpoint) == read(ROOT / record['audit'])['checkpoint_sha256']
    assert sha(original / 'initial.json') == sha(archive / 'initial.json')
    assert sha(original / 'protocol.json') == sha(archive / 'protocol.json')
    original_protocol, segment_protocol = read(archive / 'protocol.json'), read(segment / 'protocol.json')
    check_sources(original_protocol)
    for key in ('source_sha256', 'training_indices', 'validation_indices'):
        assert original_protocol[key] == segment_protocol[key], key
    for key, value in original_protocol['arguments'].items():
        if key not in ('name', 'resume'):
            assert segment_protocol['arguments'][key] == value, key
    complete = read(segment / 'complete.json')
    assert complete['completed_steps'] == 30000
    previous = next(r for r in rows(archive / 'validation.jsonl') if r['step'] == 25000)
    initial = read(segment / 'initial.json')
    keys = ['psnr', 'ssim', 'dark_mae', 'edge_mae', 'dark_edge_mae', 'dryer_roi_edge_mae']
    initial_audit = dict(metric_absolute_errors={k: abs(previous[k] - initial[k]) for k in keys},
                         frame_rows_identical=previous['frames'] == initial['frames'])
    initial_audit['strict_passed'] = initial_audit['frame_rows_identical'] and max(initial_audit['metric_absolute_errors'].values()) == 0
    write(segment / 'resume_initial_audit.json', initial_audit)
    state_review = None
    if not initial_audit['strict_passed']:
        assert number == 10 and rendering_state_audit is not None, 'Preserve strict reload failure and investigate independently before publishing'
        diagnostic_path = (ROOT / rendering_state_audit).resolve()
        assert diagnostic_path.is_relative_to(REPORTS.resolve())
        diagnostic = read(diagnostic_path)
        assert diagnostic['status'] == 'complete' and diagnostic['optimizer_steps'] == 0
        assert diagnostic['checkpoint_sha256'] == sha(archive / checkpoint)
        assert diagnostic['segment_initial_sha256'] == sha(segment / 'initial.json')
        assert diagnostic['archived_25000_validation_sha256'] == sha(archive / 'validation.jsonl')
        assert diagnostic['source_sha256'] == sha(ROOT / 'deployment/diagnose_round10_resume_rendering.py')
        assert diagnostic['strict_bitwise_render_equal'] is False
        for key in ('all_model_optimizer_sampler_state_unchanged', 'checkpoint_file_unchanged',
                    'model_optimizer_state_unchanged_after_branch_reinstallation',
                    'model_optimizer_state_unchanged_after_all_evaluations'):
            assert diagnostic[key] is True, key
        assert all(v['distinct_rounded_hashes'] > 1 for v in diagnostic['fixed_frame_repeats'].values())
        state_audit_path = REPORTS / 'round10_recovered_training_audit_20261106.json'
        state_audit = read(state_audit_path)
        assert state_audit['checks_passed'] and state_audit['completed_steps'] == 30000
        assert state_audit['sampling']['full_actual_trace_verified']
        assert state_audit['checkpoint_files'][-1]['sha256'] == sha(segment / checkpoint)
        state_review = dict(status='state_restoration_accepted_without_bitwise_render_equality',
            reviewed_utc=datetime.now(timezone.utc).isoformat(),
            diagnostic=str(diagnostic_path.relative_to(ROOT)), diagnostic_sha256=sha(diagnostic_path),
            final_state_audit=str(state_audit_path.relative_to(ROOT)), final_state_audit_sha256=sha(state_audit_path),
            strict_bitwise_render_equal=False, numerical_acceptance_threshold_introduced=False,
            reason='Exact model/optimizer state invariance under branch reinstallation and frozen evaluation, verified final optimizer continuation, and measured variability from repeated rendering of one unchanged checkpoint.',
            limitation=diagnostic['envelope_limitation'],
            specific_rendering_variability_mechanism_proven=False,
            uninterrupted_training_equivalence_claimed=False)
        write(segment / 'resume_state_review.json', state_review)
    trace = expected_trace(original_protocol['training_indices'], 100000, 120000, original_protocol['arguments']['seed'])
    sampling = read(segment / 'sampling_audit.json')
    assert sampling['start_position'] == 100000 and sampling['end_position'] == 120000 and sampling['draws'] == 20000
    assert sampling['trace_sha256'] == hashlib.sha256(trace.tobytes()).hexdigest()
    log_records = {}
    for name in ('validation.jsonl', 'training.jsonl', 'thermal_training.jsonl'):
        if not (archive / name).exists():
            continue
        before = [r for r in rows(archive / name) if r['step'] <= 25000]
        after = rows(segment / name)
        assert after and all(25000 < r['step'] <= 30000 for r in after)
        combined = before + after
        steps = [r['step'] for r in combined]
        assert steps == sorted(set(steps)) and steps[-1] == 30000
        for row in combined:
            row['recovery_segment'] = 'before_pause' if row['step'] <= 25000 else segment_name
            if 'elapsed' in row:
                row['elapsed_scope'] = 'Seconds within the named segment; excludes pause and abandoned work.'
        temporary = original / (name + '.recovery-copy')
        temporary.write_text(''.join(json.dumps(r) + '\n' for r in combined), encoding='utf-8')
        temporary.replace(original / name)
        log_records[name] = dict(retained_prefix_rows=len(before), continuation_rows=len(after),
                                 abandoned_rows=sum(r['step'] > 25000 for r in rows(archive / name)))
    artifacts = [checkpoint] if number == 9 else ['checkpoint.pt', 'prefix.train', 'final.pt', 'rng.pt', 'shared_decoder.pt']
    artifact_hashes = {}
    for name in artifacts:
        assert (segment / name).is_file()
        copy_verified(segment / name, original / name)
        artifact_hashes[name] = sha(original / name)
    # Preserve the measured suffix audit exactly; do not label reconstructed prefix draws as observations.
    write(original / 'sampling_audit.json', dict(**sampling, scope='Measured continuation segment only; see recovery lineage for the prefix.',
                                               continuation_segment=segment_name))
    record.update(status='consolidated', completed_utc=datetime.now(timezone.utc).isoformat(),
                  initial_reload_audit=initial_audit, merged_logs=log_records, final_artifact_sha256=artifact_hashes,
                  measured_continuation_sampling=sampling,
                  prefix_sampling_scope=('Trainer checkpoint retains the measured prefix trace; full concatenation audit is separate.'
                                         if number == 10 else 'Canonical checkpoint does not store the prefix trace; it can only be reconstructed as expected.'),
                  original_initial_and_protocol_preserved=True,
                  checkpoint_internal_output_paths='Retained segment paths; serialized bytes copied unchanged.',
                  final_source_segment=segment_name)
    if state_review is not None:
        record['rendering_state_review'] = state_review
    record['consolidator_source_sha256'] = sha(Path(__file__))
    write(original / 'recovery_20261106.json', record)
    assert sha(original / 'initial.json') == sha(archive / 'initial.json')
    assert sha(original / 'protocol.json') == sha(archive / 'protocol.json')
    # Publish completion only after verified copies and lineage are in place.
    complete.update(recovery_manifest='recovery_20261106.json', elapsed=previous['elapsed'] + complete['elapsed'],
                    elapsed_scope='Approximate sum of prefix validation time at 25000 and continuation time; excludes pause and abandoned branch. Not a speed benchmark.',
                    continuation_segment=segment_name)
    write(original / 'complete.json', complete)
    print(json.dumps(dict(status='consolidated', original=original_name, segment=segment_name, initial_audit=initial_audit)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'consolidate'])
    parser.add_argument('--round', type=int, choices=[9, 10], required=True)
    parser.add_argument('--rendering-state-audit', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        assert args.rendering_state_audit is None
        prepare(args.round)
    else:
        consolidate(args.round, args.rendering_state_audit)
