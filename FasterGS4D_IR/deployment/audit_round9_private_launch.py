"""CPU/read-only R9 private-arm launch audit; writes only its new audit record."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
OUT = REPORTS / 'round9_private_launch_audit_20261106.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--process-json', required=True)
    args = parser.parse_args()
    assert not OUT.exists(), 'Preserve previous audit record'
    record = dict(checks_passed=False, created_utc=datetime.now(timezone.utc).isoformat(),
        training_parameters_modified=False, training_process_modified=False,
        cuda_initialized=False, official_test_used=False, source_sha256=sha(Path(__file__)))
    try:
        process = json.loads(args.process_json)
        assert process['ProcessId'] == 8804 and process['ParentProcessId'] == 24420
        assert datetime.fromisoformat(process['CreationDate']) == datetime.fromisoformat('2026-11-06T03:05:02.666129+08:00')
        for token in ['deployment/run_canonical_preloaded.py', 'deployment/train_canonical_units.py',
                      '--name round9_unit_private_s0', '--mode private_opacity',
                      '--resume reports/thermal_v2/round9_unit_prefix500_s0', '--end 30000']:
            assert token in process['CommandLine'], token
        record['verified_process_snapshot'] = process
        names = ['round9_unit_rgb_s0', 'round9_unit_shared_s0', 'round9_unit_private_s0']
        protocols = {name: read(REPORTS / name / 'protocol.json') for name in names}
        private = protocols[names[-1]]
        prefix = REPORTS / 'round9_unit_prefix500_s0'
        prefix_protocol = read(prefix / 'protocol.json')
        expected_train = [i for i in range(736) if not 24 <= i % 64 < 32]
        expected_validation = [i for i in range(736) if 24 <= i % 64 < 32]
        assert len(expected_train) == 640 and len(expected_validation) == 96
        expected_arguments = dict(name=names[-1], mode='private_opacity', seed=0, end=30000,
            eval_every=1000, max_gaussians=200000, warmup=500, thermal_weight=.03)
        for key, value in expected_arguments.items():
            assert private['arguments'][key] == value, key
        assert Path(private['arguments']['resume']) == Path('reports/thermal_v2/round9_unit_prefix500_s0')
        for name, protocol in protocols.items():
            assert protocol['training_indices'] == expected_train and protocol['validation_indices'] == expected_validation, name
            assert not protocol['official_test_used']
            assert protocol['source_sha256'] == prefix_protocol['source_sha256'], name
            assert protocol['hidden'] == prefix_protocol['hidden'] and protocol['optimization'] == prefix_protocol['optimization'], name
            assert protocol['reference_revision'] == '70768baf6e6a3d6e62c5e718f3ea876b5cdbf3ab'
            assert protocol['rasterizer_revision'] == '59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d'
        assert len(private['source_sha256']) == 11
        for path, digest in private['source_sha256'].items():
            assert sha(ROOT / path) == digest, path
        record.update(fixed_arguments=private['arguments'], source_manifest_entries=11,
            source_manifest_unchanged=True, source_manifest=private['source_sha256'],
            source_manifest_equal_rgb_shared_and_prefix=True, fixed_split=dict(training_frames=640, validation_frames=96,
                training_indices=expected_train, validation_indices=expected_validation,
                rule='Hold out frame_id % 64 in [24,31]; use all remaining original training-side views'))
        assert read(prefix / 'complete.json')['completed_steps'] == 500
        torch.set_num_threads(2)
        assert not torch.cuda.is_initialized()
        checkpoint_path = prefix / 'canonical.pt'
        before = checkpoint_path.stat()
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        digest = sha(checkpoint_path)
        after = checkpoint_path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        assert checkpoint['step'] == 500 and checkpoint['seed'] == 0 and checkpoint['mode'] == 'rgb'
        assert checkpoint['hidden'] == private['hidden'] and checkpoint['optim'] == private['optimization']
        assert checkpoint['reference_revision'] == private['reference_revision']
        assert checkpoint['gaussians'][1].device.type == 'cpu' and len(checkpoint['gaussians'][1]) == 14316
        record['prefix'] = dict(path=str(checkpoint_path.relative_to(ROOT)), step=500, mode='rgb', seed=0,
            gaussians=14316, checkpoint_sha256=digest, checkpoint_bytes=before.st_size,
            unchanged_during_read=True, load_location='cpu')
        del checkpoint
        initials = {name: read(REPORTS / name / 'initial.json') for name in names}
        reference = initials[names[0]]
        assert len(reference['frames']) == 96
        assert [row['frame'] for row in reference['frames']] == expected_validation
        prefix_rows = [json.loads(line) for line in (prefix / 'validation.jsonl').read_text().splitlines()]
        prefix_500 = next(row for row in prefix_rows if row['step'] == 500)
        assert reference == {k: prefix_500[k] for k in reference}
        archived_rgb = REPORTS / 'round9_unit_rgb_s0/recovery_before_20261106/initial.json'
        assert reference == read(archived_rgb), 'Use original 500-step initial, not the 25k continuation initial'
        for name in names:
            assert initials[name] == reference, name
        record['initial_identity'] = dict(all_96_frame_rows_and_aggregate_metrics_exactly_equal=True,
            compared_runs=names, equals_original_prefix500_validation=True,
            rgb_equals_pre_recovery_archived_initial=True, continuation_initial_used=False,
            common_metrics={k: v for k, v in reference.items() if k != 'frames'},
            initial_sha256={name: sha(REPORTS / name / 'initial.json') for name in names})
        log_path = REPORTS / names[-1] / 'training.jsonl'
        content = log_path.read_bytes() if log_path.exists() else b''
        rows, partial_tail = [], False
        lines = content.decode('utf-8-sig').splitlines()
        for number, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                assert number == len(lines) - 1, 'Invalid complete log line'
                partial_tail = True
        for row in rows:
            assert math.isfinite(row['rgb_loss']) and math.isfinite(row['ir_loss'])
            assert row['step'] > 500 and row['step'] % 100 == 0
            if row['step'] <= 1000:
                assert row['gradient_audit'] == {}, 'Shared gradients must wait until absolute warmup 1000'
        post_warmup = [row for row in rows if row['step'] > 1000]
        for row in post_warmup:
            assert 'opacity' not in row['gradient_audit'], 'Unexpected IR gradient logged for RGB opacity'
            for values in row['gradient_audit'].values():
                assert all(math.isfinite(value) for value in values.values())
        if post_warmup:
            for name in ['xyz', 'embedding', 'deformation.weight']:
                assert any(row['gradient_audit'].get(name, {}).get('thermal_norm', 0) > 0 for row in post_warmup), name
        smoke_path = REPORTS / 'round9_smoke_summary.json'
        smoke = read(smoke_path)
        smoke_protocol = read(REPORTS / 'round9_unit_private_smoke_s0/protocol.json')
        assert smoke['checks_passed'] and smoke_protocol['source_sha256'] == private['source_sha256']
        isolation = smoke['private_opacity_audit']
        assert isolation['ir_gradient_norms']['rgb_opacity'] is None and isolation['ir_gradient_norms']['rgb_sh'] is None
        assert isolation['ir_gradient_norms']['thermal_opacity'] > 0
        assert isolation['ir_opacity_perturbation']['rgb_max_difference'] == 0
        assert isolation['ir_opacity_perturbation']['ir_max_difference'] > 0
        record['gradient_evidence'] = dict(current_log_snapshot_sha256=hashlib.sha256(content).hexdigest(),
            observed_records=len(rows), last_recorded_step=rows[-1]['step'] if rows else None,
            ignored_incomplete_tail=partial_tail, post_warmup_records=len(post_warmup),
            shared_rgb_opacity_ir_gradient_entry_absent=True if post_warmup else None,
            shared_geometry_and_time_positive_ir_gradients_observed=bool(post_warmup),
            latest_gradient_audit=post_warmup[-1]['gradient_audit'] if post_warmup else None,
            current_log_does_not_record_private_thermal_opacity_norm=True,
            previous_numerical_isolation_audit=isolation, previous_audit_sha256=sha(smoke_path),
            previous_audit_training_sources_identical=True, numerical_gpu_isolation_rerun=False,
            interpretation='Current logged post-warmup gradients match the private-opacity route: shared geometry/time receive IR while RGB opacity has no logged IR gradient. The private thermal-opacity norm and perturbation isolation come from the earlier verified smoke with identical frozen sources, not a new full-run numerical gradient test.')
        assert not torch.cuda.is_initialized()
        record['checks_passed'] = True
        record['scope'] = 'Launch identity, unchanged frozen protocol, original 500-step RGB initialization equality and available gradient evidence; no claim about eventual quality or full-run private-gradient magnitudes.'
    except Exception as exc:
        record['error'] = dict(type=type(exc).__name__, message=str(exc))
        OUT.write_text(json.dumps(record, indent=2), encoding='utf-8')
        raise
    OUT.write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(dict(checks_passed=True, output=str(OUT), source_manifest_entries=11,
        initial_frames_identical=96, prefix_step=500,
        gradient_log_last_step=record['gradient_evidence']['last_recorded_step'], cuda_initialized=False)))


if __name__ == '__main__':
    main()
