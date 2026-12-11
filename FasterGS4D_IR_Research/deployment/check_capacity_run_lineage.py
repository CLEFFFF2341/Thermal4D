"""CPU synthetic provenance tests; no model, framework, images or GPU."""
import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import capacity_run_lineage as lineage
import capacity_run_receipts as receipts


def main():
    original_root = lineage.ROOT
    checks = []
    with tempfile.TemporaryDirectory(prefix='capacity_lineage_check_') as temporary:
        lineage.ROOT = root = Path(temporary).resolve()
        report = root / 'reports/fixture'
        report.mkdir(parents=True)
        launch = {'capacity_mode': 'ir', 'config_sha256': 'a' * 64, 'source_hashes': {'fixture': 'b' * 64},
                  'entrypoint_sha256': 'c' * 64, 'capacity_launch_binding': {'fixture': True}, 'resume': None}
        trainer = SimpleNamespace(NUM_ITERATIONS=30000, model=SimpleNamespace(num_iterations_trained=0))
        first, initialized = lineage.register_segment(launch, report, trainer=trainer)
        assert initialized['root_from_dataset'] and initialized['resume_segment_count'] == 0
        assert len(initialized['segments']) == 1
        checks.append('fresh_dataset_root_has_immutable_record')
        snapshot = root / 'output/fixture/recovery_00000010.resume'
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(b'synthetic snapshot bytes; deliberately not a Torch model')
        trainer.research_launch = first
        trainer.model.num_iterations_trained = 10
        resumed_launch = dict(launch, resume=str(snapshot))
        second, resumed = lineage.register_segment(resumed_launch, report, trainer=trainer,
                                                   bundle={'next_iteration': 10}, snapshot_path=snapshot)
        assert resumed['root_from_dataset'] and resumed['resume_segment_count'] == 1
        assert [item['start_iteration'] for item in resumed['segments']] == [10, 0]
        assert resumed['root_launch_id'] == initialized['root_launch_id']
        checks.append('resume_links_actual_bytes_to_original_dataset_root')

        def rejected(label, action):
            try:
                action()
            except (ValueError, FileNotFoundError):
                checks.append(label)
            else:
                raise AssertionError(label + ' was accepted')

        for key, value in (('capacity_mode', 'screen'), ('config_sha256', 'd' * 64),
                           ('source_hashes', {'fixture': 'e' * 64}), ('entrypoint_sha256', 'f' * 64),
                           ('capacity_launch_binding', {'fixture': False})):
            changed = dict(resumed_launch, **{key: value})
            rejected('reject_changed_' + key, lambda changed=changed: lineage.verify_lineage(second['immutable_record'], report, changed))
        before = snapshot.read_bytes()
        snapshot.write_bytes(before + b'changed')
        rejected('reject_changed_resume_bytes', lambda: lineage.verify_lineage(second['immutable_record'], report, resumed_launch))
        snapshot.write_bytes(before)
        parent_path = Path(first['immutable_record']['path'])
        original = parent_path.read_bytes()
        parent_path.write_bytes(original + b' ')
        rejected('reject_changed_parent_record', lambda: lineage.verify_lineage(second['immutable_record'], report, resumed_launch))
        parent_path.write_bytes(original)
        rejected('reject_record_outside_trial', lambda: lineage.read_record(
            {'path': str(snapshot), 'sha256': lineage.sha(snapshot)}, report))
        before_count = len(list((report / 'launches').iterdir()))
        rejected('reject_warm_state_claiming_fresh_start', lambda: lineage.register_segment(launch, report, trainer=trainer))
        assert len(list((report / 'launches').iterdir())) == before_count
        # Completion receipts are tested only with tiny fabricated CPU artifacts.
        rd = root / 'reports/val_capacity_fixture'
        rd.mkdir()
        checkpoint = root / 'output/final.pt'
        checkpoint.write_bytes(b'SYNTHETIC checkpoint; not a trained model')
        name = rd.name
        info = {'name': name, 'capacity_mode': 'ir', 'capacity_launch_binding': {'fixture': True},
                'iterations': 30000, 'checkpoint': {'path': str(checkpoint),
                'bytes': checkpoint.stat().st_size, 'sha256': receipts.sha256(checkpoint)}}
        (rd / 'run.json').write_text(json.dumps(info))
        for stage in ('train', 'render'):
            (rd / f'{stage}.log.gz').write_bytes(gzip.compress(b'SYNTHETIC log', mtime=0))

        def reject_receipt(label, action):
            try:
                action()
            except (ValueError, OSError):
                checks.append(label)
            else:
                raise AssertionError(label + ' was accepted')

        reject_receipt('failed_process_cannot_receive_success', lambda: receipts.record_success(rd, name, 'train', ['SYNTHETIC'], 1))
        assert not (rd / 'training_run.json').exists()
        receipts.record_success(rd, name, 'train', ['SYNTHETIC'], 0)
        receipts.verify_success(rd, name, 'train')
        checks.append('completed_training_snapshot_and_process_receipt_verify')
        original_receipt = (rd / 'train_receipt.json').read_bytes()
        reject_receipt('train_completion_cannot_be_overwritten', lambda: receipts.record_success(rd, name, 'train', ['SYNTHETIC'], 0))
        assert (rd / 'train_receipt.json').read_bytes() == original_receipt
        rendered_info = dict(info, rendered_views=92, parameters_finite=True)
        (rd / 'run.json').write_text(json.dumps(rendered_info))
        receipts.verify_success(rd, name, 'train')
        checks.append('render_may_add_fields_without_rewriting_training')
        (rd / 'run.json').write_text(json.dumps(dict(rendered_info, iterations=29999)))
        reject_receipt('changed_training_field_rejected', lambda: receipts.verify_success(rd, name, 'train'))
        (rd / 'run.json').write_text(json.dumps(rendered_info))
        reject_receipt('missing_render_process_exit_is_not_inferred', lambda: receipts.verify_success(rd, name, 'render'))
        render_payload = {'schema': 'capacity_training.render.v1', 'complete': True, 'name': name,
                          'mode': 'ir', 'capacity_launch_binding': {'fixture': True}}
        (rd / 'render_receipt.json').write_text(json.dumps(render_payload))
        receipts.record_success(rd, name, 'render', ['SYNTHETIC'], 0)
        receipts.verify_success(rd, name, 'render')
        checks.append('render_process_success_binds_render_receipt_and_log')
        (rd / 'render_receipt.json').write_text(json.dumps(dict(render_payload, complete=False)))
        reject_receipt('changed_render_receipt_rejected', lambda: receipts.verify_success(rd, name, 'render'))
        mismatched = copy.deepcopy(first)
        mismatched['config_sha256'] = '0' * 64
        trainer.research_launch = mismatched
        rejected('reject_loaded_trainer_disagrees_with_record', lambda: lineage.register_segment(
            resumed_launch, report, trainer=trainer, bundle={'next_iteration': 10}, snapshot_path=snapshot))
        assert len(list((report / 'launches').iterdir())) == before_count
    lineage.ROOT = original_root
    assert 'torch' not in sys.modules
    print(json.dumps({'all_passed': True, 'checks': checks, 'synthetic_files_only': True,
                      'scope': 'Synthetic lineage/receipt operations only; entry and supervisor execution are not tested', 'model_deserialized': False, 'torch_imported': False, 'gpu_used': False,
                      'source_sha256': {str(path.resolve()): lineage.sha(path) for path in
                          (Path(__file__), Path(lineage.__file__), Path(receipts.__file__),
                           original_root / 'deployment/run_capacity.py', original_root / 'deployment/pipeline_capacity.py')}}, indent=2))


if __name__ == '__main__':
    main()
