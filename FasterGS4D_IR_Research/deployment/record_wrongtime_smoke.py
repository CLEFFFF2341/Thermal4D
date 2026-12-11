"""Record the fixed 32-step wrong-time implementation check; no GPU or metrics."""
import gzip
import json
from pathlib import Path

import check_phase05_wrongtime as check

ROOT = check.ROOT
NAME = 'smoke_irwrongtime_s0'


def main():
    report = ROOT / 'reports' / NAME
    output = report / 'implementation_check.json'
    assert not output.exists()
    hashes = {}
    before = check.read_json(ROOT / 'reports/phase05_wrongtime_preflight.json', hashes)
    assert before['status'] == 'preflight_ready' and before['before_wrongtime_launches']
    assert before['checker_sha256'] == check.sha256(Path(check.__file__))
    mapping, derived, sources, binding = check.verify_mapping(hashes)
    assert binding == before['binding']
    run = check.read_json(report / 'run.json', hashes)
    launch = check.read_json(report / 'launch.json', hashes)
    audit = check.read_json(report / 'thermal_batch_audit.json', hashes)
    assert run['name'] == NAME and run['iterations'] == 32 and run['rendered_views'] == 2
    assert run['parameters_finite'] and run['config_unchanged'] and not run['sources_changed_during_run']
    assert run['resumed_from'] is None and run['resume_iteration'] == 0 and launch['resume'] is None
    assert run['source_hashes_at_launch'] == launch['source_hashes'] == sources
    assert run['config_sha256'] == launch['config_sha256'] == check.sha256(ROOT / 'configs' / f'{NAME}.yaml')
    checkpoint = Path(run['checkpoint']['path'])
    assert checkpoint.stat().st_size == run['checkpoint']['bytes']
    assert check.sha256(checkpoint) == run['checkpoint']['sha256']
    assert audit['mode'] == 'paired' and audit['batch_size'] == 4 and audit['thermal_weight'] == .1
    assert audit['steps'] == 32 and audit['rgb_view_observations'] == audit['ir_view_observations'] == 128
    assert abs(audit['thermal_loss_coefficient_sum'] - 3.2) < 1e-12 and audit['max_step_coefficient_error'] == 0
    steps = audit['first_eight_steps']
    assert [item['iteration'] for item in steps] == list(range(8))
    joined = []
    for item in steps:
        indices = item['rgb_frame_indices']
        assert len(indices) == 4 and indices == item['thermal_frame_indices']
        assert item['ir_loss_coefficients'] == [.025] * 4
        slots = []
        for index in indices:
            row = mapping['rows'][index]
            assert row['source_row'] == index and row['target_train_row'] != index
            assert derived['train'][index]['thermal'] == row['assigned_thermal']
            slots.append({'source_row': index, 'target_train_row': row['target_train_row'],
                          'assigned_thermal': row['assigned_thermal'], 'sha256': row['assigned_ir_sha256']})
        joined.append({'iteration': item['iteration'], 'slots': slots})
    evaluation = Path(run['evaluation_path'])
    for kind, key in (('gt', 'rgb'), ('thermal', 'thermal')):
        assert sorted(p.name for p in (evaluation / kind).glob('*.png')) == ['00000.png', '00001.png']
        for index in range(2):
            assert check.sha256(evaluation / kind / f'{index:05d}.png') == check.sha256(Path(derived['test'][index][key]))
    assert sorted(p.name for p in (evaluation / 'renders').glob('*.png')) == ['00000.png', '00001.png']
    assert all(check.sha256(Path(path)) == digest for path, digest in hashes.items())
    for stage in ('train', 'render'):
        with gzip.open(report / f'{stage}.log.gz', 'wb') as stream:
            stream.write((ROOT / 'logs' / f'{NAME}_{stage}.log').read_bytes())
    result = {'implementation_check_passed': True, 'run': NAME, 'steps': 32,
              'parameters_finite_and_two_views_reloaded_rendered': True,
              'rgb_view_observations': 128, 'ir_view_observations': 128,
              'quality_metrics_computed': False, 'method_success_claimed': False,
              'binding_matches_before_launch': True, 'training_and_render_process_exit_codes': [0, 0],
              'checkpoint_sha256': run['checkpoint']['sha256'], 'binding': binding,
              'first_eight_step_wrongtime_semantic_targets': joined,
              'source_row_ids_are_not_correct_semantic_ir_pairing': True,
              'scope': 'Recorded row schedules plus frozen loader/manifest binding; not a new per-pixel-read trace.',
              'script_sha256': check.sha256(Path(__file__)),
              'input_hash_map_sha256': check.mapping.canonical_digest(hashes)}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'implementation_check_passed': True, 'run': NAME, 'steps': 32}))


if __name__ == '__main__':
    main()
