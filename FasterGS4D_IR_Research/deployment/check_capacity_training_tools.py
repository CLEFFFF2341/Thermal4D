"""CPU preparation/audit counterexamples; no model, image or quality reads."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import prepare_capacity_training as prepare
import check_capacity_training_results as checker

ROOT = prepare.ROOT


def main():
    checks = []
    def rejected(label, action):
        try:
            action()
        except (ValueError, KeyError, TypeError):
            checks.append(label)
        else:
            raise AssertionError('Accepted invalid fixture: ' + label)
    gate = prepare.read_json(prepare.GATE)
    prepare.validate_gate(gate)
    checks.append('complete_actual_engineering_schema_accepted_without_loading_models')
    for label, change in (
        ('gpu', lambda x: x.update(gpu_requested=False)),
        ('incomplete_modes', lambda x: x['modes'].pop()),
        ('incorrect_ir', lambda x: x['modes'][4]['support_wiring'].update(optimizer_targets_all_correct_pngs=False)),
        ('recovery', lambda x: x['modes'][2]['recovery'].update(cursor=2400)),
        ('auxiliary_mutation', lambda x: x['modes'][5]['first_auxiliary'].update(parameter_grad_adam_density_rng_unchanged=False)),
        ('missing_density', lambda x: x['modes'][0]['audit']['density_events'].clear()),
        ('wrong_population', lambda x: x['modes'][1]['audit'].update(gaussian_steps=1)),
        ('native_lifecycle', lambda x: x['modes'][0]['native_topology_checks'].update(actual_morton_row_identity=False)),
        ('large_state_mutation', lambda x: x['full_scale'].update(state_grad_adam_rng_unchanged=False))):
        bad = copy.deepcopy(gate); change(bad)
        rejected('reject_engineering_' + label, lambda bad=bad: prepare.validate_gate(bad))
    plans, rows = prepare.planned_configs()
    assert len(plans) == len(rows) == 12 and all(path.read_bytes() == raw for path, raw in plans.items())
    checks.append('all_twelve_installed_configs_equal_preregistered_drafts')
    plan = prepare.read_json(ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json')
    for seed in (0, 1):
        sequence = prepare.read_json(ROOT / f'reports/capacity_sampling_cpu_attempt1/seed{seed}.json')
        for arm in prepare.ARMS:
            engineering = next(row['audit'] for row in gate['modes'] if row['arm'] == arm)
            audit = copy.deepcopy(engineering)
            audit.update(seed=seed, completed_steps=30000, rgb_observations=120000, correct_ir_observations=30000,
                         auxiliary_calls=14900, gaussian_steps=41782659400, thermal_loss_coefficient_sum=3000.,
                         window_start=14900, window_samples=0, density_events=[])
            audit['source_bindings'].pop(str(ROOT / 'reports/capacity_sampling_cpu_attempt1/seed0.json'))
            path = ROOT / f'reports/capacity_sampling_cpu_attempt1/seed{seed}.json'
            audit['source_bindings'][str(path)] = prepare.sha(path)
            audit['view_sequence_sha256'] = prepare.sha(path)
            metadata = {'inputs_sha256': dict(audit['source_bindings'])}
            previous_n, previous_i = 14316, 0
            for item in plan['targets']:
                iteration, target = item['iteration'], item['count']
                selected, extra = max(0, target - previous_n), max(0, previous_n - target)
                splits = selected // 2
                clones = selected - splits
                native = {'clone_count': clones, 'split_parent_count': splits, 'split_child_count': 2 * splits,
                    'N_after_append': previous_n + clones + 2 * splits, 'small_readout': {'readout': 'raw_float32_log'},
                    'prune_counts': {'split_parent': splits, 'low_opacity': 0, 'left_degenerate_rotation': 0,
                        'right_degenerate_rotation': 0, 'oversize': 0, 'union': splits + extra}}
                if iteration > 3000:
                    native['oversize_readout'] = {'readout': 'raw_float32_log'}
                event = {'iteration': iteration, 'N_before': previous_n, 'target_N': target, 'N_after': target,
                    'predicted_final_count': target, 'window_start': previous_i, 'window_samples': iteration - previous_i,
                    'complete': True, 'survivor_count': previous_n, 'clone_count': clones, 'split_parent_count': splits,
                    'extra_prune_count': extra, 'original_threshold_candidates': 0, 'selected_zero_attribution': 0,
                    'native': native, 'seconds': 0.}
                event.update({key: 'a' * 64 for key in ('score_sha256', 'raw_screen_sha256', 'selected_mask_sha256', 'extra_prune_mask_sha256')})
                audit['density_events'].append(event)
                previous_n, previous_i = target, iteration
            def step(i, n):
                return {'iteration': i, 'rgb': sequence[4*i:4*i+4], 'correct_ir': sequence[4*i], 'N': n, 'auxiliary': i < 14900}
            audit.update(first_eight_steps=[step(i, 14316) for i in range(8)], last_step=step(29999, previous_n),
                         N_before_final_cleanup=previous_n, N_after_final_cleanup=previous_n)
            name = f'val_capacity_{arm}_s{seed}'
            checker.validate_audit(name, audit, metadata, plan, sequence, engineering)
            checks.append('accept_complete_symbolic_population_audit_' + name)
            for label, change in (
                ('missing_event', lambda x: x['density_events'].pop()),
                ('wrong_target', lambda x: x['density_events'][1].update(N_after=1)),
                ('extra_auxiliary', lambda x: x.update(auxiliary_calls=14901)),
                ('view_cursor', lambda x: x['last_step']['rgb'].reverse()),
                ('wrong_optimizer_ir', lambda x: x['first_eight_steps'][0].update(correct_ir=643)),
                ('support_content', lambda x: x['support_sha256'].update({'0': 'b' * 64})),
                ('support_assignment', lambda x: x['support_assignment'].reverse()),
                ('native_child_count', lambda x: x['density_events'][1]['native'].update(split_child_count=0)),
                ('q_size_rule', lambda x: x['density_events'][-1]['native'].update(oversize_readout={'readout': 'conditional'})),
                ('prune_union', lambda x: x['density_events'][-1]['native']['prune_counts'].update(union=1)),
                ('partial_window', lambda x: x['density_events'][0].update(window_samples=599)),
                ('wrong_integral', lambda x: x.update(gaussian_steps=41782659401))):
                bad = copy.deepcopy(audit); change(bad)
                rejected(name + '_' + label,
                         lambda bad=bad: checker.validate_audit(name, bad, metadata, plan, sequence, engineering))
    quality_evidence = prepare.read_json(ROOT / 'reports/capacity_quality_cpu_attempt1/result.json')
    assert quality_evidence['all_passed'] and quality_evidence['actual_run_metrics_read'] is False
    prepare.verify_hashes(quality_evidence['source_sha256'])
    checks.append('previous_all_nineteen_rules_and_boundaries_evidence_remains_current')
    assert not prepare.METADATA.exists()
    pending = checker.check_stage('seed0')
    assert pending['status'] == 'pending' and not pending['performance_metrics_read'] and not pending['candidate_quality_gates_evaluated']
    checks.append('missing_preparation_returns_pending_before_quality')
    assert 'torch' not in sys.modules
    sources = [Path(__file__), Path(prepare.__file__), Path(checker.__file__), Path(prepare.quality.__file__),
               Path(prepare.configs.__file__), Path(checker.shared.__file__), Path(checker.prior.__file__), Path(checker.compare.__file__)]
    print(json.dumps({'all_passed': True, 'checks': checks, 'torch_imported': False, 'gpu_used': False,
        'quality_metrics_read': False, 'model_loaded': False,
        'scope': 'Recorded engineering schema plus synthetic terminal count/audit mutations; no actual30k or process launch proof',
        'source_sha256': {str(path.resolve()): prepare.sha(path) for path in sources}}, indent=2))


if __name__ == '__main__':
    main()
