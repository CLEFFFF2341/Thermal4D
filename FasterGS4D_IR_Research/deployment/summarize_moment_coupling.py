"""Standard-library-only complete-pair summary of protocol07, with no selection.

--self-test uses in-memory fixtures only. --run is explicit and requires both
terminal successful snapshots. No partial files, Torch, image decoding or GPU.
The frozen producer supplies the exact comparison rule; no new response threshold.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import probe_moment_coupling as probe

ROOT = probe.ROOT
ITERATIONS = probe.ITERATIONS
METRICS = probe.METRICS
GROUPS = (*probe.SHARED, *probe.PRIVATE)
LABELS = ('decrease', 'increase', 'unresolved')
CONTRASTS = ('joint_control_minus_joint', 'sumsq_minus_joint', 'noncancel_minus_joint',
             'rgb_only_minus_joint', 'sumsq_minus_dose', 'noncancel_minus_dose')
UPDATE_MODES = ('native_joint', 'joint_control', 'sumsq', 'noncancel',
                'dose_sumsq', 'dose_noncancel', 'rgb_only')
FINAL_CHECKS = ('parameter_optimizer_gradient_LR_restored_exactly', 'rng_restored_exactly',
                'other_trainer_density_state_exact', 'input_files_unchanged',
                'input_images_unchanged', 'native_binaries_unchanged', 'current_sources_unchanged')
DOSE_FIELDS = ('native_joint_displacement_norm', 'candidate_target_displacement_norm',
               'rho_float64', 'scaled_displacement_norm_before_parameter_addition',
               'actual_displacement_norm_after_float32_parameter_addition',
               'absolute_norm_residual', 'relative_norm_residual')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def reject(value):
        raise ValueError(f'Nonfinite JSON constant: {value}')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=reject)


def check_finite(value, location='root'):
    if isinstance(value, float):
        require(math.isfinite(value), f'Nonfinite {location}')
    elif isinstance(value, dict):
        for key, child in value.items():
            check_finite(child, location + '.' + str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            check_finite(child, location + f'[{index}]')


def distribution(values):
    values = list(values)
    kept = [value for value in values if value is not None]
    require(all(type(value) in (int, float) and math.isfinite(value) for value in kept), 'Invalid distribution')
    return {'count': len(kept), 'none_count': len(values) - len(kept),
            'mean': math.fsum(kept) / len(kept) if kept else None,
            'median': statistics.median(kept) if kept else None,
            'min': min(kept) if kept else None, 'max': max(kept) if kept else None,
            'negative': sum(value < 0 for value in kept), 'positive': sum(value > 0 for value in kept),
            'zero': sum(value == 0 for value in kept)}


def series(state, metric, observer=None):
    frame_key = 'native_rgb_loss' if metric == METRICS[0] else 'gradient_MAE'
    return [row['aggregate'][metric] if observer is None else row['frames'][str(observer)][frame_key]
            for row in state['records']]


def scopes(observers):
    return [('aggregate', None)] + [('observer', index) for index in observers]


def terminal(result, iteration):
    require(result.get('complete') is True and result.get('all_predefined_conditions_measured') is True,
            f'{iteration}: terminal successful result required')
    require(result.get('snapshot_iteration') == iteration, f'{iteration}: checkpoint identity differs')
    require('error' not in result and 'restoration_error' not in result, f'{iteration}: recorded failure')
    require(all(result.get('final_checks', {}).get(key) is True for key in FINAL_CHECKS),
            f'{iteration}: final restoration/input checks incomplete')
    require(result.get('model_saved') is False and result.get('training_performed') is False,
            'Expected diagnostic without model save/training')


def validate_state(state, count, observers, calibration, label):
    require(state['label'] == label and len(state['records']) == count, f'Wrong state/count: {label}')
    require([row['repeat'] for row in state['records']] == list(range(count)), f'Repeat IDs differ: {label}')
    for row in state['records']:
        require(row['rng_exact'] is True and list(row['frames']) == [str(i) for i in observers],
                f'Observer/RNG identity differs: {label}')
        frames = row['frames']
        for index, frame in frames.items():
            require(type(frame['gradient_samples']) is int and frame['gradient_samples'] > 0,
                    f'Invalid ROI count: {label}/{index}')
            require(frame['gradient_samples'] == calibration['records'][0]['frames'][index]['gradient_samples'],
                    f'ROI count changed: {label}/{index}')
            require(frame['gradient_MAE'] == frame['gradient_abs_error_sum'] / frame['gradient_samples'],
                    f'Per-observer sufficient statistics differ: {label}/{index}')
        count_total = sum(frame['gradient_samples'] for frame in frames.values())
        error_total = sum(frame['gradient_abs_error_sum'] for frame in frames.values())
        require(row['aggregate'][METRICS[0]] == sum(frame['native_rgb_loss'] for frame in frames.values()) / len(frames),
                f'Native mean differs: {label}')
        require(row['aggregate'][METRICS[1]] == error_total / count_total and
                row['aggregate']['roi_gradient_samples'] == count_total, f'Pooled ROI differs: {label}')


def validate_result(result, metadata, iteration):
    terminal(result, iteration)
    check_finite(result)
    observers, batches = metadata['observer_indices'], metadata['rgb_batches']
    require(result['gradient_generations_per_batch'] == 2 and result['state_order'] == list(probe.STATE_ORDER),
            'Changed condition order/repetition count')
    require(len(result['conditions']) == 8 and [row['batch'] for row in result['conditions']] == list(range(8)),
            'Eight complete fixed batches required')
    require(result['frozen_parameter_optimizer_sha256'] == metadata['snapshots'][str(iteration)]['parameter_optimizer_sha256'] and
            result['frozen_rng_sha256'] == metadata['snapshots'][str(iteration)]['rng_sha256'], 'Frozen state binding differs')
    require(result['observer_selection'] == metadata['observer_selection'], 'Observer selection differs')
    require(set(result['optimizer_before']) == set(GROUPS), 'Optimizer groups differ')
    calibration = result['theta0_calibration']
    validate_state(calibration, 16, observers, calibration, 'theta0')
    for batch, indices in zip(result['conditions'], batches):
        require(batch['rgb_indices'] == indices and batch['thermal_index'] == indices[0], 'Wrong gradient views')
        require([row['generation'] for row in batch['gradient_generations']] == [0, 1], 'Both gradient generations required')
        for row in batch['gradient_generations']:
            require(row['building_states'] is False and row['restoration_exact'] is True and
                    row['joint_control_actual_model_native_bitwise'] is True, 'Incomplete condition/control/restore')
            require(list(row['states']) == list(probe.STATE_ORDER), 'Missing/reordered forward states')
            require(set(row['updates']) == set(UPDATE_MODES), 'Missing optimizer/dose condition')
            require(set(row['comparisons']) == set(CONTRASTS), 'Missing/extra comparison')
            diag = row['gradient_diagnostics']
            require(diag['hooks_removed'] is True and diag['rng_after_backward_sha256'] == result['frozen_rng_sha256'],
                    'Gradient hooks/RNG changed')
            require([(entry['phase'], entry['slot'], entry['index']) for entry in diag['losses_in_native_order']] ==
                    [('rgb', 0, indices[0]), ('ir', 0, indices[0]), *[('rgb', slot, indices[slot]) for slot in (1, 2, 3)]],
                    'Wrong native backward order')
            require(set(diag['shared_q_statistics']) == set(probe.SHARED), 'Missing shared q statistics')
            require(all(item['rgb_hook_calls'] == 4 and item['ir_hook_calls'] == 1 and
                        item['native_total_not_replaced_by_task_sum'] is True
                        for item in diag['shared_q_statistics'].values()), 'Wrong task cache semantics')
            require(diag['private_hook_calls'] == {'sh_coefficients_0': {'rgb': 4, 'ir': 0},
                    'sh_coefficients_rest': {'rgb': 4, 'ir': 0}, 'thermal_dc': {'rgb': 0, 'ir': 1}}, 'Private hooks differ')
            native = row['updates']['native_joint']['state_component_sha256']
            require(set(native) == set(GROUPS), 'Missing native optimizer signatures')
            for mode in ('native_joint', 'joint_control', 'sumsq', 'noncancel', 'rgb_only'):
                update = row['updates'][mode]
                require(set(update['state_fields']) == set(GROUPS), 'Missing optimizer state fields')
                for name, state in update['state_fields'].items():
                    step = result['optimizer_before'][name]['step']
                    expected = step + int(not (mode == 'rgb_only' and name == 'thermal_dc'))
                    require(type(state['step_before']) is int and type(state['step_after']) is int and
                            state['step_before'] == step and state['step_after'] == expected,
                            'Saved-state integer step semantics differ')
                signatures = update['state_component_sha256']
                require(set(signatures) == set(GROUPS), 'Missing optimizer signatures')
                if mode == 'joint_control':
                    require(signatures == native, 'Joint-control native bytes differ')
                if mode in ('joint_control', 'sumsq', 'noncancel'):
                    require(all(signatures[name] == native[name] for name in probe.PRIVATE), 'Private head differs')
                    require(all(signatures[name]['first_moment'] == native[name]['first_moment'] and
                                signatures[name]['step'] == native[name]['step'] for name in probe.SHARED),
                            'Candidate changed m or step')
            for mode in ('dose_sumsq', 'dose_noncancel'):
                dose = row['updates'][mode]
                require(set(dose['groups']) == set(probe.SHARED) and dose['private_heads_equal_native_joint'] is True,
                        'Incomplete dose groups/private controls')
                require(dose['exact_norm_equality_not_claimed'] is True, 'Dose quantization wording differs')
                for values in dose['groups'].values():
                    require(all(field in values for field in DOSE_FIELDS) and values['rho_not_tuned_after_quantization'] is True,
                            'Missing dose diagnostics or tuned rho')
                    require(values['rho_float64'] == probe.dose_ratio(values['native_joint_displacement_norm'],
                            values['candidate_target_displacement_norm']), 'Dose ratio differs')
                    expected = values['actual_displacement_norm_after_float32_parameter_addition'] - values['candidate_target_displacement_norm']
                    require(values['absolute_norm_residual'] == expected, 'Dose residual differs')
                    target = values['candidate_target_displacement_norm']
                    require(values['relative_norm_residual'] == (expected / target if target else None), 'Relative dose residual differs')
            for label in probe.STATE_ORDER:
                validate_state(row['states'][label], 4, observers, calibration, label)
            references = [row['states'][label] for label in probe.REFERENCE_LABELS]
            for contrast in CONTRASTS:
                candidate, target = contrast.split('_minus_')
                expected = probe.compare_states(row['states'][candidate], references, calibration, observers,
                            dose=row['states']['dose_' + candidate] if target == 'dose' else None)
                require(row['comparisons'][contrast] == expected, f'Stored comparison differs: {contrast}')
            if row['generation'] == 1:
                comparison = row['comparison_with_first_gradient_generation']
                require(comparison['same_frozen_state_rng_and_view_order'] is True and
                        comparison['only_two_realizations_not_a_variance_distribution'] is True and
                        set(comparison['groups']) == set(GROUPS), 'Missing gradient-generation comparison')
                require(all(set(item) == {'rgb', 'ir', 'native_total'} for item in comparison['groups'].values()),
                        'Incomplete task-gradient differences')


def merge_hashes(destination, incoming):
    for path, digest in incoming.items():
        path = str(Path(path).resolve())
        require(path not in destination or destination[path] == digest, f'Conflicting file binding: {path}')
        destination[path] = digest


def verify_hashes(mapping):
    for path, digest in mapping.items():
        require(probe.sha(path) == digest, f'Bound input changed: {path}')


def load_complete_pair(directories):
    paths = {iteration: {name: directories[iteration].resolve() / name for name in
             ('result.json', 'protocol.json', 'input_image_sha256.json')} for iteration in ITERATIONS}
    # Discover BOTH terminal filenames before reading any result, never partial_result.
    require(all(path.is_file() for files in paths.values() for path in files.values()),
            'Both complete snapshots and provenance files are required; no partial summary')
    results = {iteration: read_json(paths[iteration]['result.json']) for iteration in ITERATIONS}
    for iteration in ITERATIONS:
        terminal(results[iteration], iteration)
    protocols = {iteration: read_json(paths[iteration]['protocol.json']) for iteration in ITERATIONS}
    first = protocols[ITERATIONS[0]]
    metadata_path = Path(first['metadata_path']).resolve()
    require(metadata_path == probe.METADATA.resolve(), 'Unexpected metadata path')
    metadata = read_json(metadata_path)
    gate_path = Path(first['numerical_gate_path']).resolve()
    require(gate_path == probe.GATE.resolve(), 'Unexpected numerical gate path')
    gate = read_json(gate_path)
    require(metadata['schema'] == 'moment_coupling.metadata.v1' and metadata['model_name'] == 'val_ir_s1' and
            metadata['train_views'] == 644 and metadata['resolution'] == [320, 240], 'Metadata scope differs')
    require(gate['all_passed'] is True and gate['gpu_requested'] is True and gate['cuda_initialized'] is True and
            gate['joint_control_native_bitwise'] is True and gate['native_bitwise_joint_control'] is True and
            gate['original_bound_files_unchanged'] is True, 'Numerical gate failed/incomplete')
    require(metadata['inputs_unchanged_after_preparation'] is True and metadata['numerical_gate_sha256'] == probe.sha(gate_path),
            'Metadata gate binding differs')
    protected = {str(path): probe.sha(path) for files in paths.values() for path in files.values()}
    merge_hashes(protected, metadata['input_sha256'])
    merge_hashes(protected, metadata['numerical_gate_bindings'])
    require(metadata['numerical_gate_bindings'] == gate['bindings'], 'Gate file set differs')
    merge_hashes(protected, {str(metadata_path): probe.sha(metadata_path), str(gate_path): probe.sha(gate_path),
                            str(Path(__file__).resolve()): probe.sha(__file__)})
    merge_hashes(protected, {str(ROOT / name): digest for name, digest in metadata['source_sha256'].items()})
    manifest = read_json(probe.MANIFEST)
    expected_observers, selection = probe.choose_observers(manifest['train'], metadata['rgb_batches'], metadata['old_observer_indices_excluded'])
    require(metadata['observer_indices'] == expected_observers and metadata['observer_selection'] == selection,
            'Frozen observer selection differs')
    selected = [index for batch in metadata['rgb_batches'] for index in batch] + expected_observers
    require(metadata['selected_training_metadata'] == {str(index): manifest['train'][index] for index in selected},
            'Selected input metadata differs')
    expected_images = set()
    for frame in metadata['selected_training_metadata'].values():
        for kind in ('rgb', 'thermal'):
            path = Path(frame[kind])
            if not path.is_absolute():
                path = probe.MANIFEST.parent / kind / path
            expected_images.add(str(path.resolve()))
    image_maps = {}
    for iteration in ITERATIONS:
        protocol, result = protocols[iteration], results[iteration]
        binding = metadata['snapshots'][str(iteration)]
        require(Path(protocol['metadata_path']).resolve() == metadata_path and protocol['metadata_sha256'] == probe.sha(metadata_path),
                'Run metadata identity differs')
        require(Path(protocol['numerical_gate_path']).resolve() == gate_path and protocol['numerical_gate_sha256'] == probe.sha(gate_path),
                'Run gate identity differs')
        require(protocol['source_sha256'] == metadata['source_sha256'] and protocol['rgb_batches'] == metadata['rgb_batches'] and
                protocol['observer_indices'] == expected_observers and protocol['state_order'] == list(probe.STATE_ORDER) and
                protocol['gradient_generations_per_batch'] == 2, 'Run protocol differs')
        require(Path(protocol['snapshot']).resolve() == Path(binding['path']).resolve(), 'Run checkpoint path differs')
        expected_inputs = dict(metadata['input_sha256'])
        merge_hashes(expected_inputs, metadata['numerical_gate_bindings'])
        merge_hashes(expected_inputs, {str(metadata_path): probe.sha(metadata_path), str(gate_path): probe.sha(gate_path),
                                      str(Path(binding['path']).resolve()): binding['sha256']})
        require(protocol['input_sha256'] == expected_inputs, 'Run input hash map differs')
        merge_hashes(protected, protocol['input_sha256'])
        merge_hashes(protected, result['native_binary_sha256'])
        require(result['new_backend'] == gate['gpu']['backend'], 'Backend metadata differs from passed numerical gate')
        require(all(result['native_binary_sha256'].get(str(Path(path).resolve())) == digest
                    for path, digest in binding['native_binary_sha256'].items()), 'Historical native binary identity differs')
        image_maps[iteration] = read_json(paths[iteration]['input_image_sha256.json'])
        require(set(image_maps[iteration]) == expected_images and len(expected_images) == 80, 'Incomplete input image hash map')
        validate_result(result, metadata, iteration)
    require(image_maps[15000] == image_maps[30000], 'Image identity differs between snapshots')
    verify_hashes(protected)
    return results, metadata, protected, {
        'result_paths': {str(iteration): {name: str(path) for name, path in files.items()} for iteration, files in paths.items()},
        'metadata_path': str(metadata_path), 'metadata_sha256': probe.sha(metadata_path),
        'numerical_gate_path': str(gate_path), 'numerical_gate_sha256': probe.sha(gate_path),
        'source_sha256': metadata['source_sha256'], 'protocol_input_sha256': {str(i): protocols[i]['input_sha256'] for i in ITERATIONS},
        'run_git_commits': {str(i): protocols[i]['git_commit'] for i in ITERATIONS},
        'image_sha256_from_completed_runs': image_maps[15000],
        'image_bytes_not_read_by_summary': True,
        'image_integrity_evidence': 'identical complete-run maps; both probes asserted before/after integrity and RGB/IR target equality',
        'current_sources_rehashed_against_frozen_metadata': True,
        'analysis_git_commit': probe.git('rev-parse', 'HEAD').decode().strip(),
        'analysis_git_dirty': probe.git('status', '--porcelain').decode().splitlines()}


def summarize(results, metadata):
    observers = metadata['observer_indices']
    output = {'schema': 'moment_coupling.summary.v1', 'complete_pair': True,
              'scope': '训练内、保存历史同S单步诊断；两快照分别报告，不是长训或正式PNG指标',
              'negative_difference_means_lower_loss_or_error': True,
              'no_new_thresholds_algorithm_selection_or_training_eligibility': True,
              'fixed_batches_and_gradient_generations_are_not_independent_trained_models': True,
              'confidence_intervals_computed': False, 'snapshots': {}}
    for iteration in ITERATIONS:
        result = results[iteration]
        snapshot = {'final_checks': result['final_checks'], 'calibration_scalar_statistics': [],
                    'state_scalar_statistics': [], 'comparison_rows': [], 'direction_summary': [],
                    'dose_rows': [], 'dose_summary': [], 'gradient_difference_rows': [],
                    'gradient_difference_summary': [], 'between_generation_response_agreement': [],
                    'control_and_restoration_rows': [], 'auxiliary_gradient_diagnostics': []}
        for scope, observer in scopes(observers):
            for metric in METRICS:
                values = series(result['theta0_calibration'], metric, observer)
                snapshot['calibration_scalar_statistics'].append({'scope': scope, 'observer': observer, 'metric': metric,
                                                                  'values': values, **probe.scalar_stats(values)})
        for batch in result['conditions']:
            for row in batch['gradient_generations']:
                identity = {'batch': batch['batch'], 'generation': row['generation']}
                snapshot['control_and_restoration_rows'].append({**identity,
                    'joint_control_actual_model_native_bitwise': row['joint_control_actual_model_native_bitwise'],
                    'restoration_exact': row['restoration_exact'], 'hooks_removed': row['gradient_diagnostics']['hooks_removed'],
                    'thermal_rgb_only_step_unchanged': True})
                snapshot['auxiliary_gradient_diagnostics'].append({**identity,
                    'diagnostics': row['gradient_diagnostics'],
                    'shared_linear_proxies': {mode: row['updates'][mode]['shared_linear_proxies_at_theta0']
                        for mode in ('native_joint', 'joint_control', 'sumsq', 'noncancel')}})
                for state_name, state in row['states'].items():
                    for scope, observer in scopes(observers):
                        for metric in METRICS:
                            values = series(state, metric, observer)
                            snapshot['state_scalar_statistics'].append({**identity, 'state': state_name, 'scope': scope,
                                'observer': observer, 'metric': metric, 'values': values, **probe.scalar_stats(values)})
                for contrast in CONTRASTS:
                    for scope, observer in scopes(observers):
                        container = row['comparisons'][contrast]['aggregate'] if observer is None else row['comparisons'][contrast]['per_observer'][str(observer)]
                        for metric in METRICS:
                            snapshot['comparison_rows'].append({**identity, 'contrast': contrast, 'scope': scope,
                                'observer': observer, 'metric': metric, **copy.deepcopy(container[metric])})
                for dose in ('dose_sumsq', 'dose_noncancel'):
                    for group in probe.SHARED:
                        snapshot['dose_rows'].append({**identity, 'dose': dose, 'group': group, **row['updates'][dose]['groups'][group]})
                if row['generation'] == 1:
                    for group, values in row['comparison_with_first_gradient_generation']['groups'].items():
                        for task, values_task in values.items():
                            snapshot['gradient_difference_rows'].append({'batch': batch['batch'], 'group': group,
                                                                         'task': task, **values_task})
        for generation in (0, 1):
            for contrast in CONTRASTS:
                for scope, observer in scopes(observers):
                    for metric in METRICS:
                        rows = [row for row in snapshot['comparison_rows'] if row['generation'] == generation and
                                row['contrast'] == contrast and row['scope'] == scope and row['observer'] == observer and row['metric'] == metric]
                        require(len(rows) == 8, 'Summary lost a fixed batch')
                        components = rows[0]['empirical_noise_components']
                        snapshot['direction_summary'].append({'generation': generation, 'contrast': contrast,
                            'scope': scope, 'observer': observer, 'metric': metric,
                            'signed_mean_difference': distribution(row['signed_mean_difference'] for row in rows),
                            'descriptive_direction_counts': {label: sum(row['descriptive_label'] == label for row in rows) for label in LABELS},
                            'empirical_noise_e': distribution(row['empirical_noise_e'] for row in rows),
                            'noise_component_distributions': {key: distribution(row['empirical_noise_components'][key] for row in rows) for key in components},
                            'zero_observed_noise_batches': sum(row['zero_fluctuation_observed'] for row in rows)})
            for dose in ('dose_sumsq', 'dose_noncancel'):
                for group in probe.SHARED:
                    rows = [row for row in snapshot['dose_rows'] if row['generation'] == generation and row['dose'] == dose and row['group'] == group]
                    snapshot['dose_summary'].append({'generation': generation, 'dose': dose, 'group': group,
                        'fixed_batches': len(rows), **{field: distribution(row[field] for row in rows) for field in DOSE_FIELDS}})
        for group in GROUPS:
            for task in ('rgb', 'ir', 'native_total'):
                rows = [row for row in snapshot['gradient_difference_rows'] if row['group'] == group and row['task'] == task]
                active = [row for row in rows if not row.get('unused', False)]
                require(len(rows) == 8, 'Missing gradient difference batch')
                snapshot['gradient_difference_summary'].append({'group': group, 'task': task, 'fixed_batches': len(rows),
                    'unused_batches': len(rows) - len(active), 'bitwise_equal_batches': sum(row['bitwise_equal'] for row in active),
                    'difference_l2': distribution(row['difference']['l2_norm_float64'] for row in active),
                    'difference_max_abs': distribution(max(abs(row['difference']['min']), abs(row['difference']['max'])) for row in active),
                    'first_norm': distribution(row['left_norm'] for row in active),
                    'second_norm': distribution(row['right_norm'] for row in active),
                    'cosine': distribution(row['cosine'] for row in active)})
        for contrast in CONTRASTS:
            for scope, observer in scopes(observers):
                for metric in METRICS:
                    rows = [row for row in snapshot['comparison_rows'] if row['contrast'] == contrast and row['scope'] == scope
                            and row['observer'] == observer and row['metric'] == metric]
                    pairs = []
                    for batch in range(8):
                        a, b = [next(row for row in rows if row['batch'] == batch and row['generation'] == generation) for generation in (0, 1)]
                        pairs.append({'batch': batch, 'generation0_label': a['descriptive_label'], 'generation1_label': b['descriptive_label'],
                                      'generation1_minus_generation0_signed_response': b['signed_mean_difference'] - a['signed_mean_difference']})
                    snapshot['between_generation_response_agreement'].append({'contrast': contrast, 'scope': scope, 'observer': observer,
                        'metric': metric, 'fixed_batch_pairs': pairs,
                        'same_descriptive_label_batches': sum(pair['generation0_label'] == pair['generation1_label'] for pair in pairs),
                        'label_transition_counts': dict(Counter(pair['generation0_label'] + '->' + pair['generation1_label'] for pair in pairs)),
                        'generation1_minus_generation0_signed_response': distribution(pair['generation1_minus_generation0_signed_response'] for pair in pairs)})
        snapshot['counts'] = {key: len(value) for key, value in snapshot.items() if isinstance(value, list)}
        output['snapshots'][str(iteration)] = snapshot
    return output


def markdown(summary):
    lines = ['# 第7阶段：完整两快照的描述性汇总', '',
             '差值统一为候选减参照，负值表示损失或误差更低。下降/上升/未分辨沿用冻结探针的观察差范围与10e标签；不新增门槛。',
             '每行统计固定8个梯度batch，两次重新生成分别列出。min/max是这8个条件的范围，不是置信区间；这些条件、observer及两次梯度生成都不是独立训练模型。',
             '下表完整列出聚合标量；JSON另保留全部逐observer方向、原始重复标量、比较与控制记录。没有自动选择算法或长训资格。', '']
    short = {METRICS[0]: 'native RGB loss', METRICS[1]: '固定ROI梯度MAE'}
    for iteration, snapshot in summary['snapshots'].items():
        lines.extend([f'## 快照 {iteration}', '',
            '| 梯度生成 | 比较 | 标量 | 差值均值 | 中位数 | min | max | 下降/上升/未分辨 | e最大值 |',
            '|---:|---|---|---:|---:|---:|---:|---|---:|'])
        for row in snapshot['direction_summary']:
            if row['scope'] != 'aggregate':
                continue
            values, counts = row['signed_mean_difference'], row['descriptive_direction_counts']
            lines.append(f"| {row['generation']} | {row['contrast']} | {short[row['metric']]} | {values['mean']:.7e} | {values['median']:.7e} | {values['min']:.7e} | {values['max']:.7e} | {counts['decrease']}/{counts['increase']}/{counts['unresolved']} | {row['empirical_noise_e']['max']:.7e} |")
        lines.extend(['', '剂量相对范数残差完整范围（每格固定8个batch；零目标的未定义相对残差另计，不删条件）：', '',
                      '| 生成 | dose | 参数组 | rho范围 | 相对残差范围 | 相对残差未定义数 |', '|---:|---|---|---|---|---:|'])
        for row in snapshot['dose_summary']:
            rho, residual = row['rho_float64'], row['relative_norm_residual']
            interval = '未定义' if residual['count'] == 0 else f"[{residual['min']:.4e}, {residual['max']:.4e}]"
            lines.append(f"| {row['generation']} | {row['dose']} | {row['group']} | [{rho['min']:.7g}, {rho['max']:.7g}] | {interval} | {residual['none_count']} |")
        lines.extend(['', '两次梯度生成的实际张量差异（按固定8个batch汇总；weighted IR已含0.1）：', '',
                      '| 参数组 | 梯度 | 逐位相同/使用次数 | 最大L2差 | 最大坐标绝对差 |', '|---|---|---:|---:|---:|'])
        for row in snapshot['gradient_difference_summary']:
            count = 8 - row['unused_batches']
            l2, maximum = row['difference_l2']['max'], row['difference_max_abs']['max']
            lines.append(f"| {row['group']} | {row['task']} | {row['bitwise_equal_batches']}/{count} | {l2 if l2 is not None else '未使用'} | {maximum if maximum is not None else '未使用'} |")
        lines.extend(['', '该快照16个条件的原生joint/control逐位一致及恢复检查全部通过；源文件、模型状态和图像身份由完整探针与本次来源核对支撑。', ''])
    lines.extend(['此分析只描述保存历史同S的一步扰动。dose量化残差、重复渲染范围及重新生成梯度的差异均保留；不能据此保证RGB安全、长期收益或正式测试超过DTG。', ''])
    return '\n'.join(lines)


def synthetic_fixture():
    observers = list(range(100, 108))
    batches = [list(range(index, index + 4)) for index in range(0, 32, 4)]
    metadata = {'observer_indices': observers, 'rgb_batches': batches, 'observer_selection': [],
                'snapshots': {str(iteration): {'parameter_optimizer_sha256': 'a' * 64, 'rng_sha256': 'b' * 64} for iteration in ITERATIONS}}
    def state(label, value, repeats):
        records = []
        for repetition in range(repeats):
            frames = {str(index): {'native_rgb_loss': value + repetition * 1e-7,
                       'gradient_samples': 12, 'gradient_abs_error_sum': (value + repetition * 1e-7) * 12,
                       'gradient_MAE': ((value + repetition * 1e-7) * 12) / 12} for index in observers}
            records.append({'repeat': repetition, 'rng_exact': True, 'frames': frames,
                            'aggregate': {METRICS[0]: sum(row['native_rgb_loss'] for row in frames.values()) / 8,
                            METRICS[1]: sum(row['gradient_abs_error_sum'] for row in frames.values()) / 96,
                            'roi_gradient_samples': 96}})
        return {'label': label, 'records': records}
    results = {}
    for iteration in ITERATIONS:
        result = {'complete': True, 'all_predefined_conditions_measured': True, 'snapshot_iteration': iteration,
                  'final_checks': dict.fromkeys(FINAL_CHECKS, True), 'model_saved': False, 'training_performed': False,
                  'gradient_generations_per_batch': 2, 'state_order': list(probe.STATE_ORDER),
                  'frozen_parameter_optimizer_sha256': 'a' * 64, 'frozen_rng_sha256': 'b' * 64,
                  'observer_selection': [], 'optimizer_before': {name: {'step': iteration} for name in GROUPS},
                  'theta0_calibration': state('theta0', 1., 16), 'conditions': []}
        for number, indices in enumerate(batches):
            batch = {'batch': number, 'rgb_indices': indices, 'thermal_index': indices[0], 'gradient_generations': []}
            result['conditions'].append(batch)
            for generation in (0, 1):
                signatures = {name: {'parameter': 'c' * 64, 'first_moment': 'd' * 64, 'second_moment': 'e' * 64,
                                     'step': iteration + 1} for name in GROUPS}
                row = {'generation': generation, 'building_states': False, 'restoration_exact': True,
                       'joint_control_actual_model_native_bitwise': True, 'updates': {}, 'states': {}, 'comparisons': {},
                       'gradient_diagnostics': {'hooks_removed': True, 'rng_after_backward_sha256': 'b' * 64,
                       'losses_in_native_order': [{'phase': phase, 'slot': slot, 'index': index, 'weighted_loss': 1.}
                           for phase, slot, index in [('rgb', 0, indices[0]), ('ir', 0, indices[0]),
                           *[('rgb', slot, indices[slot]) for slot in (1, 2, 3)]]],
                       'private_hook_calls': {'sh_coefficients_0': {'rgb': 4, 'ir': 0},
                           'sh_coefficients_rest': {'rgb': 4, 'ir': 0}, 'thermal_dc': {'rgb': 0, 'ir': 1}},
                       'shared_q_statistics': {name: {'rgb_hook_calls': 4, 'ir_hook_calls': 1,
                           'native_total_not_replaced_by_task_sum': True} for name in probe.SHARED}}}
                for mode in ('native_joint', 'joint_control', 'sumsq', 'noncancel', 'rgb_only'):
                    row['updates'][mode] = {'state_component_sha256': copy.deepcopy(signatures),
                        'state_fields': {name: {'step_before': iteration, 'step_after': iteration + int(not (mode == 'rgb_only' and name == 'thermal_dc'))} for name in GROUPS},
                        'shared_linear_proxies_at_theta0': {name: {'rgb_gradient_dot_full_displacement': -.1} for name in probe.SHARED}}
                for mode in ('dose_sumsq', 'dose_noncancel'):
                    row['updates'][mode] = {'private_heads_equal_native_joint': True, 'exact_norm_equality_not_claimed': True,
                        'groups': {name: {'native_joint_displacement_norm': 2., 'candidate_target_displacement_norm': 1.,
                            'rho_float64': .5, 'scaled_displacement_norm_before_parameter_addition': 1.,
                            'actual_displacement_norm_after_float32_parameter_addition': 1., 'absolute_norm_residual': 0.,
                            'relative_norm_residual': 0., 'rho_not_tuned_after_quantization': True} for name in probe.SHARED}}
                offsets = {'sumsq': -.01, 'dose_sumsq': -.005, 'noncancel': .01, 'dose_noncancel': .02, 'rgb_only': -.02}
                for label in probe.STATE_ORDER:
                    row['states'][label] = state(label, 1. + offsets.get(label, 0.) + number * 1e-4 + generation * 1e-6, 4)
                refs = [row['states'][label] for label in probe.REFERENCE_LABELS]
                for contrast in CONTRASTS:
                    candidate, target = contrast.split('_minus_')
                    row['comparisons'][contrast] = probe.compare_states(row['states'][candidate], refs,
                            result['theta0_calibration'], observers, dose=row['states']['dose_' + candidate] if target == 'dose' else None)
                if generation == 1:
                    row['comparison_with_first_gradient_generation'] = {'same_frozen_state_rng_and_view_order': True,
                        'only_two_realizations_not_a_variance_distribution': True,
                        'groups': {name: {task: {'left_norm': 1., 'right_norm': 1., 'cosine': 1., 'bitwise_equal': True,
                            'difference': {'l2_norm_float64': 0., 'min': 0., 'max': 0.}}
                            for task in ('rgb', 'ir', 'native_total')} for name in GROUPS}}
                batch['gradient_generations'].append(row)
        results[iteration] = result
    return results, metadata


def self_test():
    results, metadata = synthetic_fixture()
    for iteration in ITERATIONS:
        validate_result(results[iteration], metadata, iteration)
    summary = summarize(results, metadata)
    require(all(snapshot['counts']['comparison_rows'] == 1728 and snapshot['counts']['state_scalar_statistics'] == 2592 and
                snapshot['counts']['dose_rows'] == 224 and snapshot['counts']['gradient_difference_rows'] == 240
                for snapshot in summary['snapshots'].values()), 'Synthetic summary row count differs')
    require('置信区间' in markdown(summary) and summary['confidence_intervals_computed'] is False, 'Scope wording missing')
    mutations = {
        'incomplete': lambda result: result.update(complete=False),
        'failed_restore': lambda result: result['final_checks'].update(rng_restored_exactly=False),
        'missing_generation': lambda result: result['conditions'][0]['gradient_generations'].pop(),
        'missing_state': lambda result: result['conditions'][0]['gradient_generations'][0]['states'].pop('noncancel'),
        'missing_repeat': lambda result: result['theta0_calibration']['records'].pop(),
        'wrong_aggregate': lambda result: result['theta0_calibration']['records'][0]['aggregate'].update(native_rgb_loss_mean=999.),
        'changed_label': lambda result: result['conditions'][0]['gradient_generations'][0]['comparisons']['sumsq_minus_joint']['aggregate'][METRICS[0]].update(descriptive_label='increase'),
        'wrong_dose': lambda result: result['conditions'][0]['gradient_generations'][0]['updates']['dose_sumsq']['groups']['spatial_means'].update(rho_float64=.7),
        'wrong_private_head': lambda result: result['conditions'][0]['gradient_generations'][0]['updates']['sumsq']['state_component_sha256']['thermal_dc'].update(parameter='f' * 64),
        'nonfinite': lambda result: result.update(seconds=float('nan')),
    }
    passed = ['complete_synthetic_pair', 'full_row_counts', 'no_CI_or_model_selection']
    for label, mutate in mutations.items():
        broken = copy.deepcopy(results[15000])
        mutate(broken)
        try:
            validate_result(broken, metadata, 15000)
        except (ValueError, KeyError):
            passed.append('reject_' + label)
        else:
            raise AssertionError('Synthetic invalid fixture accepted: ' + label)
    with tempfile.TemporaryDirectory(prefix='moment_summary_') as temporary:
        try:
            load_complete_pair({iteration: Path(temporary) / str(iteration) for iteration in ITERATIONS})
        except ValueError:
            passed.append('missing_pair_rejected_before_metadata_or_results_read')
        else:
            raise AssertionError('Missing pair accepted')
    require('torch' not in sys.modules, 'Summary imported Torch')
    return {'self_test_passed': True, 'checks': passed, 'synthetic_only': True, 'scientific_outputs_created': False,
            'actual_results_read': False, 'torch_imported': False, 'gpu_used': False,
            'script_sha256': probe.sha(__file__), 'frozen_probe_sha256': probe.sha(probe.__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true')
    modes.add_argument('--run', action='store_true')
    parser.add_argument('--input-15000', type=Path, default=ROOT / 'reports/moment_coupling_s1_15000')
    parser.add_argument('--input-30000', type=Path, default=ROOT / 'reports/moment_coupling_s1_30000')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/moment_coupling_summary')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Output must be a new directory under reports')
    results, metadata, protected, provenance = load_complete_pair({15000: args.input_15000, 30000: args.input_30000})
    result = summarize(results, metadata)
    result['provenance'] = provenance
    result['verified_input_sha256'] = protected
    result['analyzer_sha256'] = probe.sha(__file__)
    require('torch' not in sys.modules, 'Summary imported Torch')
    verify_hashes(protected)
    result['inputs_unchanged_after_analysis'] = True
    check_finite(result)
    rendered = markdown(result)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    (out / 'README_zh.md').write_text(rendered, encoding='utf-8')
    print(json.dumps({'complete_pair_summarized': True, 'out': str(out),
                      'comparison_rows': sum(item['counts']['comparison_rows'] for item in result['snapshots'].values()),
                      'summary_sha256': probe.sha(out / 'summary.json'), 'torch_imported': False,
                      'algorithm_selected': False, 'training_eligibility': False}, indent=2))


if __name__ == '__main__':
    main()
