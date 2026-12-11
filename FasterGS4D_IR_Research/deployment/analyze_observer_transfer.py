"""Fixed post-hoc LOO analysis of existing 04B/04C scalar JSON; stdlib only.

No model/image loading, Torch import, GPU, validation metrics, or training.
The selection rule is fixed in reports/observer_transfer_exploratory/DESIGN.md.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/observer_transfer_exploratory'
ITERATIONS = (15000, 30000)
METRICS = ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled')
REFERENCE_BLOCKS = ('rgb_pre', 'alpha0', 'rgb_post')
FACTOR = 10.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Nonfinite/non-numeric scalar')
    return value


def stats(values):
    require(bool(values), 'Empty scalar series')
    values = [finite(value) for value in values]
    return {'count': len(values), 'mean': math.fsum(values) / len(values),
            'min': min(values), 'max': max(values), 'range': max(values) - min(values)}


def aggregate_record(record, indices):
    rows = [record['frames'][str(index)] for index in indices]
    samples = sum(row['gradient_samples'] for row in rows)
    error = sum(row['gradient_abs_error_sum'] for row in rows)
    return {'native_rgb_loss_mean': sum(row['native_rgb_loss'] for row in rows) / len(rows),
            'roi_gradient_MAE_pooled': error / samples,
            'gradient_abs_error_sum': error, 'gradient_samples': samples}


def subset_measurement(batch, calibration, indices):
    blocks = [[aggregate_record(record, indices) for record in batch[label]['records']]
              for label in REFERENCE_BLOCKS]
    reference = [row for block in blocks for row in block]
    candidate = [aggregate_record(record, indices) for record in batch['true_joint']['records']]
    theta0 = [aggregate_record(record, indices) for record in calibration['records']]
    comparisons = {}
    for metric in METRICS:
        ref_stats = stats([row[metric] for row in reference])
        cand_stats = stats([row[metric] for row in candidate])
        block_means = [stats([row[metric] for row in block])['mean'] for block in blocks]
        components = {'theta0_04b_16_range': stats([row[metric] for row in theta0])['range'],
                      'rgb_reference_12_range': ref_stats['range'],
                      'true_joint_4_range': cand_stats['range'],
                      'rgb_reference_block_mean_range': max(block_means) - min(block_means)}
        e = max(components.values())
        comparisons[metric] = {'reference_12': ref_stats, 'true_joint_4': cand_stats,
                              'signed_mean_difference': cand_stats['mean'] - ref_stats['mean'],
                              'empirical_noise_components': components, 'empirical_noise_e': e,
                              'ten_times_e': FACTOR * e, 'reference_block_means': block_means}
    return {'indices': indices, 'reference_blocks': blocks, 'true_joint_4': candidate,
            'theta0_04b_16': theta0, 'comparison': comparisons}


def choose_joint(comparisons):
    # No held-out scalar is an input to this decision.
    return all(comparisons[metric]['signed_mean_difference'] < -comparisons[metric]['ten_times_e']
               for metric in METRICS)


def endpoint(records):
    samples = {row['gradient_samples'] for row in records}
    require(len(samples) == 1, 'ROI sample count changes across repetitions')
    return {'native_rgb_loss_mean': stats([row['native_rgb_loss_mean'] for row in records])['mean'],
            'roi_gradient_MAE_pooled': stats([row['roi_gradient_MAE_pooled'] for row in records])['mean'],
            'gradient_abs_error_sum_mean': stats([row['gradient_abs_error_sum'] for row in records])['mean'],
            'gradient_samples': next(iter(samples))}


def describe_contrast(left, right, comparisons, identical):
    result = {'identical_endpoint_by_definition': identical,
              'zero_difference_is_not_measured_zero_noise': identical,
              'gradient_samples': left['gradient_samples'],
              'gradient_abs_error_sum_mean_difference':
                  left['gradient_abs_error_sum_mean'] - right['gradient_abs_error_sum_mean'],
              'metrics': {}}
    require(left['gradient_samples'] == right['gradient_samples'], 'Contrast ROI samples differ')
    for metric in METRICS:
        delta = left[metric] - right[metric]
        e = comparisons[metric]['empirical_noise_e']
        label = ('decrease' if delta < -FACTOR * e else
                 'increase' if delta > FACTOR * e else 'unresolved')
        if identical:
            require(delta == 0, 'Same endpoint has nonzero difference')
            label = 'unresolved'
        result['metrics'][metric] = {'signed_mean_difference': delta,
                                    'empirical_noise_e_for_rgb_joint_pair': e,
                                    'ten_times_e': FACTOR * e, 'descriptive_label': label,
                                    'label_is_significance_test': False}
    return result


def analyze_fold(batch, calibration, observers, holdout):
    selected_indices = [index for index in observers if index != holdout]
    selection = subset_measurement(batch, calibration, selected_indices)
    joint = choose_joint(selection['comparison'])
    # The held-out measurement is only accessed after the decision is fixed.
    held = subset_measurement(batch, calibration, [holdout])
    reference = [row for block in held['reference_blocks'] for row in block]
    rgb_endpoint, joint_endpoint = endpoint(reference), endpoint(held['true_joint_4'])
    selected_endpoint = joint_endpoint if joint else rgb_endpoint
    endpoints = {'rgb': rgb_endpoint, 'always_joint': joint_endpoint, 'selected': selected_endpoint}
    contrasts = {}
    for name, left, right in (('selected_minus_rgb', 'selected', 'rgb'),
                              ('always_joint_minus_rgb', 'always_joint', 'rgb'),
                              ('selected_minus_always_joint', 'selected', 'always_joint')):
        identical = (left == 'selected' and ((right == 'rgb' and not joint) or
                                             (right == 'always_joint' and joint)))
        contrasts[name] = describe_contrast(endpoints[left], endpoints[right], held['comparison'], identical)
    return {'held_out_observer': holdout, 'selection': selection,
            'selection_metric_gates': {metric: selection['comparison'][metric]['signed_mean_difference'] <
                                      -selection['comparison'][metric]['ten_times_e'] for metric in METRICS},
            'selected_endpoint': 'true_joint' if joint else 'rgb',
            'held_out_measurement': held, 'held_out_endpoints': endpoints,
            'held_out_contrasts': contrasts}


def aggregate_folds(folds):
    result = {'fold_count': len(folds), 'selected_joint_count': sum(fold['selected_endpoint'] == 'true_joint' for fold in folds),
              'scope': 'Pooled held-out fold descriptors; folds may select different model states; not one common update.',
              'endpoints': {}, 'contrasts': {}}
    for name in ('rgb', 'always_joint', 'selected'):
        rows = [fold['held_out_endpoints'][name] for fold in folds]
        samples = sum(row['gradient_samples'] for row in rows)
        error = math.fsum(row['gradient_abs_error_sum_mean'] for row in rows)
        result['endpoints'][name] = {'gradient_samples': samples, 'gradient_abs_error_sum_mean_pooled': error,
                                    'roi_gradient_MAE_pooled': error / samples,
                                    'native_rgb_loss_mean': math.fsum(row['native_rgb_loss_mean'] for row in rows) / len(rows)}
    for name, left, right in (('selected_minus_rgb', 'selected', 'rgb'),
                              ('always_joint_minus_rgb', 'always_joint', 'rgb'),
                              ('selected_minus_always_joint', 'selected', 'always_joint')):
        a, b = result['endpoints'][left], result['endpoints'][right]
        result['contrasts'][name] = {
            'gradient_abs_error_sum_mean_difference': a['gradient_abs_error_sum_mean_pooled'] - b['gradient_abs_error_sum_mean_pooled'],
            'gradient_samples': a['gradient_samples'],
            'roi_gradient_MAE_pooled_difference': a['roi_gradient_MAE_pooled'] - b['roi_gradient_MAE_pooled'],
            'native_rgb_loss_mean_difference': a['native_rgb_loss_mean'] - b['native_rgb_loss_mean'],
            'held_out_labels_by_metric': {
                metric: dict(Counter(fold['held_out_contrasts'][name]['metrics'][metric]['descriptive_label'] for fold in folds))
                for metric in METRICS},
            'definition_zero_contrasts': sum(fold['held_out_contrasts'][name]['identical_endpoint_by_definition'] for fold in folds)}
    return result


def validate_records(records, count, observers, expected_samples=None):
    require(len(records) == count and [record['repeat'] for record in records] == list(range(count)), 'Repeat sequence differs')
    samples = {} if expected_samples is None else dict(expected_samples)
    for record in records:
        require(list(record['frames']) == [str(index) for index in observers], 'Observer frame sequence differs')
        for index in observers:
            frame = record['frames'][str(index)]
            n = frame['gradient_samples']
            require(type(n) is int and n > 0 and n % 3 == 0, 'Invalid ROI sample count')
            finite(frame['native_rgb_loss'])
            error, mae = finite(frame['gradient_abs_error_sum']), finite(frame['gradient_MAE'])
            require(error >= 0 and mae == error / n, 'Invalid ROI sufficient statistics')
            samples.setdefault(index, n)
            require(samples[index] == n, 'ROI samples differ between states')
    return samples


def load_inputs():
    hashes = {}
    def read(path):
        path = path.resolve()
        raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for path in (Path(__file__), OUT / 'DESIGN.md'):
        hashes[str(path.resolve())] = sha(path)
    inputs = {}
    for iteration in ITERATIONS:
        cdir = ROOT / 'reports' / f'optimizer_response_repeated_s1_{iteration}'
        bdir = ROOT / 'reports' / f'render_repeatability_s1_{iteration}'
        cp, cr = read(cdir / 'protocol.json'), read(cdir / 'result.json')
        bp, br = read(bdir / 'protocol.json'), read(bdir / 'result.json')
        observers = cp['observer_indices']
        require(cp['name'] == bp['name'] == 'val_ir_s1', 'Unexpected model identity')
        require(len(observers) == 8 and len(set(observers)) == 8 and bp['observer_indices'] == observers, 'Observer mismatch')
        require(cr['complete'] is True and br['complete'] is True, 'Incomplete input')
        require(cr['snapshot_iteration'] == br['snapshot_iteration'] == cp['snapshot_iteration'] == iteration, 'Snapshot mismatch')
        require(cp['repeats_per_state'] == 4 and cp['reference_repeats'] == 12 and bp['repeats'] == 16, 'Repeat protocol mismatch')
        require(all(cp['input_sha256'][key] == bp['input_sha256'][key] for key in ('snapshot', 'config', 'manifest')), 'Frozen inputs differ')
        require(cp['source_sha256'] == bp['source_sha256'], '04B/C training source identity differs')
        require(cr['frozen_parameter_optimizer_sha256'] == br['parameter_optimizer_sha256_before'] == br['parameter_optimizer_sha256_after'], 'Frozen state differs')
        require(cr['frozen_rng_sha256'] == br['rng_sha256_before'], 'Frozen RNG differs')
        require(cr['native_binary_sha256'] == br['native_binary_sha256'], 'Native binary identities differ')
        binding = cp['calibration_bindings'][str(iteration)]['files']
        for path in (bdir / 'protocol.json', bdir / 'result.json'):
            expected = [value for key, value in binding.items() if Path(key).resolve() == path.resolve()]
            require(len(expected) == 1 and expected[0] == hashes[str(path.resolve())], '04C calibration raw file binding differs')
        samples = validate_records(br['records'], 16, observers)
        require(all(record['rng_unchanged'] is True for record in br['records']), '04B RNG check failed')
        require(br['final_checks']['optimizer_steps_executed'] == br['final_checks']['backward_passes_executed'] == 0, '04B was not no-update')
        require(br['final_checks']['model_saved'] is False and cr['final_checks']['model_saved'] is False, 'Probe saved an unintended model')
        require(all(br['final_checks'][key] is True for key in
                    ('parameters_optimizer_gradients_unchanged_before_any_repair', 'other_trainer_state_unchanged',
                     'rng_unchanged', 'input_files_unchanged')), '04B state/input hard check failed')
        require(all(cr['final_checks'][key] is True for key in
                    ('parameters_optimizer_gradients_restored_exactly', 'rng_and_other_trainer_state_exact',
                     'inputs_and_calibrations_unchanged', 'original_strict_script_and_04b_unchanged')),
                '04C state/input hard check failed')
        require(len(cr['batches']) == 8 and len(cp['rgb_batches']) == 8, 'Incomplete batch set')
        gradient_indices = [index for batch in cp['rgb_batches'] for index in batch]
        require(len(gradient_indices) == 32 and len(set(gradient_indices + observers)) == 40, 'Gradient/observer indices overlap')
        for number, batch in enumerate(cr['batches']):
            require(batch['batch'] == number and batch['rgb_indices'] == cp['rgb_batches'][number], 'Batch identity differs')
            require(batch['thermal_index'] == batch['rgb_indices'][0], 'IR endpoint is not first-view .1')
            require(batch['restoration_exact'] is True and batch['alpha0_parameters_bitwise_equal_to_theta_rgb'] is True, 'State restoration failed')
            for label in (*REFERENCE_BLOCKS, 'true_joint'):
                validate_records(batch[label]['records'], 4, observers, samples)
                require(all(record['rng_exact'] is True for record in batch[label]['records']), '04C RNG check failed')
        metadata = []
        for index in observers:
            frame = cp['selected_frames'][str(index)]
            match = re.search(r'_(left|right)_rgb_(\d+)\.png$', frame['rgb'])
            require(match is not None, 'Observer camera cannot be determined from filename')
            metadata.append({'observer_index': index, 'camera': match.group(1), 'raw_time_id': int(match.group(2)),
                             'timestamp': frame['timestamp']})
        inputs[iteration] = {'calibration': br, 'response': cr, 'observers': observers, 'metadata': metadata}
    require(inputs[15000]['metadata'] == inputs[30000]['metadata'], 'Snapshot observer identities differ')
    require('torch' not in sys.modules, 'Torch must not be imported')
    return inputs, hashes


def self_test():
    comparisons = {metric: {'signed_mean_difference': -1.1, 'ten_times_e': 1.0} for metric in METRICS}
    require(choose_joint(comparisons), 'Strictly passing selection rejected')
    for metric in METRICS:
        changed = {key: dict(value) for key, value in comparisons.items()}
        changed[metric]['signed_mean_difference'] = -1.0
        require(not choose_joint(changed), 'Equality threshold accepted')
    frame = lambda value, n: {'native_rgb_loss': value, 'gradient_abs_error_sum': value * n,
                             'gradient_samples': n, 'gradient_MAE': value}
    row = {'frames': {'0': frame(1.0, 3), '1': frame(3.0, 9)}}
    combined = aggregate_record(row, [0, 1])
    require(combined['native_rgb_loss_mean'] == 2.0 and combined['roi_gradient_MAE_pooled'] == 2.5,
            'Pooled ROI must not average frame means')
    observers = list(range(8))
    def records(value, count):
        return [{'repeat': r, 'frames': {str(i): frame(value, 3 + 3 * i) for i in observers}}
                for r in range(count)]
    batch = {key: {'records': records(1.0, 4)} for key in REFERENCE_BLOCKS}
    batch['true_joint'] = {'records': records(0.8, 4)}
    calibration = {'records': records(1.0, 16)}
    fold = analyze_fold(batch, calibration, observers, 7)
    require(fold['selected_endpoint'] == 'true_joint', 'Passing synthetic LOO failed')
    for record in batch['true_joint']['records']:
        record['frames']['7'] = frame(4.0, 24)
    changed = analyze_fold(batch, calibration, observers, 7)
    require(changed['selected_endpoint'] == fold['selected_endpoint'] and changed['selection'] == fold['selection'],
            'Held-out response leaked into selection')
    require(changed['held_out_contrasts']['selected_minus_rgb']['metrics'][METRICS[0]]['descriptive_label'] == 'increase',
            'Held-out degradation hidden')
    require(changed['held_out_contrasts']['selected_minus_always_joint']['identical_endpoint_by_definition'],
            'Identity contrast not marked')
    require('torch' not in sys.modules, 'Self-test imported Torch')
    return {'passed': True, 'in_memory_only': True, 'real_scientific_inputs_read': False,
            'checks': ['strict_joint_conjunction', 'equality_rejected_for_each_metric', 'roi_sample_pooling',
                       'held_out_values_cannot_change_selection', 'held_out_degradation_retained', 'identity_marked'],
            'script_sha256': sha(Path(__file__))}


def interpretation(result):
    lines = ['# 04C留一observer：事后探索结果', '',
             '规则在本次分析前固定，但原04C结果此前已经读过；这是旧数据的探索性重分析，不是新增独立验证。', '',
             '| 快照 | joint选择数/64 | selected−RGB ROI | always-joint−RGB ROI | selected−always-joint ROI | selected−RGB native |',
             '|---|---:|---:|---:|---:|---:|']
    for iteration in ITERATIONS:
        summary = result['snapshots'][str(iteration)]['pooled_held_out']
        contrasts = summary['contrasts']
        values = [contrasts[name]['roi_gradient_MAE_pooled_difference'] for name in
                  ('selected_minus_rgb', 'always_joint_minus_rgb', 'selected_minus_always_joint')]
        lines.append(f'| {iteration} | {summary["selected_joint_count"]}/64 | ' +
                     ' | '.join(f'{value:+.9g}' for value in values) +
                     f' | {contrasts["selected_minus_rgb"]["native_rgb_loss_mean_difference"]:+.9g} |')
    lines += ['', '负差表示误差减少；ROI按误差和/真实样本数池化，native等权平均。全部128个fold的选择子集、4/12/16原始聚合值、e各分量、严格门槛及留出响应在analysis.json，未按结果删项。', '',
              '8个observer为7右1左；两个快照来自同一seed、同一轨迹，复用这8个视图与8个梯度batch。每fold可能选不同端点，表中池化并不是某一个共同更新/模型的性能，不能把64个条件或128个fold当独立训练重复。', '',
              'held-out逐项给decrease/increase/unresolved描述，无CI或p值；10e经验范围没有概率保证。选择RGB时selected−RGB=0、选择joint时selected−always-joint=0均是端点相同的定义值，不是测得零噪声或证明保护完美；alpha0属于12次参考，不是独立控制。', '',
              '旧梯度/Adam端点仅生成一次，4/12次只是固定状态的前向重复，不能覆盖更新生成噪声。只使用真实RGB和true_joint，未用参数组/.5插值寻找更优方案。任何局部有利模式都不自动授权长训；新信息仍需预先固定、相机较均衡且不参与选择的训练内observer，同一次重建端点上重测两组，另行处理更新重复性。', '',
              '本脚本只读取JSON，未导入Torch、读图像、加载checkpoint、运行GPU或读取验证/官方质量；输入SHA及执行前后未变检查随结果保存。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    output, explanation = OUT / 'analysis.json', OUT / 'INTERPRETATION.md'
    require(not output.exists() and not explanation.exists(), 'Refusing to overwrite scientific output')
    try:
        inputs, hashes = load_inputs()  # Validate both complete inputs before any selection.
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise SystemExit(json.dumps({'status': 'not_executable', 'scientific_analysis_performed': False,
                                     'error_type': type(error).__name__, 'error': str(error)})) from error
    result = {'schema': 'observer_transfer_exploratory.v1', 'status': 'complete',
              'created_at': datetime.datetime.now().astimezone().isoformat(),
              'post_hoc': True, 'independent_validation': False, 'training_authorized': False,
              'selection_rule': 'true_joint iff both selection-subset mean differences < -10 * their empirical e; otherwise RGB',
              'snapshots': {}, 'input_sha256': hashes}
    for iteration in ITERATIONS:
        data = inputs[iteration]
        rows, all_folds = [], []
        for batch in data['response']['batches']:
            folds = [analyze_fold(batch, data['calibration'], data['observers'], observer) for observer in data['observers']]
            rows.append({'batch': batch['batch'], 'rgb_indices': batch['rgb_indices'],
                         'thermal_index': batch['thermal_index'], 'folds': folds,
                         'pooled_held_out': aggregate_folds(folds)})
            all_folds.extend(folds)
        result['snapshots'][str(iteration)] = {'observer_metadata': data['metadata'],
                                             'camera_counts': dict(Counter(item['camera'] for item in data['metadata'])),
                                             'batches': rows, 'pooled_held_out': aggregate_folds(all_folds)}
    require(all(sha(path) == digest for path, digest in hashes.items()), 'An input changed during analysis')
    require('torch' not in sys.modules, 'Torch imported during analysis')
    result.update(all_inputs_unchanged_after_analysis=True, torch_imported=False, images_read=False,
                  checkpoints_read=False, gpu_used=False, validation_or_official_metrics_read=False,
                  total_folds=128, confidence_intervals_computed=False, p_values_computed=False)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    with explanation.open('x', encoding='utf-8') as stream:
        stream.write(interpretation(result))
    print(json.dumps({'status': result['status'], 'total_folds': 128, 'output': str(output),
                      'sha256': sha(output), 'torch_imported': False}))


if __name__ == '__main__':
    main()
