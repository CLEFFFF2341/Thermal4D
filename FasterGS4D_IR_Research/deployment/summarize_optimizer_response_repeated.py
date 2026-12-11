"""CPU-only, complete-pair descriptive summary of the preregistered 04C probe.

No Torch import, model load, rendering, optimizer operation or algorithm selection.
--self-test uses in-memory synthetic fixtures and writes no scientific outputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import probe_optimizer_response_repeated as response

ROOT = response.ROOT
GROUPS = (*response.base.SHARED, 'all_shared')
ALPHAS = ('0.5', '1.0')
ITERATIONS = (15000, 30000)
LABELS = ('observable_decrease', 'observable_increase', 'unresolved_at_observed_precision')
FINAL_CHECKS = ('parameters_optimizer_gradients_restored_exactly', 'rng_and_other_trainer_state_exact',
                'inputs_and_calibrations_unchanged', 'original_strict_script_and_04b_unchanged')


def distribution(values):
    assert values and all(math.isfinite(value) for value in values)
    return {'count': len(values), 'mean': math.fsum(values) / len(values),
            'median': statistics.median(values), 'min': min(values), 'max': max(values),
            'negative': sum(value < 0 for value in values), 'positive': sum(value > 0 for value in values),
            'zero': sum(value == 0 for value in values)}


def directions(comparisons):
    assert len(comparisons) == 8
    components = sorted(set().union(*(row['empirical_noise_components'] for row in comparisons)))
    return {'signed_mean_difference_across_fixed_minibatches': distribution([row['signed_mean_difference'] for row in comparisons]),
            'descriptive_direction_counts': {label: sum(row['descriptive_label'] == label for row in comparisons) for label in LABELS},
            'empirical_noise_e_across_fixed_minibatches': distribution([row['empirical_noise_e'] for row in comparisons]),
            'noise_component_distributions': {key: distribution([row['empirical_noise_components'][key] for row in comparisons])
                                             for key in components},
            'zero_observed_noise_batches': sum(row['zero_fluctuation_observed'] for row in comparisons),
            'no_independent_model_or_confidence_interval_claim': True}


def check_state(state, observers, calibration):
    records = state['records']
    assert len(records) == 4 and [row['repeat'] for row in records] == list(range(4))
    for row in records:
        assert row['rng_exact'] is True and list(row['frames']) == [str(i) for i in observers]
        for index, frame in row['frames'].items():
            assert frame['gradient_samples'] == calibration['records'][0]['frames'][index]['gradient_samples'] > 0
            assert all(math.isfinite(frame[key]) for key in (*response.FRAME_METRICS, 'gradient_abs_error_sum'))
            assert frame['gradient_MAE'] == frame['gradient_abs_error_sum'] / frame['gradient_samples']
        expected = response.repeat.aggregate(row['frames'])
        for key in ('difference_from_rgb_pre_first', 'difference_from_true_joint_first'):
            if key in next(iter(row['frames'].values())):
                alternate = {index: {**frame, 'difference_from_first': frame[key]} for index, frame in row['frames'].items()}
                expected[key] = response.repeat.aggregate(alternate)['difference_from_first']
        assert row['aggregate'] == expected, 'Aggregate differs from stored per-observer values'
    assert state['summary'] == response.summarize_state(state, observers)


def validate_result(protocol, result, calibration, iteration):
    batches, observers = response.base.select_frames()
    assert iteration in ITERATIONS and protocol['name'] == 'val_ir_s1'
    assert result['snapshot_iteration'] == protocol['snapshot_iteration'] == iteration
    assert protocol['rgb_batches'] == batches and protocol['thermal_indices'] == [row[0] for row in batches]
    assert protocol['observer_indices'] == observers and protocol['groups'] == list(GROUPS)
    assert protocol['alphas'] == [.5, 1.] and protocol['repeats_per_state'] == 4 and protocol['reference_repeats'] == 12
    assert protocol['strict_04_and_04b_unchanged'] is True
    assert result['complete'] is True and 'error' not in result and 'final_check_error' not in result
    assert all(result['final_checks'][key] is True for key in FINAL_CHECKS)
    assert result['final_checks']['model_saved'] is False
    assert result['frozen_parameter_optimizer_sha256'] == calibration['parameter_optimizer_sha256_before']
    assert result['frozen_rng_sha256'] == calibration['rng_sha256_before']
    assert len(result['batches']) == 8 and [row['batch'] for row in result['batches']] == list(range(8))
    check_state(result['theta0'], observers, calibration)
    for row, indices in zip(result['batches'], batches):
        assert row['rgb_indices'] == indices and row['thermal_index'] == indices[0]
        assert row['restoration_exact'] is True and row['alpha0_parameters_bitwise_equal_to_theta_rgb'] is True
        assert row['all_shared_alpha1_actual_rgb_inputs_bitwise_equal_to_joint'] is True
        assert list(row['interventions']) == list(GROUPS)
        assert row['gradient_statistics'].keys() == result['optimizer'].keys()
        assert row['rgb_optimizer_steps'].keys() == row['joint_optimizer_steps'].keys() == result['optimizer'].keys()
        assert all(math.isfinite(row[key]) for key in ('rgb_loss_at_theta0', 'weighted_ir_loss_at_theta0'))
        for name, optimizer in result['optimizer'].items():
            gradient = row['gradient_statistics'][name]
            flags = gradient['raw_rgb_vs_weighted_ir_gradients']
            nonempty = math.prod(optimizer['shape']) > 0
            assert row['rgb_optimizer_steps'][name] == optimizer['step'] + int(not flags['left_unused'] and nonempty)
            assert row['joint_optimizer_steps'][name] == optimizer['step'] + int((not flags['left_unused'] or not flags['right_unused']) and nonempty)
            assert all(math.isfinite(gradient[key]) for key in ('rgb_gradient_dot_extra_ir_increment',
                'rgb_gradient_dot_rgb_increment', 'rgb_gradient_dot_joint_increment', 'extra_ir_increment_norm'))
        for name in ('rgb_pre', 'true_joint', 'alpha0', 'rgb_post'):
            check_state(row[name], observers, calibration)
        references = [row[name] for name in ('rgb_pre', 'alpha0', 'rgb_post')]
        assert row['reference_block_summaries'] == [item['summary'] for item in references]
        for state, key in (('true_joint', 'true_joint_vs_rgb_reference'), ('alpha0', 'alpha0_vs_overlapping_rgb_reference')):
            assert row[key] == response.compare_state(row[state], references, calibration, observers)
        for group in GROUPS:
            assert list(row['interventions'][group]) == list(ALPHAS)
            for alpha in ALPHAS:
                state = row['interventions'][group][alpha]
                check_state(state, observers, calibration)
                joint = row['true_joint'] if group == 'all_shared' and alpha == '1.0' else None
                assert state['comparison_to_rgb_reference'] == response.compare_state(state, references, calibration, observers, joint)
        for metric in response.AGGREGATE_METRICS:
            alpha0, pre = response.series(row['alpha0'], metric), response.series(row['rgb_pre'], metric)
            expected = {'alpha0_mean_minus_pre_mean': response.stats(alpha0)['mean'] - response.stats(pre)['mean'],
                        'combined_8_range': response.stats(alpha0 + pre)['range']}
            assert row['alpha0_vs_pre_same_state_comparison']['aggregate'][metric] == expected


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_historical_sources(protocols):
    expected = protocols[0]['source_sha256']
    assert all(protocol['source_sha256'] == expected for protocol in protocols)
    audits = {}
    for commit in dict.fromkeys(protocol['git_commit'] for protocol in protocols):
        resolved = subprocess.check_output(['git', 'rev-parse', '--verify', commit + '^{commit}'], cwd=ROOT, text=True).strip()
        assert resolved == commit
        paths = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', commit, '--', 'src'], cwd=ROOT, text=True).splitlines()
        assert set(paths) == set(expected), 'Historical tracked-source set differs'
        hashes, blob_hashes, crlf_reconstructed = {}, {}, []
        for name in paths:
            blob = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)
            blob_hashes[name] = hashlib.sha256(blob).hexdigest()
            hashes[name] = blob_hashes[name]
            if hashes[name] != expected[name]:
                # Windows checkout EOLs differ from some historical LF Git blobs.
                # No whitespace/content normalization is accepted beyond this exact reconstruction.
                assert b'\r' not in blob and b'\x00' not in blob, (commit, name)
                hashes[name] = hashlib.sha256(blob.replace(b'\n', b'\r\n')).hexdigest()
                assert hashes[name] == expected[name], (commit, name, 'not a pure LF-to-CRLF checkout difference')
                crlf_reconstructed.append(name)
        assert hashes == expected, f'Historical source SHA mismatch at {commit}'
        audits[commit] = {'git_object_contents_and_exact_checkout_sha256_verified': True, 'source_files': len(hashes),
            'raw_git_blob_sha256': blob_hashes, 'lf_to_crlf_checkout_reconstruction_paths': crlf_reconstructed}
    current = response.tracked_sources()
    return expected, {'historical_commits': audits, 'historical_source_sha256': expected,
        'current_worktree_comparison_is_not_a_run_validity_check': True,
        'current_tracked_hash_changes': {name: {'historical': expected[name], 'current_at_analysis': current[name]}
                                       for name in expected.keys() & current.keys() if expected[name] != current[name]},
        'current_tracked_source_additions': sorted(current.keys() - expected.keys()),
        'current_tracked_source_removals': sorted(expected.keys() - current.keys()),
        'current_git_dirty': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).splitlines()}


def load_complete_pair(directories):
    """Require both complete results before computing any descriptive summary."""
    import yaml
    runs, protected, provenance = {}, {}, {}
    for iteration in ITERATIONS:
        directory = directories[iteration].resolve()
        paths = {name: directory / name for name in ('protocol.json', 'result.json', 'input_image_sha256.json')}
        assert all(path.is_file() for path in paths.values()), f'Missing complete inputs: {directory}'
        runs[iteration] = {name: read_json(path) for name, path in paths.items()}
        result = runs[iteration]['result.json']
        assert result['complete'] is True and all(result['final_checks'][key] is True for key in FINAL_CHECKS)
        assert len(result['batches']) == 8, f'Incomplete fixed minibatches: {iteration}'
        provenance[str(iteration)] = {str(path): response.base.sha256(path) for path in paths.values()}
        protected.update(provenance[str(iteration)])
    config_path = ROOT / 'configs/val_ir_s1.yaml'
    config = yaml.safe_load(config_path.read_text())
    manifest_path = Path(config['DATASET']['PATH']) / 'alignment.json'
    manifest = read_json(manifest_path)
    sources, source_audit = audit_historical_sources([run['protocol.json'] for run in runs.values()])
    batches, observers = response.base.select_frames()
    calibrations, bindings = response.load_calibrations(response.base.sha256(config_path), response.base.sha256(manifest_path), sources, observers)
    files = {'config': config_path, 'manifest': manifest_path, 'script': Path(response.__file__),
        'base_helper': Path(response.base.__file__), 'repeat_helper': Path(response.repeat.__file__),
        'evaluator': ROOT / 'deployment/evaluate.py', 'protocol_04c': ROOT / 'reports/PROTOCOL_04C_REPEATED_RESPONSE.md',
        'protocol_04': ROOT / 'reports/PROTOCOL_04_DIAGNOSTIC.md', 'protocol_04b': ROOT / 'reports/PROTOCOL_04B_RENDER_REPEATABILITY.md'}
    hashes = {key: response.base.sha256(path) for key, path in files.items()}
    protected.update({str(path): hashes[key] for key, path in files.items()})
    selected = [index for batch in batches for index in batch] + observers
    frames = {str(index): manifest['train'][index] for index in selected}
    expected_images = set()
    for frame in frames.values():
        for kind in ('rgb', 'thermal'):
            path = Path(frame[kind])
            if not path.is_absolute():
                path = Path(config['DATASET']['PATH']) / kind / path
            expected_images.add(str(path.resolve()))
    for iteration, run in runs.items():
        protocol, result, images = run['protocol.json'], run['result.json'], run['input_image_sha256.json']
        assert protocol['source_sha256'] == sources
        assert protocol['selected_frames'] == frames
        assert all(protocol['input_sha256'][key] == value for key, value in hashes.items())
        assert protocol['input_sha256']['snapshot'] == bindings[iteration]['snapshot_sha256']
        assert protocol['calibration_bindings'] == {str(key): value for key, value in bindings.items()}
        assert result['native_binary_sha256'] == bindings[iteration]['native_binary_sha256']
        assert set(images) == expected_images and len(images) == 80
        assert all(response.base.sha256(path) == value for path, value in images.items())
        protected.update(images)
        validate_result(protocol, result, calibrations[iteration], iteration)
    for binding in bindings.values():
        protected.update(binding['files'])
        protected[binding['snapshot']] = binding['snapshot_sha256']
        protected.update(binding['native_binary_sha256'])
        protected.update(binding['image_sha256'])
    return {iteration: run['result.json'] for iteration, run in runs.items()}, calibrations, provenance, protected, source_audit


def summarize_comparisons(comparisons, observers):
    return {'aggregate': {metric: directions([row['aggregate'][metric] for row in comparisons]) for metric in response.AGGREGATE_METRICS},
            'per_observer': {str(index): {metric: directions([row['per_frame'][str(index)][metric] for row in comparisons])
                             for metric in response.FRAME_METRICS} for index in observers}}


def first_order(row, group, alpha):
    names = response.base.SHARED if group == 'all_shared' else (group,)
    return float(alpha) * math.fsum(row['gradient_statistics'][name]['rgb_gradient_dot_extra_ir_increment'] for name in names)


def raw_control(states, anchor):
    values = [record['aggregate'][anchor] for state in states for record in state['records']]
    return {'fixed_batch_repeat_count': len(values),
            'raw_max_abs': distribution([value['raw_max_abs'] for value in values]),
            'raw_mean_abs': distribution([value['raw_mean_abs'] for value in values]),
            'quantized_max_abs_levels': distribution([value['quantized_max_abs_levels'] for value in values]),
            'bitwise_equal_count': sum(value['bitwise_equal_to_first'] for value in values),
            'old_raw_tolerance_satisfied_count_auxiliary_only': sum(value['raw_max_abs'] <= 1e-6 and value['raw_mean_abs'] <= 1e-8 for value in values),
            'does_not_reclassify_original_strict_failure': True}


def summarize_snapshot(result, calibration):
    rows, observers = result['batches'], response.base.select_frames()[1]
    summary = {'snapshot_iteration': result['snapshot_iteration'], 'groups': {},
               'theta0_04b_scalar_ranges': calibration['summary']['aggregate_metric_ranges'],
               'theta0_04c_summary': result['theta0']['summary']}
    for group in GROUPS:
        summary['groups'][group] = {}
        for alpha in ALPHAS:
            comparisons = [row['interventions'][group][alpha]['comparison_to_rgb_reference'] for row in rows]
            entry = summarize_comparisons(comparisons, observers)
            entry['first_order_rgb_minibatch_proxy'] = distribution([first_order(row, group, alpha) for row in rows])
            entry['all_fixed_minibatches'] = [{'batch': row['batch'], 'rgb_indices': row['rgb_indices'],
                'first_order_rgb_minibatch_proxy': first_order(row, group, alpha), 'comparison': comparison}
                for row, comparison in zip(rows, comparisons)]
            if group == 'all_shared' and alpha == '1.0':
                entry['assembled_minus_true_joint_mean'] = {
                    'aggregate': {metric: distribution([row['aggregate'][metric]['joint_equivalent_state_comparison']['assembled_minus_true_joint_mean']
                                                       for row in comparisons]) for metric in response.AGGREGATE_METRICS},
                    'per_observer': {str(index): {metric: distribution([row['per_frame'][str(index)][metric]['joint_equivalent_state_comparison']['assembled_minus_true_joint_mean']
                                                        for row in comparisons]) for metric in response.FRAME_METRICS} for index in observers}}
            summary['groups'][group][alpha] = entry
    summary['controls'] = {
        'alpha0_vs_rgb_pre_raw': raw_control([row['alpha0'] for row in rows], 'difference_from_rgb_pre_first'),
        'rgb_post_vs_rgb_pre_raw': raw_control([row['rgb_post'] for row in rows], 'difference_from_rgb_pre_first'),
        'assembled_vs_true_joint_raw': raw_control([row['interventions']['all_shared']['1.0'] for row in rows], 'difference_from_true_joint_first'),
        'alpha0_vs_overlapping_rgb_reference': summarize_comparisons([row['alpha0_vs_overlapping_rgb_reference'] for row in rows], observers),
        'true_joint_vs_rgb_reference': summarize_comparisons([row['true_joint_vs_rgb_reference'] for row in rows], observers),
        'all_fixed_minibatches': [{'batch': row['batch'], 'alpha0_comparison': row['alpha0_vs_overlapping_rgb_reference'],
            'true_joint_comparison': row['true_joint_vs_rgb_reference'], 'reference_block_summaries': row['reference_block_summaries'],
            'alpha0_vs_pre_same_state_comparison': row['alpha0_vs_pre_same_state_comparison']} for row in rows],
        'alpha0_reference_overlap': True,
        'all_alpha0_parameters_and_assembled_joint_rgb_inputs_bitwise_equal': True}
    summary['raw_gradient_and_native_increment_statistics'] = [{'batch': row['batch'], 'groups': row['gradient_statistics']} for row in rows]
    return summary


def markdown(summary):
    lines = ['# 04C 固定优化器响应：完整描述汇总', '',
        '两份快照均完成全部 8 个固定梯度批次 × 8 组 × 2 个比例；运行记录对应 Git 提交的源码、配置、协议、校准、输入哈希及最终状态检查已核验。当前工作区已进入下一轮，源码差异单独记录，不冒充探针运行源码。', '',
        '所有变化均相对 θRGB 的 pre/alpha0/post 共 12 遍参考，各干预测 4 遍。表中 Δ 为干预均值减参考均值，负值表示该训练内观测量下降。↓/↑/? 分别是按预注册差范围及 10e 规则可辨下降、可辨上升、观察精度下未分辨的固定批次数，不是显著性检验。', '',
        '八个批次共用同一已训练模型，八个观测帧也不是独立训练模型；不计算置信区间，不推断种子或场景泛化，不自动选择算法。原 strict 探针的失败保持不变。', '',
        '一阶量为原始 θ0 上该梯度批次的 gRGB 与 α·P组(θjoint−θRGB) 的内积；不是观测帧梯度、不是实际有限步损失变化。α=.5 的线性缩放也不校正参数加法舍入。全部组使用保存快照的 LR，这是条件诊断，不是真实下一迭代。', '']
    def delta(entry):
        value = entry['signed_mean_difference_across_fixed_minibatches']
        return '/'.join(f'{value[key]:.6e}' for key in ('mean', 'median', 'min', 'max'))
    def count(entry):
        value = entry['descriptive_direction_counts']
        return '/'.join(str(value[key]) for key in LABELS)
    for iteration in ITERATIONS:
        snap = summary['snapshots'][str(iteration)]
        lines.extend([f'## 快照 {iteration}', '',
            'Δ 单元格为八个固定批次的 mean/median/min/max；一阶列是负/正/零个数。', '',
            '| 参数组 | α | Δ原生RGB损失 mean/median/min/max | ↓/↑/? | Δ固定ROI梯度MAE mean/median/min/max | ↓/↑/? | 一阶负/正/零 |',
            '|---|---:|---|---|---|---|---|'])
        for group in GROUPS:
            for alpha in ALPHAS:
                entry = snap['groups'][group][alpha]
                loss, roi = (entry['aggregate'][key] for key in response.AGGREGATE_METRICS)
                order = entry['first_order_rgb_minibatch_proxy']
                signs = '/'.join(str(order[key]) for key in ('negative', 'positive', 'zero'))
                lines.append(f'| {group} | {alpha} | {delta(loss)} | {count(loss)} | {delta(roi)} | {count(roi)} | {signs} |')
        lines.extend(['', '下表保留每组/比例的最大经验噪声 e；各分量、参考及干预范围、逐批有符号差与逐观测帧计数均见 JSON。', '',
            '| 参数组 | α | RGB e最大值 | ROI e最大值 |', '|---|---:|---:|---:|'])
        for group in GROUPS:
            for alpha in ALPHAS:
                entry = snap['groups'][group][alpha]['aggregate']
                values = [entry[metric]['empirical_noise_e_across_fixed_minibatches']['max'] for metric in response.AGGREGATE_METRICS]
                lines.append(f'| {group} | {alpha} | {values[0]:.6e} | {values[1]:.6e} |')
        lines.extend(['', '04B 对应 θ0 标量范围：' + '；'.join(f'{metric}={value["range"]:.6e}' for metric, value in snap['theta0_04b_scalar_ranges'].items()) + '。', '',
            '| 同状态控制 | raw最大绝对差 | raw平均绝对差最大值 | 量化最大差级数 | 满足原raw容差/32（仅附加事实） |',
            '|---|---:|---:|---:|---:|'])
        for key in ('alpha0_vs_rgb_pre_raw', 'rgb_post_vs_rgb_pre_raw', 'assembled_vs_true_joint_raw'):
            value = snap['controls'][key]
            lines.append(f'| {key} | {value["raw_max_abs"]["max"]:.6e} | {value["raw_mean_abs"]["max"]:.6e} | {value["quantized_max_abs_levels"]["max"]} | {value["old_raw_tolerance_satisfied_count_auxiliary_only"]}/32 |')
        lines.extend(['', 'all_shared α=1 拼装状态减真实 joint 的标量均值差（八个固定批次 mean/median/min/max）：', ''])
        for metric, value in snap['groups']['all_shared']['1.0']['assembled_minus_true_joint_mean']['aggregate'].items():
            lines.append('- ' + metric + ': ' + '/'.join(f'{value[key]:.6e}' for key in ('mean', 'median', 'min', 'max')))
        lines.extend(['', 'alpha0 是参考的组成部分，其比较存在重叠；JSON 另保留 alpha0−pre 和 pre/alpha0/post 三块原始范围。拼装与真实 joint 的 RGB 输入张量逐位相等，渲染差仍按实测公开。', ''])
    lines.extend(['完整逐观测帧汇总、全部逐批标量差与噪声分量、一阶量及原梯度/原生增量统计位于同目录 `summary.json`。这份报告不把观测下降解释为从头训练改进，也不启动任何算法。', ''])
    return '\n'.join(lines)


def synthetic_fixture(iteration):
    """Only in memory; no fake run directory or scientific result is written."""
    batches, observers = response.base.select_frames()
    difference = {'channel_samples': 3, 'pixels': 1, 'raw_abs_sum': 0., 'raw_max_abs': 0., 'raw_mean_abs': 0.,
        'raw_nonzero_channels': 0, 'raw_nonzero_pixels': 0, 'raw_max_location': None,
        'quantized_abs_sum_levels': 0., 'quantized_max_abs_levels': 0, 'quantized_mean_abs_levels': 0.,
        'quantized_nonzero_channels': 0, 'quantized_nonzero_pixels': 0, 'bitwise_equal_to_first': True}
    def state(value):
        records = []
        for repetition in range(4):
            frames = {str(index): {'gradient_samples': 8, 'gradient_abs_error_sum': 8 * value,
                'gradient_MAE': value, 'native_rgb_loss': value,
                **{key: copy.deepcopy(difference) for key in ('difference_from_first', 'difference_from_rgb_pre_first', 'difference_from_true_joint_first')}} for index in observers}
            aggregate = response.repeat.aggregate(frames)
            for key in ('difference_from_rgb_pre_first', 'difference_from_true_joint_first'):
                aggregate[key] = copy.deepcopy(aggregate['difference_from_first'])
            records.append({'repeat': repetition, 'frames': frames, 'aggregate': aggregate, 'rng_exact': True})
        result = {'records': records}
        result['summary'] = response.summarize_state(result, observers)
        return result
    calibration = {'parameter_optimizer_sha256_before': 'synthetic-parameters', 'rng_sha256_before': 'synthetic-rng',
        'records': [state(1.)['records'][0]], 'summary': {
            'aggregate_metric_ranges': {metric: {'range': .001} for metric in response.AGGREGATE_METRICS},
            'per_frame': {str(index): {'native_rgb_loss': {'range': .001}, 'roi_gradient_MAE': {'range': .001}} for index in observers}}}
    protocol = {'name': 'val_ir_s1', 'snapshot_iteration': iteration, 'rgb_batches': batches,
        'thermal_indices': [row[0] for row in batches], 'observer_indices': observers, 'groups': list(GROUPS),
        'alphas': [.5, 1.], 'repeats_per_state': 4, 'reference_repeats': 12, 'strict_04_and_04b_unchanged': True}
    result = {'complete': True, 'snapshot_iteration': iteration, 'final_checks': {**dict.fromkeys(FINAL_CHECKS, True), 'model_saved': False},
        'frozen_parameter_optimizer_sha256': 'synthetic-parameters', 'frozen_rng_sha256': 'synthetic-rng',
        'optimizer': {group: {'step': iteration, 'shape': [1]} for group in response.base.SHARED}, 'theta0': state(1.), 'batches': []}
    for number, indices in enumerate(batches):
        row = {'batch': number, 'rgb_indices': indices, 'thermal_index': indices[0], 'restoration_exact': True,
            'alpha0_parameters_bitwise_equal_to_theta_rgb': True, 'all_shared_alpha1_actual_rgb_inputs_bitwise_equal_to_joint': True,
            'rgb_loss_at_theta0': 1., 'weighted_ir_loss_at_theta0': .125,
            'rgb_optimizer_steps': dict.fromkeys(response.base.SHARED, iteration + 1),
            'joint_optimizer_steps': dict.fromkeys(response.base.SHARED, iteration + 1),
            'gradient_statistics': {group: {'raw_rgb_vs_weighted_ir_gradients': {'left_unused': False, 'right_unused': False},
                'rgb_gradient_dot_extra_ir_increment': -.125, 'rgb_gradient_dot_rgb_increment': -.25,
                'rgb_gradient_dot_joint_increment': -.375, 'extra_ir_increment_norm': .125} for group in response.base.SHARED},
            'rgb_pre': state(1.), 'alpha0': state(1.), 'rgb_post': state(1.), 'true_joint': state(.75), 'interventions': {}}
        references = [row[key] for key in ('rgb_pre', 'alpha0', 'rgb_post')]
        row['reference_block_summaries'] = [value['summary'] for value in references]
        for key, label in (('true_joint', 'true_joint_vs_rgb_reference'), ('alpha0', 'alpha0_vs_overlapping_rgb_reference')):
            row[label] = response.compare_state(row[key], references, calibration, observers)
        row['alpha0_vs_pre_same_state_comparison'] = {'aggregate': {metric: {'alpha0_mean_minus_pre_mean': 0., 'combined_8_range': 0.}
                                                                  for metric in response.AGGREGATE_METRICS}}
        for group in GROUPS:
            row['interventions'][group] = {}
            for alpha in ALPHAS:
                candidate = state(.875 if alpha == '0.5' else .75)
                candidate['comparison_to_rgb_reference'] = response.compare_state(candidate, references, calibration, observers,
                    row['true_joint'] if group == 'all_shared' and alpha == '1.0' else None)
                row['interventions'][group][alpha] = candidate
        result['batches'].append(row)
    return protocol, result, calibration


def self_test():
    for iteration in ITERATIONS:
        protocol, result, calibration = synthetic_fixture(iteration)
        validate_result(protocol, result, calibration, iteration)
        summary = summarize_snapshot(result, calibration)
        assert list(summary['groups']) == list(GROUPS)
        for group in GROUPS:
            for alpha in ALPHAS:
                row = summary['groups'][group][alpha]
                assert row['aggregate']['native_rgb_loss_mean']['descriptive_direction_counts']['observable_decrease'] == 8
                assert row['first_order_rgb_minibatch_proxy']['negative'] == 8
                assert len(row['per_observer']) == len(row['all_fixed_minibatches']) == 8
    cases = {
        'incomplete_run': lambda value: value.update(complete=False),
        'missing_batch': lambda value: value['batches'].pop(),
        'missing_alpha': lambda value: value['batches'][0]['interventions']['spatial_means'].pop('0.5'),
        'failed_final_state': lambda value: value['final_checks'].update(parameters_optimizer_gradients_restored_exactly=False),
        'mismatched_state_hash': lambda value: value.update(frozen_rng_sha256='wrong'),
        'tampered_scalar': lambda value: value['batches'][0]['interventions']['spatial_means']['1.0']['comparison_to_rgb_reference']['aggregate']['native_rgb_loss_mean'].update(signed_mean_difference=123.),
        'wrong_optimizer_step': lambda value: value['batches'][0]['rgb_optimizer_steps'].update(spatial_means=0),
        'failed_joint_input_identity': lambda value: value['batches'][0].update(all_shared_alpha1_actual_rgb_inputs_bitwise_equal_to_joint=False),
    }
    for name, mutate in cases.items():
        changed = copy.deepcopy(result)
        mutate(changed)
        try:
            validate_result(protocol, changed, calibration, 30000)
        except (AssertionError, KeyError):
            pass
        else:
            raise AssertionError(f'Invalid synthetic fixture accepted: {name}')
    assert 'torch' not in sys.modules
    return {'cpu_self_test_passed': True, 'both_snapshot_schema_and_full_summary_checked': True,
        'reject_cases': list(cases), 'torch_imported': False, 'gpu_used': False,
        'synthetic_scientific_outputs_written': False, 'script_sha256': response.base.sha256(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run15000', type=Path, default=ROOT / 'reports/optimizer_response_repeated_s1_15000')
    parser.add_argument('--run30000', type=Path, default=ROOT / 'reports/optimizer_response_repeated_s1_30000')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/optimizer_response_repeated_summary')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    results, calibrations, provenance, protected, source_audit = load_complete_pair({15000: args.run15000, 30000: args.run30000})
    out = args.out.resolve()
    assert out.is_relative_to(ROOT / 'reports')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite analysis: {out}')
    summary = {'all_required_complete_inputs_validated': True,
        'snapshots': {str(iteration): summarize_snapshot(results[iteration], calibrations[iteration]) for iteration in ITERATIONS},
        'input_file_sha256': provenance, 'analysis_script_sha256': response.base.sha256(Path(__file__)),
        'historical_source_audit': source_audit,
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_dirty': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).splitlines(),
        'first_order_scope': 'alpha times gRGB(theta0) dot grouped(theta_joint-theta_RGB), on the gradient minibatch, not observer derivatives; no alpha-half arithmetic-rounding correction',
        'original_strict_failure_unchanged': True, 'algorithm_auto_selection': False,
        'confidence_intervals_or_independent_trained_model_claim': False, 'torch_imported': False, 'gpu_used': False}
    assert all(response.base.sha256(path) == value for path, value in protected.items()), 'An input changed during analysis'
    assert 'torch' not in sys.modules
    summary['all_inputs_unchanged_after_analysis'] = True
    out.mkdir(parents=True, exist_ok=True)
    response.base.write_json(out / 'summary.json', summary)
    (out / 'README_zh.md').write_text(markdown(summary), encoding='utf-8')
    print(json.dumps({'complete': True, 'snapshots': list(ITERATIONS), 'groups_per_snapshot': 8,
        'alphas_per_group': 2, 'fixed_minibatches': 8, 'observers': 8, 'gpu_used': False, 'out': str(out)}, indent=2))


if __name__ == '__main__':
    main()
