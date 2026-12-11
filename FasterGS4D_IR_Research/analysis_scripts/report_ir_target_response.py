"""Summarize four completed Phase11 responses; stdlib only, no GPU/model/image IO.

Recompute the registered descriptive comparisons from stored scalar records.
This is not a quality evaluator, training gate, or claim of statistical evidence.
Incomplete or inconsistent inputs are rejected before any report is written.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys

STATES = ('C15', 'C30', 'W15', 'W30')
OBSERVERS = (80, 240, 402, 564, 79, 241, 401, 563)
BATCHES = ((65, 246, 566, 601), (495, 517, 132, 509),
           (25, 448, 242, 440), (157, 27, 430, 628),
           (553, 388, 406, 277), (225, 244, 466, 153),
           (535, 578, 216, 376), (197, 404, 492, 298))
WRONG_TARGETS = (387, 173, 347, 479, 231, 547, 213, 519)
SNAPSHOTS = dict(zip(STATES, (
    '1d16dcac0dc42f5fd85585756098edf49a7bef7f0bcc2c660e38fb855c491b90',
    'c564cac319f65b6dab7bbb5624d5c80905f36dc96c89789c8bfcb1eab87e119e',
    'f045ba7721d2bbac202a95180772613a641e0aab221567c2d56cf5ce9d0770ef',
    'bd09d05a4471a08109280cc02a44e2d7fcc45a9b959216bea3c2d381a4375649')))
METRICS = ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled')
FRAME_METRICS = dict(zip(METRICS, ('native_rgb_loss', 'gradient_MAE')))
COMPARISONS = {'correct_minus_rgb': ('C', 'R'),
               'wrong_minus_rgb': ('W', 'R'),
               'correct_minus_wrong': ('C', 'W')}
BLOCK_ORDERS = (('R_pre', 'C', 'R_mid', 'W', 'R_post'),
                ('R_pre', 'W', 'R_mid', 'C', 'R_post'))
LABELS = ('decrease', 'increase', 'unresolved')
LABEL_ZH = {'decrease': '降', 'increase': '升', 'unresolved': '未分辨'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    require(type(value) in (float, int) and math.isfinite(value), 'Nonfinite/non-numeric scalar')
    return value


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def close(actual, expected, context):
    """Arithmetic cross-check only; never used to decide an empirical label."""
    finite(actual); finite(expected)
    require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15),
            f'Stored/recomputed scalar differs: {context}: {actual!r} != {expected!r}')


def mean(values):
    require(bool(values), 'Empty series')
    return math.fsum(finite(value) for value in values) / len(values)


def span(values):
    return max(values) - min(values)


def describe(a, b, calibration, rgb_blocks):
    reference = [value for block in rgb_blocks for value in block]
    delta = mean(a) - mean(b)
    observed = [min(a) - max(b), max(a) - min(b)]
    components = {
        'theta0_16_range': span(calibration), 'A_range': span(a), 'B_range': span(b),
        'rgb_reference_12_range': span(reference),
        'rgb_reference_block_mean_range': span([mean(block) for block in rgb_blocks])}
    e = max(components.values())
    resolved = (observed[1] < 0 or observed[0] > 0) and abs(delta) > 10 * e
    return {'signed_mean_difference': delta, 'observed_difference_range': observed,
            'empirical_noise_components': components, 'empirical_noise_e': e,
            'ten_times_e': 10 * e,
            'descriptive_label': ('decrease' if delta < 0 else 'increase') if resolved else 'unresolved',
            'zero_fluctuation_observed': e == 0}


def validate_record(record, repeat, sample_counts):
    require(record['repeat'] == repeat and type(record['repeat']) is int, 'Repeat order differs')
    frames = record['frames']
    require(set(frames) == {str(index) for index in OBSERVERS}, 'Observer set differs')
    for index in OBSERVERS:
        frame = frames[str(index)]
        count = frame['gradient_samples']
        require(type(count) is int and count > 0, 'Invalid ROI sample count')
        if index in sample_counts:
            require(count == sample_counts[index], 'ROI sample count changed across endpoints/repeats')
        else:
            sample_counts[index] = count
        finite(frame['native_rgb_loss'])
        require(finite(frame['gradient_abs_error_sum']) >= 0, 'Negative absolute error')
        close(frame['gradient_MAE'], frame['gradient_abs_error_sum'] / count, 'frame ROI sufficient statistics')
    total_samples = sum(frames[str(index)]['gradient_samples'] for index in OBSERVERS)
    total_error = math.fsum(frames[str(index)]['gradient_abs_error_sum'] for index in OBSERVERS)
    aggregate = record['aggregate']
    require(type(aggregate['roi_gradient_samples']) is int and aggregate['roi_gradient_samples'] == total_samples,
            'Pooled sample count differs')
    close(aggregate['roi_gradient_abs_error_sum'], total_error, 'pooled absolute error')
    close(aggregate['roi_gradient_MAE_pooled'], total_error / total_samples, 'pooled ROI, not mean of frame MAEs')
    close(aggregate['native_rgb_loss_mean'], mean([frames[str(index)]['native_rgb_loss'] for index in OBSERVERS]),
          'observer native RGB loss mean')


def validate_block(block, label, count, sample_counts):
    require(block['label'] == label, f'Wrong block label: {label}')
    require(len(block['records']) == count, f'Incomplete block: {label}')
    for repeat, record in enumerate(block['records']):
        validate_record(record, repeat, sample_counts)


def series(block, metric, observer=None):
    if observer is None:
        return [finite(record['aggregate'][metric]) for record in block['records']]
    return [finite(record['frames'][str(observer)][FRAME_METRICS[metric]]) for record in block['records']]


def match_description(stored, expected, context):
    for key in ('signed_mean_difference', 'empirical_noise_e', 'ten_times_e'):
        close(stored[key], expected[key], context + '/' + key)
    require(len(stored['observed_difference_range']) == 2, 'Malformed observed difference range')
    for actual, target in zip(stored['observed_difference_range'], expected['observed_difference_range']):
        close(actual, target, context + '/observed_difference_range')
    require(set(stored['empirical_noise_components']) == set(expected['empirical_noise_components']),
            'Noise-component schema differs')
    for key, value in expected['empirical_noise_components'].items():
        close(stored['empirical_noise_components'][key], value, context + '/' + key)
    require(stored['descriptive_label'] == expected['descriptive_label'], context + ': label differs')
    require(type(stored['zero_fluctuation_observed']) is bool
            and stored['zero_fluctuation_observed'] == expected['zero_fluctuation_observed'],
            context + ': zero-fluctuation flag differs')


def recompute_generation(calibration, generation):
    blocks = generation['states']
    result = {}
    for comparison, (a_name, b_name) in COMPARISONS.items():
        result[comparison] = {'aggregate': {}, 'per_observer': {str(index): {} for index in OBSERVERS}}
        for observer in (None, *OBSERVERS):
            target = result[comparison]['aggregate'] if observer is None else result[comparison]['per_observer'][str(observer)]
            stored = generation['comparisons'][comparison]['aggregate'] if observer is None else generation['comparisons'][comparison]['per_observer'][str(observer)]
            require(set(stored) == set(METRICS), 'Stored comparison metric set differs')
            for metric in METRICS:
                rgb_blocks = [series(blocks[name], metric, observer) for name in ('R_pre', 'R_mid', 'R_post')]
                values = {'R': [value for block in rgb_blocks for value in block],
                          'C': series(blocks['C'], metric, observer), 'W': series(blocks['W'], metric, observer)}
                row = describe(values[a_name], values[b_name], series(calibration, metric, observer), rgb_blocks)
                match_description(stored[metric], row, f'{comparison}/{observer}/{metric}')
                target[metric] = row
    return result


def validate_state(result):
    require(result.get('schema') == 'ir_target_response.response.v1' and result.get('kind') == 'response',
            'Only response results, not engineering/partial results, may be presented')
    require(result.get('complete') is True, 'Response is not complete')
    state = result['state_id']
    require(state in STATES and result['snapshot_sha256'] == SNAPSHOTS[state], 'Unexpected state/snapshot identity')
    require(valid_sha(result['metadata_sha256']) and valid_sha(result['protocol_sha256']), 'Missing input bindings')
    require(set(result['engineering_bindings']) == set(STATES)
            and all(valid_sha(row['sha256']) and isinstance(row['path'], str) and row['path']
                    for row in result['engineering_bindings'].values()), 'All four engineering receipt bindings required')
    checks = result['final_checks']
    require(checks.get('restored_exactly') is True and checks.get('inputs_unchanged') is True
            and checks.get('model_saved') is False, 'Final restore/input checks not passed')
    require(not result.get('error'), 'Completed result contains an error')
    counts = {}
    calibration = result['theta0_calibration']
    validate_block(calibration, 'theta0', 16, counts)
    require(len(result['conditions']) == 8, 'Need every fixed batch')
    rows = []
    for batch, condition in enumerate(result['conditions']):
        require(condition['batch'] == batch and condition['rgb_indices'] == list(BATCHES[batch]), 'Batch order/inputs differ')
        require(condition['thermal_source_row'] == BATCHES[batch][0]
                and condition['wrong_target_train_row'] == WRONG_TARGETS[batch], 'First-slot IR target differs')
        require(len(condition['gradient_generations']) == 2, 'Need both gradient generations')
        for generation_index, generation in enumerate(condition['gradient_generations']):
            require(generation['generation'] == generation_index, 'Gradient-generation order differs')
            require(generation.get('restoration_exact') is True, 'A generation was not restored exactly')
            require(list(generation['states']) == list(BLOCK_ORDERS[generation_index]), 'Endpoint block execution order differs')
            for name in BLOCK_ORDERS[generation_index]:
                validate_block(generation['states'][name], name, 4, counts)
            require(set(generation['comparisons']) == set(COMPARISONS), 'Missing/extra comparison')
            for comparison in generation['comparisons'].values():
                require(set(comparison['per_observer']) == {str(index) for index in OBSERVERS}, 'Comparison observer set differs')
            rows.append({'batch': batch, 'generation': generation_index,
                         'comparisons': recompute_generation(calibration, generation)})
    return {'state_id': state, 'history': 'correct_IR' if state[0] == 'C' else 'wrongtime_IR',
            'iteration': 15000 if state.endswith('15') else 30000,
            'snapshot_sha256': result['snapshot_sha256'], 'roi_samples_per_observer': counts,
            'conditions': rows, 'descriptive_counts': descriptive_counts(rows)}


def descriptive_counts(rows):
    result = {}
    for generation in (0, 1):
        output = result[str(generation)] = {}
        selected = [row for row in rows if row['generation'] == generation]
        for comparison in COMPARISONS:
            output[comparison] = {}
            for metric in METRICS:
                counts = Counter(row['comparisons'][comparison]['aggregate'][metric]['descriptive_label'] for row in selected)
                output[comparison][metric] = {label: counts[label] for label in LABELS}
    return result


def summarize(results):
    require(len(results) == 4 and {result['state_id'] for result in results} == set(STATES), 'All four distinct states required')
    require(len({result['metadata_sha256'] for result in results}) == 1
            and len({result['protocol_sha256'] for result in results}) == 1, 'States have different metadata/protocol bindings')
    require(all(result['engineering_bindings'] == results[0]['engineering_bindings'] for result in results),
            'States have different engineering receipt bindings')
    by_id = {result['state_id']: result for result in results}
    states = [validate_state(by_id[state]) for state in STATES]
    require(all(state['roi_samples_per_observer'] == states[0]['roi_samples_per_observer'] for state in states),
            'Correct-observer ROI samples differ across histories/stages')
    return {'schema': 'ir_target_response.presentation.v1', 'complete': True,
            'metadata_sha256': results[0]['metadata_sha256'], 'protocol_sha256': results[0]['protocol_sha256'],
            'engineering_bindings': results[0]['engineering_bindings'],
            'independent_recomputation_matches': True,
            'arithmetic_crosscheck_tolerance': {'relative': 1e-12, 'absolute': 1e-15, 'used_for_labels': False},
            'scope': 'training-only raw-float saved-LR conditional response; not next Trainer iteration or final quality',
            'algorithm_pass_or_DTG_win_claimed': False, 'statistical_significance_claimed': False,
            'states': states}


def markdown(summary):
    lines = ['# 第11阶段：正确／错时IR目标替换的固定状态响应', '',
             '四个固定状态全部完成，以下从原始标量独立复算并核对全部三对比、两指标及8个observer。所有差值均为前项减后项，负值表示损失或误差下降。', '',
             '**这是训练集内、原生浮点输出上的单步条件诊断，不是实际下一Trainer迭代、92帧PNG质量评估或DTG胜出结果。** C/W分别是正确／错时IR，R为仅RGB；同一梯度重复内三个端点使用同一个RGB梯度。正确与错时的比较包含梯度与Adam实际更新量差异，不能解释成剂量匹配后的纯方向作用。', '',
             '标签“降／升”仅表示观察差范围严格不含0且均值差绝对值严格大于10e；e取该状态theta0范围、双方端点范围、RGB12次范围及RGB三个块均值漂移的最大值。“未分辨”不是没有作用。范围不是置信区间，标签没有概率覆盖或显著性含义。', '',
             '同一状态的两次梯度重新生成分开保留，不平均相反方向。历史、训练阶段、批次和observer均相关，不能当作独立训练seed；没有跨批多数票、综合分数或算法准入门槛。', '',
             f'共同metadata SHA256：`{summary["metadata_sha256"]}`；共同protocol SHA256：`{summary["protocol_sha256"]}`。', '',
             '## 原始结果来源', '']
    for source in summary['sources']:
        lines += [f'- {source["state_id"]}：[{Path(source["path"]).name}]({Path(source["path"]).as_posix()})，SHA256 `{source["sha256"]}`。']
    for state in summary['states']:
        history = '正确IR历史' if state['state_id'][0] == 'C' else '错时IR历史'
        lines += ['', f'## {state["state_id"]}：{history}，{state["iteration"]}步', '',
                  '下表计数的分母各为8个固定批次，仅作描述；两次梯度重复分别列示。', '',
                  '| 指标 | 梯度重复 | C−R 降／升／未分辨 | W−R 降／升／未分辨 | C−W 降／升／未分辨 |',
                  '|---|---:|---:|---:|---:|']
        for metric in METRICS:
            for generation in (0, 1):
                values = ['／'.join(str(state['descriptive_counts'][str(generation)][comparison][metric][label]) for label in LABELS)
                          for comparison in COMPARISONS]
                lines += [f'| {metric} | {generation} | ' + ' | '.join(values) + ' |']
        for metric in METRICS:
            lines += ['', f'### {metric}：全部批次的有符号均值差', '',
                      '| batch | 梯度重复 | C−R | W−R | C−W |', '|---:|---:|---:|---:|---:|']
            for row in state['conditions']:
                values = []
                for comparison in COMPARISONS:
                    data = row['comparisons'][comparison]['aggregate'][metric]
                    values.append(f'{data["signed_mean_difference"]:+.10e}（{LABEL_ZH[data["descriptive_label"]]}）')
                lines += [f'| {row["batch"]} | {row["generation"]} | ' + ' | '.join(values) + ' |']
    lines += ['', '完整观察差范围、e组成项、每个observer的逐项对比均保存在 [summary.json](summary.json)；实际梯度、参数更新量与恢复证据保留在上述原始结果，不以理论LR×梯度代替。本文不根据这些计数自动挑选新算法或重开已关闭实验。', '']
    return '\n'.join(lines)


def synthetic_block(label, count, shift=0.):
    records = []
    for repeat in range(count):
        frames = {str(index): {'native_rgb_loss': .25 + shift, 'gradient_MAE': .125 + shift,
                  'gradient_abs_error_sum': (.125 + shift) * (slot + 1), 'gradient_samples': slot + 1}
                  for slot, index in enumerate(OBSERVERS)}
        samples = sum(frame['gradient_samples'] for frame in frames.values())
        error = sum(frame['gradient_abs_error_sum'] for frame in frames.values())
        records.append({'repeat': repeat, 'frames': frames,
                        'aggregate': {'native_rgb_loss_mean': .25 + shift,
                                      'roi_gradient_MAE_pooled': error / samples,
                                      'roi_gradient_abs_error_sum': error, 'roi_gradient_samples': samples}})
    return {'label': label, 'records': records}


def synthetic_results():
    outputs = []
    for state in STATES:
        result = {'schema': 'ir_target_response.response.v1', 'kind': 'response', 'complete': True,
                  'state_id': state, 'snapshot_sha256': SNAPSHOTS[state], 'metadata_sha256': 'a' * 64,
                  'protocol_sha256': 'b' * 64, 'final_checks': {'restored_exactly': True, 'inputs_unchanged': True, 'model_saved': False},
                  'engineering_bindings': {name: {'path': 'SYNTHETIC/engineering/' + name + '/result.json', 'sha256': 'c' * 64} for name in STATES},
                  'theta0_calibration': synthetic_block('theta0', 16), 'conditions': []}
        for batch, indices in enumerate(BATCHES):
            condition = {'batch': batch, 'rgb_indices': list(indices), 'thermal_source_row': indices[0],
                         'wrong_target_train_row': WRONG_TARGETS[batch], 'gradient_generations': []}
            for j in (0, 1):
                generation = {'generation': j, 'restoration_exact': True,
                              'states': {name: synthetic_block(name, 4, -.015625 if name == 'C' else .015625 if name == 'W' else 0.)
                                         for name in BLOCK_ORDERS[j]}, 'comparisons': {}}
                for comparison, (a, b) in COMPARISONS.items():
                    generation['comparisons'][comparison] = {'aggregate': {}, 'per_observer': {str(index): {} for index in OBSERVERS}}
                    for index in (None, *OBSERVERS):
                        target = generation['comparisons'][comparison]['aggregate'] if index is None else generation['comparisons'][comparison]['per_observer'][str(index)]
                        for metric in METRICS:
                            rgb = [series(generation['states'][name], metric, index) for name in ('R_pre', 'R_mid', 'R_post')]
                            values = {'R': [v for block in rgb for v in block], 'C': series(generation['states']['C'], metric, index), 'W': series(generation['states']['W'], metric, index)}
                            target[metric] = describe(values[a], values[b], series(result['theta0_calibration'], metric, index), rgb)
                condition['gradient_generations'].append(generation)
            result['conditions'].append(condition)
        outputs.append(result)
    return outputs


def self_test():
    tests = []
    def check(condition, name):
        require(condition, 'Self-test failed: ' + name)
        tests.append(name)
    zero = [[0.] * 4] * 3
    check(describe([-.5] * 4, [0.] * 12, [0.] * 16, zero)['descriptive_label'] == 'decrease', 'zero observed noise, negative response')
    check(describe([.5] * 4, [0.] * 12, [0.] * 16, zero)['descriptive_label'] == 'increase', 'positive response / sign exchange')
    check(describe([0.] * 4, [0.] * 12, [0.] * 16, zero)['descriptive_label'] == 'unresolved', 'zero difference is unresolved')
    check(describe([10.] * 4, [0.] * 12, [0., 1.] * 8, zero)['descriptive_label'] == 'unresolved', 'strict equality at ten e')
    check(describe([10.5] * 4, [0.] * 12, [0., 1.] * 8, zero)['descriptive_label'] == 'increase', 'strictly above ten e')
    check(describe([0., 1., 1., 1.], [0.] * 12, [0.] * 16, zero)['descriptive_label'] == 'unresolved', 'range touching zero')
    check(describe([-1., 1., 1., 1.], [0.] * 12, [0.] * 16, zero)['descriptive_label'] == 'unresolved', 'range crossing zero')
    drift = [[0.] * 4, [.25] * 4, [.5] * 4]
    d = describe([1.] * 4, [0.] * 4, [0.] * 16, drift)
    check(d['empirical_noise_e'] == .5 and d['descriptive_label'] == 'unresolved', 'C-W includes RGB reference drift')
    inputs = synthetic_results()
    summary = summarize(inputs)
    check(len(summary['states']) == 4 and all(len(state['conditions']) == 16 for state in summary['states']), 'all four full synthetic states')
    def rejects(changed, name):
        try:
            summarize(changed)
        except (ValueError, KeyError):
            tests.append(name)
        else:
            raise AssertionError('Expected rejection: ' + name)
    rejects(inputs[:3], 'reject missing fourth state')
    changed = copy.deepcopy(inputs); changed[0]['complete'] = False
    rejects(changed, 'reject partial response')
    changed = copy.deepcopy(inputs); changed[0]['protocol_sha256'] = 'c' * 64
    rejects(changed, 'reject protocol mismatch')
    changed = copy.deepcopy(inputs); changed[0]['engineering_bindings'].pop('W30')
    rejects(changed, 'reject incomplete engineering receipt bindings')
    changed = copy.deepcopy(inputs); row = changed[0]['conditions'][0]['gradient_generations'][1]
    row['states'] = {name: row['states'][name] for name in BLOCK_ORDERS[0]}
    rejects(changed, 'reject unswapped second-generation endpoint order')
    changed = copy.deepcopy(inputs); changed[0]['conditions'][0]['gradient_generations'][0]['comparisons']['correct_minus_rgb']['aggregate'][METRICS[0]]['descriptive_label'] = 'increase'
    rejects(changed, 'reject changed serialized label')
    changed = copy.deepcopy(inputs); record = changed[0]['theta0_calibration']['records'][0]
    record['frames'][str(OBSERVERS[0])]['gradient_abs_error_sum'] = .25
    record['frames'][str(OBSERVERS[0])]['gradient_MAE'] = .25
    record['aggregate']['roi_gradient_abs_error_sum'] = sum(frame['gradient_abs_error_sum'] for frame in record['frames'].values())
    record['aggregate']['roi_gradient_MAE_pooled'] = mean([frame['gradient_MAE'] for frame in record['frames'].values()])
    rejects(changed, 'reject unweighted mean of unequal-support observer ROI')
    summary['sources'] = [{'state_id': state, 'path': 'SYNTHETIC/' + state + '/result.json', 'sha256': '0' * 64} for state in STATES]
    check('不根据这些计数自动挑选新算法' in markdown(summary), 'report contains interpretation boundary')
    return {'schema': 'ir_target_response.presenter_cpu_checks.v1', 'all_passed': True,
            'checks': tests, 'count': len(tests), 'real_results_read': False, 'gpu_used': False,
            'source_sha256': digest(Path(__file__).read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', nargs=4, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        require(args.results is None and args.out is None, '--self-test takes no real inputs/output directory')
        print(json.dumps(self_test(), indent=2, ensure_ascii=False))
        return 0
    if args.results is None or args.out is None:
        parser.error('Specify four --results paths and --out, or --self-test')
    require(not args.out.exists(), 'Refusing to overwrite an existing output directory')
    results, sources = [], []
    for source in args.results:
        source = source.resolve()
        raw = source.read_bytes()
        result = json.loads(raw.decode('utf-8-sig'))
        results.append(result)
        sources.append({'state_id': result['state_id'], 'path': str(source), 'sha256': digest(raw)})
    summary = summarize(results)
    summary['sources'] = sorted(sources, key=lambda row: STATES.index(row['state_id']))
    summary['presenter_source_sha256'] = digest(Path(__file__).read_bytes())
    report = markdown(summary)
    for source in sources:
        require(digest(Path(source['path']).read_bytes()) == source['sha256'], 'Input result changed while presenting')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (args.out / 'README_zh.md').write_text(report, encoding='utf-8')
    print(json.dumps({'complete': True, 'states': list(STATES), 'independent_comparisons_matched': 3456,
                      'out': str(args.out.resolve())}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(json.dumps({'complete': False, 'error': type(error).__name__, 'message': str(error)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
