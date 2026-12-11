"""Present completed protocol08 decision JSON; never import training/checker code.

Only the supplied decision is read. No metrics files, images, models, Torch,
live checker, bootstrap, quality threshold calculation, or algorithm selection.
An incomplete/rejected provenance decision receives a status-only report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


REGION = 'dark_thermal_structure'
CANDIDATES = ('sumsq', 'noncancel')
ROLES = ('rgb', 'ir', 'uniform', 'joint', *CANDIDATES)
LABELS = {'rgb': 'RGB', 'ir': 'IR (.1)', 'uniform': 'uniform', 'joint': 'joint_control',
          'sumsq': 'sumsq', 'noncancel': 'noncancel'}
FULL = ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX')
GATES = (
    ('primary_strictly_better_than_ir', '主ROI严格优于IR'),
    ('primary_strictly_better_than_uniform', '主ROI严格优于uniform'),
    ('primary_strictly_better_than_joint_control', '主ROI严格优于joint_control'),
    ('psnr_minus_ir_at_least_negative_0_1', 'PSNR−IR ≥ −.1dB'),
    ('psnr_minus_control_at_least_negative_0_1', 'PSNR−control ≥ −.1dB'),
    ('vgg_minus_ir_at_most_zero', 'VGG−IR ≤ 0'),
    ('vgg_minus_control_at_most_zero', 'VGG−control ≤ 0'),
)
COLORS = ('#6b7280', '#222222', '#a2761d', '#3577aa', '#16866a', '#a74780')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Expected a finite stored scalar')
    return value


def text(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def fmt(value, digits=6, signed=False):
    if value is None:
        return '未提供'
    number(value)
    return format(value, ('+' if signed else '') + f'.{digits}f')


def interval(values, digits=6):
    if values is None:
        return '未提供'
    require(isinstance(values, list) and len(values) == 2, 'Invalid stored interval')
    return '[' + ', '.join(fmt(value, digits, True) for value in values) + ']'


def run_name(role, seed):
    return f'val_moment_{role}_s{seed}' if role in ('joint', *CANDIDATES) else f'val_{role}_s{seed}'


def completed_quality(decision):
    return (decision.get('candidate_quality_gates_evaluated') is True
            and decision.get('all_inputs_unchanged_after_check') is True
            and decision.get('status') in ('eligible', 'rejected')
            and decision.get('rejection_scope') in (None, 'registered_seven_quality_gates'))


def validate_section(decision):
    """Validate display schema/serialized verdict consistency, not quality gates."""
    require(completed_quality(decision), 'Not a completed quality decision')
    require(decision['stage'] in ('seed0', 'seed1'), 'Unknown decision stage')
    require(decision.get('official_test_used') is False and decision.get('DTG_win_claimed') is False,
            'This presenter only supports protocol08 validation decisions')
    require(decision.get('overall_method_success_claimed') is False, 'Unexpected overall-success claim')
    seed = int(decision['stage'][-1])
    evaluated = decision['per_candidate']
    require(bool(evaluated) and set(evaluated).issubset(CANDIDATES), 'Invalid evaluated candidate set')
    require(seed != 0 or set(evaluated) == set(CANDIDATES), 'Seed0 must contain both candidates')
    names = [run_name(role, seed) for role in ROLES if role not in CANDIDATES or role in evaluated]
    require(set(decision['metrics_by_run']) == set(names) == set(decision['required_runs']),
            'Completed report is missing a reference/candidate or contains an extra run')
    passed = []
    for role in CANDIDATES:
        if role not in evaluated:
            continue
        row = evaluated[role]
        flags = row['seven_gates']
        require(set(flags) == {key for key, _ in GATES} and all(type(value) is bool for value in flags.values()),
                'Missing/non-Boolean serialized gate')
        require(type(row['all_seven_passed']) is bool and row['all_seven_passed'] == all(flags.values()),
                'Serialized gate summary is inconsistent')
        if row['all_seven_passed']:
            passed.append(role)
    require(decision['passing_candidates'] == passed, 'Serialized passing list disagrees with stored gate flags')
    require(decision['status'] == ('eligible' if passed else 'rejected'), 'Serialized status disagrees with passing list')
    require(set(decision['closed_candidates']) == set(CANDIDATES) - set(passed), 'Closed list is incomplete')
    for name in names:
        summary = decision['metrics_by_run'][name]['summary']
        require(summary['frames'] == 92, 'Expected completed 92-frame validation')
        number(summary['regions'][REGION]['gradient_MAE'])
        for key in FULL:
            number(summary['full'][key])
    require(set(decision['comparisons']) == {'ir', 'uniform', 'joint_control'}, 'Missing original comparisons')
    for reference, comparison in decision['comparisons'].items():
        ref_role = 'joint' if reference == 'joint_control' else reference
        require(comparison['reference'] == run_name(ref_role, seed) and comparison['frames'] == 92,
                'Comparison reference/size differs')
        require(comparison['primary_metric'] == REGION + '.gradient_MAE' and comparison['input_validation']['passed'] is True,
                'Original comparison lacks successful paired-input validation')
        protocol = comparison['bootstrap_protocol']
        require((protocol['block_size_evaluated_frames'], protocol['repetitions'], protocol['seed'], protocol['confidence'])
                == (4, 2000, 20261114, .95), 'Unexpected registered bootstrap identity')
        require(set(comparison['runs']) == set(names), 'Original comparison omits a completed run')
        for name in names:
            primary = comparison['runs'][name]['primary_comparison']
            require(primary['gradient_MAE'] == decision['metrics_by_run'][name]['summary']['regions'][REGION]['gradient_MAE'],
                    'Stored comparison and summary disagree')
            number(primary['difference_run_minus_reference'])
            number(primary['improvement_percent'])
            for key in ('ci95_difference_run_minus_reference', 'ci95_improvement_percent'):
                bounds = primary[key]
                if bounds is not None:
                    require(isinstance(bounds, list) and len(bounds) == 2 and number(bounds[0]) <= number(bounds[1]),
                            'Malformed stored interval')
    return names


def sections_for(decision):
    require(decision.get('stage') in ('seed0', 'seed1'), 'Unknown phase08 stage')
    if not completed_quality(decision):
        return []
    sections = []
    if decision['stage'] == 'seed1':
        previous = decision['seed0_result']
        require(previous['stage'] == 'seed0' and previous['status'] == 'eligible', 'Missing eligible seed0 prerequisite')
        validate_section(previous)
        require(set(decision['per_candidate']) == set(previous['passing_candidates']),
                'Seed1 does not contain every and only previously passing candidate')
        sections.append(previous)
    validate_section(decision)
    sections.append(decision)
    return sections


def build_markdown(decision, sections, source, digest, synthetic):
    lines = ['# 第8阶段：冻结判定的结果呈现', '']
    if synthetic:
        lines.extend(['**SYNTHETIC：仅为布局预览，全部数值和判定均为伪造示例，不是研究结果。**', ''])
    lines.extend([f'输入：[decision JSON]({source.as_posix()})；SHA256 `{digest}`。', '',
        f'输入阶段 `{text(decision["stage"])}`，原状态 `{text(decision.get("status"))}`。本工具只读取这一份JSON，'
        '不运行检查器、不读取模型指标文件、不重算门槛或bootstrap。输入工件与训练来源的正确性仍由原冻结检查器负责；本报告不是再次来源验收。', ''])
    if not sections:
        lines.extend(['**没有生成科学质量表或比较图。** 当前判定不是完整且来源通过的候选质量结果。', '',
            f'拒绝范围：`{text(decision.get("rejection_scope", "未提供"))}`；候选质量是否已判：'
            f'`{text(decision.get("candidate_quality_gates_evaluated", False))}`。', '',
            '不能将 pending、元数据/工件拒绝或前置阶段不通过改写为候选质量通过，也不能据其中残留数值挑选算法。'])
        for key in ('validation_error', 'missing_or_incomplete_artifacts', 'missing_runs'):
            if decision.get(key):
                lines.extend(['', f'原 `{key}`：', '', '```json', json.dumps(decision[key], ensure_ascii=False, indent=2), '```'])
        return '\n'.join(lines) + '\n'
    lines.extend(['这是644训练/92验证、320×240的阶段结果，不是736/736官方DTG比较。'
        '显示小数经过舍入；所有通过/失败及通过列表直接取原decision，舍入不参与判定，CI也不是新增质量门槛。', ''])
    for section in sections:
        seed = int(section['stage'][-1])
        lines.extend([f'## Seed {seed}：全部参考与候选', '',
            '| 模型 | 主ROI gradient MAE↓ | PSNR↑ (dB) | SSIM↑ | VGG↓ | Alex↓ |',
            '|---|---:|---:|---:|---:|---:|'])
        for role in ROLES:
            name = run_name(role, seed)
            if name not in section['metrics_by_run']:
                lines.append(f'| {LABELS[role]} | 未进入此seed（前阶段未通过） | — | — | — | — |')
                continue
            summary = section['metrics_by_run'][name]['summary']
            cells = [LABELS[role], fmt(summary['regions'][REGION]['gradient_MAE'], 12),
                     *[fmt(summary['full'][key]) for key in FULL]]
            lines.append('| ' + ' | '.join(cells) + ' |')
        passed = section['passing_candidates']
        lines.extend(['', '**原判定保留的全部通过者：** ' + ('、'.join(passed) if passed else '无') + '。', '',
            '**原关闭列表：** ' + ('、'.join(section['closed_candidates']) if section['closed_candidates'] else '无') + '。', '',
            '| 原七项门槛 | sumsq | noncancel |', '|---|---|---|'])
        for key, label in GATES:
            values = []
            for role in CANDIDATES:
                if role not in section['per_candidate']:
                    values.append('未进入此seed')
                else:
                    values.append('通过' if section['per_candidate'][role]['seven_gates'][key] else '**未通过**')
            lines.append('| ' + ' | '.join([label, *values]) + ' |')
        lines.extend(['', '以下直接呈现原配对时间块区间；主误差差值为模型减参考（负值更好），'
            '减少率为参考减模型再除以参考（正值更好）。每组均保留，参考自身为零。', ''])
        for reference, comparison in section['comparisons'].items():
            lines.extend([f'**相对 {reference}，seed {seed}**', '',
                '| 模型 | 主误差差值 | 原95%时间块区间 | 减少率 (%) | 原95%时间块区间 (%) |',
                '|---|---:|---|---:|---|'])
            for role in ROLES:
                name = run_name(role, seed)
                if name not in comparison['runs']:
                    continue
                primary = comparison['runs'][name]['primary_comparison']
                lines.append('| ' + ' | '.join([LABELS[role], fmt(primary['difference_run_minus_reference'], 12, True),
                    interval(primary['ci95_difference_run_minus_reference'], 12), fmt(primary['improvement_percent'], 6, True),
                    interval(primary['ci95_improvement_percent'], 6)]) + ' |')
            for warning in comparison.get('warnings', []):
                lines.extend(['', '原比较警示：' + text(warning)])
            lines.append('')
        lines.extend(['', '原检查器哈希：`' + text(section.get('checker_sha256', '未提供')) + '`；'
            '准备metadata哈希：`' + text(section.get('metadata_sha256', '未提供')) + '`。', ''])
    lines.extend(['## 图与解释范围', '', '![全部模型的主ROI配对比较](comparison.png)', '',
        '图中点和横线分别为原decision中的主误差减少率与95%配对时间块bootstrap区间。'
        '每个seed分开显示，连续4个验证帧一块、2000次重采样、随机种子20261114；图不裁去离群区间，各面板横轴可不同。'
        '这描述给定训练模型的序列块抽样不确定性，不是训练seed区间、独立场景重复或等价检验。', '',
        'RGB是描述性参考；两个候选的七项门槛和原通过列表均保留，不排序选最好者。'
        'seed0通过只进入原样seed1复验；seed1通过也只支持另行登记正式公平比较。'
        '原IR底座已有的DTG优势不属于本阶段新成果，本报告不宣称DTG胜出或自动推进实验。', '',
        '全图PSNR是逐帧均值；主ROI使用区域有效RGB梯度样本汇总。'
        'SSIM/VGG/Alex沿用已冻结PNG评估口径，不与训练内未clamp单步响应混合。'
        '本工具没有重新核验图像、权重、LPIPS或来源链，相关限制应结合原decision的provenance_by_run阅读。', '',
        '本报告只呈现输入中记录的终态结果。技术异常、缺失工件和质量失败不能互相替代；'
        '任何旧候选的关闭规则及第8阶段固定停止规则都不因此改变。'])
    return '\n'.join(lines) + '\n'


def draw_plot(sections, output, synthetic):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    for family in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams['font.family'] = family
        break
    plt.rcParams.update({'font.size': 10, 'axes.unicode_minus': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(len(sections), 3, figsize=(14, 3.5 * len(sections) + 1.1), squeeze=False)
    references = ('ir', 'uniform', 'joint_control')
    for row, section in enumerate(sections):
        seed = int(section['stage'][-1])
        for col, reference in enumerate(references):
            axis = axes[row, col]
            comparison = section['comparisons'][reference]
            axis.axvline(0, color='#888888', lw=.9, ls='--', zorder=0)
            for index, (role, color) in enumerate(zip(ROLES, COLORS)):
                name = run_name(role, seed)
                if name not in comparison['runs']:
                    axis.text(.02, index, '未进入此seed', transform=axis.get_yaxis_transform(),
                              va='center', color='#777777', fontsize=9)
                    continue
                primary = comparison['runs'][name]['primary_comparison']
                point, bounds = primary['improvement_percent'], primary['ci95_improvement_percent']
                # Percentile intervals need not contain the point; draw absolute
                # bounds directly rather than invalid negative errorbar lengths.
                if bounds is not None:
                    axis.hlines(index, bounds[0], bounds[1], color=color, lw=1.8)
                    axis.vlines(bounds, index - .09, index + .09, color=color, lw=1)
                axis.plot(point, index, 'o', color=color, ms=5.5)
            axis.set_yticks(range(len(ROLES)), [LABELS[role] for role in ROLES])
            axis.set_ylim(len(ROLES) - .45, -.55)
            axis.set_title(f'Seed {seed} · 相对 {reference}')
            axis.set_xlabel('主ROI误差减少率 (%)  → 更好')
            axis.grid(axis='x', alpha=.18)
            axis.margins(x=.12)
            axis.spines[['top', 'right']].set_visible(False)
    prefix = 'SYNTHETIC · 仅布局预览 · ' if synthetic else ''
    fig.suptitle(prefix + '第8阶段：全部模型与三个参考的配对比较', fontsize=15, y=.99)
    fig.text(.5, .018, '点：原减少率；横线：原95%配对时间块区间（非seed置信区间）｜各面板独立横轴，零线与所有区间保留',
             ha='center', fontsize=10)
    if synthetic:
        fig.text(.5, .49, 'SYNTHETIC — NOT RESEARCH RESULTS', ha='center', va='center',
                 fontsize=25, color='#aa2222', alpha=.19, rotation=12)
    fig.tight_layout(rect=(0, .055, 1, .945))
    fig.savefig(output / 'comparison.png', dpi=180)
    fig.savefig(output / 'comparison.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decision', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.decision.resolve(), args.out_dir.resolve()
    require(not output.exists(), 'Output directory already exists; refusing every overwrite')
    raw = source.read_bytes()
    decision = json.loads(raw)
    digest = sha(raw)
    sections = sections_for(decision)
    synthetic = decision.get('synthetic') is True
    if synthetic:
        require('.runtime' in output.parts, 'Synthetic previews must remain under an explicitly ignored .runtime directory')
    markdown = build_markdown(decision, sections, source, digest, synthetic)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'README_zh.md').open('x', encoding='utf-8') as stream:
        stream.write(markdown)
    if sections:
        draw_plot(sections, output, synthetic)
    require(source.read_bytes() == raw, 'Input decision changed while presenting')
    require('torch' not in sys.modules, 'Presenter must not import Torch')
    metadata = {'schema': 'moment_training.presentation.v1', 'complete': True,
        'synthetic': synthetic, 'scientific_quality_table_generated': bool(sections) and not synthetic,
        'layout_table_generated': bool(sections), 'status_only': not sections,
        'decision_path': str(source), 'decision_sha256': digest,
        'script_path': str(Path(__file__).resolve()), 'script_sha256': sha(Path(__file__).read_bytes()),
        'decision_stage': decision['stage'], 'decision_status': decision.get('status'),
        'reported_stages': [section['stage'] for section in sections],
        'source_scope': 'Only supplied decision JSON; underlying scientific artifacts were not re-audited',
        'quality_gates_recomputed': False, 'bootstrap_recomputed': False, 'display_rounding_affects_decision': False,
        'torch_imported': False, 'gpu_used': False, 'training_or_checker_imported': False,
        'recorded_checker_sha256': decision.get('checker_sha256'),
        'recorded_metadata_sha256': decision.get('metadata_sha256'),
        'original_bootstrap_protocols': {section['stage']: {key: value['bootstrap_protocol']
            for key, value in section['comparisons'].items()} for section in sections},
        'outputs_sha256': {path.name: sha(path.read_bytes()) for path in sorted(output.iterdir()) if path.is_file()}}
    with (output / 'presentation_metadata.json').open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({'out_dir': str(output), 'status_only': not sections, 'synthetic': synthetic,
                      'decision_sha256': digest, 'script_sha256': metadata['script_sha256']}, indent=2))


if __name__ == '__main__':
    main()
