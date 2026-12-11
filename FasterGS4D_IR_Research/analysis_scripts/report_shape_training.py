"""Present only a frozen phase10 decision JSON; never run a scientific checker.

No metric/model/image files, Torch, training, gate arithmetic, bootstrap, or
algorithm selection. Incomplete/provenance-rejected decisions get status only.
--self-test creates explicitly synthetic examples under the repo .runtime only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REGION = 'dark_thermal_structure'
ARMS = ('raw_rgb', 'raw_ir', 'raw_wrongtime', 'q_rgb', 'q_ir', 'q_wrongtime')
ROLES = ('old_rgb', 'old_ir', 'old_uniform', *ARMS)
REFS = ('old_ir', 'old_uniform', 'raw_rgb', 'raw_ir', 'q_rgb', 'q_wrongtime')
COMPARISONS = (*REFS, 'raw_wrongtime')
MODALITIES = ('rgb', 'ir', 'wrongtime')
LABELS = dict(zip(ROLES, ('旧RGB', '旧IR', '旧uniform', 'raw RGB', 'raw IR', 'raw错时IR', 'Q RGB', 'Q IR（固定候选）', 'Q错时IR')))
MODALITY_LABELS = {'rgb': 'RGB', 'ir': '正确IR', 'wrongtime': '错时IR'}
FULL = ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX')
INTERACTIONS = ('ir_minus_rgb', 'wrongtime_minus_rgb', 'ir_minus_wrongtime')
COLORS = ('#999999', '#222222', '#ad892d', '#88a8ce', '#3776ac', '#a0a64e', '#81bca8', '#146c50', '#a8678a')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Expected a finite stored scalar')
    return value


def fmt(value, signed=False, digits=6):
    if value is None:
        return '未提供'
    return format(number(value), ('+' if signed else '') + f'.{digits}f')


def interval(value, digits=12):
    if value is None:
        return '未提供'
    require(isinstance(value, list) and len(value) == 2 and number(value[0]) <= number(value[1]), 'Malformed stored interval')
    return '[' + ', '.join(fmt(x, True, digits) for x in value) + ']'


def escaped(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def run_name(role, seed):
    return f'val_{role[4:]}_s{seed}' if role.startswith('old_') else f'val_shape_{role}_s{seed}'


def gates():
    for role in REFS:
        yield f'primary_strictly_better_than_{role}', role, 'primary', '主ROI严格优于参考'
    for role in REFS:
        if role != 'old_uniform':
            yield f'psnr_minus_{role}_at_least_negative_0_1', role, 'PSNR', 'PSNR差 ≥ −.1 dB'
            yield f'vgg_minus_{role}_at_most_zero', role, 'LPIPS_VGG', 'VGG差 ≤ 0'


def quality_complete(decision):
    return (decision.get('candidate_quality_gates_evaluated') is True
        and decision.get('all_inputs_unchanged_after_check') is True
        and decision.get('status') in ('eligible', 'rejected')
        and decision.get('rejection_scope') in (None, 'registered_sixteen_quality_gates'))


def validate_section(d):
    """Check display schema/verdict consistency, without comparing metric gates."""
    require(quality_complete(d) and d['stage'] in ('seed0', 'seed1'), 'Not a completed phase10 quality decision')
    require(all(d.get(key) is False for key in ('official_test_used', 'DTG_win_claimed', 'overall_method_success_claimed')),
        'Presenter accepts validation decisions without DTG/overall-success claims only')
    seed = int(d['stage'][-1]); names = {run_name(role, seed) for role in ROLES}
    require(set(d['metrics_by_run']) == names == set(d['required_runs']), 'All nine models must be present exactly once')
    flags = d['sixteen_gates']
    require(set(flags) == {k for k, *_ in gates()} and all(type(v) is bool for v in flags.values()), 'Missing/invalid stored gate flags')
    require(type(d['all_sixteen_passed']) is bool and d['all_sixteen_passed'] == all(flags.values()), 'Serialized gate summary inconsistent')
    passed = d['all_sixteen_passed']
    require(d['status'] == ('eligible' if passed else 'rejected') and d['passing_candidates'] == (['q_ir'] if passed else []), 'Serialized status/passing list inconsistent')
    require(d['closed_candidates'] == ([] if passed else ['fixed_Q_combination']) and d['q_rgb_not_selected_as_ir_candidate'] is True,
        'Unexpected alternative-candidate selection')
    require(d['candidate_name'] == run_name('q_ir', seed), 'Unexpected candidate')
    for name in names:
        summary = d['metrics_by_run'][name]['summary']
        require(summary['frames'] == 92, 'Expected 92 completed validation frames')
        number(summary['regions'][REGION]['gradient_MAE'])
        for key in FULL:
            number(summary['full'][key])
    for _, role, metric, _ in gates():
        number(d['candidate_minus_reference'][role][metric])
    require(set(d['comparisons']) == set(COMPARISONS), 'Original paired comparisons incomplete')
    for role, comparison in d['comparisons'].items():
        require(comparison['reference'] == run_name(role, seed) and comparison['frames'] == 92
            and comparison['primary_metric'] == REGION + '.gradient_MAE'
            and comparison['input_validation']['passed'] is True, 'Comparison identity/pairing differs')
        protocol = comparison['bootstrap_protocol']
        require((protocol['block_size_evaluated_frames'], protocol['repetitions'], protocol['seed'], protocol['confidence'])
            == (4, 2000, 20261114, .95), 'Unexpected original bootstrap protocol')
        require(set(comparison['runs']) == names, 'A stored comparison omits models')
        for name, row in comparison['runs'].items():
            primary = row['primary_comparison']
            require(primary['gradient_MAE'] == d['metrics_by_run'][name]['summary']['regions'][REGION]['gradient_MAE'], 'Stored summary/comparison disagree')
            number(primary['difference_run_minus_reference']); number(primary['improvement_percent'])
            interval(primary['ci95_difference_run_minus_reference']); interval(primary['ci95_improvement_percent'])
    factorial = d['factorial_description']
    require(set(factorial['columns']) == set(MODALITIES) and set(factorial['difference_in_differences']) == set(INTERACTIONS), 'Stored factorial columns/interactions incomplete')
    for modality, row in factorial['columns'].items():
        for key, prefix in (('E_raw', 'raw'), ('E_Q', 'q')):
            require(row[key] == d['metrics_by_run'][run_name(prefix + '_' + modality, seed)]['summary']['regions'][REGION]['gradient_MAE'], 'Stored factorial input disagrees')
        number(row['E_raw_minus_E_Q'])
    for value in factorial['difference_in_differences'].values():
        number(value)


def sections_for(d):
    require(d.get('stage') in ('seed0', 'seed1'), 'Unknown phase10 stage')
    if not quality_complete(d):
        return []
    sections = []
    if d['stage'] == 'seed1':
        previous = d['seed0_result']
        require(previous['stage'] == 'seed0' and previous['status'] == 'eligible', 'Missing eligible seed0 prerequisite')
        validate_section(previous); sections.append(previous)
    validate_section(d); sections.append(d)
    return sections


def markdown(d, sections, source, digest, synthetic):
    lines = ['# 第10阶段：冻结判定的结果呈现', '']
    if synthetic:
        lines += ['**SYNTHETIC：全部数值、区间和判定均为布局示例，不是研究结果。**', '']
    lines += [f'唯一输入：[{source.name}]({source.as_posix()})；SHA256 `{digest}`。', '',
        f'原阶段 `{d["stage"]}`，原状态 `{escaped(d.get("status"))}`。仅呈现这份JSON；不运行checker、不读取逐模型工件、不重算门槛或区间。显示舍入不参与判定。', '']
    if not sections:
        lines += ['**当前判定未形成完整且来源通过的质量结果；不生成质量表和比较图。**', '',
            f'原拒绝范围：`{escaped(d.get("rejection_scope"))}`；候选质量已判：`{escaped(d.get("candidate_quality_gates_evaluated", False))}`。', '',
            'pending、来源/技术拒绝不改写为候选质量失败或成功。']
        for key in ('validation_error', 'missing_or_incomplete_artifacts', 'missing_runs'):
            if d.get(key):
                lines += ['', f'原 `{key}`：', '```json', json.dumps(d[key], ensure_ascii=False, indent=2), '```']
        return '\n'.join(lines) + '\n'
    lines += ['数据范围：644优化帧/92 training-held-out frames，320×240。每个seed分开报告；这不是736/736官方DTG比较。', '']
    for section in sections:
        seed = int(section['stage'][-1])
        lines += [f'## Seed {seed}：全部9模型', '',
            '| 模型 | 主ROI gradient MAE↓ | PSNR↑ (dB) | SSIM↑ | VGG↓ | Alex↓ |',
            '|---|---:|---:|---:|---:|---:|']
        for role in ROLES:
            summary = section['metrics_by_run'][run_name(role, seed)]['summary']
            cells = [LABELS[role], fmt(summary['regions'][REGION]['gradient_MAE'], digits=12), *[fmt(summary['full'][k]) for k in FULL]]
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines += ['', f'**原判定：{section["status"]}；全部16项：{"通过" if section["all_sixteen_passed"] else "未全通过"}。**', '',
            '原通过列表：`' + escaped(section['passing_candidates']) + '`；原关闭列表：`' + escaped(section['closed_candidates']) + '`。', '',
            '| 原门槛 | 参考 | 已存候选−参考差值 | 原布尔判定 |', '|---|---|---:|---|']
        for key, role, metric, label in gates():
            lines.append('| ' + ' | '.join([label, LABELS[role], fmt(section['candidate_minus_reference'][role][metric], True, 12),
                '通过' if section['sixteen_gates'][key] else '**未通过**']) + ' |')
        lines += ['', '### 三列raw/Q析因描述', '',
            'D=E(raw)−E(Q)直接取已存析因字段，正值表示Q误差更低。原比较区间的方向是Q−raw，负值表示Q更低；这里保持原方向，不重新计算或翻转区间。', '',
            '| 监督列 | E(raw) | E(Q) | 已存D=raw−Q | 原Q−raw差值 | 原Q−raw 95%时间块区间 |',
            '|---|---:|---:|---:|---:|---|']
        for modality in MODALITIES:
            row = section['factorial_description']['columns'][modality]
            primary = section['comparisons']['raw_' + modality]['runs'][run_name('q_' + modality, seed)]['primary_comparison']
            lines.append('| ' + ' | '.join([MODALITY_LABELS[modality], fmt(row['E_raw'], digits=12), fmt(row['E_Q'], digits=12),
                fmt(row['E_raw_minus_E_Q'], True, 12), fmt(primary['difference_run_minus_reference'], True, 12),
                interval(primary['ci95_difference_run_minus_reference'])]) + ' |')
        lines += ['', '| 已存差中差 | 点值 |', '|---|---:|']
        for key in INTERACTIONS:
            lines.append(f'| {key} | {fmt(section["factorial_description"]["difference_in_differences"][key], True, 12)} |')
        lines += ['', 'JSON未提供差中差区间；不把两个边际区间相减拼成新的区间。差中差是预定描述，不构成新增显著性或质量门槛。', '',
            '### 原配对比较完整保留', '', '每个参考下展示全部9模型，包括未通过者。差值为模型−参考（负值更好），减少率为原JSON百分比（正值更好）。', '']
        for role in COMPARISONS:
            comparison = section['comparisons'][role]
            lines += [f'**相对{LABELS[role]}**', '', '| 模型 | 原差值 | 原95%时间块区间 | 原减少率 (%) | 原95%时间块区间 (%) |', '|---|---:|---|---:|---|']
            for model in ROLES:
                primary = comparison['runs'][run_name(model, seed)]['primary_comparison']
                lines.append('| ' + ' | '.join([LABELS[model], fmt(primary['difference_run_minus_reference'], True, 12),
                    interval(primary['ci95_difference_run_minus_reference']), fmt(primary['improvement_percent'], True),
                    interval(primary['ci95_improvement_percent'], 6)]) + ' |')
            lines += ['', *['原比较警示：' + escaped(w) for w in comparison.get('warnings', [])], '']
        lines += [f'原checker SHA：`{escaped(section.get("checker_sha256"))}`；准备metadata SHA：`{escaped(section.get("metadata_sha256"))}`。', '']
    lines += ['## 图与解释范围', '', '![全部模型与三列raw/Q比较](comparison.png)', '',
        '92 training-held-out frames；每seed单独报告。原95% temporal-block CI：连续4帧一块，2000次重采样，随机种子20261114。它不是seed置信区间、跨场景重复或额外质量门槛。所有区间及零线保留，各面板横轴可不同。', '',
        '本阶段是通用底座改动。Q IR胜Q RGB或Q错时IR可描述Q底座内正确IR贡献，不能单凭此断言Q专门增强IR信息利用；错时同时破坏姿态/内容/时间对应。实际容量、时间支持与计算量可能随分支改变。', '',
        '只呈现固定Q IR候选，不改选Q RGB，不挑最好seed。失败完整保留；seed0通过仅进入原样seed1，两个seed通过也只支持另行登记正式比较。旧full06仍关闭，不把旧IR的DTG优势算作本阶段成果。', '',
        '本工具未重新审计来源、权重、PNG、LPIPS或原工件故障；以输入decision的provenance_by_run及原始技术记录为准。技术故障与质量失败不得互换。']
    return '\n'.join(lines) + '\n'


def draw(sections, output, synthetic):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    for family in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams['font.family'] = family; break
    plt.rcParams.update({'font.size': 10, 'axes.unicode_minus': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(len(sections), 2, figsize=(14, 4.3 * len(sections) + 1.1), squeeze=False)
    def point(axis, y, primary, percent, color):
        key = 'improvement_percent' if percent else 'difference_run_minus_reference'
        bounds = primary['ci95_' + key]
        if bounds is not None:
            axis.hlines(y, *bounds, color=color, lw=1.8); axis.vlines(bounds, y-.08, y+.08, color=color, lw=1)
        axis.plot(primary[key], y, 'o', color=color, ms=6)
    for row, section in enumerate(sections):
        seed = int(section['stage'][-1]); left, right = axes[row]
        for index, (role, color) in enumerate(zip(ROLES, COLORS)):
            point(left, index, section['comparisons']['old_ir']['runs'][run_name(role, seed)]['primary_comparison'], True, color)
        left.set_yticks(range(9), [LABELS[role] for role in ROLES]); left.set_ylim(8.55, -.55)
        left.set_title(f'Seed {seed} · 全部9模型相对旧IR · 原判定 {section["status"]}')
        left.set_xlabel('主ROI误差减少率 (%)  → 更好')
        for index, modality in enumerate(MODALITIES):
            primary = section['comparisons']['raw_'+modality]['runs'][run_name('q_'+modality, seed)]['primary_comparison']
            point(right, index, primary, False, ('#3776ac','#146c50','#a8678a')[index])
        right.set_yticks(range(3), [MODALITY_LABELS[m] for m in MODALITIES]); right.set_ylim(2.5, -.5)
        right.set_title(f'Seed {seed} · 原Q−raw差值及时间块区间')
        right.set_xlabel('主ROI gradient MAE：Q−raw  ← 更好')
        right.ticklabel_format(axis='x', style='sci', scilimits=(-3,3))
        for axis in (left, right):
            axis.axvline(0, color='#777777', lw=.9, ls='--', zorder=0); axis.grid(axis='x', alpha=.18)
            axis.spines[['top','right']].set_visible(False); axis.margins(x=.12)
    fig.suptitle(('SYNTHETIC · 布局示例 · ' if synthetic else '') + '第10阶段：冻结结果与raw/Q析因描述', fontsize=15, y=.99)
    fig.text(.5,.018,'92 training-held-out frames / single-seed panels / original temporal-block CI (block4, 2000 resamples)\n原区间逐值展示；不是seed区间；左右方向不同，以轴标签为准',ha='center',fontsize=9)
    if synthetic:
        fig.text(.5,.48,'SYNTHETIC — NOT RESEARCH RESULTS',ha='center',fontsize=24,color='#aa2222',alpha=.17,rotation=12)
    fig.tight_layout(rect=(0,.085,1,.94));fig.savefig(output/'comparison.png',dpi=180);fig.savefig(output/'comparison.pdf');plt.close(fig)


def present(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(not output.exists(), 'Refusing to overwrite a presentation directory')
    raw = source.read_bytes(); d = json.loads(raw); sections = sections_for(d); synthetic = d.get('synthetic') is True
    if synthetic:
        require(output.is_relative_to((ROOT/'.runtime').resolve()), 'Synthetic artifacts must stay under repo .runtime')
    body = markdown(d, sections, source, sha(raw), synthetic)
    output.mkdir(parents=True, exist_ok=False)
    (output/'README_zh.md').write_text(body,encoding='utf-8')
    if sections:
        draw(sections,output,synthetic)
    require(source.read_bytes()==raw, 'Decision changed while presenting')
    require('torch' not in sys.modules, 'Presentation imported Torch')
    meta={'schema':'shape_training.presentation.v1','complete':True,'synthetic':synthetic,'status_only':not sections,
        'scientific_quality_table_generated':bool(sections) and not synthetic,'decision_path':str(source),'decision_sha256':sha(raw),
        'script_sha256':sha(Path(__file__).read_bytes()),'decision_stage':d['stage'],'decision_status':d.get('status'),
        'reported_stages':[s['stage'] for s in sections],'models_per_reported_stage':9 if sections else 0,
        'serialized_gates_per_stage':16 if sections else 0,'quality_gates_recomputed':False,'bootstrap_recomputed':False,
        'interval_sign_transformed':False,'display_rounding_affects_decision':False,'torch_imported':False,'gpu_used':False,
        'training_or_checker_imported':False,'source_scope':'Only supplied decision JSON; underlying artifacts not re-audited',
        'bootstrap_protocols':{s['stage']:{k:c['bootstrap_protocol'] for k,c in s['comparisons'].items()} for s in sections},
        'outputs_sha256':{p.name:sha(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'presentation_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return meta


def synthetic_fixture(seed=0, passed=False):
    """Invented display data, never obtained from or passed into a real checker."""
    values=dict(zip(ROLES,(.018,.016,.014 if passed else .011,.017,.015,.019,.014,.012,.018)))
    records={run_name(r,seed):{'summary':{'frames':92,'regions':{REGION:{'gradient_MAE':v}},
        'full':dict(zip(FULL,(30.,.9,.2,.1)))}} for r,v in values.items()}
    flags={k:True for k,*_ in gates()}
    if not passed:flags['primary_strictly_better_than_old_uniform']=False
    d={'synthetic':True,'stage':f'seed{seed}','status':'eligible' if passed else 'rejected',
       'candidate_quality_gates_evaluated':True,'all_inputs_unchanged_after_check':True,
       'rejection_scope':None if passed else 'registered_sixteen_quality_gates','official_test_used':False,
       'DTG_win_claimed':False,'overall_method_success_claimed':False,'metrics_by_run':records,'required_runs':list(records),
       'candidate_name':run_name('q_ir',seed),'sixteen_gates':flags,'all_sixteen_passed':passed,
       'passing_candidates':['q_ir'] if passed else [],'closed_candidates':[] if passed else ['fixed_Q_combination'],
       'q_rgb_not_selected_as_ir_candidate':True,'candidate_minus_reference':{},'comparisons':{},
       'checker_sha256':'SYNTHETIC_NOT_A_CHECKER_HASH','metadata_sha256':'SYNTHETIC_NOT_METADATA'}
    for role in REFS:
        d['candidate_minus_reference'][role]={'primary':values['q_ir']-values[role],'PSNR':0.,'LPIPS_VGG':0.}
    protocol={'block_size_evaluated_frames':4,'repetitions':2000,'seed':20261114,'confidence':.95}
    for role in COMPARISONS:
        rows={}
        for model in ROLES:
            diff=values[model]-values[role];pct=-100*diff/values[role]
            rows[run_name(model,seed)]={'primary_comparison':{'gradient_MAE':values[model],
                'difference_run_minus_reference':diff,'improvement_percent':pct,
                'ci95_difference_run_minus_reference':[diff-.0007,diff+.0007],
                'ci95_improvement_percent':[pct-4,pct+4]}}
        d['comparisons'][role]={'reference':run_name(role,seed),'frames':92,'primary_metric':REGION+'.gradient_MAE',
            'input_validation':{'passed':True},'bootstrap_protocol':copy.deepcopy(protocol),'runs':rows,
            'warnings':['Synthetic intervals are invented; no bootstrap was performed.']}
    columns={m:{'E_raw':values['raw_'+m],'E_Q':values['q_'+m],'E_raw_minus_E_Q':values['raw_'+m]-values['q_'+m]} for m in MODALITIES}
    d['factorial_description']={'columns':columns,'difference_in_differences':{
        key:columns[key.split('_minus_')[0]]['E_raw_minus_E_Q']-columns[key.split('_minus_')[1]]['E_raw_minus_E_Q'] for key in INTERACTIONS}}
    if seed==1:d['seed0_result']=synthetic_fixture(0,True)
    return d


def self_test(output):
    output=Path(output).resolve()
    require(output.is_relative_to((ROOT/'.runtime').resolve()) and not output.exists(),'Use a new repo .runtime directory')
    output.mkdir(parents=True)
    fixtures={'rejected':synthetic_fixture(),'seed1':synthetic_fixture(1),
        'pending':{'synthetic':True,'stage':'seed0','status':'pending','candidate_quality_gates_evaluated':False},
        'provenance_rejected':{'synthetic':True,'stage':'seed0','status':'rejected','rejection_scope':'metadata_or_artifact_eligibility','candidate_quality_gates_evaluated':False}}
    checks=[]
    for name,d in fixtures.items():
        source=output/(name+'.json');source.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        meta=present(source,output/name)
        require(meta['status_only']==(name in ('pending','provenance_rejected')),'Unexpected status-only behavior')
        checks.append(name)
    for label,mutate in [('missing_model',lambda d:d['metrics_by_run'].pop(run_name('raw_wrongtime',0))),
                         ('missing_gate',lambda d:d['sixteen_gates'].pop(next(iter(d['sixteen_gates'])))),
                         ('wrong_block',lambda d:d['comparisons']['old_ir']['bootstrap_protocol'].update(block_size_evaluated_frames=32))]:
        bad=synthetic_fixture();mutate(bad)
        try:sections_for(bad)
        except ValueError:checks.append(label+'_rejected')
        else:raise AssertionError(label+' was accepted')
    # Stored verdicts, differences and CI are displayed, never reconstructed.
    d=synthetic_fixture();p=d['comparisons']['raw_ir']['runs'][run_name('q_ir',0)]['primary_comparison']
    p['ci95_difference_run_minus_reference']=[.123,.456]
    sections_for(d)
    body=markdown(d,[d],output/'synthetic.json','synthetic',True)
    require('[+0.123000000000, +0.456000000000]' in body,'Presenter changed stored interval')
    checks.append('stored_interval_preserved_without_recalculation')
    result={'all_passed':True,'synthetic_only':True,'checks':checks,'real_quality_read':False,'gpu_used':False,
        'script_sha256':sha(Path(__file__).read_bytes()),'torch_imported':'torch' in sys.modules}
    (output/'self_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decision',type=Path)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    require(args.decision is None if args.self_test else args.decision is not None,'Use --decision or --self-test exclusively')
    result=self_test(args.out_dir) if args.self_test else present(args.decision,args.out_dir)
    print(json.dumps({'out_dir':str(args.out_dir.resolve()),'complete':result.get('complete',result.get('all_passed')),
        'synthetic':result.get('synthetic',result.get('synthetic_only'))},ensure_ascii=False))


if __name__=='__main__':main()
