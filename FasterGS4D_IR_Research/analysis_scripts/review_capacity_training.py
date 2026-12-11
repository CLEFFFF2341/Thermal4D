"""Independent arithmetic and complete presentation of the closed Phase12 run.

No checker/quality/training imports. The author has seen the frozen decision:
this is computational recomputation, not a blinded independent reviewer.
Original JSON values decide gates; repooling tolerances only check artifacts.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/capacity_training_seed0_review'
ARMS = ('screen', 'error', 'dark', 'rgb', 'wrong', 'ir')
NEW = tuple(f'val_capacity_{a}_s0' for a in ARMS)
OLD = ('val_ir_s0', 'val_uniform_s0', 'val_rgb_s0',
       'val_shape_raw_ir_s0', 'val_shape_raw_rgb_s0')
NAMES = (*NEW, *OLD)
CANDIDATE = NEW[-1]
REFS = (*NEW[:-1], *OLD[:2])
GUARDS = REFS[:-1]
REGION = 'dark_thermal_structure'
FULL = ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX')
LABELS = dict(zip(NAMES, ('screen', 'error', 'dark', 'RGB支持', '错配IR支持',
    '正确IR支持（候选）', '旧IR', '旧uniform', '旧RGB', 'Phase10 raw IR', 'Phase10 raw RGB')))
HASHES = {}


def read(path):
    p = ROOT / path
    raw = p.read_bytes()
    HASHES[str(p.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    require(not OUT.exists(), 'Refusing to overwrite prior review')
    summaries, per_view, repooled, rows = {}, {}, {}, {}
    for name in NAMES:
        s = read(f'reports/{name}/metrics.json')
        v = read(f'reports/{name}/metrics_per_view.json')
        require(len(v) == s['frames'] == 92, f'{name}: frame count')
        require(list(v) == [f'{i:05d}.png' for i in range(92)], f'{name}: order')
        require(all(item['shape'] == [240, 320, 3] for item in v.values()), f'{name}: resolution')
        require(all(math.isfinite(s['full'][k]) for k in FULL), f'{name}: nonfinite')
        for region in ('dark', 'thermal_structure', REGION):
            rv = [x['regions'][region] for x in v.values()]
            count = sum(x['gradient_samples'] for x in rv)
            pooled = math.fsum(x['gradient_abs_error_sum'] for x in rv) / count
            require(count == s['regions'][region]['gradient_samples'], f'{name}/{region}: sample count')
            require(abs(pooled - s['regions'][region]['gradient_MAE']) <= 1e-14,
                    f'{name}/{region}: sufficient statistics disagree')
            repooled[f'{name}/{region}'] = {'samples': count, 'pooled': pooled,
                'stored': s['regions'][region]['gradient_MAE']}
        summaries[name], per_view[name] = s, v
        rows[name] = {'E': s['regions'][REGION]['gradient_MAE'],
                      'P': s['full']['PSNR'], 'V': s['full']['LPIPS_VGG']}
    base = summaries[CANDIDATE]
    for name in NAMES:
        s = summaries[name]
        require(all(s[k] == base[k] for k in ('protocol', 'gt_sha256', 'thermal_sha256')),
                f'{name}: protocol or input hashes differ')
        for key in per_view[CANDIDATE]:
            for region in ('dark', 'thermal_structure', REGION):
                for count in ('pixels', 'gradient_samples'):
                    require(per_view[name][key]['regions'][region][count] ==
                        per_view[CANDIDATE][key]['regions'][region][count], f'{name}: support differs')
    # Recompute all nineteen inequalities directly, without quality helper imports.
    calculated = []
    for metric, refs in (('E', REFS), ('P', GUARDS), ('V', GUARDS)):
        for ref in refs:
            delta = rows[CANDIDATE][metric] - rows[ref][metric]
            passed = (rows[CANDIDATE]['E'] < rows[ref]['E'] if metric == 'E' else
                      delta >= -.1 if metric == 'P' else delta <= 0)
            calculated.append(dict(metric=metric, reference=ref, difference=delta, passed=passed))
    # Read the official result after calculation; author is explicitly not blinded.
    d = read('reports/capacity_training_seed0_decision.json')
    require(d['status'] == 'rejected' and d['rejection_scope'] == 'registered_nineteen_quality_gates'
        and d['candidate_quality_gates_evaluated'] and d['all_inputs_unchanged_after_check'], 'Decision incomplete')
    require(set(d['metrics_by_run']) == set(NAMES), 'Model inventory differs')
    require(len(d['scalar_decision']['gates']) == len(calculated) == 19, 'Gate inventory differs')
    for a, b in zip(calculated, d['scalar_decision']['gates']):
        require(all(a[k] == b[k] for k in a), 'Independent gate differs')
    passed_count = sum(x['passed'] for x in calculated)
    require(passed_count == d['scalar_decision']['passed_count'] == 12, 'Gate count differs')
    require(d['scalar_decision']['accepted'] == all(x['passed'] for x in calculated) == False,
        'Acceptance differs')
    for name in NAMES:
        require(summaries[name] == d['metrics_by_run'][name]['summary'], f'{name}: frozen summary differs')
    comparison = {}
    for ref in REFS:
        source = d['comparisons'][ref]
        require(source['input_validation']['passed'], 'Unvalidated comparison')
        require(source['bootstrap_protocol']['block_size_evaluated_frames'] == 4 and
                source['bootstrap_protocol']['repetitions'] == 2000 and
                source['bootstrap_protocol']['seed'] == 20261114, 'Unexpected CI protocol')
        c = source['runs'][CANDIDATE]['primary_comparison']
        require(c['difference_run_minus_reference'] == rows[CANDIDATE]['E'] - rows[ref]['E'], 'CI point mismatch')
        comparison[ref] = c
    resources = {}
    for name in NEW:
        r = read(f'reports/{name}/run.json')
        a = read(f'reports/{name}/capacity_training_audit.json')
        require(a['complete'] and a['completed_steps'] == 30000 and a['gaussian_steps'] == 41782659400,
                f'{name}: incomplete budget')
        require(len(a['density_events']) == 144 and a['auxiliary_calls'] == 14900, 'Event count differs')
        resources[name] = {k: r[k] for k in ('gaussians', 'peak_allocated_gib', 'seconds_including_preload_and_save')}
        resources[name].update({k: a[k] for k in ('N_before_final_cleanup', 'N_after_final_cleanup', 'gaussian_steps')})
        resources[name]['density_totals'] = {k: sum(e[k] for e in a['density_events'])
            for k in ('clone_count', 'split_parent_count', 'extra_prune_count')}
    completion = read('reports/capacity_training_seed0_completion.json')
    require(completion['all_six_complete'] and completion['actual_parent_exit_code'] == 0, 'Queue not complete')
    require(sum(len(x['stages']) for x in completion['runs'].values()) == 18 and
        all(s['actual_exit_code'] == 0 for x in completion['runs'].values() for s in x['stages']), 'Child exit failure')
    for path, digest in HASHES.items():
        require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, 'Input changed')
    review = dict(schema='capacity_training.arithmetic_review.v1', author_has_seen_original_decision=True,
        independence_scope='Independent arithmetic implementation, not a blinded independent researcher',
        quality_helper_imported=False, checker_imported=False, torch_imported='torch' in sys.modules,
        gpu_used=False, input_sha256=HASHES, inputs_unchanged=True, models=summaries,
        repooled_regions=repooled, gates=calculated, passed_count=passed_count, accepted=False,
        original_decision_matches=True, original_bootstrap_comparisons=comparison, resources=resources,
        limits=['Does not re-render or recompute SSIM/LPIPS/CI; frozen full checker binds those artifacts.',
                '1e-14 is a repooling check tolerance, never a quality inequality epsilon.',
                'One seed, same-scene internal validation; not an official DTG comparison.'])
    OUT.mkdir()
    (OUT/'review.json').write_text(json.dumps(review, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = ['# 第12阶段终局：IR支持的容量分配未达到目标', '',
        '**固定候选关闭，不运行seed1。** 六组均从头完成30,000步及92帧评估，18个子阶段及父进程实际退出0。来源检查通过后，19项质量门槛通过12项：主ROI 1/7、PSNR 6/6、VGG 5/6。', '',
        '数据为644/92内部划分、320×240、batch4；六组都保持正确配对IR参数监督.1。wrong仅错配容量支持图，不是错配参数监督。以下显示舍入不参与判定。', '',
        '| 模型 | PSNR ↑ | SSIM ↑ | VGG ↓ | Alex ↓ | 主ROI gradient MAE ↓ |',
        '|---|---:|---:|---:|---:|---:|']
    for name in (*OLD, *NEW):
        s = summaries[name]
        lines.append('| ' + ' | '.join([LABELS[name], *[f'{s["full"][k]:.8f}' for k in FULL],
            f'{rows[name]["E"]:.12f}']) + ' |')
    lines += ['', '## 原规则与原区间', '',
        '正的误差减少率表示候选更好；区间原样取冻结判定的4帧时间块、2000次配对bootstrap，非训练种子区间，也没有新增区间门槛。', '',
        '| 参考 | 主误差减少率 % | 原95%区间 % | PSNR差 dB | VGG差 |', '|---|---:|---|---:|---:|']
    for ref, c in comparison.items():
        ci = c['ci95_improvement_percent']
        lines.append(f'| {LABELS[ref]} | {c["improvement_percent"]:+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] | '
            f'{rows[CANDIDATE]["P"]-rows[ref]["P"]:+.8f} | {rows[CANDIDATE]["V"]-rows[ref]["V"]:+.10f} |')
    lines += ['', '| 指标 | 参考 | 候选−参考原差值 | 原门槛 | 结果 |', '|---|---|---:|---|---|']
    for g in calculated:
        criterion = {'E': '< 0', 'P': '≥ −.1 dB', 'V': '≤ 0'}[g['metric']]
        lines.append(f'| {g["metric"]} | {LABELS[g["reference"]]} | {g["difference"]:.17g} | {criterion} | '
            + ('通过' if g['passed'] else '**失败**') + ' |')
    lines += ['', '候选仅在主ROI点值上优于错配支持，VGG却不及该控制；其余六项主指标均失败。全部新组的主ROI都不及旧IR和uniform。不能改选error/screen等控制为IR候选，也不能用PSNR改善替代预定结构目标。', '',
        '## 资源与共同背景', '', '| 新组 | 导出高斯数 | 峰值分配显存 GiB | 秒数（含预载入/保存） | clone父点累计 | split父点累计 | 补充剪枝累计 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, r in resources.items():
        t = r['density_totals']
        lines.append(f'| {LABELS[name]} | {r["gaussians"]:,} | {r["peak_allocated_gib"]:.6f} | '
            f'{r["seconds_including_preload_and_save"]:.3f} | {t["clone_count"]:,} | {t["split_parent_count"]:,} | {t["extra_prune_count"]:,} |')
    lines += ['', '六组各144次密度事件、14,900次辅助归因、41,782,659,400 Gaussian-step，清理前均1,499,358点。最终1/255 opacity清理后的点数允许不同。同N不等于同计算量；共享桌面GPU上的墙钟不是受控速度排名。', '',
        '新screen也使用共同固定名额、补充opacity剪枝、有效父点约束及私有Python采样序列，与旧native训练不同。六组只能检验这一共同背景下的容量排名；这张矩阵不能单独归因共同控制器和视图序列各自的影响。screen统计四RGB槽，归因臂统计首槽；IR信息主要对比在归因臂之间。错配支持同时破坏内容/姿态/时间，不是纯时间因果干预。', '',
        '## 核验、结论边界与归档', '',
        '本脚本不导入训练、冻结检查器或capacity_quality，直接从11份原metrics及逐帧充分统计复算33个区域汇总与全部19条不等式，和规范判定一致。作者事先已见结果，因此这里只称独立实现的算术复核，不称盲审或独立研究者复核。未重新计算SSIM/LPIPS或bootstrap；实际PNG/LFS/来源由此前完整检查器核验。全部原区域汇总保存在review.json。', '',
        '固定组合关闭：不调系数2、ROI、支持图、排名聚合、数量曲线、采样或阈值救结果；不运行seed1，不进入新736/736比较。当前仅同场景单seed内部验证，不能与DTG官方736/736指标拼表，也没有新算法超过DTG及既有IR的结论。', '',
        '六组完整最终权重通过本地Git LFS纳管，逐组训练及评估分别提交；未配置远端、未推送。正式队列和检查器无技术失败。', '',
        '- [冻结协议](../PROTOCOL_12_CAPACITY_TRAINING.md)',
        '- [规范判定](../capacity_training_seed0_decision.json)',
        '- [实际队列完成与逐组权重](../capacity_training_seed0_completion.json)',
        '- [算术复核及全部原区域](review.json)',
        '- [图表](comparison.png)', '',
        f'规范判定 SHA256：`{HASHES["reports/capacity_training_seed0_decision.json"]}`。', '']
    (OUT/'README_zh.md').write_text('\n'.join(lines), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order = (*OLD, *NEW)
    english = ['old IR', 'old uniform', 'old RGB', 'P10 raw IR', 'P10 raw RGB',
               'screen', 'error', 'dark', 'RGB support', 'wrong IR support', 'IR support (candidate)']
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), layout='constrained')
    colors = ['#778899']*5 + ['#4477aa']*5 + ['#bb4455']
    for i, name in enumerate(order):
        axes[0].scatter(rows[name]['E']*1000, i, c=colors[i], s=45)
    axes[0].set(yticks=range(11), yticklabels=english, xlabel='Primary ROI gradient MAE x 1000 (lower better)',
                title='All 11 models: internal validation')
    axes[0].invert_yaxis(); axes[0].grid(axis='x', alpha=.25)
    for i, (ref, c) in enumerate(comparison.items()):
        lo, hi = c['ci95_improvement_percent']; mid = c['improvement_percent']
        axes[1].plot([lo, hi], [i, i], color='#4477aa')
        axes[1].scatter(mid, i, color='#bb4455', s=35)
    axes[1].axvline(0, color='black', lw=.8)
    axes[1].set(yticks=range(7), yticklabels=['screen', 'error', 'dark', 'RGB support', 'wrong IR support', 'old IR', 'old uniform'],
        xlabel='Candidate error reduction % (positive better)', title='Original paired block intervals (95%)')
    axes[1].invert_yaxis(); axes[1].grid(axis='x', alpha=.25)
    fig.suptitle('Phase12: rejected, 12/19 gates; one seed, 644/92 split, 320x240', fontsize=13)
    fig.savefig(OUT/'comparison.png', dpi=180)
    fig.savefig(OUT/'comparison.svg')
    plt.close(fig)
    require('torch' not in sys.modules, 'Unexpected Torch import')
    require(all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h for p, h in HASHES.items()), 'Late input mutation')
    print(json.dumps({'review': str(OUT), 'passed_count': passed_count, 'original_decision_matches': True,
                      'regions_repooled': len(repooled), 'torch_imported': False}))


if __name__ == '__main__':
    main()
