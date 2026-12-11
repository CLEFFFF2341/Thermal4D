"""Describe complete phase10 topology audits only; no quality/model/GPU access.

Requires all six same-seed final audits before producing any real report.
--self-test writes clearly synthetic inputs/results only below .runtime.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('raw_rgb', 'raw_ir', 'raw_wrongtime', 'q_rgb', 'q_ir', 'q_wrongtime')
MODALITIES = ('rgb', 'ir', 'wrongtime')
ITERATIONS = tuple(range(600, 14901, 100))
CAP = 1500000
START_N = 14316
COLORS = {'raw': '#31688e', 'q': '#bc5090'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(name, audit, *, synthetic):
    mode = 'raw' if '_raw_' in name else 'conditional'
    ir = not name.rsplit('_s', 1)[0].endswith('_rgb')
    require(audit.get('synthetic', False) is synthetic, 'Synthetic/real audit boundary differs: '+name)
    require(audit['schema'] == 'shape_topology.audit.v1' and audit['mode'] == mode and
            audit['enabled'] is True and audit['complete'] is True and audit['failures'] == [],
            'Audit is incomplete/failed or mode differs: '+name)
    require(audit['completed_steps'] == 30000 and audit['last_completed_iteration'] == 29999 and
            audit['rgb_view_observations'] == 120000 and audit['ir_view_observations'] == (30000 if ir else 0) and
            audit['thermal_weight'] == (.1 if ir else 0.) and audit['thermal_batch_mode'] == 'first',
            'Audit budget/supervision differs: '+name)
    require(Path(audit['identity']['config_path']).name == name+'.yaml', 'Audit configuration name/seed differs: '+name)
    events = audit['density_events']
    require([event['iteration'] for event in events] == list(ITERATIONS), 'Expected all 144 density events: '+name)
    previous = START_N
    for event in events:
        require(event['complete'] is True and event['mode'] == mode and event['cap'] == CAP and
                event['N_before'] == previous, 'Density mode/count continuity differs: '+name)
        keys = ('N_before', 'N_after_append', 'N_after', 'clone_count', 'split_parent_count',
                'split_child_count', 'original_score_candidate_count')
        require(all(type(event[k]) is int and event[k] >= 0 for k in keys), 'Invalid density integer')
        require(event['N_after'] <= CAP and event['original_score_candidate_count'] <= event['N_before'] and
                event['split_child_count'] == 2*event['split_parent_count'] and
                event['N_after_append'] == event['N_before']+event['clone_count']+event['split_child_count'],
                'Clone/split/append count differs')
        p = event['prune_counts']
        causes = ('split_parent', 'low_opacity', 'left_degenerate_rotation', 'right_degenerate_rotation', 'oversize')
        require(set(p) == {*causes, 'union'} and all(type(v) is int and 0 <= v <= event['N_after_append'] for v in p.values()),
                'Invalid prune counts')
        require(p['split_parent'] == event['split_parent_count'] and max(p[k] for k in causes) <= p['union'] <= sum(p[k] for k in causes) and
                event['N_after'] == event['N_after_append']-p['union'], 'Prune union/count differs')
        require(event['oversize_prune_enabled'] is (event['iteration'] > 3000) and
                (event['oversize_prune_enabled'] or p['oversize'] == 0), 'Oversize schedule differs')
        available = CAP-event['N_before']
        require(event['available_before'] == available and event['cap_limited'] is (event['original_score_candidate_count'] > max(0, available)) and
                event['cap_full_before'] is (event['N_before'] >= CAP), 'Cap metadata differs')
        require(finite(event['seconds']) and event['seconds'] >= 0, 'Invalid density timing')
        previous = event['N_after']


def collect(reports_root, seed, *, synthetic=False):
    """Fixed six paths only; do not import scientific checkers or inspect metrics."""
    require(seed in (0, 1), 'Expected seed0 or seed1')
    paths = {arm: Path(reports_root)/f'val_shape_{arm}_s{seed}'/'shape_topology_audit.json' for arm in ARMS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    require(not missing, 'All six final audits required; missing: '+repr(missing))
    audits, hashes = {}, {}
    for arm, path in paths.items():
        raw = path.read_bytes()
        hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        audit = json.loads(raw)
        validate(f'val_shape_{arm}_s{seed}', audit, synthetic=synthetic)
        audits[arm] = audit
    return audits, hashes


def summarize(audits):
    result = {}
    for arm in ARMS:
        events = audits[arm]['density_events']
        result[arm] = {'mode': audits[arm]['mode'], 'events': len(events), 'initial_N': events[0]['N_before'],
            'N_after_last_density': events[-1]['N_after'],
            'clone_parent_total': sum(row['clone_count'] for row in events),
            'split_parent_total': sum(row['split_parent_count'] for row in events),
            'split_child_total': sum(row['split_child_count'] for row in events),
            'prune_union_total': sum(row['prune_counts']['union'] for row in events),
            'oversize_prune_total': sum(row['prune_counts']['oversize'] for row in events),
            'cap_limited_events': sum(row['cap_limited'] for row in events),
            'cap_limited_fraction': sum(row['cap_limited'] for row in events)/len(events),
            'cap_full_before_events': sum(row['cap_full_before'] for row in events),
            'audit_wall_seconds_record_only': math.fsum(row['seconds'] for row in events)}
        s = result[arm]
        require(s['N_after_last_density']-s['initial_N'] == s['clone_parent_total']+s['split_child_total']-s['prune_union_total'],
                'Aggregate topology conservation failed')
    return result


def plots(audits, seed, out, synthetic):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '2'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    fig, axes = plt.subplots(6, 3, figsize=(13, 15), sharex=True, sharey='row', layout='constrained')
    labels = ('N after density', 'Clone parents / event', 'Split parents / event',
              'Pruned union / event', 'Oversize cause / event', 'Cumulative cap-limited events (%)')
    titles = {'rgb': 'RGB only', 'ir': 'Correct first IR', 'wrongtime': 'Wrong-time first IR'}
    for column, modality in enumerate(MODALITIES):
        for prefix in ('raw', 'q'):
            rows = audits[prefix+'_'+modality]['density_events']
            limited = 0
            fractions = []
            for index, row in enumerate(rows, 1):
                limited += row['cap_limited']; fractions.append(100*limited/index)
            values = ([r['N_after'] for r in rows], [r['clone_count'] for r in rows],
                      [r['split_parent_count'] for r in rows], [r['prune_counts']['union'] for r in rows],
                      [r['prune_counts']['oversize'] for r in rows], fractions)
            for row_index, y in enumerate(values):
                axes[row_index, column].plot(ITERATIONS, y, color=COLORS[prefix],
                    linestyle='-' if prefix=='raw' else '--', linewidth=1.35,
                    label='raw' if prefix=='raw' else 'conditional Q')
        axes[0, column].set_title(titles[modality], weight='bold')
        for row_index in range(6):
            ax = axes[row_index, column]
            ax.grid(alpha=.22); ax.set_ylim(bottom=0)
            if row_index < 5: ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, integer=True))
            ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
            if column == 0: ax.set_ylabel(labels[row_index])
            if row_index == 5: ax.set_xlabel('Training iteration (density events only)')
        axes[0, column].legend(loc='best', fontsize=8)
    for ax in axes[-1]: ax.set_ylim(0, 105)
    fig.suptitle(('SYNTHETIC DEMONSTRATION — ' if synthetic else '')+f'Phase10 topology audit, seed {seed}\n'
                 'All 144 events per arm; N excludes final cleanup; prune causes overlap; no quality or causal inference', fontsize=13)
    fig.savefig(out/'density_events.png', dpi=145)
    fig.savefig(out/'density_events.pdf')
    plt.close(fig)
    return {'matplotlib_version': matplotlib.__version__}


def markdown(summary, audits, seed, synthetic):
    lines = ['# 第10阶段拓扑事件描述'+('（明确合成示例）' if synthetic else ''), '',
        f'种子 {seed}，按协议固定顺序完整保留六组，每组144次增密事件；仅读最终审计JSON。', '',
        'N末项为14900次迭代增密回调结束的数量，不是30k最终清理后的模型大小。clone/split统计父点；'
        'oversize是可能与其他原因重叠的剪枝原因，不能与union相加。cap比例按144个事件计数，不按训练步数计。'
        '这些描述不构成质量门槛、IR因果证据或算法排名。', '',
        '| 组 | 初始N | 最后增密N | clone父点累计 | split父点累计 | prune union累计 | oversize累计 | cap受限事件/144 | cap受限比例 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm, s in summary.items():
        lines.append(f"| {arm} | {s['initial_N']} | {s['N_after_last_density']} | {s['clone_parent_total']} | "
                     f"{s['split_parent_total']} | {s['prune_union_total']} | {s['oversize_prune_total']} | "
                     f"{s['cap_limited_events']}/144 | {s['cap_limited_fraction']:.6%} |")
    lines += ['', '审计walltime仅按固定组序留档，不用于速度或优劣排名；含GPU共享负载、同步和读出开销。', '',
              '| 组 | 审计记录秒数合计 |', '|---|---:|']
    lines += [f"| {arm} | {s['audit_wall_seconds_record_only']:.9f} |" for arm, s in summary.items()]
    lines += ['', '![完整密度事件](density_events.png)', '',
              '完整未舍入统计、事件和输入SHA见 `density_summary.json`。以下计数表不省略任何事件。']
    for modality in MODALITIES:
        lines += ['', f'## {modality}：144事件逐项raw/Q并列', '',
            '| 迭代 | raw N后 | Q N后 | raw clone | Q clone | raw split父 | Q split父 | raw prune union | Q prune union | raw oversize | Q oversize | raw cap受限 | Q cap受限 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a, b in zip(audits['raw_'+modality]['density_events'], audits['q_'+modality]['density_events']):
            values = [a['iteration'], a['N_after'], b['N_after'], a['clone_count'], b['clone_count'],
                a['split_parent_count'], b['split_parent_count'], a['prune_counts']['union'], b['prune_counts']['union'],
                a['prune_counts']['oversize'], b['prune_counts']['oversize'], int(a['cap_limited']), int(b['cap_limited'])]
            lines.append('| '+' | '.join(map(str, values))+' |')
    return '\n'.join(lines)+'\n'


def report(reports_root, seed, out, *, synthetic=False):
    out = Path(out).resolve()
    require(not out.exists(), 'Output already exists; evidence will not be overwritten')
    script_hash = sha(__file__)
    audits, inputs = collect(reports_root, seed, synthetic=synthetic)
    summary = summarize(audits)
    out.mkdir(parents=True, exist_ok=False)
    versions = plots(audits, seed, out, synthetic)
    with (out/'README_zh.md').open('x', encoding='utf-8') as stream:
        stream.write(markdown(summary, audits, seed, synthetic))
    unchanged = all(sha(path)==digest for path, digest in inputs.items()) and sha(__file__)==script_hash
    value = {'schema': 'shape_density.description.v1', 'synthetic': synthetic, 'seed': seed,
        'complete': unchanged, 'all_six_final_audits_required': True, 'event_iterations': list(ITERATIONS),
        'summary_fixed_order': summary, 'all_density_events': {arm: audits[arm]['density_events'] for arm in ARMS},
        'input_sha256': inputs, 'script_sha256': script_hash, 'original_inputs_unchanged': unchanged,
        'quality_metrics_read': False, 'models_loaded': False, 'gpu_used': False, 'torch_imported': 'torch' in sys.modules,
        'no_algorithm_selection_or_new_quality_gates': True, 'no_ir_causal_inference': True,
        'walltime_recorded_without_ranking': True, 'N_is_pre_final_cleanup': True, **versions,
        'artifact_sha256': {p.name: sha(p) for p in out.iterdir() if p.is_file()}}
    write_json(out/'density_summary.json', value)
    require(unchanged and not value['torch_imported'], 'Inputs changed or Torch imported')
    return {'complete': True, 'synthetic': synthetic, 'seed': seed, 'output': str(out),
            'summary_sha256': sha(out/'density_summary.json'), 'events_per_arm': len(ITERATIONS)}


def synthetic_audit(arm, seed):
    mode = 'raw' if arm.startswith('raw_') else 'conditional'
    weight = 0. if arm.endswith('_rgb') else .1
    events, n = [], START_N
    for index, iteration in enumerate(ITERATIONS):
        # Deliberately artificial capacity trajectory, unrelated to any real arm.
        limited = index >= 70
        available = CAP-n
        split = 0 if limited else 3+(index % 3)
        clone = max(0, available) if index==69 else (0 if limited else min(20000+ARMS.index(arm), n-split))
        over = 1 if iteration>3000 and not limited and index!=69 else 0
        union = split+over
        after_append = n+clone+2*split
        after = after_append-union
        if index==69:
            clone -= split; after_append -= split; after -= split
        events.append({'iteration': iteration, 'complete': True, 'mode': mode, 'cap': CAP,
            'N_before': n, 'N_after_append': after_append, 'N_after': after, 'clone_count': clone,
            'split_parent_count': split, 'split_child_count': 2*split, 'original_score_candidate_count': 1 if limited else clone+split,
            'prune_counts': {'split_parent': split, 'low_opacity': 0, 'left_degenerate_rotation': 0,
                             'right_degenerate_rotation': 0, 'oversize': over, 'union': union},
            'oversize_prune_enabled': iteration>3000, 'available_before': available,
            'cap_limited': limited, 'cap_full_before': n>=CAP, 'seconds': .01+ARMS.index(arm)*.001})
        n = after
    return {'schema': 'shape_topology.audit.v1', 'synthetic': True, 'mode': mode, 'enabled': True,
        'complete': True, 'failures': [], 'completed_steps': 30000, 'last_completed_iteration': 29999,
        'rgb_view_observations': 120000, 'ir_view_observations': 30000 if weight else 0,
        'thermal_weight': weight, 'thermal_batch_mode': 'first',
        'identity': {'config_path': f'SYNTHETIC/val_shape_{arm}_s{seed}.yaml'}, 'density_events': events}


def self_test(out):
    out = Path(out).resolve()
    require(out.is_relative_to((ROOT/'.runtime').resolve()) and not out.exists(), 'Synthetic output must be new and below .runtime')
    out.mkdir(parents=True, exist_ok=False)
    inputs = out/'synthetic_inputs'
    for arm in ARMS:
        path = inputs/f'val_shape_{arm}_s0'/'shape_topology_audit.json'
        path.parent.mkdir(parents=True, exist_ok=False); write_json(path, synthetic_audit(arm, 0))
    checks = []
    a = synthetic_audit('q_ir', 0)
    for label, change in [('incomplete', lambda x: x.update(complete=False)),
                          ('failed', lambda x: x.update(failures=[{'synthetic': True}])),
                          ('missing_event', lambda x: x['density_events'].pop()),
                          ('bad_union', lambda x: x['density_events'][0]['prune_counts'].update(union=999)),
                          ('wrong_seed', lambda x: x['identity'].update(config_path='val_shape_q_ir_s1.yaml'))]:
        bad = copy.deepcopy(a); change(bad)
        try: validate('val_shape_q_ir_s0', bad, synthetic=True)
        except ValueError: checks.append('reject_'+label)
        else: raise AssertionError(label)
    try: collect(out/'absent_six_groups', 0, synthetic=True)
    except ValueError: checks.append('reject_missing_groups')
    else: raise AssertionError('Missing groups accepted')
    try: validate('val_shape_q_ir_s0', a, synthetic=False)
    except ValueError: checks.append('reject_synthetic_in_real_mode')
    else: raise AssertionError('Synthetic input accepted as real')
    result = report(inputs, 0, out/'SYNTHETIC_report', synthetic=True)
    saved = json.loads((out/'SYNTHETIC_report/density_summary.json').read_text(encoding='utf-8'))
    require(len(saved['all_density_events'])==6 and all(len(x)==144 for x in saved['all_density_events'].values()), 'Events omitted')
    require(all(row['cap_limited_events']==74 and row['N_after_last_density']==CAP for row in saved['summary_fixed_order'].values()),
            'Synthetic cap fraction/count is wrong')
    checks += ['all_864_events_retained', 'aggregate_count_conservation', 'cap_fraction_denominator_144',
               'inputs_unchanged', 'static_png_pdf_generated']
    check = {'all_passed': True, 'synthetic_only': True, 'checks': checks, 'script_sha256': sha(__file__),
             'real_candidate_audits_read': False, 'quality_metrics_read': False, 'gpu_used': False,
             'torch_imported': 'torch' in sys.modules, 'report': result}
    write_json(out/'checks.json', check)
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--seed', type=int, choices=(0, 1))
    parser.add_argument('--reports-root', type=Path, default=ROOT/'reports')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        require(args.seed is None, 'Synthetic mode uses fixed synthetic seed0 only')
        destination = args.out or ROOT/'.runtime'/f'shape_density_selftest_{time.time_ns()}'
        result = self_test(destination)
    else:
        require(args.seed is not None and args.out is not None, 'Real mode requires --seed and new --out')
        result = report(args.reports_root, args.seed, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
