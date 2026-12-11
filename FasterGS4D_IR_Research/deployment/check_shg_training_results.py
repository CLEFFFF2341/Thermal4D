"""Verify complete frozen SHG artifacts before the unchanged 19 scalar gates.

CPU only. No training or alternate candidate selection. Artifact failures are
technical failures, distinct from complete-matrix quality rejection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT)]
import prepare_shg_training as prepare
import shg_run_receipts as receipts
import check_moment_training_results as shared
import compare_results as compare
from prototypes import shg_quality as quality

require, sha = prepare.require, prepare.sha
NEW_FILES = ('run.json', 'training_run.json', 'train_process.json', 'render_process.json', 'evaluate_process.json',
             'train_entry_result.json', 'render_entry_result.json', 'render_receipt.json', 'evaluation_receipt.json',
             'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
OLD_FILES = ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
def bind(path, hashes):
    path = Path(path).resolve()
    digest = sha(path)
    prepare.merge_hashes(hashes, {str(path): digest})
    return digest


def read(path, hashes):
    path = Path(path).resolve()
    raw = path.read_bytes()
    prepare.merge_hashes(hashes, {str(path): hashlib.sha256(raw).hexdigest()})
    def unique_pairs(pairs):
        value = {}
        for key, child in pairs:
            require(key not in value, 'Duplicate JSON key: ' + key)
            value[key] = child
        return value
    return json.loads(raw, object_pairs_hook=unique_pairs)


def bind_receipt_files(value, hashes):
    """Bind external evidence referenced by verified JSON, including logs."""
    if isinstance(value, dict):
        if 'path' in value and 'sha256' in value and isinstance(value['path'], str):
            require(bind(value['path'], hashes) == value['sha256'], 'Referenced artifact changed')
        for stem in ('stdout', 'stderr', 'entry_result'):
            if stem+'_path' in value and stem+'_sha256' in value:
                require(bind(value[stem+'_path'], hashes) == value[stem+'_sha256'], 'Referenced process evidence changed')
        for child in value.values():
            bind_receipt_files(child, hashes)
    elif isinstance(value, list):
        for child in value:
            bind_receipt_files(child, hashes)


def discover(names):
    missing = []
    for name in names:
        report = ROOT / 'reports' / name
        files = NEW_FILES if name in prepare.NAMES else OLD_FILES
        for path in [ROOT / 'configs' / (name+'.yaml'), *[report / filename for filename in files]]:
            if not path.is_file():
                missing.append(str(path))
    return missing


def verify_new_run(name, metadata, seed0_hash, hashes):
    report = ROOT / 'reports' / name
    binding = prepare.launch_binding(name, metadata, seed0_hash)
    run = read(report / 'run.json', hashes)
    training = read(report / 'training_run.json', hashes)
    require({key: value for key, value in run.items() if key not in ('rendered_views', 'evaluation_path', 'render_receipt')} == training,
            'Final report changed immutable training fields')
    entries = {action: receipts.verify_success(report, name, action, binding) for action in ('train', 'render')}
    evaluation = receipts.verify_evaluation(name, binding)
    render = read(report / 'render_receipt.json', hashes)
    for filename in NEW_FILES:
        # Metrics are only hashed here; parsing is postponed until every run has provenance.
        bind(report / filename, hashes)
    for action in ('train', 'render', 'evaluate'):
        process = read(report / (action+'_process.json'), hashes)
        bind_receipt_files(process, hashes)
    for entry in entries.values():
        bind_receipt_files(entry, hashes)
    bind_receipt_files(evaluation, hashes)
    for segment in run['sh_initialization']['segments']:
        launch = read(segment['reference']['path'], hashes)
        bind_receipt_files(launch['sh_lineage']['resume_checkpoint'], hashes)
    checkpoint = shared.verify_checkpoint_lfs(name, run, hashes)
    return run, render, {'actual_processes_verified': True, 'completion': run['final_recovery']['optimizer_validation'],
                         'initialization': run['sh_initialization'], 'checkpoint': checkpoint}


def verify_old_run(name, metadata, hashes):
    report = ROOT / 'reports' / name
    run = read(report / 'run.json', hashes)
    require(run['name'] == name and run['seed'] == int(name[-1]) and run['iterations'] == 30000 and
            run['train_views'] == 644 and run['eval_views'] == run['rendered_views'] == 92 and
            run['parameters_finite'] is True and run['config_sha256'] == sha(ROOT / 'configs' / (name+'.yaml')),
            'Historical run/config/budget identity differs: '+name)
    prepare.verify_hashes(metadata['reference_files'][name])
    prepare.merge_hashes(hashes, metadata['reference_files'][name])
    checkpoint = shared.verify_checkpoint_lfs(name, run, hashes)
    require(receipts.png_hashes(run['evaluation_path']), 'Historical actual PNG set incomplete')
    return run, None, {'checkpoint': checkpoint,
        'scope': 'Historical existing run/checkpoint/PNG provenance only; not a retroactive SH process or complete launch proof',
        'legacy_ir_seed0_incomplete_launch_provenance': name == 'val_ir_s0'}


def interaction_coefficients(seed):
    return quality.interaction_coefficients(seed)


def pooled_interactions(errors, counts, seed):
    return quality.pooled_interactions(errors, counts, seed)


def check_stage(stage):
    require(stage in ('seed0', 'seed1'), 'Only registered seed stages are accepted')
    seed = int(stage[-1])
    hashes = {}
    result = {'schema': 'shg_training.decision.v1', 'stage': stage, 'status': 'pending',
              'candidate_quality_gates_evaluated': False, 'all_nineteen_passed': False,
              'all_inputs_unchanged_after_check': False, 'official_test_eligibility': False,
              'overall_method_success_claimed': False, 'DTG_win_claimed': False}
    try:
        metadata = prepare.verify_metadata()
        result.update(metadata_sha256=bind(prepare.METADATA, hashes), checker_sha256=bind(Path(__file__), hashes))
        prepare.merge_hashes(hashes, metadata['inputs_sha256'])
        prepare.merge_hashes(hashes, metadata['dataset_image_sha256'])
        seed0_hash = None
        if seed:
            prior = read(prepare.SEED0_DECISION, hashes)
            prepare.validate_seed0_decision(prior)
            seed0_hash = sha(prepare.SEED0_DECISION)
        required = quality.names(seed)
        historical = list(prepare.PHASE10) if seed == 0 else []
        result.update(required_runs=required, historical_phase10_names=historical,
                      phase10_seed1='not available; seed0 rows are never copied into seed1')
        missing = discover([*required, *historical])
        if missing:
            result['missing_artifacts'] = missing
            return result
        runs, render_receipts, provenance = {}, {}, {}
        # Entire matrix provenance first; no metrics parsed until this loop succeeds.
        for name in [*required, *historical]:
            fn = verify_new_run if name in prepare.NAMES else verify_old_run
            values = fn(name, metadata, seed0_hash, hashes) if name in prepare.NAMES else fn(name, metadata, hashes)
            runs[name], render_receipts[name], provenance[name] = values
        records, metrics, evidence, errors, counts = {}, {}, {}, {}, None
        for name in [*required, *historical]:
            report = ROOT / 'reports' / name
            summary = read(report / 'metrics.json', hashes)
            views = read(report / 'metrics_per_view.json', hashes)
            frame_names, sums, sample_counts = compare.validate_run(name, summary, views)
            require(len(frame_names) == 92 and not summary['protocol']['lpips_skipped'], 'Incomplete metric protocol')
            evidence[name] = shared.verify_png_metrics(name, runs[name], summary, views, metadata, hashes, render_receipts[name])
            metrics[name] = (summary, views)
            errors[name] = sums
            if counts is None:
                counts = sample_counts
            require(sample_counts == counts, 'Paired primary ROI supports differ')
            if name in required:
                records[name] = quality.metrics_to_record(summary, seed)
        comparison = compare.make_comparison(metrics, f'val_ir_s{seed}', block_size=4, repetitions=2000, seed=20261114)
        scalar = quality.decide(records, seed)
        result.update(status='eligible' if scalar['accepted'] else 'rejected', rejection_scope=None if scalar['accepted'] else 'quality',
                      candidate_quality_gates_evaluated=True, all_nineteen_passed=scalar['accepted'], scalar_decision=scalar,
                      unrounded_metrics=records, provenance=provenance, actual_png_audits=evidence,
                      full_metric_summaries={name: pair[0] for name, pair in metrics.items()},
                      per_view_artifacts={name: {'path': str(ROOT / 'reports' / name / 'metrics_per_view.json'),
                                               'sha256': sha(ROOT / 'reports' / name / 'metrics_per_view.json')} for name in metrics},
                      paired_comparison=comparison, interactions=pooled_interactions({name: errors[name] for name in required}, counts, seed),
                       cost_reports={name: {**{key: runs[name].get(key) for key in ('seconds_including_preload_and_save', 'wall_time_scope',
                           'wall_time_covers_full_training', 'peak_allocated_gib', 'peak_reserved_gib', 'gaussians', 'checkpoint', 'final_recovery',
                           'guard_progress', 'guard_cost_scope', 'probe_seconds', 'probe_time_scope', 'rgb_sh_direction_policy')},
                           'render_cost': {key: render_receipts[name][key] for key in ('guard_progress', 'seconds_including_render_and_png_save',
                               'wall_time_scope', 'peak_allocated_gib', 'peak_reserved_gib', 'probe_seconds', 'probe_time_scope')},
                           'attempt_cost_scope': 'Current successful segment and restored cumulative trajectory; failed/replayed work remains in immutable entry/process receipts and is not silently counted as full-run wall time'}
                          for name in required if name in prepare.NAMES},
                      limitations=['Only the native IR column is a new same-release control; historical RGB/wrongtime are not missing factorial cells.',
                                   'Forward conditional direction and its full color gradient are tested jointly.',
                                   'Same cap/budget does not imply matched Gaussian trajectories, realized capacity or random consumption.',
                                   metadata['historical_scope'], 'Same-scene reused holdout; no DTG superiority or cross-scene claim.'])
        prepare.verify_hashes(hashes)
        result.update(all_inputs_unchanged_after_check=True,
                      next_stage='seed1 seven-arm replication' if seed == 0 and scalar['accepted'] else
                                 'separate frozen official736/736 protocol' if scalar['accepted'] else 'closed; no seed or hyperparameter rescue')
    except (ValueError, KeyError, TypeError, OSError) as error:
        result.update(status='technical_rejected', rejection_scope='artifacts_or_provenance',
                      candidate_quality_gates_evaluated=False, all_nineteen_passed=False,
                      error={'type': type(error).__name__, 'message': str(error)})
    finally:
        result['input_sha256'] = hashes
        result['torch_imported'] = 'torch' in sys.modules
    require('torch' not in sys.modules, 'CPU result checker imported Torch')
    return result


def markdown(result):
    lines = ['# 条件位置 SH 冻结判定', '', f"阶段：{result['stage']}；状态：{result['status']}。", '']
    if not result['candidate_quality_gates_evaluated']:
        lines += ['未完成可解释的完整矩阵质量判定；不以技术/工件失败代替画质结论。', '',
                  json.dumps(result.get('error', result.get('missing_artifacts', [])), ensure_ascii=False, indent=2)]
        return '\n'.join(lines)+'\n'
    lines += [f"固定 19 项通过 {result['scalar_decision']['passed_count']}/19。", '',
              '| 运行 | 主区域 E | PSNR | VGG | SSIM | Alex |', '|---|---:|---:|---:|---:|---:|']
    for name, row in result['unrounded_metrics'].items():
        lines.append('| '+name+' | '+' | '.join(format(row[key], '.10g') for key in ('E', 'P', 'V', 'SSIM', 'Alex'))+' |')
    lines += ['', '表格仅显示格式化值，判定使用原始 JSON 数值。完整原区域、逐帧工件、成本、配对块区间与全部交互见同名 JSON。', '',
              '| 门槛 | 差值 C−R | 通过 |', '|---|---:|---|']
    for gate in result['scalar_decision']['gates']:
        lines.append(f"| {gate['id']} | {gate['difference']:.12g} | {gate['passed']} |")
    lines += ['', '限定：', '', *['- '+value for value in result['limitations']], '', '后续：'+result['next_stage']+'。']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('seed0', 'seed1'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out == ROOT / 'reports' / f'shg_training_{args.stage}_decision.json', 'Use the registered SHG decision path')
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Fresh report destination required')
    sources = {str(ROOT / path): sha(ROOT / path) for path in prepare.TOOLS if (ROOT / path).is_file()}
    result = check_stage(args.stage)
    prepare.verify_hashes(sources)
    result.update(source_sha256_before=sources, source_sha256_after=sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    with out.with_suffix('.md').open('x', encoding='utf-8') as stream:
        stream.write(markdown(result))
    print(json.dumps({'out': str(out), 'sha256': sha(out), 'status': result.get('status'),
                      'check_count': result.get('check_count'), 'quality_evaluated': result.get('candidate_quality_gates_evaluated', False)}))


if __name__ == '__main__':
    main()
