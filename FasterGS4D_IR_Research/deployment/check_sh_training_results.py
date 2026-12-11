"""Verify complete frozen SH artifacts before the registered 19 scalar gates.

CPU only. No training or alternate candidate selection. Artifact failures are
technical failures, distinct from complete-matrix quality rejection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT)]
import prepare_sh_training as prepare
import sh_run_receipts as receipts
import check_moment_training_results as shared
import compare_results as compare
from prototypes import sh_quality as quality

require, sha = prepare.require, prepare.sha
NEW_FILES = ('run.json', 'training_run.json', 'train_process.json', 'render_process.json', 'evaluate_process.json',
             'train_entry_result.json', 'render_entry_result.json', 'render_receipt.json', 'evaluation_receipt.json',
             'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
OLD_FILES = ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
SELF_TEST_SPEC = {'schema': 'sh_training.tools_cpu_spec.v1', 'real_data': False, 'gpu': False,
                 'cases': ['19 arithmetic exact/equality boundaries via shared helper', 'missing/mixed/nonfinite scalar rejection',
                           '30k integer steps/9-or10 groups/finite/alias/mode/source fields',
                           'actual process exit/Python/command/cwd/pid/log byte failures',
                           'registered arm parsing rejects unknown modes/seeds',
                           'shared-block pooled interaction algebra and fixed seed repeatability'],
                 'bootstrap': {'block_size': 4, 'repetitions': 2000, 'seed': 20261114},
                 'tolerance': 'exact gate comparisons; synthetic pooled algebra abs error <= 1e-14'}


def bind(path, hashes):
    path = Path(path).resolve()
    digest = sha(path)
    prepare.merge_hashes(hashes, {str(path): digest})
    return digest


def read(path, hashes):
    path = Path(path).resolve()
    raw = path.read_bytes()
    prepare.merge_hashes(hashes, {str(path): hashlib.sha256(raw).hexdigest()})
    return json.loads(raw)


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
        files = NEW_FILES if name.startswith('val_sh_') else OLD_FILES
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
    def term(arm):
        return f'val_sh_{arm}_s{seed}'
    rows = {}
    for supervision in ('rgb', 'ir', 'wrongtime'):
        rows['D_'+supervision] = {term('raw_bridge_'+supervision): 1, term('conditional_'+supervision): -1}
    for mode in ('raw_bridge', 'conditional'):
        rows['I_'+mode] = {term(mode+'_rgb'): 1, term(mode+'_ir'): -1}
        rows['J_'+mode] = {term(mode+'_wrongtime'): 1, term(mode+'_ir'): -1}
    for label, other in (('I_conditional_minus_I_raw_bridge', 'rgb'), ('J_conditional_minus_J_raw_bridge', 'wrongtime')):
        rows[label] = {term('conditional_'+other): 1, term('conditional_ir'): -1,
                       term('raw_bridge_'+other): -1, term('raw_bridge_ir'): 1}
    rows['bridge_ir_minus_native_ir'] = {term('raw_bridge_ir'): 1, term('native_ir'): -1}
    return rows


def pooled_interactions(errors, counts, seed):
    """Same four-frame draws for every coefficient expression, pool before subtracting."""
    expressions = interaction_coefficients(seed)
    required = set().union(*(set(value) for value in expressions.values()))
    require(required.issubset(errors) and counts and all(type(n) is int and n >= 0 for n in counts) and
            all(len(errors[name]) == len(counts) for name in required), 'Interaction sufficient-statistic shape mismatch')
    require(all(math.isfinite(v) and v >= 0 for name in required for v in errors[name]), 'Invalid error sums')
    total = sum(counts)
    require(total > 0, 'Empty primary ROI')
    blocks = [(start, min(start+4, len(counts))) for start in range(0, len(counts), 4)]
    block_counts = [sum(counts[a:b]) for a, b in blocks]
    block_errors = {name: [math.fsum(errors[name][a:b]) for a, b in blocks] for name in required}
    means = {name: math.fsum(errors[name])/total for name in required}
    points = {key: math.fsum(means[name]*coefficient for name, coefficient in terms.items()) for key, terms in expressions.items()}
    samples = {key: [] for key in expressions}
    rng, empty = random.Random(20261114), 0
    for _ in range(2000):
        indices = [rng.randrange(len(blocks)) for _ in blocks]
        denominator = sum(block_counts[index] for index in indices)
        if not denominator:
            empty += 1
            continue
        values = {name: math.fsum(block_errors[name][index] for index in indices)/denominator for name in required}
        for key, terms in expressions.items():
            samples[key].append(math.fsum(values[name]*coefficient for name, coefficient in terms.items()))
    return {'expressions': {key: {'coefficients': terms, 'point': points[key], 'percentile95': compare.interval(samples[key])}
                            for key, terms in expressions.items()},
            'block_size': 4, 'repetitions': 2000, 'seed': 20261114, 'valid_repetitions': 2000-empty,
            'zero_sample_repetitions': empty, 'shared_indices_for_all_expressions': True,
            'scope': 'Fixed-model sequence block sampling uncertainty; no training-seed interval or new acceptance test'}


def check_stage(stage):
    require(stage in ('seed0', 'seed1'), 'Only registered seed stages are accepted')
    seed = int(stage[-1])
    hashes = {}
    result = {'schema': 'sh_training.decision.v1', 'stage': stage, 'status': 'pending',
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
            fn = verify_new_run if name.startswith('val_sh_') else verify_old_run
            values = fn(name, metadata, seed0_hash, hashes) if name.startswith('val_sh_') else fn(name, metadata, hashes)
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
                      paired_comparison=comparison, interactions=pooled_interactions(errors, counts, seed),
                      cost_reports={name: {key: runs[name].get(key) for key in ('seconds_including_preload_and_save', 'wall_time_scope',
                          'wall_time_covers_full_training', 'peak_allocated_gib', 'peak_reserved_gib', 'gaussians', 'checkpoint', 'final_recovery')}
                          for name in required if name.startswith('val_sh_')},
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


def self_test():
    """Only synthesized dictionaries; specification above is fixed before execution."""
    checks = []
    def test(name, ok):
        require(ok, 'CPU synthetic failed: '+name)
        checks.append({'name': name, 'passed': True})
    def rejects(name, callback):
        try:
            callback()
        except (ValueError, KeyError, TypeError):
            test(name, True)
        else:
            test(name, False)
    for seed in (0, 1):
        rows = {name: {'seed': seed, 'E': 2., 'P': 30., 'V': .2, 'SSIM': .8, 'Alex': .1} for name in quality.names(seed)}
        candidate = f'val_sh_conditional_ir_s{seed}'
        rows[candidate]['E'] = 1.
        baseline = quality.decide(rows, seed)
        test(f'seed{seed}/all19', baseline['accepted'] and len(baseline['gates']) == 19)
        for gate in baseline['gates']:
            changed = copy.deepcopy(rows)
            metric, ref = gate['metric'], gate['reference']
            if metric == 'E':
                changed[ref]['E'] = changed[candidate]['E']
            elif metric == 'P':
                changed[ref]['P'] = changed[candidate]['P']+.1001
            else:
                changed[ref]['V'] = changed[candidate]['V']-.0001
            evaluated = quality.decide(changed, seed)
            test(f'seed{seed}/fail/{gate["id"]}', not evaluated['accepted'] and
                 not next(item for item in evaluated['gates'] if item['id'] == gate['id'])['passed'])
        changed = copy.deepcopy(rows); changed.pop(candidate)
        rejects(f'seed{seed}/missing', lambda: quality.decide(changed, seed))
        changed = copy.deepcopy(rows); changed[candidate]['E'] = float('nan')
        rejects(f'seed{seed}/nonfinite', lambda: quality.decide(changed, seed))
        changed = copy.deepcopy(rows); changed[candidate]['seed'] = 1-seed
        rejects(f'seed{seed}/mixedseed', lambda: quality.decide(changed, seed))
        changed = copy.deepcopy(rows)
        for row in changed.values():
            row['P'] = .1
        changed[candidate]['P'] = 0.
        test(f'seed{seed}/exact_P_boundary', quality.decide(changed, seed)['accepted'])
        changed[candidate]['P'] = math.nextafter(0., -math.inf)
        # The subnormal rounds away in subtraction; the helper must preserve that actual expression.
        test(f'seed{seed}/actual_binary_subtraction', quality.decide(changed, seed)['accepted'] == (changed[candidate]['P']-.1 >= -.1))
    for name in prepare.NAMES:
        test('identity/'+name, prepare.identity(name)[1] in (0, 1))
    for name in ('val_sh_conditional_ir_s2', 'val_sh_conditional_ir_sTrue', 'val_sh_unknown_s0', 'val_ir_s0'):
        rejects('badidentity/'+name, lambda name=name: prepare.identity(name))
    coefficients = interaction_coefficients(0)
    names = sorted(set().union(*(set(terms) for terms in coefficients.values())))
    counts = [1, 2, 3, 4, 0, 2, 1, 5, 2]
    errors = {name: [count*(index+1)*.001 for count in counts] for index, name in enumerate(names)}
    interactions = pooled_interactions(errors, counts, 0)
    test('shared draws repeatable', interactions == pooled_interactions(errors, counts, 0))
    for key, item in interactions['expressions'].items():
        expected = math.fsum((names.index(name)+1)*.001*coef for name, coef in item['coefficients'].items())
        test('pooled/'+key, abs(item['point']-expected) <= 1e-14 and all(abs(x-expected) <= 1e-14 for x in item['percentile95']))
    from sh_entry_checks import RGB_GROUPS
    for supervision in ('rgb', 'ir'):
        binding = {'name': 'synthetic', 'mode': 'conditional', 'seed': 0, 'thermal_weight': 0. if supervision == 'rgb' else .1,
                   'supervision': supervision, 'config_sha256': 'c', 'source_hashes': {}, 'entrypoint_sha256': 'e', 'entry_sources': {}}
        steps = {name: 30000 for name in RGB_GROUPS}
        if supervision == 'ir':
            steps['thermal_dc'] = 30000
        run = {'schema': 'sh_training.run.v1', 'complete': True, 'name': 'synthetic', 'iterations': 30000,
               'parameters_finite': True, 'seed': 0, 'sh_mode': 'conditional', 'sh_launch_binding': binding,
               'thermal_weight': binding['thermal_weight'], 'supervision': supervision, 'config_sha256': 'c', 'config_unchanged': True,
               'source_hashes_at_launch': {}, 'sources_changed_during_run': [], 'entrypoint_sha256': 'e', 'entry_sources': {},
               'train_views': 644, 'eval_views': 92, 'width': 320, 'height': 240, 'guidance_mode': 'none', 'moment_mode': 'native',
               'shape_mode': 'raw', 'capacity_mode': 'none', 'host_loop': 'Methods.Base.Trainer.BaseTrainer.run',
               'final_recovery': {'next_iteration': 30000, 'optimizer_validation': {'schema': 'sh_training.optimizer_state.v1',
                  'group_steps': steps, 'parameter_aliases_valid': True, 'parameters_and_moments_finite': True}}}
        test(supervision+'/complete', bool(receipts.validate_completion_fields(run, binding)))
        for key, value in (('iterations', 29999), ('iterations', 30000.), ('sh_mode', 'native'), ('complete', False),
                           ('parameters_finite', False), ('capacity_mode', 'rgb_error'), ('source_hashes_at_launch', {'changed': 'x'})):
            changed = copy.deepcopy(run); changed[key] = value
            rejects(supervision+'/'+key+str(value), lambda: receipts.validate_completion_fields(changed, binding))
        for value in (29999, 30000., True):
            changed = copy.deepcopy(run); changed['final_recovery']['optimizer_validation']['group_steps'][RGB_GROUPS[0]] = value
            rejects(supervision+'/integerstep/'+str(value), lambda: receipts.validate_completion_fields(changed, binding))
        for key in ('parameter_aliases_valid', 'parameters_and_moments_finite'):
            changed = copy.deepcopy(run); changed['final_recovery']['optimizer_validation'][key] = False
            rejects(supervision+'/'+key, lambda: receipts.validate_completion_fields(changed, binding))
        changed = copy.deepcopy(run); changed['final_recovery']['optimizer_validation']['group_steps'].pop(RGB_GROUPS[0])
        rejects(supervision+'/missinggroup', lambda: receipts.validate_completion_fields(changed, binding))
        changed = copy.deepcopy(run); changed['final_recovery']['optimizer_validation']['group_steps']['unexpected'] = 30000
        rejects(supervision+'/extragroup', lambda: receipts.validate_completion_fields(changed, binding))
    with tempfile.TemporaryDirectory(prefix='sh_receipt_synthetic_') as temporary:
        log = Path(temporary) / 'synthetic.log'
        log.write_bytes(b'synthetic fixture only\n')
        process = {'schema': 'actual_process.v1', 'actual_exit_code': 0, 'cwd': str(ROOT),
                   'command': [str(receipts.PYTHON), '-B', '-u', str(ROOT / 'deployment/run_sh.py'), 'train', 'synthetic'],
                   'pid': 1, 'started_utc': 'synthetic-start', 'finished_utc': 'synthetic-end',
                   'log': {key: value for stem in ('stdout', 'stderr') for key, value in
                           ((stem+'_path', str(log)), (stem+'_sha256', sha(log)))}}
        test('actualprocess/valid_synthetic_fields', bool(receipts.check_process(process, ROOT / 'deployment/run_sh.py')))
        for key, value in (('actual_exit_code', 1), ('actual_exit_code', False), ('cwd', ''), ('pid', None), ('schema', 'wrong')):
            changed = copy.deepcopy(process); changed[key] = value
            rejects('actualprocess/'+key+str(value), lambda: receipts.check_process(changed, ROOT / 'deployment/run_sh.py'))
        for index, value in ((0, 'wrongpython.exe'), (1, '-u'), (3, 'deployment/evaluate.py')):
            changed = copy.deepcopy(process); changed['command'][index] = value
            rejects('actualprocess/command/'+str(index), lambda: receipts.check_process(changed, ROOT / 'deployment/run_sh.py'))
        changed = copy.deepcopy(process); changed['log']['stdout_sha256'] = '0'*64
        rejects('actualprocess/log_sha', lambda: receipts.check_process(changed, ROOT / 'deployment/run_sh.py'))
    test('no torch import', 'torch' not in sys.modules)
    return {'schema': 'sh_training.tools_cpu.v1', 'specification': SELF_TEST_SPEC, 'complete': True, 'all_passed': True,
            'checks': checks, 'check_count': len(checks), 'torch_imported': False, 'gpu_used': False,
            'real_data_read': False, 'quality_values_read': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('seed0', 'seed1'))
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(args.self_test != (args.stage is not None), 'Choose exactly one of self-test/stage')
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Fresh report destination required')
    sources = {str(ROOT / path): sha(ROOT / path) for path in prepare.TOOLS if (ROOT / path).is_file()}
    result = self_test() if args.self_test else check_stage(args.stage)
    prepare.verify_hashes(sources)
    result.update(source_sha256_before=sources, source_sha256_after=sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    if not args.self_test:
        with out.with_suffix('.md').open('x', encoding='utf-8') as stream:
            stream.write(markdown(result))
    print(json.dumps({'out': str(out), 'sha256': sha(out), 'status': result.get('status'),
                      'check_count': result.get('check_count'), 'quality_evaluated': result.get('candidate_quality_gates_evaluated', False)}))


if __name__ == '__main__':
    main()
