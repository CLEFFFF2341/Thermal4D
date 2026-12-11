"""Protocol12 full artifact validation before fixed nineteen scalar gates.

Lineage/process functions adapt the established protocol10 implementation.
Shared PNG/LFS helpers retain their prior numerical artifact tolerances; none
of those tolerances is applied to the exact quality gates. No Torch or GPU.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import yaml
import prepare_capacity_training as prepare
import check_moment_training_results as shared
import check_phase05_controls as prior
import compare_results as compare
import capacity_run_lineage as lineage
import capacity_run_receipts as receipts
ROOT = prepare.ROOT
FRAMES = tuple(f'{i:05d}.png' for i in range(92))
CAPACITY_FILES = ('run.json','launch.json','capacity_training_audit.json','training_run.json','train_receipt.json',
 'render_receipt.json','render_process_receipt.json','evaluation_receipt.json','metrics.json','metrics_per_view.json',
 'git_lfs_checkpoint.json','train.log.gz','render.log.gz','evaluate.log.gz')
require, sha = prepare.require, prepare.sha

def read(path, hashes):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(str(path) not in hashes or hashes[str(path)] == digest, f'Input changed since binding: {path}')
    hashes[str(path)] = digest
    return json.loads(raw)

def bind(path, hashes):
    path = Path(path).resolve()
    digest = sha(path)
    prepare.merge_hashes(hashes, {str(path): digest})
    return digest

def discover(names, hashes):
    runs, missing = {}, []
    for name in names:
        report = ROOT / 'reports' / name
        files = CAPACITY_FILES if name.startswith('val_capacity_') else ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
        for path in [ROOT / 'configs' / (name + '.yaml'), *[report / item for item in files]]:
            if not path.is_file():
                missing.append(str(path))
        if not (report / 'run.json').is_file():
            continue
        run = read(report / 'run.json', hashes)
        require(run['name'] == name and run['seed'] == int(name[-1]) and run['iterations'] <= 30000 and
                run['train_views'] == 644 and run['eval_views'] == 92, 'Run name/seed/budget/split differs: ' + name)
        if run['iterations'] != 30000 or run.get('rendered_views') != 92 or run.get('parameters_finite') is not True:
            missing.append(name + ': terminal30k/92/finite pending')
        if not Path(run['checkpoint']['path']).is_file():
            missing.append(run['checkpoint']['path'])
        evaluation = Path(run.get('evaluation_path', Path(run['model_path']) / 'evaluation'))
        for kind in ('renders', 'gt', 'thermal'):
            if tuple(sorted(path.name for path in (evaluation / kind).glob('*.png'))) != FRAMES:
                missing.append(name + '/' + kind + ': exact92 PNG set incomplete')
        runs[name] = run
    return runs, missing

def verify_lineage(name, run, launch, hashes):
    report = ROOT / 'reports' / name
    reference = launch['immutable_record']
    current = lineage.read_record(reference, report)
    require(current == {key: value for key, value in launch.items() if key != 'immutable_record'}, 'Published launch differs from immutable segment')
    expected = {key: launch[key] for key in ('capacity_mode', 'config_sha256', 'source_hashes', 'entrypoint_sha256', 'capacity_launch_binding')}
    verified = lineage.verify_lineage(reference, report, expected)
    require(verified == run['capacity_initialization'] and verified['root_from_dataset'] is True, 'Capacity dataset-root initialization differs')
    require(current['capacity_lineage']['start_iteration'] == run['resume_iteration'] and launch['resume'] == run['resumed_from'],
            'Current technical recovery segment differs')
    for segment in verified['segments']:
        require(0 <= segment['start_iteration'] <= 30000, 'Recovery exceeds fixed budget')
        payload = read(segment['reference']['path'], hashes)
        require(sha(segment['reference']['path']) == segment['reference']['sha256'], 'Immutable segment hash differs')
        checkpoint = payload['capacity_lineage']['resume_checkpoint']
        if checkpoint:
            require(bind(checkpoint['path'], hashes) == checkpoint['sha256'], 'Recovery checkpoint hash differs')
    return verified

def verify_process_and_render(name, run, metadata, seed0_hash, hashes):
    arm, _ = prepare.identity(name)
    settings = {'mode': arm}
    report = ROOT / 'reports' / name
    binding = prepare.launch_binding(name, metadata, seed0_hash)
    successful = {}
    for stage in ('train', 'render'):
        receipt = receipts.verify_success(report, name, stage)
        successful[stage] = receipt
        require(receipt['capacity_launch_binding'] == binding, 'Process receipt launch binding differs')
        command = receipt['command']
        expected = ['-B', '-u', 'deployment/run_capacity.py', stage, name]
        require(len(command) >= len(expected) + 1 and command[1:len(expected)+1] == expected, 'Unexpected actual process command')
        tail = command[len(expected)+1:]
        if stage == 'render' or run['resumed_from'] is None:
            require(tail == [], 'Unexpected render/fresh-train command suffix')
        else:
            require(tail == ['--resume', run['resumed_from']], 'Actual resume command differs')
    for filename in ('training_run.json', 'train_receipt.json', 'render_process_receipt.json', 'train.log.gz', 'render.log.gz'):
        bind(report / filename, hashes)
    render = read(report / 'render_receipt.json', hashes)
    require(render['schema'] == 'capacity_training.render.v1' and render['complete'] is True and render['name'] == name and
            render['mode'] == settings['mode'] and render['views'] == 92, 'Capacity render receipt incomplete')
    require(Path(run['render_receipt']['path']).resolve() == (report / 'render_receipt.json').resolve() and
            run['render_receipt']['sha256'] == sha(report / 'render_receipt.json'), 'Published render receipt differs')
    require(render['checkpoint'] == run['checkpoint'] and render['config_sha256'] == run['config_sha256'] and
            render['source_sha256'] == metadata['source_hashes'] and render['capacity_launch_binding'] == binding and
            render['manifest_sha256'] == binding['manifest_sha256'], 'Render model/source/data identity differs')
    require(render['entrypoint_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/run_capacity.py')] and
            render['evaluator_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/evaluate.py')], 'Render code identity differs')
    evaluation = read(report / 'evaluation_receipt.json', hashes)
    require(evaluation['schema'] == 'capacity_training.evaluation.v1' and evaluation['name'] == name and
            evaluation['mode'] == settings['mode'] and type(evaluation['exit_code']) is int and evaluation['exit_code'] == 0 and
            evaluation['capacity_launch_binding'] == binding, 'Actual successful evaluation process evidence missing')
    require(evaluation['evaluator_sha256'] == render['evaluator_sha256'] and
            evaluation['render_receipt_sha256'] == sha(report / 'render_receipt.json'), 'Evaluation source/input identity differs')
    for key, filename in (('metrics_sha256', 'metrics.json'), ('per_view_sha256', 'metrics_per_view.json'),
                          ('evaluate_log_sha256', 'evaluate.log.gz')):
        require(bind(report / filename, hashes) == evaluation[key], 'Evaluation output/log changed')
    directory = Path(run['evaluation_path'])
    expected = ['-B', '-u', 'deployment/evaluate.py', '--renders', str(directory / 'renders'), '--gt', str(directory / 'gt'),
                '--thermal', str(directory / 'thermal'), '--out', str(report / 'metrics.json'), '--device', 'cuda']
    require(evaluation['command'][1:] == expected, 'Unexpected successful evaluator command')
    return render, {'train': successful['train'], 'render_process': successful['render'], 'evaluation': evaluation,
        'lpips_cpu_recomputed': False, 'scope': 'Actual exit0/log/checkpoint-specific render/evaluator/output chain; earlier technical failures remain separate'}


def validate_audit(name, audit, metadata, plan, sequence, engineering_audit):
    arm, seed = prepare.identity(name)
    require(audit['schema'] == 'capacity_training.audit.v1' and audit['complete'] is True and
            audit['mode'] == arm and audit['seed'] == seed and not audit['failures'], 'Incomplete capacity audit')
    require(audit['completed_steps'] == 30000 and audit['rgb_observations'] == 120000 and
            audit['correct_ir_observations'] == 30000 and audit['auxiliary_calls'] == 14900 and
            audit['gaussian_steps'] == 41782659400 and
            math.isclose(audit['thermal_loss_coefficient_sum'], 3000., rel_tol=0, abs_tol=1e-8), 'Training exposure/budget differs')
    sequence_path = ROOT / f'reports/capacity_sampling_cpu_attempt1/seed{seed}.json'
    expected_paths = (prepare.PROTOCOL, ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json',
        sequence_path, ROOT / 'reports/phase05_wrongtime_mapping.json', ROOT / 'data/validation/alignment.json')
    require(audit['source_bindings'] == {str(path): metadata['inputs_sha256'][str(path)] for path in expected_paths},
            'Audit plan/data binding differs')
    require(audit['view_sequence_sha256'] == metadata['inputs_sha256'][str(sequence_path)] and len(sequence) == 120000,
            'Frozen complete view sequence differs')
    require(audit['support_assignment'] == engineering_audit['support_assignment'] and
            audit['support_sha256'] == engineering_audit['support_sha256'] and
            set(audit['support_sha256']) == {str(i) for i in range(644)}, 'Support source/map identity differs')
    require(all(re.fullmatch('[0-9a-f]{64}', digest) for digest in audit['support_sha256'].values()), 'Invalid support digest')
    expected_iterations = list(range(600, 14901, 100))
    require(plan['initial_count'] == 14316 and plan['steps'] == 30000 and plan['batch_size'] == 4 and
            [row['iteration'] for row in plan['targets']] == expected_iterations, 'Fixed population plan differs')
    targets = {row['iteration']: row['count'] for row in plan['targets']}
    events = audit['density_events']
    require([row['iteration'] for row in events] == expected_iterations, 'Missing/repeated/reordered density event')
    previous_n, previous_iteration = 14316, 0
    for event in events:
        iteration, target = event['iteration'], targets[event['iteration']]
        require(event['complete'] is True and event['N_before'] == previous_n and
                event['target_N'] == event['N_after'] == event['predicted_final_count'] == target and
                event['window_start'] == previous_iteration and event['window_samples'] == iteration - previous_iteration,
                'Density population/observation window differs')
        keys = ('survivor_count', 'clone_count', 'split_parent_count', 'extra_prune_count',
                'selected_zero_attribution', 'original_threshold_candidates')
        require(all(type(event[key]) is int and 0 <= event[key] <= previous_n for key in keys), 'Invalid density counts')
        survivors, clones, splits, extra = [event[key] for key in keys[:4]]
        require(survivors + clones + splits - extra == target and clones + splits <= survivors and
                extra <= survivors and not (extra and clones + splits) and
                (clones + splits == max(0, target - survivors)) and extra == max(0, survivors - target) and
                event['selected_zero_attribution'] <= clones + splits, 'Controlled native count contract differs')
        native = event['native']
        require(native['clone_count'] == clones and native['split_parent_count'] == splits and
                native['split_child_count'] == 2 * splits and native['N_after_append'] == previous_n + clones + 2 * splits,
                'Actual native append differs from selection')
        require(native['small_readout'] == {'readout': 'raw_float32_log'} and
                (native.get('oversize_readout') == {'readout': 'raw_float32_log'} if iteration > 3000
                 else 'oversize_readout' not in native), 'Native raw size rule changed')
        prune = native['prune_counts']
        require(prune['split_parent'] == splits and prune['union'] == previous_n - survivors + splits + extra and
                native['N_after_append'] - prune['union'] == target, 'Native prune union or child survival differs')
        require(all(type(value) is int and 0 <= value <= native['N_after_append'] for value in prune.values()),
                'Invalid native prune counts')
        for key in ('selected_mask_sha256', 'extra_prune_mask_sha256', 'score_sha256', 'raw_screen_sha256'):
            require(re.fullmatch('[0-9a-f]{64}', event[key]) is not None, 'Missing density tensor identity')
        if arm == 'screen':
            require(event['score_sha256'] == event['raw_screen_sha256'], 'Screen arm did not rank by native score')
        require(math.isfinite(event['seconds']) and event['seconds'] >= 0, 'Invalid density timing')
        previous_n, previous_iteration = target, iteration
    count, integral = 14316, 0
    counts = []
    for iteration in range(30000):
        count = targets.get(iteration, count)
        counts.append(count); integral += count
    require(integral == audit['gaussian_steps'] and audit['window_start'] == 14900 and audit['window_samples'] == 0,
            'Final population integral/attribution window differs')
    def expected_step(iteration):
        rows = sequence[4 * iteration:4 * iteration + 4]
        return {'iteration': iteration, 'rgb': rows, 'correct_ir': rows[0], 'N': counts[iteration], 'auxiliary': iteration < 14900}
    require(audit['first_eight_steps'] == [expected_step(i) for i in range(8)] and audit['last_step'] == expected_step(29999),
            'Recorded first/last views or correct optimizer IR differ')
    require(audit['N_before_final_cleanup'] == counts[-1] and
            type(audit['N_after_final_cleanup']) is int and 0 < audit['N_after_final_cleanup'] <= counts[-1],
            'Final cleanup population differs')
    return {'all144_density_events_verified': True, 'gaussian_steps': integral, 'rgb_observations': 120000,
        'correct_ir_observations': 30000, 'auxiliary_calls': 14900, 'support_matches_engineering': True,
        'scope': 'Frozen executed source plus per-step assertions and serialized audit; no independent full training replay'}


def verify_capacity_run(name, run, config, metadata, seed0_hash, hashes):
    arm, seed = prepare.identity(name)
    report = ROOT / 'reports' / name
    launch = read(report / 'launch.json', hashes)
    binding = prepare.launch_binding(name, metadata, seed0_hash)
    require(run['capacity_mode'] == launch['capacity_mode'] == arm and run['seed'] == seed == config['GLOBAL']['RANDOM_SEED'] and
            run['moment_mode'] == 'native' and run['shape_mode'] == 'raw', 'Mode/seed/intervention differs')
    require(run['capacity_launch_binding'] == launch['capacity_launch_binding'] == binding and
            run['config_sha256'] == launch['config_sha256'] == metadata['runs'][name]['config_sha256'] ==
            sha(ROOT / f'configs/{name}.yaml'), 'Run/launch/config binding differs')
    require(run['thermal_weight'] == .1 and run['guidance_mode'] == 'none' and 0 < run['gaussians'] <= 1500000 and
            run['config_unchanged'] is True and run['sources_changed_during_run'] == [] and
            run['source_hashes_at_launch'] == launch['source_hashes'] == metadata['source_hashes'], 'Training source/loss differs')
    require(run['git_commit'] == launch['git_commit'] and run['entrypoint_sha256'] == launch['entrypoint_sha256'] ==
            metadata['inputs_sha256'][str(ROOT / 'deployment/run_capacity.py')], 'Entry identity differs')
    initialization = verify_lineage(name, run, launch, hashes)
    audit_path = report / 'capacity_training_audit.json'
    require(Path(run['capacity_training_audit']['path']).resolve() == audit_path.resolve() and
            run['capacity_training_audit']['sha256'] == bind(audit_path, hashes) and
            bind(Path(run['model_path']) / audit_path.name, hashes) == sha(audit_path), 'Training audit copy differs')
    audit = read(audit_path, hashes)
    plan = read(ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json', hashes)
    sequence = read(ROOT / f'reports/capacity_sampling_cpu_attempt1/seed{seed}.json', hashes)
    gate = read(prepare.GATE, hashes)
    engineering = next(row['audit'] for row in gate['modes'] if row['arm'] == arm)
    checked = validate_audit(name, audit, metadata, plan, sequence, engineering)
    require(run['gaussians'] == audit['N_after_final_cleanup'], 'Published export count differs')
    return {'initialization': initialization, 'capacity_audit': checked}


def scalar_record(seed, summary):
    return {'seed': seed, 'E': summary['regions'][compare.REGION]['gradient_MAE'],
            'P': summary['full']['PSNR'], 'V': summary['full']['LPIPS_VGG'],
            'SSIM': summary['full']['SSIM'], 'Alex': summary['full']['LPIPS_ALEX']}


def check_stage(stage):
    seed = int(stage[-1])
    base = {'schema': 'capacity_training.decision.v1', 'stage': stage, 'checker_sha256': sha(__file__),
        'official_test_used': False, 'DTG_win_claimed': False, 'overall_method_success_claimed': False,
        'algorithm_auto_launch': False, 'gpu_used': False, 'performance_metrics_read': False,
        'candidate_quality_gates_evaluated': False, 'all_nineteen_passed': False,
        'quality_arithmetic': 'Seven strict E comparisons; six PSNR deltas >= -.1; six VGG deltas <=0; no epsilon/rounding',
        'ci_scope': 'Same-seed paired four-frame blocks, 2000 resamples, seed20261114; no CI quality gate or seed pooling'}
    hashes = {str(Path(__file__).resolve()): base['checker_sha256']}
    try:
        absent = [str(path) for path in (prepare.METADATA, prepare.GATE, prepare.GATE_PROCESS) if not path.is_file()]
        if absent:
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': absent}
        metadata = prepare.verify_metadata()
        base['metadata_sha256'] = bind(prepare.METADATA, hashes)
        prepare.merge_hashes(hashes, metadata['inputs_sha256'])
        prepare.merge_hashes(hashes, metadata['dataset_image_sha256'])
        seed0_hash = None
        if seed:
            prerequisite = check_stage('seed0')
            if prerequisite['status'] != 'eligible':
                return {**base, 'status': prerequisite['status'], 'rejection_scope': 'seed0_prerequisite', 'seed0_result': prerequisite}
            recorded = read(prepare.SEED0_DECISION, hashes)
            prepare.validate_seed0_decision(recorded)
            for key in ('scalar_decision', 'input_sha256', 'metadata_sha256', 'checker_sha256', 'unrounded_metrics'):
                require(recorded[key] == prerequisite[key], 'Saved seed0 decision differs from current full verification')
            prepare.committed([prepare.SEED0_DECISION]); seed0_hash = sha(prepare.SEED0_DECISION)
            prepare.merge_hashes(hashes, prerequisite['input_sha256'])
        required = prepare.quality.names(seed)
        descriptive = ['val_shape_raw_ir_s0', 'val_shape_raw_rgb_s0'] if seed == 0 else []
        names = required + descriptive
        base.update(required_runs=required, additional_descriptive_runs=descriptive)
        runs, missing = discover(names, hashes)
        if missing:
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': missing, 'input_sha256': hashes}
        configs = {name: yaml.safe_load((ROOT / f'configs/{name}.yaml').read_text(encoding='utf-8')) for name in names}
        for name in names:
            bind(ROOT / f'configs/{name}.yaml', hashes)
        template = configs[f'val_ir_s{seed}']
        records, artifacts, audits = {}, {}, {}
        for name in names:
            run = runs[name]
            artifacts[name] = shared.verify_checkpoint_lfs(name, run, hashes)
            render = None
            if name.startswith('val_capacity_'):
                arm, _ = prepare.identity(name)
                require(configs[name] == prepare.configs.config(seed, arm, template), 'Capacity configuration differs')
                audits[name] = verify_capacity_run(name, run, configs[name], metadata, seed0_hash, hashes)
                render, artifacts[name]['process_and_evaluation'] = verify_process_and_render(name, run, metadata, seed0_hash, hashes)
            elif name.startswith(('val_ir_', 'val_uniform_')):
                prior.validate_config(name, configs[name], template)
                artifacts[name]['legacy_provenance'] = prior.validate_run_metadata(name, run, configs[name], hashes)
            else:
                expected_weight = .1 if name == 'val_shape_raw_ir_s0' else 0.
                require(configs[name]['GLOBAL']['RANDOM_SEED'] == seed and configs[name]['TRAINING']['MODEL_NAME'] == name and
                        configs[name]['TRAINING']['THERMAL_WEIGHT'] == run['thermal_weight'] == expected_weight and
                        run['config_sha256'] == sha(ROOT / f'configs/{name}.yaml'), 'Descriptive historical reference differs')
                artifacts[name]['scope'] = 'Frozen historical reference; not a new source/sampling/population-matched capacity arm'
            report = ROOT / 'reports' / name
            summary, per_view = read(report / 'metrics.json', hashes), read(report / 'metrics_per_view.json', hashes)
            base['performance_metrics_read'] = True
            require(summary['frames'] == 92 and tuple(sorted(per_view)) == FRAMES and summary['protocol']['lpips_skipped'] is False,
                    'Incomplete evaluation or skipped LPIPS')
            compare.validate_run(name, summary, per_view)
            artifacts[name]['actual_png_validation'] = shared.verify_png_metrics(name, run, summary, per_view, metadata, hashes, render)
            records[name] = {'metrics': summary, 'per_view': per_view, 'per_view_path': str(report / 'metrics_per_view.json')}
        scalars = {name: scalar_record(seed, records[name]['metrics']) for name in required}
        decision = prepare.quality.decide(scalars, seed)
        comparisons = {reference: compare.make_comparison({name: (row['metrics'], row['per_view']) for name, row in records.items()},
                        reference, block_size=4, repetitions=2000, seed=20261114)
                       for reference in names if reference != f'val_capacity_ir_s{seed}'}
        prepare.verify_hashes(hashes)
        require('torch' not in sys.modules, 'CPU artifact checker imported Torch')
        return {**base, 'status': 'eligible' if decision['accepted'] else 'rejected',
            'rejection_scope': None if decision['accepted'] else 'registered_nineteen_quality_gates',
            'candidate_quality_gates_evaluated': True, 'all_nineteen_passed': decision['accepted'],
            'scalar_decision': decision, 'unrounded_metrics': scalars, 'all_inputs_unchanged_after_check': True,
            'input_sha256': hashes, 'provenance_by_run': artifacts, 'capacity_audits': audits,
            'metrics_by_run': {name: {'summary': row['metrics'], 'per_view_path': row['per_view_path']} for name, row in records.items()},
            'comparisons': comparisons, 'torch_imported': False,
            'next_stage_if_eligible': 'All six unchanged arms at seed1' if seed == 0 else 'Preregister a new official736/736 comparison'}
    except (ValueError, KeyError, TypeError, OSError, AssertionError, subprocess.CalledProcessError) as error:
        return {**base, 'status': 'rejected', 'rejection_scope': 'metadata_or_artifact_eligibility',
                'validation_error': {'type': type(error).__name__, 'message': str(error)}, 'input_sha256': hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('seed0', 'seed1'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    require(args.out.resolve().is_relative_to(ROOT / 'reports') and not args.out.exists(), 'Refusing output/overwrite')
    result = check_stage(args.stage)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({'stage': args.stage, 'status': result['status'], 'quality_evaluated': result['candidate_quality_gates_evaluated']}))
    return 1 if result.get('rejection_scope') == 'metadata_or_artifact_eligibility' else 0


if __name__ == '__main__':
    raise SystemExit(main())
