"""CPU-only phase05B preflight and complete two-seed wrong-time eligibility.

Reuse frozen phase05 checks; never train, read partial metrics or claim DTG success.
--preflight records the frozen inputs before any wrong-time launch. Normal mode
requires that report and checks the same input hashes after both completed runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import check_phase05_controls as prior
import prepare_ir_wrongtime as mapping
from compare_results import make_comparison, REGION

ROOT = prior.ROOT
NAMES = ('val_irwrongtime_s0', 'val_irwrongtime_s1')
require, sha256 = prior.require, prior.sha256


def read_json(path, hashes):
    key = str(path.resolve())
    previous = hashes.get(key)
    value = prior.read_json(path, hashes)
    require(previous is None or hashes[key] == previous, f'Input changed since its earlier verification: {path}')
    return value


def prerequisite_stop(result):
    require(result.get('stage') == 'repeat', 'Prerequisite is not the repeat stage')
    if result['status'] == 'pending':
        return {'status': 'pending', 'reason': 'Complete repeat-stage prerequisites are still pending',
                'eligible_for_next_preregistered_stage': False, 'wrongtime_quality_gates_evaluated': False}
    if result.get('eligible_for_next_preregistered_stage') is not True or result['status'] != 'eligible':
        return {'status': 'rejected', 'rejection_scope': result.get('rejection_scope', 'prior_quality_gates'),
                'reason': 'Repeat-stage prerequisites did not establish eligibility',
                'eligible_for_next_preregistered_stage': False, 'wrongtime_quality_gates_evaluated': False}
    require(set(result['per_seed']) == {'0', '1'} and all(
        value['original_four_gates_passed'] is True and value['repeat_first_gates_passed'] is True
        for value in result['per_seed'].values()), 'Prior-stage per-seed gates disagree with eligibility')
    return None


def quality_decision(prerequisite, records):
    stopped = prerequisite_stop(prerequisite)
    if stopped:
        return stopped
    expected = {f'val_{role}_s{seed}': seed for seed in (0, 1) for role in ('irbatch', 'irwrongtime')}
    for name, value in records.items():
        require(name in expected and value['seed'] == expected[name], f'{name}: incorrect seed identity')
    missing = sorted(set(expected) - records.keys())
    if missing:
        return {'status': 'pending', 'missing_runs': missing, 'per_seed': {},
                'eligible_for_next_preregistered_stage': False, 'wrongtime_quality_gates_evaluated': False}
    decisions = {}
    for seed in (0, 1):
        paired, wrong = (prior.scalar_metrics(records[f'val_{role}_s{seed}']['metrics']) for role in ('irbatch', 'irwrongtime'))
        gates = {'paired_primary_strictly_lower_than_wrongtime': paired['primary'] < wrong['primary'],
                 'paired_psnr_at_least_wrongtime_minus_0_1_db': paired['PSNR'] >= wrong['PSNR'] - .1,
                 'paired_vgg_not_higher_than_wrongtime': paired['LPIPS_VGG'] <= wrong['LPIPS_VGG']}
        decisions[str(seed)] = {'gates': gates, 'all_three_passed': all(gates.values()),
            'unrounded_metrics': {'paired': paired, 'wrongtime': wrong},
            'paired_minus_wrongtime_psnr': paired['PSNR'] - wrong['PSNR'],
            'paired_minus_wrongtime_vgg': paired['LPIPS_VGG'] - wrong['LPIPS_VGG']}
    eligible = all(value['all_three_passed'] for value in decisions.values())
    return {'status': 'eligible' if eligible else 'rejected', 'per_seed': decisions,
            'eligible_for_next_preregistered_stage': eligible, 'wrongtime_quality_gates_evaluated': True,
            'rejection_scope': None if eligible else 'wrongtime_quality_gates',
            'next_stage_if_eligible': 'Consider a separately frozen full736 benchmark protocol; no automatic official-test launch'}


def verify_mapping(hashes):
    audit = read_json(mapping.AUDIT, hashes)
    original = read_json(mapping.SOURCE / 'alignment.json', hashes)
    derived = read_json(mapping.DESTINATION / 'alignment.json', hashes)
    expected, expected_rows = mapping.permute_manifest(original)
    require(derived == expected, 'Derived manifest is not the frozen train-IR-only permutation')
    require(audit['status'] == 'prepared_not_activated' and audit['train_count'] == 644 and audit['validation_count'] == 92,
            'Unexpected frozen mapping audit')
    require(Path(audit['source']).resolve() == mapping.SOURCE and Path(audit['destination']).resolve() == mapping.DESTINATION,
            'Mapping audit names other dataset roots')
    for key, path in (('source_manifest_sha256', mapping.SOURCE / 'alignment.json'),
                      ('output_manifest_sha256', mapping.DESTINATION / 'alignment.json'),
                      ('source_ply_sha256', mapping.SOURCE / 'points3d.ply'),
                      ('output_ply_sha256', mapping.DESTINATION / 'points3d.ply')):
        actual = sha256(path)
        require(actual == audit[key], f'Frozen {key} changed')
        hashes[str(path.resolve())] = actual
    require(audit['source_ply_sha256'] == audit['output_ply_sha256'], 'PLY initialization differs')
    require(mapping.canonical_digest(original['test']) == audit['validation_metadata_sha256'] == audit['output_validation_metadata_sha256'],
            'Validation metadata differs')
    for name, expected_hash in audit['source_hashes'].items():
        path = ROOT / name
        require(sha256(path) == expected_hash, f'Prepared protocol/loader source changed: {name}')
        hashes[str(path)] = expected_hash
    for source, target in mapping.CONFIG_PAIRS:
        path, src = ROOT / 'configs' / f'{target}.yaml', ROOT / 'configs' / f'{source}.yaml'
        item = audit['config_hashes'][target]
        require(item['source'] == source and path.read_bytes() == mapping.configuration_bytes(source, target),
                f'{target}: config differs beyond registered name/path')
        require(sha256(src) == item['source_sha256'] and sha256(path) == item['output_sha256'], f'{target}: config hash changed')
        hashes[str(path)], hashes[str(src)] = item['output_sha256'], item['source_sha256']
    files = audit['train_ir_files']
    require(len(files) == len(audit['rows']) == 644 and [item['train_row'] for item in files] == list(range(644)), 'Incomplete IR file table')
    target_paths = {Path(row['thermal']).resolve() for row in original['test']}
    paths = [Path(row['thermal']).resolve() for row in original['train']]
    require(len(set(paths)) == 644 and not set(paths).intersection(target_paths), 'Training IR overlaps holdout or duplicates')
    for index, (path, item) in enumerate(zip(paths, files)):
        require(Path(item['path']).resolve() == path and path.stat().st_size == item['bytes'], 'IR file identity/size changed')
        actual = mapping.hash_file(path, png_shape=(320, 240))
        require(actual == item['sha256'], f'Training IR pixels may have changed: row {index}')
        hashes[str(path)] = actual
    for row, saved in zip(expected_rows, audit['rows']):
        row['original_ir_sha256'] = files[row['source_row']]['sha256']
        row['assigned_ir_sha256'] = files[row['target_train_row']]['sha256']
        require(row == saved, 'Saved semantic target mapping differs from regenerated permutation')
    paired_run = read_json(ROOT / 'reports/val_irbatch_s0/run.json', hashes)
    sources = paired_run['source_hashes_at_launch']
    require(bool(sources) and all(sha256(ROOT / path) == value for path, value in sources.items()), 'Training sources differ from paired baseline')
    hashes.update({str(ROOT / path): value for path, value in sources.items()})
    binding = {'mapping_audit_sha256': hashes[str(mapping.AUDIT.resolve())],
        'source_manifest_sha256': audit['source_manifest_sha256'], 'derived_manifest_sha256': audit['output_manifest_sha256'],
        'source_ply_sha256': audit['source_ply_sha256'], 'derived_ply_sha256': audit['output_ply_sha256'],
        'config_hashes': audit['config_hashes'], 'prepared_source_hashes': audit['source_hashes'],
        'train_ir_file_table_sha256': mapping.canonical_digest(files), 'train_ir_files_verified': 644,
        'training_source_map_sha256': mapping.canonical_digest(sources),
        'old_checker_sha256': sha256(Path(prior.__file__)), 'compare_helper_sha256': sha256(ROOT / 'deployment/compare_results.py')}
    return audit, derived, sources, binding


def discover_wrongtime(hashes):
    runs, missing = {}, []
    for seed, name in enumerate(NAMES):
        report = ROOT / 'reports' / name
        missing.extend(str(report / file) for file in ('run.json', 'launch.json', 'metrics.json', 'metrics_per_view.json', 'thermal_batch_audit.json')
                       if not (report / file).is_file())
        if not (report / 'run.json').is_file():
            continue
        run = read_json(report / 'run.json', hashes)
        require(run['name'] == name and run['seed'] == seed, f'{name}: wrong run identity/seed')
        require(run['train_views'] == 644 and run['eval_views'] == 92 and run['iterations'] <= 30000, f'{name}: wrong budget/split')
        if run['iterations'] != 30000 or run.get('rendered_views') != 92 or run.get('parameters_finite') is not True:
            missing.append(f'{name}: complete30k/92/finite terminal metadata pending')
        if not Path(run['checkpoint']['path']).is_file():
            missing.append(run['checkpoint']['path'])
        runs[name] = run
    return runs, missing


def verify_wrongtime_run(name, run, seed, source_map, mapping_audit, derived, hashes):
    report = ROOT / 'reports' / name
    launch = read_json(report / 'launch.json', hashes)
    require(run['config_sha256'] == launch['config_sha256'] == sha256(ROOT / 'configs' / f'{name}.yaml'), f'{name}: config binding differs')
    require(run['config_unchanged'] is True and run['sources_changed_during_run'] == [], f'{name}: runtime source/config changed')
    require(run['source_hashes_at_launch'] == launch['source_hashes'] == source_map and run['git_commit'] == launch['git_commit'],
            f'{name}: training sources or launch identity differ')
    require(run['resumed_from'] is None and run['resume_iteration'] == 0 and launch['resume'] is None,
            f'{name}: recorded recovery requires a separate complete-chain provenance audit not implemented by this checker')
    require(run['thermal_weight'] == .1 and run['guidance_mode'] == 'none' and 0 < run['gaussians'] <= 1500000,
            f'{name}: training mode or Gaussian cap differs')
    model, checkpoint = Path(run['model_path']).resolve(), Path(run['checkpoint']['path']).resolve()
    require(model.is_relative_to(ROOT / 'output') and checkpoint == model / 'checkpoints/final.pt', f'{name}: not final checkpoint')
    require(checkpoint.stat().st_size == run['checkpoint']['bytes'] and sha256(checkpoint) == run['checkpoint']['sha256'], f'{name}: checkpoint integrity failure')
    hashes[str(checkpoint)] = run['checkpoint']['sha256']
    audit = read_json(report / 'thermal_batch_audit.json', hashes)
    prior.validate_audit(f'val_irbatch_s{seed}', audit)  # Validate scheduling, not correct semantic pairing.
    joined = []
    for step in audit['first_eight_steps']:
        slots = []
        for source in step['rgb_frame_indices']:
            row = mapping_audit['rows'][source]
            require(derived['train'][source]['thermal'] == row['assigned_thermal'], f'{name}: row-to-target semantic mismatch')
            slots.append({'source_row': source, 'target_train_row': row['target_train_row'],
                          'assigned_thermal': row['assigned_thermal'], 'assigned_ir_sha256': row['assigned_ir_sha256']})
        joined.append({'iteration': step['iteration'], 'slots': slots})
    return {'mode': audit['mode'], 'steps': audit['steps'], 'rgb_view_observations': audit['rgb_view_observations'],
        'ir_view_observations': audit['ir_view_observations'], 'thermal_loss_coefficient_sum': audit['thermal_loss_coefficient_sum'],
        'max_step_coefficient_error': audit['max_step_coefficient_error'], 'first_eight_steps_semantic_targets': joined,
        'source_row_ids_are_not_correct_semantic_ir_pairing': True,
        'scope': 'Loader deterministically resolves manifest targets; first8 row schedules joined to full644 frozen mapping, not a new per-step pixel-read trace'}


def prerequisite_summary(result):
    return {'stage': result['stage'], 'status': result['status'],
        'eligible_for_next_preregistered_stage': result['eligible_for_next_preregistered_stage'],
        'per_seed_gate_flags': {key: {field: item[field] for field in ('original_four_gates_passed', 'repeat_first_gates_passed')}
                               for key, item in result.get('per_seed', {}).items()},
        'input_hash_map_sha256': mapping.canonical_digest(result.get('input_sha256', {})),
        'validation_error': result.get('validation_error'),
        'missing_or_incomplete_artifacts': result.get('missing_or_incomplete_artifacts', [])}


def check(preflight, binding_path):
    result = {'stage': 'wrongtime', 'mode': 'preflight' if preflight else 'complete_evaluation',
        'official_test_used': False, 'official_test_eligibility': False, 'DTG_win_claimed': False,
        'overall_method_success_claimed': False, 'algorithm_auto_launch': False, 'gpu_used': False,
        'causal_limit': 'Wrongtime disrupts pose/content/time correspondence jointly; damaged-label degradation is not proof of a root cause or sufficient evidence of positive IR contribution.',
        'recovery_support_scope': 'Complete same-run recovery is not pretrained initialization; recorded recovery requires a complete-chain provenance audit not implemented here.',
        'ci_scope': 'Separate same-seed paired temporal4-frame block intervals; no pooled seed interval and no CI quality gate'}
    hashes = {str(Path(__file__).resolve()): sha256(Path(__file__))}
    try:
        prerequisite = prior.check_stage('repeat')
        result['prerequisite'] = prerequisite_summary(prerequisite)
        stopped = prerequisite_stop(prerequisite)
        if stopped:
            return {**result, **stopped}
        # Includes complete eventual evaluation artifacts; evaluator retries alone are not a failure condition.
        hashes.update(prerequisite['input_sha256'])
        if not preflight:
            runs, missing = discover_wrongtime(hashes)
            if not binding_path.is_file():
                missing.append(str(binding_path))
            if missing:
                return {**result, 'status': 'pending', 'missing_or_incomplete_artifacts': missing,
                    'eligible_for_next_preregistered_stage': False, 'wrongtime_quality_gates_evaluated': False}
        audit, derived, sources, binding = verify_mapping(hashes)
        if preflight:
            launch_names = (*NAMES, 'smoke_irwrongtime_s0')
            require(not any((ROOT / 'reports' / name / file).exists() for name in launch_names for file in ('launch.json', 'run.json')),
                    'Before-run preflight cannot be created after a wrong-time smoke/full launch; separate provenance audit required')
            require(all(sha256(path) == value for path, value in hashes.items()), 'An input changed during preflight')
            return {**result, 'status': 'preflight_ready', 'preflight_ready': True,
                'preflight_not_quality_success': True,
                'eligible_for_next_preregistered_stage': False, 'wrongtime_quality_gates_evaluated': False,
                'before_wrongtime_launches': True, 'launch_records_absent_for': list(launch_names),
                'binding': binding, 'all_inputs_unchanged_after_check': True,
                'note': 'Records preparation/launch inputs only; root controls conditional smoke/training and this tool launches nothing'}
        before = read_json(binding_path, hashes)
        require(before['mode'] == 'preflight' and before['stage'] == 'wrongtime' and before['status'] == 'preflight_ready'
                and before['before_wrongtime_launches'] is True and before['all_inputs_unchanged_after_check'] is True,
                'Expected a successful before-launch input binding report')
        require(before['prerequisite']['stage'] == 'repeat' and before['prerequisite']['eligible_for_next_preregistered_stage'] is True,
                'Before-launch report did not establish repeat prerequisites')
        require(before['binding'] == binding, 'Frozen source/data/config bindings differ before and after the runs')
        require(before['checker_sha256'] == hashes[str(Path(__file__).resolve())],
                'Wrong-time checker changed after preflight')
        require(before['prerequisite']['input_hash_map_sha256'] == result['prerequisite']['input_hash_map_sha256'],
                'Completed prerequisite artifacts changed after preflight')
        records, comparisons, semantic_audits, target_hashes = {}, {}, {}, {}
        expected_frames = [f'{index:05d}.png' for index in range(92)]
        for seed, name in enumerate(NAMES):
            run = runs[name]
            semantic_audits[name] = verify_wrongtime_run(name, run, seed, sources, audit, derived, hashes)
            report = ROOT / 'reports' / name
            metrics, per_view = read_json(report / 'metrics.json', hashes), read_json(report / 'metrics_per_view.json', hashes)
            require(metrics['frames'] == 92 and sorted(per_view) == expected_frames and metrics['protocol']['lpips_skipped'] is False,
                    f'{name}: evaluation incomplete or LPIPS skipped')
            require(all(row['shape'] == [240, 320, 3] for row in per_view.values()), f'{name}: changed resolution')
            evaluation = Path(run['evaluation_path']).resolve()
            require(evaluation == Path(run['model_path']).resolve() / 'evaluation'
                    and Path(metrics['inputs']['renders']).resolve() == evaluation / 'renders', f'{name}: unrelated evaluation inputs')
            require(sorted(path.name for path in (evaluation / 'renders').glob('*.png')) == expected_frames, f'{name}: missing/extra renders')
            target_hashes[name] = prior.verify_target_images(metrics, expected_frames, evaluation, hashes)
            paired_name = f'val_irbatch_s{seed}'
            paired_report = ROOT / 'reports' / paired_name
            paired = read_json(paired_report / 'metrics.json', hashes)
            paired_views = read_json(paired_report / 'metrics_per_view.json', hashes)
            records[name], records[paired_name] = {'seed': seed, 'metrics': metrics}, {'seed': seed, 'metrics': paired}
            comparisons[str(seed)] = make_comparison({paired_name: (paired, paired_views), name: (metrics, per_view)}, name, block_size=4)
        decision = quality_decision(prerequisite, records)
        require(all(sha256(path) == value for path, value in hashes.items()), 'An input changed during complete check')
        require('torch' not in sys.modules, 'Unexpected Torch import')
        # The fixed mapping audit already holds all644 file records; do not duplicate those rows here.
        compact_artifacts = {path: value for path, value in hashes.items()
                             if Path(path).is_relative_to(ROOT / 'reports') and Path(path).suffix == '.json'}
        return {**result, **decision, 'binding': binding, 'binding_report': str(binding_path),
                'binding_report_sha256': hashes[str(binding_path.resolve())],
                'semantic_schedule_audits': semantic_audits, 'actual_validation_target_hashes': target_hashes,
                'comparisons_by_seed': comparisons, 'earlier_comparisons_by_seed': prerequisite['comparisons_by_seed'],
                'earlier_source_provenance_limitations': prerequisite['provenance_by_run'],
                'artifact_sha256': compact_artifacts, 'all_verified_input_hash_map_sha256': mapping.canonical_digest(hashes),
                'all_inputs_unchanged_after_check': True, 'torch_imported': False}
    except FileNotFoundError as error:
        return {**result, 'status': 'pending', 'eligible_for_next_preregistered_stage': False,
                'wrongtime_quality_gates_evaluated': False,
                'missing_or_incomplete_artifacts': [str(error.filename or error)]}
    except (ValueError, KeyError, TypeError, OSError) as error:
        return {**result, 'status': 'rejected', 'rejection_scope': 'metadata_or_artifact_eligibility',
                'eligible_for_next_preregistered_stage': False, 'wrongtime_quality_gates_evaluated': False,
                'validation_error': {'type': type(error).__name__, 'message': str(error)}}


def self_test():
    eligible = {'stage': 'repeat', 'status': 'eligible', 'eligible_for_next_preregistered_stage': True,
        'per_seed': {str(seed): {'original_four_gates_passed': True, 'repeat_first_gates_passed': True} for seed in (0, 1)}}
    records = {}
    for seed in (0, 1):
        for role in ('irbatch', 'irwrongtime'):
            records[f'val_{role}_s{seed}'] = {'seed': seed, 'metrics': {
                'regions': {REGION: {'gradient_MAE': .8 if role == 'irbatch' else 1.}},
                'full': {'PSNR': -.1 if role == 'irbatch' else 0., 'LPIPS_VGG': .25}}}
    checks = []
    require(quality_decision(eligible, records)['eligible_for_next_preregistered_stage'], 'Allowed equality boundary failed')
    checks.append('psnr_and_vgg_equality_allowed')
    for key, value in (('primary', 1.), ('PSNR', math.nextafter(-.1, -math.inf)), ('LPIPS_VGG', math.nextafter(.25, math.inf))):
        bad = copy.deepcopy(records)
        metric = bad['val_irbatch_s1']['metrics']
        if key == 'primary':
            metric['regions'][REGION]['gradient_MAE'] = value
        else:
            metric['full'][key] = value
        require(not quality_decision(eligible, bad)['eligible_for_next_preregistered_stage'], f'Invalid {key} boundary accepted')
        checks.append(key + '_boundary_failure_in_one_seed_rejects')
    missing = copy.deepcopy(records)
    missing.pop(NAMES[1])
    decision = quality_decision(eligible, missing)
    require(decision['status'] == 'pending' and not decision['wrongtime_quality_gates_evaluated'], 'Missing wrong-time seed passed')
    checks.append('missing_seed_pending_without_partial_quality')
    for status in ('pending', 'rejected'):
        earlier = {'stage': 'repeat', 'status': status, 'eligible_for_next_preregistered_stage': False}
        decision = quality_decision(earlier, {'not_read': object()})
        require(decision['status'] == status and not decision['wrongtime_quality_gates_evaluated'], 'Prior stage did not short-circuit')
        checks.append('prior_' + status + '_short_circuits_wrongtime_records')
    wrong_seed = copy.deepcopy(records)
    wrong_seed[NAMES[1]]['seed'] = 0
    try:
        quality_decision(eligible, wrong_seed)
    except ValueError:
        checks.append('wrong_seed_identity_rejected')
    else:
        raise AssertionError('Wrong seed accepted')
    require('torch' not in sys.modules, 'Self-test imported Torch')
    return {'cpu_self_test_passed': True, 'checks': checks, 'synthetic_decisions_in_memory_only': True,
            'real_metrics_read': False, 'scientific_outputs_written': False, 'gpu_used': False, 'torch_imported': False,
            'script_sha256': sha256(Path(__file__)), 'frozen_old_checker_sha256': sha256(Path(prior.__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='Check repeat prerequisites and bind frozen inputs before wrong-time launches')
    parser.add_argument('--binding', type=Path, default=ROOT / 'reports/phase05_wrongtime_preflight.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not args.self_test and args.out is None:
        parser.error('--out is required')
    if args.out:
        output = args.out.resolve()
        require(output.is_relative_to(ROOT / 'reports') and not output.exists(), 'Output must be a new file under reports')
    result = self_test() if args.self_test else check(args.preflight, args.binding.resolve())
    if not args.self_test:
        result['checker_sha256'] = sha256(Path(__file__))
        result['git_commit_at_check'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if args.out:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    if args.self_test:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps({key: result[key] for key in ('mode', 'status', 'eligible_for_next_preregistered_stage')}, indent=2))
        if 'validation_error' in result:
            print(json.dumps(result['validation_error'], indent=2))
        if result['status'] not in ('eligible', 'preflight_ready'):
            raise SystemExit(2 if result['status'] == 'pending' else 1)


if __name__ == '__main__':
    main()
