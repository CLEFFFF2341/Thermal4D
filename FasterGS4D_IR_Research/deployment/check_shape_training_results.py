"""Protocol10 complete-stage CPU artifact validation and exact sixteen gates.

All six new arms and three fixed old references must be terminal before quality
is read. Reuses only frozen generic PNG/LFS/comparison helpers, never a moment
audit or moment launch validator. No training, automatic selection or DTG claim.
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

import prepare_shape_training as prepare
import check_moment_training_results as shared
import check_phase05_controls as prior
import compare_results as compare
import shape_run_lineage as lineage
import shape_run_receipts as receipts

ROOT = prepare.ROOT
REGION = compare.REGION
FRAMES = tuple(f'{index:05d}.png' for index in range(92))
SHAPE_FILES = ('run.json', 'launch.json', 'shape_topology_audit.json', 'training_run.json', 'train_receipt.json',
               'render_receipt.json', 'render_process_receipt.json', 'evaluation_receipt.json',
               'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json',
               'train.log.gz', 'render.log.gz', 'evaluate.log.gz')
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


def required_names(seed):
    require(seed in (0, 1), 'Unregistered seed')
    return [f'val_{role}_s{seed}' for role in ('ir', 'uniform', 'rgb')] + [f'val_shape_{arm}_s{seed}' for arm in prepare.ARMS]


def reference_names(seed):
    return {'old_ir': f'val_ir_s{seed}', 'old_uniform': f'val_uniform_s{seed}',
            **{arm: f'val_shape_{arm}_s{seed}' for arm in ('raw_rgb', 'raw_ir', 'q_rgb', 'q_wrongtime')}}


def sixteen_gates(seed, records):
    candidate = shared.scalar_metrics(records[f'val_shape_q_ir_s{seed}']['metrics'])
    references = reference_names(seed)
    values = {key: shared.scalar_metrics(records[name]['metrics']) for key, name in references.items()}
    gates, differences = {}, {}
    for label, metrics in values.items():
        gates[f'primary_strictly_better_than_{label}'] = candidate['primary'] < metrics['primary']
        differences[label] = {'primary': candidate['primary'] - metrics['primary'],
                              'PSNR': candidate['PSNR'] - metrics['PSNR'],
                              'LPIPS_VGG': candidate['LPIPS_VGG'] - metrics['LPIPS_VGG']}
    for label in values:
        if label == 'old_uniform':
            continue
        gates[f'psnr_minus_{label}_at_least_negative_0_1'] = differences[label]['PSNR'] >= -.1
        gates[f'vgg_minus_{label}_at_most_zero'] = differences[label]['LPIPS_VGG'] <= 0
    require(len(gates) == 16, 'Internal registered gate count differs')
    return {'sixteen_gates': gates, 'all_sixteen_passed': all(gates.values()),
            'candidate_name': f'val_shape_q_ir_s{seed}', 'reference_names': references,
            'unrounded_metrics': {'candidate': candidate, **values}, 'candidate_minus_reference': differences}


def factorial_description(seed, records):
    columns = {}
    for modality in ('rgb', 'ir', 'wrongtime'):
        raw, conditional = [shared.scalar_metrics(records[f'val_shape_{prefix}_{modality}_s{seed}']['metrics'])['primary']
                            for prefix in ('raw', 'q')]
        columns[modality] = {'E_raw': raw, 'E_Q': conditional, 'E_raw_minus_E_Q': raw - conditional}
    delta = {key: row['E_raw_minus_E_Q'] for key, row in columns.items()}
    interactions = {f'{a}_minus_{b}': delta[a] - delta[b] for a, b in
                    (('ir', 'rgb'), ('wrongtime', 'rgb'), ('ir', 'wrongtime'))}
    return {'columns': columns, 'difference_in_differences': interactions,
            'definition': 'D_m=E(raw,m)-E(Q,m); interaction(a,b)=D_a-D_b. Positive D means Q lowers primary error.',
            'scope': 'Descriptive fixed factorial contrasts; no new quality/significance gates or seed pooling; wrongtime changes pose/content/time together'}


def decide(seed, records):
    names = required_names(seed)
    require(set(records).issubset(names) and all(row['seed'] == seed for row in records.values()), 'Unexpected run or wrong seed')
    missing = [name for name in names if name not in records]
    if missing:
        return {'status': 'pending', 'missing_runs': missing, 'sixteen_gates': {}, 'passing_candidates': [],
                'candidate_quality_gates_evaluated': False, 'eligible_for_next_preregistered_stage': False}
    verdict = sixteen_gates(seed, records)
    passed = verdict['all_sixteen_passed']
    return {**verdict, 'status': 'eligible' if passed else 'rejected', 'missing_runs': [],
            'passing_candidates': ['q_ir'] if passed else [], 'closed_candidates': [] if passed else ['fixed_Q_combination'],
            'candidate_quality_gates_evaluated': True, 'eligible_for_next_preregistered_stage': passed,
            'rejection_scope': None if passed else 'registered_sixteen_quality_gates',
            'factorial_description': factorial_description(seed, records), 'q_rgb_not_selected_as_ir_candidate': True}


def discover(names, hashes):
    runs, missing = {}, []
    for name in names:
        report = ROOT / 'reports' / name
        files = SHAPE_FILES if name.startswith('val_shape_') else ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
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
    expected = {key: launch[key] for key in ('shape_mode', 'config_sha256', 'source_hashes', 'entrypoint_sha256', 'shape_launch_binding')}
    verified = lineage.verify_lineage(reference, report, expected)
    require(verified == run['shape_initialization'] and verified['root_from_dataset'] is True, 'Shape dataset-root initialization differs')
    require(current['shape_lineage']['start_iteration'] == run['resume_iteration'] and launch['resume'] == run['resumed_from'],
            'Current technical recovery segment differs')
    for segment in verified['segments']:
        require(0 <= segment['start_iteration'] <= 30000, 'Recovery exceeds fixed budget')
        payload = read(segment['reference']['path'], hashes)
        require(sha(segment['reference']['path']) == segment['reference']['sha256'], 'Immutable segment hash differs')
        checkpoint = payload['shape_lineage']['resume_checkpoint']
        if checkpoint:
            require(bind(checkpoint['path'], hashes) == checkpoint['sha256'], 'Recovery checkpoint hash differs')
    return verified


def verify_process_and_render(name, run, metadata, seed0_hash, hashes):
    arm, _ = prepare.identity(name)
    settings = prepare.arm_settings(arm)
    report = ROOT / 'reports' / name
    binding = prepare.launch_binding(name, metadata, seed0_hash)
    successful = {}
    for stage in ('train', 'render'):
        receipt = receipts.verify_success(report, name, stage)
        successful[stage] = receipt
        require(receipt['shape_launch_binding'] == binding, 'Process receipt launch binding differs')
        command = receipt['command']
        expected = ['-B', '-u', 'deployment/run.py', stage, name]
        require(len(command) >= len(expected) + 1 and command[1:len(expected)+1] == expected, 'Unexpected actual process command')
        tail = command[len(expected)+1:]
        if stage == 'render' or run['resumed_from'] is None:
            require(tail == [], 'Unexpected render/fresh-train command suffix')
        else:
            require(tail == ['--resume', run['resumed_from']], 'Actual resume command differs')
    for filename in ('training_run.json', 'train_receipt.json', 'render_process_receipt.json', 'train.log.gz', 'render.log.gz'):
        bind(report / filename, hashes)
    render = read(report / 'render_receipt.json', hashes)
    require(render['schema'] == 'shape_training.render.v1' and render['complete'] is True and render['name'] == name and
            render['mode'] == settings['mode'] and render['views'] == 92, 'Shape render receipt incomplete')
    require(Path(run['render_receipt']['path']).resolve() == (report / 'render_receipt.json').resolve() and
            run['render_receipt']['sha256'] == sha(report / 'render_receipt.json'), 'Published render receipt differs')
    require(render['checkpoint'] == run['checkpoint'] and render['config_sha256'] == run['config_sha256'] and
            render['source_sha256'] == metadata['source_hashes'] and render['shape_launch_binding'] == binding and
            render['manifest_sha256'] == binding['manifest_sha256'], 'Render model/source/data identity differs')
    require(render['entrypoint_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/run.py')] and
            render['evaluator_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/evaluate.py')], 'Render code identity differs')
    evaluation = read(report / 'evaluation_receipt.json', hashes)
    require(evaluation['schema'] == 'shape_training.evaluation.v1' and evaluation['name'] == name and
            evaluation['mode'] == settings['mode'] and type(evaluation['exit_code']) is int and evaluation['exit_code'] == 0 and
            evaluation['shape_launch_binding'] == binding, 'Actual successful evaluation process evidence missing')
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


def verify_shape_run(name, run, config, metadata, seed0_hash, hashes):
    arm, seed = prepare.identity(name)
    report = ROOT / 'reports' / name
    settings = prepare.arm_settings(arm)
    launch = read(report / 'launch.json', hashes)
    require(run['config_sha256'] == launch['config_sha256'] == metadata['runs'][name]['config_sha256'] == sha(ROOT / 'configs' / (name + '.yaml')),
            'Run/launch/frozen config identity differs')
    require(run['seed'] == seed == config['GLOBAL']['RANDOM_SEED'] and run['shape_mode'] == launch['shape_mode'] == settings['mode'] and
            run['moment_mode'] == launch['moment_mode'] == 'native', 'Shape mode/seed/native optimizer differs')
    require(run['thermal_weight'] == settings['thermal_weight'] and run['guidance_mode'] == 'none' and 0 < run['gaussians'] <= 1500000,
            'Shape supervision/guidance/final cap differs')
    require(run['config_unchanged'] is True and run['sources_changed_during_run'] == [] and
            run['source_hashes_at_launch'] == launch['source_hashes'] == metadata['source_hashes'], 'Source/config changed')
    require(run['git_commit'] == launch['git_commit'] and launch['entrypoint_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/run.py')],
            'Run source/entry identity differs')
    require(run['shape_launch_binding'] == launch['shape_launch_binding'] == prepare.launch_binding(name, metadata, seed0_hash), 'Stable shape launch binding differs')
    initialization = verify_lineage(name, run, launch, hashes)
    audit_path = report / 'shape_topology_audit.json'
    require(Path(run['shape_topology_audit']['path']).resolve() == audit_path.resolve() and
            run['shape_topology_audit']['sha256'] == bind(audit_path, hashes), 'Shape audit copy binding differs')
    require(bind(Path(run['model_path']) / 'shape_topology_audit.json', hashes) == sha(audit_path), 'Published audit differs from training output')
    audit = read(audit_path, hashes)
    validated = validate_audit(name, audit, metadata)
    require(run['gaussians'] <= audit['density_events'][-1]['N_after'], 'Final cleanup unexpectedly grew the model')
    require([item['completed_steps'] for item in audit['runtime_verifications']] ==
            [item['start_iteration'] for item in reversed(initialization['segments'])], 'Audit process starts disagree with recovery lineage')
    manifest = read(metadata['datasets'][settings['dataset_key']]['manifest_path'], hashes)
    semantic = []
    mapping = read(metadata['wrongtime_mapping']['mapping_audit_path'], hashes) if settings['modality'] == 'wrongtime' else None
    for step in audit['first_eight_steps']:
        targets = []
        for source in step['thermal_frame_indices']:
            assigned = manifest['train'][source]['thermal']
            target_row = source if mapping is None else mapping['rows'][source]['target_train_row']
            if mapping is not None:
                require(assigned == mapping['rows'][source]['assigned_thermal'], 'Wrongtime source-row semantic target differs')
            targets.append({'source_row': source, 'target_train_row': target_row, 'assigned_thermal': assigned})
        semantic.append({'iteration': step['iteration'], 'targets': targets})
    return {'initialization': initialization, 'shape_audit': validated,
            'first_eight_semantic_ir_targets': semantic,
            'semantic_pairing_scope': 'Correct/zero/wrongtime follows frozen manifest; row indices alone are not correct IR pairing evidence',
            'source_constancy': 'Exact frozen source/config/launch/audit identity'}


def validate_audit(name, audit, metadata):
    """Shape-specific audit adapter; field schema follows ShapeTopology.py."""
    arm, _ = prepare.identity(name)
    settings = prepare.arm_settings(arm)
    require(audit['schema'] == 'shape_topology.audit.v1' and audit['mode'] == settings['mode'] and
            audit['enabled'] is True and audit['complete'] is True, 'Missing complete registered shape audit')
    ir_count = 0 if settings['modality'] == 'rgb' else 30000
    require(audit['batch_size'] == 4 and audit['thermal_weight'] == settings['thermal_weight'] and audit['thermal_batch_mode'] == 'first' and
            audit['completed_steps'] == 30000 and audit['last_completed_iteration'] == 29999 and
            audit['rgb_view_observations'] == 120000 and audit['ir_view_observations'] == ir_count and
            audit['phase_counts'] == {'rgb': 120000, 'ir': ir_count},
            'Shape observation count/budget differs')
    coefficient = 0.
    for _ in range(30000):
        coefficient += settings['thermal_weight']
    require(math.isfinite(audit['thermal_loss_coefficient_sum']) and audit['thermal_loss_coefficient_sum'] == coefficient and
            audit['max_step_coefficient_error'] == 0., 'Wrong cumulative/step IR coefficient')
    require(audit['failures'] == [] and re.fullmatch(r'[0-9a-f]{64}', audit['sequence_digest']) is not None,
            'Failed shape audit or missing full-sequence digest')
    require(audit['sequence_digest_algorithm'] == 'sha256(bytes.fromhex(previous_digest) + canonical_UTF8_JSON_step)' and
            len(audit['first_eight_steps']) == 8 and [row['iteration'] for row in audit['first_eight_steps']] == list(range(8)) and
            audit['last_step']['iteration'] == 29999,
            'Missing first-eight schedule')
    for row in [*audit['first_eight_steps'], audit['last_step']]:
        rgb = row['rgb_frame_indices']
        require(len(rgb) == 4 and all(type(index) is int and 0 <= index < 644 for index in rgb), 'Invalid RGB source rows')
        expected_ir = [] if settings['modality'] == 'rgb' else [rgb[0]]
        expected_coef = [] if settings['modality'] == 'rgb' else [.1]
        require(row['thermal_frame_indices'] == expected_ir and row['ir_loss_coefficients'] == expected_coef, 'Wrong first-slot IR schedule')
        expected_phases = [{'task': 'rgb', 'frame_index': index, 'coefficient': .25} for index in rgb]
        if expected_ir:
            expected_phases.insert(1, {'task': 'ir', 'frame_index': rgb[0], 'coefficient': .1})
        require(row['phases'] == expected_phases, 'Wrong native RGB/IR phase order/coefficients')
    identity = audit['identity']
    require(identity['config_sha256'] == metadata['runs'][name]['config_sha256'] and
            identity['manifest_sha256'] == metadata['datasets'][settings['dataset_key']]['manifest_sha256'] and
            identity['protocol_sha256'] == metadata['protocol_sha256'] and
            Path(identity['config_path']).resolve() == Path(metadata['runs'][name]['config_path']).resolve() and
            Path(identity['manifest_path']).resolve() == Path(metadata['datasets'][settings['dataset_key']]['manifest_path']).resolve() and
            Path(identity['protocol_path']).resolve() == prepare.PROTOCOL.resolve(), 'Audit config/manifest/protocol differs')
    expected_sources = {str((ROOT / path).resolve()): metadata['source_hashes'][path] for path in
                       ('src/Methods/FasterGS4D/ShapeTopology.py', 'src/Methods/FasterGS4D/Model.py',
                        'src/Methods/FasterGS4D/Trainer.py', 'src/Methods/FasterGS4D/utils.py')}
    require(identity['implementation_sha256'] == expected_sources, 'Shape implementation identity differs')
    require(audit['runtime_verifications'] and audit['runtime_verifications'][0]['completed_steps'] == 0, 'Missing dataset-root audit initialization')
    events = audit['density_events']
    require([event['iteration'] for event in events] == list(range(600, 14901, 100)), 'Formal144 density callbacks incomplete/reordered')
    previous_count = 14316
    causes = ('split_parent', 'low_opacity', 'left_degenerate_rotation', 'right_degenerate_rotation', 'oversize')
    for event in events:
        require(event['complete'] is True and event['mode'] == settings['mode'] and event['cap'] == 1500000 and
                event['N_before'] == previous_count and 0 <= event['N_after'] <= event['cap'], 'Density mode/cap/N continuity differs')
        count_fields = ('N_before', 'N_after', 'N_after_append', 'original_score_candidate_count',
                        'clone_count', 'split_parent_count', 'split_child_count')
        require(all(type(event[key]) is int and event[key] >= 0 for key in count_fields), 'Invalid density count type/value')
        require(event['available_before'] == event['cap'] - event['N_before'] and event['original_density_threshold'] == .0002 and
                event['cap_limited'] == (event['original_score_candidate_count'] > max(0, event['available_before'])) and
                event['cap_full_before'] == (event['N_before'] >= event['cap']), 'Density budget metadata differs')
        require(event['original_score_candidate_count'] <= event['N_before'] and
                event['clone_count'] + event['split_parent_count'] <= event['N_before'] and
                event['split_child_count'] == 2 * event['split_parent_count'] and
                event['N_after_append'] == event['N_before'] + event['clone_count'] + event['split_child_count'],
                'Clone/split/append accounting differs')
        pruning = event['prune_counts']
        require(set(pruning) == {*causes, 'union'} and all(type(value) is int and 0 <= value <= event['N_after_append'] for value in pruning.values()),
                'Invalid prune counts')
        require(pruning['split_parent'] == event['split_parent_count'] and max(pruning[key] for key in causes) <= pruning['union'] <= sum(pruning[key] for key in causes) and
                event['N_after'] == event['N_after_append'] - pruning['union'], 'Prune union/accounting differs')
        oversize = event['iteration'] > 3000
        require(event['oversize_prune_enabled'] is oversize and (oversize or pruning['oversize'] == 0), 'Oversize prune schedule differs')
        require(event['capacity_fraction_after'] == event['N_after'] / event['cap'] and
                type(event['seconds']) in (int, float) and math.isfinite(event['seconds']) and event['seconds'] >= 0,
                'Capacity/timing record is invalid')
        expected_identity = 'raw_float32_log' if settings['mode'] == 'raw' else 'conditional_float64_Q'
        require(event['size_readout_identity'] == expected_identity, 'Size readout identity changed')
        readouts = [('small_readout', event['N_before'], '<=')]
        if oversize:
            readouts.append(('oversize_readout', event['N_after_append'], '>'))
        for key, count, comparison in readouts:
            record = event[key]
            if settings['mode'] == 'raw':
                require(record['readout'] == 'raw_float32_log', 'Raw arm computed a conditional readout')
            else:
                require(record['readout'] == 'conditional' and record['dtype'] == 'float64' and
                        record['point_count'] == count and record['comparison'] == comparison and
                        math.isfinite(record['threshold']) and record['threshold'] > 0 and
                        0 <= record['native_degenerate_rotation_count'] <= count, 'Conditional readout input/boundary metadata differs')
        previous_count = event['N_after']
    return {'mode': audit['mode'], 'completed_steps': audit['completed_steps'], 'rgb_view_observations': audit['rgb_view_observations'],
            'ir_view_observations': audit['ir_view_observations'], 'thermal_loss_coefficient_sum': audit['thermal_loss_coefficient_sum'],
            'sequence_digest': audit['sequence_digest'], 'first_eight_steps': audit['first_eight_steps'],
            'density_events': events, 'identity': identity,
            'density_summary': {'events': len(events), 'clone_total': sum(row['clone_count'] for row in events),
                'split_parent_total': sum(row['split_parent_count'] for row in events),
                'prune_union_total': sum(row['prune_counts']['union'] for row in events),
                'recorded_seconds_sum': math.fsum(row['seconds'] for row in events),
                'timing_not_a_shared_gpu_speed_ranking': True}}


def check_stage(stage):
    import yaml
    require(stage in ('seed0', 'seed1'), 'Unknown phase10 stage')
    seed = int(stage[-1])
    base = {'stage': stage, 'checker_sha256': sha(__file__), 'protocol_path': str(prepare.PROTOCOL),
            'official_test_used': False, 'DTG_win_claimed': False, 'overall_method_success_claimed': False,
            'algorithm_auto_launch': False, 'gpu_used': False,
            'quality_arithmetic': 'Six primary strict <; five candidate-minus-reference PSNR >= -.1 and five VGG <=0; no epsilon or rounding',
            'ci_scope': 'Same-seed paired4-frame blocks/2000 resamples/20261114; no seed pooling or additional CI gates'}
    hashes = {str(Path(__file__).resolve()): base['checker_sha256']}
    try:
        absent = [str(path) for path in (prepare.METADATA, prepare.GATE) if not path.is_file()]
        if absent:
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': absent, 'passing_candidates': [],
                    'candidate_quality_gates_evaluated': False, 'eligible_for_next_preregistered_stage': False, 'performance_metrics_read': False}
        metadata = prepare.verify_metadata()
        base['metadata_sha256'] = bind(prepare.METADATA, hashes)
        prepare.merge_hashes(hashes, metadata['inputs_sha256'])
        prepare.merge_hashes(hashes, metadata['dataset_image_sha256'])
        seed0_hash, prerequisite = None, None
        if seed:
            prerequisite = check_stage('seed0')
            base['seed0_result'] = prerequisite
            if prerequisite['status'] != 'eligible':
                return {**base, 'status': prerequisite['status'], 'rejection_scope': 'seed0_prerequisite',
                        'candidate_quality_gates_evaluated': False, 'eligible_for_next_preregistered_stage': False, 'passing_candidates': []}
            recorded = read(prepare.SEED0_DECISION, hashes)
            for key in ('stage', 'status', 'sixteen_gates', 'all_sixteen_passed', 'passing_candidates', 'required_runs',
                        'input_sha256', 'metadata_sha256', 'checker_sha256'):
                require(recorded[key] == prerequisite[key], 'Frozen seed0 result differs at ' + key)
            prepare.committed([prepare.SEED0_DECISION])
            seed0_hash = sha(prepare.SEED0_DECISION)
            prepare.merge_hashes(hashes, prerequisite['input_sha256'])
        names = required_names(seed)
        base['required_runs'] = names
        runs, missing = discover(names, hashes)
        if missing:
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': missing, 'passing_candidates': [],
                    'sixteen_gates': {}, 'candidate_quality_gates_evaluated': False, 'eligible_for_next_preregistered_stage': False,
                    'performance_metrics_read': False, 'input_sha256': hashes}
        configs = {}
        for name in names:
            path = ROOT / 'configs' / (name + '.yaml')
            bind(path, hashes)
            configs[name] = yaml.safe_load(path.read_text(encoding='utf-8'))
        template = configs[f'val_ir_s{seed}']
        prepare.validate_base(seed, template)
        records, artifacts, audits = {}, {}, {}
        for name in names:
            run = runs[name]
            artifacts[name] = shared.verify_checkpoint_lfs(name, run, hashes)
            render_receipt = None
            if name.startswith('val_shape_'):
                prepare.validate_config(name, configs[name], template)
                audits[name] = verify_shape_run(name, run, configs[name], metadata, seed0_hash, hashes)
                render_receipt, artifacts[name]['process_and_evaluation'] = verify_process_and_render(name, run, metadata, seed0_hash, hashes)
            elif name.startswith(('val_ir_', 'val_uniform_')):
                prior.validate_config(name, configs[name], template)
                artifacts[name]['legacy_provenance'] = prior.validate_run_metadata(name, run, configs[name], hashes)
            else:
                require(configs[name]['GLOBAL']['RANDOM_SEED'] == seed and configs[name]['TRAINING']['MODEL_NAME'] == name and
                        configs[name]['TRAINING']['THERMAL_WEIGHT'] == 0 and run['thermal_weight'] == 0 and
                        run['config_sha256'] == sha(ROOT / 'configs' / (name + '.yaml')), 'Old RGB reference identity differs')
                artifacts[name]['scope'] = 'Fixed old same-seed descriptive RGB reference; not a new source-constant shape arm'
            report = ROOT / 'reports' / name
            summary, per_view = read(report / 'metrics.json', hashes), read(report / 'metrics_per_view.json', hashes)
            require(summary['frames'] == 92 and tuple(sorted(per_view)) == FRAMES and summary['protocol']['lpips_skipped'] is False,
                    'Incomplete finite92 PNG evaluation or skipped LPIPS')
            shared.scalar_metrics(summary)
            compare.validate_run(name, summary, per_view)
            artifacts[name]['actual_png_validation'] = shared.verify_png_metrics(name, run, summary, per_view, metadata, hashes, render_receipt)
            records[name] = {'seed': seed, 'metrics': summary, 'per_view': per_view, 'per_view_path': str(report / 'metrics_per_view.json')}
        reference_map = {**reference_names(seed), 'raw_wrongtime': f'val_shape_raw_wrongtime_s{seed}'}
        comparisons = {key: compare.make_comparison({name: (row['metrics'], row['per_view']) for name, row in records.items()},
                        reference, block_size=4, repetitions=2000, seed=20261114) for key, reference in reference_map.items()}
        verdict = decide(seed, records)
        prepare.merge_hashes(hashes, metadata['inputs_sha256'])
        prepare.merge_hashes(hashes, metadata['dataset_image_sha256'])
        if prerequisite:
            prepare.merge_hashes(hashes, prerequisite['input_sha256'])
        prepare.verify_hashes(hashes)
        require('torch' not in sys.modules, 'CPU checker imported Torch')
        return {**base, **verdict, 'all_inputs_unchanged_after_check': True, 'input_sha256': hashes,
                'performance_metrics_read': True, 'provenance_by_run': artifacts, 'shape_audits': audits,
                'metrics_by_run': {name: {'summary': row['metrics'], 'per_view_path': row['per_view_path']} for name, row in records.items()},
                'comparisons': comparisons, 'torch_imported': False,
                'next_stage_if_eligible': 'All six unchanged arms at seed1' if seed == 0 else 'Separately preregister a new736/736 comparison; old full06 remains closed'}
    except (ValueError, KeyError, TypeError, OSError, AssertionError, subprocess.CalledProcessError) as error:
        return {**base, 'status': 'rejected', 'rejection_scope': 'metadata_or_artifact_eligibility',
                'validation_error': {'type': type(error).__name__, 'message': str(error)}, 'input_sha256': hashes,
                'candidate_quality_gates_evaluated': False, 'eligible_for_next_preregistered_stage': False, 'passing_candidates': []}


def self_test():
    def metric(primary=1., psnr=0., vgg=.25):
        return {'regions': {REGION: {'gradient_MAE': primary}}, 'full': {'PSNR': psnr, 'LPIPS_VGG': vgg}}
    def fixture(seed):
        result = {name: {'seed': seed, 'metrics': metric()} for name in required_names(seed)}
        result[f'val_shape_q_ir_s{seed}']['metrics'] = metric(.8, -.1)
        return result
    checks = []
    for seed in (0, 1):
        records = fixture(seed)
        decision = decide(seed, records)
        require(decision['status'] == 'eligible' and len(decision['sixteen_gates']) == 16, 'Exact allowed quality boundary failed')
        checks.append(f'all16_allowed_boundaries_seed{seed}')
        for arm in prepare.ARMS:
            partial = copy.deepcopy(records); partial.pop(f'val_shape_{arm}_s{seed}')
            result = decide(seed, partial)
            require(result['status'] == 'pending' and not result['sixteen_gates'] and not result['passing_candidates'], 'Partial six-arm selection')
            checks.append(f'missing_{arm}_s{seed}_blocks_quality')
        for role in ('ir', 'uniform', 'rgb'):
            partial = copy.deepcopy(records); partial.pop(f'val_{role}_s{seed}')
            require(decide(seed, partial)['status'] == 'pending', 'Missing fixed old reference accepted')
            checks.append(f'missing_old_{role}_s{seed}_blocks_quality')
        for label, name in reference_names(seed).items():
            changed = copy.deepcopy(records)
            changed[name]['metrics'] = metric(.8)
            require(decide(seed, changed)['sixteen_gates'][f'primary_strictly_better_than_{label}'] is False, 'Primary equality accepted')
            checks.append(f'strict_primary_{label}_s{seed}')
            if label != 'old_uniform':
                for field, value, key in (('PSNR', 1., f'psnr_minus_{label}_at_least_negative_0_1'),
                                          ('LPIPS_VGG', .2, f'vgg_minus_{label}_at_most_zero')):
                    changed = copy.deepcopy(records)
                    changed[name]['metrics']['full'][field] = value
                    failed = [key2 for key2, passed in decide(seed, changed)['sixteen_gates'].items() if not passed]
                    require(failed == [key], 'Guard did not isolate exact registered reference')
                    checks.append(f'isolated_{field}_{label}_s{seed}')
    records = fixture(0)
    for role in ('val_uniform_s0', 'val_rgb_s0', 'val_shape_raw_wrongtime_s0'):
        records[role]['metrics']['full'].update(PSNR=100., LPIPS_VGG=0.)
    require(decide(0, records)['status'] == 'eligible', 'Unregistered full-image guard was added')
    checks.append('uniform_old_rgb_raw_wrongtime_not_extra_full_image_gates')
    records = fixture(0)
    records['val_shape_q_ir_s0']['metrics']['full']['PSNR'] = 30.
    records['val_ir_s0']['metrics']['full']['PSNR'] = 30.1
    require(decide(0, records)['sixteen_gates']['psnr_minus_old_ir_at_least_negative_0_1'] is False, 'Floating subtraction order changed')
    checks.append('unrounded_candidate_minus_reference_order')
    records = fixture(0); records['val_shape_q_rgb_s0']['seed'] = 1
    try:
        decide(0, records)
    except ValueError:
        checks.append('wrong_seed_rejected')
    else:
        raise AssertionError('Wrong seed accepted')
    records = fixture(0)
    for name, value in (('raw_rgb', 5.), ('q_rgb', 3.), ('raw_ir', 8.), ('q_ir', 2.), ('raw_wrongtime', 6.), ('q_wrongtime', 5.)):
        records[f'val_shape_{name}_s0']['metrics'] = metric(value)
    description = factorial_description(0, records)
    require([description['columns'][key]['E_raw_minus_E_Q'] for key in ('rgb', 'ir', 'wrongtime')] == [2., 6., 1.] and
            description['difference_in_differences'] == {'ir_minus_rgb': 4., 'wrongtime_minus_rgb': -1., 'ir_minus_wrongtime': 5.},
            'Fixed factorial arithmetic differs')
    checks.append('three_columns_and_all_descriptive_interactions')
    checks.extend(audit_self_test())
    require('torch' not in sys.modules, 'Synthetic CPU check imported Torch')
    return {'cpu_self_test_passed': True, 'synthetic_only': True, 'checks': checks,
            'real_inputs_or_quality_read': False, 'torch_imported': False, 'script_sha256': sha(__file__)}


def audit_self_test():
    """In-memory valid schedules and counterexample mutations; no scientific output."""
    checks = []
    sources = {f'src/Methods/FasterGS4D/{name}': 'a'*64 for name in ('ShapeTopology.py', 'Model.py', 'Trainer.py', 'utils.py')}
    datasets = {key: {'manifest_path': str(ROOT / 'data' / folder / 'alignment.json'), 'manifest_sha256': 'b'*64}
                for key, folder in (('correct', 'validation'), ('wrongtime', 'validation_wrongtime'))}
    metadata = {'source_hashes': sources, 'protocol_sha256': 'c'*64, 'datasets': datasets, 'runs': {}}
    for arm in prepare.ARMS:
        name = f'val_shape_{arm}_s0'
        metadata['runs'][name] = {'config_path': str(ROOT / 'configs' / (name + '.yaml')), 'config_sha256': 'd'*64}
    def fixture(arm):
        name = f'val_shape_{arm}_s0'
        settings = prepare.arm_settings(arm)
        use_ir = bool(settings['thermal_weight'])
        def step(iteration):
            phases = [{'task': 'rgb', 'frame_index': index, 'coefficient': .25} for index in (1, 2, 3, 4)]
            if use_ir:
                phases.insert(1, {'task': 'ir', 'frame_index': 1, 'coefficient': .1})
            return {'iteration': iteration, 'rgb_frame_indices': [1, 2, 3, 4], 'thermal_frame_indices': [1] if use_ir else [],
                    'ir_loss_coefficients': [.1] if use_ir else [], 'phases': phases}
        events = []
        n = 14316
        for iteration in range(600, 14901, 100):
            over = iteration > 3000
            event = {'iteration': iteration, 'complete': True, 'mode': settings['mode'],
                'size_readout_identity': 'raw_float32_log' if settings['mode'] == 'raw' else 'conditional_float64_Q',
                'N_before': n, 'N_after_append': n+3, 'N_after': n+2, 'cap': 1500000, 'available_before': 1500000-n,
                'original_density_threshold': .0002, 'original_score_candidate_count': 2, 'cap_limited': False,
                'cap_full_before': False, 'clone_count': 1, 'split_parent_count': 1, 'split_child_count': 2,
                'oversize_prune_enabled': over, 'capacity_fraction_after': (n+2)/1500000, 'seconds': .001,
                'prune_counts': {'split_parent': 1, 'low_opacity': 0, 'left_degenerate_rotation': 0,
                                  'right_degenerate_rotation': 0, 'oversize': 0, 'union': 1}}
            for key, count, comparison, threshold in [('small_readout', n, '<=', .01)] + ([('oversize_readout', n+3, '>', .1)] if over else []):
                event[key] = {'readout': 'raw_float32_log'} if settings['mode'] == 'raw' else {
                    'readout': 'conditional', 'dtype': 'float64', 'point_count': count, 'comparison': comparison,
                    'threshold': threshold, 'native_degenerate_rotation_count': 0}
            events.append(event); n += 2
        coefficient = 0.
        for _ in range(30000):
            coefficient += settings['thermal_weight']
        dataset = datasets[settings['dataset_key']]
        return {'schema': 'shape_topology.audit.v1', 'enabled': True, 'complete': True, 'mode': settings['mode'],
            'batch_size': 4, 'thermal_weight': settings['thermal_weight'], 'thermal_batch_mode': 'first',
            'completed_steps': 30000, 'last_completed_iteration': 29999,
            'rgb_view_observations': 120000, 'ir_view_observations': 30000 if use_ir else 0,
            'phase_counts': {'rgb': 120000, 'ir': 30000 if use_ir else 0},
            'thermal_loss_coefficient_sum': coefficient, 'max_step_coefficient_error': 0.,
            'sequence_digest': 'e'*64, 'sequence_digest_algorithm': 'sha256(bytes.fromhex(previous_digest) + canonical_UTF8_JSON_step)',
            'first_eight_steps': [step(i) for i in range(8)], 'last_step': step(29999), 'density_events': events,
            'failures': [], 'runtime_verifications': [{'pid': 123, 'completed_steps': 0}],
            'identity': {'config_path': metadata['runs'][name]['config_path'], 'config_sha256': 'd'*64,
                'manifest_path': dataset['manifest_path'], 'manifest_sha256': 'b'*64,
                'protocol_path': str(prepare.PROTOCOL), 'protocol_sha256': 'c'*64,
                'implementation_sha256': {str((ROOT / key).resolve()): value for key, value in sources.items()}}}
    for arm in prepare.ARMS:
        validate_audit(f'val_shape_{arm}_s0', fixture(arm), metadata)
        checks.append('full_schedule_audit_' + arm)
    for label, mutate in (('ir_count', lambda value: value.update(ir_view_observations=120000)),
                          ('phase_order', lambda value: value['first_eight_steps'][0]['phases'].reverse()),
                          ('exact_coefficient_replay', lambda value: value.update(thermal_loss_coefficient_sum=3000.)),
                          ('missing_density_event', lambda value: value['density_events'].pop()),
                          ('prune_union', lambda value: value['density_events'][0]['prune_counts'].update(union=2)),
                          ('postappend_readout', lambda value: value['density_events'][-1]['oversize_readout'].update(point_count=1)),
                          ('mode_identity', lambda value: value.update(mode='raw')),
                          ('changed_source', lambda value: value['identity']['implementation_sha256'].clear())):
        bad = fixture('q_ir'); mutate(bad)
        try:
            validate_audit('val_shape_q_ir_s0', bad, metadata)
        except ValueError:
            checks.append('reject_audit_' + label)
        else:
            raise AssertionError(label)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--stage', choices=('seed0', 'seed1'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        require(args.stage is None and args.out is None, 'Self-test does not write scientific output')
        print(json.dumps(self_test(), indent=2))
    else:
        require(args.stage is not None and args.out is not None and not args.out.exists(), 'Stage and new output path required')
        result = check_stage(args.stage)
        with args.out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(json.dumps({'stage': result['stage'], 'status': result['status'], 'out': str(args.out)}, indent=2))


if __name__ == '__main__':
    main()
