"""CPU artifact/quality checks for protocol08; never choose only the best mode.

Missing complete candidates stop before quality reads. Numerical consistency
tolerances audit artifacts only: all seven quality gates use unrounded scalars
and exactly the subtraction/comparison order frozen in protocol08.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import prepare_moment_training as prepare
import compare_results as compare
import check_phase05_controls as prior

ROOT = prepare.ROOT
REGION = compare.REGION
FINAL_CHECK_NAMES = ('run.json', 'launch.json', 'moment_training_audit.json', 'render_receipt.json',
                     'evaluation_receipt.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
GROUPS = (*prepare.SHARED, *prepare.PRIVATE)
FRAMES = [f'{index:05d}.png' for index in range(92)]


def require(value, message):
    prepare.require(value, message)


def read(path, hashes):
    raw = Path(path).read_bytes()
    hashes[str(Path(path).resolve())] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def scalar_metrics(summary):
    values = {'primary': summary['regions'][REGION]['gradient_MAE'],
              'PSNR': summary['full']['PSNR'], 'LPIPS_VGG': summary['full']['LPIPS_VGG']}
    require(all(type(value) in (int, float) and math.isfinite(value) for value in values.values()),
            'Quality gates require finite unrounded numbers')
    return values


def seven_gates(candidate, ir, uniform, control):
    c, i, u, j = [scalar_metrics(value) for value in (candidate, ir, uniform, control)]
    differences = {'candidate_minus_ir_psnr': c['PSNR'] - i['PSNR'],
                   'candidate_minus_control_psnr': c['PSNR'] - j['PSNR'],
                   'candidate_minus_ir_vgg': c['LPIPS_VGG'] - i['LPIPS_VGG'],
                   'candidate_minus_control_vgg': c['LPIPS_VGG'] - j['LPIPS_VGG']}
    gates = {'primary_strictly_better_than_ir': c['primary'] < i['primary'],
             'primary_strictly_better_than_uniform': c['primary'] < u['primary'],
             'primary_strictly_better_than_joint_control': c['primary'] < j['primary'],
             'psnr_minus_ir_at_least_negative_0_1': differences['candidate_minus_ir_psnr'] >= -.1,
             'psnr_minus_control_at_least_negative_0_1': differences['candidate_minus_control_psnr'] >= -.1,
             'vgg_minus_ir_at_most_zero': differences['candidate_minus_ir_vgg'] <= 0,
             'vgg_minus_control_at_most_zero': differences['candidate_minus_control_vgg'] <= 0}
    return {'seven_gates': gates, 'all_seven_passed': all(gates.values()), 'differences': differences,
            'unrounded_metrics': dict(zip(('candidate', 'ir', 'uniform', 'joint_control'), (c, i, u, j)))}


def required_names(seed, candidates):
    return [f'val_{role}_s{seed}' for role in ('ir', 'uniform', 'rgb')] + [f'val_moment_joint_s{seed}'] + [
            f'val_moment_{role}_s{seed}' for role in candidates]


def decide(seed, candidates, records):
    require(seed in (0, 1) and candidates and set(candidates).issubset(prepare.CANDIDATES), 'Wrong stage candidate set')
    if seed == 0:
        require(tuple(candidates) == prepare.CANDIDATES, 'Seed0 must retain both registered candidates')
    expected = required_names(seed, candidates)
    require(set(records).issubset(expected), 'Unexpected run in stage')
    require(all(row['seed'] == seed for row in records.values()), 'Wrong seed/run association')
    missing = [name for name in expected if name not in records]
    if missing:
        return {'status': 'pending', 'missing_runs': missing, 'passing_candidates': [], 'closed_candidates': [],
                'per_candidate': {}, 'eligible_for_next_preregistered_stage': False,
                'candidate_quality_gates_evaluated': False}
    decisions = {role: seven_gates(records[f'val_moment_{role}_s{seed}']['metrics'],
                    records[f'val_ir_s{seed}']['metrics'], records[f'val_uniform_s{seed}']['metrics'],
                    records[f'val_moment_joint_s{seed}']['metrics']) for role in candidates}
    passed = [role for role in candidates if decisions[role]['all_seven_passed']]
    return {'status': 'eligible' if passed else 'rejected', 'missing_runs': [], 'per_candidate': decisions,
            'passing_candidates': passed, 'closed_candidates': [role for role in candidates if role not in passed],
            'eligible_for_next_preregistered_stage': bool(passed), 'candidate_quality_gates_evaluated': True,
            'rejection_scope': None if passed else 'registered_seven_quality_gates',
            'no_best_only_selection': True}


def discover(names, hashes):
    runs, missing = {}, []
    for name in names:
        moment = name.startswith('val_moment_')
        files = FINAL_CHECK_NAMES if moment else ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')
        report = ROOT / 'reports' / name
        for path in [ROOT / 'configs' / (name + '.yaml'), *[report / item for item in files]]:
            if not path.is_file():
                missing.append(str(path))
        if not (report / 'run.json').is_file():
            continue
        run = read(report / 'run.json', hashes)
        require(run['name'] == name and run['seed'] == int(name[-1]), f'{name}: run identity differs')
        require(run['iterations'] <= 30000 and run['train_views'] == 644 and run['eval_views'] == 92, f'{name}: budget/data differs')
        if run['iterations'] != 30000 or run.get('rendered_views') != 92 or run.get('parameters_finite') is not True:
            missing.append(f'{name}: terminal30k/92renders/finite status incomplete')
        if not Path(run['checkpoint']['path']).is_file():
            missing.append(run['checkpoint']['path'])
        evaluation = Path(run.get('evaluation_path', Path(run['model_path']) / 'evaluation'))
        for kind in ('renders', 'gt', 'thermal'):
            if sorted(path.name for path in (evaluation / kind).glob('*.png')) != FRAMES:
                missing.append(f'{name}/{kind}: incomplete exact92 PNG set')
        runs[name] = run
    return runs, missing


def verify_checkpoint_lfs(name, run, hashes):
    model = Path(run['model_path']).resolve()
    checkpoint = Path(run['checkpoint']['path']).resolve()
    require(model.is_relative_to(ROOT / 'output') and checkpoint == model / 'checkpoints/final.pt', 'Not the final local checkpoint')
    require(checkpoint.stat().st_size == run['checkpoint']['bytes'] and prepare.sha(checkpoint) == run['checkpoint']['sha256'],
            f'{name}: final checkpoint bytes differ')
    hashes[str(checkpoint)] = run['checkpoint']['sha256']
    archive = read(ROOT / 'reports' / name / 'git_lfs_checkpoint.json', hashes)
    path = (ROOT / archive['path']).resolve()
    require(path == ROOT / 'artifacts' / name / 'final.pt' and archive['storage'] == 'local Git LFS' and archive['pushed'] is False,
            'Unexpected final archive identity/storage')
    require(archive['sha256'] == run['checkpoint']['sha256'] and archive['bytes'] == run['checkpoint']['bytes'] and
            path.stat().st_size == archive['bytes'] and prepare.sha(path) == archive['sha256'], 'LFS working file differs')
    hashes[str(path)] = archive['sha256']
    relative = path.relative_to(ROOT).as_posix()
    pointer = prepare.git('show', 'HEAD:' + relative).decode('ascii')
    expected = f'version https://git-lfs.github.com/spec/v1\noid sha256:{archive["sha256"]}\nsize {archive["bytes"]}\n'
    require(pointer == expected, 'Committed Git LFS pointer differs from the actual final weights')
    require(prepare.git('check-attr', 'filter', '--', relative).decode().strip().endswith(': filter: lfs'), 'Archive is not LFS-managed')
    object_name = archive['sha256']
    object_path = Path(prepare.git('rev-parse', '--git-path', f'lfs/objects/{object_name[:2]}/{object_name[2:4]}/{object_name}').decode().strip())
    if not object_path.is_absolute():
        object_path = ROOT / object_path
    require(object_path.is_file() and object_path.stat().st_size == archive['bytes'] and prepare.sha(object_path) == object_name,
            'Verified local LFS object missing/corrupt')
    hashes[str(object_path.resolve())] = object_name
    return {'checkpoint': run['checkpoint'], 'archive': archive, 'head_pointer_matches': True,
            'local_lfs_object_verified': True}


def validate_audit(name, audit, metadata):
    role, _ = prepare.identity(name)
    require(audit['schema'] == 'moment_training.audit.v1' and audit['complete'] is True and audit['mode'] == prepare.MODES[role],
            'Wrong/incomplete moment audit')
    require(audit['batch_size'] == 4 and audit['thermal_weight'] == .1 and audit['completed_steps'] == 30000 and
            audit['last_completed_iteration'] == 29999, 'Wrong moment budget')
    require(audit['phase_counts'] == {'rgb': 120000, 'ir': 30000} and audit['rgb_view_observations'] == 120000 and
            audit['ir_view_observations'] == 30000, 'Wrong RGB/IR observation count')
    require(math.isfinite(audit['thermal_loss_coefficient_sum']) and abs(audit['thermal_loss_coefficient_sum'] - 3000.) <= 1e-7,
            'Cumulative IR coefficient differs from 30000 binary64 additions of .1')
    require(audit['native_total_gradient_not_replaced'] is True and audit['hooks_removed_after_every_step'] is True and
            audit['failures'] == [], 'Failed moment update/cache semantics')
    require(set(audit['updated_group_counts']) == set(audit['skipped_group_counts']) == set(GROUPS), 'Wrong audit groups')
    for name_group in GROUPS:
        values = [audit[key][name_group] for key in ('updated_group_counts', 'skipped_group_counts')]
        require(all(type(value) is int and value >= 0 for value in values) and sum(values) == 30000, 'Update/skip count differs')
    require(set(audit['per_group_hook_calls']) == set(prepare.SHARED), 'Missing shared hook counters')
    require(all(set(counts) == {'rgb', 'ir'} and all(type(counts[key]) is int and 0 <= counts[key] <= maximum
                for key, maximum in (('rgb', 120000), ('ir', 30000))) for counts in audit['per_group_hook_calls'].values()),
            'Invalid shared hook counters')
    require(len(audit['first_eight_steps']) == 8 and [row['iteration'] for row in audit['first_eight_steps']] == list(range(8))
            and audit['last_step']['iteration'] == 29999, 'Missing head/tail audit')
    for row in [*audit['first_eight_steps'], audit['last_step']]:
        rgb = row['rgb_frame_indices']
        require(len(rgb) == 4 and all(type(index) is int and 0 <= index < 644 for index in rgb), 'Invalid training row')
        require(row['phase_order'] == ['rgb', 'ir', 'rgb', 'rgb', 'rgb'] and row['thermal_frame_indices'] == [rgb[0]] and
                row['ir_loss_coefficients'] == [.1] and row['hooks_removed'] is True, 'Wrong first-IR pairing/weight/order')
        require(set(row['updated_groups']).isdisjoint(row['skipped_groups']) and
                sorted(row['updated_groups'] + row['skipped_groups']) == sorted(GROUPS), 'Invalid update/skip partition')
    identity = audit['identity']
    require(identity['numerical_gate_sha256'] == metadata['operator_gate_sha256'] and
            Path(identity['numerical_gate_path']).resolve() == prepare.OPERATOR_GATE.resolve() and
            identity['bound_file_sha256'] == metadata['operator_gate_bindings'], 'Audit original operator gate binding differs')
    operator = prepare.read_json(prepare.OPERATOR_GATE)
    require(identity['backend_metadata'] == operator['gpu']['backend'], 'Actual audit backend differs from numerical gate')
    require(identity['config_sha256'] == metadata['runs'][name]['config_sha256'] and
            identity['manifest_sha256'] == metadata['dataset']['manifest_sha256'] and
            identity['protocol08_sha256'] == metadata['protocol_sha256'], 'Audit config/data/protocol differs')
    expected = {str((ROOT / path).resolve()): metadata['source_hashes'][path] for path in
                ('src/Methods/FasterGS4D/MomentTraining.py', 'src/Methods/FasterGS4D/Trainer.py')}
    require(identity['implementation_sha256'] == expected, 'Audit Trainer/module source differs')
    require(audit['runtime_verifications'] and audit['runtime_verifications'][0]['completed_steps'] == 0, 'No cold audit initialization')
    return {'completed_steps': 30000, 'rgb_observations': 120000, 'ir_observations': 30000,
            'updated_group_counts': audit['updated_group_counts'], 'skipped_group_counts': audit['skipped_group_counts'],
            'per_group_hook_calls': audit['per_group_hook_calls'], 'identity': identity,
            'first_eight_steps': audit['first_eight_steps'], 'last_step': audit['last_step']}


def verify_initialization_chain(name, run, launch, metadata, hashes):
    import moment_run_lineage as lineage
    report = ROOT / 'reports' / name
    reference = launch['immutable_record']
    current = lineage.read_record(reference, report)
    require(current == {key: value for key, value in launch.items() if key != 'immutable_record'},
            'Latest published launch differs from its immutable segment')
    expected = {key: launch[key] for key in ('moment_mode', 'config_sha256', 'source_hashes',
                                            'entrypoint_sha256', 'moment_launch_binding')}
    verified = lineage.verify_lineage(reference, report, expected)
    require(verified == run['moment_initialization'] and verified['root_from_dataset'] is True,
            'Run initialization summary differs from its recomputed immutable lineage')
    require(current['moment_lineage']['start_iteration'] == run['resume_iteration'] and
            launch['resume'] == run['resumed_from'], 'Current resume segment does not match final run metadata')
    for segment in verified['segments']:
        reference = segment['reference']
        require(0 <= segment['start_iteration'] <= 30000, 'Lineage exceeds registered budget')
        payload = read(reference['path'], hashes)
        require(hashes[str(Path(reference['path']).resolve())] == reference['sha256'], 'Segment reference hash differs')
        checkpoint = payload['moment_lineage']['resume_checkpoint']
        if checkpoint is not None:
            hashes[str(Path(checkpoint['path']).resolve())] = checkpoint['sha256']
    return verified


def verify_moment_run(name, run, config, metadata, seed0_hash, hashes):
    role, seed = prepare.identity(name)
    report = ROOT / 'reports' / name
    launch = read(report / 'launch.json', hashes)
    config_path = ROOT / 'configs' / (name + '.yaml')
    require(run['config_sha256'] == launch['config_sha256'] == metadata['runs'][name]['config_sha256'] == prepare.sha(config_path),
            'Run/launch/config metadata differ')
    require(run['seed'] == config['GLOBAL']['RANDOM_SEED'] == seed and run['moment_mode'] == launch['moment_mode'] == prepare.MODES[role],
            'Run mode/seed differs')
    require(run['thermal_weight'] == .1 and run['guidance_mode'] == 'none' and 0 < run['gaussians'] <= 1500000,
            'Run thermal/guidance/cap differs')
    require(run['config_unchanged'] is True and run['sources_changed_during_run'] == [] and
            run['source_hashes_at_launch'] == launch['source_hashes'] == metadata['source_hashes'], 'Source/config changed')
    require(run['git_commit'] == launch['git_commit'] and launch['entrypoint_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/run.py')],
            'Entrypoint/launch source differs')
    binding = prepare.launch_binding(name, metadata, seed0_hash)
    require(run['moment_launch_binding'] == launch['moment_launch_binding'] == binding, 'Launch binding differs')
    initialization = verify_initialization_chain(name, run, launch, metadata, hashes)
    audit_path = report / 'moment_training_audit.json'
    require(Path(run['moment_training_audit']['path']).resolve() == audit_path.resolve() and
            run['moment_training_audit']['sha256'] == prepare.sha(audit_path), 'Moment audit copy identity differs')
    source_audit = Path(run['model_path']) / 'moment_training_audit.json'
    require(prepare.sha(source_audit) == run['moment_training_audit']['sha256'], 'Published audit differs from training artifact')
    hashes[str(source_audit.resolve())] = prepare.sha(source_audit)
    audit = validate_audit(name, read(audit_path, hashes), metadata)
    raw_audit = read(audit_path, hashes)
    require([item['completed_steps'] for item in raw_audit['runtime_verifications']] ==
            [item['start_iteration'] for item in reversed(initialization['segments'])],
            'Moment audit process starts differ from the immutable recovery lineage')
    return {'initialization': initialization, 'moment_audit': audit, 'source_constancy': 'matching complete launch/run/audit/frozen metadata maps'}


def verify_render_and_evaluation_receipts(name, run, metadata, seed0_hash, hashes):
    role, _ = prepare.identity(name)
    report = ROOT / 'reports' / name
    render_path = report / 'render_receipt.json'
    render = read(render_path, hashes)
    require(run['render_receipt']['sha256'] == prepare.sha(render_path) and
            Path(run['render_receipt']['path']).resolve() == render_path.resolve(), 'Run render receipt differs')
    require(render['schema'] == 'moment_training.render.v1' and render['complete'] is True and render['name'] == name
            and render['mode'] == prepare.MODES[role] and render['views'] == 92, 'Incomplete render receipt')
    require(render['checkpoint'] == run['checkpoint'] and render['config_sha256'] == run['config_sha256'] and
            render['manifest_sha256'] == metadata['dataset']['manifest_sha256'] and
            render['source_sha256'] == metadata['source_hashes'], 'Render checkpoint/source/data differs')
    require(render['moment_launch_binding'] == prepare.launch_binding(name, metadata, seed0_hash) and
            render['entrypoint_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/run.py')] and
            render['evaluator_sha256'] == metadata['inputs_sha256'][str(ROOT / 'deployment/evaluate.py')], 'Render entry/evaluator binding differs')
    evaluation = read(report / 'evaluation_receipt.json', hashes)
    require(evaluation['schema'] == 'moment_training.evaluation.v1' and evaluation['name'] == name and
            evaluation['mode'] == prepare.MODES[role] and evaluation['exit_code'] == 0, 'No successful actual evaluator receipt')
    require(evaluation['evaluator_sha256'] == render['evaluator_sha256'] and
            evaluation['render_receipt_sha256'] == prepare.sha(render_path), 'Evaluation rendered-input/source binding differs')
    for key, filename in (('metrics_sha256', 'metrics.json'), ('per_view_sha256', 'metrics_per_view.json'),
                          ('evaluate_log_sha256', 'evaluate.log.gz')):
        require(evaluation[key] == prepare.sha(report / filename), f'Evaluation output/log differs: {filename}')
        hashes[str((report / filename).resolve())] = evaluation[key]
    directory = Path(run['evaluation_path']).resolve()
    command = evaluation['command']
    expected = ['-B', '-u', 'deployment/evaluate.py', '--renders', str(directory / 'renders'), '--gt', str(directory / 'gt'),
                '--thermal', str(directory / 'thermal'), '--out', str(report / 'metrics.json'), '--device', 'cuda']
    require(len(command) == len(expected) + 1 and command[1:] == expected, 'Unexpected actual evaluator command')
    return render, {'evaluation_receipt': evaluation, 'lpips_cpu_recomputed': False,
                    'lpips_scope': 'Frozen evaluator actual exit0/command/log/output bound to the checkpoint-specific unchanged render receipt; CPU does not recompute neural LPIPS'}


def cpu_region_functions():
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation, sobel
    path = ROOT / 'deployment/evaluate.py'
    names = {'read_rgb', 'region_masks', 'region_error', 'gradient_error'}
    parsed = ast.parse(path.read_text(encoding='utf-8'))
    selected = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in selected} == names, 'Frozen evaluator functions missing')
    namespace = {'np': np, 'math': math, 'Path': Path, 'Image': Image, 'binary_dilation': binary_dilation, 'sobel': sobel}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def verify_png_metrics(name, run, metric, views, metadata, hashes, render_receipt=None):
    import numpy as np
    functions = cpu_region_functions()
    evaluation = Path(run['evaluation_path']).resolve()
    require(evaluation == Path(run['model_path']).resolve() / 'evaluation', 'Unrelated evaluation path')
    require(all(Path(metric['inputs'][kind]).resolve() == evaluation / kind for kind in ('renders', 'gt', 'thermal')),
            'Metrics use unrelated PNG inputs')
    if render_receipt:
        require(Path(render_receipt['evaluation_path']).resolve() == evaluation, 'Render evaluation path differs')
    manifest = prepare.read_json(metadata['dataset']['manifest_path'])
    gt_digest, ir_digest = hashlib.sha256(), hashlib.sha256()
    actual_hashes = {kind: {} for kind in ('renders', 'gt', 'thermal')}
    psnr_differences = []
    for index, filename in enumerate(FRAMES):
        arrays = {}
        for kind in actual_hashes:
            path = evaluation / kind / filename
            digest = prepare.sha(path)
            hashes[str(path)] = digest
            actual_hashes[kind][filename] = digest
            arrays[kind] = functions['read_rgb'](path)
            require(arrays[kind].shape == (240, 320, 3), 'Actual PNG resolution differs')
        frame = manifest['test'][index]
        source_gt = (Path(metadata['dataset']['path']) / 'rgb' / frame['rgb']).resolve()
        source_ir = (Path(metadata['dataset']['thermal_root']) / frame['thermal']).resolve()
        require(actual_hashes['gt'][filename] == metadata['dataset_image_sha256'][str(source_gt)] and
                actual_hashes['thermal'][filename] == metadata['dataset_image_sha256'][str(source_ir)],
                'Copied GT/IR bytes differ from registered manifest targets')
        pred, gt, thermal = [arrays[kind] for kind in ('renders', 'gt', 'thermal')]
        gt_digest.update(filename.encode()); gt_digest.update(gt.tobytes())
        ir_digest.update(filename.encode()); ir_digest.update(thermal.tobytes())
        expected_regions = {key: functions['region_error'](pred, gt, mask) for key, mask in functions['region_masks'](gt, thermal).items()}
        expected_regions['full_gradient'] = functions['gradient_error'](pred, gt, np.ones(gt.shape[:2], bool))
        for region, expected in expected_regions.items():
            actual = views[filename]['full_gradient'] if region == 'full_gradient' else views[filename]['regions'][region]
            for key, value in expected.items():
                actual_value = compare.number(actual[key], f'{name}/{filename}/{region}/{key}', optional=True, allow_infinite=True)
                if value is None or math.isinf(value):
                    require(actual_value == value, 'Empty/perfect region statistic differs')
                else:
                    compare.assert_close(actual_value, value, f'{name}/{filename}/{region}/{key}')
        mse64 = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
        cpu_psnr = -10 * math.log10(mse64) if mse64 else math.inf
        reported = compare.number(views[filename]['full']['PSNR'], 'Per-view PSNR', allow_infinite=True)
        if math.isfinite(cpu_psnr) and math.isfinite(reported):
            delta = reported - cpu_psnr
            require(abs(delta) <= 1e-4, 'Actual PNG PSNR inconsistent beyond float32 reduction allowance')
            psnr_differences.append(delta)
        else:
            require(cpu_psnr == reported, 'Perfect-image PSNR differs')
    require(metric['gt_sha256'] == gt_digest.hexdigest() and metric['thermal_sha256'] == ir_digest.hexdigest(),
            'Decoded actual target hashes differ from evaluator')
    if render_receipt:
        require(actual_hashes == render_receipt['file_sha256'], 'Actual RGB/GT/IR PNG identities differ from render receipt')
    for key in ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX'):
        values = [compare.number(views[filename]['full'][key], key) for filename in FRAMES]
        expected = float(np.array(values, dtype=np.float32).mean())
        require(math.isclose(compare.number(metric['full'][key], key), expected, rel_tol=1e-6, abs_tol=1e-8),
                'Summary differs from per-frame float32 reduction')
    return {'all92_actual_pngs_and_manifest_target_bytes_verified': True, 'all_fixed_region_sufficient_statistics_recomputed': True,
            'actual_rgb_render_sha256': actual_hashes['renders'], 'gt_sha256': gt_digest.hexdigest(), 'thermal_sha256': ir_digest.hexdigest(),
            'cpu_float64_psnr_minus_reported_scope': 'Stored differences below are reported-minus-CPU; allowance1e-4dB audits float32 numerical implementation, never changes the exact0.1 quality gate',
            'reported_minus_cpu_psnr_min': min(psnr_differences) if psnr_differences else None,
            'reported_minus_cpu_psnr_max': max(psnr_differences) if psnr_differences else None,
            'lpips_and_ssim_cpu_recomputed': False}


def check_stage(stage):
    import yaml
    require(stage in ('seed0', 'seed1'), 'Unknown phase08 stage')
    seed = int(stage[-1])
    base = {'stage': stage, 'protocol_path': str(prepare.PROTOCOL), 'checker_sha256': prepare.sha(__file__),
            'official_test_used': False, 'DTG_win_claimed': False, 'overall_method_success_claimed': False,
            'algorithm_auto_launch': False, 'gpu_used': False,
            'time_block_ci_scope': 'Within each fixed training seed: contiguous4 evaluated-frame blocks,2000 paired bootstrap draws,seed20261114; no seed CI and no extra gate',
            'quality_gate_arithmetic': 'Direct strict primary < all3; PSNR candidate-reference >= -0.1; VGG candidate-reference <=0; no epsilon/rounding',
            'recovery_scope': 'Same-run technical recovery is not warm initialization; immutable chain validation is required separately from candidate quality'}
    hashes = {str(Path(__file__).resolve()): base['checker_sha256']}
    try:
        if not prepare.METADATA.is_file() or not prepare.GATE.is_file():
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': [str(path) for path in (prepare.METADATA, prepare.GATE) if not path.is_file()],
                    'eligible_for_next_preregistered_stage': False, 'candidate_quality_gates_evaluated': False,
                    'passing_candidates': [], 'performance_metrics_read': False}
        metadata = prepare.verify_metadata()
        base['metadata_sha256'] = prepare.sha(prepare.METADATA)
        prepare.merge_hashes(hashes, metadata['inputs_sha256'])
        prepare.merge_hashes(hashes, metadata['dataset_image_sha256'])
        hashes[str(prepare.METADATA)] = base['metadata_sha256']
        candidates, prior_result, seed0_hash = prepare.CANDIDATES, None, None
        if seed == 1:
            prior_result = check_stage('seed0')
            base['seed0_result'] = prior_result
            if prior_result['status'] != 'eligible':
                return {**base, 'status': prior_result['status'], 'rejection_scope': 'seed0_prerequisite',
                        'passing_candidates': [], 'eligible_for_next_preregistered_stage': False,
                        'candidate_quality_gates_evaluated': False, 'performance_metrics_read': False}
            require(prepare.SEED0_DECISION.is_file(), 'Missing frozen seed0 decision')
            recorded = read(prepare.SEED0_DECISION, hashes)
            for key in ('stage', 'status', 'passing_candidates', 'per_candidate', 'input_sha256', 'metadata_sha256', 'checker_sha256'):
                require(recorded[key] == prior_result[key], f'Seed0 decision changed at {key}')
            candidates = tuple(prior_result['passing_candidates'])
            seed0_hash = prepare.sha(prepare.SEED0_DECISION)
            prepare.merge_hashes(hashes, prior_result['input_sha256'])
        names = required_names(seed, candidates)
        base['required_runs'] = names
        runs, missing = discover(names, hashes)
        if missing:
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': missing, 'passing_candidates': [],
                    'per_candidate': {}, 'eligible_for_next_preregistered_stage': False,
                    'candidate_quality_gates_evaluated': False, 'performance_metrics_read': False, 'input_sha256': hashes}
        configs, records, artifacts, audits = {}, {}, {}, {}
        for name in names:
            path = ROOT / 'configs' / (name + '.yaml')
            configs[name] = yaml.safe_load(path.read_text(encoding='utf-8'))
            hashes[str(path)] = prepare.sha(path)
        template = configs[f'val_ir_s{seed}']
        prepare.validate_base(seed, template)
        for name in names:
            run = runs[name]
            artifacts[name] = verify_checkpoint_lfs(name, run, hashes)
            render_receipt = None
            if name.startswith('val_moment_'):
                prepare.validate_config(name, configs[name], template)
                audits[name] = verify_moment_run(name, run, configs[name], metadata, seed0_hash, hashes)
                render_receipt, artifacts[name]['evaluation_provenance'] = verify_render_and_evaluation_receipts(name, run, metadata, seed0_hash, hashes)
            elif name.startswith(('val_ir_', 'val_uniform_')):
                prior.validate_config(name, configs[name], template)
                artifacts[name]['legacy_provenance'] = prior.validate_run_metadata(name, run, configs[name], hashes)
            else:
                config = configs[name]
                require(config['GLOBAL']['RANDOM_SEED'] == seed and config['TRAINING']['MODEL_NAME'] == name and
                        config['TRAINING']['THERMAL_WEIGHT'] == 0 and run['thermal_weight'] == 0 and
                        run['config_sha256'] == prepare.sha(ROOT / 'configs' / (name + '.yaml')), 'RGB reference identity differs')
                artifacts[name]['reference_scope'] = 'Existing same-seed RGB descriptive reference; no extra quality gate or claim of source equality to phase08'
            report = ROOT / 'reports' / name
            metric, views = read(report / 'metrics.json', hashes), read(report / 'metrics_per_view.json', hashes)
            require(metric['frames'] == 92 and sorted(views) == FRAMES and metric['protocol']['lpips_skipped'] is False,
                    'Incomplete PNG evaluation or skipped LPIPS')
            scalar_metrics(metric)
            compare.validate_run(name, metric, views)
            artifacts[name]['actual_png_validation'] = verify_png_metrics(name, run, metric, views, metadata, hashes, render_receipt)
            records[name] = {'seed': seed, 'metrics': metric, 'per_view_path': str(report / 'metrics_per_view.json'), 'per_view': views}
        comparisons = {role: compare.make_comparison({name: (row['metrics'], row['per_view']) for name, row in records.items()},
                       f'val_moment_joint_s{seed}' if role == 'joint_control' else f'val_{role}_s{seed}',
                       block_size=4, repetitions=2000, seed=20261114) for role in ('ir', 'uniform', 'joint_control')}
        decision = decide(seed, candidates, records)
        prepare.verify_hashes(hashes)
        require('torch' not in sys.modules, 'CPU checker imported Torch')
        if seed:
            decision['closed_candidates'] = [role for role in prepare.CANDIDATES if role not in decision['passing_candidates']]
        return {**base, **decision, 'all_inputs_unchanged_after_check': True, 'performance_metrics_read': True,
                'input_sha256': hashes, 'provenance_by_run': artifacts, 'moment_audits': audits,
                'metrics_by_run': {name: {'summary': row['metrics'], 'per_view_path': row['per_view_path']} for name, row in records.items()},
                'comparisons': comparisons, 'torch_imported': False,
                'next_stage_if_eligible': 'repeat all passing formulas unchanged at seed1' if seed == 0 else 'separately preregister a fair full benchmark; no automatic official-test launch'}
    except (ValueError, KeyError, TypeError, OSError, AssertionError, subprocess.CalledProcessError) as error:
        return {**base, 'status': 'rejected', 'rejection_scope': 'metadata_or_artifact_eligibility',
                'validation_error': {'type': type(error).__name__, 'message': str(error)},
                'candidate_quality_gates_evaluated': False, 'passing_candidates': [],
                'eligible_for_next_preregistered_stage': False, 'input_sha256': hashes}


def self_test():
    def metric(primary=1., psnr=0., vgg=.25):
        return {'regions': {REGION: {'gradient_MAE': primary}}, 'full': {'PSNR': psnr, 'LPIPS_VGG': vgg}}
    checks = []
    records = {name: {'seed': 0, 'metrics': metric(.8 if name.startswith('val_moment_') and 'joint' not in name else 1.,
                -.1 if name.startswith('val_moment_') and 'joint' not in name else 0.)} for name in required_names(0, prepare.CANDIDATES)}
    result = decide(0, prepare.CANDIDATES, records)
    require(result['passing_candidates'] == list(prepare.CANDIDATES), 'Must retain both passing candidates at exact boundaries')
    checks.append('both_candidates_kept_at_allowed_boundaries')
    for missing in ('val_moment_sumsq_s0', 'val_moment_noncancel_s0'):
        fixture = copy.deepcopy(records); fixture.pop(missing)
        result = decide(0, prepare.CANDIDATES, fixture)
        require(result['status'] == 'pending' and not result['per_candidate'] and not result['passing_candidates'], 'Partial seed0 decision')
        checks.append('missing_' + missing + '_pending_without_selection')
    for label, reference, field, value in (
        ('ir_primary_equal', 'ir', 'primary', .8), ('uniform_primary_equal', 'uniform', 'primary', .8),
        ('joint_primary_equal', 'joint', 'primary', .8),
        ('ir_psnr_fail', 'ir', 'PSNR', math.nextafter(0., math.inf)),
        ('joint_psnr_fail', 'joint', 'PSNR', math.nextafter(0., math.inf)),
        ('ir_vgg_fail', 'ir', 'LPIPS_VGG', math.nextafter(.25, -math.inf)),
        ('joint_vgg_fail', 'joint', 'LPIPS_VGG', math.nextafter(.25, -math.inf))):
        fixture = copy.deepcopy(records)
        name = 'val_moment_joint_s0' if reference == 'joint' else f'val_{reference}_s0'
        if field == 'primary': fixture[name]['metrics']['regions'][REGION]['gradient_MAE'] = value
        elif field == 'PSNR':
            # Set candidate directly below the representable -.1 boundary; subnormal
            # shifts of a zero reference would disappear under subtraction rounding.
            fixture['val_moment_sumsq_s0']['metrics']['full']['PSNR'] = math.nextafter(-.1, -math.inf)
        else: fixture[name]['metrics']['full'][field] = value
        result = decide(0, prepare.CANDIDATES, fixture)
        require('sumsq' in result['closed_candidates'], 'Failed gate accepted: ' + label)
        checks.append(label)
    fixture = copy.deepcopy(records)
    fixture['val_moment_sumsq_s0']['metrics']['full']['LPIPS_VGG'] = .3
    require(decide(0, prepare.CANDIDATES, fixture)['passing_candidates'] == ['noncancel'], 'Failed mode rescued or passing mode dropped')
    checks.append('one_failure_does_not_drop_other_formula')
    wrong = copy.deepcopy(records); wrong['val_moment_sumsq_s0']['seed'] = 1
    try: decide(0, prepare.CANDIDATES, wrong)
    except ValueError: checks.append('wrong_seed_rejected')
    else: raise AssertionError('Wrong seed accepted')
    try: decide(0, ('sumsq',), {name: row for name, row in records.items() if 'noncancel' not in name})
    except ValueError: checks.append('seed0_cannot_remove_second_candidate')
    else: raise AssertionError('Seed0 selected one candidate')
    seed1 = {name: {'seed': 1, 'metrics': metric(.8 if name == 'val_moment_noncancel_s1' else 1.)}
             for name in required_names(1, ('noncancel',))}
    require(decide(1, ('noncancel',), seed1)['passing_candidates'] == ['noncancel'], 'Conditional seed1 candidate set differs')
    checks.append('seed1_only_prior_passing_set')
    for reference in ('ir', 'control'):
        ir = metric(1., 1.2 if reference == 'ir' else 1., .25)
        control = metric(1., 1.2 if reference == 'control' else 1., .25)
        gates = seven_gates(metric(.8, 1., .25), ir, metric(), control)['seven_gates']
        expected_key = 'psnr_minus_' + reference + '_at_least_negative_0_1'
        require([key for key, passed in gates.items() if not passed] == [expected_key], 'PSNR reference isolation failed')
        checks.append('independent_' + reference + '_psnr_gate')
    boundary = seven_gates(metric(.8, 30., .25), metric(1., 30.1, .25), metric(), metric(1., 30., .25))
    require(boundary['seven_gates']['psnr_minus_ir_at_least_negative_0_1'] is False,
            'Rounded-looking boundary must retain actual candidate-minus-reference arithmetic')
    checks.append('unrounded_30_minus_30point1_subtraction_order')
    checks.extend(artifact_self_test())
    require('torch' not in sys.modules, 'Self-test imported Torch')
    return {'cpu_self_test_passed': True, 'checks': checks, 'synthetic_only': True,
            'real_quality_or_gpu_used': False, 'scientific_outputs_written': False, 'torch_imported': False,
            'script_sha256': prepare.sha(__file__)}


def artifact_self_test():
    """Small in-memory/temporary evidence; never touches real run artifacts."""
    import moment_run_lineage as lineage
    checks = []
    name = 'val_moment_sumsq_s0'
    metadata = {'operator_gate_sha256': 'a' * 64, 'operator_gate_bindings': {'fake': 'b' * 64},
                'protocol_sha256': 'c' * 64, 'dataset': {'manifest_sha256': 'd' * 64},
                'runs': {name: {'config_sha256': 'e' * 64}},
                'source_hashes': {path: 'f' * 64 for path in
                    ('src/Methods/FasterGS4D/MomentTraining.py', 'src/Methods/FasterGS4D/Trainer.py')}}
    def step(index):
        return {'iteration': index, 'phase_order': ['rgb', 'ir', 'rgb', 'rgb', 'rgb'],
                'rgb_frame_indices': [0, 1, 2, 3], 'thermal_frame_indices': [0], 'ir_loss_coefficients': [.1],
                'updated_groups': list(GROUPS), 'skipped_groups': [], 'hooks_removed': True}
    audit = {'schema': 'moment_training.audit.v1', 'complete': True, 'mode': 'sumsq', 'batch_size': 4,
             'thermal_weight': .1, 'completed_steps': 30000, 'last_completed_iteration': 29999,
             'phase_counts': {'rgb': 120000, 'ir': 30000}, 'rgb_view_observations': 120000, 'ir_view_observations': 30000,
             'thermal_loss_coefficient_sum': 2999.999999998367, 'native_total_gradient_not_replaced': True,
             'hooks_removed_after_every_step': True, 'failures': [],
             'updated_group_counts': dict.fromkeys(GROUPS, 30000), 'skipped_group_counts': dict.fromkeys(GROUPS, 0),
             'per_group_hook_calls': {group: {'rgb': 120000, 'ir': 30000} for group in prepare.SHARED},
             'first_eight_steps': [step(index) for index in range(8)], 'last_step': step(29999),
             'runtime_verifications': [{'pid': 123, 'completed_steps': 0}],
             'identity': {'numerical_gate_path': str(prepare.OPERATOR_GATE), 'numerical_gate_sha256': 'a' * 64,
                          'bound_file_sha256': {'fake': 'b' * 64}, 'backend_metadata': {'fixture': True},
                          'config_sha256': 'e' * 64, 'manifest_sha256': 'd' * 64, 'protocol08_sha256': 'c' * 64,
                          'implementation_sha256': {str((ROOT / path).resolve()): digest for path, digest in metadata['source_hashes'].items()}}}
    previous_read = prepare.read_json
    try:
        prepare.read_json = lambda _: {'gpu': {'backend': {'fixture': True}}}
        validate_audit(name, audit, metadata)
        checks.append('synthetic_audit_full_schedule_and_counts')
        for label, mutate in (
            ('audit_mode', lambda value: value.update(mode='joint_control')),
            ('ir_count', lambda value: value.update(ir_view_observations=120000)),
            ('ir_weight', lambda value: value['first_eight_steps'][0].update(ir_loss_coefficients=[.025])),
            ('backward_order', lambda value: value['first_eight_steps'][0].update(phase_order=['rgb'] * 4 + ['ir'])),
            ('update_skip_accounting', lambda value: value['skipped_group_counts'].update(spatial_means=1)),
            ('audit_backend', lambda value: value['identity'].update(backend_metadata={'wrong': True}))):
            bad = copy.deepcopy(audit); mutate(bad)
            try: validate_audit(name, bad, metadata)
            except ValueError: checks.append('reject_' + label)
            else: raise AssertionError(label)
    finally:
        prepare.read_json = previous_read
    original_root, original_lineage_root = globals()['ROOT'], lineage.ROOT
    try:
        with tempfile.TemporaryDirectory(prefix='moment_lineage_checker_') as temporary:
            globals()['ROOT'] = lineage.ROOT = Path(temporary)
            report = Path(temporary) / 'reports' / name
            (report / 'launches').mkdir(parents=True)
            common = {'moment_mode': 'sumsq', 'config_sha256': 'a' * 64, 'source_hashes': {'fake': 'b' * 64},
                      'entrypoint_sha256': 'c' * 64, 'moment_launch_binding': {'fixture': True}, 'resume': None}
            def record(identifier, payload):
                path = report / 'launches' / (identifier + '.json')
                path.write_text(json.dumps(payload), encoding='utf-8')
                return {'path': str(path), 'sha256': prepare.sha(path)}
            root_id, next_id = 'a' * 32, 'b' * 32
            payload = dict(common, moment_lineage={'schema': 'moment_training.lineage.v1', 'launch_id': root_id,
                'root_id': root_id, 'initialization': 'dataset', 'start_iteration': 0,
                'parent_record': None, 'resume_checkpoint': None})
            parent = record(root_id, payload)
            launch = dict(payload, immutable_record=parent)
            run = {'resume_iteration': 0, 'resumed_from': None,
                   'moment_initialization': lineage.verify_lineage(parent, report, common)}
            require(verify_initialization_chain(name, run, launch, {}, {})['root_from_dataset'], 'Fresh lineage rejected')
            checks.append('fresh_immutable_dataset_root')
            snapshot = Path(temporary) / 'output/run/checkpoints/recovery_00000005.resume'
            snapshot.parent.mkdir(parents=True)
            snapshot.write_bytes(b'synthetic-not-a-model')
            resumed = dict(common, resume=str(snapshot), moment_lineage={'schema': 'moment_training.lineage.v1',
                'launch_id': next_id, 'root_id': root_id, 'initialization': 'resume', 'start_iteration': 5,
                'parent_record': parent, 'resume_checkpoint': {'path': str(snapshot), 'bytes': snapshot.stat().st_size,
                    'sha256': prepare.sha(snapshot), 'next_iteration': 5}})
            current = record(next_id, resumed)
            launch = dict(resumed, immutable_record=current)
            run = {'resume_iteration': 5, 'resumed_from': str(snapshot),
                   'moment_initialization': lineage.verify_lineage(current, report, common)}
            require(verify_initialization_chain(name, run, launch, {}, {})['resume_segment_count'] == 1, 'Technical recovery rejected')
            checks.append('technical_resume_keeps_dataset_root')
            snapshot.write_bytes(b'corrupted')
            try: verify_initialization_chain(name, run, launch, {}, {})
            except ValueError: checks.append('changed_resume_bytes_rejected')
            else: raise AssertionError('Changed resume accepted')
    finally:
        globals()['ROOT'], lineage.ROOT = original_root, original_lineage_root
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('seed0', 'seed1'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return
    if args.stage is None or args.out is None:
        parser.error('--stage and --out are required outside --self-test')
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Output must be a new file under reports')
    result = check_stage(args.stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({'status': result['status'], 'stage': args.stage, 'passing_candidates': result['passing_candidates'],
                      'eligible_for_next_preregistered_stage': result['eligible_for_next_preregistered_stage'],
                      'out': str(out)}, indent=2))


if __name__ == '__main__':
    main()
