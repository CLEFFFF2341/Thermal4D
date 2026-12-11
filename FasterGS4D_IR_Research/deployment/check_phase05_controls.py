"""CPU-only eligibility checks for the frozen phase-05 seeds/repeat stages.

Never launches training, chooses a new algorithm, pools seed confidence intervals,
or declares DTG/test success. --self-test uses only in-memory synthetic records.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from compare_results import make_comparison, validate_pair, REGION

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'reports/PROTOCOL_05_IR_BATCH.md'
SEEDS = (0, 1)
ROLES = {'ir': ('first', 'none'), 'uniform': ('first', 'uniform'),
         'irbatch': ('paired', 'none'), 'irrepeat': ('repeat_first', 'none')}
LEGACY = 'val_ir_s0'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def expected_names(stage):
    require(stage in ('seeds', 'repeat'), 'Unknown stage')
    roles = ('ir', 'uniform', 'irbatch') + (('irrepeat',) if stage == 'repeat' else ())
    return [f'val_{role}_s{seed}' for seed in SEEDS for role in roles]


def identity(name):
    match = re.fullmatch(r'val_(ir|uniform|irbatch|irrepeat)_s([01])', name)
    require(match is not None, f'Unregistered run name: {name}')
    return match[1], int(match[2])


def canonical_config(config):
    value = copy.deepcopy(config)
    value['GLOBAL'].pop('RANDOM_SEED')
    training = value['TRAINING']
    for key in ('MODEL_NAME', 'GUIDANCE_MODE'):
        training.pop(key)
    training.pop('THERMAL_BATCH_MODE', None)
    return value


def validate_config(name, config, reference):
    role, seed = identity(name)
    training = config['TRAINING']
    require(config['GLOBAL']['RANDOM_SEED'] == seed, f'{name}: wrong config seed')
    require(training['MODEL_NAME'] == name, f'{name}: wrong model name')
    require((training.get('THERMAL_BATCH_MODE', 'first'), training['GUIDANCE_MODE']) == ROLES[role], f'{name}: wrong registered mode')
    require(canonical_config(config) == canonical_config(reference), f'{name}: unregistered configuration difference')
    require(training['NUM_ITERATIONS'] == 30000 and training['BATCH_SIZE'] == 4, f'{name}: wrong training budget')
    require(training['THERMAL_WEIGHT'] == .1 and training['MAX_GAUSSIANS'] == 1500000, f'{name}: wrong weight/cap')
    require(training['LOSS'] == {'LAMBDA_L1': .8, 'LAMBDA_DSSIM': .2}, f'{name}: changed RGB loss')
    require(training['LOAD_CHECKPOINT'] is None and training['RUN_VALIDATION'] is False, f'{name}: online validation or non-scratch config')
    require(config['DATASET']['IMAGE_SCALE_FACTOR'] == 1., f'{name}: changed image scale')


def validate_audit(name, audit):
    role, _ = identity(name)
    require(role in ('irbatch', 'irrepeat'), 'Batch audit requested for an unsupported role')
    mode = ROLES[role][0]
    require(audit['mode'] == mode and audit['batch_size'] == 4 and audit['thermal_weight'] == .1, f'{name}: audit mode/weight differs')
    require(audit['steps'] == 30000, f'{name}: incomplete thermal audit')
    require(audit['rgb_view_observations'] == audit['ir_view_observations'] == 120000, f'{name}: wrong observation count')
    # The cumulative .1 is accumulated in binary64 30,000 times by Trainer.
    # Bound only that recorded numerical accumulator; per-step .1 stays exact.
    require(math.isfinite(audit['thermal_loss_coefficient_sum']) and abs(audit['thermal_loss_coefficient_sum'] - 3000.) <= 1e-7,
            f'{name}: cumulative IR coefficient differs from 30k times .1')
    require(0 <= audit['max_step_coefficient_error'] <= 1e-12, f'{name}: per-step coefficient error')
    steps = audit['first_eight_steps']
    require(len(steps) == 8 and [item['iteration'] for item in steps] == list(range(8)), f'{name}: missing first-eight-step audit')
    for item in steps:
        rgb = item['rgb_frame_indices']
        require(len(rgb) == 4 and all(type(index) is int and 0 <= index < 644 for index in rgb), f'{name}: invalid optimization indices')
        expected = rgb if mode == 'paired' else [rgb[0]] * 4
        require(item['thermal_frame_indices'] == expected, f'{name}: incorrect thermal pairing')
        require(item['ir_loss_coefficients'] == [.025] * 4 and sum(item['ir_loss_coefficients']) == .1, f'{name}: wrong individual IR weights')


def scalar_metrics(metric):
    values = {'primary': metric['regions'][REGION]['gradient_MAE'],
              'PSNR': metric['full']['PSNR'], 'LPIPS_VGG': metric['full']['LPIPS_VGG']}
    require(all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in values.values()),
            'All three gate metrics must be present and finite')
    return values


def stage_decision(stage, records):
    names = expected_names(stage)
    for name, record in records.items():
        require(name in names and record['seed'] == identity(name)[1], f'{name}: wrong seed/run mapping')
    missing = [name for name in names if name not in records]
    if missing:
        return {'status': 'pending', 'missing_runs': missing, 'per_seed': {},
                'eligible_for_next_preregistered_stage': False}
    per_seed = {}
    for seed in SEEDS:
        paired, ir, uniform = [scalar_metrics(records[f'val_{role}_s{seed}']['metrics']) for role in ('irbatch', 'ir', 'uniform')]
        delta_psnr = paired['PSNR'] - ir['PSNR']
        gates = {'primary_better_than_ir': paired['primary'] < ir['primary'],
            'primary_better_than_uniform': paired['primary'] < uniform['primary'],
            'full_psnr_drop_no_more_than_0_1_db': delta_psnr >= -.1,
            'full_vgg_not_worse_than_ir': paired['LPIPS_VGG'] <= ir['LPIPS_VGG']}
        item = {'seed': seed, 'original_four_gates': gates, 'original_four_gates_passed': all(gates.values()),
                'unrounded_metrics': {'paired': paired, 'ir': ir, 'uniform': uniform},
                'paired_minus_ir_psnr': delta_psnr, 'paired_minus_ir_vgg': paired['LPIPS_VGG'] - ir['LPIPS_VGG']}
        if stage == 'repeat':
            repeated = scalar_metrics(records[f'val_irrepeat_s{seed}']['metrics'])
            extra = {'primary_better_than_repeat_first': paired['primary'] < repeated['primary'],
                'full_psnr_at_least_repeat_first_minus_0_1_db': paired['PSNR'] >= repeated['PSNR'] - .1,
                'full_vgg_not_worse_than_repeat_first': paired['LPIPS_VGG'] <= repeated['LPIPS_VGG']}
            item.update(repeat_first_gates=extra, repeat_first_gates_passed=all(extra.values()))
            item['unrounded_metrics']['repeat_first'] = repeated
        per_seed[str(seed)] = item
    original = all(item['original_four_gates_passed'] for item in per_seed.values())
    eligible = original and (stage == 'seeds' or all(item['repeat_first_gates_passed'] for item in per_seed.values()))
    return {'status': 'eligible' if eligible else 'rejected', 'missing_runs': [], 'per_seed': per_seed,
            'both_seed_original_gates_passed': original,
            'eligible_for_next_preregistered_stage': eligible,
            'next_stage_if_eligible': 'repeat_first controls for seeds 0 and 1' if stage == 'seeds'
                else 'separately preregister the frozen wrong-time-pairing ablation before training',
            'psnr_arithmetic': 'Original four gates retain select_candidates.py: paired-minus-IR >= -0.1; repeat gate follows protocol literally: paired >= repeat-0.1; no epsilon or rounding',
            'official_test_eligibility': False, 'overall_method_success_claimed': False,
            'algorithm_auto_launch': False, 'DTG_win_claimed': False}


def read_json(path, hashes):
    raw = path.read_bytes()
    hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def discover(stage, hashes):
    """Check all terminal artifacts before reading any performance metrics."""
    runs, missing = {}, []
    for name in expected_names(stage):
        role, seed = identity(name)
        report = ROOT / 'reports' / name
        files = [ROOT / 'configs' / f'{name}.yaml', report / 'run.json', report / 'metrics.json', report / 'metrics_per_view.json']
        if name != LEGACY:
            files.append(report / 'launch.json')
        if role in ('irbatch', 'irrepeat'):
            files.append(report / 'thermal_batch_audit.json')
        missing.extend(str(path) for path in files if not path.is_file())
        run_path = report / 'run.json'
        if not run_path.is_file():
            continue
        run = read_json(run_path, hashes)
        require(run['name'] == name and run['seed'] == seed, f'{name}: wrong run metadata identity/seed')
        require(run['train_views'] == 644 and run['eval_views'] == 92, f'{name}: wrong split')
        require(run['iterations'] <= 30000, f'{name}: exceeded registered training budget')
        if run['iterations'] != 30000 or run.get('rendered_views') != 92 or run.get('parameters_finite') is not True:
            missing.append(f'{name}: terminal30k / complete92 rendering / finite-parameter confirmation pending')
        runs[name] = run
    return runs, missing


def verify_target_images(metric, names, evaluation, hashes):
    # Match evaluate.read_rgb and its hash convention without importing that GPU-capable module.
    import numpy as np
    from PIL import Image
    digests = {}
    for kind, key in (('gt', 'gt_sha256'), ('thermal', 'thermal_sha256')):
        path = evaluation / kind
        require(Path(metric['inputs'][kind]).resolve() == path.resolve(), f'Wrong {kind} evaluation path')
        require(sorted(p.name for p in path.glob('*.png')) == names, f'Incomplete/extra {kind} images')
        digest = hashlib.sha256()
        for name in names:
            image_path = path / name
            raw = image_path.read_bytes()
            hashes[str(image_path.resolve())] = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as opened:
                require(opened.mode in ('RGB', 'RGBA'), 'Unexpected evaluation image format')
                array = np.asarray(opened, dtype=np.float32)[..., :3] / 255.
            require(array.shape == (240, 320, 3), 'Wrong evaluation resolution')
            digest.update(name.encode())
            digest.update(array.tobytes())
        digests[key] = digest.hexdigest()
        require(digests[key] == metric[key], f'Actual {kind} target hash differs from evaluation summary')
    return digests


def validate_run_metadata(name, run, config, hashes):
    role, seed = identity(name)
    config_path = ROOT / 'configs' / f'{name}.yaml'
    require(run['config_sha256'] == sha256(config_path), f'{name}: changed configuration hash')
    require(run['thermal_weight'] == .1 and run['guidance_mode'] == ROLES[role][1], f'{name}: run mode mismatch')
    require(0 < run['gaussians'] <= 1500000, f'{name}: invalid Gaussian count/cap')
    require(run['seed'] == config['GLOBAL']['RANDOM_SEED'] == seed, f'{name}: seed mismatch')
    model = Path(run['model_path']).resolve()
    checkpoint = Path(run['checkpoint']['path']).resolve()
    require(model.is_relative_to(ROOT / 'output') and checkpoint == model / 'checkpoints/final.pt', f'{name}: not the final model')
    require(checkpoint.is_file() and checkpoint.stat().st_size == run['checkpoint']['bytes'], f'{name}: checkpoint missing or truncated')
    actual = sha256(checkpoint)
    require(actual == run['checkpoint']['sha256'], f'{name}: checkpoint hash mismatch')
    hashes[str(checkpoint)] = actual
    if name == LEGACY:
        limitation = ('Legacy val_ir_s0 has no launch.json, launch-source hashes, source-change check, config_unchanged flag, '
                      'or explicit resume fields. Its final30k metadata, current config hash, checkpoint hash and92 evaluation '
                      'are checked; full source constancy and no-resume history cannot be reconstructed from those missing fields.')
        # Do not turn a present, explicitly failed legacy field into a missing-field exemption.
        require(run.get('config_unchanged', True) is True and run.get('sources_changed_during_run', []) == [], f'{name}: explicit provenance failure')
        require(run.get('resumed_from') is None and run.get('resume_iteration', 0) == 0,
                f'{name}: recorded legacy recovery requires a separate complete-chain provenance audit not implemented by this checker')
        return {'legacy_provenance_limitation': limitation, 'source_constancy_verified': False,
                'first_mode_ir_observations_inferred_from_config_not_instrumented': 30000}
    launch = read_json(ROOT / 'reports' / name / 'launch.json', hashes)
    require(run['config_unchanged'] is True and run['sources_changed_during_run'] == [], f'{name}: config/source changed during training')
    require(run['resumed_from'] is None and run['resume_iteration'] == 0 and launch['resume'] is None,
            f'{name}: recorded recovery requires a separate complete-chain provenance audit not implemented by this checker')
    require(launch['git_commit'] == run['git_commit'] and launch['config_sha256'] == run['config_sha256'], f'{name}: launch/run identity differs')
    sources = run['source_hashes_at_launch']
    require(sources == launch['source_hashes'] and bool(sources), f'{name}: launch/run source maps differ')
    require(all(re.fullmatch(r'[0-9a-f]{64}', value) for value in sources.values()), f'{name}: malformed source hash')
    return {'legacy_provenance_limitation': None, 'source_constancy_verified': 'recorded launch/run assertions; not equality to current working tree',
            'launch_source_file_count': len(sources), 'git_commit': run['git_commit'], 'git_dirty_at_launch': launch['git_dirty'],
            'first_mode_ir_observations_inferred_from_config_not_instrumented': 30000 if role in ('ir', 'uniform') else None}


def check_stage(stage):
    import yaml
    hashes = {str(PROTOCOL): sha256(PROTOCOL), str(Path(__file__).resolve()): sha256(Path(__file__)),
              str(ROOT / 'deployment/compare_results.py'): sha256(ROOT / 'deployment/compare_results.py')}
    base = {'stage': stage, 'required_runs': expected_names(stage), 'protocol_path': str(PROTOCOL),
        'protocol_sha256': hashes[str(PROTOCOL)], 'official_test_used': False,
        'official_test_eligibility': False, 'overall_method_success_claimed': False,
        'algorithm_auto_launch': False, 'DTG_win_claimed': False, 'gpu_used': False,
        'recovery_provenance_support_scope': 'A complete same-run recovery is not pretrained initialization. Recorded recovery requires a separate complete-chain provenance audit not implemented by this checker; rejection for that reason is a metadata eligibility limitation, not a candidate-quality failure or protocol change.',
        'time_block_ci_scope': 'Reported separately within each training seed, block_size=4,2000 paired resamples, seed20261114; never a seed CI and never an additional eligibility gate',
        'training_compute_note': 'Paired/repeat_first:120kRGB+120kIR; first IR/uniform:120kRGB+30kIR inferred from original mode. All30k optimizer steps. Wall-clock times are not a controlled speed comparison.'}
    try:
        runs, missing = discover(stage, hashes)
        if missing:
            return {**base, 'status': 'pending', 'missing_or_incomplete_artifacts': missing,
                'eligible_for_next_preregistered_stage': False, 'performance_metrics_read': False,
                'per_seed': {}, 'input_sha256': hashes}
        configs = {}
        for name in expected_names(stage):
            path = ROOT / 'configs' / f'{name}.yaml'
            hashes[str(path)] = sha256(path)
            configs[name] = yaml.safe_load(path.read_text())
        reference = configs[LEGACY]
        for name, config in configs.items():
            validate_config(name, config, reference)
        # These runs share the phase-05 implementation; only registered modes/seeds differ.
        modern_names = ['val_irbatch_s0', 'val_irbatch_s1', 'val_uniform_s1']
        if stage == 'repeat':
            modern_names += ['val_irrepeat_s0', 'val_irrepeat_s1']
        modern_sources = runs['val_irbatch_s0']['source_hashes_at_launch']
        require(bool(modern_sources) and all(runs[name]['source_hashes_at_launch'] == modern_sources for name in modern_names),
                'Phase05 paired/repeat/new-uniform runs used different training sources')
        source_relationships = {'phase05_runs_with_identical_launch_source_hashes': modern_names,
            'older_baseline_source_differences_are_disclosed_not_silently_equated': {
                name: {'missing_from_old_source_map': sorted(modern_sources.keys() - run.get('source_hashes_at_launch', {}).keys()),
                       'different_recorded_hashes': sorted(key for key in modern_sources.keys() & run.get('source_hashes_at_launch', {}).keys()
                                                          if modern_sources[key] != run['source_hashes_at_launch'][key])}
                for name, run in runs.items() if name not in modern_names and name != LEGACY},
            'legacy_ir_s0_source_map_unavailable': True}
        manifest_path = Path(reference['DATASET']['PATH']) / 'alignment.json'
        require(manifest_path.resolve() == ROOT / 'data/validation/alignment.json', 'Not the registered validation manifest')
        manifest = read_json(manifest_path, hashes)
        require(len(manifest['train']) == 644 and len(manifest['test']) == 92 and (manifest['width'], manifest['height']) == (320, 240), 'Wrong manifest split/resolution')
        expected_frames = [f'{index:05d}.png' for index in range(92)]
        records, provenance, audits, actual_targets = {}, {}, {}, {}
        for name, run in runs.items():
            role, seed = identity(name)
            provenance[name] = validate_run_metadata(name, run, configs[name], hashes)
            report = ROOT / 'reports' / name
            if role in ('irbatch', 'irrepeat'):
                audits[name] = read_json(report / 'thermal_batch_audit.json', hashes)
                validate_audit(name, audits[name])
            metric = read_json(report / 'metrics.json', hashes)
            per_view = read_json(report / 'metrics_per_view.json', hashes)
            require(metric['frames'] == 92 and sorted(per_view) == expected_frames, f'{name}: wrong complete evaluation frame set')
            require(all(row['shape'] == [240, 320, 3] for row in per_view.values()), f'{name}: changed resolution')
            require(metric['protocol']['lpips_skipped'] is False, f'{name}: LPIPS was skipped')
            scalar_metrics(metric)
            evaluation = Path(run['evaluation_path']).resolve()
            require(evaluation == Path(run['model_path']).resolve() / 'evaluation', f'{name}: unrelated evaluation directory')
            require(Path(metric['inputs']['renders']).resolve() == evaluation / 'renders', f'{name}: unrelated render inputs')
            require(sorted(path.name for path in (evaluation / 'renders').glob('*.png')) == expected_frames, f'{name}: incomplete/extra RGB renders')
            actual_targets[name] = verify_target_images(metric, expected_frames, evaluation, hashes)
            records[name] = {'seed': seed, 'metrics': metric, 'per_view': per_view}
        # Cross-seed target/shape/protocol equality is audited without pooling their bootstrap draws.
        validate_pair(LEGACY, (records[LEGACY]['metrics'], records[LEGACY]['per_view']), 'val_ir_s1',
                      (records['val_ir_s1']['metrics'], records['val_ir_s1']['per_view']))
        comparisons = {}
        for seed in SEEDS:
            same_seed = {name: (row['metrics'], row['per_view']) for name, row in records.items() if row['seed'] == seed}
            references = ('ir', 'uniform') + (('irrepeat',) if stage == 'repeat' else ())
            comparisons[str(seed)] = {f'vs_{role}': make_comparison(same_seed, f'val_{role}_s{seed}', block_size=4)
                                     for role in references}
        decision = stage_decision(stage, records)
        require(all(sha256(path) == value for path, value in hashes.items()), 'An input changed during the CPU eligibility check')
        require('torch' not in sys.modules, 'Unexpected Torch import')
        return {**base, **decision, 'performance_metrics_read': True, 'provenance_by_run': provenance,
                'source_relationships': source_relationships,
                'configuration_equality': 'All fields identical except registered model name, training seed, guidance mode, thermal batch mode (missing means first)',
                'thermal_batch_audits': audits, 'actual_target_hashes': actual_targets,
                'comparisons_by_seed': comparisons, 'input_sha256': hashes,
                'all_inputs_unchanged_after_check': True, 'torch_imported': False}
    except (ValueError, KeyError, TypeError, OSError) as error:
        return {**base, 'status': 'rejected', 'eligible_for_next_preregistered_stage': False,
                'rejection_scope': 'metadata_or_artifact_eligibility', 'candidate_quality_gates_evaluated': False,
                'validation_error': {'type': type(error).__name__, 'message': str(error)},
                'per_seed': {}, 'input_sha256': hashes}


def self_test():
    checks = []
    def metric(primary, psnr=0., vgg=.25):
        return {'regions': {REGION: {'gradient_MAE': primary}}, 'full': {'PSNR': psnr, 'LPIPS_VGG': vgg}}
    records = {name: {'seed': identity(name)[1], 'metrics': metric({'ir': 1., 'uniform': .9, 'irbatch': .8, 'irrepeat': .85}[identity(name)[0]],
                                                               -.1 if identity(name)[0] == 'irbatch' else 0.)}
               for name in expected_names('repeat')}
    seeds = {name: row for name, row in records.items() if identity(name)[0] != 'irrepeat'}
    for stage, fixture in (('seeds', seeds), ('repeat', records)):
        require(stage_decision(stage, fixture)['eligible_for_next_preregistered_stage'], f'{stage}: exact allowed boundaries should pass')
        checks.append(stage + '_allowed_psnr_boundary_and_vgg_equality')
        missing = copy.deepcopy(fixture)
        missing.pop('val_irbatch_s1')
        result = stage_decision(stage, missing)
        require(result['status'] == 'pending' and result['per_seed'] == {} and not result['eligible_for_next_preregistered_stage'], 'Missing seed cannot pass')
        checks.append(stage + '_missing_seed_pending_without_partial_decisions')
    for label, stage, role, key, value in (
            ('ir_primary_strict', 'seeds', 'irbatch', 'primary', 1.),
            ('uniform_primary_strict', 'seeds', 'irbatch', 'primary', .9),
            ('ir_psnr_boundary_below', 'seeds', 'irbatch', 'PSNR', math.nextafter(-.1, -math.inf)),
            ('ir_vgg_boundary_above', 'seeds', 'irbatch', 'LPIPS_VGG', math.nextafter(.25, math.inf)),
            ('repeat_primary_strict', 'repeat', 'irrepeat', 'primary', .8),
            ('repeat_psnr_boundary_below', 'repeat', 'irbatch', 'PSNR', math.nextafter(-.1, -math.inf)),
            ('repeat_vgg_worse', 'repeat', 'irrepeat', 'LPIPS_VGG', math.nextafter(.25, -math.inf)),
            ('repeat_requires_prior_seed_gates', 'repeat', 'uniform', 'primary', .8)):
        fixture = copy.deepcopy(seeds if stage == 'seeds' else records)
        target = fixture[f'val_{role}_s1']['metrics']
        if key == 'primary':
            target['regions'][REGION]['gradient_MAE'] = value
        else:
            target['full'][key] = value
        require(not stage_decision(stage, fixture)['eligible_for_next_preregistered_stage'], f'Failed boundary accepted: {label}')
        checks.append(label)
    wrong = copy.deepcopy(seeds)
    wrong['val_irbatch_s1']['seed'] = 0
    try:
        stage_decision('seeds', wrong)
    except ValueError:
        checks.append('wrong_seed_rejected')
    else:
        raise AssertionError('Wrong seed was accepted')
    reference = {'GLOBAL': {'RANDOM_SEED': 0}, 'DATASET': {'IMAGE_SCALE_FACTOR': 1.},
        'TRAINING': {'MODEL_NAME': LEGACY, 'GUIDANCE_MODE': 'none', 'NUM_ITERATIONS': 30000, 'BATCH_SIZE': 4,
            'THERMAL_WEIGHT': .1, 'MAX_GAUSSIANS': 1500000, 'LOAD_CHECKPOINT': None, 'RUN_VALIDATION': False,
            'LOSS': {'LAMBDA_L1': .8, 'LAMBDA_DSSIM': .2}}}
    for name in expected_names('repeat'):
        role, seed = identity(name)
        config = copy.deepcopy(reference)
        config['GLOBAL']['RANDOM_SEED'] = seed
        config['TRAINING'].update(MODEL_NAME=name, GUIDANCE_MODE=ROLES[role][1], THERMAL_BATCH_MODE=ROLES[role][0])
        validate_config(name, config, reference)
    for label, modify in (
            ('wrong_config_seed', lambda value: value['GLOBAL'].update(RANDOM_SEED=1)),
            ('wrong_config_mode', lambda value: value['TRAINING'].update(THERMAL_BATCH_MODE='paired')),
            ('unregistered_learning_rate', lambda value: value['TRAINING'].update(UNREGISTERED_LR=.01))):
        config = copy.deepcopy(reference)
        modify(config)
        try:
            validate_config(LEGACY, config, reference)
        except ValueError:
            checks.append(label)
        else:
            raise AssertionError(label)
    for role in ('irbatch', 'irrepeat'):
        mode = ROLES[role][0]
        audit = {'mode': mode, 'batch_size': 4, 'thermal_weight': .1, 'steps': 30000,
            'rgb_view_observations': 120000, 'ir_view_observations': 120000,
            'thermal_loss_coefficient_sum': 2999.999999998367, 'max_step_coefficient_error': 0.,
            'first_eight_steps': [{'iteration': i, 'rgb_frame_indices': [1, 2, 3, 4],
                'thermal_frame_indices': [1, 2, 3, 4] if mode == 'paired' else [1] * 4,
                'ir_loss_coefficients': [.025] * 4} for i in range(8)]}
        validate_audit(f'val_{role}_s0', audit)
        for label, mutate in (
                ('wrong_count', lambda value: value.update(ir_view_observations=30000)),
                ('wrong_total_weight', lambda value: value.update(thermal_loss_coefficient_sum=12000.)),
                ('wrong_pairing', lambda value: value['first_eight_steps'][0].update(thermal_frame_indices=[5] * 4))):
            bad = copy.deepcopy(audit)
            mutate(bad)
            try:
                validate_audit(f'val_{role}_s0', bad)
            except ValueError:
                checks.append(role + '_' + label)
            else:
                raise AssertionError(label)
    require('torch' not in sys.modules, 'Self-test imported Torch')
    return {'cpu_self_test_passed': True, 'checks': checks, 'synthetic_records_in_memory_only': True,
            'scientific_outputs_written': False, 'gpu_used': False, 'torch_imported': False,
            'script_sha256': sha256(Path(__file__)), 'protocol_sha256': sha256(PROTOCOL)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('seeds', 'repeat'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
    else:
        if args.stage is None or args.out is None:
            parser.error('--stage and --out are required outside --self-test')
        result = check_stage(args.stage)
        result['git_commit_at_check'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if args.out:
        output = args.out.resolve()
        require(output.is_relative_to(ROOT / 'reports'), 'Output must be under reports')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    if args.self_test:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps({key: result[key] for key in ('stage', 'status', 'eligible_for_next_preregistered_stage')}, indent=2))
        if 'validation_error' in result:
            print(json.dumps(result['validation_error'], indent=2))
        if result['status'] != 'eligible':
            raise SystemExit(2 if result['status'] == 'pending' else 1)


if __name__ == '__main__':
    main()
