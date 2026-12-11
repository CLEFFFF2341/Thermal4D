"""Conditional phase06 file verification and pure quality/comparison core.

UNUSED: phase05B was rejected on 2026-11-14; this candidate must not activate
full06. No real binding/config/dataset or formal phase06 protocol was created.
No training, preparation, model loading, or evaluation is launched. Actual
primary/controls checks require the formal protocol, passing phase05B, frozen
binding, and complete terminal receipts for the whole requested stage. Memory
and isolated-adapter self-tests never read real experiment metrics.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from compare_results import REGION, make_comparison, validate_pair, validate_run

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_CLOSED = True  # Frozen 05B failure: real entry points stay disabled.
REFERENCES = ('full06_dtg_reference', 'full06_legacy_ir_reference')
PRIMARY_ROLES = ('rgb', 'ir', 'paired')
CONTROL_ROLES = ('repeat', 'wrongtime')
BOOTSTRAP = {'block_size': 32, 'repetitions': 2000, 'seed': 20261114}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def required_names(stage):
    require(stage in ('primary', 'controls'), 'Unknown full benchmark stage')
    roles = PRIMARY_ROLES + (CONTROL_ROLES if stage == 'controls' else ())
    return tuple(f'full06_{role}_s{seed}' for seed in (0, 1) for role in roles) + REFERENCES


def finite(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
            f'{label}: expected finite numeric value')
    return value


def scalars(record):
    summary = record['summary']
    return {'primary': finite(summary['regions'][REGION]['gradient_MAE'], 'primary'),
            'PSNR': finite(summary['full']['PSNR'], 'PSNR'),
            'LPIPS_VGG': finite(summary['full']['LPIPS_VGG'], 'LPIPS_VGG')}


def activation_stop(activation):
    status = activation.get('phase05b_status', 'pending')
    require(status in ('pending', 'rejected', 'eligible'), 'Invalid phase05B activation status')
    if status == 'rejected':
        return {'status': 'rejected', 'rejection_scope': 'prior_phase05b_gates',
                'reason': 'Phase05B did not establish eligibility'}
    if status != 'eligible' or activation.get('protocol06_frozen') is not True:
        return {'status': 'pending', 'pending_scope': 'activation',
                'reason': 'Complete passing phase05B and formally frozen PROTOCOL_06_FULL are required'}
    require(activation.get('phase05b_all_gates_passed') is True, 'Phase05B status and gates disagree')
    return None


def verify_fixed_target(name, record, anchor):
    """Reject drift before scoring; anchor identity/hash is the adapter's duty.

    Original fixed-region summaries skipped LPIPS. A complete reference may add
    it, but the original region statistics and full-gradient statistics must stay
    exactly equal. The primary value used by the gates remains the old anchor.
    """
    validate_run(name + '_frozen_old_roi', anchor['summary'], anchor['per_view'])
    validate_pair(name + '_frozen_old_roi', (anchor['summary'], anchor['per_view']),
                  name, (record['summary'], record['per_view']))
    require(record['summary']['regions'] == anchor['summary']['regions'],
            f'{name}: fixed regional summary drift; reject provenance, do not replace target')
    for frame, previous in anchor['per_view'].items():
        current = record['per_view'][frame]
        require(current['regions'] == previous['regions'] and current['full_gradient'] == previous['full_gradient'],
                f'{name}/{frame}: fixed sufficient-statistic drift; reject provenance')
    return finite(anchor['summary']['regions'][REGION]['gradient_MAE'], name + '.fixed_primary')


def validate_complete_metrics(name, record):
    summary, views = record['summary'], record['per_view']
    require(summary['frames'] == 736 and sorted(views) == [f'{i:05d}.png' for i in range(736)],
            f'{name}: expected all 736 evaluation frames')
    require(summary['protocol'].get('lpips_skipped') is False, f'{name}: complete LPIPS required')
    require(all(row['shape'] == [240, 320, 3] for row in views.values()), f'{name}: expected 320x240 RGB')
    for key in ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX', 'gradient_MAE'):
        finite(summary['full'].get(key), f'{name}.full.{key}')
    for frame, row in views.items():
        for key in ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX'):
            finite(row['full'].get(key), f'{name}/{frame}.{key}')
    validate_run(name, summary, views)


def evaluate_bundle(stage, records, fixed_targets, activation, *, include_comparisons=True):
    """Pure in-memory interface for the later verified full06.binding.v1 adapter.

    records[name] = {name, seed, complete, summary, per_view}; fixed refs have
    seed=0 (one shared historical target, NOT a second paired DTG seed).
    fixed_targets[name] = {summary, per_view} from the frozen legacy ROI files.
    Missing stage members/completion short-circuit before any metrics are read.
    A quality pass here NEVER activates the experiment or certifies artifacts.
    """
    result = {'stage': stage, 'scope': 'pure_quality_core', 'quality_gates_evaluated': False,
              'quality_gates_passed': False, 'eligible_for_next_preregistered_stage': False,
              'eligible_for_controls': False, 'artifact_provenance_verified': False,
              'algorithm_auto_launch': False, 'overall_method_success_claimed': False,
              'ci_used_as_gate': False, 'seed_ci_computed': False}
    try:
        expected = required_names(stage)
        stopped = activation_stop(activation)
        if stopped:
            return {**result, **stopped}
        require(set(records).issubset(set(required_names('controls'))), 'Unknown run identity')
        missing = [name for name in expected if name not in records]
        for name in expected:
            if name not in records:
                continue
            record = records[name]
            seed = 0 if name in REFERENCES else int(name[-1])
            require(record['name'] == name and type(record['seed']) is int and record['seed'] == seed,
                    f'{name}: run name/seed mismatch')
            if record.get('complete') is not True:
                missing.append(name + ': terminal artifacts incomplete')
        missing.extend(name + ': frozen target anchor missing' for name in REFERENCES if name not in fixed_targets)
        if missing:
            return {**result, 'status': 'pending', 'pending_scope': 'complete_stage_artifacts',
                    'missing_or_incomplete': missing, 'per_seed': {}}
        for name in expected:
            validate_complete_metrics(name, records[name])
        anchors = {name: verify_fixed_target(name, records[name], fixed_targets[name]) for name in REFERENCES}
        for name in expected:
            validate_pair(REFERENCES[0], (records[REFERENCES[0]]['summary'], records[REFERENCES[0]]['per_view']),
                          name, (records[name]['summary'], records[name]['per_view']))
        per_seed, comparisons = {}, {}
        for seed in (0, 1):
            paired_name = f'full06_paired_s{seed}'
            names = {role: f'full06_{role}_s{seed}' for role in PRIMARY_ROLES + CONTROL_ROLES}
            paired, ir, rgb = (scalars(records[names[role]]) for role in ('paired', 'ir', 'rgb'))
            primary_gates = {
                'primary_strictly_lower_than_same_seed_ir': paired['primary'] < ir['primary'],
                'primary_strictly_lower_than_same_seed_rgb': paired['primary'] < rgb['primary'],
                'primary_strictly_lower_than_fixed_dtg': paired['primary'] < anchors[REFERENCES[0]],
                'primary_strictly_lower_than_fixed_legacy_ir': paired['primary'] < anchors[REFERENCES[1]],
                # Preserve the registered arithmetic expression, without rounding or epsilon.
                'psnr_minus_same_seed_ir_at_least_minus_0_1': paired['PSNR'] - ir['PSNR'] >= -.1,
                'vgg_not_higher_than_same_seed_ir': paired['LPIPS_VGG'] <= ir['LPIPS_VGG']}
            controls, scalar_records = {}, {'paired': paired, 'ir': ir, 'rgb': rgb}
            reference_names = [names['ir'], names['rgb'], *REFERENCES]
            if stage == 'controls':
                for role in CONTROL_ROLES:
                    control = scalars(records[names[role]])
                    scalar_records[role] = control
                    controls[role] = {
                        'primary_strictly_lower': paired['primary'] < control['primary'],
                        'psnr_at_least_control_minus_0_1': paired['PSNR'] >= control['PSNR'] - .1,
                        'vgg_not_higher': paired['LPIPS_VGG'] <= control['LPIPS_VGG']}
                    reference_names.append(names[role])
            passed = all(primary_gates.values()) and all(all(g.values()) for g in controls.values())
            per_seed[str(seed)] = {'primary_gates': primary_gates, 'controls_gates': controls,
                'primary_gates_passed': all(primary_gates.values()), 'all_stage_gates_passed': passed,
                'unrounded_metrics': scalar_records, 'fixed_target_primary': anchors}
            if include_comparisons:
                comparisons[str(seed)] = {}
                for reference in reference_names:
                    pair = {name: (records[name]['summary'], records[name]['per_view']) for name in (reference, paired_name)}
                    comparisons[str(seed)][reference] = make_comparison(pair, reference, **BOOTSTRAP)
        passed = all(item['all_stage_gates_passed'] for item in per_seed.values())
        return {**result, 'status': 'quality_passed' if passed else 'rejected',
                'quality_gates_evaluated': True, 'quality_gates_passed': passed,
                'rejection_scope': None if passed else 'quality_gates', 'per_seed': per_seed,
                'comparisons_by_seed': comparisons, 'bootstrap_protocol': BOOTSTRAP,
                'fixed_reference_stats_preserved': True,
                'remaining_requirement': 'Actual full06.binding.v1 and all artifact/source/checkpoint/data audits must pass before eligibility.',
                'ci_scope': 'Conditional temporal-block uncertainty per fixed-model pair; shared single historical DTG/legacy IR targets; no seed pooling.'}
    except (KeyError, TypeError, ValueError) as error:
        return {**result, 'status': 'rejected', 'rejection_scope': 'metadata_or_artifact_eligibility',
                'validation_error': {'type': type(error).__name__, 'message': str(error)}}


def merge_hashes(destination, source):
    for path, value in source.items():
        key = str(Path(path).resolve())
        require(key not in destination or destination[key] == value, f'Input changed between checks: {key}')
        destination[key] = value


def discover_complete_stage(backend, binding, stage):
    """Metadata/filename-only pass over ALL members, before any metrics load."""
    missing, receipts, files = [], {}, {}
    for name in required_names(stage):
        report = backend.ROOT / 'reports' / name
        required = [report / file for file in ('metrics.json', 'metrics_per_view.json')]
        stages = ('evaluate',) if name in REFERENCES else ('train', 'render', 'evaluate')
        if name in REFERENCES:
            spec = binding['references'][name]
            required += [Path(spec[key]) for key in ('checkpoint_path', 'legacy_roi_summary', 'legacy_roi_per_view')]
        else:
            spec = binding['runs'][name]
            required += [report / file for file in ('run.json', 'launch.json')]
            if spec['role'] in ('paired', 'repeat', 'wrongtime'):
                required.append(report / 'thermal_batch_audit.json')
            if (report / 'run.json').is_file():
                run = backend.read_json(report / 'run.json')
                require(run['name'] == name and run['seed'] == spec['seed'], f'{name}: identity differs')
                require(run.get('parameters_finite') is not False, f'{name}: nonfinite final model')
                if (run.get('iterations') != 30000 or run.get('rendered_views') != 736
                        or run.get('parameters_finite') is not True):
                    missing.append(name + ': terminal 30k/render736/finite record missing')
                checkpoint = run.get('checkpoint', {}).get('path')
                if checkpoint:
                    required.append(Path(checkpoint))
                else:
                    missing.append(name + ': final checkpoint record missing')
        missing += [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
        for action in stages:
            try:
                receipt = backend.completion_receipt(name, action)
                if action == 'evaluate':
                    check_evaluation_receipt(receipt, {})  # Policy is metadata; check before scores.
                receipt_path = Path(receipt['_receipt_path'])
                merge_hashes(files, {str(receipt_path): backend.sha256(receipt_path)})
                receipts[(name, action)] = receipt
            except FileNotFoundError as error:
                missing.append(str(error))
    if stage == 'controls' and not backend.PRIMARY_DECISION.is_file():
        missing.append(str(backend.PRIMARY_DECISION))
    return missing, receipts, files


def check_evaluation_receipt(receipt, metric_hashes):
    command = receipt['command']
    require(isinstance(command, list) and all(isinstance(x, str) for x in command), 'Malformed evaluation command')
    for flag, expected in (('--device', 'cuda'), ('--threads', '4')):
        require(command.count(flag) == 1, f'Evaluation command missing/duplicate {flag}')
        index = command.index(flag)
        require(index + 1 < len(command) and command[index + 1] == expected, f'Evaluation {flag} differs')
    require('--skip-lpips' not in command, 'Evaluation skipped LPIPS')
    require(all(receipt['artifact_sha256'].get(path) == value for path, value in metric_hashes.items()),
            'Terminal evaluation receipt does not bind the published metrics')


def check_stage(stage, binding_path=None, *, _backend=None):
    """Actual adapter; injectable backend is used only by isolated self-tests.

    full_benchmark owns data/source/run/image/receipt verification. This adapter
    orders those checks, preserves their hashes, and alone applies quality gates.
    """
    if _backend is None and CANDIDATE_CLOSED:
        return {'stage': stage, 'status': 'rejected', 'rejection_scope': 'candidate_closed_after_phase05b',
                'quality_gates_evaluated': False, 'quality_gates_passed': False,
                'eligible_for_controls': False, 'eligible_for_next_preregistered_stage': False,
                'artifact_provenance_verified': False, 'new_metrics_read': False,
                'reason': 'Unused tool: frozen phase05B failure blocks this candidate; no real files checked.'}
    if _backend is None:
        import full_benchmark as backend
    else:
        backend = _backend
    binding_path = Path(binding_path) if binding_path is not None else backend.BINDING
    result = {'stage': stage, 'scope': 'full06_verified_file_check', 'status': 'pending',
              'quality_gates_evaluated': False, 'quality_gates_passed': False,
              'artifact_provenance_verified': False, 'eligible_for_controls': False,
              'eligible_for_next_preregistered_stage': False, 'eligible_for_final_reporting': False,
              'algorithm_auto_launch': False, 'overall_method_success_claimed': False,
              'gpu_used': False, 'torch_imported': False, 'new_metrics_read': False,
              'checker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        required_names(stage)
        missing = [str(path) for path in (backend.PROTOCOL, backend.PREREQUISITE, binding_path) if not path.is_file()]
        if missing:
            return {**result, 'pending_scope': 'activation_or_binding', 'missing_or_incomplete': missing}
        prerequisite = backend.read_json(backend.PREREQUISITE)
        if prerequisite.get('status') == 'pending':
            return {**result, 'pending_scope': 'phase05b', 'reason': 'Complete passing phase05B is required'}
        if prerequisite.get('status') == 'rejected':
            return {**result, 'status': 'rejected', 'rejection_scope': 'prior_phase05b_gates'}
        backend.validate_activation(prerequisite)
        binding = backend.load_binding(binding_path)
        missing, receipts, hashes = discover_complete_stage(backend, binding, stage)
        if missing:
            return {**result, 'pending_scope': 'complete_stage_artifacts', 'missing_or_incomplete': missing}
        # Formal committed protocol + fresh reproduction of ALL original 05/05B
        # gates + exact static files/environment are owned by this shared helper.
        verified = backend.verify_binding(binding, path=binding_path)
        binding_hash = verified['binding_sha256']
        result['binding_sha256'] = binding_hash
        merge_hashes(hashes, {str(binding_path): binding_hash, str(Path(__file__)): result['checker_sha256']})
        merge_hashes(hashes, {path: item['sha256'] for path, item in binding['frozen_files'].items()})
        if stage == 'controls':
            before = backend.read_json(backend.PRIMARY_DECISION)
            require(before.get('stage') == 'primary' and before.get('status') == 'eligible'
                    and before.get('eligible_for_controls') is True and before.get('artifact_provenance_verified') is True,
                    'Controls require the complete passing primary-stage decision')
            require(before['binding_sha256'] == binding_hash and before['checker_sha256'] == result['checker_sha256'],
                    'Primary decision binding/checker changed')
            require(bool(before['artifact_sha256']) and all(backend.sha256(path) == value for path, value in before['artifact_sha256'].items()),
                    'Previously decided primary artifacts changed')
            merge_hashes(hashes, before['artifact_sha256'])
            merge_hashes(hashes, {str(backend.PRIMARY_DECISION): backend.sha256(backend.PRIMARY_DECISION)})
        inspected = {}
        for name in required_names(stage):
            if name in REFERENCES:
                item = backend.verify_reference_artifacts(binding, name, require_evaluation=False)
            else:
                item = backend.verify_run_artifacts(binding, name, require_render=True, require_evaluation=False)
            merge_hashes(hashes, item['artifact_sha256'])
            inspected[name] = item
        # Every member's non-quality evidence is now valid. Only now read scores.
        records, anchors = {}, {}
        for name in required_names(stage):
            if name in REFERENCES:
                spec = binding['references'][name]
                inputs, legacy, seed = spec, spec, 0
            else:
                spec = binding['runs'][name]
                evaluation = Path(inspected[name]['run']['evaluation_path'])
                inputs = {kind: str(evaluation / kind) for kind in ('renders', 'gt', 'thermal')}
                legacy, seed = None, spec['seed']
            result['new_metrics_read'] = True
            item = backend.evaluation_artifacts(name, inputs, legacy=legacy)
            check_evaluation_receipt(receipts[(name, 'evaluate')], item['artifact_sha256'])
            merge_hashes(hashes, item['artifact_sha256'])
            records[name] = {'name': name, 'seed': seed, 'complete': True,
                             'summary': item['summary'], 'per_view': item['per_view']}
            if name in REFERENCES:
                anchors[name] = {'summary': backend.read_json(spec['legacy_roi_summary']),
                                 'per_view': backend.read_json(spec['legacy_roi_per_view'])}
        decision = evaluate_bundle(stage, records, anchors,
            {'phase05b_status': 'eligible', 'phase05b_all_gates_passed': True, 'protocol06_frozen': True})
        require(all(backend.sha256(path) == value for path, value in hashes.items()), 'An input changed during the complete check')
        require('torch' not in sys.modules, 'Checker unexpectedly imported Torch')
        passed = decision['quality_gates_passed']
        provenance_passed = decision.get('rejection_scope') != 'metadata_or_artifact_eligibility'
        return {**result, **decision, 'scope': 'full06_verified_file_check',
                'status': 'eligible' if passed else decision['status'],
                'artifact_provenance_verified': provenance_passed, 'binding_sha256': binding_hash,
                'eligible_for_controls': passed and stage == 'primary',
                'eligible_for_final_reporting': passed and stage == 'controls',
                'eligible_for_next_preregistered_stage': passed, 'remaining_requirement': None,
                'artifact_sha256': hashes, 'all_inputs_unchanged_after_check': True,
                'evaluation_execution_policy': {'device': 'cuda', 'threads': 4, 'lpips_skipped': False},
                'all_regions_by_run': {name: records[name]['summary']['regions'] for name in records},
                'recovery_support_scope': 'Recorded same-run recovery is not pretrained initialization; a complete-chain provenance audit must be separately implemented before accepting recovered runs.'}
    except FileNotFoundError as error:
        return {**result, 'status': 'pending', 'pending_scope': 'missing_artifact', 'missing_or_incomplete': [str(error)]}
    except (KeyError, TypeError, ValueError, OSError) as error:
        return {**result, 'status': 'rejected', 'rejection_scope': 'metadata_or_artifact_eligibility',
                'validation_error': {'type': type(error).__name__, 'message': str(error)}}


def synthetic_record(name):
    """Never persisted: consistent comparator-schema fixtures, not fake renders."""
    samples, frames = 3 * (240 * 319 + 239 * 320), 736
    primary = .8 if '_paired_' in name else 1.
    scores = {'PSNR': -.1 if '_paired_' in name else 0., 'SSIM': .5, 'LPIPS_VGG': .25, 'LPIPS_ALEX': .2}
    gradient = {'gradient_samples': samples, 'gradient_abs_error_sum': samples * primary, 'gradient_MAE': primary}
    region = {**gradient, 'pixels': 240 * 320, 'MAE': .2, 'PSNR': 20., 'squared_error_sum': 1., 'absolute_error_sum': 2.}
    views = {f'{i:05d}.png': {'shape': [240, 320, 3], 'full': dict(scores),
                             'full_gradient': dict(gradient), 'regions': {REGION: dict(region)}} for i in range(frames)}
    summary = {'frames': frames, 'gt_sha256': 'a' * 64, 'thermal_sha256': 'b' * 64,
               'protocol': {key: 'synthetic schema fixture only' for key in ('full', 'dark', 'thermal_structure', REGION, 'regions', 'gradient_MAE')},
               'full': {**scores, 'gradient_MAE': primary},
               'regions': {REGION: {'pixels': frames * 240 * 320, 'gradient_samples': frames * samples,
                                    'gradient_MAE': primary, 'coverage': 1., 'MAE': .2, 'PSNR_pooled': 20.}}}
    summary['protocol']['lpips_skipped'] = False
    return {'name': name, 'seed': 0 if name in REFERENCES else int(name[-1]), 'complete': True,
            'summary': summary, 'per_view': views}


def set_fixture_scalar(record, key, value):
    if key == 'primary':
        record['summary']['regions'][REGION]['gradient_MAE'] = value
        record['summary']['full']['gradient_MAE'] = value
        for row in record['per_view'].values():
            region = row['regions'][REGION]
            region['gradient_MAE'], region['gradient_abs_error_sum'] = value, value * region['gradient_samples']
            row['full_gradient']['gradient_MAE'] = value
            row['full_gradient']['gradient_abs_error_sum'] = value * row['full_gradient']['gradient_samples']
    else:
        record['summary']['full'][key] = value
        for row in record['per_view'].values():
            row['full'][key] = value


def adapter_self_test():
    """Isolated disk/ordering tests with explicitly mocked expensive verifiers.

    This tests the adapter contract, not the shared helper's image/checkpoint
    implementation. No real binding/protocol/result is opened, and all fixtures
    are automatically removed from the OS temporary directory.
    """
    class FixtureBackend:
        def __init__(self, root):
            self.ROOT = root
            self.PROTOCOL, self.PREREQUISITE, self.BINDING, self.PRIMARY_DECISION = (
                root / 'reports' / name for name in ('PROTOCOL_06_FULL.md', 'phase05_wrongtime_controls.json',
                                                    'full06_binding.json', 'full06_primary_checks.json'))
            self.EXECUTION = root / 'reports/full06_execution'
            self.events, self.science = [], {n: synthetic_record(n) for n in required_names('controls')}
            self.put(self.PROTOCOL, {'fixture': 'formal protocol placeholder; not a real registration'})
            self.put(self.PREREQUISITE, {'status': 'eligible', 'stage': 'wrongtime'})
            static = root / 'source.txt'
            static.write_text('isolated source fixture')
            self.binding = {'schema': 'full06.binding.v1', 'runs': {}, 'references': {},
                            'frozen_files': {str(static): {'sha256': self.sha256(static)}}}
            for name in required_names('controls'):
                report = root / 'reports' / name
                for filename in ('metrics.json', 'metrics_per_view.json'):
                    self.put(report / filename, {'isolated_placeholder': name})
                if name in REFERENCES:
                    checkpoint = root / name / 'checkpoint.bin'
                    self.put(checkpoint, {'isolated_weight_placeholder': name})
                    spec = {'checkpoint_path': str(checkpoint), 'renders': str(root / name / 'renders'),
                            'gt': str(root / name / 'gt'), 'thermal': str(root / name / 'thermal')}
                    for field in ('legacy_roi_summary', 'legacy_roi_per_view'):
                        path = root / name / (field + '.json')
                        self.put(path, {'isolated_anchor_placeholder': name})
                        spec[field] = str(path)
                    self.binding['references'][name] = spec
                else:
                    role, seed = name.removeprefix('full06_').rsplit('_s', 1)
                    self.binding['runs'][name] = {'role': role, 'seed': int(seed)}
                    checkpoint = root / 'output/FasterGS4D' / name / 'checkpoints/final.pt'
                    self.put(checkpoint, {'isolated_weight_placeholder': name})
                    self.put(report / 'run.json', {'name': name, 'seed': int(seed), 'iterations': 30000,
                        'rendered_views': 736, 'parameters_finite': True, 'checkpoint': {'path': str(checkpoint), 'sha256': self.sha256(checkpoint)},
                        'evaluation_path': str(checkpoint.parent.parent / 'evaluation')})
                    self.put(report / 'launch.json', {'isolated_launch_placeholder': name})
                    if role in ('paired', 'repeat', 'wrongtime'):
                        self.put(report / 'thermal_batch_audit.json', {'isolated_audit_placeholder': name})
            self.put(self.BINDING, self.binding)
            for name in required_names('controls'):
                for action in (('evaluate',) if name in REFERENCES else ('train', 'render', 'evaluate')):
                    self.put(self.receipt_path(name, action), {'name': name, 'stage': action, 'status': 'complete',
                        'exit_code': 0, 'binding_sha256': self.sha256(self.BINDING),
                        'command': ['python', 'evaluate.py', '--device', 'cuda', '--threads', '4'],
                        'artifact_sha256': {str(root / 'reports' / name / filename): self.sha256(root / 'reports' / name / filename)
                                           for filename in ('metrics.json', 'metrics_per_view.json')}})

        def put(self, path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding='utf-8')

        def sha256(self, path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        def read_json(self, path):
            path = Path(path)
            self.events.append('read:' + path.name)
            if path.name.startswith('legacy_roi_'):
                return self.science[path.parent.name]['summary' if path.stem == 'legacy_roi_summary' else 'per_view']
            return json.loads(path.read_text())

        def validate_activation(self, record):
            require(record == {'status': 'eligible', 'stage': 'wrongtime'}, 'Fixture prerequisite invalid')

        def load_binding(self, path):
            return self.read_json(path)

        def verify_binding(self, binding, path):
            self.events.append('audit:binding')
            require(binding == self.binding, 'Fixture binding changed')
            for file, expected in binding['frozen_files'].items():
                require(self.sha256(file) == expected['sha256'], 'Fixture frozen source changed')
            return {'binding_sha256': self.sha256(path)}

        def receipt_path(self, name, action):
            return self.EXECUTION / name / action / 'attempt_0001/outcome.json'

        def completion_receipt(self, name, action):
            path = self.receipt_path(name, action)
            value = self.read_json(path)
            if value['status'] != 'complete':
                raise FileNotFoundError('Fixture stage pending')
            require(value['binding_sha256'] == self.sha256(self.BINDING), 'Fixture receipt binding changed')
            return {**value, '_receipt_path': str(path)}

        def verify_run_artifacts(self, binding, name, require_render=False, require_evaluation=False):
            require(require_render and not require_evaluation, 'Adapter mixed quality into first pass')
            self.events.append('audit:' + name)
            report = self.ROOT / 'reports' / name
            run = self.read_json(report / 'run.json')
            checkpoint = run['checkpoint']['path']
            require(self.sha256(checkpoint) == run['checkpoint']['sha256'], 'Fixture checkpoint corrupt')
            return {'run': run, 'artifact_sha256': {str(report / 'run.json'): self.sha256(report / 'run.json'), checkpoint: self.sha256(checkpoint)}}

        def verify_reference_artifacts(self, binding, name, require_evaluation=True):
            require(not require_evaluation, 'Adapter mixed reference quality into first pass')
            self.events.append('audit:' + name)
            return {'artifact_sha256': {binding['references'][name]['checkpoint_path']: self.sha256(binding['references'][name]['checkpoint_path'])}}

        def evaluation_artifacts(self, name, inputs, legacy=None):
            self.events.append('metrics:' + name)
            record = self.science[name]
            return {'summary': record['summary'], 'per_view': record['per_view'],
                'artifact_sha256': {str(self.ROOT / 'reports' / name / filename): self.sha256(self.ROOT / 'reports' / name / filename)
                                   for filename in ('metrics.json', 'metrics_per_view.json')}}

    checks = []
    with tempfile.TemporaryDirectory(prefix='full06_adapter_fixture_') as temporary:
        backend = FixtureBackend(Path(temporary))
        def check(stage='primary'):
            backend.events.clear()
            return check_stage(stage, backend.BINDING, _backend=backend)
        def no_scores():
            require(not any(item.startswith('metrics:') for item in backend.events), 'Premature metrics access')
        for path in (backend.PROTOCOL, backend.PREREQUISITE):
            saved = path.read_bytes()
            path.unlink()
            require(check()['status'] == 'pending', 'Missing activation artifact accepted')
            no_scores()
            require(not backend.events, 'Missing activation performed JSON reads')
            path.write_bytes(saved)
            checks.append('adapter_missing_' + path.name + '_reads_nothing')
        saved = backend.PREREQUISITE.read_bytes()
        backend.put(backend.PREREQUISITE, {'status': 'rejected', 'stage': 'wrongtime'})
        refused = check()
        require(refused['status'] == 'rejected' and refused['rejection_scope'] == 'prior_phase05b_gates'
                and not refused['quality_gates_evaluated'] and not refused['eligible_for_controls'],
                'Rejected phase05B did not block actual adapter')
        no_scores()
        backend.PREREQUISITE.write_bytes(saved)
        checks.append('adapter_rejected_phase05b_stops_before_binding_or_metrics')
        metric = backend.ROOT / 'reports/full06_rgb_s1/metrics_per_view.json'
        saved = metric.read_bytes()
        metric.unlink()
        require(check()['status'] == 'pending', 'Missing one run accepted')
        no_scores()
        metric.write_bytes(saved)
        checks.append('adapter_all_stage_presence_before_metrics')
        receipt = backend.receipt_path('full06_paired_s1', 'evaluate')
        saved = receipt.read_bytes()
        receipt.unlink()
        require(check()['status'] == 'pending', 'Live/missing terminal receipt accepted')
        no_scores()
        receipt.write_bytes(saved)
        checks.append('adapter_terminal_receipt_required_before_metrics')
        value = json.loads(saved)
        value['command'][-1] = '2'
        backend.put(receipt, value)
        require(check()['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Wrong evaluator threads accepted')
        no_scores()
        receipt.write_bytes(saved)
        checks.append('adapter_evaluator_threads_policy_before_metrics')
        source = backend.ROOT / 'source.txt'
        saved = source.read_bytes()
        source.write_bytes(b'changed')
        require(check()['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Frozen source change accepted')
        no_scores()
        source.write_bytes(saved)
        checks.append('adapter_binding_failure_before_metrics')
        run = backend.read_json(backend.ROOT / 'reports/full06_paired_s1/run.json')
        weight = Path(run['checkpoint']['path'])
        saved = weight.read_bytes()
        weight.write_bytes(b'changed')
        require(check()['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Corrupt final weight accepted')
        no_scores()
        weight.write_bytes(saved)
        checks.append('adapter_all_nonquality_artifact_checks_before_metrics')
        require(check('controls')['status'] == 'pending', 'Controls lacked original primary decision')
        no_scores()
        checks.append('adapter_controls_need_saved_primary_decision')
        primary = check()
        require(primary['status'] == 'eligible' and primary['eligible_for_controls'] and primary['artifact_provenance_verified'], 'Verified adapter quality did not qualify')
        first_score = next(i for i, item in enumerate(backend.events) if item.startswith('metrics:'))
        require(all(backend.events.index('audit:' + name) < first_score for name in required_names('primary')), 'A nonquality audit ran after scores')
        backend.put(backend.PRIMARY_DECISION, primary)
        controls = check('controls')
        require(controls['status'] == 'eligible' and controls['eligible_for_final_reporting']
                and not controls['eligible_for_controls'] and not controls['overall_method_success_claimed'], 'Controls adapter scope failed')
        checks.append('adapter_primary_then_controls_preserves_eligibility_scope')
        previous = backend.read_json(backend.PRIMARY_DECISION)
        previous['checker_sha256'] = '0' * 64
        backend.put(backend.PRIMARY_DECISION, previous)
        require(check('controls')['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Changed primary checker accepted')
        no_scores()
        checks.append('adapter_previous_primary_checker_binding_required')
    return checks


def self_test():
    activation = {'phase05b_status': 'eligible', 'phase05b_all_gates_passed': True, 'protocol06_frozen': True}
    records = {name: synthetic_record(name) for name in required_names('controls')}
    anchors = {name: copy.deepcopy(records[name]) for name in REFERENCES}
    checks = []
    def run(stage='primary', values=None, targets=None, active=None, comparisons=False):
        return evaluate_bundle(stage, records if values is None else values, anchors if targets is None else targets,
                               activation if active is None else active, include_comparisons=comparisons)
    for stage in ('primary', 'controls'):
        result = run(stage)
        require(result['quality_gates_passed'] and not result['eligible_for_next_preregistered_stage'], 'Scope or allowed equality boundary failed')
        checks.append(stage + '_all_gates_pass_but_does_not_activate')
    for key, value in (('primary', 1.), ('PSNR', math.nextafter(-.1, -math.inf)), ('LPIPS_VGG', math.nextafter(.25, math.inf))):
        changed = copy.deepcopy(records)
        set_fixture_scalar(changed['full06_paired_s1'], key, value)
        result = run(values=changed)
        require(result['rejection_scope'] == 'quality_gates', 'One-seed boundary failure did not reject quality')
        checks.append('one_seed_' + key + '_boundary_rejects')
    for reference in ('full06_ir_s1', 'full06_rgb_s1', *REFERENCES):
        changed, fixed = copy.deepcopy(records), copy.deepcopy(anchors)
        set_fixture_scalar(changed[reference], 'primary', .8)
        if reference in REFERENCES:
            fixed[reference] = copy.deepcopy(changed[reference])
        result = run(values=changed, targets=fixed)
        require(result['rejection_scope'] == 'quality_gates', 'An individual primary comparator was omitted')
        checks.append(reference + '_primary_equality_independently_rejects')
    for role in CONTROL_ROLES:
        for key, value in (('primary', .8), ('PSNR', .125), ('LPIPS_VGG', math.nextafter(.25, -math.inf))):
            changed = copy.deepcopy(records)
            if key == 'PSNR':
                set_fixture_scalar(changed[f'full06_{role}_s1'], key, value)
                set_fixture_scalar(changed['full06_paired_s1'], key, math.nextafter(value - .1, -math.inf))
            else:
                set_fixture_scalar(changed[f'full06_{role}_s1'], key, value)
            result = run('controls', changed)
            require(result['rejection_scope'] == 'quality_gates'
                    and result['per_seed']['1']['primary_gates_passed']
                    and not all(result['per_seed']['1']['controls_gates'][role].values()), 'Control boundary did not independently reject')
            checks.append(role + '_' + key + '_boundary_rejects')
    missing = dict(records)
    missing.pop('full06_rgb_s1')
    missing['full06_paired_s0'] = {'name': 'full06_paired_s0', 'seed': 0, 'complete': True, 'summary': object()}
    require(run(values=missing)['status'] == 'pending', 'Missing run inspected partial metrics')
    checks.append('missing_seed_short_circuits_all_metrics')
    for name in ('full06_paired_s1', REFERENCES[1]):
        changed = dict(records)
        changed[name] = {**changed[name], 'complete': False}
        require(run(values=changed)['status'] == 'pending', 'Incomplete artifact passed')
        checks.append(name + '_incomplete_is_pending')
    for name in REFERENCES:
        changed = copy.deepcopy(records)
        set_fixture_scalar(changed[name], 'primary', 1.1)
        result = run(values=changed)
        require(result['rejection_scope'] == 'metadata_or_artifact_eligibility' and not result['quality_gates_evaluated'], 'Weaker fixed target accepted')
        checks.append(name + '_drift_rejected_before_quality')
    for change, description in (({'seed': 0}, 'wrong_seed'), ({'name': 'wrong'}, 'wrong_name')):
        changed = dict(records)
        changed['full06_paired_s1'] = {**changed['full06_paired_s1'], **change}
        require(run(values=changed)['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Identity mismatch accepted')
        checks.append(description + '_metadata_rejected')
    for flag in ('protocol06_frozen', 'phase05b_status'):
        active = {**activation, flag: False if flag == 'protocol06_frozen' else 'pending'}
        require(run(values={'unread': object()}, active=active)['status'] == 'pending', 'Inactive request inspected metrics')
        checks.append(flag + '_short_circuits_metrics')
    require(run(values={'unread': object()}, active={**activation, 'phase05b_status': 'rejected'})['rejection_scope'] == 'prior_phase05b_gates', 'Prior rejection not preserved')
    checks.append('rejected_phase05b_short_circuits_metrics')
    changed = copy.deepcopy(records)
    set_fixture_scalar(changed['full06_paired_s1'], 'LPIPS_VGG', float('nan'))
    require(run(values=changed)['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Nonfinite metric accepted')
    checks.append('nonfinite_metric_metadata_rejected')
    skipped = copy.deepcopy(records)
    skipped[REFERENCES[0]]['summary']['protocol']['lpips_skipped'] = True
    require(run(values=skipped)['rejection_scope'] == 'metadata_or_artifact_eligibility', 'Skipped reference LPIPS accepted')
    checks.append('reference_skipped_lpips_is_incomplete_metadata')
    compared = run(comparisons=True)
    require(compared['quality_gates_passed'], 'Comparison changed quality gate')
    for seed, comparisons in compared['comparisons_by_seed'].items():
        require(len(comparisons) == 4, 'Missing mandatory comparison')
        for reference, comparison in comparisons.items():
            protocol = comparison['bootstrap_protocol']
            require(protocol['block_size_evaluated_frames'] == 32 and protocol['repetitions'] == 2000 and protocol['seed'] == 20261114, 'Bootstrap configuration drift')
            require(set(comparison['runs']) == {reference, f'full06_paired_s{seed}'}, 'Pooled training seeds in comparison')
    checks.append('eight_same_seed_comparisons_fixed_bootstrap_no_seed_pooling')
    heterogeneous = copy.deepcopy(records)
    record = heterogeneous['full06_paired_s1']
    errors = []
    for index, row in enumerate(record['per_view'].values()):
        value = .1 if index < 12 * 32 else 1.5
        for gradient in (row['full_gradient'], row['regions'][REGION]):
            gradient['gradient_MAE'] = value
            gradient['gradient_abs_error_sum'] = value * gradient['gradient_samples']
        errors.append(row['full_gradient']['gradient_abs_error_sum'])
    point = math.fsum(errors) / sum(row['full_gradient']['gradient_samples'] for row in record['per_view'].values())
    record['summary']['full']['gradient_MAE'] = point
    record['summary']['regions'][REGION]['gradient_MAE'] = point
    crossed = run(values=heterogeneous, comparisons=True)
    interval = crossed['comparisons_by_seed']['1']['full06_ir_s1']['runs']['full06_paired_s1']['primary_comparison']['ci95_difference_run_minus_reference']
    require(interval[0] < 0 < interval[1] and crossed['quality_gates_passed'], 'CI overlap affected point gates')
    checks.append('actual_block_interval_crossing_zero_does_not_change_point_gates')
    require('torch' not in sys.modules, 'Unexpected Torch import')
    checks += adapter_self_test()
    return {'cpu_self_test_passed': True, 'checks': checks, 'synthetic_fixtures_in_memory_or_removed_temp_directory_only': True,
            'real_metrics_read': False, 'gpu_used': False, 'torch_imported': False,
            'adapter_contract_tested_with_mocked_shared_verifiers': True,
            'real_shared_image_checkpoint_verifiers_not_executed_by_this_self_test': True,
            'actual_full_stage_not_executed': True,
            'checker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--stage', choices=('primary', 'controls'))
    parser.add_argument('--binding', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test and (args.stage or args.binding):
        parser.error('--self-test cannot use real-stage/binding arguments')
    if not args.self_test and (not args.stage or args.out is None):
        parser.error('--stage and --out are required for a real check')
    if args.out:
        require(args.out.resolve().is_relative_to(ROOT / 'reports') and not args.out.exists(), 'Output must be a new file under reports')
    result = self_test() if args.self_test else check_stage(args.stage, args.binding)
    if args.out:
        with args.out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result if args.self_test else {key: result[key] for key in
          ('stage', 'status', 'quality_gates_evaluated', 'quality_gates_passed', 'eligible_for_controls')}, indent=2))
    if not args.self_test and result['status'] != 'eligible':
        raise SystemExit(2 if result['status'] == 'pending' else 1)


if __name__ == '__main__':
    main()
