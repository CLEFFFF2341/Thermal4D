"""Prepare protocol12 only after the actual native lifecycle gate.

No training or quality values are read by preparation. Seed1 launch validation
requires a complete, provenance-verified, eligible seed0 decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import prepare_moment_training as common
import prepare_shape_training as evaluation_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prototypes'))
import prepare_capacity_configs as configs
import capacity_quality as quality

ARMS = configs.ARMS
PROTOCOL = configs.PROTOCOL
GATE = ROOT / 'reports/capacity_native_engineering_attempt1/result.json'
GATE_PROCESS = ROOT / 'reports/capacity_native_engineering_attempt1_process.json'
METADATA = ROOT / 'reports/capacity_training_metadata.json'
CHECKER = ROOT / 'deployment/check_capacity_training_results.py'
CPU_CHECKS = ROOT / 'reports/capacity_training_tools_cpu_checks.json'
SEED0_DECISION = ROOT / 'reports/capacity_training_seed0_decision.json'
DRAFT = ROOT / 'reports/capacity_config_drafts_attempt1/manifest.json'
NAMES = tuple(f'val_capacity_{arm}_s{seed}' for seed in (0, 1) for arm in ARMS)
BASELINES = tuple(f'val_{role}_s{seed}' for seed in (0, 1) for role in ('ir', 'uniform', 'rgb'))
BASELINES += ('val_shape_raw_ir_s0', 'val_shape_raw_rgb_s0')
require, sha, read_json = common.require, common.sha, common.read_json
git, committed, source_hashes = common.git, common.committed, common.source_hashes
verify_hashes, merge_hashes = common.verify_hashes, common.merge_hashes


def identity(name):
    match = re.fullmatch(r'val_capacity_(screen|error|dark|rgb|wrong|ir)_s([01])', name)
    require(match is not None, 'Unregistered capacity run')
    return match[1], int(match[2])


def validate_gate(gate):
    require(gate['schema'] == 'capacity.native_engineering.v1' and
            all(gate[key] is True for key in ('all_passed', 'gpu_requested', 'bindings_unchanged',
                'all_native_checks_passed', 'source_images_unchanged', 'cuda_initialized')),
            'Complete native capacity engineering gate required')
    require(gate['quality_evaluated'] is False and gate['long_training_activated'] is False and
            gate['actual_modes'] == list(ARMS) and len(gate['modes']) == 6, 'Engineering scope/matrix differs')
    for arm, item in zip(ARMS, gate['modes']):
        require(item['arm'] == arm and item['all_passed'] is True and item['actual_iterations'] == 601 and
                item['rgb_observations'] == 2404 and item['correct_ir_observations'] == 601, 'Engineering arm/count differs')
        require(item['support_wiring']['all_passed'] and item['support_wiring']['optimizer_targets_all_correct_pngs'] and
                item['first_auxiliary']['parameter_grad_adam_density_rng_unchanged'] and item['recovery']['all_passed'] and
                item['recovery']['cursor'] == 2404, 'Support/auxiliary/recovery gate missing')
        audit = item['audit']
        require(audit['complete'] and audit['mode'] == arm and audit['completed_steps'] == 601 and
                audit['gaussian_steps'] == 8603223 and audit['auxiliary_calls'] == 601 and not audit['failures'],
                'Engineering audit incomplete')
        require(len(audit['density_events']) == 1 and audit['density_events'][0]['iteration'] == 600 and
                audit['density_events'][0]['N_after'] == 13623 and audit['density_events'][0]['complete'],
                'Engineering density event differs')
        require(any(row['actual_iteration'] == 600 and 'densify' in row['callbacks'] for row in item['callback_events']),
                'Real density callback not executed')
    require(len({item['sequence_sha256'] for item in gate['modes']}) == 1, 'Engineering arm observations differ')
    native = gate['modes'][0]['native_topology_checks']
    require(all(native[key] is True for key in ('all_passed', 'disabled_raw_reference_exact', 'unreachable_rejected',
                'actual_morton_row_identity', 'actual_opacity_reset_semantics')) and
            [row['target'] for row in native['cases']] == [0, 2, 3, 4, 5, 6], 'Native lifecycle cases missing')
    full = gate['full_scale']
    require(full['all_passed'] and full['state_grad_adam_rng_unchanged'] and full['training_row'] == 0 and
            full['quality_evaluated'] is False and full['new_model_saved'] is False and
            full['snapshot_sha256'] == '1d16dcac0dc42f5fd85585756098edf49a7bef7f0bcc2c660e38fb855c491b90',
            'Fixed full-scale engineering call missing')


def gate_inputs():
    gate, process = read_json(GATE), read_json(GATE_PROCESS)
    validate_gate(gate)
    require(type(process['actual_exit_code']) is int and process['actual_exit_code'] == 0, 'Actual engineering exit missing')
    verify_hashes(gate['bindings'])
    verify_hashes(gate['input_image_sha256'])
    verify_hashes(gate['temporary_config_sha256'])
    require(sha(gate['full_scale']['raw_arrays']) == gate['full_scale']['raw_arrays_sha256'], 'Full-scale arrays changed')
    sources = source_hashes()
    require(all(gate['bindings'].get(str((ROOT / path).resolve())) == digest for path, digest in sources.items()),
            'Installed training sources differ from successful engineering')
    committed([GATE, GATE_PROCESS, PROTOCOL, *[ROOT / path for path in sources]])
    return gate


def planned_configs():
    import yaml
    draft = read_json(DRAFT)
    require(draft['schema'] == 'capacity.config_drafts.v1' and len(draft['configs']) == 12, 'Config draft matrix differs')
    verify_hashes(draft['bindings'])
    plans, rows = {}, {}
    for record in draft['configs']:
        name = record['name']; arm, seed = identity(name)
        path = Path(record['path'])
        require(sha(path) == record['sha256'] and record['arm'] == arm and record['seed'] == seed, 'Draft config changed')
        template = ROOT / f'configs/val_ir_s{seed}.yaml'
        expected = configs.config(seed, arm, yaml.safe_load(template.read_text(encoding='utf-8')))
        require(yaml.safe_load(path.read_text(encoding='utf-8')) == expected, 'Draft changes exceed frozen settings')
        target = ROOT / 'configs' / f'{name}.yaml'
        plans[target] = path.read_bytes()
        rows[name] = {'name': name, 'arm': arm, 'mode': arm, 'seed': seed, 'config_path': str(target),
            'config_sha256': record['sha256'], 'template_path': str(template), 'template_sha256': sha(template)}
    require(set(rows) == set(NAMES), 'Duplicate or missing config')
    return plans, rows


def install_configs():
    gate_inputs()
    plans, rows = planned_configs()
    require(not METADATA.exists() and all(not path.exists() for path in plans), 'Refusing configuration overwrite')
    for path, raw in plans.items():
        with path.open('xb') as stream:
            stream.write(raw)
    return {'installed': list(rows), 'training_eligible': False, 'metadata_prepared': False}


def prepare():
    require(not METADATA.exists(), 'Refusing preparation overwrite')
    require(not any((ROOT / 'reports' / name / 'launch.json').exists() for name in NAMES), 'Formal training already launched')
    gate = gate_inputs()
    plans, rows = planned_configs()
    require(all(path.read_bytes() == raw for path, raw in plans.items()), 'Installed configurations differ')
    protected = [PROTOCOL, GATE, GATE_PROCESS, DRAFT, Path(__file__), Path(configs.__file__), Path(quality.__file__),
        Path(common.__file__), Path(evaluation_support.__file__), CHECKER,
        CPU_CHECKS, ROOT / 'reports/capacity_training_tools_cpu_checks_process.json',
        ROOT / 'deployment/check_capacity_training_tools.py',
        *[ROOT / 'deployment' / name for name in ('check_moment_training_results.py', 'check_phase05_controls.py',
            'compare_results.py', 'prepare_ir_wrongtime.py')],
        ROOT / 'reports/capacity_quality_cpu_attempt1/result.json',
        ROOT / 'deployment/evaluate.py', ROOT / 'deployment/archive_checkpoint.py',
        *[ROOT / 'deployment' / name for name in ('run_capacity.py', 'pipeline_capacity.py', 'capacity_run_lineage.py',
            'capacity_run_receipts.py', 'check_capacity_run_lineage.py')],
        ROOT / 'reports/capacity_run_lineage_cpu_checks.json', ROOT / 'reports/capacity_run_lineage_cpu_checks_process.json', *plans]
    committed(protected)
    inputs = {str(path.resolve()): sha(path) for path in protected}
    for path in (CPU_CHECKS, ROOT / 'reports/capacity_run_lineage_cpu_checks.json'):
        checks = read_json(path)
        require(checks['all_passed'] and checks['torch_imported'] is False and checks['gpu_used'] is False,
                'Current tools CPU checks missing')
        verify_hashes(checks['source_sha256']); merge_hashes(inputs, checks['source_sha256'])
    require(read_json(ROOT / 'reports/capacity_run_lineage_cpu_checks_process.json')['actual_exit_code'] == 0,
            'Actual lineage CPU exit missing')
    require(read_json(ROOT / 'reports/capacity_training_tools_cpu_checks_process.json')['actual_exit_code'] == 0,
            'Actual capacity tools CPU exit missing')
    require({str(Path(__file__).resolve()), str(CHECKER)}.issubset(read_json(CPU_CHECKS)['source_sha256']),
            'Tools checks omit preparer/checker source identity')
    merge_hashes(inputs, gate['bindings'])
    merge_hashes(inputs, gate['temporary_config_sha256'])
    merge_hashes(inputs, {gate['full_scale']['raw_arrays']: gate['full_scale']['raw_arrays_sha256']})
    sources = source_hashes()
    merge_hashes(inputs, {str(ROOT / path): digest for path, digest in sources.items()})
    evaluation = evaluation_support.evaluation_dependencies()
    merge_hashes(inputs, evaluation['file_sha256'])
    manifest_path = ROOT / 'data/validation/alignment.json'
    manifest = read_json(manifest_path)
    require(len(manifest['train']) == 644 and len(manifest['test']) == 92, 'Fixed dataset split differs')
    train_images = {str(Path(frame[key]).resolve()) for frame in manifest['train'] for key in ('rgb', 'thermal')}
    require(set(gate['input_image_sha256']) == train_images, 'Native engineering train image identity differs')
    images = {str(Path(frame[key]).resolve()): sha(frame[key]) for subset in ('train', 'test')
              for frame in manifest[subset] for key in ('rgb', 'thermal')}
    import yaml
    base = yaml.safe_load((ROOT / 'configs/val_ir_s0.yaml').read_text(encoding='utf-8'))
    dataset = {'path': str(manifest_path.parent), 'manifest_path': str(manifest_path), 'manifest_sha256': sha(manifest_path),
        'ply_path': str(manifest_path.parent / 'points3d.ply'), 'ply_sha256': sha(manifest_path.parent / 'points3d.ply'),
        'thermal_root': str(Path(base['TRAINING']['THERMAL_ROOT']).resolve()),
        'train_views': 644, 'eval_views': 92, 'resolution': [320, 240]}
    baselines = {}
    for name in BASELINES:
        paths = [ROOT / 'configs' / f'{name}.yaml', *[ROOT / 'reports' / name / filename for filename in
                 ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')]]
        baselines[name] = {str(path.resolve()): sha(path) for path in paths}
        merge_hashes(inputs, baselines[name])
    verify_hashes(inputs); verify_hashes(images)
    require('torch' not in sys.modules, 'Preparation imported training runtime')
    result = {'schema': 'capacity_training.metadata.v1', 'prepared_before_launches': True, 'protocol_sha256': sha(PROTOCOL),
        'engineering_gate_sha256': sha(GATE), 'engineering_process_sha256': sha(GATE_PROCESS),
        'engineering_gate_bindings': gate['bindings'], 'source_hashes': sources, 'runs': rows, 'dataset': dataset,
        'dataset_image_sha256': images, 'baseline_files': baselines, 'inputs_sha256': inputs, 'evaluation_dependencies': evaluation,
        'seed0_order': [f'val_capacity_{arm}_s0' for arm in ARMS], 'seed1_requires_complete_seed0_decision': str(SEED0_DECISION),
        'git_commit_at_preparation': git('rev-parse', 'HEAD').decode().strip(), 'quality_values_read': False,
        'pixel_decoding_performed': False, 'new_training_launched': False, 'torch_imported': False}
    with METADATA.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return {'prepared': True, 'metadata': str(METADATA), 'metadata_sha256': sha(METADATA)}


def verify_metadata(*, require_committed=True, images=True):
    metadata = read_json(METADATA)
    require(metadata['schema'] == 'capacity_training.metadata.v1' and metadata['prepared_before_launches'] is True and
            set(metadata['runs']) == set(NAMES), 'Invalid capacity metadata')
    gate = read_json(GATE); validate_gate(gate)
    require(metadata['protocol_sha256'] == sha(PROTOCOL) and metadata['engineering_gate_sha256'] == sha(GATE) and
            metadata['engineering_process_sha256'] == sha(GATE_PROCESS) and
            metadata['engineering_gate_bindings'] == gate['bindings'], 'Protocol/engineering identity changed')
    verify_hashes(metadata['inputs_sha256'])
    require(source_hashes() == metadata['source_hashes'] and
            evaluation_support.evaluation_dependencies() == metadata['evaluation_dependencies'], 'Source/dependency set changed')
    if images:
        verify_hashes(metadata['dataset_image_sha256'])
    if require_committed:
        committed([METADATA, PROTOCOL, GATE, GATE_PROCESS, Path(__file__), CHECKER,
                   *[row['config_path'] for row in metadata['runs'].values()]])
    return metadata


def validate_seed0_decision(result):
    require(result['schema'] == 'capacity_training.decision.v1' and result['stage'] == 'seed0' and
            result['status'] == 'eligible' and result['candidate_quality_gates_evaluated'] is True and
            result['all_inputs_unchanged_after_check'] is True and result['all_nineteen_passed'] is True,
            'Seed1 requires complete eligible seed0')
    recalculated = quality.decide(result['unrounded_metrics'], 0)
    require(recalculated == result['scalar_decision'] and recalculated['accepted'] is True and
            set(result['required_runs']) == set(quality.names(0)), 'Seed0 decision scalar identity differs')
    require(result['metadata_sha256'] == sha(METADATA) and result['checker_sha256'] == sha(CHECKER), 'Seed0 checker identity differs')
    verify_hashes(result['input_sha256'])


def launch_binding(name, metadata, seed0_hash=None):
    arm, seed = identity(name)
    row, dataset = metadata['runs'][name], metadata['dataset']
    require(row['arm'] == row['mode'] == arm and row['seed'] == seed, 'Prepared run identity differs')
    return {'schema': 'capacity_training.launch_binding.v1', 'name': name, 'mode': arm, 'arm': arm, 'seed': seed,
        'metadata_sha256': sha(METADATA), 'config_sha256': row['config_sha256'], 'protocol12_sha256': metadata['protocol_sha256'],
        'engineering_gate_sha256': metadata['engineering_gate_sha256'], 'manifest_sha256': dataset['manifest_sha256'],
        'ply_sha256': dataset['ply_sha256'], 'seed0_decision_sha256': seed0_hash if seed else None}


def validate_launch(name):
    _, seed = identity(name)
    metadata = verify_metadata()
    decision_sha = None
    if seed:
        validate_seed0_decision(read_json(SEED0_DECISION))
        committed([SEED0_DECISION]); decision_sha = sha(SEED0_DECISION)
    return launch_binding(name, metadata, decision_sha)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--install-configs', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    print(json.dumps(install_configs() if args.install_configs else prepare(), indent=2))
