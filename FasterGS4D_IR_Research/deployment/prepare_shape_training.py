"""Prepare protocol10's fixed six-arm matrix; no training or quality reads.

--configs-only writes twelve absent configurations before the engineering gate.
--prepare binds those frozen configurations after the real GPU lifecycle gate.
validate_launch is standard-library-only and returns a stable identity.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import prepare_moment_training as common
import prepare_ir_wrongtime as wrongtime

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'reports/PROTOCOL_10_CONDITIONAL_SHAPE_TRAINING.md'
GATE = ROOT / 'reports/shape_topology_engineering_checks.json'
METADATA = ROOT / 'reports/shape_training_metadata.json'
CHECKER = ROOT / 'deployment/check_shape_training_results.py'
CPU_CHECKS = ROOT / 'reports/shape_training_tools_cpu_checks.json'
SEED0_DECISION = ROOT / 'reports/shape_training_seed0_decision.json'
ARMS = ('raw_rgb', 'raw_ir', 'raw_wrongtime', 'q_rgb', 'q_ir', 'q_wrongtime')
NAMES = tuple(f'val_shape_{arm}_s{seed}' for seed in (0, 1) for arm in ARMS)
BASELINES = tuple(f'val_{role}_s{seed}' for seed in (0, 1) for role in ('ir', 'uniform', 'rgb'))
MODE_KEY, AUDIT_KEY = 'DENSIFICATION_SHAPE_MODE', 'DENSIFICATION_SHAPE_AUDIT'
require, sha, read_json = common.require, common.sha, common.read_json
git, committed, source_hashes = common.git, common.committed, common.source_hashes
verify_hashes, merge_hashes = common.verify_hashes, common.merge_hashes


def identity(name):
    match = re.fullmatch(r'val_shape_(raw_rgb|raw_ir|raw_wrongtime|q_rgb|q_ir|q_wrongtime)_s([01])', name)
    require(match is not None, f'Unregistered shape run: {name}')
    return match[1], int(match[2])


def arm_settings(arm):
    require(arm in ARMS, 'Unknown shape arm')
    prefix, modality = arm.split('_', 1)
    return {'mode': 'raw' if prefix == 'raw' else 'conditional', 'modality': modality,
            'thermal_weight': 0. if modality == 'rgb' else .1,
            'dataset_key': 'wrongtime' if modality == 'wrongtime' else 'correct'}


def validate_base(seed, config):
    common.validate_base(seed, config)
    require(MODE_KEY not in config['TRAINING'] and AUDIT_KEY not in config['TRAINING'],
            'Original IR template unexpectedly contains shape settings')


def make_config(seed, arm, base):
    validate_base(seed, base)
    settings = arm_settings(arm)
    result = copy.deepcopy(base)
    result['TRAINING'].update(MODEL_NAME=f'val_shape_{arm}_s{seed}', THERMAL_WEIGHT=settings['thermal_weight'],
                            THERMAL_BATCH_MODE='first', **{MODE_KEY: settings['mode'], AUDIT_KEY: True})
    if settings['dataset_key'] == 'wrongtime':
        result['DATASET']['PATH'] = wrongtime.DESTINATION.as_posix()
    return result


def validate_config(name, config, base):
    arm, seed = identity(name)
    require(config == make_config(seed, arm, base),
            'Config differs beyond name/IR weight/explicit first/shape mode/audit/wrongtime path')


def planned_configs():
    import yaml
    plans, rows, templates = {}, {}, {}
    for seed in (0, 1):
        template = ROOT / 'configs' / f'val_ir_s{seed}.yaml'
        base = yaml.safe_load(template.read_text(encoding='utf-8'))
        validate_base(seed, base)
        templates[seed] = base
        for arm in ARMS:
            name = f'val_shape_{arm}_s{seed}'
            config = make_config(seed, arm, base)
            raw = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
            path = ROOT / 'configs' / (name + '.yaml')
            plans[path] = raw
            rows[name] = {'name': name, 'arm': arm, 'seed': seed, **arm_settings(arm),
                'config_path': str(path), 'config_sha256': hashlib.sha256(raw).hexdigest(),
                'template_path': str(template), 'template_sha256': sha(template)}
    return plans, rows, templates


def configs_only():
    committed([PROTOCOL])
    plans, rows, _ = planned_configs()
    require(not METADATA.exists(), 'Final preparation already exists')
    require(all(not path.exists() for path in plans), 'Refusing to overwrite any configuration')
    require(not any((ROOT / 'reports' / name / 'launch.json').exists() for name in NAMES), 'Formal launch already exists')
    for path, raw in plans.items():
        with path.open('xb') as stream:
            stream.write(raw)
    return {'configs_written': list(rows), 'lifecycle_gate_assumed_passed': False,
            'metadata_prepared': False, 'training_launched': False}


def validate_gate(gate):
    require(gate['schema'] == 'shape_topology.engineering_checks.v1' and gate['all_passed'] is True and
            gate['gpu_requested'] is True and gate['original_bound_files_unchanged'] is True,
            'Actual successful unchanged-input shape GPU engineering gate required')
    contract = gate['numeric_contract']
    require(contract['relative'] == 1e-8 and contract['zero_absolute'] == 1e-12 and contract['threshold_epsilon'] == 0.,
            'Q engineering tolerance/threshold identity differs')
    gpu = gate['gpu']
    keys = ('all_passed', 'q_cpu_gpu_passed', 'raw_reference_bitwise_passed', 'conditional_topology_passed',
            'recovery_checks_passed', 'real_density_callback_passed', 'training_semantics_passed',
            'cold_start_rgb_wrongtime_short_checks_passed', 'all_inputs_unchanged')
    require(all(gpu[key] is True for key in keys), 'Incomplete shape numerical/lifecycle engineering checks')
    cases = gpu['mode_results']
    require(isinstance(cases, list), 'Expected real lifecycle case records')
    expected_cases = {'raw_ir': ('raw', 'first_ir_0.1', 601), 'conditional_ir': ('conditional', 'first_ir_0.1', 601),
                      'conditional_rgb': ('conditional', 'rgb_only', 2), 'conditional_wrongtime': ('conditional', 'first_ir_0.1', 2)}
    require(len(cases) == len(expected_cases) and {item['label'] for item in cases} == set(expected_cases), 'Missing/duplicate engineering case')
    for item in cases:
        mode, supervision, count = expected_cases[item['label']]
        require(item['all_passed'] is True and item['mode'] == mode and item['supervision'] == supervision and
                item['actual_iterations'] == count and item['rgb_observations'] == 4 * count and
                item['ir_observations'] == (0 if supervision == 'rgb_only' else count), 'Engineering case identity/count differs')
        if count == 601:
            require(any(event['actual_iteration'] == 600 and 'densify' in event['callbacks'] for event in item['callback_events']),
                    'Engineering run did not reach real callback600')
    require(isinstance(gate['bindings'], dict) and bool(gate['bindings']) and
            str(PROTOCOL.resolve()) in gate['bindings'], 'Missing engineering input map/protocol')


def verify_wrongtime_mapping(hashes):
    """Revalidate old fixed data permutation, not old phase05 quality or source equality."""
    paths = [wrongtime.AUDIT, wrongtime.SOURCE / 'alignment.json', wrongtime.DESTINATION / 'alignment.json']
    audit, original, derived = [read_json(path) for path in paths]
    hashes.update({str(path.resolve()): sha(path) for path in paths})
    expected, rows = wrongtime.permute_manifest(original)
    require(derived == expected and len(audit['rows']) == 644 and len(audit['train_ir_files']) == 644,
            'Derived data is not the frozen 644-row train-IR-only permutation')
    require(audit['source_manifest_sha256'] == sha(paths[1]) and audit['output_manifest_sha256'] == sha(paths[2]),
            'Original/derived manifest bytes differ from mapping audit')
    require(audit['validation_metadata_sha256'] == audit['output_validation_metadata_sha256'] ==
            wrongtime.canonical_digest(original['test']), 'Validation metadata changed')
    require(audit['source_ply_sha256'] == audit['output_ply_sha256'], 'Mapping PLY identities differ')
    for folder in (wrongtime.SOURCE, wrongtime.DESTINATION):
        path = folder / 'points3d.ply'
        require(sha(path) == audit['source_ply_sha256'], 'Wrongtime PLY initialization changed')
        hashes[str(path.resolve())] = sha(path)
    train = [Path(row['thermal']).resolve() for row in original['train']]
    heldout = {Path(row['thermal']).resolve() for row in original['test']}
    require(len(set(train)) == 644 and not set(train).intersection(heldout), 'IR targets duplicate or leak heldout')
    for index, (path, item) in enumerate(zip(train, audit['train_ir_files'])):
        require(item['train_row'] == index and Path(item['path']).resolve() == path and path.stat().st_size == item['bytes'],
                'Wrongtime actual IR file table identity differs')
        digest = wrongtime.hash_file(path, png_shape=(320, 240))
        require(digest == item['sha256'], 'Frozen optimization IR image changed')
        hashes[str(path)] = digest
    for row, saved in zip(rows, audit['rows']):
        row.update(original_ir_sha256=audit['train_ir_files'][row['source_row']]['sha256'],
                   assigned_ir_sha256=audit['train_ir_files'][row['target_train_row']]['sha256'])
        require(row == saved, 'Wrongtime source-row to semantic-target mapping changed')
    return {'mapping_audit_path': str(wrongtime.AUDIT), 'mapping_audit_sha256': sha(wrongtime.AUDIT),
            'train_ir_files_verified': 644, 'no_holdout_ir_in_optimization': True,
            'only_train_thermal_permuted': True, 'validation_rows_and_ply_unchanged': True,
            'original_phase05_source_constancy_reasserted': False,
            'semantic_note': 'Saved IR frame_idx is source row; wrongtime target comes from the frozen assigned_thermal row'}, original, derived


def evaluation_dependencies():
    """Freeze evaluator's direct external source/weight files without imports."""
    dtg = ROOT.parent / 'DTG'
    package = dtg / '.runtime/packages/lpips'
    package_sources = sorted(package.rglob('*.py'))
    require(package / '__init__.py' in package_sources, 'Missing LPIPS package sources')
    weights = [package / 'weights/v0.1' / (net + '.pth') for net in ('alex', 'vgg')]
    weights += [dtg / '.runtime/torch/hub/checkpoints' / name for name in
                ('alexnet-owt-7be5be79.pth', 'vgg16-397923af.pth')]
    paths = [dtg / 'utils/loss_utils.py', dtg / 'utils/image_utils.py', *package_sources, *weights]
    return {'file_sha256': {str(path.resolve()): sha(path) for path in paths},
            'lpips_weight_paths': [str(path.resolve()) for path in weights],
            'scope': 'Current direct DTG metric utils, LPIPS Python sources and four weights; no Torch import. '
                     'Does not reconstruct historical baseline runtime provenance or bind every system/package dependency.'}


def validate_seed0_decision(result):
    """Check saved scalar/flag consistency only; never read a new quality file."""
    require(result['stage'] == 'seed0' and result['status'] == 'eligible' and
            result['candidate_quality_gates_evaluated'] is True and result['all_inputs_unchanged_after_check'] is True and
            result['all_sixteen_passed'] is True and result['passing_candidates'] == ['q_ir'],
            'Seed1 lacks complete eligible seed0')
    refs = {'old_ir': 'val_ir_s0', 'old_uniform': 'val_uniform_s0',
            **{arm: f'val_shape_{arm}_s0' for arm in ('raw_rgb', 'raw_ir', 'q_rgb', 'q_wrongtime')}}
    require(result['candidate_name'] == 'val_shape_q_ir_s0' and result['reference_names'] == refs,
            'Seed0 candidate/reference identities differ')
    values = result['unrounded_metrics']
    require(set(values) == {'candidate', *refs}, 'Seed0 scalar reference set differs')
    require(all(isinstance(row[key], (int, float)) and not isinstance(row[key], bool) and math.isfinite(row[key])
                for row in values.values() for key in ('primary', 'PSNR', 'LPIPS_VGG')), 'Seed0 nonfinite scalar')
    candidate = values['candidate']
    flags, differences = {}, {}
    for label in refs:
        differences[label] = {key: candidate[key] - values[label][key] for key in ('primary', 'PSNR', 'LPIPS_VGG')}
        flags[f'primary_strictly_better_than_{label}'] = candidate['primary'] < values[label]['primary']
        if label != 'old_uniform':
            flags[f'psnr_minus_{label}_at_least_negative_0_1'] = differences[label]['PSNR'] >= -.1
            flags[f'vgg_minus_{label}_at_most_zero'] = differences[label]['LPIPS_VGG'] <= 0
    require(len(flags) == 16 and all(flags.values()) and result['sixteen_gates'] == flags and
            all(value is True for value in result['sixteen_gates'].values()) and
            result['candidate_minus_reference'] == differences, 'Seed0 stored gates/differences disagree with saved scalars')


def prepare():
    require(not METADATA.exists(), 'Refusing to overwrite phase10 metadata')
    gate = read_json(GATE)
    validate_gate(gate)
    verify_hashes(gate['bindings'])
    plans, rows, templates = planned_configs()
    require(all(path.is_file() and path.read_bytes() == raw for path, raw in plans.items()),
            'Run --configs-only, then freeze all twelve exact configs before engineering/preparation')
    require(not any((ROOT / 'reports' / name / 'launch.json').exists() for name in NAMES), 'Formal preparation must precede launches')
    protected = [PROTOCOL, GATE, Path(__file__), CHECKER, ROOT / 'deployment/run.py', ROOT / 'deployment/pipeline.py',
        ROOT / 'deployment/evaluate.py', ROOT / 'deployment/compare_results.py', ROOT / 'deployment/archive_checkpoint.py',
        ROOT / 'deployment/prepare_moment_training.py', ROOT / 'deployment/check_moment_training_results.py',
        ROOT / 'deployment/check_phase05_controls.py', ROOT / 'deployment/prepare_ir_wrongtime.py',
        ROOT / 'deployment/shape_run_lineage.py', ROOT / 'deployment/shape_run_receipts.py', ROOT / 'deployment/check_shape_run_lineage.py',
        ROOT / 'reports/shape_run_lineage_cpu_checks.json', CPU_CHECKS, *plans]
    committed(protected)
    inputs = {str(path.resolve()): sha(path) for path in protected}
    tools_cpu = read_json(CPU_CHECKS)
    require(tools_cpu['all_passed'] is True and tools_cpu['synthetic_only'] is True and
            tools_cpu['torch_imported'] is False and tools_cpu['gpu_used'] is False and
            tools_cpu['source_sha256'] == {str(Path(__file__).resolve()): sha(__file__), str(CHECKER): sha(CHECKER)},
            'Current preparation/results checker CPU evidence is missing or stale')
    lineage_cpu = read_json(ROOT / 'reports/shape_run_lineage_cpu_checks.json')
    require(lineage_cpu['all_passed'] is True and lineage_cpu['synthetic_files_only'] is True and
            lineage_cpu['model_deserialized'] is False and lineage_cpu['torch_imported'] is False and lineage_cpu['gpu_used'] is False,
            'Shape lineage/process CPU evidence is incomplete')
    required_lineage = {str((ROOT / 'deployment' / name).resolve()) for name in
                       ('check_shape_run_lineage.py', 'shape_run_lineage.py', 'shape_run_receipts.py', 'run.py', 'pipeline.py')}
    require(required_lineage.issubset(lineage_cpu['source_sha256']), 'Lineage CPU evidence omits a required source')
    verify_hashes(lineage_cpu['source_sha256'])
    merge_hashes(inputs, lineage_cpu['source_sha256'])
    sources = source_hashes()
    require('src/Methods/FasterGS4D/ShapeTopology.py' in sources, 'Shape implementation is not tracked')
    committed([ROOT / path for path in sources])
    for path, digest in sources.items():
        require(gate['bindings'].get(str((ROOT / path).resolve())) == digest, 'Engineering gate source map differs: ' + path)
    merge_hashes(inputs, gate['bindings'])
    merge_hashes(inputs, {str(ROOT / path): digest for path, digest in sources.items()})
    evaluation = evaluation_dependencies()
    merge_hashes(inputs, evaluation['file_sha256'])
    mapping_info, original, derived = verify_wrongtime_mapping(inputs)
    require(templates[0]['DATASET'] == templates[1]['DATASET'] and
            templates[0]['TRAINING']['THERMAL_ROOT'] == templates[1]['TRAINING']['THERMAL_ROOT'], 'Cross-seed data differ')
    thermal_root = Path(templates[0]['TRAINING']['THERMAL_ROOT']).resolve()
    dataset_images = {}
    for subset in ('train', 'test'):
        for frame in original[subset]:
            for path in (wrongtime.SOURCE / 'rgb' / frame['rgb'], thermal_root / frame['thermal']):
                dataset_images[str(path.resolve())] = sha(path)
    datasets = {key: {'path': str(folder), 'manifest_path': str(folder / 'alignment.json'),
                'manifest_sha256': sha(folder / 'alignment.json'), 'ply_path': str(folder / 'points3d.ply'),
                'ply_sha256': sha(folder / 'points3d.ply'), 'thermal_root': str(thermal_root),
                'train_views': 644, 'eval_views': 92, 'resolution': [320, 240]}
                for key, folder in (('correct', wrongtime.SOURCE), ('wrongtime', wrongtime.DESTINATION))}
    baseline_files = {}
    for name in BASELINES:
        files = [ROOT / 'configs' / (name + '.yaml'), *[ROOT / 'reports' / name / item for item in
                  ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')]]
        if (ROOT / 'reports' / name / 'launch.json').is_file():
            files.append(ROOT / 'reports' / name / 'launch.json')
        baseline_files[name] = {str(path.resolve()): sha(path) for path in files}
        merge_hashes(inputs, baseline_files[name])
    verify_hashes(inputs)
    verify_hashes(dataset_images)
    result = {'schema': 'shape_training.metadata.v1', 'prepared_before_launches': True,
        'protocol_path': str(PROTOCOL), 'protocol_sha256': sha(PROTOCOL), 'engineering_gate_path': str(GATE),
        'engineering_gate_sha256': sha(GATE), 'engineering_gate_bindings': gate['bindings'], 'source_hashes': sources,
        'runs': rows, 'datasets': datasets, 'dataset': datasets['correct'], 'dataset_image_sha256': dataset_images,
        'wrongtime_mapping': mapping_info, 'baseline_files': baseline_files, 'inputs_sha256': inputs,
        'evaluation_dependencies': evaluation,
        'seed0_order': [f'val_shape_{arm}_s0' for arm in ARMS], 'seed1_requires_complete_seed0_decision': str(SEED0_DECISION),
        'git_commit_at_preparation': git('rev-parse', 'HEAD').decode().strip(), 'quality_values_read': False,
        'pixel_decoding_performed': False, 'new_training_launched': False, 'torch_imported': 'torch' in sys.modules}
    require(not result['torch_imported'], 'Preparation imported Torch')
    with METADATA.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return {'prepared': True, 'metadata': str(METADATA), 'metadata_sha256': sha(METADATA), 'runs': list(rows)}


def verify_metadata(*, require_committed=True, images=True):
    metadata = read_json(METADATA)
    require(metadata['schema'] == 'shape_training.metadata.v1' and metadata['prepared_before_launches'] is True and
            set(metadata['runs']) == set(NAMES), 'Invalid phase10 preparation metadata')
    require(metadata['protocol_sha256'] == sha(PROTOCOL) and metadata['engineering_gate_sha256'] == sha(GATE), 'Protocol/gate changed')
    gate = read_json(GATE)
    validate_gate(gate)
    require(metadata['engineering_gate_bindings'] == gate['bindings'], 'Engineering binding map changed')
    verify_hashes(metadata['inputs_sha256'])
    require(evaluation_dependencies() == metadata['evaluation_dependencies'], 'Direct evaluator dependencies changed')
    require(source_hashes() == metadata['source_hashes'], 'Tracked training sources changed')
    if images:
        verify_hashes(metadata['dataset_image_sha256'])
    if require_committed:
        committed([METADATA, PROTOCOL, GATE, Path(__file__), CHECKER, *[row['config_path'] for row in metadata['runs'].values()]])
    return metadata


def launch_binding(name, metadata, seed0_hash=None):
    arm, seed = identity(name)
    row = metadata['runs'][name]
    settings = arm_settings(arm)
    require(row['arm'] == arm and row['seed'] == seed and all(row[key] == value for key, value in settings.items()), 'Prepared run identity differs')
    dataset = metadata['datasets'][settings['dataset_key']]
    return {'schema': 'shape_training.launch_binding.v1', 'name': name, 'arm': arm, 'seed': seed,
        **settings, 'metadata_sha256': sha(METADATA), 'config_sha256': row['config_sha256'],
        'protocol10_sha256': metadata['protocol_sha256'], 'engineering_gate_sha256': metadata['engineering_gate_sha256'],
        'manifest_sha256': dataset['manifest_sha256'], 'ply_sha256': dataset['ply_sha256'],
        'wrongtime_mapping_sha256': metadata['wrongtime_mapping']['mapping_audit_sha256'],
        'seed0_decision_sha256': seed0_hash if seed else None}


def validate_launch(name):
    _, seed = identity(name)
    metadata = verify_metadata()
    seed0_hash = None
    if seed:
        result = read_json(SEED0_DECISION)
        validate_seed0_decision(result)
        require(set(result['required_runs']) == {f'val_shape_{arm}_s0' for arm in ARMS} | {f'val_{role}_s0' for role in ('ir', 'uniform', 'rgb')},
                'Seed0 decision did not include all six arms and fixed references')
        require(result['metadata_sha256'] == sha(METADATA) and result['checker_sha256'] == sha(CHECKER), 'Seed0 frozen identity differs')
        verify_hashes(result['input_sha256'])
        committed([SEED0_DECISION])
        seed0_hash = sha(SEED0_DECISION)
    return launch_binding(name, metadata, seed0_hash)


def self_test():
    checks = []
    for seed in (0, 1):
        base = {'GLOBAL': {'RANDOM_SEED': seed, 'METHOD_TYPE': 'FasterGS4D', 'DATASET_TYPE': 'DTGAligned'},
                'DATASET': {'PATH': str(ROOT / 'data/validation'), 'IMAGE_SCALE_FACTOR': 1.},
                'TRAINING': {'MODEL_NAME': f'val_ir_s{seed}', 'NUM_ITERATIONS': 30000, 'BATCH_SIZE': 4,
                    'MAX_GAUSSIANS': 1500000, 'THERMAL_WEIGHT': .1, 'GUIDANCE_MODE': 'none',
                    'LOAD_CHECKPOINT': None, 'RUN_VALIDATION': False, 'LOSS': {'LAMBDA_L1': .8, 'LAMBDA_DSSIM': .2}}}
        before = copy.deepcopy(base)
        for arm in ARMS:
            config = make_config(seed, arm, base)
            validate_config(config['TRAINING']['MODEL_NAME'], config, base)
            require(base == before, 'Template mutated')
            checks.append(f'fixed_config_{arm}_s{seed}')
        for label, mutate in (('weight', lambda x: x['TRAINING'].update(THERMAL_WEIGHT=.2)),
                              ('moment', lambda x: x['TRAINING'].update(MOMENT_MODE='sumsq')),
                              ('paired_ir', lambda x: x['TRAINING'].update(THERMAL_BATCH_MODE='paired')),
                              ('shape_mode', lambda x: x['TRAINING'].update(DENSIFICATION_SHAPE_MODE='raw')),
                              ('wrong_seed', lambda x: x['GLOBAL'].update(RANDOM_SEED=1-seed))):
            config = make_config(seed, 'q_ir', base); mutate(config)
            try:
                validate_config(f'val_shape_q_ir_s{seed}', config, base)
            except ValueError:
                checks.append(f'reject_{label}_s{seed}')
            else:
                raise AssertionError(label)
    flags = ('all_passed', 'q_cpu_gpu_passed', 'raw_reference_bitwise_passed', 'conditional_topology_passed',
             'recovery_checks_passed', 'real_density_callback_passed', 'training_semantics_passed',
             'cold_start_rgb_wrongtime_short_checks_passed', 'all_inputs_unchanged')
    cases = []
    for label, mode, supervision, count in (('raw_ir', 'raw', 'first_ir_0.1', 601),
            ('conditional_ir', 'conditional', 'first_ir_0.1', 601), ('conditional_rgb', 'conditional', 'rgb_only', 2),
            ('conditional_wrongtime', 'conditional', 'first_ir_0.1', 2)):
        cases.append({'label': label, 'mode': mode, 'supervision': supervision, 'actual_iterations': count,
                      'rgb_observations': 4*count, 'ir_observations': 0 if supervision == 'rgb_only' else count,
                      'all_passed': True, 'callback_events': [{'actual_iteration': 600, 'callbacks': ['densify']}] if count == 601 else []})
    gate = {'schema': 'shape_topology.engineering_checks.v1', 'all_passed': True, 'gpu_requested': True,
            'original_bound_files_unchanged': True, 'numeric_contract': {'relative': 1e-8, 'zero_absolute': 1e-12,
                'threshold_epsilon': 0., 'comparison': 'Synthetic schema description'},
            'gpu': {**dict.fromkeys(flags, True), 'mode_results': cases}, 'bindings': {str(PROTOCOL.resolve()): 'a'*64}}
    validate_gate(gate)
    checks.append('full_engineering_schema_preserves_description_and_short_modes')
    for label, mutate in (('cpu_only_gate', lambda value: value.update(gpu_requested=False)),
                          ('classification_epsilon', lambda value: value['numeric_contract'].update(threshold_epsilon=1e-8)),
                          ('missing_real600', lambda value: value['gpu']['mode_results'][0].update(callback_events=[])),
                          ('missing_rgb_semantics', lambda value: value['gpu']['mode_results'].pop(2))):
        bad = copy.deepcopy(gate); mutate(bad)
        try:
            validate_gate(bad)
        except ValueError:
            checks.append('reject_' + label)
        else:
            raise AssertionError(label)
    refs = {'old_ir': 'val_ir_s0', 'old_uniform': 'val_uniform_s0',
            **{arm: f'val_shape_{arm}_s0' for arm in ('raw_rgb', 'raw_ir', 'q_rgb', 'q_wrongtime')}}
    flag_names = [f'primary_strictly_better_than_{label}' for label in refs]
    flag_names += [f'{metric}_{label}_{suffix}' for label in refs if label != 'old_uniform' for metric, suffix in
                   (('psnr_minus', 'at_least_negative_0_1'), ('vgg_minus', 'at_most_zero'))]
    decision = {'stage': 'seed0', 'status': 'eligible', 'candidate_quality_gates_evaluated': True,
                'all_inputs_unchanged_after_check': True, 'all_sixteen_passed': True, 'passing_candidates': ['q_ir'],
                'candidate_name': 'val_shape_q_ir_s0', 'reference_names': refs,
                'unrounded_metrics': {'candidate': {'primary': .009, 'PSNR': 30., 'LPIPS_VGG': .1},
                    **{label: {'primary': .01, 'PSNR': 30., 'LPIPS_VGG': .1} for label in refs}},
                'sixteen_gates': dict.fromkeys(flag_names, True),
                'candidate_minus_reference': {label: {'primary': .009-.01, 'PSNR': 0., 'LPIPS_VGG': 0.} for label in refs}}
    validate_seed0_decision(decision)
    checks.append('saved_seed0_scalar_flag_identity_consistency')
    for label, mutate in (('missing_saved_gate', lambda value: value['sixteen_gates'].pop(flag_names[0])),
                          ('forged_saved_alltrue', lambda value: value['sixteen_gates'].update({flag_names[0]: False})),
                          ('saved_scalar_disagrees', lambda value: value['unrounded_metrics']['candidate'].update(primary=.02)),
                          ('saved_difference_disagrees', lambda value: value['candidate_minus_reference']['old_ir'].update(PSNR=-.1))):
        bad = copy.deepcopy(decision); mutate(bad)
        try:
            validate_seed0_decision(bad)
        except ValueError:
            checks.append('reject_' + label)
        else:
            raise AssertionError(label)
    require('torch' not in sys.modules, 'CPU preparation test imported Torch')
    return {'cpu_self_test_passed': True, 'synthetic_only': True, 'checks': checks,
            'configs_generated': False, 'real_inputs_or_quality_read': False, 'torch_imported': False, 'script_sha256': sha(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true')
    group.add_argument('--configs-only', action='store_true')
    group.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    result = self_test() if args.self_test else configs_only() if args.configs_only else prepare()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
