"""Prepare protocol08 inputs after the real lifecycle gate; never train.

validate_launch is standard-library-only, reads no quality metrics, and returns a
stable binding shared by training/render/recovery. --self-test creates no configs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'reports/PROTOCOL_08_MOMENT_TRAINING.md'
GATE = ROOT / 'reports/moment_training_engineering_checks.json'
OPERATOR_GATE = ROOT / 'reports/moment_coupling_numerical_checks.json'
METADATA = ROOT / 'reports/moment_training_metadata.json'
SEED0_DECISION = ROOT / 'reports/moment_training_seed0_decision.json'
CHECKER = ROOT / 'deployment/check_moment_training_results.py'
MODES = {'joint': 'joint_control', 'sumsq': 'sumsq', 'noncancel': 'noncancel'}
CANDIDATES = ('sumsq', 'noncancel')
NAMES = tuple(f'val_moment_{role}_s{seed}' for seed in (0, 1) for role in MODES)
BASELINES = tuple(f'val_{role}_s{seed}' for seed in (0, 1) for role in ('ir', 'uniform', 'rgb'))
SHARED = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
          'left_isoclinic_rotations', 'right_isoclinic_rotations', 'opacities')
PRIVATE = ('sh_coefficients_0', 'sh_coefficients_rest', 'thermal_dc')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def identity(name):
    match = re.fullmatch(r'val_moment_(joint|sumsq|noncancel)_s([01])', name)
    require(match is not None, f'Unregistered moment run: {name}')
    return match[1], int(match[2])


def source_hashes():
    names = git('ls-files', 'src').decode().splitlines()
    require(names, 'No tracked source files')
    return {name: sha(ROOT / name) for name in names}


def committed(paths):
    names = [Path(path).resolve().relative_to(ROOT).as_posix() for path in paths]
    git('ls-files', '--error-unmatch', *names)
    require(subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *names], cwd=ROOT).returncode == 0,
            'Required inputs must be committed unchanged')


def verify_hashes(mapping):
    for path, expected in mapping.items():
        require(sha(path) == expected, f'Frozen input changed: {path}')


def merge_hashes(target, incoming):
    for path, digest in incoming.items():
        path = str(Path(path).resolve())
        require(path not in target or target[path] == digest, f'Conflicting binding: {path}')
        target[path] = digest


def validate_base(seed, config):
    training = config['TRAINING']
    require(config['GLOBAL']['RANDOM_SEED'] == seed and config['GLOBAL']['METHOD_TYPE'] == 'FasterGS4D'
            and config['GLOBAL']['DATASET_TYPE'] == 'DTGAligned', 'Wrong baseline seed/method/dataset')
    require(training['MODEL_NAME'] == f'val_ir_s{seed}', 'Wrong seed template')
    require('MOMENT_MODE' not in training, 'Baseline template unexpectedly changed to a moment mode')
    require(training['NUM_ITERATIONS'] == 30000 and training['BATCH_SIZE'] == 4 and training['MAX_GAUSSIANS'] == 1500000,
            'Wrong baseline training budget/cap')
    require(training['THERMAL_WEIGHT'] == .1 and training.get('THERMAL_BATCH_MODE', 'first') == 'first'
            and training['GUIDANCE_MODE'] == 'none' and not training.get('THERMAL_PROJECT', False)
            and not training.get('THERMAL_DYNAMIC', False), 'Unregistered baseline losses/IR schedule')
    require(training['LOAD_CHECKPOINT'] is None and training['RUN_VALIDATION'] is False, 'Expected cold initialization without online validation')
    require(training['LOSS'] == {'LAMBDA_L1': .8, 'LAMBDA_DSSIM': .2}, 'RGB loss changed')
    require(Path(config['DATASET']['PATH']).resolve() == ROOT / 'data/validation' and
            config['DATASET']['IMAGE_SCALE_FACTOR'] == 1., 'Validation dataset identity/scale changed')


def make_config(seed, role, base):
    require(role in MODES, 'Unknown mode')
    validate_base(seed, base)
    config = copy.deepcopy(base)
    config['TRAINING'].update(MODEL_NAME=f'val_moment_{role}_s{seed}', MOMENT_MODE=MODES[role])
    validate_config(config['TRAINING']['MODEL_NAME'], config, base)
    return config


def validate_config(name, config, base):
    role, seed = identity(name)
    validate_base(seed, base)
    require(config['GLOBAL']['RANDOM_SEED'] == seed and config['TRAINING']['MODEL_NAME'] == name and
            config['TRAINING'].get('MOMENT_MODE') == MODES[role], 'Wrong candidate seed/name/mode')
    restored = copy.deepcopy(config)
    restored['TRAINING'].pop('MOMENT_MODE')
    restored['TRAINING']['MODEL_NAME'] = base['TRAINING']['MODEL_NAME']
    require(restored == base, 'Only MODEL_NAME and added MOMENT_MODE may differ from the same-seed IR template')


def validate_gate(gate):
    require(gate['schema'] == 'moment_training.engineering_checks.v1' and gate['all_passed'] is True
            and gate['gpu_requested'] is True and gate['original_bound_files_unchanged'] is True,
            'Actual successful unchanged-input lifecycle GPU gate required')
    gpu = gate['gpu']
    require(gpu['all_passed'] is True and set(gpu['actual_trainer_modes']) == {'native', *MODES.values()},
            'Lifecycle gate did not cover all real Trainer modes')
    require(all(gpu[key] is True for key in ('same_gradient_reference_passed', 'schedule_not_modified',
                                           'recovery_checks_passed', 'topology_checks_passed')),
            'Lifecycle semantics/recovery/topology gate incomplete')
    require(isinstance(gate['bindings'], dict) and bool(gate['bindings']), 'Lifecycle gate has no input bindings')
    require(str(OPERATOR_GATE.resolve()) in gate['bindings'] and str(PROTOCOL.resolve()) in gate['bindings'],
            'Lifecycle gate omits operator gate/protocol08')


def prepare():
    import yaml
    require(not METADATA.exists(), 'Refusing to overwrite preparation metadata')
    committed([PROTOCOL, GATE, Path(__file__), CHECKER, ROOT / 'deployment/run.py'])
    gate = read_json(GATE)
    validate_gate(gate)
    verify_hashes(gate['bindings'])
    operator = read_json(OPERATOR_GATE)
    require(operator['all_passed'] is True and operator['joint_control_native_bitwise'] is True
            and operator['gpu_requested'] is True, 'Original operator gate is incomplete')
    sources = source_hashes()
    for name, digest in sources.items():
        require(gate['bindings'].get(str((ROOT / name).resolve())) == digest, f'Lifecycle gate source mismatch: {name}')
    planned, runs, inputs = {}, {}, {}
    protected = [PROTOCOL, GATE, OPERATOR_GATE, Path(__file__), CHECKER, ROOT / 'deployment/run.py',
                 ROOT / 'deployment/pipeline.py', ROOT / 'deployment/evaluate.py',
                 ROOT / 'deployment/compare_results.py', ROOT / 'deployment/check_phase05_controls.py',
                 ROOT / 'deployment/archive_checkpoint.py', ROOT / 'deployment/moment_run_lineage.py',
                 ROOT / 'deployment/check_moment_run_lineage.py', ROOT / 'reports/moment_run_lineage_cpu_checks.json']
    templates = {}
    for seed in (0, 1):
        path = ROOT / 'configs' / f'val_ir_s{seed}.yaml'
        templates[seed] = yaml.safe_load(path.read_text(encoding='utf-8'))
        validate_base(seed, templates[seed])
        protected.append(path)
        for role in MODES:
            name = f'val_moment_{role}_s{seed}'
            config = make_config(seed, role, templates[seed])
            target = ROOT / 'configs' / (name + '.yaml')
            raw = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
            require(not target.exists() or target.read_bytes() == raw, f'Refusing changed configuration: {target}')
            require(not (ROOT / 'reports' / name / 'launch.json').exists(), 'Preparation must precede phase08 launches')
            planned[target] = raw
            runs[name] = {'name': name, 'role': role, 'mode': MODES[role], 'seed': seed,
                          'config_path': str(target), 'config_sha256': hashlib.sha256(raw).hexdigest(),
                          'template_path': str(path), 'template_sha256': sha(path)}
    manifest_path = ROOT / 'data/validation/alignment.json'
    ply_path = manifest_path.with_name('points3d.ply')
    manifest = read_json(manifest_path)
    require(len(manifest['train']) == 644 and len(manifest['test']) == 92 and
            (manifest['width'], manifest['height']) == (320, 240), 'Wrong data split/resolution')
    protected.extend([manifest_path, ply_path])
    require(templates[0]['DATASET'] == templates[1]['DATASET'] and
            templates[0]['TRAINING']['THERMAL_ROOT'] == templates[1]['TRAINING']['THERMAL_ROOT'], 'Cross-seed data settings differ')
    thermal_root = Path(templates[0]['TRAINING']['THERMAL_ROOT']).resolve()
    image_hashes = {}
    for subset in ('train', 'test'):
        for frame in manifest[subset]:
            for path in (manifest_path.parent / 'rgb' / frame['rgb'], thermal_root / frame['thermal']):
                image_hashes[str(path.resolve())] = sha(path)
    baseline_files = {}
    for name in BASELINES:
        files = [ROOT / 'configs' / (name + '.yaml'), *[ROOT / 'reports' / name / item for item in
                 ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')]]
        launch = ROOT / 'reports' / name / 'launch.json'
        if launch.exists():
            files.append(launch)
        require(all(path.is_file() for path in files), f'Missing existing baseline artifacts: {name}')
        baseline_files[name] = {str(path.resolve()): sha(path) for path in files}
        protected.extend(files)
    inputs.update({str(path.resolve()): sha(path) for path in protected})
    merge_hashes(inputs, gate['bindings'])
    merge_hashes(inputs, operator['bindings'])
    merge_hashes(inputs, {str(ROOT / name): digest for name, digest in sources.items()})
    verify_hashes(inputs)
    verify_hashes(image_hashes)
    for path, raw in planned.items():
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(raw)
        inputs[str(path.resolve())] = sha(path)
    result = {'schema': 'moment_training.metadata.v1', 'prepared_before_launches': True,
              'protocol_path': str(PROTOCOL), 'protocol_sha256': sha(PROTOCOL),
              'engineering_gate_path': str(GATE), 'engineering_gate_sha256': sha(GATE),
              'operator_gate_path': str(OPERATOR_GATE), 'operator_gate_sha256': sha(OPERATOR_GATE),
              'engineering_gate_bindings': gate['bindings'], 'operator_gate_bindings': operator['bindings'],
              'source_hashes': sources, 'runs': runs, 'baseline_files': baseline_files,
              'dataset': {'path': str(manifest_path.parent), 'manifest_path': str(manifest_path),
                          'manifest_sha256': sha(manifest_path), 'ply_path': str(ply_path), 'ply_sha256': sha(ply_path),
                          'thermal_root': str(thermal_root), 'train_views': 644, 'eval_views': 92, 'resolution': [320, 240]},
              'dataset_image_sha256': image_hashes, 'inputs_sha256': inputs,
              'git_commit_at_preparation': git('rev-parse', 'HEAD').decode().strip(),
              'pixel_decoding_performed': False, 'quality_values_read': False,
              'seed0_order': ['val_moment_joint_s0', 'val_moment_sumsq_s0', 'val_moment_noncancel_s0'],
              'seed1_requires_complete_seed0_decision': str(SEED0_DECISION),
              'new_training_launched': False, 'torch_imported': 'torch' in sys.modules}
    require(not result['torch_imported'], 'Preparation imported Torch')
    with METADATA.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return {'prepared': True, 'metadata': str(METADATA), 'metadata_sha256': sha(METADATA), 'runs': list(runs)}


def verify_metadata(*, require_committed=True, images=True):
    metadata = read_json(METADATA)
    require(metadata['schema'] == 'moment_training.metadata.v1' and metadata['prepared_before_launches'] is True
            and set(metadata['runs']) == set(NAMES), 'Invalid phase08 preparation metadata')
    require(metadata['protocol_sha256'] == sha(PROTOCOL) and metadata['engineering_gate_sha256'] == sha(GATE)
            and metadata['operator_gate_sha256'] == sha(OPERATOR_GATE), 'Protocol/gate identities changed')
    gate = read_json(GATE)
    validate_gate(gate)
    require(metadata['engineering_gate_bindings'] == gate['bindings'], 'Lifecycle gate file map differs')
    verify_hashes(metadata['inputs_sha256'])
    require(source_hashes() == metadata['source_hashes'], 'Current tracked sources differ from frozen training sources')
    if images:
        verify_hashes(metadata['dataset_image_sha256'])
    if require_committed:
        committed([METADATA, PROTOCOL, GATE, Path(__file__), CHECKER,
                   *[Path(row['config_path']) for row in metadata['runs'].values()]])
    return metadata


def launch_binding(name, metadata, seed0_decision_hash=None):
    role, seed = identity(name)
    row = metadata['runs'][name]
    require((row['role'], row['seed'], row['mode']) == (role, seed, MODES[role]), 'Prepared run identity differs')
    return {'schema': 'moment_training.launch_binding.v1', 'name': name, 'seed': seed, 'mode': MODES[role],
            'metadata_sha256': sha(METADATA), 'config_sha256': row['config_sha256'],
            'protocol08_sha256': metadata['protocol_sha256'],
            'engineering_gate_sha256': metadata['engineering_gate_sha256'],
            'operator_gate_sha256': metadata['operator_gate_sha256'],
            'manifest_sha256': metadata['dataset']['manifest_sha256'], 'ply_sha256': metadata['dataset']['ply_sha256'],
            'seed0_decision_sha256': seed0_decision_hash if seed else None}


def validate_launch(name):
    """Read-only stable binding; hashes protected files without interpreting metrics."""
    role, seed = identity(name)
    metadata = verify_metadata()
    require(sha(metadata['runs'][name]['config_path']) == metadata['runs'][name]['config_sha256'], 'Run config changed')
    decision_hash = None
    if seed == 1:
        decision = read_json(SEED0_DECISION)
        require(decision['stage'] == 'seed0' and decision['status'] == 'eligible' and
                decision['candidate_quality_gates_evaluated'] is True and decision['all_inputs_unchanged_after_check'] is True,
                'Seed1 requires the complete passing seed0 decision')
        require(decision['metadata_sha256'] == sha(METADATA) and decision['checker_sha256'] == sha(CHECKER),
                'Seed0 decision metadata/checker binding changed')
        passed = decision['passing_candidates']
        require(passed and set(passed).issubset(CANDIDATES) and (role == 'joint' or role in passed),
                'This candidate did not pass the complete seed0 stage')
        verify_hashes(decision['input_sha256'])
        committed([SEED0_DECISION])
        decision_hash = sha(SEED0_DECISION)
    return launch_binding(name, metadata, decision_hash)


def self_test():
    checks = []
    for seed in (0, 1):
        base = {'GLOBAL': {'RANDOM_SEED': seed, 'METHOD_TYPE': 'FasterGS4D', 'DATASET_TYPE': 'DTGAligned'},
                'DATASET': {'PATH': str(ROOT / 'data/validation'), 'IMAGE_SCALE_FACTOR': 1.},
                'TRAINING': {'MODEL_NAME': f'val_ir_s{seed}', 'NUM_ITERATIONS': 30000, 'BATCH_SIZE': 4,
                            'MAX_GAUSSIANS': 1500000, 'THERMAL_WEIGHT': .1, 'GUIDANCE_MODE': 'none',
                            'LOAD_CHECKPOINT': None, 'RUN_VALIDATION': False, 'LOSS': {'LAMBDA_L1': .8, 'LAMBDA_DSSIM': .2}}}
        original = copy.deepcopy(base)
        for role in MODES:
            config = make_config(seed, role, base)
            require(base == original, 'Builder mutated template')
            validate_config(config['TRAINING']['MODEL_NAME'], config, base)
            checks.append(f'exact_two_field_diff_{role}_s{seed}')
        for label, mutate in (
            ('wrong_seed', lambda x: x['GLOBAL'].update(RANDOM_SEED=1 - seed)),
            ('weight_change', lambda x: x['TRAINING'].update(THERMAL_WEIGHT=.2)),
            ('mode_change', lambda x: x['TRAINING'].update(MOMENT_MODE='native'))):
            wrong = make_config(seed, 'sumsq', base)
            mutate(wrong)
            try:
                validate_config(f'val_moment_sumsq_s{seed}', wrong, base)
            except ValueError:
                checks.append(f'reject_{label}_s{seed}')
            else:
                raise AssertionError(label)
    require('torch' not in sys.modules, 'CPU self-test imported Torch')
    return {'cpu_self_test_passed': True, 'checks': checks, 'synthetic_only': True,
            'configs_generated': False, 'real_gate_or_quality_read': False, 'torch_imported': False,
            'script_sha256': sha(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    print(json.dumps(self_test() if args.self_test else prepare(), indent=2))


if __name__ == '__main__':
    main()
