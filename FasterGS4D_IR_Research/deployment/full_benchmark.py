"""UNUSED, DISABLED full06 draft; phase05B rejected on 2026-11-14.

No formal protocol/config/data/experiment was activated. The self-test is
synthetic, CPU-only, and writes no scientific artifacts. All operational CLI
actions are locked. This is preserved research scaffolding, not a validated
runner. Read-only review found unresolved upstream receipt/hash binding and
BaseException/child-termination handling; these must not be treated as verified.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'FasterGS4D_DTG_Aligned/data/HairDryerDark'
PROTOCOL = ROOT / 'reports/PROTOCOL_06_FULL.md'
PREREQUISITE = ROOT / 'reports/phase05_wrongtime_controls.json'
BINDING = ROOT / 'reports/full06_binding.json'
EXECUTION = ROOT / 'reports/full06_execution'
PRIMARY_DECISION = ROOT / 'reports/full06_primary_checks.json'
SOURCE_ROLES = {'rgb': 'rgb', 'ir': 'ir', 'paired': 'irbatch',
                'repeat': 'irrepeat', 'wrongtime': 'irwrongtime'}
PRIMARY = tuple(f'full06_{role}_s{seed}' for seed in (0, 1) for role in ('rgb', 'ir', 'paired'))
CONTROLS = tuple(f'full06_{role}_s{seed}' for seed in (0, 1) for role in ('repeat', 'wrongtime'))
REFERENCES = ('full06_dtg_reference', 'full06_legacy_ir_reference')
NAMES = [f'{i:05d}.png' for i in range(736)]
FULL_MANIFEST_SHA = 'fd2d616d9c9a9e44a834abb6cacbb9cf3eb6cbf922e5e8b8b017f70a0f223f46'
PLY_SHA = '297c4a62c72910bd8668be5999f9819f299d59f4f0350721c711ee894e210542'
CANDIDATE_CLOSED = True


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def file_record(path):
    path = Path(path).resolve()
    return {'sha256': sha256(path), 'bytes': path.stat().st_size}


def add_file(files, path):
    path = Path(path).resolve()
    record = file_record(path)
    require(str(path) not in files or files[str(path)] == record, f'Input changed during binding: {path}')
    files[str(path)] = record
    return record


def verify_files(files):
    for path, expected in files.items():
        require(file_record(path) == expected, f'Frozen file changed: {path}')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def environment_identity():
    packages = {}
    for name in ('torch', 'torchvision', 'numpy', 'scipy', 'Pillow'):
        packages[name] = importlib.metadata.version(name)
    return {'python': sys.version, 'executable': str(Path(sys.executable).resolve()), 'packages': packages}


def require_committed(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), 'Committed artifact must be in this repository')
    saved = subprocess.check_output(['git', 'show', f'HEAD:{path.relative_to(ROOT).as_posix()}'], cwd=ROOT)
    require(saved == path.read_bytes(), f'Artifact must be frozen in HEAD before activation: {path}')


def normalized_manifest(original, source):
    require((original['width'], original['height']) == (320, 240), 'Expected 320x240')
    result = copy.deepcopy(original)
    for split in ('train', 'test'):
        require(len(original[split]) == 736, 'Expected 736 train/test rows')
        for i, row in enumerate(original[split]):
            camera = 'left' if (i % 2 == 0) == (split == 'train') else 'right'
            for kind, folder in (('rgb', 'rgb'), ('thermal', 'thermal')):
                expected = f'Hair_dryer_dark_{camera}_{kind}_{i:04d}.png'
                require(Path(row[kind]).name == expected, f'Wrong {split} semantic row {i}')
                result[split][i][kind] = str((source / folder / row[kind]).resolve())
            require(row['timestamp'] == i / 736, 'Timestamp order changed')
            before, after = copy.deepcopy(row), copy.deepcopy(result[split][i])
            for key in ('rgb', 'thermal'):
                del before[key], after[key]
            require(before == after, 'Normalization changed non-path metadata')
    return result


def wrongtime_manifest(full):
    derived = copy.deepcopy(full)
    groups = {camera: [i for i, row in enumerate(full['train']) if f'_{camera}_rgb_' in row['rgb']]
              for camera in ('left', 'right')}
    mapping = []
    require(all(len(indices) == 368 for indices in groups.values()), 'Wrong camera group sizes')
    target_rows = {}
    for camera, indices in groups.items():
        for j, source_row in enumerate(indices):
            target_rows[source_row] = indices[(j + 184) % 368]
    for source_row in range(736):
        target_row = target_rows[source_row]
        require(target_row != source_row and target_rows[target_row] == source_row, 'Permutation is not fixed-point-free involution')
        require(target_row == (source_row + 368) % 736, 'Wrong temporal offset')
        derived['train'][source_row]['thermal'] = full['train'][target_row]['thermal']
        mapping.append({'source_row': source_row, 'target_train_row': target_row,
                        'source_thermal': full['train'][source_row]['thermal'],
                        'assigned_thermal': full['train'][target_row]['thermal']})
    require(derived['test'] == full['test'], 'Wrongtime changed test metadata')
    return derived, mapping


def validate_activation(record):
    require(record.get('mode') == 'complete_evaluation' and record.get('stage') == 'wrongtime'
            and record.get('status') == 'eligible' and record.get('eligible_for_next_preregistered_stage') is True
            and record.get('wrongtime_quality_gates_evaluated') is True,
            'Complete eligible phase05B report required; preflight/partial records cannot activate full06')


def check_prerequisite():
    require(PROTOCOL.is_file(), f'Formal protocol is absent: {PROTOCOL}')
    require_committed(PROTOCOL)
    record = read_json(PREREQUISITE)
    validate_activation(record)
    import check_phase05_wrongtime as checker
    require(record['checker_sha256'] == sha256(Path(checker.__file__)), 'Frozen 05B checker hash differs')
    actual = checker.check(False, Path(record['binding_report']))
    validate_activation(actual)
    comparable = {k: v for k, v in record.items() if k not in ('checker_sha256', 'git_commit_at_check')}
    require(actual == comparable, 'Completed 05B report does not reproduce from its bound inputs')
    return {'path': str(PREREQUISITE), 'sha256': sha256(PREREQUISITE),
            'checker_sha256': record['checker_sha256'],
            'verified_input_hash_map_sha256': record['all_verified_input_hash_map_sha256']}


def reference_definitions():
    dtg = ROOT.parent / 'DTG/output/hairdryer_dark_30k_s0'
    legacy = ROOT.parent / 'FasterGS4D_DTG_Aligned/output/FasterGS4D/ir_2026-11-13-01-10-08'
    values = {}
    for name, model, checkpoint, expected, label in (
        (REFERENCES[0], dtg, dtg / 'chkpnt30000.pth', '38ec837a24d966cb27cacd1ecf99769b47e9d8a4a7d1f512e100e269dd7a8f26', 'dtg'),
        (REFERENCES[1], legacy, legacy / 'checkpoints/final.pt', 'ab22577f0bb7a6f1ce2898ab26fa551d4c3ff6f50d6f07fc6854a2e53cca0f0a', 'ir01')):
        evaluation = model / 'test/ours_30000'
        values[name] = {'model_path': str(model), 'checkpoint_path': str(checkpoint),
                        'checkpoint_sha256': expected, 'renders': str(evaluation / 'test_rgb/renders'),
                        'gt': str(evaluation / 'test_rgb/gt'), 'thermal': str(evaluation / 'test_thermal/gt'),
                        'legacy_roi_summary': str(ROOT / f'reports/diagnosis/{label}_fixed_regions.json'),
                        'legacy_roi_per_view': str(ROOT / f'reports/diagnosis/{label}_fixed_regions_per_view.json')}
    return values


def image_files(inputs, manifest, *, copied_targets):
    """Decode all PNGs; references need pixel equality, copied targets byte equality."""
    from PIL import Image
    files = {}
    for kind in ('renders', 'gt', 'thermal'):
        directory = Path(inputs[kind])
        require(sorted(p.name for p in directory.glob('*.png')) == NAMES, f'Incomplete/extra {kind}: {directory}')
        for i, name in enumerate(NAMES):
            path = directory / name
            add_file(files, path)
            with Image.open(path) as opened:
                require(opened.format == 'PNG' and opened.size == (320, 240) and opened.mode in ('RGB', 'RGBA'), f'Invalid PNG: {path}')
                opened.load()
                pixels = opened.convert('RGB').tobytes()
            if kind != 'renders':
                source = Path(manifest['test'][i]['rgb' if kind == 'gt' else 'thermal'])
                if copied_targets:
                    require(path.read_bytes() == source.read_bytes(), f'Copied target bytes differ: {path}')
                else:
                    with Image.open(source) as opened:
                        require(opened.size == (320, 240) and opened.convert('RGB').tobytes() == pixels,
                                f'Fixed-reference GT pixels differ: {path}')
    return files


def prepare():
    require(not CANDIDATE_CLOSED, 'Phase05B rejected; this unused draft cannot prepare full06')
    import yaml
    prerequisite = check_prerequisite()
    outputs = [BINDING, ROOT / 'data/full06', ROOT / 'data/full06_wrongtime']
    outputs += [ROOT / 'configs' / f'{name}.yaml' for name in (*PRIMARY, *CONTROLS)]
    outputs += [ROOT / 'reports' / name for name in (*PRIMARY, *CONTROLS, *REFERENCES)]
    require(not EXECUTION.exists() and not any(p.exists() for p in outputs), 'Preparation refuses existing full06 outputs; preserve and inspect any partial attempt')
    require(all(not list((ROOT / 'output/FasterGS4D').glob(name + '_*')) for name in (*PRIMARY, *CONTROLS)), 'Old full06 model directory exists')
    require(sha256(SOURCE / 'alignment.json') == FULL_MANIFEST_SHA and sha256(SOURCE / 'points3d.ply') == PLY_SHA, 'Fixed full source changed')
    original = read_json(SOURCE / 'alignment.json')
    full = normalized_manifest(original, SOURCE)
    wrong, mapping = wrongtime_manifest(full)
    files = {}
    for path in (PROTOCOL, PREREQUISITE, SOURCE / 'alignment.json', SOURCE / 'points3d.ply', Path(sys.executable)):
        add_file(files, path)
    training_sources = {p: sha256(ROOT / p) for p in git('ls-files', 'src').splitlines()}
    require(bool(training_sources), 'No tracked training sources')
    for path in training_sources:
        add_file(files, ROOT / path)
    deployment_files = [p for p in (ROOT / 'deployment').rglob('*') if p.is_file() and p.suffix in ('.py', '.ps1')]
    require(ROOT / 'deployment/check_full_benchmark.py' in deployment_files, 'Independent full checker must exist before preparation')
    dependency_files = [ROOT.parent / 'DTG/utils/loss_utils.py', ROOT.parent / 'DTG/utils/image_utils.py']
    dependency_files += list((ROOT.parent / 'DTG/.runtime/packages/lpips').rglob('*.py'))
    runtime = ROOT.parent / 'DTG/.runtime'
    lpips_weights = [runtime / 'packages/lpips/weights/v0.1' / (net + '.pth') for net in ('alex', 'vgg')]
    lpips_weights += [runtime / 'torch/hub/checkpoints' / name for name in ('alexnet-owt-7be5be79.pth', 'vgg16-397923af.pth')]
    dependency_files += lpips_weights
    for path in (*deployment_files, *dependency_files):
        add_file(files, path)
    for split in ('train', 'test'):
        for row in full[split]:
            for kind in ('rgb', 'thermal'):
                add_file(files, row[kind])
    for row in mapping:
        row['assigned_ir_sha256'] = files[str(Path(row['assigned_thermal']).resolve())]['sha256']
        row['source_ir_sha256'] = files[str(Path(row['source_thermal']).resolve())]['sha256']
    references = reference_definitions()
    for reference in references.values():
        require(sha256(reference['checkpoint_path']) == reference['checkpoint_sha256'], 'Fixed reference weight changed')
        for key in ('checkpoint_path', 'legacy_roi_summary', 'legacy_roi_per_view'):
            add_file(files, reference[key])
        files.update(image_files(reference, full, copied_targets=False))
    for name, expected in ((REFERENCES[0], '148d2e5c39669dc8e3b7422fae6beb40471030de25ffbb64b0679315e94e073b'),
                           (REFERENCES[1], 'c90bb372eafd2bd157ec55cb59eaee1a515418b6d35a26347f9edee83f5a003d')):
        require(sha256(references[name]['legacy_roi_summary']) == expected, 'Fixed legacy ROI anchor changed')
    runtime_binaries = [Path(sys.prefix) / p for p in ('python311.dll', 'Library/bin/torch_cpu.dll', 'Library/bin/torch_python.dll',
                       'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd')]
    for path in runtime_binaries:
        add_file(files, path)
    dtg = Path(references[REFERENCES[0]]['model_path'])
    for filename, expected in (('point_cloud.ply', '1d546f040c6c8681a887191a2e25d5521c7351f5427ab96ead5889bae038b925'),
                               ('deformation.pth', 'f605bdd9b6b77d671d7a2eaec894a3fdf6a4249c476946726719d670a97bde52')):
        require(add_file(files, dtg / 'point_cloud/iteration_30000' / filename)['sha256'] == expected, 'Fixed DTG export changed')
    planned_configs, runs = {}, {}
    for name in (*PRIMARY, *CONTROLS):
        role, seed_text = name.removeprefix('full06_').rsplit('_s', 1)
        seed = int(seed_text)
        source_name = f'val_{SOURCE_ROLES[role]}_s{seed}'
        source_path = ROOT / 'configs' / f'{source_name}.yaml'
        config = yaml.safe_load(source_path.read_text())
        require(config['GLOBAL']['RANDOM_SEED'] == seed and config['TRAINING']['NUM_ITERATIONS'] == 30000
                and config['TRAINING']['LOAD_CHECKPOINT'] is None and config['TRAINING']['BATCH_SIZE'] == 4
                and config['TRAINING']['GUIDANCE_MODE'] == 'none' and config['TRAINING']['MAX_GAUSSIANS'] == 1500000,
                f'Source config does not match full protocol: {source_name}')
        require(config['TRAINING']['THERMAL_WEIGHT'] == (0. if role == 'rgb' else .1)
                and config['TRAINING'].get('THERMAL_BATCH_MODE', 'first') ==
                ('repeat_first' if role == 'repeat' else 'paired' if role in ('paired', 'wrongtime') else 'first'), 'Wrong source arm')
        dataset = ROOT / ('data/full06_wrongtime' if role == 'wrongtime' else 'data/full06')
        source_hash = add_file(files, source_path)['sha256']
        config['TRAINING']['MODEL_NAME'], config['DATASET']['PATH'] = name, dataset.as_posix()
        planned_configs[name] = yaml.safe_dump(config, sort_keys=False)
        runs[name] = {'role': role, 'seed': seed, 'group': 'primary' if name in PRIMARY else 'controls',
                      'config_path': str(ROOT / 'configs' / f'{name}.yaml'),
                      'source_val_config': str(source_path), 'source_val_config_sha256': source_hash,
                      'dataset_path': str(dataset)}
    verify_files(files)  # Validate everything before writing any derived file.
    datasets = {}
    for label, path, manifest in (('full', ROOT / 'data/full06', full), ('wrongtime', ROOT / 'data/full06_wrongtime', wrong)):
        path.mkdir()
        write_new(path / 'alignment.json', manifest)
        with (path / 'points3d.ply').open('xb') as stream:
            stream.write((SOURCE / 'points3d.ply').read_bytes())
        datasets[label] = {'path': str(path), 'manifest_sha256': add_file(files, path / 'alignment.json')['sha256'],
                           'ply_sha256': add_file(files, path / 'points3d.ply')['sha256']}
    for name, content in planned_configs.items():
        path = Path(runs[name]['config_path'])
        with path.open('x', encoding='utf-8') as stream:
            stream.write(content)
        runs[name]['config_sha256'] = add_file(files, path)['sha256']
    binding = {'schema': 'full06.binding.v1', 'protocol': {'path': str(PROTOCOL), 'sha256': sha256(PROTOCOL)},
               'prerequisite': prerequisite, 'frozen_files': files, 'training_source_hashes': training_sources,
               'datasets': datasets, 'runs': runs, 'references': references, 'mapping': mapping,
               'environment': environment_identity(), 'git_commit_at_prepare': git('rev-parse', 'HEAD'),
               'evaluation': {'device': 'cuda', 'threads': 4, 'lpips': ['vgg', 'alex'],
                              'lpips_weight_paths': [str(p) for p in lpips_weights]},
               'dependency_binding_scope': {'binaries': [str(p) for p in runtime_binaries],
                   'note': 'Bound Python/torch CPU+Python DLLs and Faster backend, LPIPS source/weights, DTG metric utils and package versions; not every CUDA/driver/OS dependency byte.'},
               'primary_order': list(PRIMARY), 'controls_order': list(CONTROLS),
               'path_normalization_only': True, 'source_images_modified_or_copied': False}
    verify_files(files)
    write_new(BINDING, binding)
    return {'prepared': True, 'binding': str(BINDING), 'binding_sha256': sha256(BINDING), 'training_started': False}


def load_binding(path=BINDING):
    binding = read_json(path)
    require(binding.get('schema') == 'full06.binding.v1', 'Unknown binding schema')
    require(binding['primary_order'] == list(PRIMARY) and binding['controls_order'] == list(CONTROLS), 'Frozen order changed')
    return binding


def verify_binding(binding, path=BINDING):
    require(Path(path).resolve() == BINDING.resolve(), 'Use the registered full06 binding path')
    require(binding == load_binding(path), 'Binding object differs from disk')
    require(binding['protocol'] == {'path': str(PROTOCOL), 'sha256': sha256(PROTOCOL)}, 'Formal protocol binding changed')
    require(binding['prerequisite']['sha256'] == sha256(PREREQUISITE), 'Completed 05B binding changed')
    require(binding['prerequisite'] == check_prerequisite(), '05B prerequisite no longer reproduces')
    require(binding['environment'] == environment_identity(), 'Runtime identity changed')
    verify_files(binding['frozen_files'])
    return {'binding_sha256': sha256(path), 'frozen_files_verified': len(binding['frozen_files']), 'gpu_used': False}


def attempt_directories(name, stage):
    require(name in (*PRIMARY, *CONTROLS, *REFERENCES) and stage in ('train', 'render', 'evaluate'), 'Unknown execution identity')
    return sorted((EXECUTION / name / stage).glob('attempt_*'))


def completion_receipt(name, stage):
    attempts = attempt_directories(name, stage)
    if not attempts:
        raise FileNotFoundError(f'No terminal execution receipt: {name}/{stage}')
    path = attempts[-1] / 'outcome.json'
    record = read_json(path)
    require(record['name'] == name and record['stage'] == stage and record['binding_sha256'] == sha256(BINDING), f'Receipt identity differs: {path}')
    if record['status'] not in ('complete', 'accepted_complete'):
        raise FileNotFoundError(f'Latest stage is not accepted complete: {path}')
    if record['status'] == 'complete':
        require(record['exit_code'] == 0, 'Nonzero process exit cannot be labelled complete')
    if stage == 'evaluate':
        command = record['command']
        require('--skip-lpips' not in command and command[command.index('--device') + 1] == 'cuda'
                and command[command.index('--threads') + 1] == '4', 'Evaluation command changed device/threads/LPIPS')
    return {**record, '_receipt_path': str(path)}


def evaluation_artifacts(name, inputs, *, legacy=None, directory=None):
    from compare_results import validate_run
    directory = Path(directory) if directory is not None else ROOT / 'reports' / name
    summary, views = read_json(directory / 'metrics.json'), read_json(directory / 'metrics_per_view.json')
    require(summary['frames'] == 736 and sorted(views) == NAMES and summary['protocol']['lpips_skipped'] is False, 'Incomplete full metrics or skipped LPIPS')
    require(summary['device'] == 'cuda', 'Evaluation device differs from fixed full06 call')
    require(all(row['shape'] == [240, 320, 3] for row in views.values()), 'Evaluation resolution changed')
    require(all(Path(summary['inputs'][key]).resolve() == Path(inputs[key]).resolve() for key in ('renders', 'gt', 'thermal')), 'Unrelated evaluator inputs')
    validate_run(name, summary, views)
    require(all(key in summary['full'] and summary['full'][key] is not None for key in ('LPIPS_VGG', 'LPIPS_ALEX')), 'Missing LPIPS')
    if legacy:
        old, old_views = read_json(legacy['legacy_roi_summary']), read_json(legacy['legacy_roi_per_view'])
        require(summary['gt_sha256'] == old['gt_sha256'] and summary['thermal_sha256'] == old['thermal_sha256'], 'Fixed target pixel hashes changed')
        require(summary['regions'] == old['regions'] and summary['full']['gradient_MAE'] == old['full']['gradient_MAE'], 'Fixed reference ROI summary changed')
        require(set(views) == set(old_views) and all(views[n]['regions'] == old_views[n]['regions']
                and views[n]['full_gradient'] == old_views[n]['full_gradient'] for n in NAMES), 'Fixed reference ROI sufficient statistics changed')
    return {'summary': summary, 'per_view': views,
            'artifact_sha256': {str(directory / filename): sha256(directory / filename)
                                for filename in ('metrics.json', 'metrics_per_view.json')}}


def verify_run_artifacts(binding, name, require_render=False, require_evaluation=False):
    require(name in binding['runs'], 'Unknown full06 run')
    spec = binding['runs'][name]
    report = ROOT / 'reports' / name
    run, launch = read_json(report / 'run.json'), read_json(report / 'launch.json')
    require(run['name'] == name and run['seed'] == spec['seed'] and run['iterations'] == 30000
            and run['train_views'] == run['eval_views'] == 736, 'Run identity/budget/split differs')
    require(run['resumed_from'] is None and run['resume_iteration'] == 0 and launch['resume'] is None, 'Scratch only; recovery chain requires separate review')
    require(run['config_sha256'] == launch['config_sha256'] == spec['config_sha256'] and run['config_unchanged'] is True,
            'Runtime config binding differs')
    require(run['source_hashes_at_launch'] == launch['source_hashes'] == binding['training_source_hashes']
            and run['sources_changed_during_run'] == [] and launch['git_commit'] == run['git_commit'], 'Runtime source binding differs')
    require(run['guidance_mode'] == 'none' and run['thermal_weight'] == (0. if spec['role'] == 'rgb' else .1)
            and 0 < run['gaussians'] <= 1500000, 'Mode/cap differs')
    model, checkpoint = Path(run['model_path']).resolve(), Path(run['checkpoint']['path']).resolve()
    require(model.is_relative_to(ROOT / 'output/FasterGS4D') and checkpoint == model / 'checkpoints/final.pt', 'Unrelated checkpoint')
    require(file_record(checkpoint) == {key: run['checkpoint'][key] for key in ('sha256', 'bytes')}, 'Final checkpoint differs')
    files = {str(report / filename): sha256(report / filename) for filename in ('run.json', 'launch.json')}
    files[str(checkpoint)] = run['checkpoint']['sha256']
    if spec['role'] in ('paired', 'repeat', 'wrongtime'):
        audit = read_json(report / 'thermal_batch_audit.json')
        mode = 'repeat_first' if spec['role'] == 'repeat' else 'paired'
        require(audit['mode'] == mode and audit['batch_size'] == 4 and audit['thermal_weight'] == .1
                and audit['steps'] == 30000 and audit['rgb_view_observations'] == audit['ir_view_observations'] == 120000
                and audit['max_step_coefficient_error'] == 0 and abs(audit['thermal_loss_coefficient_sum'] - 3000) <= 1e-7, 'Incomplete thermal audit')
        require(len(audit['first_eight_steps']) == 8, 'Missing scheduling audit')
        for i, step in enumerate(audit['first_eight_steps']):
            rgb = step['rgb_frame_indices']
            require(step['iteration'] == i and len(rgb) == 4 and all(type(v) is int and 0 <= v < 736 for v in rgb), 'Invalid scheduling rows')
            require(step['thermal_frame_indices'] == ([rgb[0]] * 4 if mode == 'repeat_first' else rgb)
                    and step['ir_loss_coefficients'] == [.025] * 4, 'Thermal scheduling differs')
        files[str(report / 'thermal_batch_audit.json')] = sha256(report / 'thermal_batch_audit.json')
    result = {'run': run, 'artifact_sha256': files, 'finite_parameters_scope': 'Renderer record, not a CPU model reload'}
    if require_render or require_evaluation:
        require(run.get('rendered_views') == 736 and run.get('parameters_finite') is True, 'Rendering incomplete or finite check absent')
        evaluation = model / 'evaluation'
        require(Path(run['evaluation_path']).resolve() == evaluation, 'Unrelated evaluation directory')
        inputs = {kind: str(evaluation / kind) for kind in ('renders', 'gt', 'thermal')}
        manifest = read_json(Path(spec['dataset_path']) / 'alignment.json')
        files.update({p: value['sha256'] for p, value in image_files(inputs, manifest, copied_targets=True).items()})
        if require_evaluation:
            receipt = completion_receipt(name, 'evaluate')
            metrics = evaluation_artifacts(name, inputs)
            require(all(receipt['artifact_sha256'].get(p) == h for p, h in metrics['artifact_sha256'].items()), 'Evaluation receipt does not bind published metrics')
            files.update(metrics.pop('artifact_sha256'))
            result.update(metrics)
    return result


def verify_reference_artifacts(binding, name, require_evaluation=True):
    require(name in binding['references'], 'Unknown fixed reference')
    reference = binding['references'][name]
    require(sha256(reference['checkpoint_path']) == reference['checkpoint_sha256'], 'Fixed weight differs')
    manifest = read_json(Path(binding['datasets']['full']['path']) / 'alignment.json')
    files = {p: value['sha256'] for p, value in image_files(reference, manifest, copied_targets=False).items()}
    files[reference['checkpoint_path']] = reference['checkpoint_sha256']
    result = {'artifact_sha256': files}
    if require_evaluation:
        receipt = completion_receipt(name, 'evaluate')
        metrics = evaluation_artifacts(name, reference, legacy=reference)
        require(all(receipt['artifact_sha256'].get(p) == h for p, h in metrics['artifact_sha256'].items()), 'Reference evaluation receipt differs')
        files.update(metrics.pop('artifact_sha256'))
        result.update(metrics)
    return result


def control_authorization(binding):
    saved = read_json(PRIMARY_DECISION)
    import check_full_benchmark as checker
    require(hasattr(checker, 'check_stage'), 'Independent artifact-aware primary checker is not implemented')
    actual = checker.check_stage('primary', binding_path=BINDING)
    for result in (saved, actual):
        require(result.get('stage') == 'primary' and result.get('status') == 'eligible'
                and result.get('eligible_for_controls') is True and result.get('binding_sha256') == sha256(BINDING),
                'Controls require complete primary eligibility; pure quality or pending is insufficient')
    require(saved['checker_sha256'] == sha256(Path(checker.__file__)), 'Primary decision uses another checker')
    require(saved['artifact_sha256'] == actual['artifact_sha256'], 'Primary decision artifact binding changed')
    for path, digest in saved['artifact_sha256'].items():
        require(sha256(path) == digest, f'Primary input changed: {path}')


def execution_inputs(binding, name):
    if name in REFERENCES:
        return binding['references'][name]
    run = read_json(ROOT / 'reports' / name / 'run.json')
    evaluation = Path(run['model_path']) / 'evaluation'
    return {key: str(evaluation / key) for key in ('renders', 'gt', 'thermal')}


def command_for(name, stage, attempt, inputs=None):
    prefix = [sys.executable, '-B', '-u']
    if stage in ('train', 'render'):
        return [*prefix, str(ROOT / 'deployment/run.py'), stage, name]
    return [*prefix, str(ROOT / 'deployment/evaluate.py'), '--renders', inputs['renders'],
            '--gt', inputs['gt'], '--thermal', inputs['thermal'], '--out', str(attempt / 'metrics.json'),
            '--device', 'cuda', '--threads', '4']


def publish_metrics(name, attempt):
    destination = ROOT / 'reports' / name
    destination.mkdir(exist_ok=True)
    for filename in ('metrics.json', 'metrics_per_view.json'):
        source, target = attempt / filename, destination / filename
        if target.exists():
            require(target.read_bytes() == source.read_bytes(), 'Refusing replacement of published scientific metrics')
        else:
            with target.open('xb') as stream:
                stream.write(source.read_bytes())


def stage_artifacts(binding, name, stage, attempt=None):
    if stage == 'evaluate':
        inputs = execution_inputs(binding, name)
        legacy = binding['references'][name] if name in REFERENCES else None
        return evaluation_artifacts(name, inputs, legacy=legacy, directory=attempt)
    return verify_run_artifacts(binding, name, require_render=stage == 'render')


def commit_paths(paths, message):
    relative = [Path(p).resolve().relative_to(ROOT).as_posix() for p in paths if Path(p).exists()]
    require(bool(relative), 'No scoped artifacts to archive')
    def allowed(filename):
        return any(filename == path or filename.startswith(path.rstrip('/') + '/') for path in relative)
    require(all(allowed(p) for p in git('diff', '--cached', '--name-only').splitlines()),
            'Unrelated staged changes exist; preserve artifacts and finish the scoped Git commit separately')
    subprocess.run(['git', 'add', '-f', '--', *relative], cwd=ROOT, check=True)
    if subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=ROOT).returncode == 1:
        subprocess.run(['git', 'commit', '-m', message], cwd=ROOT, check=True)


def finalize_training(binding, name):
    verify_run_artifacts(binding, name)
    report = ROOT / 'reports' / name
    archived = report / 'git_lfs_checkpoint.json'
    if not archived.exists():
        subprocess.run([sys.executable, '-B', str(ROOT / 'deployment/archive_checkpoint.py'), name], cwd=ROOT, check=True)
    info, run = read_json(archived), read_json(report / 'run.json')
    require(info['storage'] == 'local Git LFS' and info['pushed'] is False
            and info['sha256'] == run['checkpoint']['sha256'] == sha256(ROOT / info['path']), 'LFS archive identity differs')
    commit_paths([report, EXECUTION / name, ROOT / 'artifacts' / name], f'experiment: archive {name} completed training')


def preserved_move(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    require(source.is_relative_to(ROOT) and destination.is_relative_to(ROOT) and source != ROOT
            and source != destination and not destination.exists(), 'Unsafe or overwriting preservation move')
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)


def next_attempt(name, stage):
    previous = attempt_directories(name, stage)
    path = EXECUTION / name / stage / f'attempt_{len(previous) + 1:04d}'
    path.mkdir(parents=True, exist_ok=False)
    return path, previous


def ensure_stage_order(binding, name, stage):
    group = CONTROLS if name in CONTROLS else PRIMARY
    if name in CONTROLS:
        control_authorization(binding)
    if stage in ('render', 'evaluate'):
        for member in group:
            completion_receipt(member, 'train')
            verify_run_artifacts(binding, member)
            require((ROOT / 'reports' / member / 'git_lfs_checkpoint.json').is_file(), 'Training must be archived first')
    if stage == 'evaluate':
        for member in group:
            completion_receipt(member, 'render')
            verify_run_artifacts(binding, member, require_render=True)


def run_stage(binding, name, stage, *, retry=False):
    verify_binding(binding)
    ensure_stage_order(binding, name, stage)
    previous = attempt_directories(name, stage)
    if previous:
        require(retry, 'A stage attempt already exists; use explicit retry or accept-complete')
        old = read_json(previous[-1] / 'outcome.json')  # Missing means possible live/interrupted process: fail closed.
        require(old['status'] == 'failed', 'Only a terminal failed stage can be retried')
        require(stage != 'train', 'Training restart/recovery requires a separate state audit; first valid final must be retained')
        try:
            stage_artifacts(binding, name, stage, previous[-1] if stage == 'evaluate' else None)
        except (FileNotFoundError, ValueError, KeyError):
            pass
        else:
            raise ValueError('First complete artifacts already exist: use explicit accept-complete, never regenerate them')
    else:
        require(not retry, 'No failed attempt exists')
    report = ROOT / 'reports' / name
    if stage == 'train':
        require(name not in REFERENCES and not report.exists()
                and not list((ROOT / 'output/FasterGS4D').glob(name + '_*')), 'Scratch run refuses existing output or recovery state')
    if stage == 'render':
        verify_run_artifacts(binding, name)
    if stage == 'evaluate':
        require(not (report / 'metrics.json').exists() and not (report / 'metrics_per_view.json').exists(),
                'Published metrics exist; complete/partial publication needs explicit accept-complete, not re-evaluation')
    attempt, _ = next_attempt(name, stage)
    if (report / 'run.json').exists():
        shutil.copyfile(report / 'run.json', attempt / 'run_before.json')
    if stage == 'render':
        evaluation = Path(read_json(report / 'run.json')['model_path']) / 'evaluation'
        if evaluation.exists():
            require(retry, 'Existing render directory requires explicit failure handling')
            preserved_move(evaluation, attempt / 'preserved_partial_evaluation')
    inputs = execution_inputs(binding, name) if stage == 'evaluate' else None
    command = command_for(name, stage, attempt, inputs)
    launch = {'name': name, 'stage': stage, 'command': command, 'binding_sha256': sha256(BINDING),
              'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'launcher_pid': os.getpid(),
              'retry_of': str(previous[-1]) if previous else None}
    write_new(attempt / 'launch.json', launch)
    env = dict(os.environ, TORCH_HOME=str(ROOT.parent / 'DTG/.runtime/torch'), PYTHONIOENCODING='utf-8',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    code, error, artifacts = None, None, {}
    try:
        with (attempt / 'stdout.log').open('x', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                write_new(attempt / 'process.json', {'pid': child.pid, 'parent_pid': os.getpid()})
            finally:
                code = child.wait()  # Always establish real process termination, even if metadata writing failed.
        verify_binding(binding)
        require(code == 0, f'Process failed with exit {code}; output presence is not process success')
        artifacts = stage_artifacts(binding, name, stage, attempt if stage == 'evaluate' else None)['artifact_sha256']
        if stage == 'evaluate':
            publish_metrics(name, attempt)
            artifacts = stage_artifacts(binding, name, stage)['artifact_sha256']
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        if (report / 'run.json').exists():
            shutil.copyfile(report / 'run.json', attempt / 'run_after.json')
        outcome = {**launch, 'status': 'failed' if error else 'complete', 'exit_code': code,
                   'error': error, 'artifact_sha256': artifacts,
                   'stdout_sha256': sha256(attempt / 'stdout.log') if (attempt / 'stdout.log').exists() else None,
                   'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write_new(attempt / 'outcome.json', outcome)
    if error:
        commit_paths([attempt, report], f'experiment: preserve {name} {stage} failed attempt')
        raise RuntimeError(error)
    if stage == 'train':
        finalize_training(binding, name)
    else:
        commit_paths([attempt, report], f'experiment: record {name} {stage}')


def accept_complete(binding, name, stage):
    """Explicit CPU artifact adoption; original nonzero outcome is never changed."""
    verify_binding(binding)
    ensure_stage_order(binding, name, stage)
    prior = attempt_directories(name, stage)
    require(bool(prior), 'No failed attempt to audit')
    old = read_json(prior[-1] / 'outcome.json')
    require(old['status'] == 'failed', 'Only a terminal failed attempt may be audited')
    artifact_source = prior[-1] if stage == 'evaluate' else None
    artifacts = stage_artifacts(binding, name, stage, artifact_source)['artifact_sha256']
    if stage == 'evaluate':
        publish_metrics(name, prior[-1])
        artifacts = stage_artifacts(binding, name, stage)['artifact_sha256']
    verify_binding(binding)
    attempt, _ = next_attempt(name, stage)
    write_new(attempt / 'outcome.json', {'name': name, 'stage': stage, 'status': 'accepted_complete',
              'binding_sha256': sha256(BINDING), 'command': old['command'], 'exit_code': old['exit_code'],
              'original_failed_attempt': str(prior[-1]), 'original_outcome_sha256': sha256(prior[-1] / 'outcome.json'),
              'artifact_sha256': artifacts, 'process_exit_reclassified': False, 'gpu_used_for_acceptance': False})
    if stage == 'train':
        finalize_training(binding, name)
    else:
        commit_paths([attempt, ROOT / 'reports' / name], f'experiment: audit complete artifacts after {name} {stage} failure')


def execute_group(binding, group, stage):
    names = PRIMARY if group == 'primary' else CONTROLS
    if group == 'controls':
        control_authorization(binding)
    if stage == 'evaluate' and group == 'primary':
        names = (*names, *REFERENCES)
    for name in names:
        if attempt_directories(name, stage):
            completion_receipt(name, stage)  # Never skip by mere existence of run/metrics files.
            if stage == 'evaluate':
                (verify_reference_artifacts if name in REFERENCES else verify_run_artifacts)(binding, name, require_evaluation=True)
            else:
                verify_run_artifacts(binding, name, require_render=stage == 'render')
                if stage == 'train':
                    finalize_training(binding, name)
            continue
        run_stage(binding, name, stage)


def self_test():
    source = Path('E:/synthetic_full06')
    original = {'width': 320, 'height': 240, 'train': [], 'test': []}
    for split in ('train', 'test'):
        for i in range(736):
            cam = 'left' if (i % 2 == 0) == (split == 'train') else 'right'
            original[split].append({'rgb': f'Hair_dryer_dark_{cam}_rgb_{i:04d}.png',
                'thermal': f'Hair_dryer_dark_{cam}_thermal_{i:04d}.png', 'timestamp': i / 736,
                'focal': 1., 'c2w': [[1., 0.], [0., 1.]]})
    before = copy.deepcopy(original)
    full = normalized_manifest(original, source)
    wrong, mapping = wrongtime_manifest(full)
    assert original == before and full['test'] == wrong['test']
    assert all(Path(row['rgb']).is_absolute() and Path(row['thermal']).is_absolute() for split in ('train', 'test') for row in full[split])
    assert len(mapping) == 736 and all(row['target_train_row'] == (row['source_row'] + 368) % 736 for row in mapping)
    restored, _ = wrongtime_manifest(wrong)
    assert restored == full
    for i, (a, b) in enumerate(zip(full['train'], wrong['train'])):
        assert {k: v for k, v in a.items() if k != 'thermal'} == {k: v for k, v in b.items() if k != 'thermal'}
        assert a['thermal'] != b['thermal']
    valid = {'mode': 'complete_evaluation', 'stage': 'wrongtime', 'status': 'eligible',
             'eligible_for_next_preregistered_stage': True, 'wrongtime_quality_gates_evaluated': True}
    validate_activation(valid)
    rejected = 0
    for key, value in (('mode', 'preflight'), ('status', 'pending'), ('status', 'rejected'),
                       ('wrongtime_quality_gates_evaluated', False), ('eligible_for_next_preregistered_stage', False)):
        try:
            validate_activation({**valid, key: value})
        except ValueError:
            rejected += 1
    assert rejected == 5
    command = command_for(PRIMARY[0], 'train', Path('synthetic'))
    assert '--resume' not in command
    command = command_for(REFERENCES[0], 'evaluate', Path('synthetic'), {'renders': 'r', 'gt': 'g', 'thermal': 't'})
    assert command[-4:] == ['--device', 'cuda', '--threads', '4'] and '--skip-lpips' not in command
    assert 'torch' not in sys.modules
    return {'cpu_self_test_passed': True, 'synthetic_only': True, 'scientific_inputs_read': False,
            'files_written': False, 'torch_imported': False, 'mapping_rows': 736,
            'checks': ['path-only normalization', 'source metadata unchanged', 'opposite-camera full metadata',
                       'same-camera half-period involution', 'test metadata unchanged', 'only train thermal changed',
                       'five incomplete activation cases rejected', 'no resume command', 'fixed cuda/threads4/full LPIPS command']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'preflight', 'execute', 'retry', 'accept-complete', 'self-test'))
    parser.add_argument('--group', choices=('primary', 'controls'), default='primary')
    parser.add_argument('--stage', choices=('train_all', 'render_all', 'evaluate_all'))
    parser.add_argument('--name', choices=(*PRIMARY, *CONTROLS, *REFERENCES))
    args = parser.parse_args()
    if args.action == 'self-test':
        print(json.dumps(self_test(), indent=2))
        return
    require(not CANDIDATE_CLOSED, 'Phase05B rejected; all operational full06 actions remain disabled')
    if args.action == 'prepare':
        print(json.dumps(prepare(), indent=2))
        return
    binding = load_binding()
    if args.action == 'preflight':
        print(json.dumps(verify_binding(binding), indent=2))
        return
    if not args.stage or (args.action != 'execute' and not args.name):
        parser.error('Execution requires --stage; retry/accept-complete also require --name')
    stage = args.stage.removesuffix('_all')
    require(not (args.name in REFERENCES and stage != 'evaluate'), 'Frozen references may only be evaluated')
    verify_binding(binding)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    lock = EXECUTION / 'active.json'
    write_new(lock, {'pid': os.getpid(), 'action': args.action, 'stage': stage, 'group': args.group,
                     'name': args.name, 'binding_sha256': sha256(BINDING)})
    try:
        if args.action == 'execute':
            execute_group(binding, args.group, stage)
        elif args.action == 'retry':
            run_stage(binding, args.name, stage, retry=True)
        else:
            accept_complete(binding, args.name, stage)
    finally:
        lock.unlink()  # A crash leaves the lock: no automatic PID-based recovery/restart.


if __name__ == '__main__':
    main()
