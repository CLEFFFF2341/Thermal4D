"""Byte-level SHG process receipts. No Torch, image decoding or metric reading.

An entry's successful return is distinct from its parent's actual exit. Both
must agree. Existing receipts are never overwritten by this module.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deployment'))
from prepare_moment_training import require, sha, read_json, verify_hashes

PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
NATIVE = PYTHON.parent / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
FRAMES = tuple(f'{i:05d}.png' for i in range(92))


def resolved(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def record(path):
    path = resolved(path)
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def check_record(value):
    actual = record(value['path'])
    require(actual['sha256'] == value['sha256'], 'Receipt artifact SHA differs: '+str(value['path']))
    if 'bytes' in value:
        require(actual['bytes'] == value['bytes'], 'Receipt artifact size differs')
    return actual


def check_process(process, script):
    require(process.get('schema') == 'actual_process.v1', 'Missing actual-process schema')
    require(type(process.get('actual_exit_code')) is int and process['actual_exit_code'] == 0,
            'No successful actual process exit')
    require(bool(process.get('cwd')) and resolved(process['cwd']) == ROOT, 'Actual process cwd differs')
    command = process.get('command')
    require(isinstance(command, list) and len(command) >= 4 and all(isinstance(x, str) for x in command),
            'Missing actual command array')
    require(resolved(command[0]) == PYTHON.resolve() and command[1:3] == ['-B', '-u'] and
            resolved(command[3]) == resolved(script), 'Actual Python/entry command differs')
    require(type(process.get('pid')) is int and process['pid'] > 0 and
            bool(process.get('started_utc')) and bool(process.get('finished_utc')), 'Missing process identity/time')
    log = process.get('log')
    require(isinstance(log, dict), 'New SH processes require separate stdout/stderr byte receipts')
    for stream in ('stdout', 'stderr'):
        require(sha(resolved(log[stream+'_path'])) == log[stream+'_sha256'], 'Process log changed')
        if stream+'_gzip_path' in log:
            require(sha(resolved(log[stream+'_gzip_path'])) == log[stream+'_gzip_sha256'], 'Compressed process log changed')
    return command


def validate_guard_progress(value, binding, *, zero_start=False):
    from shg_entry_checks import guard_progress
    require(isinstance(value, dict) and value == guard_progress(value['before'], value['after']),
            'Guard counters/progress differ from their actual start/end states')
    if zero_start or binding['mode'] == 'native':
        require(all(item == 0 for key, item in value['before'].items() if key != 'schema'),
                'Guard starting state must be zero')
    if binding['mode'] == 'native':
        require(all(item == 0 for key, item in value['after'].items() if key != 'schema'),
                'Native mode unexpectedly used Guard work')
    return value


def validate_completion_fields(run, binding):
    """Pure field checks, independently synthetic-testable without any model."""
    require(run['schema'] == 'shg_training.run.v1' and run['complete'] is True and run['name'] == binding['name'] and
            type(run['iterations']) is int and run['iterations'] == 30000 and run['parameters_finite'] is True,
            'Not a completed finite 30000-step model')
    require(run['seed'] == binding['seed'] and run['sh_mode'] == binding['mode'] and run['sh_launch_binding'] == binding and
            run['thermal_weight'] == binding['thermal_weight'] and run['supervision'] == binding['supervision'] and
            run['config_sha256'] == binding['config_sha256'] and run['config_unchanged'] is True and
            run['source_hashes_at_launch'] == binding['source_hashes'] and run['sources_changed_during_run'] == [] and
            run['entrypoint_sha256'] == binding['entrypoint_sha256'] and run['entry_sources'] == binding['entry_sources'],
            'Training mode/config/source differs')
    require(run['rgb_sh_direction_policy'] == binding['rgb_sh_direction_policy'] == 'native_culled_exact_zero'
            and run['probe_seconds'] is None and bool(run['probe_time_scope']), 'Guard policy/cost scope differs')
    validate_guard_progress(run['guard_progress'], binding)
    require(run['train_views'] == 644 and run['eval_views'] == 92 and run['width'] == 320 and run['height'] == 240 and
            run['guidance_mode'] == 'none' and run['moment_mode'] == 'native' and run['shape_mode'] == 'raw' and
            run['capacity_mode'] == 'none' and run['host_loop'] == 'Methods.Base.Trainer.BaseTrainer.run',
            'Training split/algorithm/host loop differs')
    recovery = run['final_recovery']
    proof = recovery['optimizer_validation']
    from shg_entry_checks import RGB_GROUPS
    expected = set(RGB_GROUPS) | ({'thermal_dc'} if binding['thermal_weight'] else set())
    steps = proof['group_steps']
    require(type(recovery['next_iteration']) is int and recovery['next_iteration'] == 30000 and
            proof['schema'] == 'shg_training.optimizer_state.v1' and set(steps) == expected and
            all(type(step) is int and step == 30000 for step in steps.values()) and
            proof['parameter_aliases_valid'] is True and proof['parameters_and_moments_finite'] is True,
            'Incomplete precleanup recovery/Adam count/alias proof')
    return proof


def verify_success(report_dir, name, action, binding=None):
    require(action in ('train', 'render'), 'Unknown SH action')
    report_dir = resolved(report_dir)
    require(report_dir == ROOT / 'reports' / name, 'Unexpected SH report path')
    process = read_json(report_dir / f'{action}_process.json')
    command = check_process(process, ROOT / 'deployment/run_shg.py')
    require(command[4:6] == [action, name], 'Actual action/name differs')
    tail = command[6:]
    require(tail == [] or (action == 'train' and len(tail) == 2 and tail[0] == '--resume'),
            'Unexpected SH command suffix')
    path = resolved(process['entry_result_path'])
    require(path.parent == report_dir / 'entry_results' and path.stem.startswith(action+'_') and
            sha(path) == process['entry_result_sha256'], 'Missing/mismatched immutable entry result')
    entry = read_json(path)
    require(entry == read_json(report_dir / f'{action}_entry_result.json'), 'Canonical entry result differs')
    require(entry['schema'] == 'shg_training.entry_result.v1' and entry['name'] == name and entry['action'] == action and
            entry['complete'] is True and type(entry['success_return_code']) is int and entry['success_return_code'] == 0,
            'Entry did not complete successfully')
    require(entry['pid'] == process['pid'] and bool(entry.get('cwd')) and resolved(entry['cwd']) == ROOT,
            'Parent and entry process identities differ')
    # sys.argv excludes interpreter switches; compare the same executable/script/arguments.
    entry_command = entry['command']
    require(len(entry_command) == len(command)-2 and resolved(entry_command[0]) == resolved(command[0]) and
            resolved(entry_command[1]) == resolved(command[3]) and entry_command[2:] == command[4:],
            'Entry command differs from actual process command')
    if binding is None:
        from prepare_shg_training import validate_launch
        binding = validate_launch(name)
    require(entry['binding'] == binding and entry['entrypoint_sha256'] == binding['entrypoint_sha256'],
            'Successful entry used a different frozen binding')
    require(process['sh_launch_binding'] == binding and
            process['source_binding_before'] == process['source_binding_after'] and
            process['source_binding_before']['sh_launch_binding'] == binding and
            not process.get('child_still_running', False) and not process.get('postprocess_error') and
            not process.get('supervisor_error'), 'Actual process binding or postprocessing failed')
    verify_hashes(process['source_binding_before']['source_sha256'])
    check_record(entry['run_report'])
    require(resolved(entry['run_report']['path']) == report_dir / ('training_run.json' if action == 'train' else 'run.json'),
            'Entry run report path differs')
    check_record(entry['immutable_launch'])
    launch = read_json(entry['immutable_launch']['path'])
    require(launch['sh_launch_binding'] == binding and launch['sh_lineage']['launch_id'] == entry['launch_id'],
            'Entry launch identity differs')
    run = read_json(entry['run_report']['path'])
    validate_completion_fields(run, binding)
    runtime = run['loaded_runtime']
    require(resolved(runtime['python']) == PYTHON.resolve() and resolved(runtime['native']['path']) == NATIVE.resolve() and
            runtime['native']['sha256'] == NATIVE_SHA and runtime == launch['loaded_runtime'], 'Actually loaded native/Python differs')
    check_record(runtime['native'])
    from shg_entry_checks import verify_lineage
    lineage = verify_lineage(entry['immutable_launch'], report_dir, launch)
    require(lineage == run['sh_initialization'] and lineage['root_from_dataset'] is True and
            run['resumed_from'] == launch['resume'] and run['resume_iteration'] == launch['sh_lineage']['start_iteration'],
            'Training cold-start/recovery lineage differs')
    require(run['guard_progress']['before'] == launch['guard_at_start'], 'Training Guard state differs from launch')
    require(tail == ([] if action == 'render' or run['resumed_from'] is None else ['--resume', run['resumed_from']]),
            'Actual resume command and training report differ')
    check_record(run['checkpoint']); check_record(run['final_recovery'])
    if action == 'render':
        check_record(entry['render_receipt'])
        require(resolved(entry['render_receipt']['path']) == report_dir / 'render_receipt.json', 'Wrong render receipt')
        render = read_json(entry['render_receipt']['path'])
        require(render['rgb_sh_direction_policy'] == binding['rgb_sh_direction_policy'] and
                render['probe_seconds'] is None and bool(render['probe_time_scope']), 'Render Guard policy/cost scope differs')
        progress = validate_guard_progress(render['guard_progress'], binding, zero_start=True)
    else:
        progress = run['guard_progress']
    require(entry['guard_attempt']['before'] == progress['before'] and
            entry['guard_attempt']['after'] == progress['after'], 'Entry and successful Guard progress disagree')
    return entry


def png_hashes(evaluation):
    evaluation = resolved(evaluation)
    result = {}
    for kind in ('renders', 'gt', 'thermal'):
        directory = evaluation / kind
        require(tuple(sorted(path.name for path in directory.glob('*.png'))) == FRAMES,
                f'{kind}: expected all and only final 92 PNGs')
        result[kind] = {name: sha(directory / name) for name in FRAMES}
    return result


def evaluation_inputs(name, binding=None):
    report = ROOT / 'reports' / name
    entry = verify_success(report, name, 'render', binding)
    run = read_json(report / 'run.json')
    render = read_json(report / 'render_receipt.json')
    binding = entry['binding']
    require(render['schema'] == 'shg_training.render.v1' and render['name'] == name and render['complete'] is True and
            render['mode'] == binding['mode'] and render['views'] == 92 and render['sh_launch_binding'] == binding and
            render['rgb_sh_direction_policy'] == binding['rgb_sh_direction_policy'],
            'Incomplete/wrong-mode render receipt')
    require(resolved(render['evaluation_path']) == resolved(run['model_path']) / 'evaluation' ==
            resolved(run['evaluation_path']), 'Evaluation directory identity differs')
    require(render['checkpoint'] == run['checkpoint'] and render['config_sha256'] == binding['config_sha256'] and
            render['manifest_sha256'] == binding['manifest_sha256'] and render['source_sha256'] == binding['source_hashes'],
            'Render model/config/source binding differs')
    require(render['entrypoint_sha256'] == binding['entrypoint_sha256'] and
            render['evaluator_sha256'] == sha(ROOT / 'deployment/evaluate.py'), 'Render entry/evaluator changed')
    require(render['loaded_runtime'] == run['loaded_runtime'], 'Train/render loaded native runtime differs')
    actual = png_hashes(run['evaluation_path'])
    require(actual == render['file_sha256'], 'Actual PNGs differ from successful render receipt')
    # Even wrongtime optimization must evaluate the unchanged correct heldout targets.
    from prepare_shg_training import METADATA
    require(sha(METADATA) == binding['metadata_sha256'], 'Evaluation metadata changed')
    metadata = read_json(METADATA)
    manifest = read_json(metadata['dataset']['manifest_path'])
    require(len(manifest['test']) == 92, 'Wrong evaluation target count')
    for index, frame in enumerate(manifest['test']):
        for kind, key in (('gt', 'rgb'), ('thermal', 'thermal')):
            source = resolved(frame[key])
            require(actual[kind][FRAMES[index]] == metadata['dataset_image_sha256'][str(source)] == sha(source),
                    'Rendered target bytes differ from correct registered holdout target')
    return run, render, actual, binding


def evaluation_payload(name, process_path, binding=None):
    report = ROOT / 'reports' / name
    require(resolved(process_path) == report / 'evaluate_process.json', 'Unexpected evaluation process path')
    run, render, files, binding = evaluation_inputs(name, binding)
    process = read_json(process_path)
    command = check_process(process, ROOT / 'deployment/evaluate.py')
    evaluation = resolved(run['evaluation_path'])
    expected = {'--renders': evaluation / 'renders', '--gt': evaluation / 'gt', '--thermal': evaluation / 'thermal',
                '--out': report / 'metrics.json', '--device': 'cuda', '--threads': '4'}
    require(len(command) == 16 and command[4::2] == list(expected), 'Unexpected evaluator options/order')
    for key, actual in zip(command[4::2], command[5::2]):
        value = expected[key]
        require(resolved(actual) == value if isinstance(value, Path) else actual == value, 'Evaluator argument differs: '+key)
    evaluator_sha = sha(ROOT / 'deployment/evaluate.py')
    require(process['evaluator_sha256'] == evaluator_sha, 'Actual evaluator SHA differs')
    flat_inputs = {kind: {str(evaluation / kind / file): digest for file, digest in values.items()} for kind, values in files.items()}
    outputs = [record(report / filename) for filename in ('metrics.json', 'metrics_per_view.json')]
    require(process['evaluation_input_sha256'] == process['evaluation_input_sha256_after'] == flat_inputs and
            process['output_sha256'] == {item['path']: item['sha256'] for item in outputs},
            'Evaluator actual input/output byte bindings differ')
    require(process['render_receipt_sha256'] == sha(report / 'render_receipt.json') and
            process['sh_launch_binding'] == binding and process['source_binding_before'] == process['source_binding_after'] and
            process['source_binding_before']['sh_launch_binding'] == binding and not process.get('postprocess_error') and
            not process.get('supervisor_error') and not process.get('child_still_running', False), 'Evaluator process provenance differs')
    verify_hashes(process['source_binding_before']['source_sha256'])
    return {'schema': 'shg_training.evaluation.v1', 'name': name, 'mode': binding['mode'], 'complete': True,
            'rgb_sh_direction_policy': binding['rgb_sh_direction_policy'],
            'sh_launch_binding': binding, 'process': record(process_path), 'actual_exit_code': 0,
            'render_receipt': record(report / 'render_receipt.json'), 'evaluator_sha256': evaluator_sha,
            'evaluation_path': str(evaluation), 'file_sha256': files,
            'outputs': outputs,
            'scope': 'Actual process and byte identity only; metric values are not parsed here'}


def write_evaluation_receipt(name, process_path):
    value = evaluation_payload(name, process_path)
    destination = ROOT / 'reports' / name / 'evaluation_receipt.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    return value


def verify_evaluation(name, binding=None):
    report = ROOT / 'reports' / name
    saved = read_json(report / 'evaluation_receipt.json')
    require(saved == evaluation_payload(name, report / 'evaluate_process.json', binding), 'Evaluation byte chain changed')
    return saved
