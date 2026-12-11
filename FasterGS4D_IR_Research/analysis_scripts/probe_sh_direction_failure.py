"""One bounded engineering cold start; capture original exception locals only.

No rendering/gradient hooks, fallback, modified frozen source, or quality reads.
The original exception is re-raised after capture, so a reproduced failure exits
nonzero. A captured partial batch is not an optimizer-step boundary or a resume.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
PLAN = ROOT / 'reports/SH_DIRECTION_FAILURE_DIAGNOSTIC_PLAN.md'
FORMAL_NAME = 'val_sh_raw_bridge_rgb_s0'
NAME = 'engineering_sh_raw_rgb_direction_capture_s0'
EXPECTED = 'SH direction has zero or nonfinite norm'


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def utc():
    return datetime.now(timezone.utc).isoformat()


def config_value():
    import yaml
    value = yaml.safe_load((ROOT / 'configs' / (FORMAL_NAME + '.yaml')).read_text(encoding='utf-8'))
    require(value['GLOBAL']['RANDOM_SEED'] == 0 and value['TRAINING']['THERMAL_WEIGHT'] == 0
            and value['TRAINING']['NUM_ITERATIONS'] == 30000 and value['RENDERER']['RGB_SH_MODE'] == 'raw_bridge',
            'Original engineering source config differs')
    value = copy.deepcopy(value)
    value['TRAINING']['MODEL_NAME'] = NAME
    value['TRAINING']['NUM_ITERATIONS'] = 2000
    return value


def prepare(out, registration):
    import yaml
    require('torch' not in sys.modules, 'Metadata preparation must not import Torch')
    binding = registration.validate_launch(FORMAL_NAME)
    out.mkdir()
    config = out / 'config.yaml'
    with config.open('x', encoding='utf-8', newline='\n') as stream:
        yaml.safe_dump(config_value(), stream, sort_keys=False)
    record = {'schema': 'sh_direction_failure.metadata.v1', 'name': NAME, 'maximum_updates': 2000,
              'formal_binding': binding, 'config': str(config), 'config_sha256': sha(config),
              'worker_sha256': sha(__file__), 'plan_sha256': sha(PLAN),
              'created_utc': utc(), 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'scope': 'one engineering cold start; not formal quality, original trajectory replay, or resume'}
    write(out / 'metadata.json', record)
    print(json.dumps({'metadata': str(out / 'metadata.json'), 'sha256': sha(out / 'metadata.json')}))


def capture(error, trainer, torch, out):
    frames = []
    trace = error.__traceback__
    while trace is not None:
        frames.append(trace.tb_frame)
        trace = trace.tb_next
    operators = [frame for frame in frames if Path(frame.f_code.co_filename).resolve() ==
                 ROOT / 'src/Methods/FasterGS4D/ConditionalSH.py' and frame.f_code.co_name == 'dc_coefficients']
    iterations = [frame for frame in frames if Path(frame.f_code.co_filename).resolve() ==
                  ROOT / 'src/Methods/FasterGS4D/Trainer.py' and frame.f_code.co_name == 'training_iteration']
    require(len(operators) == 1 and len(iterations) == 1, 'Cannot identify original exception frames')
    local, step = operators[0].f_locals, iterations[0].f_locals
    require(str(error) == EXPECTED and local['mode'] == 'raw', 'Not the registered direction-norm exception')
    require('vector' in local and 'norm' in local, 'Original failed vector/norm is absent')
    tensors = {key: value.detach().cpu().clone() for key, value in local.items() if isinstance(value, torch.Tensor)}
    view, g = step['view'], trainer.model.gaussians
    tensors.update(raw_opacities=g.raw_opacities.detach().cpu().clone(),
                   w2c=view.w2c.detach().cpu().clone(),
                   background=step['bg_color'].detach().cpu().clone())
    gradients, optimizer, steps = {}, {}, {}
    for group in g.optimizer.param_groups:
        parameter, name = group['params'][0], group['name']
        gradients[name] = None if parameter.grad is None else parameter.grad.detach().cpu().clone()
        state = g.optimizer.state.get(parameter, {})
        optimizer[name] = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
                           for key, value in state.items()}
        count = state.get('step')
        steps[name] = float(count.item()) if isinstance(count, torch.Tensor) else count
    snapshot = {'schema': 'sh_direction_failure.capture.v1', 'scope': 'failed partial batch; never a resumable checkpoint',
                'operator_tensors': tensors, 'partial_parameter_gradients': gradients,
                'optimizer_states': optimizer, 'iteration': int(step['iteration']),
                'rgb_slot': int(step['rgb_slot']), 'completed_updates_counter': int(trainer.model.num_iterations_trained),
                'active_bases': int(local['active_bases']), 'mode': local['mode'],
                'timestamp': float(view.timestamp), 'frame_idx': int(view.frame_idx),
                'global_frame_idx': int(view.global_frame_idx),
                'camera': {key: getattr(view.camera, key) for key in
                           ('width', 'height', 'focal_x', 'focal_y', 'center_x', 'center_y', 'near_plane', 'far_plane')}}
    destination = out / 'failed_call.pt'
    with destination.open('xb') as stream:
        torch.save(snapshot, stream)
    norm, vector = tensors['norm'].reshape(-1), tensors['vector']
    bad = ~torch.isfinite(norm) | (norm <= 0)
    indices = torch.nonzero(bad).flatten()
    vector64 = tensors['spatial_means'].double() - tensors['camera_position'].double()
    norm64 = torch.linalg.vector_norm(vector64, dim=-1)
    stored_vector_norm64 = torch.linalg.vector_norm(vector.double(), dim=-1)

    def numbers(value):
        if isinstance(value, list):
            return [numbers(item) for item in value]
        return value if math.isfinite(value) else str(value)

    return {'snapshot': {'path': str(destination), 'sha256': sha(destination), 'bytes': destination.stat().st_size},
            'iteration': snapshot['iteration'], 'rgb_slot': snapshot['rgb_slot'],
            'completed_updates_counter': snapshot['completed_updates_counter'], 'optimizer_steps': steps,
            'active_bases': snapshot['active_bases'], 'frame_idx': snapshot['frame_idx'],
            'timestamp': snapshot['timestamp'], 'gaussians': len(norm), 'bad_count': int(bad.sum()),
            'bad_indices': indices.tolist(), 'bad_original_norm': numbers(norm[indices].tolist()),
            'bad_original_vector': numbers(vector[indices].tolist()),
            'bad_float64_resubtraction_norm': numbers(norm64[indices].tolist()),
            'bad_stored_vector_float64_norm': numbers(stored_vector_norm64[indices].tolist()),
            'bad_raw_means': numbers(tensors['spatial_means'][indices].tolist()),
            'camera_position': numbers(tensors['camera_position'].tolist()),
            'native_preprocess_visibility_measured': False, 'quality_evaluated': False,
            'resumable_state': False, 'original_failed_trajectory_identity_claimed': False}


def run(metadata_path, metadata_sha, out, registration):
    import yaml
    require(sha(metadata_path) == metadata_sha, 'Metadata digest differs')
    metadata = read(metadata_path)
    require(metadata['worker_sha256'] == sha(__file__) and metadata['plan_sha256'] == sha(PLAN), 'Diagnostic source changed')
    config = Path(metadata['config'])
    require(sha(config) == metadata['config_sha256'] and yaml.safe_load(config.read_text(encoding='utf-8')) == config_value(),
            'Engineering config differs beyond registered name and 2000-update limit')
    require(registration.validate_launch(FORMAL_NAME) == metadata['formal_binding'], 'Frozen formal inputs changed')
    require(not list((ROOT / 'output/FasterGS4D').glob(NAME + '_*')), 'Engineering replay already exists; no automatic retry')
    out.mkdir()
    result = {'schema': 'sh_direction_failure.result.v1', 'pid': os.getpid(), 'started_utc': utc(),
              'metadata': str(metadata_path), 'metadata_sha256': metadata_sha, 'maximum_updates': 2000,
              'scope': metadata['scope'], 'quality_evaluated': False, 'status': 'running'}
    dll = os.add_dll_directory(str(PYTHON.parent / 'Library/bin')) if os.name == 'nt' else None
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    import Framework
    from Implementations import Datasets, Methods
    from run_sh import loaded_runtime
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    Framework.setup(config_path=config, require_custom_config=True)
    try:
        dataset = Datasets.get_dataset(Framework.config.GLOBAL.DATASET_TYPE, Framework.config.DATASET.PATH)
        require(len(dataset.data['train']) == 644 and len(dataset.data['test']) == 92
                and dataset.point_cloud.n_points == 14316, 'Engineering dataset differs')
        trainer = Methods.get_training_instance(Framework.config.GLOBAL.METHOD_TYPE)
        from Methods.Base.Trainer import BaseTrainer
        require(trainer.run.__func__ is BaseTrainer.run and trainer.NUM_ITERATIONS == 2000
                and trainer.THERMAL_WEIGHT == 0 and trainer.renderer.RGB_SH_MODE == 'raw_bridge', 'Unexpected trainer')
        result['loaded_runtime'] = loaded_runtime(torch)
        result['output_directory'] = str(trainer.output_directory)
        try:
            trainer.run(dataset)
        except BaseException as error:
            result.update(status='unexpected_failure', error={'type': type(error).__name__, 'message': str(error)},
                          traceback=traceback.format_exc())
            if isinstance(error, ValueError) and str(error) == EXPECTED:
                try:
                    result['capture'] = capture(error, trainer, torch, out)
                except BaseException:
                    result.update(status='expected_failure_capture_failed', capture_error=traceback.format_exc())
                else:
                    result['status'] = 'captured_expected_failure'
            raise
        else:
            require(trainer.model.num_iterations_trained == 2000, 'Short loop did not complete bound')
            result.update(status='no_reproduction_within_bound', completed_updates_counter=2000)
    finally:
        result['finished_utc'] = utc()
        try:
            result['frozen_binding_unchanged'] = registration.validate_launch(FORMAL_NAME) == metadata['formal_binding']
            require(result['frozen_binding_unchanged'] and sha(config) == metadata['config_sha256'], 'Inputs changed')
        except BaseException:
            result['verification_error'] = traceback.format_exc()
            raise
        finally:
            write(out / 'result.json', result)
            Framework.teardown()
            if dll is not None:
                dll.close()
            print(json.dumps({'result': str(out / 'result.json'), 'status': result['status'], 'sha256': sha(out / 'result.json')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--metadata-sha256')
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == PYTHON.resolve(), 'Use registered Python')
    os.chdir(ROOT)
    out = args.out.resolve()
    require(out.parent == ROOT / 'reports' and not out.exists(), 'Fresh direct reports directory required')
    sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT)]
    import prepare_sh_training as registration
    if args.action == 'prepare':
        require(args.metadata is None and args.metadata_sha256 is None, 'Preparation does not consume metadata')
        prepare(out, registration)
    else:
        require(args.metadata is not None and args.metadata_sha256 is not None, 'Bound metadata is required')
        run(args.metadata.resolve(), args.metadata_sha256, out, registration)


if __name__ == '__main__':
    main()
