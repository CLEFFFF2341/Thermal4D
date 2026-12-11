"""Bounded passive SH direction audit: prepare metadata, synthetic CPU, or run.

Never imports project classes, renders, reads image pixels, or runs an optimizer.
Real recovery tensors are accessed only by the explicit metadata-bound run mode.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
import traceback

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '2'

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
READER = ROOT / 'analysis_scripts/passive_recovery_reader.py'
PLAN = ROOT / 'reports/SH_DIRECTION_PASSIVE_PLAN.md'
MANIFEST = ROOT / 'data/validation/alignment.json'
REFERENCE = ROOT / 'reports/native_sh_position_check.json'
KERNELS = ROOT / 'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include'
RUNS = ('val_shape_raw_rgb_s0', 'val_shape_raw_ir_s0')
OBSERVERS = (80, 240, 402, 564, 79, 241, 401, 563)
PARAMETERS = ('_spatial_means', '_temporal_means', '_left_isoclinic_rotations',
              '_right_isoclinic_rotations', '_spatial_scales', '_temporal_scales',
              '_opacities', '_sh_coefficients_0', '_sh_coefficients_rest')
METRICS = ('direction_angle_degrees', 'displacement_over_raw_camera_distance',
           'unclamped_color_mean_abs_difference', 'unclamped_color_max_abs_difference')
CONTRACT = {'iteration': 30000, 'observer_rows': list(OBSERVERS), 'chunk_rows': 65536,
            'quantiles': [0., .5, .9, .99, 1.], 'quantile_method': 'linear',
            'temporal_gate_minimum': .05, 'synthetic_absolute_tolerance': 1e-10,
            'rotation_squared_norm_minimum': 1e-8, 'arithmetic': 'float64',
            'camera_position': 'manifest c2w[:3,3], float64; no scene normalization',
            'invalid_parameter_policy': 'fail on nonfinite input, degenerate rotation, invalid covariance, nonfinite derived values',
            'zero_direction_policy': 'exclude exact zero raw or conditional camera distance; report union and each count',
            'color_policy': 'native SH polynomial before color clamp; L1 is mean of three absolute differences',
            'weight': 'sigmoid(raw_opacity)*exp(-(t-mu_t)^2/(2*b)); not visibility',
            'scope': 'algebraic exposure only; no frustum, footprint, occlusion, RGB error, or IR causal comparison'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def no_forbidden_runtime():
    forbidden = [name for name in sys.modules if name == 'Framework' or name == 'PIL.Image'
                 or name.split('.')[0] in ('Methods', 'Optim', 'Datasets', 'Cameras',
                                           'CudaUtils', 'FasterGS4DCudaBackend')]
    require(not forbidden, 'Forbidden project/image/native imports: ' + repr(forbidden))
    torch = sys.modules.get('torch')
    require(torch is None or not torch.cuda.is_initialized(), 'CUDA was initialized')
    return {'torch_imported': torch is not None, 'cuda_initialized': False,
            'project_modules_imported': [], 'image_decoder_imported': False}


def make_metadata():
    """Only text, file stats and full byte hashes; no tensor deserialization."""
    import yaml
    manifest = read_json(MANIFEST)
    require(len(manifest['train']) == 644 and len(manifest['test']) == 92, 'Unexpected manifest split')
    require((manifest['width'], manifest['height']) == (320, 240), 'Unexpected manifest resolution')
    observers = []
    for row in OBSERVERS:
        frame = manifest['train'][row]
        c2w = frame['c2w']
        require(len(c2w) == 4 and all(len(v) == 4 for v in c2w), 'Expected 4x4 c2w')
        require(all(math.isfinite(float(x)) for v in c2w for x in v), 'Nonfinite camera metadata')
        require(c2w[3] == [0., 0., 0., 1.] and math.isfinite(float(frame['timestamp'])), 'Invalid camera/time')
        observers.append({'train_row': row, 'timestamp': frame['timestamp'], 'c2w': c2w,
                          'camera_position': [c2w[j][3] for j in range(3)],
                          'rgb_label_only': frame['rgb'], 'thermal_label_only': frame['thermal']})
    bindings = [SCRIPT, READER, PLAN, MANIFEST, REFERENCE,
                KERNELS / 'kernels_forward.cuh', KERNELS / 'sh_utils.cuh',
                ROOT / 'src/Datasets/DTGAligned.py', ROOT / 'src/Datasets/Base.py',
                ROOT / 'src/Datasets/utils.py']
    models = []
    for name in RUNS:
        run_path, config_path = ROOT / 'reports' / name / 'run.json', ROOT / 'configs' / (name + '.yaml')
        run = read_json(run_path)
        cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        require(run['name'] == name and run['iterations'] == 30000 and run['seed'] == 0
                and run['shape_mode'] == 'raw', 'Unexpected historical run identity')
        require(run['config_unchanged'] is True and not run['sources_changed_during_run'], 'Historical run had source/config drift')
        require(sha(config_path) == run['config_sha256'], 'Historical config hash mismatch')
        require(cfg['DATASET']['NORMALIZE_CUBE'] is None and cfg['DATASET']['NORMALIZE_RECENTER'] is False
                and Path(cfg['DATASET']['PATH']).resolve() == MANIFEST.parent.resolve(), 'Unsupported camera transform/data')
        require(run['shape_launch_binding']['manifest_sha256'] == sha(MANIFEST), 'Historical manifest mismatch')
        model_path = Path(run['model_path']).resolve()
        require(model_path.is_relative_to(ROOT / 'output/FasterGS4D') and model_path.name.startswith(name + '_'),
                'Run path is outside the fixed model directory')
        snapshot = model_path / 'checkpoints/recovery_00030000.resume'
        stat = snapshot.stat()
        models.append({'run': name, 'run_json': str(run_path), 'config': str(config_path),
                       'snapshot': str(snapshot), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                       'config_sha256': run['config_sha256'], 'manifest_sha256': sha(MANIFEST)})
        bindings.extend((run_path, config_path, snapshot))
    return {'schema': 'sh_direction_passive.metadata.v1', 'contract': CONTRACT,
            'models': models, 'observers': observers,
            'bound_sha256': {str(path.resolve()): sha(path) for path in bindings},
            'prepare_access': {'checkpoint_tensor_values_read': False, 'checkpoint_deserialized': False,
                              'image_files_opened': False, 'full_file_byte_hashes_include_all_archive_storage': True}}


def validate_metadata(path, expected_sha):
    require(sha(path) == expected_sha, 'Metadata SHA differs from explicit frozen SHA')
    metadata = read_json(path)
    require(metadata == make_metadata(), 'Frozen contract/inputs/paths/stat/SHA differ')
    return metadata


def numeric_runtime():
    global np
    import numpy as np
    no_forbidden_runtime()


def covariance_parts(arrays):
    """Float64 SO(4) matrix; same quaternion signs/order as native preprocess."""
    left = np.asarray(arrays['_left_isoclinic_rotations'], dtype=np.float64)
    right = np.asarray(arrays['_right_isoclinic_rotations'], dtype=np.float64)
    ln, rn = np.sum(left * left, axis=1), np.sum(right * right, axis=1)
    require(np.all(ln >= CONTRACT['rotation_squared_norm_minimum']) and
            np.all(rn >= CONTRACT['rotation_squared_norm_minimum']), 'Degenerate saved rotation')
    a, b, c, d = (left / np.sqrt(ln)[:, None]).T
    p, q, r, s = (right / np.sqrt(rn)[:, None]).T
    rotation = np.stack((
        a*p-b*q-c*r-d*s, -a*q-b*p+c*s-d*r, -a*r-b*s-c*p+d*q, -a*s+b*r-c*q-d*p,
        a*q+b*p+c*s-d*r, a*p-b*q+c*r+d*s, a*s-b*r-c*q-d*p, -a*r-b*s+c*p-d*q,
        a*r-b*s+c*p+d*q, -a*s-b*r-c*q+d*p, a*p+b*q-c*r+d*s, a*q-b*p-c*s-d*r,
        a*s+b*r-c*q+d*p, a*r-b*s-c*p-d*q, -a*q+b*p-c*s-d*r, a*p+b*q+c*r-d*s), axis=1).reshape(-1, 4, 4)
    logs = np.concatenate((arrays['_spatial_scales'], arrays['_temporal_scales']), axis=1)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        variance = np.exp(2. * logs)
        sigma = (rotation * variance[:, None, :]) @ rotation.transpose(0, 2, 1)
        temporal = sigma[:, 3, 3]
        require(np.isfinite(sigma).all() and np.all(temporal > 0), 'Invalid covariance or temporal variance')
        velocity = sigma[:, :3, 3] / temporal[:, None]
    require(np.isfinite(velocity).all(), 'Nonfinite velocity')
    return temporal, velocity, sigma


def sh_color(direction, dc, rest, bases):
    """Complete local header degree 0--3 polynomial, before the later blend clamp."""
    C0, C1 = .28209479177387814, .48860251190291987
    result = .5 + C0 * dc[:, 0, :]
    if bases == 1:
        return result
    x, y, z = direction.T
    terms = [-C1*y, C1*z, -C1*x]
    if bases >= 9:
        xx, yy, zz = x*x, y*y, z*z
        terms += [1.0925484305920792*x*y, -1.0925484305920792*y*z,
                  .94617469575755997*zz-.31539156525251999,
                  -1.0925484305920792*x*z, .54627421529603959*(xx-yy)]
    if bases == 16:
        terms += [y*(.59004358992664352*yy-1.7701307697799304*xx),
                  2.8906114426405538*x*y*z, y*(.45704579946446572-2.2852289973223288*zz),
                  z*(1.865881662950577*zz-1.1195289977703462),
                  x*(.45704579946446572-2.2852289973223288*zz),
                  1.4453057213202769*z*(xx-yy),
                  x*(1.7701307697799304*yy-.59004358992664352*xx)]
    for index, term in enumerate(terms):
        result = result + term[:, None] * rest[:, index, :]
    require(np.isfinite(result).all(), 'Nonfinite SH color')
    return result


def evaluate_chunk(arrays, temporal, velocity, timestamp, camera, bases):
    means = arrays['_spatial_means']
    dt = timestamp - arrays['_temporal_means'][:, 0]
    displacement = velocity * dt[:, None]
    raw_vectors, conditional_vectors = means - camera, means + displacement - camera
    raw_distance = np.linalg.norm(raw_vectors, axis=1)
    conditional_distance = np.linalg.norm(conditional_vectors, axis=1)
    require(np.isfinite(displacement).all() and np.isfinite(raw_distance).all()
            and np.isfinite(conditional_distance).all(), 'Nonfinite position/distance')
    valid = (raw_distance > 0.) & (conditional_distance > 0.)
    raw_direction = np.divide(raw_vectors, raw_distance[:, None], out=np.zeros_like(raw_vectors), where=raw_distance[:, None] > 0.)
    conditional_direction = np.divide(conditional_vectors, conditional_distance[:, None],
                                      out=np.zeros_like(conditional_vectors), where=conditional_distance[:, None] > 0.)
    # atan2 is stable at equality and antiparallel directions; no arccos noise floor.
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(raw_direction, conditional_direction), axis=1),
                                 np.sum(raw_direction * conditional_direction, axis=1)))
    raw_color = sh_color(raw_direction, arrays['_sh_coefficients_0'], arrays['_sh_coefficients_rest'], bases)
    conditional_color = sh_color(conditional_direction, arrays['_sh_coefficients_0'], arrays['_sh_coefficients_rest'], bases)
    difference = np.abs(conditional_color - raw_color)
    with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
        gate = np.exp(-.5 * (dt / np.sqrt(temporal)) ** 2)
        opacity = np.exp(-np.logaddexp(0., -arrays['_opacities'][:, 0]))
    values = np.stack((angle, np.divide(np.linalg.norm(displacement, axis=1), raw_distance,
                                      out=np.zeros_like(raw_distance), where=raw_distance > 0.),
                       difference.mean(axis=1), difference.max(axis=1)), axis=1)
    require(np.isfinite(values).all() and np.isfinite(gate).all() and np.isfinite(opacity).all(), 'Nonfinite derived metric')
    return {'values': values, 'valid': valid, 'gate': gate, 'weight': opacity * gate,
            'raw_zero': raw_distance == 0., 'conditional_zero': conditional_distance == 0.,
            'raw_color': raw_color, 'conditional_color': conditional_color}


def summarize(values, weights, mask):
    selected = values[mask]
    w = weights[mask]
    count, weight_sum = len(selected), float(np.sum(w, dtype=np.float64))
    result = {'count': count, 'weight_sum': weight_sum, 'metrics': {}}
    for column, name in enumerate(METRICS):
        x = selected[:, column]
        result['metrics'][name] = {
            'quantiles': np.quantile(x, CONTRACT['quantiles'], method='linear').tolist() if count else None,
            'mean': float(np.mean(x)) if count else None,
            'opacity_time_weighted_mean': float(np.sum(x*w, dtype=np.float64) / weight_sum) if weight_sum > 0. else None}
    return result


def chunk_arrays(parameters, start, stop):
    result = {}
    for name, tensor in parameters.items():
        array = tensor[start:stop].detach().numpy() if hasattr(tensor, 'detach') else tensor[start:stop]
        result[name] = np.asarray(array, dtype=np.float64)
        require(np.isfinite(result[name]).all(), 'Nonfinite allowed parameter: ' + name)
    return result


def allowed_tensor_fingerprints(parameters):
    result = {}
    for name, tensor in parameters.items():
        digest = hashlib.sha256()
        for start in range(0, len(tensor), CONTRACT['chunk_rows']):
            value = tensor[start:start + CONTRACT['chunk_rows']].detach().numpy()
            digest.update(np.ascontiguousarray(value).tobytes())
        result[name] = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'sha256': digest.hexdigest()}
    return result


def inspect_model(reader, model_item):
    bundle, load_info = reader.load_passive(model_item['snapshot'])
    require(bundle['version'] == 1 and bundle['next_iteration'] == 30000, 'Wrong recovery boundary')
    require(bundle['config_sha256'] == model_item['config_sha256'] and
            bundle['manifest_sha256'] == model_item['manifest_sha256'], 'Wrong recovery input identity')
    model = reader.field(bundle['trainer'], 'model')
    require(reader.field(model, 'model_name') == model_item['run'] and
            reader.field(model, 'num_iterations_trained') == 30000, 'Wrong passive model identity')
    gs = reader.field(model, 'gaussians')
    parameters = {name: reader.field(gs, name) for name in PARAMETERS}
    bases = reader.field(gs, 'active_sh_bases')
    require(type(bases) is int and bases in (1, 4, 9, 16), 'Unsupported saved active SH bases')
    import torch
    for name, value in parameters.items():
        require(torch.is_tensor(value) and value.device.type == 'cpu' and value.dtype == torch.float32,
                'Expected allowed CPU float32 parameter: ' + name)
    n = len(parameters['_spatial_means'])
    require(0 < n <= 1500000, 'Unexpected recovery Gaussian count')
    shapes = {'_spatial_means': (n, 3), '_temporal_means': (n, 1),
              '_left_isoclinic_rotations': (n, 4), '_right_isoclinic_rotations': (n, 4),
              '_spatial_scales': (n, 3), '_temporal_scales': (n, 1), '_opacities': (n, 1),
              '_sh_coefficients_0': (n, 1, 3)}
    require(all(tuple(parameters[name].shape) == shape for name, shape in shapes.items()), 'Parameter shape mismatch')
    rest = parameters['_sh_coefficients_rest']
    require(rest.ndim == 3 and rest.shape[0] == n and rest.shape[2] == 3 and rest.shape[1] >= bases-1,
            'Insufficient SH-rest storage')
    return bundle, parameters, bases, load_info


def rng_hash(torch=None):
    values = {'python': hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
              'numpy': hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest()}
    if torch is not None:
        values['torch_cpu'] = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    return values


def run_audit(metadata, out, result):
    numeric_runtime()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    require(not torch.cuda.is_initialized(), 'CPU only')
    spec = importlib.util.spec_from_file_location('sh_audit_passive_reader', READER)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    result.update(runtime={'python': sys.version, 'numpy': np.__version__, 'torch': torch.__version__},
                  allowed_tensor_names=list(PARAMETERS), models=[], rng_before=rng_hash(torch))
    for item in metadata['models']:
        print('Loading passive CPU ' + item['run'], flush=True)
        bundle, parameters, bases, load_info = inspect_model(reader, item)
        n = len(parameters['_spatial_means'])
        model_result = {'run': item['run'], 'N': n, 'active_sh_bases': bases, 'reader': load_info,
                        'allowed_parameter_sha256_before': allowed_tensor_fingerprints(parameters), 'frames': []}
        result['models'].append(model_result)
        temporal, velocity = np.empty(n, dtype=np.float64), np.empty((n, 3), dtype=np.float64)
        for start in range(0, n, CONTRACT['chunk_rows']):
            stop = min(n, start + CONTRACT['chunk_rows'])
            arrays = chunk_arrays(parameters, start, stop)
            temporal[start:stop], velocity[start:stop], _ = covariance_parts(arrays)
        for observer in metadata['observers']:
            print(f"{item['run']} train row {observer['train_row']}", flush=True)
            values, weights = np.empty((n, len(METRICS))), np.empty(n)
            valid, active = np.empty(n, dtype=bool), np.empty(n, dtype=bool)
            raw_zero = conditional_zero = 0
            for start in range(0, n, CONTRACT['chunk_rows']):
                stop = min(n, start + CONTRACT['chunk_rows'])
                arrays = chunk_arrays(parameters, start, stop)
                row = evaluate_chunk(arrays, temporal[start:stop], velocity[start:stop],
                                     float(observer['timestamp']), np.asarray(observer['camera_position'], np.float64), bases)
                values[start:stop], weights[start:stop], valid[start:stop] = row['values'], row['weight'], row['valid']
                active[start:stop] = row['gate'] >= CONTRACT['temporal_gate_minimum']
                raw_zero += int(row['raw_zero'].sum())
                conditional_zero += int(row['conditional_zero'].sum())
            frame = {'train_row': observer['train_row'], 'timestamp': observer['timestamp'], 'N': n,
                     'valid_count': int(valid.sum()), 'invalid_count': int((~valid).sum()),
                     'zero_raw_direction_count': raw_zero, 'zero_conditional_direction_count': conditional_zero,
                     'temporal_gate_count_before_direction_mask': int(active.sum()),
                     'all_valid': summarize(values, weights, valid),
                     'time_active_valid': summarize(values, weights, valid & active)}
            model_result['frames'].append(frame)
            write_new(out / f"{item['run']}_train_{observer['train_row']:03d}.json", frame)
            no_forbidden_runtime()
        model_result['allowed_parameter_sha256_after'] = allowed_tensor_fingerprints(parameters)
        require(model_result['allowed_parameter_sha256_before'] == model_result['allowed_parameter_sha256_after'],
                'Allowed parameter values changed')
        model_result['allowed_parameters_unchanged'] = True
        del bundle, parameters, arrays, temporal, velocity, values, weights, valid, active, row
        gc.collect()
    result['rng_after'] = rng_hash(torch)
    require(result['rng_before'] == result['rng_after'], 'CPU RNG was consumed or reset')
    result['rng_unchanged'] = True
    require(len(result['models']) == 2 and all(len(m['frames']) == 8 for m in result['models']), 'Incomplete fixed matrix')


def synthetic_checks():
    numeric_runtime()
    require('torch' not in sys.modules, 'Synthetic checks must not import Torch')
    before = rng_hash()
    C0, C1 = .28209479177387814, .48860251190291987
    q = [math.cos(math.pi/8), 0., 0., -math.sin(math.pi/8)]
    fixture = {'_spatial_means': [[0., 0., 3.]], '_temporal_means': [[0.]],
               '_left_isoclinic_rotations': [q], '_right_isoclinic_rotations': [q],
               '_spatial_scales': [[math.log(.12)]*3], '_temporal_scales': [[math.log(1.4)]],
               '_opacities': [[math.log(4.)]], '_sh_coefficients_0': [[[0., 0., -.25/C0]]],
               '_sh_coefficients_rest': [[[0., 0., 0.], [0., 0., 0.], [0., -.2/C1, 0.]]]}
    arrays = {name: np.asarray(value, np.float32).astype(np.float64) for name, value in fixture.items()}
    input_hash = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()}
    tolerance, checks = CONTRACT['synthetic_absolute_tolerance'], []
    def close(actual, expected, label):
        error = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
        require(error <= tolerance, f'{label}: error {error} exceeds fixed tolerance')
        checks.append({'name': label, 'passed': True, 'max_abs_error': error})
    b, v, sigma = covariance_parts(arrays)
    row = evaluate_chunk(arrays, b, v, .5, np.zeros(3), 4)
    angle_rotation = 2*math.atan2(-arrays['_left_isoclinic_rotations'][0, 3], arrays['_left_isoclinic_rotations'][0, 0])
    c, s = math.cos(angle_rotation), math.sin(angle_rotation)
    varx, vart = math.exp(2*arrays['_spatial_scales'][0, 0]), math.exp(2*arrays['_temporal_scales'][0, 0])
    analytic_b = s*s*varx + c*c*vart
    dx = .5*c*s*(vart-varx)/analytic_b
    close(b, [analytic_b], 'analytic_temporal_variance')
    close(row['values'][0, 0], math.degrees(math.atan2(abs(dx), 3.)), 'analytic_direction_angle')
    analytic_color_difference = -C1*arrays['_sh_coefficients_rest'][0, 2, 1]*dx/math.hypot(dx, 3.)
    close(row['conditional_color'][0]-row['raw_color'][0], [0., analytic_color_difference, 0.], 'independent_SH1_color')
    require(row['values'][0, 0] > 1. and row['values'][0, 3] > .01, 'Moving SH1 fixture not identifiable')
    checks.append({'name': 'nonzero_SH1_identifiable', 'passed': True})
    reference = next(x['expected'] for x in read_json(REFERENCE)['cases'] if x['name'] == 'moving_off_center')
    reference_sigma = np.empty((4, 4)); reference_sigma[3, 3] = reference['temporal_variance']
    reference_v = np.asarray(reference['velocity'])
    reference_sigma[:3, 3] = reference_sigma[3, :3] = reference_sigma[3, 3]*reference_v
    reference_sigma[:3, :3] = np.asarray(reference['conditional_covariance']) + reference_sigma[3, 3]*np.outer(reference_v, reference_v)
    close(sigma[0], reference_sigma, 'saved_synthetic_full_covariance')
    close(row['conditional_color'][0], reference['conditional_color'], 'saved_synthetic_conditional_color')
    close(evaluate_chunk(arrays, b, v, 0., np.zeros(3), 4)['values'], np.zeros((1, 4)), 't_equals_mu_t')
    close(evaluate_chunk(arrays, b, v, .5, np.zeros(3), 1)['values'][:, 2:], np.zeros((1, 2)), 'DC_only_color')
    identity = {name: value.copy() for name, value in arrays.items()}
    identity['_left_isoclinic_rotations'][:] = identity['_right_isoclinic_rotations'][:] = [1., 0., 0., 0.]
    ib, iv, _ = covariance_parts(identity)
    close(evaluate_chunk(identity, ib, iv, .5, np.zeros(3), 4)['values'], np.zeros((1, 4)), 'zero_velocity')
    translated = {name: value.copy() for name, value in arrays.items()}
    translation = np.array([2., -1., 4.]); translated['_spatial_means'] += translation
    close(evaluate_chunk(translated, b, v, .5, translation, 4)['values'], row['values'], 'camera_geometry_common_translation')
    # Full-degree independent standard real-SH basis at a fixed non-axis direction.
    direction = np.array([[2., -3., 4.]]) / math.sqrt(29.)
    x, y, z = direction[0]
    coeff = np.arange(48, dtype=np.float64).reshape(1, 16, 3)/37.-.4
    standard = np.array([C0, -C1*y, C1*z, -C1*x,
        1.0925484305920792*x*y, -1.0925484305920792*y*z,
        .31539156525252005*(2*z*z-x*x-y*y), -1.0925484305920792*x*z, .5462742152960396*(x*x-y*y),
        -.5900435899266435*y*(3*x*x-y*y), 2.890611442640554*x*y*z,
        -.4570457994644658*y*(4*z*z-x*x-y*y), .3731763325901154*z*(2*z*z-3*x*x-3*y*y),
        -.4570457994644658*x*(4*z*z-x*x-y*y), 1.445305721320277*z*(x*x-y*y),
        -.5900435899266435*x*(x*x-3*y*y)])
    for bases in (1, 4, 9, 16):
        close(sh_color(direction, coeff[:, :1], coeff[:, 1:], bases)[0],
              .5 + standard[:bases] @ coeff[0, :bases], f'full_polynomial_independent_basis_{bases}')
    # Exact zero directions are accounted for, not silently treated as valid.
    zero = evaluate_chunk(arrays, b, v, .5, arrays['_spatial_means'][0], 4)
    require(not zero['valid'][0] and zero['raw_zero'][0], 'Zero-direction policy failed')
    checks.append({'name': 'zero_direction_explicit_invalid', 'passed': True})
    require(input_hash == {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()}, 'Fixture mutated')
    require(before == rng_hash(), 'Synthetic checks consumed RNG')
    return {'checks': checks, 'all_passed': True, 'tolerance': tolerance,
            'synthetic_only': True, 'real_checkpoint_tensors_loaded': False, 'rng_unchanged': True,
            'reference_sha256': sha(REFERENCE), 'reference_role': 'saved synthetic expected values only',
            'numpy_version': np.__version__, 'fixture_input_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'synthetic', 'run'):
        sub = commands.add_parser(name)
        sub.add_argument('--out', type=Path, required=True)
        if name == 'run':
            sub.add_argument('--metadata', type=Path, required=True)
            sub.add_argument('--metadata-sha256', required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and out != ROOT / 'reports', 'Output must be a new reports subdirectory')
    out.mkdir(parents=False, exist_ok=False)
    result = {'schema': 'sh_direction_passive.' + args.command + '.v1', 'complete': False,
              'command': args.command, 'started_utc': datetime.now(timezone.utc).isoformat(),
              'scope': CONTRACT['scope'], 'image_pixels_accessed': False, 'rendering_or_optimizer_used': False,
              'real_checkpoint_tensors_loaded': False, 'script_sha256': sha(SCRIPT)}
    error, metadata, started = None, None, time.monotonic()
    try:
        result['runtime_before'] = no_forbidden_runtime()
        if args.command == 'prepare':
            require('torch' not in sys.modules, 'Prepare must not import Torch')
            metadata = make_metadata()
            write_new(out / 'metadata.json', metadata)
            result['metadata_sha256'] = sha(out / 'metadata.json')
            require(metadata == make_metadata(), 'Prepare input changed during binding')
        elif args.command == 'synthetic':
            result.update(synthetic_checks())
        else:
            metadata = validate_metadata(args.metadata, args.metadata_sha256)
            result['metadata_sha256'] = args.metadata_sha256
            result['bound_sha256_before'] = metadata['bound_sha256']
            result['real_checkpoint_tensors_loaded'] = True
            run_audit(metadata, out, result)
        result['complete'] = True
    except BaseException as caught:
        error = caught
        result['error'] = {'type': type(caught).__name__, 'message': str(caught), 'traceback': traceback.format_exc()}
    finally:
        try:
            require(sha(SCRIPT) == result['script_sha256'], 'Script changed during execution')
            result['runtime_after'] = no_forbidden_runtime()
            if args.command == 'run' and metadata is not None:
                after = validate_metadata(args.metadata, args.metadata_sha256)
                result['bound_sha256_after'] = after['bound_sha256']
                result['inputs_unchanged'] = True
            result['model_saved'] = False
        except BaseException as caught:
            error = error or caught
            result['final_check_error'] = {'type': type(caught).__name__, 'message': str(caught)}
        if error is not None:
            result['complete'] = False
        result['elapsed_seconds'] = time.monotonic() - started
        write_new(out / 'result.json', result)
    print(json.dumps({'complete': result['complete'], 'command': args.command, 'result': str(out / 'result.json')}), flush=True)
    if error is not None:
        raise RuntimeError('Audit attempt failed; result preserved') from error


if __name__ == '__main__':
    main()
