"""Frozen, forward-only SH direction worker; no GT decoding or metric decisions.

prepare binds inputs after synthetic engineering; run handles one model per fresh
process. GPU is explicit. All output directories must be new.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PLAN = ROOT / 'reports/SH_DIRECTION_FORWARD_PLAN.md'
PLAN_SHA = '8ff79d294077bc0da6bdcfb8f760321a9c71b1d9f48ab172b6cfc6f06eeddfee'
CPU_SCRIPT = ROOT / 'analysis_scripts/audit_sh_direction_cpu.py'
READER = ROOT / 'analysis_scripts/passive_recovery_reader.py'
CPU_METADATA = ROOT / 'reports/sh_direction_cpu_metadata_attempt1/metadata.json'
CPU_METADATA_SHA = '3464332e2e0a66e6abdea0f5a03dd6e1e8f14686dd19f6a876a26919fc3c8c43'
REPORTER = ROOT / 'analysis_scripts/report_sh_direction_forward.py'
REPORTER_CHECK_SCRIPT = ROOT / 'analysis_scripts/check_sh_forward_report_cpu.py'
REPORTER_CHECKS = ROOT / 'reports/sh_forward_report_cpu_attempt2'
EVALUATOR = ROOT / 'deployment/evaluate.py'
PREFIX = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg'
NATIVE = PREFIX / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
BACKEND = ROOT / 'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend'
RUNS = ('val_shape_raw_rgb_s0', 'val_shape_raw_ir_s0')
OBSERVERS = (80, 240, 402, 564, 79, 241, 401, 563)
PARAMETER_ORDER = ('_spatial_means', '_temporal_means', '_spatial_scales', '_temporal_scales',
                   '_left_isoclinic_rotations', '_right_isoclinic_rotations', '_opacities',
                   '_sh_coefficients_0', '_sh_coefficients_rest')
C0, C1 = .28209479177387814, .48860251190291987
CONTRACT = {'width': 320, 'height': 240, 'center_x': 160., 'center_y': 120.,
            'near_plane': .2, 'far_plane': 100., 'background': [0., 0., 0.],
            'observer_rows': list(OBSERVERS), 'models': list(RUNS), 'native_active_bases': 16,
            'native_pre': 4, 'interleaved_cycles': 8, 'native_post': 4,
            'cycle_order': ['native', 'raw_dc', 'conditional_dc'], 'worker_forward_count': 256,
            'total_real_forward_count': 512, 'synthetic_forward_count': 24,
            'synthetic_max_abs_tolerance': 5e-6,
            'synthetic_fixed_pixel_yx': {'moving_off_center': [32, 40], 'at_time_center': [32, 32],
                                       'zero_velocity': [32, 32], 'blend_bounds': [32, 40]},
            'dc_precomputation': 'frozen CPU helper float64; (unclamped_color-.5)/C0 then float32',
            'output': 'native CHW float32, no final clamp/quantization; no GT decoded by worker',
            'native_N_order': '4 pre, 8 interleaved, 4 post', 'device_index': 0}
_DLL_HANDLES = []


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


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def guard_imports(*, cuda_allowed):
    forbidden = [name for name in sys.modules if name == 'Framework' or name == 'PIL.Image'
                 or name.split('.')[0] in ('Methods', 'Optim', 'Datasets', 'Cameras', 'CudaUtils')]
    require(not forbidden, 'Project classes or image decoder imported: ' + repr(forbidden))
    torch = sys.modules.get('torch')
    if not cuda_allowed:
        require(torch is None or not torch.cuda.is_initialized(), 'CUDA initialized before passive loading')


def core_bindings():
    require(sha(PLAN) == PLAN_SHA, 'Frozen forward plan changed')
    require(sha(CPU_METADATA) == CPU_METADATA_SHA, 'Frozen passive metadata changed')
    require(sha(NATIVE) == NATIVE_SHA, 'Installed native binary changed')
    paths = [SCRIPT, PLAN, CPU_SCRIPT, READER, CPU_METADATA, NATIVE,
             BACKEND / 'rasterization/include/kernels_forward.cuh',
             BACKEND / 'rasterization/include/sh_utils.cuh',
             BACKEND / 'rasterization/include/rasterization_config.h',
             BACKEND / 'rasterization/src/rasterization_api.cu',
             ROOT / 'src/Cameras/utils.py', ROOT / 'src/Cameras/Perspective.py',
             ROOT / 'src/Datasets/utils.py', ROOT / 'src/Methods/FasterGS4D/Renderer.py']
    return {str(path.resolve()): sha(path) for path in paths}


def dependency_identity():
    identities, files = {}, {}
    for package, relative in (
        ('numpy', ['numpy/__init__.py']),
        ('scipy', ['scipy/__init__.py', 'scipy/ndimage/_filters.py', 'scipy/ndimage/_morphology.py']),
        ('Pillow', ['PIL/__init__.py', 'PIL/Image.py'])):
        distribution = importlib.metadata.distribution(package)
        package_files = [Path(distribution.locate_file(path)).resolve() for path in relative]
        identities[package] = {'version': distribution.version,
                               'distribution_root': str(Path(distribution.locate_file('')).resolve()),
                               'source_files': [str(path) for path in package_files]}
        files.update({str(path): sha(path) for path in package_files})
    return identities, files


def check_files(files):
    for path, expected in files.items():
        require(sha(path) == expected, 'Input bytes changed: ' + path)


def check_synthetic_process(process, engineering):
    command = process.get('command')
    require(process.get('actual_exit_code') == 0 and isinstance(command, list)
            and len(command) == 8, 'Synthetic process receipt missing/incorrect')
    require(Path(process.get('cwd', '')).resolve() == ROOT and 'cwd' in process,
            'Synthetic process working directory differs')
    require(Path(command[0]).resolve() == (PREFIX/'python.exe').resolve()
            and set(command[1:3]) == {'-B', '-u'}
            and Path(command[3]).resolve() == SCRIPT and command[4] == 'synthetic',
            'Synthetic process interpreter/script/subcommand differs')
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', action='store_true')
    parsed = parser.parse_args(command[5:])
    require(parsed.gpu and parsed.out.resolve() == engineering,
            'Synthetic process output/GPU flag differs')


def reporter_checks():
    receipt = read_json(REPORTER_CHECKS/'result.json')
    process = read_json(REPORTER_CHECKS/'process.json')
    require(receipt['schema'] == 'sh_forward_report.synthetic_checks.v1'
            and receipt['synthetic_only'] and receipt['all_passed']
            and receipt['reporter_sha256'] == sha(REPORTER)
            and receipt['script_sha256'] == sha(REPORTER_CHECK_SCRIPT),
            'Reporter CPU checks do not bind current sources')
    command = process.get('command')
    require(process.get('actual_exit_code') == 0 and isinstance(command, list) and len(command) == 4
            and Path(command[0]).resolve() == (PREFIX/'python.exe').resolve()
            and set(command[1:3]) == {'-B', '-u'}
            and Path(command[3]).resolve() == REPORTER_CHECK_SCRIPT,
            'Reporter CPU actual-process identity differs')
    return {str(path): sha(path) for path in
            (REPORTER, REPORTER_CHECK_SCRIPT, REPORTER_CHECKS/'result.json', REPORTER_CHECKS/'process.json')}


def prepare_metadata(engineering):
    import yaml
    guard_imports(cuda_allowed=False)
    require('torch' not in sys.modules, 'prepare must not import Torch')
    core = core_bindings()
    engineering = engineering.resolve()
    receipt, process = read_json(engineering / 'result.json'), read_json(engineering / 'process.json')
    require(receipt['schema'] == 'sh_direction_forward.synthetic.v1' and receipt['complete'] is True
            and receipt['all_passed'] is True and receipt['forward_count'] == 24, 'Synthetic engineering incomplete')
    check_synthetic_process(process, engineering)
    require(receipt['source_sha256_before'] == receipt['source_sha256_after'] == core,
            'Engineering did not use current frozen core sources')
    require(receipt['inputs_unchanged'] and receipt['rng_unchanged'] and receipt['gpu_parameters_unchanged'],
            'Synthetic input checks failed')
    old = read_json(CPU_METADATA)
    require([m['run'] for m in old['models']] == list(RUNS), 'Wrong passive models')
    check_files(old['bound_sha256'])
    manifest_path = ROOT / 'data/validation/alignment.json'
    manifest = read_json(manifest_path)
    require((manifest['width'], manifest['height'], len(manifest['train']), len(manifest['test'])) == (320, 240, 644, 92),
            'Unexpected fixed manifest')
    observers, images = [], {}
    for old_observer in old['observers']:
        row = old_observer['train_row']; frame = manifest['train'][row]
        require(frame['timestamp'] == old_observer['timestamp'] and frame['c2w'] == old_observer['c2w'],
                'Passive camera/time binding differs')
        require(math.isfinite(float(frame['focal'])) and frame['focal'] > 0., 'Invalid focal')
        rgb, thermal = Path(frame['rgb']).resolve(), Path(frame['thermal']).resolve()
        require(rgb.is_file() and thermal.is_file(), 'Fixed image byte source missing')
        observers.append({**old_observer, 'rgb_path': str(rgb), 'thermal_path': str(thermal),
                          'focal_x': frame['focal'], 'focal_y': frame['focal'],
                          **{key: CONTRACT[key] for key in ('width', 'height', 'center_x', 'center_y', 'near_plane', 'far_plane')}})
        images.update({str(rgb): sha(rgb), str(thermal): sha(thermal)})
    require([x['train_row'] for x in observers] == list(OBSERVERS) and len(images) == 16, 'Wrong fixed image/observer set')
    for model in old['models']:
        cfg = yaml.safe_load(Path(model['config']).read_text(encoding='utf-8'))
        ds = cfg['DATASET']
        require(ds['NEAR_PLANE'] == .2 and ds['FAR_PLANE'] == 100. and ds['BACKGROUND_COLOR'] == [0., 0., 0.]
                and ds['IMAGE_SCALE_FACTOR'] == 1. and ds['NORMALIZE_CUBE'] is None
                and ds['NORMALIZE_RECENTER'] is False, 'Historical camera/background differs')
    dependencies, dependency_files = dependency_identity()
    bindings = {**old['bound_sha256'], **core, **images, **dependency_files, **reporter_checks(),
                str(EVALUATOR): sha(EVALUATOR),
                str(engineering / 'result.json'): sha(engineering / 'result.json'),
                str(engineering / 'process.json'): sha(engineering / 'process.json')}
    return {'schema': 'sh_direction_forward.metadata.v1', 'contract': CONTRACT,
            'models': old['models'], 'observers': observers, 'bound_sha256': bindings,
            'image_sha256': images, 'metric_dependencies': dependencies, 'engineering_directory': str(engineering),
            'prepare_access': 'file-byte hashes and text metadata only; no tensors deserialized or images decoded'}


def validate_metadata(path, expected):
    require(sha(path) == expected, 'Metadata SHA mismatch')
    data = read_json(path)
    require(data == prepare_metadata(Path(data['engineering_directory'])), 'Metadata/input identity differs')
    return data


def cpu_runtime():
    global helper, np, torch
    helper = load_module('sh_forward_passive_math', CPU_SCRIPT)
    helper.numeric_runtime()  # Must precede CUDA initialization.
    np = helper.np
    if os.name == 'nt' and (Path(sys.prefix) / 'Library/bin').is_dir():
        _DLL_HANDLES.append(os.add_dll_directory(str(Path(sys.prefix) / 'Library/bin')))
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    guard_imports(cuda_allowed=False)


def gpu_runtime():
    require(Path(sys.prefix).resolve() == PREFIX.resolve(), 'Unexpected Python environment')
    native = importlib.import_module('FasterGS4DCudaBackend._C')
    require(Path(native.__file__).resolve() == NATIVE.resolve() and sha(native.__file__) == NATIVE_SHA,
            'Loaded native binding mismatch')
    torch.cuda.set_device(0); torch.cuda.init()
    return native


def rng():
    state = helper.rng_hash(torch)
    if torch.cuda.is_initialized():
        state['cuda_0'] = hashlib.sha256(torch.cuda.get_rng_state(0).numpy().tobytes()).hexdigest()
    return state


def fingerprints(tensors):
    answer = {}
    for name, value in tensors.items():
        array = value.detach().cpu().contiguous().numpy()
        answer[name] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                        'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
    return answer


def guard_tensors(tensors):
    return {name: tensor.detach().clone() for name, tensor in tensors.items()}


def assert_tensors(tensors, saved):
    require(set(tensors) == set(saved), 'Tensor name set changed')
    for name, tensor in tensors.items():
        require(tensor.dtype == torch.float32 and tensor.is_contiguous()
                and torch.equal(tensor.view(torch.int32), saved[name].view(torch.int32)),
                'Native input tensor mutated: ' + name)


def camera_tensors(c2w):
    c2w = np.asarray(c2w, np.float64)
    require(c2w.shape == (4, 4) and np.isfinite(c2w).all(), 'Invalid c2w')
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = c2w[:3, :3].T
    w2c[:3, 3] = c2w[:3, :3].T @ -c2w[:3, 3]
    return {name: torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).cuda() for name, value in
            {'w2c': w2c, 'camera_position': c2w[:3, 3], 'background': np.zeros(3)}.items()}


def dc_heads(parameters, timestamp, camera):
    n = len(parameters['_spatial_means'])
    raw, conditional = np.empty((n, 1, 3), np.float32), np.empty((n, 1, 3), np.float32)
    for start in range(0, n, helper.CONTRACT['chunk_rows']):
        stop = min(n, start + helper.CONTRACT['chunk_rows'])
        arrays = helper.chunk_arrays(parameters, start, stop)
        b, v, _ = helper.covariance_parts(arrays)
        row = helper.evaluate_chunk(arrays, b, v, float(timestamp), np.asarray(camera, np.float64), 16)
        require(row['valid'].all(), 'Zero SH direction; no fallback permitted')
        raw[start:stop, 0] = ((row['raw_color'] - .5) / C0).astype(np.float32)
        conditional[start:stop, 0] = ((row['conditional_color'] - .5) / C0).astype(np.float32)
    require(np.isfinite(raw).all() and np.isfinite(conditional).all(), 'Nonfinite DC encoding')
    return {'raw_dc': torch.from_numpy(raw).cuda(), 'conditional_dc': torch.from_numpy(conditional).cuda(),
            'empty_rest': torch.empty((n, 0, 3), dtype=torch.float32, device='cuda')}


def one_forward(native, parameters, camera, heads, mode, view, result, frozen_tensors, frozen_rng):
    all_tensors = {**parameters, **camera, **heads}
    assert_tensors(all_tensors, frozen_tensors)
    require(rng() == frozen_rng, 'RNG changed before native forward')
    arguments = [parameters[name] for name in PARAMETER_ORDER]
    if mode != 'native':
        arguments[-2], arguments[-1] = heads[mode], heads['empty_rest']
    result['forward_attempt_count'] += 1
    with torch.no_grad():
        output = native.forward(*arguments, camera['w2c'], camera['camera_position'], camera['background'],
                                16 if mode == 'native' else 1, view['width'], view['height'],
                                view['focal_x'], view['focal_y'], view['center_x'], view['center_y'],
                                view['near_plane'], view['far_plane'], float(view['timestamp']))
        image = output[0].detach().cpu().numpy().copy()
    result['forward_count'] += 1
    require(image.shape == (3, view['height'], view['width']) and image.dtype == np.float32
            and np.isfinite(image).all(), 'Nonfinite or malformed native image')
    assert_tensors(all_tensors, frozen_tensors)
    require(rng() == frozen_rng, 'Native forward consumed RNG')
    return image


def synthetic_fixtures():
    q = [math.cos(math.pi/8), 0., 0., -math.sin(math.pi/8)]
    cases = []
    for name, timestamp, coupled, clipping in (
        ('moving_off_center', .5, True, False), ('at_time_center', 0., True, False),
        ('zero_velocity', .5, False, False), ('blend_bounds', .5, True, True)):
        colors = [-.25, 2., .25] if clipping else [.5, .5, .25]
        rest = np.zeros((1, 15, 3), np.float32)
        if not clipping:
            rest[0, 2, 1] = -.2/C1
        arrays = {'_spatial_means': [[0., 0., 3.]], '_temporal_means': [[0.]],
                  '_left_isoclinic_rotations': [q if coupled else [1., 0., 0., 0.]],
                  '_right_isoclinic_rotations': [q if coupled else [1., 0., 0., 0.]],
                  '_spatial_scales': [[math.log(.12)]*3], '_temporal_scales': [[math.log(1.4)]],
                  '_opacities': [[math.log(4.)]], '_sh_coefficients_0': [[[(c-.5)/C0 for c in colors]]],
                  '_sh_coefficients_rest': rest}
        arrays = {key: np.ascontiguousarray(value, np.float32) for key, value in arrays.items()}
        # Independent one-dimensional x/time rotation reference; no helper covariance/SH call.
        theta = 2*math.atan2(-float(arrays['_left_isoclinic_rotations'][0, 3]),
                           float(arrays['_left_isoclinic_rotations'][0, 0]))
        c, s = math.cos(theta), math.sin(theta)
        vx = math.exp(2*float(arrays['_spatial_scales'][0, 0])); vt = math.exp(2*float(arrays['_temporal_scales'][0, 0]))
        b = s*s*vx+c*c*vt
        dx = c*s*(vt-vx)/b*timestamp
        raw_color = .5+C0*arrays['_sh_coefficients_0'][0, 0].astype(np.float64)
        conditional_color = raw_color.copy()
        conditional_color[1] -= C1*float(rest[0, 2, 1])*dx/math.hypot(dx, 3.)
        view = {'timestamp': timestamp, 'width': 64, 'height': 64, 'focal_x': 48., 'focal_y': 48.,
                'center_x': 32., 'center_y': 32., 'near_plane': .1, 'far_plane': 100.}
        cases.append({'name': name, 'arrays': arrays, 'view': view, 'pixel_yx': CONTRACT['synthetic_fixed_pixel_yx'][name],
                      'raw_color': raw_color, 'conditional_color': conditional_color, 'clipping': clipping})
    return cases


def run_synthetic(result, out):
    cpu_runtime()
    cpu_rng = rng()
    cases = synthetic_fixtures()
    native = gpu_runtime()
    frozen_rng = rng()
    require(all(frozen_rng[k] == v for k, v in cpu_rng.items()), 'GPU setup consumed CPU RNG')
    result.update(rng_before=frozen_rng, cases=[], native_sha256=sha(NATIVE))
    tolerance = CONTRACT['synthetic_max_abs_tolerance']
    for case in cases:
        cpu = {name: torch.from_numpy(value) for name, value in case['arrays'].items()}
        cpu_before = fingerprints(cpu)
        parameters = {name: value.cuda() for name, value in cpu.items()}
        camera = camera_tensors(np.eye(4))
        heads = dc_heads(cpu, case['view']['timestamp'], np.zeros(3))
        frozen = guard_tensors({**parameters, **camera, **heads})
        before = fingerprints({**parameters, **camera, **heads})
        images = {mode: [] for mode in CONTRACT['cycle_order']}
        record = {'name': case['name'], 'pixel_yx': case['pixel_yx'], 'input_sha256_before': before,
                  'cpu_parameter_sha256_before': cpu_before,
                  'raw_color_reference': case['raw_color'].tolist(), 'conditional_color_reference': case['conditional_color'].tolist()}
        result['cases'].append(record)
        for repeat in range(2):
            for mode in CONTRACT['cycle_order']:
                images[mode].append(one_forward(native, parameters, camera, heads, mode, case['view'], result, frozen, frozen_rng))
        images = {key: np.stack(value) for key, value in images.items()}
        with (out / (case['name']+'.npz')).open('xb') as stream:
            np.savez_compressed(stream, **images)
        n_b = float(np.max(np.abs(images['native'].astype(np.float64)-images['raw_dc'])))
        require(n_b <= tolerance, 'Synthetic native/raw DC bridge failed')
        errors, alphas = {}, {}
        y, x = case['pixel_yx']
        for mode, stack in images.items():
            color = case['conditional_color'] if mode == 'conditional_dc' else case['raw_color']
            alpha = stack[:, 2].astype(np.float64)/color[2]
            expected = alpha[:, None]*np.maximum(color, 0.)[None, :, None, None]
            errors[mode] = float(np.max(np.abs(stack.astype(np.float64)-expected)))
            alphas[mode] = alpha[:, y, x].tolist()
            require(errors[mode] <= tolerance and np.all((alpha[:, y, x] >= .05) & (alpha[:, y, x] <= .99)),
                    'Synthetic fixed-pixel support/independent color reference failed')
        separation = float(np.max(np.abs(images['conditional_dc'][:,:,y,x]-images['raw_dc'][:,:,y,x])))
        if case['name'] == 'moving_off_center':
            require(separation > 10*tolerance, 'Fixed moving case not distinguishable')
        else:
            require(float(np.max(np.abs(images['conditional_dc']-images['raw_dc']))) <= tolerance,
                    'Synthetic degenerate control differs')
        if case['clipping']:
            require(all(float(stack[:,0].max()) <= tolerance and float(stack[:,1,y,x].min()) > 1.
                        for stack in images.values()), 'Blend lower-clamp/no-upper-clamp semantics failed')
        record.update(native_raw_bridge_max_abs=n_b, independent_reference_max_abs=errors,
                      fixed_pixel_alpha=alphas, fixed_pixel_conditional_difference=separation,
                      cpu_parameter_sha256_after=fingerprints(cpu),
                      input_sha256_after=fingerprints({**parameters, **camera, **heads}))
        require(record['input_sha256_after'] == before, 'Synthetic inputs mutated')
        require(record['cpu_parameter_sha256_after'] == cpu_before, 'Synthetic CPU inputs mutated')
        record['passed'] = True
    result['rng_after'] = rng()
    require(result['rng_after'] == frozen_rng and result['forward_count'] == 24, 'Synthetic count/RNG mismatch')
    result.update(all_passed=True, rng_unchanged=True, gpu_parameters_unchanged=True, cpu_parameters_unchanged=True)


def run_model(args, metadata, result, out):
    cpu_runtime()
    cpu_rng = rng()
    reader = load_module('sh_forward_passive_reader', READER)
    item = next(m for m in metadata['models'] if m['run'] == args.model)
    bundle, cpu, bases, load_info = helper.inspect_model(reader, item)
    require(bases == 16 and rng() == cpu_rng, 'Saved SH bases or passive CPU RNG differ')
    result.update(reader=load_info, model_name=args.model, N=len(cpu['_spatial_means']),
                  cpu_parameter_sha256_before=helper.allowed_tensor_fingerprints(cpu))
    native = gpu_runtime()
    parameters = {name: cpu[name].detach().to(device='cuda', copy=True).contiguous() for name in PARAMETER_ORDER}
    result['gpu_parameter_sha256_before'] = fingerprints(parameters)
    frozen_rng = rng()
    require(all(frozen_rng[k] == v for k, v in cpu_rng.items()), 'Setup consumed CPU RNG')
    result.update(rng_before=frozen_rng, frames=[], native_sha256=sha(NATIVE))
    artifacts = args.artifacts.resolve()
    require(artifacts.is_relative_to(ROOT / 'artifacts/sh_direction_forward') and artifacts.name == args.model,
            'Artifacts must be a new model directory within artifacts/sh_direction_forward')
    artifacts.mkdir(parents=True, exist_ok=False)
    for view in metadata['observers']:
        row = view['train_row']
        print(f'{args.model} train row {row}: 32 fixed forwards', flush=True)
        camera = camera_tensors(view['c2w'])
        heads = dc_heads(cpu, view['timestamp'], view['camera_position'])
        all_inputs = {**parameters, **camera, **heads}
        frozen = guard_tensors(all_inputs)
        view_input_hash = fingerprints({**camera, **heads})
        images = {mode: [] for mode in CONTRACT['cycle_order']}
        sequence = ['native']*4 + CONTRACT['cycle_order']*8 + ['native']*4
        for mode in sequence:
            images[mode].append(one_forward(native, parameters, camera, heads, mode, view, result, frozen, frozen_rng))
        arrays = {key: np.stack(value) for key, value in images.items()}
        require(arrays['native'].shape == (16,3,240,320) and arrays['raw_dc'].shape == arrays['conditional_dc'].shape == (8,3,240,320),
                'Unexpected fixed NPZ shape')
        npz = artifacts / f'train_{row:03d}.npz'
        with npz.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        frame = {'train_row': row, 'npz_path': str(npz), 'npz_sha256': sha(npz), 'npz_bytes': npz.stat().st_size,
                 'shapes': {key: list(value.shape) for key,value in arrays.items()}, 'dtype': 'float32',
                 'forward_count': 32, 'sequence': sequence, 'view_input_sha256_before': view_input_hash,
                 'view_input_sha256_after': fingerprints({**camera, **heads})}
        require(frame['view_input_sha256_after'] == view_input_hash, 'View/head inputs changed')
        result['frames'].append(frame)
        write_new(out / f'partial_{len(result["frames"]):02d}.json', result)
        del all_inputs, frozen, heads, camera, images, arrays
    result['cpu_parameter_sha256_after'] = helper.allowed_tensor_fingerprints(cpu)
    result['gpu_parameter_sha256_after'] = fingerprints(parameters)
    result['rng_after'] = rng()
    require(result['cpu_parameter_sha256_before'] == result['cpu_parameter_sha256_after'], 'CPU model inputs changed')
    require(result['gpu_parameter_sha256_before'] == result['gpu_parameter_sha256_after'], 'GPU model inputs changed')
    require(result['rng_after'] == frozen_rng and result['forward_count'] == 256 and len(result['frames']) == 8,
            'Wrong fixed count or RNG change')
    result.update(cpu_parameters_unchanged=True, gpu_parameters_unchanged=True, rng_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('synthetic', 'prepare', 'run'):
        sub = commands.add_parser(name); sub.add_argument('--out', type=Path, required=True)
        if name in ('synthetic','run'):
            sub.add_argument('--gpu', action='store_true')
        if name == 'prepare':
            sub.add_argument('--engineering', type=Path, required=True)
        if name == 'run':
            sub.add_argument('--metadata', type=Path, required=True); sub.add_argument('--metadata-sha256', required=True)
            sub.add_argument('--model', choices=RUNS, required=True); sub.add_argument('--artifacts', type=Path, required=True)
    args = parser.parse_args()
    require(args.command == 'prepare' or args.gpu, 'GPU execution requires explicit --gpu')
    out = args.out.resolve()
    require(out.is_relative_to(ROOT/'reports') and out != ROOT/'reports', 'Output must be a new reports subdirectory')
    out.mkdir(exist_ok=False, parents=False)
    result = {'schema': 'sh_direction_forward.'+args.command+'.v1', 'complete': False, 'forward_count': 0,
              'forward_attempt_count': 0, 'started_utc': datetime.now(timezone.utc).isoformat(),
              'image_pixels_decoded': False, 'backward_or_optimizer_used': False, 'model_saved': False,
              'scope': 'Forward-only raw float32 evidence; no quality metric or interpretation by worker'}
    metadata, error, started = None, None, time.monotonic()
    try:
        result['source_sha256_before'] = core_bindings()
        guard_imports(cuda_allowed=False)
        if args.command == 'prepare':
            metadata = prepare_metadata(args.engineering)
            write_new(out/'metadata.json', metadata)
            result['metadata_sha256'] = sha(out/'metadata.json')
            require(metadata == prepare_metadata(args.engineering), 'Prepare input binding changed')
        elif args.command == 'synthetic':
            run_synthetic(result, out)
        else:
            metadata = validate_metadata(args.metadata, args.metadata_sha256)
            result.update(metadata_sha256=args.metadata_sha256, bound_sha256_before=metadata['bound_sha256'])
            run_model(args, metadata, result, out)
        result['complete'] = True
    except BaseException as caught:
        error = caught
        result['error'] = {'type':type(caught).__name__, 'message':str(caught), 'traceback':traceback.format_exc()}
    finally:
        try:
            result['source_sha256_after'] = core_bindings()
            require(result['source_sha256_before'] == result['source_sha256_after'], 'Core input changed during execution')
            if args.command == 'run' and metadata is not None:
                # Byte verification only: do not rerun prepare's no-Torch/no-CUDA phase.
                require(sha(args.metadata) == args.metadata_sha256, 'Metadata changed during worker')
                check_files(metadata['bound_sha256'])
                result['bound_sha256_after'] = dict(metadata['bound_sha256'])
            guard_imports(cuda_allowed=args.command != 'prepare')
            result['inputs_unchanged'] = True
        except BaseException as failure:
            error = error or failure
            result['final_check_error'] = {'type':type(failure).__name__, 'message':str(failure)}
        if error is not None:
            result['complete'] = False
        result['elapsed_seconds'] = time.monotonic()-started
        write_new(out/'result.json', result)
    print(json.dumps({'complete':result['complete'], 'forward_count':result['forward_count'], 'result':str(out/'result.json')}), flush=True)
    if error is not None:
        raise RuntimeError('Attempt failed; evidence preserved') from error


if __name__ == '__main__':
    main()
