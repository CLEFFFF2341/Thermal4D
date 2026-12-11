"""Synthetic DC-adjoint check; no real model/data, training or backend build.

CPU is the default. Explicit --gpu uses only the existing installed rasterizer.
The oracle composes native single-primitive alpha images in known depth orders;
it is independent of the backward implementation, not of the forward kernel.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import pickle
import random
import sys
import traceback

import check_native_sh_position as sh
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'reports/VISIBILITY_ATTRIBUTION_CHECK_PLAN.md'
KEYS = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
        'left_isoclinic_rotations', 'right_isoclinic_rotations', 'opacities',
        'sh_coefficients_0', 'sh_coefficients_rest')
CONTRACT = {'height': 64, 'width': 64, 'repeats': 2,
            'alpha_cutoff': float(np.float32(1 / 255)),
            'transmittance_cutoff': float(np.float32(1e-4)),
            'gradient_absolute_tolerance': 2e-4,
            'gradient_relative_tolerance': 2e-5,
            'render_absolute_tolerance': 2e-5}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bindings():
    paths = [Path(__file__), PLAN, Path(sh.__file__), sh.NATIVE,
             sh.BACKEND / 'torch_bindings/rasterization.py']
    paths += [sh.BACKEND / 'rasterization/include' / name for name in
              ('kernels_forward.cuh', 'kernels_backward.cuh', 'sh_utils.cuh', 'rasterization_config.h')]
    return {str(path.resolve()): digest(path.read_bytes()) for path in paths}


def fixture(name, depths, opacities, timestamp=0., coupled=False, tied=False):
    n = len(depths)
    arrays = sh.fixture(name, timestamp, coupled, 1, [32, 40] if coupled else [32, 32])['arrays']
    arrays = {key: np.repeat(value, n, axis=0) if key in KEYS else value.copy()
              for key, value in arrays.items()}
    arrays['spatial_means'][:, 2] = depths
    arrays['opacities'][:, 0] = [math.log(x / (1 - x)) for x in opacities]
    arrays['sh_coefficients_0'] = np.zeros((n, 1, 3), dtype=np.float32)
    arrays['sh_coefficients_rest'] = np.empty((n, 0, 3), dtype=np.float32)
    arrays = {key: np.ascontiguousarray(value, dtype=np.float32) for key, value in arrays.items()}
    orders = [list(range(n))] if not tied else [[0, 1], [1, 0]]
    return {'name': name, 'timestamp': timestamp, 'arrays': arrays, 'allowed_orders': orders}


def fixtures():
    return [fixture('single', [3.], [.6]),
            fixture('occlusion', [2.9, 3.1], [.6, .8]),
            fixture('coupled_off_time', [2.9, 3.2], [.6, .7], .5, True),
            fixture('equal_depth', [3., 3.], [.65, .9], tied=True),
            fixture('early_stop', [2.8 + .01 * i for i in range(8)], [.99] * 8)]


def pixel_maps():
    y, x = np.mgrid[:64, :64]
    error = (.1 + .7 * x / 63) * (.2 + .6 * y / 63)
    structure = ((x + y) % 7 < 3).astype(np.float32)
    return np.ascontiguousarray(np.stack([error, np.ones_like(error), structure]), dtype=np.float32)


def compose(alpha, order):
    """Float32 front-to-back support, including native cutoff and early stopping."""
    transmittance = np.ones_like(alpha[0], dtype=np.float32)
    weights = np.zeros_like(alpha)
    for index in order:
        active = ((transmittance >= CONTRACT['transmittance_cutoff']) &
                  (alpha[index] >= CONTRACT['alpha_cutoff']))
        weights[index] = np.where(active, transmittance * alpha[index], np.float32(0))
        transmittance = np.where(active, transmittance * (np.float32(1) - alpha[index]), transmittance)
    return weights, transmittance


def cpu_checks():
    alpha = np.array([[[.2]], [[.5]]], dtype=np.float32)
    weights, t = compose(alpha, [0, 1])
    require(np.allclose(weights[:, 0, 0], [.2, .4], rtol=0, atol=1e-7), 'Occlusion composition failed')
    require(abs(float(t[0, 0]) - .4) < 1e-7, 'Transmittance composition failed')
    reverse, _ = compose(alpha, [1, 0])
    require(np.allclose(reverse[:, 0, 0], [.1, .5], rtol=0, atol=1e-7), 'Order sensitivity missing')
    require(abs(float(weights.sum() - reverse.sum())) < 1e-7, 'Constant-color total must be order invariant here')
    small = np.array([[[.001]], [[.2]]], dtype=np.float32)
    w, _ = compose(small, [0, 1])
    require(w[0, 0, 0] == 0 and w[1, 0, 0] == small[1, 0, 0], 'Alpha cutoff failed')
    w, t = compose(np.full((8, 1, 1), .99, dtype=np.float32), list(range(8)))
    require(np.count_nonzero(w) == 2 and t[0, 0] < 1e-4, 'Early stop must include threshold-crossing fragment')
    cases = fixtures()
    require([len(case['arrays']['spatial_means']) for case in cases] == [1, 2, 2, 2, 8], 'Fixture changed')
    require(all(case['arrays']['sh_coefficients_rest'].shape[1] == 0 for case in cases), 'SH rest is not empty')
    require(np.isfinite(pixel_maps()).all() and np.min(pixel_maps()) >= 0, 'Invalid detached maps')
    require('torch' not in sys.modules, 'CPU mode imported Torch')
    return {'passed': True, 'checks': ['occlusion', 'order_sensitivity', 'constant_total', 'alpha_cutoff',
                                      'early_stop', 'fixed_fixtures', 'empty_SH_rest', 'nonnegative_maps', 'no_torch'],
            'native_forward_or_backward_measured': False}


def gpu_check(result, raw):
    import torch
    import FasterGS4DCudaBackend._C as native
    require(Path(sys.prefix).resolve() == sh.PREFIX.resolve(), 'Wrong Python environment')
    require(Path(native.__file__).resolve() == sh.NATIVE.resolve() and
            digest(Path(native.__file__).read_bytes()) == sh.EXPECTED_NATIVE_SHA, 'Wrong installed native binary')
    torch.cuda.set_device(0)
    torch.cuda.init()
    wrapper = sh.BACKEND / 'torch_bindings/rasterization.py'
    spec = importlib.util.spec_from_file_location('_visibility_attribution_rasterizer', wrapper)
    raster = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = raster
    spec.loader.exec_module(raster)
    result['runtime'] = {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                         'gpu': torch.cuda.get_device_name(0), 'native': native.__file__}

    def rng_hash():
        return {'python': digest(pickle.dumps(random.getstate())),
                'numpy': digest(pickle.dumps(np.random.get_state())),
                'torch_cpu': digest(torch.get_rng_state().numpy().tobytes()),
                'torch_cuda': digest(torch.cuda.get_rng_state(0).cpu().numpy().tobytes())}

    initial_rng = rng_hash()
    result['rng_before'] = initial_rng
    maps = pixel_maps()
    raw['pixel_maps'] = maps
    result['pixel_maps_sha256'] = digest(maps.tobytes())
    result['cases'] = []
    try:
        for case in fixtures():
            arrays = case['arrays']
            tensors = {key: torch.from_numpy(value.copy()).to('cuda:0') for key, value in arrays.items()}
            before = sh.array_digest(arrays)
            n = len(arrays['spatial_means'])
            settings = raster.RasterizerSettings(tensors['w2c'], tensors['cam_position'], tensors['bg_color'],
                                                 1, 64, 64, 48., 48., 32., 32., .1, 100., case['timestamp'])
            alpha = []
            with torch.no_grad():
                for index in range(n):
                    output = native.forward(*(tensors[key][index:index + 1].contiguous() for key in KEYS),
                                            *settings.as_tuple())[0]
                    require(bool(torch.isfinite(output).all()), 'Nonfinite solo render')
                    require(torch.equal(output[0], output[1]) and torch.equal(output[1], output[2]), 'Solo color changed')
                    alpha.append(output[0].cpu().numpy() * np.float32(2))
            alpha = np.stack(alpha)
            require(np.isfinite(alpha).all() and alpha.max() < 1 and alpha.max() > .05 and alpha.min() >= 0,
                    'Invalid or unsupported alpha oracle')
            raw[case['name'] + '_solo_alpha'] = alpha
            record = {'name': case['name'], 'timestamp': case['timestamp'], 'allowed_orders': case['allowed_orders'],
                      'input_sha256_before': before, 'solo_alpha_sha256': digest(alpha.tobytes()), 'repeats': []}
            result['cases'].append(record)
            references = []
            for order in case['allowed_orders']:
                weights, transmittance = compose(alpha, order)
                expected = sh.C0 * np.einsum('ihw,chw->ic', weights.astype(np.float64), maps.astype(np.float64))
                references.append((order, weights, expected))
                if case['name'] == 'early_stop':
                    require(bool((np.count_nonzero(weights, axis=0) < n)[32, 32]) and transmittance[32, 32] < 1e-4,
                            'Fixed early-stop fixture did not exercise early termination')
            record['reference_gradients'] = [{'order': order, 'gradient': expected.tolist()}
                                            for order, _, expected in references]
            for repeat in range(CONTRACT['repeats']):
                dummy = torch.zeros_like(tensors['sh_coefficients_0'], requires_grad=True)
                inputs = [dummy if key == 'sh_coefficients_0' else tensors[key] for key in KEYS]
                density = torch.empty(0, dtype=torch.float32, device='cuda:0')
                prediction = raster.diff_rasterize(*inputs, density, settings)
                upstream = torch.from_numpy(maps.copy()).to('cuda:0')
                objective = (prediction * upstream).sum()
                gradient, = torch.autograd.grad(objective, dummy)
                observed = gradient.detach().cpu().numpy()[:, 0]
                image = prediction.detach().cpu().numpy()
                require(np.isfinite(observed).all() and np.isfinite(image).all(), 'Nonfinite native result')
                matches, comparisons = [], []
                for order, weights, expected in references:
                    errors = np.abs(observed.astype(np.float64) - expected)
                    bound = CONTRACT['gradient_absolute_tolerance'] + CONTRACT['gradient_relative_tolerance'] * np.abs(expected)
                    image_error = float(np.max(np.abs(image - .5 * weights.astype(np.float64).sum(0)[None])))
                    passed = bool(np.all(errors <= bound)) and image_error <= CONTRACT['render_absolute_tolerance']
                    if passed:
                        matches.append(order)
                    comparisons.append({'order': order, 'matches': passed, 'max_gradient_abs_error': float(errors.max()),
                                        'max_error_to_bound_ratio': float(np.max(errors / bound)),
                                        'max_render_abs_error': image_error})
                raw[f'{case["name"]}_repeat{repeat}_gradient'] = observed
                raw[f'{case["name"]}_repeat{repeat}_image'] = image
                record['repeats'].append({'repeat': repeat, 'gradient': observed.tolist(),
                                          'matching_orders': matches, 'reference_checks': comparisons,
                                          'image_sha256': digest(image.tobytes()), 'gradient_sha256': digest(observed.tobytes())})
                require(matches, 'Native adjoint does not match any allowed compositing order')
                require(bool((dummy == 0).all()) and dummy.grad is None and density.numel() == 0,
                        'Auxiliary values/grad storage/density changed')
                require(all(value.grad is None and not value.requires_grad for value in tensors.values()),
                        'Detached inputs unexpectedly accumulated gradients')
            after = sh.array_digest({key: value.detach().cpu().numpy() for key, value in tensors.items()})
            record['input_sha256_after'] = after
            record['inputs_unchanged'] = before == after == sh.array_digest(arrays)
            require(record['inputs_unchanged'], 'Native operation changed synthetic inputs')
    finally:
        result['rng_after'] = rng_hash()
        result['rng_unchanged'] = result['rng_after'] == initial_rng
    require(result['rng_unchanged'], 'Synthetic probe consumed RNG')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gpu', action='store_true')
    mode.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(args.out.resolve().is_relative_to(ROOT / 'reports'), 'Output must stay below research reports')
    require(not args.out.exists(), 'Refusing to overwrite an attempt')
    args.out.mkdir(parents=True)
    result = {'schema': 'visibility_attribution.synthetic.v1', 'all_passed': False, 'gpu_requested': args.gpu,
              'contract': CONTRACT, 'real_model_or_images_loaded': False, 'training_or_optimizer_used': False,
              'backend_compiled_or_replaced': False, 'scope': 'auxiliary-call DC adjoint; no RGB-quality or IR-utility claim'}
    initial, raw = None, {}
    try:
        initial = bindings()
        result['bindings_before'] = initial
        require(initial[str(sh.NATIVE.resolve())] == sh.EXPECTED_NATIVE_SHA, 'Native binary changed')
        result['cpu_checks'] = cpu_checks()
        if args.gpu:
            gpu_check(result, raw)
        result['all_passed'] = True
    except BaseException as error:
        result['error'] = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
    finally:
        if initial is not None:
            result['bindings_after'] = bindings()
            result['bindings_unchanged'] = initial == result['bindings_after']
            result['all_passed'] = result['all_passed'] and result['bindings_unchanged']
        if raw:
            artifact = args.out / 'raw_arrays.npz'
            with artifact.open('xb') as stream:
                np.savez_compressed(stream, **raw)
            result['raw_arrays_sha256'] = digest(artifact.read_bytes())
        with (args.out / 'result.json').open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({'all_passed': result['all_passed'], 'gpu_requested': args.gpu,
                      'cases_completed': len(result.get('cases', [])), 'error': result.get('error', {}).get('message')}))
    return 0 if result['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
