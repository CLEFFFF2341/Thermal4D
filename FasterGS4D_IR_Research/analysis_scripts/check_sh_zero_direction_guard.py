"""Registered CPU/native engineering checks for the staged exact-zero guard.

No installation, training, quality metrics, tolerance search, or retry. The GPU
matrix contains exactly 9 main forwards, 7 original guard probes, 9 backwards,
and 3 FusedAdam.step calls. Only the parent may write an actual process receipt.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
STAGE = ROOT / 'prototypes/sh_zero_direction_guard'
FROZEN = ROOT / 'src/Methods/FasterGS4D'
BACKEND = FROZEN / 'FasterGS4DCudaBackend/FasterGS4DCudaBackend'
WRAPPER = BACKEND / 'torch_bindings/rasterization.py'
ADAM = BACKEND / 'torch_bindings/adam.py'
NATIVE = PYTHON.parent / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
PLAN = ROOT / 'reports/SH_ZERO_DIRECTION_GUARD_ENGINEERING_PLAN.md'
SIGN = ROOT / 'reports/SH_ZERO_DIRECTION_GUARD_FIXTURE_SIGN_CLARIFICATION.md'
MANIFEST = STAGE / 'manifest.json'
CAPTURE = ROOT / 'reports/sh_direction_failure_capture_attempt1/failed_call.pt'
VISIBILITY = ROOT / 'reports/sh_direction_visibility_attempt1/result.json'
PINNED = {PLAN: 'c287906accaf94696e10a962903f6b805682793b3a5bbc865c10d095adc5029c',
          SIGN: 'ac1e6dbceb21e6dea90ead7397963bf1049ce28adb283318d3dbeb1f815c10fd',
          MANIFEST: '96c211be5d65c84a63d7b056f79422a97d62474b73fd86599bd8c785ecd0eaaf',
          NATIVE: 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042',
          CAPTURE: '55deb862078d04e80082300f9838d5918caac4b216960d5aa7656253a4eb30b5',
          VISIBILITY: '13dbbcb0c2224bf42734dc7d228e310ea4e776c37e5201bb37b4f957380e15c1'}
KEYS = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
        'left', 'right', 'raw_opacities', 'sh0', 'shrest')
PREP = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
        'left', 'right', 'sh0', 'shrest')
GROUPS = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
          'left_isoclinic_rotations', 'right_isoclinic_rotations', 'opacities',
          'sh_coefficients_0', 'sh_coefficients_rest')
CAMERA = ('width', 'height', 'focal_x', 'focal_y', 'center_x', 'center_y', 'near_plane', 'far_plane')
MODES = ('native', 'raw_bridge', 'conditional')
CONTRACT = {'forward_atol': 5e-6, 'gradient_atol': 2e-5, 'gradient_rtol': 2e-4,
            'main_forward': 9, 'guard_forward': 7, 'total_forward': 16,
            'backward': 9, 'adam_steps': 3, 'gpu': 0,
            'B1_modes_repeats': [[mode, repeat] for mode in MODES for repeat in range(2)],
            'B2_modes': list(MODES), 'B3_target_left_second_sign': -1,
            'B1_cotangent_channels': [1/6, 1/3, 1/2],
            'B2_adam': {'step_before': 7, 'step_after': 8, 'm': .03, 'v': .04,
                        'lr': [.0025, .000125], 'betas': [.9, .999], 'eps': 1e-15}}


def require(value, message):
    if not bool(value):
        raise AssertionError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def same_path(a, b):
    return Path(a).resolve() == Path(b).resolve()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def committed(path):
    """Verify HEAD bytes, or the committed Git LFS pointer's SHA256 oid."""
    path = Path(path).resolve()
    relative = path.relative_to(ROOT).as_posix()
    data = git('show', 'HEAD:' + relative)
    if data.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
        lines = data.decode('ascii').splitlines()
        require('oid sha256:' + sha(path) in lines and 'size ' + str(path.stat().st_size) in lines,
                'Committed LFS pointer differs: ' + relative)
    else:
        # Git may store LF while this Windows checkout has CRLF. Compare the
        # repository's own clean-filtered blob identity; source_bindings still
        # freezes the exact working-tree bytes for both prepare and execution.
        head_blob = git('rev-parse', 'HEAD:' + relative).decode().strip()
        working_blob = git('hash-object', '--path=' + relative, str(path)).decode().strip()
        # Some existing files were checked out with CRLF before core.autocrlf
        # was set false. Accept only the exact whole-file LF-to-CRLF expansion,
        # with no other content changes or mixed original carriage returns.
        historical_crlf = b'\r' not in data and path.read_bytes() == data.replace(b'\n', b'\r\n')
        require(head_blob == working_blob or historical_crlf, 'Uncommitted source/metadata: ' + relative)


def source_bindings():
    for path, expected in PINNED.items():
        require(sha(path) == expected, 'Pinned prerequisite changed: ' + str(path))
    manifest = read(MANIFEST)
    require(manifest['installed'] is False, 'Only the uninstalled staging is in scope')
    paths = [Path(__file__).resolve(), *PINNED, STAGE/'check_cpu.py', STAGE/'cpu_check_attempt1.json']
    for item in manifest['files']:
        source, target = Path(item['source']), Path(item['target'])
        require(sha(source) == item['sha256'], 'Staging source changed')
        require(target.exists() == item['target_exists'], 'Staging was installed or target disappeared')
        if target.exists():
            require(sha(target) == item['target_before_sha256'], 'Frozen target changed')
            paths.append(target)
        paths.append(source)
    for name, expected in manifest['preserved_strict_functions'].items():
        require(sha(name) == expected, 'Frozen pure operator changed')
        paths.append(Path(name))
    paths.append(Path(manifest['design']['path']))
    require(sha(paths[-1]) == manifest['design']['sha256'], 'Staged design changed')
    for kind in ('script', 'result'):
        require(sha(manifest['cpu_check'][kind]) == manifest['cpu_check'][kind+'_sha256'], 'Prior CPU sanity changed')
    visibility = read(VISIBILITY)
    require(visibility['complete'] is True and visibility['forward_calls_attempted'] == 4,
            'Prior native visibility evidence incomplete')
    tile = Path(visibility['tile_artifact']['path'])
    require(sha(tile) == visibility['tile_artifact']['sha256'], 'Native visibility tile artifact changed')
    paths.extend([tile, WRAPPER, ADAM])
    paths.extend(path for path in BACKEND.rglob('*') if path.is_file() and path.suffix in ('.cu', '.cuh', '.h', '.cpp'))
    return {str(path.resolve()): sha(path) for path in sorted(set(paths))}


def actual_command(stage, metadata_path, metadata_sha, out):
    command = [str(PYTHON.resolve()), '-B', '-u', str(Path(__file__).resolve()), stage,
               '--metadata', str(Path(metadata_path).resolve()), '--metadata-sha256', metadata_sha,
               '--out', str(Path(out).resolve())]
    return command + (['--gpu', '0'] if stage == 'gpu' else [])


def verify_cpu_receipt(result_path, process_path):
    result_path, process_path = Path(result_path).resolve(), Path(process_path).resolve()
    result, process = read(result_path), read(process_path)
    require(result['schema'] == 'sh_zero_direction_guard.engineering_result.v1'
            and result['stage'] == 'cpu' and result['complete'] is True and result['all_passed'] is True,
            'Prerequisite A did not pass')
    require(result['gpu_used'] is False and result['cuda_initialized'] is False
            and result['native_backend_imported'] is False, 'A exceeded CPU scope')
    require(result['source_sha256_before'] == result['source_sha256_after'] == source_bindings(),
            'A source bytes no longer match')
    require(result['rng_unchanged'] is True and result['inputs_unchanged'] is True
            and all(row['passed'] is True for row in result['checks']) and result['legacy_sanity_count'] == 16,
            'A checks/invariants incomplete')
    expected = actual_command('cpu', result['metadata_path'], result['metadata_sha256'], result_path.parent)
    require(process['actual_exit_code'] == 0 and process['pid'] == result['pid']
            and same_path(process['cwd'], ROOT) and process.get('started_utc') and process.get('finished_utc'),
            'A actual process identity/exit differs')
    require(len(process['command']) == len(expected), 'A command length differs')
    path_slots = (0, 3, 6, 10)
    require(all(same_path(a, b) if index in path_slots else a == b
                for index, (a, b) in enumerate(zip(process['command'], expected))), 'A actual command differs')
    require(same_path(process['result_path'], result_path) and process['result_sha256'] == sha(result_path),
            'A process does not bind its real result')
    require(sha(result['metadata_path']) == result['metadata_sha256'], 'A metadata changed')
    for item in result['artifacts']:
        require(sha(item['path']) == item['sha256'], 'A artifact changed')
    require(process.get('logs') and all(Path(path).is_file() for path in process['logs'].values()), 'A logs missing')
    return {'result': str(result_path), 'result_sha256': sha(result_path),
            'process': str(process_path), 'process_sha256': sha(process_path),
            'logs_sha256': {str(Path(path).resolve()): sha(path) for path in process['logs'].values()}}


def prepare(args):
    require('torch' not in sys.modules, 'Metadata preparation must not import Torch')
    sources = source_bindings()
    require(args.run_out is not None and not args.run_out.resolve().exists(), 'Fresh run output required')
    require(args.run_out.resolve().parent == ROOT/'reports', 'Run output must be a direct reports child')
    prerequisite = None
    if args.stage == 'gpu':
        require(args.cpu_result is not None and args.cpu_process is not None, 'GPU metadata needs actual A receipts')
        prerequisite = verify_cpu_receipt(args.cpu_result, args.cpu_process)
    else:
        require(args.cpu_result is None and args.cpu_process is None, 'CPU metadata has no A prerequisite')
    for name in sources:
        path = Path(name)
        if path.is_relative_to(ROOT):
            committed(path)
    args.out.mkdir()
    metadata = {'schema': 'sh_zero_direction_guard.engineering_metadata.v1', 'stage': args.stage,
                'created_utc': utc(), 'source_sha256': sources, 'contract': CONTRACT,
                'python': str(PYTHON.resolve()), 'cwd': str(ROOT), 'output_directory': str(args.run_out.resolve()),
                'git_commit': git('rev-parse', 'HEAD').decode().strip(), 'cpu_prerequisite': prerequisite,
                'scope': 'Staging engineering only; no installation, training, quality, or GT',
                'B3_sign': 'Original positive quaternion sign is not tested as active; separately committed clarification applies'}
    write(args.out/'metadata.json', metadata)
    print(json.dumps({'metadata': str(args.out/'metadata.json'), 'sha256': sha(args.out/'metadata.json')}))


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_guard():
    package = types.ModuleType('_sh_guard_engineering')
    package.__path__ = [str(STAGE), str(FROZEN)]
    sys.modules[package.__name__] = package
    return importlib.import_module(package.__name__ + '.SHVisibilityGuard')


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode() + value.numpy().tobytes()).hexdigest()


def input_hashes(values):
    return {key: tensor_digest(value) for key, value in values.items()}


def rng_state(torch, gpu=False):
    import numpy as np
    result = {'python': hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
              'numpy': hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
              'torch_cpu': tensor_digest(torch.get_rng_state())}
    if gpu:
        result['torch_cuda'] = tensor_digest(torch.cuda.get_rng_state(0))
    return result


def check(result, name, value, **details):
    passed = bool(value)
    result['checks'].append({'name': name, 'passed': passed, **details})
    require(passed, 'Check failed: ' + name)


def compare(torch, result, name, actual, reference, forward=False, exact=False):
    require(actual.shape == reference.shape, 'Shape differs: ' + name)
    a, b = actual.detach().cpu().double(), reference.detach().cpu().double()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    diff = (a-b).abs()
    limit = torch.zeros_like(b) if exact else (torch.full_like(b, CONTRACT['forward_atol']) if forward else
             CONTRACT['gradient_atol'] + CONTRACT['gradient_rtol']*b.abs())
    norm_a, norm_b, norm_d = (float(torch.linalg.vector_norm(x.reshape(-1))) for x in (a, b, a-b))
    details = {'max_abs_error': float(diff.max()) if diff.numel() and finite else 0. if finite else None,
               'actual_l2': norm_a if finite else None, 'reference_l2': norm_b if finite else None,
               'error_l2': norm_d if finite else None,
               'relative_error_l2': norm_d/norm_b if finite and norm_b > 0 else None,
               'actual_max_abs': float(a.abs().max()) if a.numel() and finite else 0. if finite else None,
               'reference_max_abs': float(b.abs().max()) if b.numel() and finite else 0. if finite else None,
               'violation_count': int((diff > limit).sum()), 'elements': b.numel(),
               'rule': 'exact' if exact else '5e-6' if forward else '2e-5 + 2e-4 * abs(reference)'}
    check(result, name, finite and bool((diff <= limit).all()), **details)


def artifact(torch, result, path, content):
    with path.open('xb') as stream:
        torch.save(content, stream)
    result['artifacts'].append({'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size})


def rejects(operation, message=None):
    try:
        operation()
    except ValueError as error:
        require(message is None or str(error) == message, 'Unexpected error: ' + str(error))
        return
    raise AssertionError('Expected rejection did not occur')


def cpu_run(torch, guard, result, out):
    require(not torch.cuda.is_initialized(), 'CPU stage already initialized CUDA')
    before_rng = rng_state(torch)
    result['rng_before'] = before_rng
    legacy = load_file('_sh_guard_legacy_sanity', STAGE/'check_cpu.py')
    previous = sys.argv
    try:
        sys.argv = [str(STAGE/'check_cpu.py'), '--out', str(out/'legacy_sanity.json')]
        legacy.main()
    finally:
        sys.argv = previous
    sanity = read(out/'legacy_sanity.json')
    check(result, 'legacy_16_sanity', sanity['complete'] is True and sanity['count'] == 16)
    result['legacy_sanity_count'] = sanity['count']
    result['artifacts'].append({'path': str(out/'legacy_sanity.json'), 'sha256': sha(out/'legacy_sanity.json'),
                                'bytes': (out/'legacy_sanity.json').stat().st_size})

    def values(means):
        n = len(means)
        leaf = lambda data: torch.tensor(data, dtype=torch.float64, requires_grad=True)
        return dict(zip(PREP, (leaf(means), leaf([[0.]]*n), leaf([[-1., -1., -1.]]*n), leaf([[0.]]*n),
                             leaf([[1., 0., 0., 0.]]*n), leaf([[1., 0., 0., 0.]]*n),
                             leaf([[[.1, .2, .3]]]*n),
                             (torch.arange(n*45, dtype=torch.float64).reshape(n, 15, 3)*.003-.05).requires_grad_())))

    def route(p, cam, mode, bases, proof=None, statistics=None, policy='native_culled_exact_zero'):
        def probe(full, settings, bad, stats):
            require(all(full[key] is p[key] for key in PREP), 'CPU proof did not receive original full N tensors')
            return proof
        return guard.prepare_rgb_sh_guarded(*(p[key] for key in PREP), cam, 0., bases, mode,
                    policy=policy, opacities=torch.zeros((len(p['spatial_means']), 1), dtype=torch.float64),
                    rasterizer_settings=types.SimpleNamespace(cam_position=cam, timestamp=0., active_sh_bases=bases),
                    statistics=statistics, _probe=probe if proof is not None else None)

    archive = {}
    for mode in ('raw_bridge', 'conditional'):
        for bases in (4, 9, 16):
            for bad_rows in ([0], [0, 2]):
                label = f'{mode}_bases{bases}_bad' + '_'.join(map(str, bad_rows))
                means = [[.3, -.2, 2.], [.5, .4, 2.], [-.2, .6, 1.4], [.4, -.1, 3.]]
                for index in bad_rows:
                    means[index] = [0., 0., 0.]
                p = values(means)
                ref = {key: value.detach().clone().requires_grad_() for key, value in p.items()}
                cam = torch.zeros(3, dtype=torch.float64)
                hashes = input_hashes(p)
                good = torch.tensor([i for i in range(4) if i not in bad_rows])
                tiles = torch.tensor([0 if i in bad_rows else i+1 for i in range(4)], dtype=torch.int64)
                stats = guard.new_guard_statistics()
                actual, empty_rest, active = route(p, cam, mode, bases,
                           {'n_touched_tiles': tiles, 'n_instances': int(tiles.sum())}, stats)
                expected = guard.prepare_rgb_sh(*(ref[key].index_select(0, good) for key in PREP), cam, 0., bases, mode)[0]
                compare(torch, result, label+'/good_value', actual[good], expected, exact=True)
                compare(torch, result, label+'/bad_sh0', actual[bad_rows], p['sh0'][bad_rows], exact=True)
                cotangent = torch.zeros_like(actual)
                cotangent[good] = torch.tensor([.2, -.3, .7], dtype=torch.float64)
                grads = torch.autograd.grad(actual, tuple(p.values()), cotangent, allow_unused=True)
                refs = torch.autograd.grad(expected, tuple(ref.values()), cotangent[good], allow_unused=True)
                for key, grad, reference in zip(PREP, grads, refs):
                    check(result, label+'/'+key+'/none', (grad is None) == (reference is None))
                    if grad is not None:
                        compare(torch, result, label+'/'+key+'/gradient', grad, reference, exact=True)
                        check(result, label+'/'+key+'/bad_zero', bool((grad[bad_rows] == 0).all()))
                if mode == 'raw_bridge':
                    check(result, label+'/raw_unused_none', all(grads[i] is None for i in (1, 2, 3, 4, 5)))
                check(result, label+'/fullN_and_stats', actual.shape == (4, 1, 3) and empty_rest.shape == (4, 0, 3)
                      and active == 1 and stats['accepted_events'] == 1 and stats['excluded_row_events'] == len(bad_rows)
                      and stats['native_forward_attempts'] == 0)
                check(result, label+'/input_unchanged', input_hashes(p) == hashes)
                archive[label] = {'inputs': {key: value.detach() for key, value in p.items()},
                                  'dc': actual.detach(), 'gradients': dict(zip(PREP, grads)), 'cotangent': cotangent, 'stats': stats}

    # Independent degree-1 SH formula and analytic normalization Jacobian.
    # No call to the frozen subset helper supplies this oracle.
    c0, c1 = .28209479177387814, .4886025119029199
    for mode in ('raw_bridge', 'conditional'):
        p = values([[.3, -.4, 2.], [-.5, .2, 1.3]])
        cam = torch.tensor([.1, -.2, .05], dtype=torch.float64, requires_grad=True)
        hashes = input_hashes({**p, 'camera': cam})
        actual = route(p, cam, mode, 4)[0]
        with torch.no_grad():
            vector = p['spatial_means'] - cam
            radius = torch.sqrt((vector*vector).sum(-1, keepdim=True))
            direction = vector/radius
            x, y, z = (direction[:, i:i+1] for i in range(3))
            rest = p['shrest']
            expected = p['sh0'] + (c1/c0)*(-y*rest[:, 0] + z*rest[:, 1] - x*rest[:, 2])[:, None]
            cot = torch.tensor([[[.2, -.3, .7]], [[-.5, .4, .1]]], dtype=torch.float64)
            weights = cot[:, 0]
            gdir = (c1/c0)*torch.stack((-(weights*rest[:, 2]).sum(-1),
                                       -(weights*rest[:, 0]).sum(-1), (weights*rest[:, 1]).sum(-1)), -1)
            gposition = (gdir-direction*(direction*gdir).sum(-1, keepdim=True))/radius
            grest = torch.zeros_like(rest)
            grest[:, 0], grest[:, 1], grest[:, 2] = -(c1/c0)*y*weights, (c1/c0)*z*weights, -(c1/c0)*x*weights
        grads = torch.autograd.grad(actual, (*p.values(), cam), cot, allow_unused=True)
        prefix = 'analytic_degree1/'+mode
        compare(torch, result, prefix+'/value', actual, expected, forward=True)
        compare(torch, result, prefix+'/normalization_vjp', grads[0], gposition)
        compare(torch, result, prefix+'/camera_vjp', grads[-1], -gposition.sum(0))
        compare(torch, result, prefix+'/sh0_vjp', grads[6], cot)
        compare(torch, result, prefix+'/rest_vjp', grads[7], grest)
        # Identity rotations, timestamp=mu_t=0 give zero conditional extras.
        check(result, prefix+'/unused_or_zero', all(g is None for g in grads[1:6]) if mode == 'raw_bridge'
              else all(g is not None and bool((g == 0).all()) for g in grads[1:6]))
        check(result, prefix+'/inputs_unchanged', input_hashes({**p, 'camera': cam}) == hashes)
        archive[prefix] = {'inputs': {key: value.detach() for key, value in p.items()}, 'camera': cam.detach(),
                           'dc': actual.detach(), 'explicit_dc': expected, 'gradients': list(grads),
                           'analytic_position_vjp': gposition, 'analytic_rest_vjp': grest, 'cotangent': cot}

    p, cam = values([[0., 0., 0.], [.2, .1, 3.]]), torch.zeros(3, dtype=torch.float64)
    for label, proof in (('wrong_shape', {'n_touched_tiles': torch.tensor([0]), 'n_instances': 0}),
                         ('wrong_sum', {'n_touched_tiles': torch.tensor([0, 2]), 'n_instances': 3})):
        rejects(lambda: route(p, cam, 'raw_bridge', 4, proof))
        check(result, 'invalid_proof/'+label, True)
    # Default keyword omitted: it must remain strict even with valid proof inputs.
    rejects(lambda: guard.prepare_rgb_sh_guarded(*(p[key] for key in PREP), cam, 0., 4, 'raw_bridge'), guard.NORM_ERROR)
    check(result, 'default_policy_is_strict', True)
    a, b, spatial_variance, time_variance = math.sqrt(.5), -math.sqrt(.5), 1., 4.
    sigma_zt = a*b*(spatial_variance-time_variance)
    sigma_tt = b*b*spatial_variance+a*a*time_variance
    depth = 2*sigma_zt/sigma_tt
    check(result, 'B3_signed_clarification_analytic_depth', abs(sigma_zt-1.5) < 1e-14
          and abs(sigma_tt-2.5) < 1e-14 and abs(depth-1.2) < 1e-14 and depth > .2,
          sigma_zt=sigma_zt, sigma_tt=sigma_tt, depth=depth,
          source='Separate committed sign clarification; original positive sign would give -1.2')
    actual_fixture, actual_settings = synthetic(torch, True)
    a, b = (float(actual_fixture['left'][1, index]) for index in (0, 1))
    length = math.sqrt(a*a+b*b)
    a, b = a/length, b/length
    spatial_variance = math.exp(2*float(actual_fixture['spatial_scales'][1, 2]))
    time_variance = math.exp(2*float(actual_fixture['temporal_scales'][1, 0]))
    actual_depth = (actual_settings['timestamp']-float(actual_fixture['temporal_means'][1, 0])) * (
        a*b*(spatial_variance-time_variance)/(b*b*spatial_variance+a*a*time_variance))
    check(result, 'B3_actual_float32_fixture_matches_analytic_sign', b < 0
          and abs(actual_depth-1.2) <= CONTRACT['forward_atol']
          and actual_settings['near_plane'] < actual_depth < actual_settings['far_plane'], actual_depth=actual_depth)
    artifact(torch, result, out/'cpu_arrays.pt', archive)
    result['rng_after'] = rng_state(torch)
    result['rng_unchanged'] = result['rng_before'] == result['rng_after']
    result['inputs_unchanged'] = True
    check(result, 'CPU_rng_unchanged', result['rng_unchanged'])
    check(result, 'CPU_no_native_or_cuda', not torch.cuda.is_initialized()
          and 'FasterGS4DCudaBackend._C' not in sys.modules and 'Framework' not in sys.modules)


def synthetic(torch, active_rejection=False):
    """B2 fixture; B3 uses only the separately registered sign clarification."""
    make = lambda data: torch.tensor(data, dtype=torch.float32)
    p = {'spatial_means': make([[0., 0., 0.], [.2, .1, 3.]]),
         'temporal_means': make([[0.], [0.]]),
         'spatial_scales': make([[math.log(.1)]*3]*2), 'temporal_scales': make([[0.], [0.]]),
         'left': make([[1., 0., 0., 0.]]*2), 'right': make([[1., 0., 0., 0.]]*2),
         'raw_opacities': make([[0.], [0.]]), 'sh0': make([[[.1, .2, .3]]]*2),
         'shrest': torch.full((2, 15, 3), .03, dtype=torch.float32),
         'w2c': torch.eye(4, dtype=torch.float32), 'camera_position': make([0., 0., 0.]),
         'background': make([0., 0., 0.])}
    settings = dict(width=64, height=48, focal_x=32., focal_y=32., center_x=32., center_y=24.,
                    near_plane=.2, far_plane=100., timestamp=0.)
    if active_rejection:
        p['spatial_means'] = make([[.2, .1, 3.], [0., 0., 0.]])
        p['temporal_means'] = make([[2.], [0.]])
        p['spatial_scales'][1] = 0.
        p['temporal_scales'][1] = math.log(2.)
        p['left'][1] = make([math.sqrt(.5), -math.sqrt(.5), 0., 0.])
        settings['timestamp'] = 2.
    return p, settings


def counts(result):
    stats = [row['guard_statistics'] for row in result['calls']]
    probe_attempts = sum(item['native_forward_attempts'] for item in stats)
    probe_returns = sum(item['native_forward_returns'] for item in stats)
    return {'main_forward_attempts': result['main_forward_attempts'],
            'main_forward_returns': result['main_forward_returns'],
            'guard_forward_attempts': probe_attempts, 'guard_forward_returns': probe_returns,
            'total_forward_attempts': result['main_forward_attempts']+probe_attempts,
            'total_forward_returns': result['main_forward_returns']+probe_returns,
            'backward_attempts': result['backward_attempts'], 'backward_returns': result['backward_returns'],
            'adam_step_attempts': result['adam_step_attempts'], 'adam_step_returns': result['adam_step_returns']}


def gpu_run(torch, guard, result, out):
    # These are the original ABI/autograd wrapper and original FusedAdam class,
    # loaded by path. No old checker, Renderer, Trainer or algorithm is imported.
    wrapper = load_file('_sh_guard_native_wrapper', WRAPPER)
    adam = load_file('_sh_guard_native_adam', ADAM)
    native = wrapper._C
    require(same_path(native.__file__, NATIVE) and sha(native.__file__) == PINNED[NATIVE], 'Loaded native differs')
    require(adam._C is native, 'Adam loaded a different native module')
    torch.cuda.set_device(0)
    torch.cuda.init()
    result['gpu_used'] = True
    result['runtime'].update(native_path=str(Path(native.__file__).resolve()), native_sha256=sha(native.__file__),
                             gpu_name=torch.cuda.get_device_name(0), torch_cuda=torch.version.cuda)
    result['rng_before'] = rng_state(torch, True)
    snapshot = torch.load(CAPTURE, map_location='cpu', weights_only=False)
    require(snapshot['schema'] == 'sh_direction_failure.capture.v1' and snapshot['mode'] == 'raw'
            and snapshot['iteration'] == 1114 and snapshot['rgb_slot'] == 2 and snapshot['frame_idx'] == 208
            and snapshot['active_bases'] == 4, 'Captured call identity differs')
    original = {key: snapshot['operator_tensors'][key] for key in (*KEYS, 'w2c', 'camera_position', 'background')}
    require(original['spatial_means'].shape == (54325, 3)
            and all(value.device.type == 'cpu' and value.dtype == torch.float32 for value in original.values()),
            'Captured tensor count/dtype/device differs')
    bad = (~torch.isfinite(snapshot['operator_tensors']['norm'].reshape(-1))
           | (snapshot['operator_tensors']['norm'].reshape(-1) <= 0)).nonzero().flatten()
    require(bad.tolist() == [7383] and torch.equal(original['spatial_means'][7383], original['camera_position']),
            'Captured exact-zero row differs')
    original_hashes = input_hashes(original)
    captured_settings = dict(snapshot['camera'], timestamp=snapshot['timestamp'])
    artifact(torch, result, out/'fixed_inputs.pt', {'capture_sha256': PINNED[CAPTURE], 'B1': original,
             'B1_settings': captured_settings, 'B2': synthetic(torch), 'B3': synthetic(torch, True),
             'contract': CONTRACT, 'B3_sign_clarification_sha256': PINNED[SIGN]})
    del snapshot

    def render(mode, label, initial, settings_data, bad_index, zero_cotangent=False, update=False):
        p = {key: value.detach().clone().to('cuda').contiguous().requires_grad_(key in KEYS)
             for key, value in initial.items()}
        n = p['spatial_means'].shape[0]
        stats = guard.new_guard_statistics()
        row = {'label': label, 'mode': mode, 'n': n, 'guard_statistics': stats, 'completed': False}
        result['calls'].append(row)
        payload = {'inputs': {key: value.detach().cpu().clone() for key, value in p.items()}, 'settings': settings_data}
        density = torch.zeros((2, n), dtype=torch.float32, device='cuda')
        hashes = input_hashes(p)
        payload['density_before'] = density.detach().cpu().clone()
        optimizer = None
        try:
            require(counts(result)['total_forward_attempts'] < CONTRACT['total_forward'], 'Forward budget exhausted')
            # This is only arithmetic validation of the registered bad row; it
            # supplies no visibility proof and does not replace the real probe.
            with torch.no_grad():
                position = p['spatial_means'] if mode != 'conditional' else guard._conditional_position(
                    p['spatial_means'], p['temporal_means'], p['spatial_scales'], p['temporal_scales'],
                    p['left'], p['right'], p['spatial_means'].new_tensor(settings_data['timestamp']))
                vector = position-p['camera_position']
                norm = torch.linalg.vector_norm(vector, dim=-1)
                invalid = ~torch.isfinite(norm) | (norm <= 0)
                row['registered_bad_indices'] = invalid.nonzero().flatten().cpu().tolist()
                check(result, label+'/registered_exact_zero_row', row['registered_bad_indices'] == [bad_index]
                      and bool((vector[bad_index] == 0).all()) and bool(torch.isfinite(vector).all()))
            settings = wrapper.RasterizerSettings(p['w2c'], p['camera_position'], p['background'], 4, **settings_data)
            dc, rest, bases = guard.prepare_rgb_sh_guarded(*(p[key] for key in PREP), p['camera_position'],
                        settings_data['timestamp'], 4, mode, policy='native_culled_exact_zero',
                        opacities=p['raw_opacities'], rasterizer_settings=settings, statistics=stats)
            expected_probes = int(mode != 'native')
            check(result, label+'/actual_probe_counts', stats['native_forward_attempts'] == expected_probes
                  and stats['native_forward_returns'] == expected_probes and stats['native_probe_validations'] == expected_probes
                  and stats['accepted_events'] == expected_probes and stats['excluded_row_events'] == expected_probes
                  and stats['max_excluded_rows'] == expected_probes)
            check(result, label+'/probe_did_not_write_density', bool((density == 0).all()))
            payload['prepared_dc'], payload['prepared_rest'] = dc.detach().cpu().clone(), rest.detach().cpu().clone()
            settings = settings._replace(active_sh_bases=bases)
            require(counts(result)['total_forward_attempts'] < CONTRACT['total_forward']
                    and result['main_forward_attempts'] < CONTRACT['main_forward'], 'Main forward budget exhausted')
            result['main_forward_attempts'] += 1
            image = wrapper.diff_rasterize(*(p[key] for key in KEYS[:7]), dc, rest, density, settings)
            result['main_forward_returns'] += 1
            torch.cuda.synchronize()
            payload['image'] = image.detach().cpu().clone()
            cotangent = (torch.zeros_like(image) if zero_cotangent else
                         torch.tensor(CONTRACT['B1_cotangent_channels'], dtype=torch.float32, device='cuda')[:, None, None].expand_as(image))
            payload['cotangent'] = cotangent.detach().cpu().clone()
            loss = (image*cotangent).sum()
            require(result['backward_attempts'] < CONTRACT['backward'], 'Backward budget exhausted')
            result['backward_attempts'] += 1
            loss.backward()
            result['backward_returns'] += 1
            torch.cuda.synchronize()
            grads = {key: None if p[key].grad is None else p[key].grad.detach().cpu().clone() for key in KEYS}
            payload['gradients'] = grads
            payload['density_after'] = density.detach().cpu().clone()
            row['gradient_is_none'] = {name: grads[key] is None for key, name in zip(KEYS, GROUPS)}
            check(result, label+'/nine_gradients_present', all(value is not None for value in grads.values()))
            check(result, label+'/all_finite', bool(torch.isfinite(payload['image']).all() and torch.isfinite(density).all())
                  and all(bool(torch.isfinite(value).all()) for value in grads.values()))
            check(result, label+'/bad_row_gradients_exact_zero', all(bool((value[bad_index] == 0).all()) for value in grads.values()))
            check(result, label+'/bad_row_density_exact_zero', bool((density[:, bad_index] == 0).all()))
            check(result, label+'/inputs_unchanged_before_update', input_hashes(p) == hashes)
            row['inputs_sha256_before'] = hashes
            row['inputs_sha256_after_render'] = input_hashes(p)
            row['inputs_unchanged'] = True
            if zero_cotangent:
                check(result, label+'/all_zero_tensor_gradients', all(bool((value == 0).all()) for value in grads.values()))
            if update:
                optimizer = adam.FusedAdam([
                    {'params': [p['sh0']], 'name': 'sh_coefficients_0', 'lr': .0025},
                    {'params': [p['shrest']], 'name': 'sh_coefficients_rest', 'lr': .000125}], lr=0., eps=1e-15)
                for group in optimizer.param_groups:
                    require(group['betas'] == (.9, .999) and group['eps'] == 1e-15, 'Original Adam defaults differ')
                    parameter = group['params'][0]
                    optimizer.state[parameter] = {'step': 7, 'exp_avg': torch.full_like(parameter, .03),
                                                  'exp_avg_sq': torch.full_like(parameter, .04)}
                payload['adam_before'] = {key: {'parameter': p[key].detach().cpu().clone(), 'step': 7,
                     'm': optimizer.state[p[key]]['exp_avg'].cpu().clone(),
                     'v': optimizer.state[p[key]]['exp_avg_sq'].cpu().clone()} for key in ('sh0', 'shrest')}
                require(result['adam_step_attempts'] < CONTRACT['adam_steps'], 'Adam step budget exhausted')
                result['adam_step_attempts'] += 1
                optimizer.step()
                result['adam_step_returns'] += 1
                torch.cuda.synchronize()
                payload['adam_after'] = {}
                for key in ('sh0', 'shrest'):
                    state = optimizer.state[p[key]]
                    check(result, label+'/'+key+'/step8', type(state['step']) is int and state['step'] == 8)
                    actual = {'parameter': p[key].detach().cpu().clone(), 'step': state['step'],
                              'm': state['exp_avg'].cpu().clone(), 'v': state['exp_avg_sq'].cpu().clone()}
                    payload['adam_after'][key] = actual
                    compare(torch, result, label+'/'+key+'/m_decay', actual['m'], payload['adam_before'][key]['m']*.9, exact=True)
                    compare(torch, result, label+'/'+key+'/v_decay', actual['v'], payload['adam_before'][key]['v']*.999, exact=True)
                    check(result, label+'/'+key+'/history_not_erased', bool((actual['m'][bad_index] != 0).all())
                          and bool((actual['v'][bad_index] != 0).all()))
                    check(result, label+'/'+key+'/parameter_updated', not torch.equal(actual['parameter'], payload['adam_before'][key]['parameter']))
                check(result, label+'/geometry_camera_unchanged', all(tensor_digest(p[key]) == hashes[key]
                      for key in p if key not in ('sh0', 'shrest')))
            row['completed'] = True
            return payload
        finally:
            payload['density_final'] = density.detach().cpu().clone()
            row['actual_counts_so_far'] = counts(result)
            artifact(torch, result, out/(label+'.pt'), payload)

    def compare_calls(actual, reference, prefix):
        compare(torch, result, prefix+'/image', actual['image'], reference['image'], forward=True)
        for key, name in zip(KEYS, GROUPS):
            check(result, prefix+'/'+name+'/none', (actual['gradients'][key] is None) == (reference['gradients'][key] is None))
            compare(torch, result, prefix+'/'+name+'/gradient', actual['gradients'][key], reference['gradients'][key])
        compare(torch, result, prefix+'/density_counts', actual['density_after'][0], reference['density_after'][0], exact=True)
        compare(torch, result, prefix+'/density_gradient_statistic', actual['density_after'][1], reference['density_after'][1])

    B1 = {}
    for mode, repeat in CONTRACT['B1_modes_repeats']:
        label = f'B1_{mode}_repeat{repeat}'
        B1[(mode, repeat)] = render(mode, label, original, captured_settings, 7383)
        current = B1[(mode, repeat)]
        if mode == 'native':
            for key in ('shrest', 'spatial_means'):
                check(result, label+'/'+key+'/nonzero_reference_support', bool((current['gradients'][key] != 0).any()))
        if repeat:
            compare_calls(current, B1[(mode, 0)], f'B1_repeat/{mode}')
        if mode == 'raw_bridge':
            compare_calls(current, B1[('native', 0)], f'B1_raw_vs_native/repeat{repeat}')
    check(result, 'B1_source_tensors_unchanged', input_hashes(original) == original_hashes)
    del B1
    initial, settings_data = synthetic(torch)
    B2 = {}
    for mode in MODES:
        B2[mode] = render(mode, 'B2_'+mode, initial, settings_data, 0, zero_cotangent=True, update=True)
        if mode != 'native':
            for key in ('sh0', 'shrest'):
                for field in ('parameter', 'm', 'v'):
                    compare(torch, result, 'B2_'+mode+'/'+key+'/'+field+'_bitwise_native',
                            B2[mode]['adam_after'][key][field], B2['native']['adam_after'][key][field], exact=True)
                    check(result, 'B2_'+mode+'/'+key+'/'+field+'_actual_byte_equality',
                          tensor_digest(B2[mode]['adam_after'][key][field]) == tensor_digest(B2['native']['adam_after'][key][field]))
                check(result, 'B2_'+mode+'/'+key+'/step_equals_native',
                      B2[mode]['adam_after'][key]['step'] == B2['native']['adam_after'][key]['step'])
    del B2

    initial, settings_data = synthetic(torch, True)
    p = {key: value.detach().clone().to('cuda').contiguous().requires_grad_(key in KEYS) for key, value in initial.items()}
    hashes = input_hashes(p)
    stats = guard.new_guard_statistics()
    row = {'label': 'B3_active_zero_rejection', 'mode': 'raw_bridge', 'n': 2,
           'guard_statistics': stats, 'completed': False}
    result['calls'].append(row)
    settings = wrapper.RasterizerSettings(p['w2c'], p['camera_position'], p['background'], 4, **settings_data)
    payload = {'inputs': initial, 'settings': settings_data, 'proof_source': 'Original production guard expected-exception frame; no substitute probe'}
    try:
        require(counts(result)['total_forward_attempts'] == 15, 'B3 must start after exactly 15 forwards')
        try:
            guard.prepare_rgb_sh_guarded(*(p[key] for key in PREP), p['camera_position'], settings_data['timestamp'],
                 4, 'raw_bridge', policy='native_culled_exact_zero', opacities=p['raw_opacities'],
                 rasterizer_settings=settings, statistics=stats)
        except ValueError as error:
            require(str(error) == 'Exact-zero SH direction remains active in native preprocessing', 'Wrong B3 rejection')
            frames, trace = [], error.__traceback__
            while trace is not None:
                if same_path(trace.tb_frame.f_code.co_filename, STAGE/'SHVisibilityGuard.py') and trace.tb_frame.f_code.co_name == 'prepare_rgb_sh_guarded':
                    frames.append(trace.tb_frame)
                trace = trace.tb_next
            require(len(frames) == 1 and 'proof' in frames[0].f_locals, 'Expected original guard proof missing')
            proof = frames[0].f_locals['proof']
            payload['n_touched_tiles'] = proof['n_touched_tiles'].clone()
            payload['n_instances'] = int(proof['n_instances'])
            row['rejection'] = str(error)
            del frames, trace, proof
        else:
            raise AssertionError('B3 active-zero was incorrectly accepted')
        check(result, 'B3_target_native_active', payload['n_touched_tiles'].shape == (2,)
              and int(payload['n_touched_tiles'][1]) > 0 and int(payload['n_touched_tiles'][0]) > 0)
        check(result, 'B3_actual_probe_only', stats['native_forward_attempts'] == 1 and stats['native_forward_returns'] == 1
              and stats['native_probe_validations'] == 1 and stats['active_zero_rejections'] == 1 and stats['accepted_events'] == 0)
        check(result, 'B3_inputs_unchanged', input_hashes(p) == hashes)
        check(result, 'B3_no_backward_gradients', all(p[key].grad is None for key in KEYS))
        row.update(completed=True, inputs_unchanged=True, inputs_sha256_before=hashes, inputs_sha256_after_render=input_hashes(p))
    finally:
        artifact(torch, result, out/'B3_active_zero_rejection.pt', payload)
    result['rng_after'] = rng_state(torch, True)
    result['rng_unchanged'] = result['rng_before'] == result['rng_after']
    result['inputs_unchanged'] = all(row.get('inputs_unchanged') is True for row in result['calls'])
    check(result, 'GPU_rng_unchanged', result['rng_unchanged'])
    check(result, 'all_render_inputs_unchanged_except_registered_Adam_updates', result['inputs_unchanged'])
    expected_counts = {'main_forward_attempts': 9, 'main_forward_returns': 9,
                       'guard_forward_attempts': 7, 'guard_forward_returns': 7,
                       'total_forward_attempts': 16, 'total_forward_returns': 16,
                       'backward_attempts': 9, 'backward_returns': 9,
                       'adam_step_attempts': 3, 'adam_step_returns': 3}
    check(result, 'exact_registered_call_counts', counts(result) == expected_counts)


def execute(args):
    require(args.metadata is not None and args.metadata_sha256 is not None, 'Bound metadata required')
    require(sha(args.metadata) == args.metadata_sha256, 'Metadata SHA mismatch')
    metadata = read(args.metadata)
    require(metadata['schema'] == 'sh_zero_direction_guard.engineering_metadata.v1'
            and metadata['stage'] == args.action and metadata['contract'] == CONTRACT, 'Metadata stage/contract differs')
    require(same_path(metadata['python'], PYTHON) and same_path(metadata['cwd'], ROOT)
            and same_path(metadata['output_directory'], args.out), 'Metadata runtime/output identity differs')
    require(args.gpu == (0 if args.action == 'gpu' else None), 'CPU must omit --gpu; GPU must select 0')
    sources = source_bindings()
    require(sources == metadata['source_sha256'], 'Frozen source/input hashes differ')
    committed(args.metadata)
    for name in sources:
        path = Path(name)
        if path.is_relative_to(ROOT):
            committed(path)
    if args.action == 'gpu':
        prior = metadata['cpu_prerequisite']
        require(prior is not None and verify_cpu_receipt(prior['result'], prior['process']) == prior,
                'Actual A prerequisite changed')
        committed(prior['result'])
        committed(prior['process'])
    else:
        require(metadata['cpu_prerequisite'] is None, 'CPU metadata unexpectedly has a predecessor')
    args.out.mkdir()
    result = {'schema': 'sh_zero_direction_guard.engineering_result.v1', 'stage': args.action,
              'pid': os.getpid(), 'started_utc': utc(), 'python': str(Path(sys.executable).resolve()),
              'cwd': str(ROOT), 'argv': sys.argv, 'metadata_path': str(args.metadata.resolve()),
              'metadata_sha256': args.metadata_sha256, 'source_sha256_before': sources,
              'complete': False, 'all_passed': False, 'gpu_used': False, 'cuda_initialized': False,
              'native_backend_imported': False, 'quality_evaluated': False, 'GT_read': False,
              'optimizer_or_trainer_restored': False, 'staging_installed': False,
              'checks': [], 'calls': [], 'artifacts': [], 'contract': CONTRACT,
              'rng_unchanged': False, 'inputs_unchanged': False,
              'main_forward_attempts': 0, 'main_forward_returns': 0,
              'backward_attempts': 0, 'backward_returns': 0, 'adam_step_attempts': 0, 'adam_step_returns': 0}
    dll = os.add_dll_directory(str(PYTHON.parent/'Library/bin')) if os.name == 'nt' else None
    torch = None
    try:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
        result['runtime'] = {'torch': torch.__version__, 'torch_imported': True}
        guard = load_guard()
        require('Framework' not in sys.modules and 'FasterGS4DCudaBackend._C' not in sys.modules,
                'Private Torch modules unexpectedly loaded host/backend')
        if args.action == 'cpu':
            cpu_run(torch, guard, result, args.out)
        else:
            gpu_run(torch, guard, result, args.out)
        result['complete'] = True
    except BaseException as error:
        result['error'] = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
    finally:
        try:
            result['source_sha256_after'] = source_bindings()
            check(result, 'source_input_bytes_unchanged', result['source_sha256_before'] == result['source_sha256_after'])
            check(result, 'metadata_bytes_unchanged', sha(args.metadata) == args.metadata_sha256)
        except BaseException:
            result['finalization_error'] = traceback.format_exc()
        result['actual_counts'] = counts(result)
        result['cuda_initialized'] = bool(torch is not None and torch.cuda.is_initialized())
        result['native_backend_imported'] = 'FasterGS4DCudaBackend._C' in sys.modules
        result['all_passed'] = result['complete'] and 'error' not in result and 'finalization_error' not in result
        result['failed_checks'] = [row['name'] for row in result['checks'] if row['passed'] is not True]
        result['all_passed'] = result['all_passed'] and not result['failed_checks']
        result['finished_utc'] = utc()
        write(args.out/'result.json', result)
        if dll is not None:
            dll.close()
    print(json.dumps({'result': str(args.out/'result.json'), 'sha256': sha(args.out/'result.json'),
                      'complete': result['complete'], 'all_passed': result['all_passed'],
                      'actual_counts': result['actual_counts']}))
    return 0 if result['all_passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'cpu', 'gpu'))
    parser.add_argument('--stage', choices=('cpu', 'gpu'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run-out', type=Path)
    parser.add_argument('--cpu-result', type=Path)
    parser.add_argument('--cpu-process', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--metadata-sha256')
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    require(same_path(sys.executable, PYTHON), 'Use the registered Python')
    require(Path.cwd().resolve() == ROOT, 'Run from the frozen checkout root')
    args.out = args.out.resolve()
    require(args.out.parent == ROOT/'reports' and not args.out.exists(), 'Fresh direct reports output directory required')
    if args.action == 'prepare':
        require(args.stage is not None and args.metadata is None and args.metadata_sha256 is None and args.gpu is None,
                'prepare requires --stage and cannot execute a run')
        prepare(args)
        return 0
    require(args.stage is None and args.run_out is None and args.cpu_result is None and args.cpu_process is None,
            'Execution cannot change preparation inputs')
    return execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
