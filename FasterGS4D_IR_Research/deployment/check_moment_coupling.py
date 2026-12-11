"""Isolated numerical gate. Default: CPU synthetic tests, no CUDA/JIT/data.

Root alone invokes --gpu --out reports/moment_coupling_numerical_checks.json
after this numerical contract is frozen. Native joint control must be BITWISE identical.
This synthetic gate is independent of the later real-scene probe/metadata.
All non-bitwise numeric bounds below are fixed before any GPU test, and account
for float32 subtraction/FMA rounding, fast math and final parameter quantization.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from types import SimpleNamespace

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '2'

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# Do not add FasterGS4D to sys.path: even append would let its regular backend
# package shadow the installed namespace package and import Framework.
_coupling_spec = importlib.util.spec_from_file_location(
    '_moment_coupling_synthetic', ROOT / 'src/Methods/FasterGS4D/MomentCoupling.py')
coupling = importlib.util.module_from_spec(_coupling_spec)
sys.modules[_coupling_spec.name] = coupling  # dataclasses resolves its own module
_coupling_spec.loader.exec_module(coupling)

NATIVE_PY = ROOT / 'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/torch_bindings/adam.py'
NATIVE_CU = NATIVE_PY.parents[1] / 'adam/src/adam.cu'
NATIVE_CONFIG = NATIVE_PY.parents[1] / 'adam/include/adam_config.h'
NATIVE_SETUP = NATIVE_PY.parents[2] / 'setup.py'
NATIVE_PYD = Path(sys.prefix) / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_EXPECTED_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
EPS32, TINY32 = float(np.finfo(np.float32).eps), float(np.finfo(np.float32).tiny)
NUMERIC_CONTRACT = {
    'joint_control_vs_native': 'Bitwise p,m,v and exact integer step; no tolerance',
    'q_sumsq_expression': 'fmaf(gRGB, gRGB, gIR_weighted*gIR_weighted); IR product rounded before FMA; fast-math FTZ',
    'float64_reference': 'Exact float32 inputs promoted to float64; beta/step_size/bias2/epsilon use native host casts',
    'moment_abs_bound': '8*eps32*(abs(old_moment)+abs(increment))+2*tiny32',
    'parameter_abs_bound_using_actual_m_v': '16*eps32*(abs(old_parameter)+abs(reference_displacement))+2*tiny32',
    'noncancel_v_inequality_slack': '16*eps32*(abs(old_v)+max(q_joint,q_sum))+4*tiny32',
    'noncancel_displacement_slack': '32*eps32*(abs(old_parameter)+abs(joint_delta)+abs(noncancel_delta))+4*tiny32',
    'epsilon32': EPS32, 'minimum_normal32': TINY32,
    'meaning': 'Bounds test numerical consistency, not RGB quality/safety; real-arithmetic max property is not a bitwise floating-point inequality.'}


def make_optimizer(device, optimizer_class=torch.optim.Adam, *, empty=False):
    widths = (3, 1, 1, 3, 1, 4, 4)
    groups = []
    for index, (name, width) in enumerate(zip(coupling.SHARED_GROUPS, widths)):
        shape = (0 if empty and name == 'temporal_scales' else 7, width)
        value = torch.linspace(-.3, .4, max(1, math.prod(shape)), dtype=torch.float32)[:math.prod(shape)].reshape(shape).to(device)
        groups.append({'name': name, 'params': [torch.nn.Parameter(value)], 'lr': .001 * (index + 1)})
    for name in ('sh_coefficients_0', 'sh_coefficients_rest', 'thermal_dc'):
        groups.append({'name': name, 'params': [torch.nn.Parameter(torch.full((7, 3), .125, device=device))], 'lr': .0025})
    return optimizer_class(groups, lr=.001, eps=1e-15)


def backward_sequence(optimizer, *, capture, sequence=('rgb', 'ir', 'rgb', 'rgb', 'rgb'), none_group=None):
    records = []
    cache = coupling.TaskGradientCache(optimizer) if capture else None
    context = cache if cache else __import__('contextlib').nullcontext()
    with context:
        for ordinal, phase in enumerate(sequence):
            task_context = cache.phase(phase) if cache else __import__('contextlib').nullcontext()
            with task_context:
                terms = []
                for group in optimizer.param_groups:
                    name, p = group['name'], group['params'][0]
                    if name == none_group or (phase == 'rgb' and name == 'thermal_dc') or (phase == 'ir' and name.startswith('sh_')):
                        continue
                    weights = torch.linspace(-1.1, .9, max(1, p.numel()), device=p.device)[:p.numel()].reshape_as(p)
                    # Exactly weighted RGB quarter and weighted first-view IR .1.
                    terms.append((p * (weights + ordinal * .03125)).sum() * (.25 if phase == 'rgb' else .1))
                sum(terms).backward()
            records.append({g['name']: None if g['params'][0].grad is None else g['params'][0].grad.detach().clone()
                            for g in optimizer.param_groups})
        bundle = cache.snapshot() if cache else None
    assert cache is None or not cache._handles
    return bundle, records


def cpu_checks():
    assert not torch.cuda.is_initialized()
    checks = []
    layout = coupling.build_layout()
    assert all(Path(path).is_relative_to(Path(sys.prefix).resolve()) for path in layout['required_files'])
    checks.append('current_prefix_conda_header_and_import_library_layout_complete')
    native_spec = importlib.util.find_spec('FasterGS4DCudaBackend')
    assert native_spec is not None and native_spec.origin is None
    assert {str(Path(path).resolve()) for path in native_spec.submodule_search_locations} == {str(NATIVE_PYD.parent.resolve())}
    checks.append('native_namespace_resolves_only_installed_backend_without_import')
    assert torch.equal(torch.tensor([0.]), torch.tensor([-0.])) and not bitwise_equal(torch.tensor([0.]), torch.tensor([-0.]))
    checks.append('bitwise_comparator_distinguishes_signed_zero')
    for sequence in (('rgb', 'ir', 'rgb', 'rgb', 'rgb'), ('ir', 'rgb', 'ir', 'rgb')):
        a, b = make_optimizer('cpu'), make_optimizer('cpu')
        bundle, captured = backward_sequence(a, capture=True, sequence=sequence)
        _, native = backward_sequence(b, capture=False, sequence=sequence)
        for left, right in zip(captured, native):
            assert all((left[k] is None and right[k] is None) or
                       (left[k] is not None and right[k] is not None and bitwise_equal(left[k], right[k])) for k in left)
        assert all(entry.rgb_calls == sequence.count('rgb') and entry.ir_calls == sequence.count('ir') for entry in bundle.values())
        assert not a.state and all(torch.equal(entry.total, entry.parameter.grad) for entry in bundle.values())
        checks.append('hooks_preserve_each_native_grad_accumulation_' + '_'.join(sequence))
    optimizer = make_optimizer('cpu')
    cache = coupling.TaskGradientCache(optimizer)
    try:
        with cache:
            with cache.phase('rgb'):
                raise RuntimeError('synthetic interruption')
    except RuntimeError:
        pass
    assert not cache._handles and cache._phase is None
    checks.append('hooks_removed_after_exception')
    optimizer.param_groups[0]['params'][0].grad = torch.ones_like(optimizer.param_groups[0]['params'][0])
    cache = coupling.TaskGradientCache(optimizer)
    try:
        with cache:
            pass
    except ValueError:
        assert not cache._handles
        checks.append('preexisting_grad_rejected_to_prevent_uncached_history')
    else:
        raise AssertionError('Preexisting gradient accepted')
    parent = torch.arange(12, dtype=torch.float32)
    coupling.reject_aliases([('a', parent[:6]), ('b', parent[6:])])
    try:
        coupling.reject_aliases([('a', parent[:7]), ('b', parent[6:])])
    except ValueError:
        checks.append('overlapping_offset_alias_rejected_adjacent_slices_allowed')
    else:
        raise AssertionError('Alias accepted')
    # Test the existing recovery integer-step normalization using synthetic CPU objects only.
    gaussians = SimpleNamespace(optimizer=optimizer)
    for group in optimizer.param_groups:
        p = group['params'][0]
        setattr(gaussians, group['name'] if group['name'] == 'thermal_dc' else '_' + group['name'], p)
        optimizer.state[p] = {'step': torch.tensor(11.), 'exp_avg': torch.zeros_like(p), 'exp_avg_sq': torch.ones_like(p)}
    trainer = SimpleNamespace(model=SimpleNamespace(gaussians=gaussians, num_iterations_trained=12))
    path = ROOT / 'src/Methods/FasterGS4D/Recovery.py'
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_restored_trainer')
    scope = {'torch': torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    scope['prepare_restored_trainer']({'trainer': trainer, 'next_iteration': 12})
    assert all(type(s['step']) is int and s['step'] == 11 for s in optimizer.state.values())
    checks.append('existing_recovery_helper_integer_step_synthetic_cpu')
    r, i = np.array([1., 1., 1., 1e-30]), np.array([1., -.5, -1., 1e-30])
    joint, separate = (r + i) ** 2, r * r + i * i
    assert separate[0] < joint[0] and separate[1] > joint[1] and separate[2] > joint[2]
    assert np.all(np.maximum(joint, separate) >= joint)
    checks.append('float64_cross_term_and_max_properties_including_cancellation')
    assert not torch.cuda.is_initialized() and coupling._BACKEND is None
    return {'all_passed': True, 'checks': checks, 'build_layout': layout, 'cuda_initialized': False, 'compiled': False,
            'real_images_or_models_loaded': False}


def state_snapshot(optimizer):
    return {g['name']: {'parameter': g['params'][0].detach().clone(),
        'grad': None if g['params'][0].grad is None else g['params'][0].grad.detach().clone(),
        'state': {key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                  for key, value in optimizer.state.get(g['params'][0], {}).items()}}
        for g in optimizer.param_groups}


@torch.no_grad()
def restore(optimizer, snapshot):
    optimizer.state.clear()
    for group in optimizer.param_groups:
        p, record = group['params'][0], snapshot[group['name']]
        p.copy_(record['parameter'])
        p.grad = None if record['grad'] is None else record['grad'].clone()
        if record['state']:
            optimizer.state[p] = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in record['state'].items()}


def bitwise_equal(left, right):
    assert left.dtype == right.dtype == torch.float32
    return left.shape == right.shape and torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32))


def assert_state_equal(left, right, *, include_private=True):
    for name in left:
        if not include_private and name not in coupling.SHARED_GROUPS:
            continue
        assert bitwise_equal(left[name]['parameter'], right[name]['parameter']), (name, 'parameter')
        lg, rg = left[name]['grad'], right[name]['grad']
        assert (lg is None and rg is None) or (lg is not None and rg is not None and bitwise_equal(lg, rg)), (name, 'grad')
        assert set(left[name]['state']) == set(right[name]['state'])
        for key, value in left[name]['state'].items():
            other = right[name]['state'][key]
            assert bitwise_equal(value, other) if isinstance(value, torch.Tensor) else type(value) is type(other) and value == other, (name, key)


def f64(tensor):
    return tensor.detach().cpu().numpy().astype(np.float64)


def numeric_reference(optimizer, bundle, before, after, mode):
    errors = {}
    for group in optimizer.param_groups:
        name = group['name']
        if name not in bundle or before[name]['grad'] is None or not before[name]['parameter'].numel():
            continue
        old, new, entry = before[name], after[name], bundle[name]
        g, p = f64(old['grad']), f64(old['parameter'])
        r = np.zeros_like(g) if entry.rgb is None else f64(entry.rgb)
        i = np.zeros_like(g) if entry.ir is None else f64(entry.ir)
        q_joint, q_sum = g * g, r * r + i * i
        q = q_joint if mode == 'joint_control' else q_sum if mode == 'sumsq' else np.maximum(q_joint, q_sum)
        old_m = f64(old['state']['exp_avg']) if old['state'] else np.zeros_like(g)
        old_v = f64(old['state']['exp_avg_sq']) if old['state'] else np.zeros_like(g)
        beta1, beta2 = (float(np.float32(x)) for x in group['betas'])
        ref_m, ref_v = beta1 * old_m + (1 - beta1) * g, beta2 * old_v + (1 - beta2) * q
        actual_m, actual_v = f64(new['state']['exp_avg']), f64(new['state']['exp_avg_sq'])
        bound_m = 8 * EPS32 * (np.abs(old_m) + np.abs(g)) + 2 * TINY32
        bound_v = 8 * EPS32 * (np.abs(old_v) + np.abs(q)) + 2 * TINY32
        assert np.all(np.abs(actual_m - ref_m) <= bound_m), (name, mode, 'm_reference')
        assert np.all(np.abs(actual_v - ref_v) <= bound_v), (name, mode, 'v_reference')
        count = new['state']['step']
        step_size = float(np.float32(group['lr'] / (1 - group['betas'][0] ** count)))
        bias2 = float(np.float32(1 / math.sqrt(1 - group['betas'][1] ** count)))
        eps = float(np.float32(group['eps']))
        delta = -step_size * actual_m / (np.sqrt(actual_v) * bias2 + eps)
        bound_p = 16 * EPS32 * (np.abs(p) + np.abs(delta)) + 2 * TINY32
        actual_p = f64(new['parameter'])
        assert np.all(np.isfinite(actual_p)) and np.all(np.isfinite(actual_v)) and np.all(actual_v >= 0)
        assert np.all(np.abs(actual_p - (p + delta)) <= bound_p), (name, mode, 'parameter_reference')
        errors[name] = {'max_m_abs_error': float(np.max(np.abs(actual_m - ref_m))),
            'max_v_abs_error': float(np.max(np.abs(actual_v - ref_v))),
            'max_parameter_abs_error': float(np.max(np.abs(actual_p - (p + delta)))),
            'max_m_bound_ratio': float(np.max(np.abs(actual_m - ref_m) / bound_m)),
            'max_v_bound_ratio': float(np.max(np.abs(actual_v - ref_v) / bound_v)),
            'max_parameter_bound_ratio': float(np.max(np.abs(actual_p - (p + delta)) / bound_p))}
    return errors


def synthetic_boundary_bundle(optimizer, missing=None):
    """Finite fixed stress cases; no sampled images or response-dependent values."""
    rgb_pattern = [0., 1., -1., 1., 1., 1e-30, 1e-20, 1e10, 1e18, .001, 2. ** -126, 2. ** -140]
    ir_pattern = [0., 1., 1., -.5, -1., 1e-30, -1e-20, -1e10 + 1024, -.5e18, -.001 + 1e-9, 2. ** -126, -(2. ** -140)]
    bundle = {}
    for group in optimizer.param_groups:
        p, name = group['params'][0], group['name']
        repeat = lambda pattern: p.new_tensor(pattern).repeat((p.numel() + len(pattern) - 1) // len(pattern))[:p.numel()].reshape_as(p)
        if name in coupling.SHARED_GROUPS:
            r = None if missing == 'rgb' else repeat(rgb_pattern)
            i = None if missing == 'ir' else repeat(ir_pattern)
            total = (torch.zeros_like(p) if r is None else r) + (torch.zeros_like(p) if i is None else i)
            p.grad = total.clone()
            bundle[name] = coupling.TaskGradients(p, r, i, total.clone(), int(r is not None), int(i is not None))
        else:
            p.grad = repeat([-.125, 0., .25])
    return bundle


def check_one_gpu_case(optimizer, bundle, label, *, history=None, old_v=.0625):
    if history is not None:
        for group in optimizer.param_groups:
            p = group['params'][0]
            optimizer.state[p] = {'step': history, 'exp_avg': torch.full_like(p, .03125), 'exp_avg_sq': torch.full_like(p, old_v)}
    original = state_snapshot(optimizer)
    optimizer.step()
    torch.cuda.synchronize()
    native = state_snapshot(optimizer)
    restore(optimizer, original)
    coupling.step(optimizer, bundle, 'joint_control')
    torch.cuda.synchronize()
    control = state_snapshot(optimizer)
    assert_state_equal(native, control)
    case = {'label': label, 'old_step': history, 'old_v': old_v, 'native_bitwise_joint_control': True,
            'joint_control_reference': numeric_reference(optimizer, bundle, original, control, 'joint_control')}
    for mode in ('sumsq', 'noncancel'):
        restore(optimizer, original)
        coupling.step(optimizer, bundle, mode)
        torch.cuda.synchronize()
        candidate = state_snapshot(optimizer)
        properties = {}
        for name in original:
            if name not in coupling.SHARED_GROUPS:
                assert_state_equal({name: native[name]}, {name: candidate[name]})
            elif original[name]['grad'] is None or not original[name]['parameter'].numel():
                assert_state_equal({name: original[name]}, {name: candidate[name]})
            else:
                assert bitwise_equal(native[name]['state']['exp_avg'], candidate[name]['state']['exp_avg'])
                assert native[name]['state']['step'] == candidate[name]['state']['step']
                if mode == 'noncancel':
                    entry = bundle[name]
                    g, p = f64(original[name]['grad']), f64(original[name]['parameter'])
                    r = np.zeros_like(g) if entry.rgb is None else f64(entry.rgb)
                    i = np.zeros_like(g) if entry.ir is None else f64(entry.ir)
                    q = np.maximum(g * g, r * r + i * i)
                    old = f64(original[name]['state']['exp_avg_sq']) if original[name]['state'] else np.zeros_like(g)
                    nv, cv = f64(native[name]['state']['exp_avg_sq']), f64(candidate[name]['state']['exp_avg_sq'])
                    slack_v = 16 * EPS32 * (np.abs(old) + q) + 4 * TINY32
                    nd, cd = f64(native[name]['parameter']) - p, f64(candidate[name]['parameter']) - p
                    slack_p = 32 * EPS32 * (np.abs(p) + np.abs(nd) + np.abs(cd)) + 4 * TINY32
                    assert np.all(cv + slack_v >= nv) and np.all(np.abs(cd) <= np.abs(nd) + slack_p)
                    properties[name] = {'maximum_v_decrease': float(np.maximum(nv - cv, 0).max()),
                        'maximum_v_slack_ratio': float((np.maximum(nv - cv, 0) / slack_v).max()),
                        'maximum_displacement_excess': float(np.maximum(np.abs(cd) - np.abs(nd), 0).max()),
                        'maximum_displacement_slack_ratio': float((np.maximum(np.abs(cd) - np.abs(nd), 0) / slack_p).max())}
        case[mode + '_reference'] = numeric_reference(optimizer, bundle, original, candidate, mode)
        if mode == 'noncancel':
            case['noncancel_property_residuals'] = properties
    restore(optimizer, original)
    assert_state_equal(original, state_snapshot(optimizer))
    for entry in bundle.values():
        assert entry.total is None or torch.equal(entry.total, entry.parameter.grad)
    return case


def compiler_identity():
    build_file = Path(coupling._BACKEND.__file__).parent / 'build.ninja'
    text = build_file.read_text(encoding='utf-8')
    nvcc_declared = next(line.split('=', 1)[1].strip().strip('"') for line in text.splitlines() if line.startswith('nvcc ='))
    # CUDA's Windows ninja rule declares the known extensionless nvcc path.
    # Resolve the adjacent .exe explicitly; shutil.which on this Python build
    # does not resolve this absolute extensionless path containing spaces.
    nvcc_path = Path(nvcc_declared)
    if os.name == 'nt' and not nvcc_path.is_file():
        nvcc_path = Path(nvcc_declared + '.exe')
    nvcc = str(nvcc_path.resolve())
    compilers = {'nvcc': [nvcc, '--version'], 'cl': [shutil.which('cl'), '/Bv']}
    records = {}
    for name, command in compilers.items():
        assert command[0] and Path(command[0]).is_file(), (name, command)
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors='replace', timeout=30, stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        # cl /Bv intentionally has no translation unit: its nonzero exit and
        # complete version/error output are provenance, not a compile verdict.
        records[name] = {'command': command, 'executable_sha256': coupling.file_sha(command[0]),
                         'exit_code': completed.returncode, 'version_output': completed.stdout}
    return {'compilers': records, 'nvcc_declared_in_ninja': nvcc_declared, 'build_ninja': str(build_file.resolve()),
            'build_ninja_sha256': coupling.file_sha(build_file), 'build_ninja_text': text,
            'scope': 'Two actual compiler executables, emitted build flags, isolated binary; not a full dependency-environment attestation'}


def gpu_checks(progress):
    assert torch.cuda.is_available()
    spec = importlib.util.spec_from_file_location('_native_moment_test_adam', NATIVE_PY)
    native_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native_module)
    assert coupling.file_sha(native_module._C.__file__) == NATIVE_EXPECTED_SHA
    cases = progress['cases'] = []
    for history in (None, 1, 4999, 29999):
        optimizer = make_optimizer('cuda', native_module.FusedAdam, empty=True)
        bundle, _ = backward_sequence(optimizer, capture=True, none_group='temporal_means')
        cases.append(check_one_gpu_case(optimizer, bundle, 'hook_accumulation_none_empty', history=history))
    for missing, history, old_v in ((None, None, 0.), (None, 29999, 1e20), ('rgb', 7, 1e-30), ('ir', 7, .0625)):
        optimizer = make_optimizer('cuda', native_module.FusedAdam)
        bundle = synthetic_boundary_bundle(optimizer, missing)
        cases.append(check_one_gpu_case(optimizer, bundle, 'fixed_cancellation_subnormal_large_missing_' + str(missing), history=history, old_v=old_v))
    # Invalid stream/NaN/stale cache must fail before mutation; no empirical threshold tuning.
    optimizer = make_optimizer('cuda', native_module.FusedAdam)
    bundle, _ = backward_sequence(optimizer, capture=True)
    before = state_snapshot(optimizer)
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            coupling.step(optimizer, bundle)
        except ValueError:
            pass
        else:
            raise AssertionError('Non-default stream accepted')
    assert_state_equal(before, state_snapshot(optimizer))
    first = optimizer.param_groups[0]['params'][0]
    bad = dict(bundle)
    e = bad[coupling.SHARED_GROUPS[0]]
    bad[coupling.SHARED_GROUPS[0]] = coupling.TaskGradients(first, torch.full_like(first, float('nan')), e.ir, e.total, e.rgb_calls, e.ir_calls)
    try:
        coupling.step(optimizer, bad, 'sumsq')
    except ValueError:
        pass
    else:
        raise AssertionError('Nonfinite cache accepted')
    assert_state_equal(before, state_snapshot(optimizer))
    rejected = ['nondefault_stream', 'nan_cache']
    for label, replacement in (
            ('stale_parameter', coupling.TaskGradients(torch.nn.Parameter(first.detach().clone()), e.rgb, e.ir, e.total, 4, 1)),
            ('changed_total', coupling.TaskGradients(first, e.rgb, e.ir, e.total + 1., 4, 1)),
            ('read_write_alias', coupling.TaskGradients(first, first.detach(), e.ir, e.total, 4, 1)),
            ('cache_dtype', coupling.TaskGradients(first, e.rgb.double(), e.ir, e.total, 4, 1)),
            ('cache_shape', coupling.TaskGradients(first, e.rgb[:-1], e.ir, e.total, 4, 1)),
            ('cache_noncontiguous', coupling.TaskGradients(first, e.rgb.t().contiguous().t(), e.ir, e.total, 4, 1)),
            ('q_overflow', coupling.TaskGradients(first, torch.full_like(first, 1e30), e.ir, e.total, 4, 1))):
        bad = dict(bundle)
        bad[coupling.SHARED_GROUPS[0]] = replacement
        try:
            coupling.step(optimizer, bad, 'sumsq')
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError(label + ' accepted')
        assert_state_equal(before, state_snapshot(optimizer))
    skipped_optimizer = make_optimizer('cuda', native_module.FusedAdam)
    skipped_bundle, _ = backward_sequence(skipped_optimizer, capture=True, none_group='temporal_means')
    groups = coupling.parameter_groups(skipped_optimizer)
    skipped_p = groups['temporal_means']['params'][0]
    skipped_optimizer.state[skipped_p] = {'step': 11, 'exp_avg': groups['opacities']['params'][0].detach(),
                                         'exp_avg_sq': torch.zeros_like(skipped_p)}
    skip_before = state_snapshot(skipped_optimizer)
    try:
        coupling.step(skipped_optimizer, skipped_bundle, 'sumsq')
    except ValueError:
        rejected.append('active_parameter_alias_with_skipped_state')
    else:
        raise AssertionError('Skipped-state alias accepted')
    assert_state_equal(skip_before, state_snapshot(skipped_optimizer))
    return {'all_passed': True, 'native_bitwise_joint_control': True, 'joint_control_native_bitwise': True,
            'cases': cases, 'none_and_empty_skip_verified': True, 'private_heads_native_bitwise': True,
            'candidate_m_and_step_native_bitwise': True, 'rejected_before_mutation': rejected,
            'backend': coupling.backend_metadata(), 'compiler_identity': compiler_identity()}


def bindings():
    paths = [*coupling.source_paths().values(), str(Path(__file__).resolve()), str(NATIVE_PY), str(NATIVE_PYD),
             str(NATIVE_CU), str(NATIVE_CONFIG), str(NATIVE_SETUP),
             str(ROOT / 'src/Methods/FasterGS4D/Recovery.py')]
    if coupling._BACKEND is not None:
        paths.append(str(Path(coupling._BACKEND.__file__).resolve()))
        paths.append(str(Path(coupling._BACKEND.__file__).parent / 'build.ninja'))
    return {str(Path(path).resolve()): coupling.file_sha(path) for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='Explicit root-only CUDA compile/numerical gate; never used by CPU default')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out:
        assert args.out.resolve().is_relative_to(ROOT / 'reports') and not args.out.exists(), 'Output must be new under reports'
    if args.gpu:
        assert args.out, 'GPU gate requires a new --out; it is independent of real-scene metadata'
    torch.set_num_threads(2)
    initial = bindings()
    result = {'all_passed': False, 'native_bitwise_joint_control': False, 'joint_control_native_bitwise': False,
              'gpu_requested': args.gpu, 'numeric_contract': NUMERIC_CONTRACT, 'bindings': initial}
    try:
        result['cpu'] = cpu_checks()
        if args.gpu:
            result['gpu'] = {'all_passed': False}
            result['gpu'].update(gpu_checks(result['gpu']))
            result['native_bitwise_joint_control'] = result['joint_control_native_bitwise'] = True
        result['all_passed'] = True
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        result['traceback'] = traceback.format_exc()
    finally:
        result['bindings'] = bindings()
        result['original_bound_files_unchanged'] = all(coupling.file_sha(path) == digest for path, digest in initial.items())
        result['all_passed'] = result['all_passed'] and result['original_bound_files_unchanged']
        result['cuda_initialized'] = torch.cuda.is_initialized()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write('\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['all_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
