"""Synthetic CPU routing/gradient checks only; never imports the native backend."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]
FROZEN = ROOT / 'src/Methods/FasterGS4D'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    paths = [Path(__file__), STAGE/'SHVisibilityGuard.py', STAGE/'Renderer.py',
             FROZEN/'ConditionalSH.py', FROZEN/'SHRendering.py']
    before = {str(path): sha(path) for path in paths}
    for path in paths:
        ast.parse(path.read_text(encoding='utf-8-sig'))
    package = types.ModuleType('_sh_guard_cpu')
    package.__path__ = [str(STAGE), str(FROZEN)]
    sys.modules[package.__name__] = package
    guard = importlib.import_module('_sh_guard_cpu.SHVisibilityGuard')
    import torch
    torch.set_num_threads(2)
    checked = []

    def require(ok, message):
        if not bool(ok):
            raise AssertionError(message)

    def inputs(means, dtype=torch.float64):
        n = len(means)
        def leaf(value):
            return torch.tensor(value, dtype=dtype, requires_grad=True)
        return (leaf(means), leaf([[0.]]*n), leaf([[-1., -1., -1.]]*n), leaf([[0.]]*n),
                leaf([[1., 0., 0., 0.]]*n), leaf([[1., 0., 0., 0.]]*n),
                leaf([[[.1, .2, .3]]]*n),
                (torch.arange(n*15*3, dtype=dtype).reshape(n, 15, 3)*.001).requires_grad_())

    def clones(values):
        return tuple(value.detach().clone().requires_grad_() for value in values)

    def camera(values):
        return torch.zeros(3, dtype=values[0].dtype)

    def settings(cam, bases=4):
        return types.SimpleNamespace(cam_position=cam, timestamp=0., active_sh_bases=bases)

    def prepare(values, mode='raw_bridge', bases=4, policy='native_culled_exact_zero', tiles=None, stats=None):
        cam = camera(values)
        def probe(parameters, raster, bad, statistics):
            require(parameters['spatial_means'] is values[0] and parameters['shrest'] is values[7], 'Probe lost full input identity')
            require(parameters['spatial_means'].shape[0] == len(tiles), 'Probe did not receive full N')
            return {'n_touched_tiles': torch.tensor(tiles, dtype=torch.int64), 'n_instances': sum(tiles)}
        return guard.prepare_rgb_sh_guarded(*values, cam, 0., bases, mode, policy=policy,
                                           opacities=torch.zeros((values[0].shape[0], 1), dtype=values[0].dtype),
                                           rasterizer_settings=settings(cam, bases), statistics=stats,
                                           _probe=probe if tiles is not None else None)

    def rejects(operation, message=None):
        try:
            operation()
        except ValueError as error:
            if message is not None:
                require(str(error) == message, 'Wrong rejection: '+str(error))
            return
        raise AssertionError('Expected rejection did not happen')

    def gradients(value, values):
        return torch.autograd.grad(value, values, allow_unused=True)

    def equal_gradients(a, b):
        for first, second in zip(a, b):
            require((first is None) == (second is None), 'None gradient pattern differs')
            if first is not None:
                require(torch.equal(first, second), 'Gradient differs')

    value = inputs([[0., 0., 0.], [.5, .4, 2.]])
    for mode, bases in (('native', 4), ('raw_bridge', 1), ('conditional', 1)):
        result = prepare(value, mode, bases)
        require(result[0] is value[6] and result[1] is value[7] and result[2] == bases, 'Identity route changed')
        checked.append(f'identity_{mode}_{bases}')
    rejects(lambda: prepare(value, policy='strict'), guard.NORM_ERROR)
    rejects(lambda: prepare(value, policy='unknown'))
    checked.extend(['strict_keeps_failure', 'unknown_policy_rejected'])
    for mode in ('raw_bridge', 'conditional'):
        normal = inputs([[.3, .2, 2.], [.5, .4, 2.]])
        reference = clones(normal)
        actual = prepare(normal, mode)[0]
        expected = guard.prepare_rgb_sh(*reference, camera(reference), 0., 4, mode)[0]
        require(torch.equal(actual, expected), 'Normal output changed')
        equal_gradients(gradients(actual.sum(), normal), gradients(expected.sum(), reference))
        checked.append('normal_value_gradient_'+mode)
        mixed = inputs([[0., 0., 0.], [.5, .4, 2.]])
        reference = clones(mixed)
        stats = guard.new_guard_statistics()
        actual = prepare(mixed, mode, tiles=[0, 2], stats=stats)[0]
        expected = guard.prepare_rgb_sh(*(item[1:] for item in reference), camera(reference), 0., 4, mode)[0]
        require(torch.equal(actual[1:], expected) and torch.equal(actual[0], mixed[6][0]), 'Scatter values differ')
        # The bad native row receives no image cotangent, represented here by
        # using only the good row. This is routing, not a native visibility test.
        grads = gradients(actual[1:].sum(), mixed)
        equal_gradients(grads, gradients(expected.sum(), reference))
        require(grads[7] is not None and bool((grads[7][0] == 0).all()), 'Bad rest gradient is not zero Tensor')
        require(stats['accepted_events'] == 1 and stats['excluded_row_events'] == 1
                and stats['native_forward_attempts'] == 0, 'Mock was counted as actual native work')
        if mode == 'raw_bridge':
            require(all(grads[index] is None for index in (1, 2, 3, 4, 5)), 'Raw got unused conditional gradient connections')
        checked.append('mixed_scatter_gradient_'+mode)
    rejects(lambda: prepare(value, tiles=[1, 1]))
    checked.append('native_active_zero_rejected')
    for mean in (1e-30, 1e20):
        values = inputs([[mean, 0., 0.], [.5, .4, 2.]], torch.float32)
        stats = guard.new_guard_statistics()
        rejects(lambda: prepare(values, tiles=[0, 1], stats=stats), guard.NORM_ERROR)
        require(stats['probe_requests'] == 0 and stats['rejected_nonzero_events'] == 1, 'Nonexact invalid reached probe')
        checked.append('underflow_rejected' if mean < 1 else 'overflow_rejected')
    values = inputs([[0., 0., 0.], [1e20, 0., 0.]], torch.float32)
    rejects(lambda: prepare(values, tiles=[0, 0]), guard.NORM_ERROR)
    checked.append('mixed_zero_and_overflow_rejected')
    all_bad = inputs([[0., 0., 0.], [0., 0., 0.]])
    result = prepare(all_bad, tiles=[0, 0])[0]
    all_grads = gradients(result.sum(), all_bad)
    require(all_grads[7] is not None and bool((all_grads[7] == 0).all()), 'All-invalid mock rest gradient lost')
    require(all(item is None for item in all_grads[:6]), 'All-invalid routing added geometry dependencies')
    rejects(lambda: prepare(all_bad), 'All-invalid native scene is outside the zero-direction guard scope')
    checked.extend(['all_invalid_mock_zero_rest', 'all_invalid_actual_probe_fail_closed'])
    other = inputs([[0., 0., 0.], [.5, .4, 2.]])
    with torch.no_grad():
        other[2][0, 0] = 1000.
    rejects(lambda: prepare(other, 'conditional', tiles=[0, 1]), 'Scale variance is nonfinite')
    checked.append('other_prototype_error_not_caught')
    require(not torch.cuda.is_initialized() and 'FasterGS4DCudaBackend._C' not in sys.modules
            and 'Framework' not in sys.modules, 'CPU check loaded backend/Framework or initialized CUDA')
    require(before == {str(path): sha(path) for path in paths}, 'Sources changed during CPU checks')
    result = {'schema': 'sh_zero_direction_guard.cpu_check.v1', 'complete': True,
              'checks': checked, 'count': len(checked), 'source_sha256': before,
              'torch_imported': True, 'cuda_initialized': False, 'native_backend_imported': False,
              'scope': 'synthetic CPU routing/gradient checks with fake tile proof; no native visibility, Adam, or image equivalence validation'}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'out': str(args.out.resolve()), 'sha256': sha(args.out), 'checks': len(checked), 'complete': True}))


if __name__ == '__main__':
    main()
