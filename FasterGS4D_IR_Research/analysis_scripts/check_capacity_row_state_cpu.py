"""Exercise exact staged prune/sort methods and existing Adam row utilities on CPU.

This verifies row identity for parameters, moments, screen statistics and the
new attribution cache. It is not a native split, FusedAdam, or Trainer check.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {'spatial_means': (3,), 'temporal_means': (1,), 'sh_coefficients_0': (1, 3),
          'sh_coefficients_rest': (15, 3), 'opacities': (1,), 'spatial_scales': (3,),
          'temporal_scales': (1,), 'left_isoclinic_rotations': (4,),
          'right_isoclinic_rotations': (4,), 'thermal_dc': (1, 3)}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(path, names, scope, class_name=None):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    body = tree.body if class_name is None else next(node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    nodes = [copy.deepcopy(node) for node in body if isinstance(node, ast.FunctionDef) and node.name in names]
    require(len(nodes) == len(names) and all(not node.decorator_list for node in nodes), 'Unexpected extracted methods')
    namespace = dict(scope)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return {name: namespace[name] for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out, staged = args.out.resolve(), args.staged.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output/overwrite')
    manifest = json.loads((staged / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['syntax_passed'] and not manifest['installed'], 'Expected uninstalled staged methods')
    paths = [Path(__file__), staged / 'manifest.json', staged / 'Model.py', ROOT / 'src/Methods/FasterGS4D/Model.py',
             ROOT / 'src/Optim/adam_utils.py']
    bindings = {str(path): sha(path) for path in paths}
    require(sha(staged / 'Model.py') == manifest['targets'][str(ROOT / 'src/Methods/FasterGS4D/Model.py')]['sha256'], 'Staged model bytes changed')
    import torch
    require(not torch.cuda.is_initialized(), 'CPU check initialized CUDA')
    rng = torch.get_rng_state().clone()
    helpers = extract(ROOT / 'src/Optim/adam_utils.py', ('prune_param_groups', 'sort_param_groups'), {'torch': torch})
    scope = {'torch': torch, **helpers}
    old = extract(ROOT / 'src/Methods/FasterGS4D/Model.py', ('prune', 'sort'), scope, 'Gaussians')
    new = extract(staged / 'Model.py', ('prune', 'sort'), scope, 'Gaussians')

    def fixture(with_cache):
        g = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[], state={}))
        for number, (name, tail) in enumerate(SHAPES.items()):
            count = 8
            for size in tail:
                count *= size
            value = torch.arange(count, dtype=torch.float32, device='cpu').reshape((8,) + tail) + number * 1000
            parameter = torch.nn.Parameter(value)
            setattr(g, name if name == 'thermal_dc' else '_' + name, parameter)
            g.optimizer.param_groups.append({'name': name, 'params': [parameter], 'lr': .001})
            g.optimizer.state[parameter] = {'exp_avg': value * .25 + 1., 'exp_avg_sq': value.square() * .01 + 2., 'step': 13}
        g._densification_info = torch.arange(16, dtype=torch.float32, device='cpu').reshape(2, 8)
        g._capacity_scores = torch.arange(24, dtype=torch.float32, device='cpu').reshape(8, 3) if with_cache else None
        return g

    def snapshot(g):
        result = {}
        for group in g.optimizer.param_groups:
            name, parameter = group['name'], group['params'][0]
            require(parameter is getattr(g, name if name == 'thermal_dc' else '_' + name), 'Optimizer/model alias lost')
            state = g.optimizer.state[parameter]
            require(type(state['step']) is int and state['step'] == 13 and group['lr'] == .001, 'Scalar state changed')
            result[name] = {'parameter': parameter.detach().clone(), 'm': state['exp_avg'].clone(), 'v': state['exp_avg_sq'].clone()}
        require(len(g.optimizer.state) == len(SHAPES), 'Stale Adam parameter keys retained')
        result['density'] = g._densification_info.clone()
        result['capacity'] = g._capacity_scores.clone() if g._capacity_scores is not None else None
        return result

    controls = (fixture(False), fixture(False))
    candidate = fixture(True)
    initial = snapshot(candidate)
    indices = torch.arange(8, device='cpu')
    operations = [('sort', torch.tensor([6, 0, 7, 1, 4, 3, 2, 5], device='cpu')),
                  ('prune', torch.tensor([False, True, False, False, True, True, False, True], device='cpu')),
                  ('sort', torch.tensor([3, 0, 2, 1], device='cpu')),
                  ('prune', torch.tensor([True, True, True, True], device='cpu'))]
    records = []
    with torch.no_grad():
        for kind, argument in operations:
            old[kind](controls[0], argument)
            new[kind](controls[1], argument)
            new[kind](candidate, argument)
            indices = indices[argument if kind == 'sort' else ~argument]
            measured, before, after = snapshot(candidate), snapshot(controls[0]), snapshot(controls[1])
            for name in SHAPES:
                for field in ('parameter', 'm', 'v'):
                    require(torch.equal(measured[name][field], initial[name][field][indices]), 'Capacity/model/moment row identity changed')
                    require(torch.equal(before[name][field], after[name][field]), 'Default no-capacity row behavior changed')
            require(torch.equal(measured['density'], initial['density'][:, indices]), 'Screen statistics lost row identity')
            require(torch.equal(measured['capacity'], initial['capacity'][indices]), 'Attribution cache lost row identity')
            require(torch.equal(before['density'], after['density']) and after['capacity'] is None, 'Default density/cache path changed')
            records.append({'operation': kind, 'remaining_original_rows': indices.tolist(), 'all_rows_matched': True})
    require(torch.equal(torch.get_rng_state(), rng) and not torch.cuda.is_initialized(), 'Row helpers consumed RNG or CUDA')
    require('Framework' not in sys.modules and all(sha(path) == digest for path, digest in bindings.items()), 'Runtime/source boundary changed')
    result = {'all_passed': True, 'scope': 'exact staged prune/sort and existing Adam row utilities on CPU',
              'operations': records, 'parameter_groups': len(SHAPES), 'default_old_vs_new_exact': True,
              'capacity_cache_row_identity_exact': True, 'native_split_or_fused_adam_tested': False,
              'trainer_recovery_tested': False, 'cuda_initialized': False, 'source_sha256': bindings}
    out.mkdir(parents=True)
    with (out / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'all_passed': True, 'operations': records, 'native_or_training_tested': False}))


if __name__ == '__main__':
    main()
