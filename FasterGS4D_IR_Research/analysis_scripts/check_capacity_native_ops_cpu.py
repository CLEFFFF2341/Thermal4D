"""CPU tensor parity only; no native rasterizer or CUDA operation."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prototypes'))
import capacity_budget as reference
import capacity_native_ops as candidate


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output/overwrite')
    import torch
    require(not torch.cuda.is_initialized(), 'CPU check unexpectedly initialized CUDA')
    rng = torch.get_rng_state().clone()
    tensor = lambda data, dtype=torch.float32: torch.tensor(data, dtype=dtype, device='cpu')
    cases = 0
    for alive in itertools.product((False, True), repeat=4):
        for small in itertools.product((False, True), repeat=4):
            for target in range(2 * sum(alive) + 1):
                score, screen, opacity = [2., 2., 1., 0.], [1., 2., 0., 0.], [.2, .2, .1, .5]
                expected = reference.select_population(alive, small, score, screen, opacity, target)
                result = candidate.select_population(tensor(alive, torch.bool), tensor(small, torch.bool),
                            tensor(score), tensor(screen), tensor(opacity), target)
                require(torch.nonzero(result['selected_mask']).flatten().tolist() == expected['selected'], 'Selected parents differ')
                require(torch.nonzero(result['extra_prune_mask']).flatten().tolist() == expected['extra_prune'], 'Extra prune differs')
                require(result['clone_count'] == len(expected['clone_parents']) and
                        result['split_parent_count'] == len(expected['split_parents']), 'Raw strata counts differ')
                cases += 1
    g = SimpleNamespace(training_cameras_extent=1., percent_dense=.01,
        _spatial_scales=tensor([[math.log(s)] * 3 for s in (.005, .02, .2, .02, .02, .02)]),
        _opacities=tensor([[0.], [0.], [0.], [-10.], [0.], [0.]]),
        _left_isoclinic_rotations=tensor([[1., 0., 0., 0.]] * 4 + [[0.] * 4, [1., 0., 0., 0.]]),
        _right_isoclinic_rotations=tensor([[1., 0., 0., 0.]] * 5 + [[0.] * 4]))
    alive, small = candidate.native_survival_and_size(g, True)
    require(alive.tolist() == [True, True, False, False, False, False], 'Raw parent survival fixture failed')
    require(small.tolist() == [True, False, False, False, False, False], 'Raw clone/split fixture failed')
    alive_without_large, _ = candidate.native_survival_and_size(g, False)
    require(alive_without_large.tolist() == [True, True, True, False, False, False], 'Oversize timing fixture failed')
    prediction = tensor([[[.4, .8]], [[.4, .8]], [[.4, .8]]]).requires_grad_(True)
    target = torch.zeros_like(prediction)
    support = tensor([[[1., 0.]]])
    maps = candidate.attribution_pixel_maps(prediction, target, support)
    require(not maps.requires_grad and prediction.grad is None, 'Attribution map propagated parameter gradient')
    require(torch.allclose(maps[0], tensor([[.24, .32]]), atol=1e-7, rtol=0), 'Normalized residual weighting differs')
    require(torch.equal(maps[1], torch.ones_like(maps[1])) and torch.equal(maps[2:], support), 'Coverage channels changed')
    require(torch.equal(torch.get_rng_state(), rng), 'CPU tensor helper consumed RNG')
    require(not torch.cuda.is_initialized() and 'Framework' not in sys.modules, 'CPU helper entered training runtime')
    paths = [Path(__file__), ROOT / 'prototypes/capacity_native_ops.py', ROOT / 'prototypes/capacity_budget.py']
    result = {'all_passed': True, 'cpu_torch_version': torch.__version__, 'selection_parity_cases': cases,
              'raw_parent_predicate_fixture_passed': True, 'detached_maps_passed': True,
              'cuda_initialized': False, 'native_visibility_adjoint_exercised': False,
              'model_or_dataset_loaded': False, 'trainer_integration_or_recovery_tested': False,
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    out.mkdir(parents=True)
    with (out / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
