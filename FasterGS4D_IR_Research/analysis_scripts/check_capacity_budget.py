"""CPU-only reference checks and population extraction for a future experiment."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prototypes'))
from capacity_budget import schedule_from_audit, select_population


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def checks():
    case = select_population([True, True, False, True], [True, False, True, False],
                             [1., 4., 100., 3.], [0., 0., 0., 0.], [.9, .8, .7, .6], 5)
    require(case['selected'] == [1, 3] and case['split_parents'] == [1, 3], 'Dead high-score parent selected')
    case = select_population([True] * 4, [True, False, True, False], [1.] * 4,
                             [1., 2., 2., 0.], [.2, .2, .1, .5], 6)
    require(case['selected'] == [1, 2] and case['clone_parents'] == [2], 'Secondary ranking or native row order failed')
    case = select_population([True] * 4, [True] * 4, [100., 50., 4., 0.],
                             [0.] * 4, [.2, .2, .1, .5], 2)
    require(case['extra_prune'] == [0, 2] and not case['selected'], 'Opacity-only extra prune failed')
    failures = 0
    bad = [([True], [True], [1.], [0.], [.5], 3),
           ([True], [True], [float('nan')], [0.], [.5], 1),
           ([True], [], [1.], [0.], [.5], 1),
           ([True], [True], [1.], [0.], [.5], True)]
    for args in bad:
        try:
            select_population(*args)
        except ValueError:
            failures += 1
    require(failures == len(bad), 'Invalid input accepted')
    exhaustive = 0
    # Independent symbolic append/prune oracle over all four-parent survival
    # and clone/split classifications and every reachable target count.
    for alive in itertools.product((False, True), repeat=4):
        for small in itertools.product((False, True), repeat=4):
            for target in range(2 * sum(alive) + 1):
                plan = select_population(alive, small, [3., 2., 1., 0.], [0.] * 4, [.1, .2, .3, .4], target)
                rows = [('parent', i) for i in range(4)]
                rows += [('clone', i) for i in plan['clone_parents']]
                rows += [('child', i) for i in plan['split_parents'] for _ in range(2)]
                remaining = [(kind, i) for kind, i in rows if alive[i] and i not in plan['extra_prune']
                             and not (kind == 'parent' and i in plan['split_parents'])]
                require(len(remaining) == target, 'Independent row population differs')
                require(not set(plan['selected']) & set(plan['extra_prune']), 'Selected parent also removed')
                exhaustive += 1
    require('torch' not in sys.modules, 'CPU reference imported Torch')
    return {'all_passed': True, 'exhaustive_symbolic_cases': exhaustive,
            'explicit_invalid_cases_rejected': failures, 'native_or_training_tested': False,
            'checks': ['survivor_filter', 'secondary_rank', 'stable_row_order', 'opacity_only_extra_prune',
                       'unreachable_rejected', 'finite_inputs', 'all_four_parent_population_cases', 'no_torch']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output location or overwrite')
    source = ROOT / 'reports/val_shape_raw_ir_s0/shape_topology_audit.json'
    paths = [Path(__file__), ROOT / 'prototypes/capacity_budget.py', source,
             ROOT / 'reports/IR_CAPACITY_POPULATION_CONTROL_DRAFT.md']
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = {str(path): sha(path) for path in paths}
    result = checks()
    schedule = schedule_from_audit(json.loads(source.read_text(encoding='utf-8')))
    result.update(source_bindings=before, gaussian_steps=schedule['gaussian_steps'],
                  events=len(schedule['targets']), all_reference_bounds_sufficient=all(
                      row['one_operation_bound_sufficient_on_reference'] for row in schedule['targets']),
                  live_training_source_modified=False, real_data_or_model_loaded=False)
    require(before == {str(path): sha(path) for path in paths}, 'Inputs changed')
    out.mkdir(parents=True)
    for name, value in [('result.json', result), ('schedule.json', schedule)]:
        with (out / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    print(json.dumps({key: result[key] for key in ('all_passed', 'events', 'gaussian_steps',
                                                 'all_reference_bounds_sufficient', 'exhaustive_symbolic_cases')}))


if __name__ == '__main__':
    main()
