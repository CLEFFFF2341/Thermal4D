"""Synthetic checks for every registered quality gate; no actual result reads."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prototypes'))
import capacity_quality as quality


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def fixture(seed):
    result = {name: {'seed': seed, 'E': 1., 'P': 0., 'V': .2, 'SSIM': .8, 'Alex': .1}
              for name in quality.names(seed)}
    result[f'val_capacity_ir_s{seed}'].update(E=.5, V=.1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output/overwrite')
    records = []
    for seed in (0, 1):
        base = fixture(seed)
        accepted = quality.decide(base, seed)
        require(accepted['accepted'] and accepted['passed_count'] == 19, 'All-pass fixture rejected')
        for gate in accepted['gates']:
            trial = copy.deepcopy(base)
            metric, reference = gate['metric'], gate['reference']
            if metric == 'E':
                trial[reference]['E'] = .5
            elif metric == 'P':
                trial[reference]['P'] = math.nextafter(.1, math.inf)
            else:
                trial[reference]['V'] = math.nextafter(.1, -math.inf)
            verdict = quality.decide(trial, seed)
            require(not verdict['accepted'] and verdict['passed_count'] == 18, 'An isolated registered failure was hidden')
            failed = [row for row in verdict['gates'] if not row['passed']]
            require(failed[0]['metric'] == metric and failed[0]['reference'] == reference, 'Wrong gate failed')
            if metric != 'E':
                trial[reference][metric] = .1
                require(quality.decide(trial, seed)['accepted'], 'Exact inclusive guard boundary rejected')
        control = copy.deepcopy(base)
        control[f'val_uniform_s{seed}'].update(P=100., V=0.)
        control[f'val_rgb_s{seed}'].update(E=.1, P=100., V=0.)
        require(quality.decide(control, seed)['accepted'], 'Unregistered guard added to uniform/old RGB')
        control = copy.deepcopy(base)
        control[f'val_capacity_wrong_s{seed}']['E'] = .4
        result = quality.decide(control, seed)
        require(not result['accepted'] and result['candidate'] == f'val_capacity_ir_s{seed}', 'Control was promoted to candidate')
        rejected = 0
        cases = []
        trial = copy.deepcopy(base); trial.pop(f'val_capacity_error_s{seed}'); cases.append(trial)
        trial = copy.deepcopy(base); trial[f'val_ir_s{seed}']['seed'] = 1 - seed; cases.append(trial)
        trial = copy.deepcopy(base); trial[f'val_capacity_ir_s{seed}']['E'] = float('nan'); cases.append(trial)
        trial = copy.deepcopy(base); trial[f'val_uniform_s{seed}']['V'] = float('inf'); cases.append(trial)
        trial = copy.deepcopy(base); trial['unregistered'] = dict(next(iter(base.values()))); cases.append(trial)
        for trial in cases:
            try:
                quality.decide(trial, seed)
            except ValueError:
                rejected += 1
        require(rejected == len(cases), 'Invalid matrix accepted')
        records.append({'seed': seed, 'individual_gate_failures_checked': 19, 'inclusive_boundaries_checked': 12,
                        'invalid_matrices_rejected': rejected, 'wrong_control_never_promoted': True})
    require('torch' not in sys.modules, 'Scalar tests imported Torch')
    paths = [Path(__file__), Path(quality.__file__), ROOT / 'reports/PROTOCOL_12_CAPACITY_TRAINING.md']
    result = {'all_passed': True, 'checks': records, 'actual_run_metrics_read': False,
              'artifact_provenance_verified': False, 'training_activated': False,
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    out.mkdir(parents=True)
    with (out / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'all_passed': True, 'checks': records, 'actual_run_metrics_read': False}))


if __name__ == '__main__':
    main()
