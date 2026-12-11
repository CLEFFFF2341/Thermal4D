"""Protocol12's fixed scalar rules, not an artifact/provenance verifier.

The future result checker must first validate all six runs and the three fixed
historical references. This pure function has no model, file, or quality access.
"""
from __future__ import annotations

import math

ARMS = ('screen', 'error', 'dark', 'rgb', 'wrong', 'ir')
FIELDS = ('E', 'P', 'V', 'SSIM', 'Alex')


def names(seed):
    if type(seed) is not int or seed not in (0, 1):
        raise ValueError('Only registered seeds 0 and 1 are allowed')
    return [f'val_capacity_{arm}_s{seed}' for arm in ARMS] + [f'val_{arm}_s{seed}' for arm in ('ir', 'uniform', 'rgb')]


def decide(records, seed):
    required = names(seed)
    if set(records) != set(required):
        raise ValueError('Complete six-arm matrix and three fixed references required')
    for name, row in records.items():
        if type(row.get('seed')) is not int or row['seed'] != seed:
            raise ValueError('Mixed or invalid seed identity')
        if any(type(row.get(field)) not in (float, int) or not math.isfinite(row[field]) for field in FIELDS):
            raise ValueError('Nonfinite or missing scalar metrics')
        if any(row[field] < 0 for field in ('E', 'V', 'Alex')) or not -1 <= row['SSIM'] <= 1:
            raise ValueError('Invalid metric domain')
    candidate_name = f'val_capacity_ir_s{seed}'
    candidate = records[candidate_name]
    controls = [f'val_capacity_{arm}_s{seed}' for arm in ARMS if arm != 'ir']
    guarded = controls + [f'val_ir_s{seed}']
    primary = guarded + [f'val_uniform_s{seed}']
    gates = []
    for reference in primary:
        difference = candidate['E'] - records[reference]['E']
        gates.append({'metric': 'E', 'reference': reference, 'difference': difference,
                      'criterion': 'candidate < reference', 'passed': candidate['E'] < records[reference]['E']})
    for reference in guarded:
        difference = candidate['P'] - records[reference]['P']
        gates.append({'metric': 'P', 'reference': reference, 'difference': difference,
                      'criterion': 'candidate - reference >= -0.1 dB', 'passed': difference >= -.1})
    for reference in guarded:
        difference = candidate['V'] - records[reference]['V']
        gates.append({'metric': 'V', 'reference': reference, 'difference': difference,
                      'criterion': 'candidate - reference <= 0', 'passed': difference <= 0})
    if len(gates) != 19:
        raise AssertionError('Registered gate count changed')
    return {'schema': 'capacity.scalar_decision.v1', 'seed': seed, 'candidate': candidate_name,
            'required_names': required, 'gates': gates, 'passed_count': sum(gate['passed'] for gate in gates),
            'accepted': all(gate['passed'] for gate in gates), 'scope': 'scalar rules only; caller must verify full artifacts'}
