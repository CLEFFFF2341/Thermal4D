"""CPU reference for an unactivated common population controller.

This module does not import Torch, load data, or change the live trainer.
The caller supplies the exact native parent-survival and raw-size predicates.
Surviving parents have surviving children under the intended raw shrink rule;
that premise still requires a native lifecycle check before training integration.
"""
from __future__ import annotations

import math


def select_population(alive, small, score, screen_score, opacity, target):
    """Return original-row masks/indices for one fixed-count density event.

Each selected surviving parent adds exactly one net row: clone retains the
parent; split replaces it with two children. Extra pruning, when necessary,
uses opacity only. The attribution score never controls that extra pruning.
"""
    n = len(alive)
    if any(len(values) != n for values in (small, score, screen_score, opacity)):
        raise ValueError('Population arrays have different lengths')
    if any(type(value) is not bool for values in (alive, small) for value in values):
        raise ValueError('Survival and size predicates must be Boolean')
    if any(not math.isfinite(value) for values in (score, screen_score, opacity) for value in values):
        raise ValueError('Nonfinite ranking input')
    if type(target) is not int or target < 0:
        raise ValueError('Target must be a nonnegative integer')
    survivors = [index for index in range(n) if alive[index]]
    if target > 2 * len(survivors):
        raise ValueError('Fixed population target is unreachable by one native operation per surviving parent')
    extra_prune = []
    selected = []
    if target < len(survivors):
        extra_prune = sorted(survivors, key=lambda i: (opacity[i], i))[:len(survivors) - target]
    else:
        selected = sorted(survivors, key=lambda i: (-score[i], -screen_score[i], i))[:target - len(survivors)]
    # Native Boolean indexing emits rows in original order, not rank order.
    selected.sort()
    extra_prune.sort()
    clones = [i for i in selected if small[i]]
    splits = [i for i in selected if not small[i]]
    after_append = n + len(clones) + 2 * len(splits)
    final_count = after_append - (n - len(survivors)) - len(splits) - len(extra_prune)
    if final_count != target:
        raise AssertionError('Population accounting is inconsistent')
    return {'selected': selected, 'clone_parents': clones, 'split_parents': splits,
            'extra_prune': extra_prune, 'native_parent_prune_count': n - len(survivors),
            'survivor_count': len(survivors), 'target_count': target,
            'predicted_after_append': after_append, 'predicted_final_count': final_count}


def schedule_from_audit(audit):
    """Use the already completed raw-IR run's actual population, never quality."""
    if not audit['complete'] or audit['mode'] != 'raw' or audit['failures']:
        raise ValueError('Reference audit is incomplete, failed, or not raw')
    if audit['completed_steps'] != 30000:
        raise ValueError('Unexpected reference endpoint')
    events = audit['density_events']
    if [event['iteration'] for event in events] != list(range(600, 14901, 100)):
        raise ValueError('Reference density schedule changed')
    previous = 14316
    targets = []
    for event in events:
        if (not event['complete'] or event['N_before'] != previous or
                event['cap'] != 1500000 or not 0 < event['N_after'] <= event['cap']):
            raise ValueError('Reference population chain changed')
        prune = event['prune_counts']
        if event['N_after'] != event['N_after_append'] - prune['union']:
            raise ValueError('Reference population accounting failed')
        lower = max(0, event['N_before'] - sum(prune.get(key, 0) for key in
                    ('low_opacity', 'left_degenerate_rotation', 'right_degenerate_rotation', 'oversize')))
        targets.append({'iteration': event['iteration'], 'count': event['N_after'],
                        'reference_parent_survivors_lower_bound': lower,
                        'one_operation_bound_sufficient_on_reference': event['N_after'] <= 2 * lower})
        previous = event['N_after']
    intervals = [{'start': 0, 'end_exclusive': 600, 'count': 14316}]
    for index, row in enumerate(targets):
        end = targets[index + 1]['iteration'] if index + 1 < len(targets) else 30000
        intervals.append({'start': row['iteration'], 'end_exclusive': end, 'count': row['count']})
    return {'schema': 'capacity.population_schedule.draft.v1', 'initial_count': 14316,
            'steps': 30000, 'batch_size': 4, 'targets': targets, 'intervals': intervals,
            'gaussian_steps': sum((row['end_exclusive'] - row['start']) * row['count'] for row in intervals),
            'guarantees_future_candidate_feasibility': False,
            'final_cleanup_population_is_matched': False,
            'training_activated': False}
