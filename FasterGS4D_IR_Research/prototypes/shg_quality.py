"""Strict in-memory Guard naming adapter for unchanged SH quality arithmetic.

No metrics/config/checkpoint paths are accepted or read. The scalar gate and
interaction helpers do not establish provenance or training eligibility.
Legacy module globals are never modified; only fresh input/output copies are
renamed. Explicit (name, value) pairs permit duplicate rejection before a dict
would erase that evidence. JSON callers must likewise reject duplicate keys.
"""
from __future__ import annotations

import copy
import math

from prototypes import sh_quality as legacy

ARMS = tuple(legacy.ARMS)
FIELDS = tuple(legacy.FIELDS)
valid_seed = legacy.valid_seed


def name_mapping(seed):
    """Exact bijection from seven new names plus unchanged three references."""
    valid_seed(seed)
    return {**{f"val_shg_{arm}_s{seed}": f"val_sh_{arm}_s{seed}" for arm in ARMS},
            **{f"val_{arm}_s{seed}": f"val_{arm}_s{seed}" for arm in ("ir", "uniform", "rgb")}}


def names(seed):
    return list(name_mapping(seed))


def _remap(value, mapping):
    """Rename exact identity fields and gate IDs; never rewrite path substrings."""
    if isinstance(value, str):
        if value in mapping:
            return mapping[value]
        if "/" in value:
            metric, identity = value.split("/", 1)
            if metric in ("E", "P", "V") and identity in mapping:
                return metric + "/" + mapping[identity]
        if "val_sh_" in value or "val_shg_" in value:
            raise ValueError("Unexpected SH identity or path in arithmetic output")
        return value
    if isinstance(value, dict):
        output = {}
        for key, child in value.items():
            mapped = _remap(key, mapping)
            if mapped in output:
                raise ValueError("Name mapping collision")
            output[mapped] = _remap(child, mapping)
        return output
    if isinstance(value, (list, tuple)):
        return type(value)(_remap(child, mapping) for child in value)
    return copy.deepcopy(value)


def _named_values(values, seed, *, references_required):
    mapping = name_mapping(seed)
    if type(values) is dict:
        pairs = values.items()
    elif type(values) in (list, tuple):
        pairs = values
    else:
        raise ValueError("Expected a scalar/statistic mapping or explicit unique name/value pairs")
    result = {}
    for pair in pairs:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("Malformed name/value pair")
        name, value = pair
        if type(name) is not str or name not in mapping:
            raise ValueError("Unregistered, old-version, mixed-seed name or path")
        if name in result:
            raise ValueError("Duplicate run name")
        result[name] = value
    full, seven = set(mapping), set(names(seed)[:7])
    permitted = (full,) if references_required else (seven, full)
    if not any(set(result) == expected for expected in permitted):
        raise ValueError("Complete seven new arms required; historical references must be the complete matching trio")
    return result


def references(seed):
    inverse = {old: new for new, old in name_mapping(seed).items()}
    return _remap(legacy.references(seed), inverse)


def metrics_to_record(metrics, seed):
    return legacy.metrics_to_record(metrics, seed)


def decide(records, seed):
    values = _named_values(records, seed, references_required=True)
    for row in values.values():
        if type(row) is not dict or set(row) != {"seed", *FIELDS}:
            raise ValueError("Scalar rows must contain exactly seed/E/P/V/SSIM/Alex; no paths or identity aliases")
        legacy.validate_row(row, seed)
    mapping = name_mapping(seed)
    result = legacy.decide({mapping[name]: copy.deepcopy(row) for name, row in values.items()}, seed)
    result = _remap(result, {old: new for new, old in mapping.items()})
    result["schema"] = "shg.scalar_decision.draft.v1"
    result["scope"] = "Guard scalar rules only; no provenance or training eligibility; caller must verify all artifacts and reports"
    return result


def _interaction_helper():
    # Importing the module defines helpers; no prepare/read/discover/check_stage
    # is called here. Keep the existing expression and bootstrap implementation.
    from deployment import check_sh_training_results
    return check_sh_training_results


def interaction_coefficients(seed):
    mapping = name_mapping(seed)
    return _remap(_interaction_helper().interaction_coefficients(seed),
                  {old: new for new, old in mapping.items()})


def pooled_interactions(errors, counts, seed):
    values = _named_values(errors, seed, references_required=False)
    if type(counts) not in (list, tuple) or not counts or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Expected nonempty integer nonnegative sample counts")
    for row in values.values():
        if type(row) not in (list, tuple) or len(row) != len(counts):
            raise ValueError("Interaction sufficient-statistic shape mismatch")
        if any(type(value) not in (float, int) or not math.isfinite(value) or value < 0
               or (count == 0 and value != 0) for value, count in zip(row, counts)):
            raise ValueError("Invalid error sums or nonzero error at zero count")
    mapping = name_mapping(seed)
    result = _interaction_helper().pooled_interactions(
        {mapping[name]: list(row) for name, row in values.items()}, list(counts), seed)
    return _remap(result, {old: new for new, old in mapping.items()})
