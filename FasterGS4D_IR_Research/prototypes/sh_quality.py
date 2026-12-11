"""Draft SH protocol's 19 scalar gates; no file, model, or provenance access.

Callers must separately verify full runs, mode/seed, evaluation artifacts and
their provenance. Passing these arithmetic rules does not supply that evidence.
"""
from __future__ import annotations

import math

ARMS = ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "raw_bridge_wrongtime",
        "conditional_rgb", "conditional_ir", "conditional_wrongtime")
FIELDS = ("E", "P", "V", "SSIM", "Alex")


def valid_seed(seed):
    if type(seed) is not int or seed not in (0, 1):
        raise ValueError("Only registered integer seeds 0 and 1 are allowed")
    return seed


def names(seed):
    valid_seed(seed)
    return [f"val_sh_{arm}_s{seed}" for arm in ARMS] + [f"val_{arm}_s{seed}" for arm in ("ir", "uniform", "rgb")]


def references(seed):
    valid_seed(seed)
    primary = [f"val_ir_s{seed}", f"val_uniform_s{seed}"] + [f"val_sh_{arm}_s{seed}" for arm in
              ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "conditional_rgb", "conditional_wrongtime")]
    guarded = [name for name in primary if name != f"val_uniform_s{seed}"]
    return primary, guarded


def validate_row(row, seed):
    valid_seed(seed)
    if not isinstance(row, dict) or type(row.get("seed")) is not int or row["seed"] != seed:
        raise ValueError("Missing, mixed, or invalid seed identity")
    if any(type(row.get(field)) not in (float, int) or not math.isfinite(row[field]) for field in FIELDS):
        raise ValueError("Missing, nonnumeric, or nonfinite scalar metric")
    if any(row[field] < 0 for field in ("E", "V", "Alex")) or not -1 <= row["SSIM"] <= 1:
        raise ValueError("Metric outside its valid domain")


def metrics_to_record(metrics, seed):
    """Select existing evaluate.py scalars; no frame averaging or ROI alteration.

    This helper deliberately does not verify frame count, source identity,
    matching views, mode, final iteration, or per-view sufficient statistics.
    """
    valid_seed(seed)
    try:
        row = {"seed": seed, "E": metrics["regions"]["dark_thermal_structure"]["gradient_MAE"],
               "P": metrics["full"]["PSNR"], "V": metrics["full"]["LPIPS_VGG"],
               "SSIM": metrics["full"]["SSIM"], "Alex": metrics["full"]["LPIPS_ALEX"]}
    except (KeyError, TypeError) as error:
        raise ValueError("Missing required evaluate.py scalar fields") from error
    validate_row(row, seed)
    return row


def decide(records, seed):
    required = names(seed)
    if not isinstance(records, dict) or set(records) != set(required):
        raise ValueError("Complete seven-arm matrix plus matching old RGB/IR/uniform required")
    for row in records.values():
        validate_row(row, seed)
    candidate_name = f"val_sh_conditional_ir_s{seed}"
    candidate = records[candidate_name]
    primary, guarded = references(seed)
    gates = []
    for metric, refs in (("E", primary), ("P", guarded), ("V", guarded)):
        for reference in refs:
            difference = candidate[metric] - records[reference][metric]
            if metric == "E":
                passed, criterion = candidate[metric] < records[reference][metric], "candidate < reference"
            elif metric == "P":
                passed, criterion = difference >= -.1, "candidate - reference >= -0.1 dB"
            else:
                passed, criterion = difference <= 0, "candidate - reference <= 0"
            gates.append({"id": metric+"/"+reference, "metric": metric, "reference": reference,
                          "candidate_value": candidate[metric], "reference_value": records[reference][metric],
                          "difference": difference, "criterion": criterion, "passed": passed})
    if len(gates) != 19:
        raise AssertionError("Registered gate count changed")
    return {"schema": "sh.scalar_decision.draft.v1", "seed": seed, "candidate": candidate_name,
            "required_names": required, "primary_references": primary, "guarded_references": guarded,
            "report_only_names": [f"val_sh_raw_bridge_wrongtime_s{seed}", f"val_rgb_s{seed}"],
            "scalars": {name: {key: records[name][key] for key in ("seed", *FIELDS)} for name in required},
            "gates": gates, "passed_count": sum(gate["passed"] for gate in gates),
            "accepted": all(gate["passed"] for gate in gates),
            "scope": "scalar rules only; caller must verify all artifacts and full reports"}
