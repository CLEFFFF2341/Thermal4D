"""Stage fourteen SH configuration drafts; never install configs or train.

The matching val_ir seed template is preserved except the registered name,
explicit RGB mode, IR weight, wrong-pair dataset path and native defaults.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
DRAFT_ROOT = ROOT / "reports/sh_training_preparation_draft"
PROTOCOL = ROOT / "reports/CONDITIONAL_SH_TRAINING_PROTOCOL_DRAFT.md"
TRAINER = ROOT / "src/Methods/FasterGS4D/Trainer.py"
ARMS = ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "raw_bridge_wrongtime",
        "conditional_rgb", "conditional_ir", "conditional_wrongtime")
MODES = {arm: "native" if arm == "native_ir" else "raw_bridge" if arm.startswith("raw_bridge_") else "conditional"
         for arm in ARMS}
NATIVE_DEFAULTS = {"THERMAL_BATCH_MODE": "first", "THERMAL_DYNAMIC": False, "THERMAL_PROJECT": False,
                   "MOMENT_MODE": "native", "CAPACITY_MODE": "none", "CAPACITY_COUNT_PLAN": None,
                   "CAPACITY_SEQUENCE": None, "DENSIFICATION_SHAPE_MODE": "raw",
                   "DENSIFICATION_SHAPE_AUDIT": False, "GUIDANCE_MODE": "none"}


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_tree(a, b):
    """Type-sensitive recursive equality: integer schedules stay integers."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_tree(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b


def template(seed):
    require(type(seed) is int and seed in (0, 1), "Only registered seeds 0/1 allowed")
    return ROOT / f"configs/val_ir_s{seed}.yaml"


def load_template(seed):
    return yaml.safe_load(template(seed).read_text(encoding="utf-8"))


def verify_default_source():
    tree = ast.parse(TRAINER.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FasterGS4DTrainer")
    declared = {kw.arg: ast.literal_eval(kw.value) for decorator in cls.decorator_list if isinstance(decorator, ast.Call)
                for kw in decorator.keywords if kw.arg in NATIVE_DEFAULTS}
    require(same_tree(declared, NATIVE_DEFAULTS), "Current Trainer defaults no longer match registered explicit defaults")


def validate_base(seed, base):
    require(same_tree(base, load_template(seed)), "Base must equal the actual matching val_ir template field by field")
    training = base["TRAINING"]
    require(type(base["GLOBAL"]["RANDOM_SEED"]) is int and base["GLOBAL"]["RANDOM_SEED"] == seed
            and base["GLOBAL"]["METHOD_TYPE"] == "FasterGS4D" and base["GLOBAL"]["DATASET_TYPE"] == "DTGAligned", "Wrong base seed/method/dataset")
    require(training["MODEL_NAME"] == f"val_ir_s{seed}" and training["NUM_ITERATIONS"] == 30000
            and training["MAX_GAUSSIANS"] == 1500000 and training["BATCH_SIZE"] == 4, "Base identity/budget changed")
    require(training["THERMAL_WEIGHT"] == .1 and training["LOAD_CHECKPOINT"] is None
            and training["RUN_VALIDATION"] is False and training["LOSS"] == {"LAMBDA_L1": .8, "LAMBDA_DSSIM": .2}, "Base initialization/loss changed")
    require(Path(base["DATASET"]["PATH"]).resolve() == ROOT / "data/validation"
            and base["DATASET"]["IMAGE_SCALE_FACTOR"] == 1., "Base split/resolution changed")
    require(base["RENDERER"] == {"SCALE_MODIFIER": 1., "RENDER_DIFFUSE": True, "RENDER_SPECULAR": True}, "Base rendering behavior changed")
    for key, value in NATIVE_DEFAULTS.items():
        require(key not in training or same_tree(training[key], value), "Baseline already enables a different algorithm: "+key)


def expected_config(seed, arm, base):
    require(arm in ARMS, "Unregistered SH arm")
    result = copy.deepcopy(base)
    result["RENDERER"]["RGB_SH_MODE"] = MODES[arm]
    result["TRAINING"].update(NATIVE_DEFAULTS)
    result["TRAINING"]["MODEL_NAME"] = f"val_sh_{arm}_s{seed}"
    result["TRAINING"]["THERMAL_WEIGHT"] = 0.0 if arm.endswith("_rgb") else .1
    if arm.endswith("_wrongtime"):
        result["DATASET"]["PATH"] = (ROOT / "data/validation_wrongtime").as_posix()
    return result


def validate_config(seed, arm, config, base):
    validate_base(seed, base)
    require(same_tree(config, expected_config(seed, arm, base)), "Configuration differs outside registered changes or original defaults")


def config(seed, arm, base):
    validate_base(seed, base)
    result = expected_config(seed, arm, base)
    validate_config(seed, arm, result, base)
    return result


def generate(out):
    out = Path(out).resolve()
    require(out.is_relative_to(DRAFT_ROOT) and out != DRAFT_ROOT and not out.exists(), "Fresh output below draft directory required")
    verify_default_source()
    paths = [Path(__file__).resolve(), PROTOCOL, TRAINER, template(0), template(1)]
    before = {str(p): sha(p) for p in paths}
    plans = []
    for seed in (0, 1):
        base = load_template(seed)
        for arm in ARMS:
            value = config(seed, arm, base)
            raw = yaml.safe_dump(value, sort_keys=False).encode("utf-8")
            require(same_tree(yaml.safe_load(raw), value), "YAML changed a registered field/type")
            plans.append((seed, arm, value["TRAINING"]["MODEL_NAME"], raw))
    require("torch" not in sys.modules and "Framework" not in sys.modules, "Configuration generation imported training runtime")
    out.mkdir(parents=True)
    records = []
    for seed, arm, name, raw in plans:
        path = out / (name+".yaml")
        with path.open("xb") as stream:
            stream.write(raw)
        records.append({"name": name, "seed": seed, "arm": arm, "rgb_sh_mode": MODES[arm],
                        "path": str(path), "sha256": sha(path), "bytes": len(raw),
                        "template_path": str(template(seed)), "template_sha256": sha(template(seed))})
    after = {p: sha(p) for p in before}
    require(before == after, "Preparation source changed")
    result = {"schema": "sh.config_drafts.v1", "configs": records,
              "source_sha256_before": before, "source_sha256_after": after,
              "installed": False, "training_eligible": False, "actual_training_runs": 0,
              "scope": "Draft bytes only; Protocol13/launch and full provenance gates remain separate"}
    with (out / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.out)
    print(json.dumps({"configs": len(result["configs"]), "installed": False, "training_eligible": False}))


if __name__ == "__main__":
    main()
