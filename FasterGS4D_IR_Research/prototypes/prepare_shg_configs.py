"""Draft Guard-version configs through the unchanged SH configuration validator.

This module neither installs configs nor registers/runs an experiment. The old
algorithm/data/schedule fields are accepted only by reverse-normalizing the new
name and removing the explicit Guard policy, then using the original validator.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from prototypes import prepare_sh_configs as legacy

ARMS = tuple(legacy.ARMS)
MODES = dict(legacy.MODES)
POLICY = "native_culled_exact_zero"
POLICY_KEY = "RGB_SH_DIRECTION_POLICY"
DRAFT_ROOT = ROOT / "reports/shg_training_preparation_draft"
VERSION_DRAFT = ROOT / "reports/SH_GUARD_TRAINING_VERSION_DRAFT_zh.md"
require, same_tree, sha = legacy.require, legacy.same_tree, legacy.sha
template, load_template = legacy.template, legacy.load_template


def name(seed, arm):
    template(seed)  # Original strict integer seed check; no file read.
    require(type(arm) is str and arm in ARMS, "Unregistered Guard SH arm")
    return f"val_shg_{arm}_s{seed}"


def validate_config(seed, arm, value, base):
    expected_name = name(seed, arm)
    require(type(value) is dict and type(value.get("RENDERER")) is dict
            and type(value.get("TRAINING")) is dict, "Malformed Guard configuration")
    require(type(value["TRAINING"].get("MODEL_NAME")) is str
            and value["TRAINING"]["MODEL_NAME"] == expected_name,
            "Expected exact new Guard name, never a v1 name or path")
    require(type(value["RENDERER"].get(POLICY_KEY)) is str
            and value["RENDERER"][POLICY_KEY] == POLICY, "Missing or different explicit Guard policy")
    normalized = copy.deepcopy(value)
    del normalized["RENDERER"][POLICY_KEY]
    normalized["TRAINING"]["MODEL_NAME"] = f"val_sh_{arm}_s{seed}"
    legacy.validate_config(seed, arm, normalized, base)


def config(seed, arm, base):
    expected_name = name(seed, arm)
    value = legacy.config(seed, arm, base)
    value["TRAINING"]["MODEL_NAME"] = expected_name
    value["RENDERER"][POLICY_KEY] = POLICY
    validate_config(seed, arm, value, base)
    return value


def generate(out):
    """Write fourteen fresh *draft* YAMLs below the separate Guard draft root."""
    out = Path(out).resolve()
    require(out.is_relative_to(DRAFT_ROOT.resolve()) and out != DRAFT_ROOT.resolve()
            and not out.exists(), "Fresh output below the Guard draft directory required")
    legacy.verify_default_source()
    sources = [Path(__file__).resolve(), Path(legacy.__file__).resolve(), VERSION_DRAFT,
               legacy.TRAINER, template(0), template(1)]
    before = {str(path): sha(path) for path in sources}
    pending = []
    for seed in (0, 1):
        base = load_template(seed)
        for arm in ARMS:
            value = config(seed, arm, base)
            raw = yaml.safe_dump(value, sort_keys=False).encode("utf-8")
            require(same_tree(yaml.safe_load(raw), value), "YAML changed a registered field/type")
            pending.append((seed, arm, name(seed, arm), raw))
    require("torch" not in sys.modules and "Framework" not in sys.modules,
            "Configuration preparation imported training runtime")
    out.mkdir(parents=True)
    records = []
    for seed, arm, model_name, raw in pending:
        path = out / (model_name + ".yaml")
        with path.open("xb") as stream:
            stream.write(raw)
        records.append({"name": model_name, "seed": seed, "arm": arm,
                        "rgb_sh_mode": MODES[arm], "rgb_sh_direction_policy": POLICY,
                        "path": str(path), "sha256": sha(path), "bytes": len(raw),
                        "template_path": str(template(seed)), "template_sha256": sha(template(seed))})
    after = {path: sha(path) for path in before}
    require(before == after, "Draft preparation source changed")
    result = {"schema": "shg.config_drafts.v1", "configs": records,
              "source_sha256_before": before, "source_sha256_after": after,
              "installed": False, "training_eligible": False, "actual_training_runs": 0,
              "scope": "Draft config bytes only; Guard engineering, installation, Trainer C and registration remain separate"}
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
