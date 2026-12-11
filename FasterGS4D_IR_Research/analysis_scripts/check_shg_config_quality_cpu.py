"""Synthetic CPU checks and a real child-process receipt for Guard adapters.

Reads source and the two historical configuration templates only, never real
quality, images, checkpoints, or a GPU. This is not formal experiment admission.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "reports/shg_training_preparation_draft"
SELF = Path(__file__).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sources():
    files = {SELF, ROOT / "prototypes/prepare_shg_configs.py", ROOT / "prototypes/shg_quality.py",
             ROOT / "prototypes/prepare_sh_configs.py", ROOT / "prototypes/sh_quality.py",
             ROOT / "deployment/check_sh_training_results.py", ROOT / "deployment/compare_results.py",
             ROOT / "reports/SH_GUARD_TRAINING_VERSION_DRAFT_zh.md",
             ROOT / "src/Methods/FasterGS4D/Trainer.py",
             *(ROOT / f"configs/val_ir_s{seed}.yaml" for seed in (0, 1))}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT) and path.suffix == ".py":
                files.add(path)
    return {str(path): sha(path) for path in sorted(files)}


def guard_file_reads(out):
    """Reject repository data/artifact/quality reads, including accidental imports."""
    allowed_report = ROOT / "reports/SH_GUARD_TRAINING_VERSION_DRAFT_zh.md"
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        filename = os.fsdecode(args[0])
        path = Path(filename).resolve()
        if any(path.is_relative_to(ROOT / folder) for folder in ("data", "output", "artifacts")):
            raise RuntimeError("Synthetic checker forbids data/checkpoint/image access: " + str(path))
        if path.is_relative_to(ROOT / "reports") and not path.is_relative_to(out) and path != allowed_report:
            raise RuntimeError("Synthetic checker forbids existing result/quality access: " + str(path))
    sys.addaudithook(audit)


def globals_signature(module):
    values = {}
    for key, value in vars(module).items():
        if key.startswith("__"):
            continue
        if type(value) in (str, int, float, bool, dict, list, tuple, set, type(None)) or isinstance(value, Path):
            values[key] = ("value", copy.deepcopy(value))
        else:
            values[key] = ("identity", id(value))
    return values


def worker(out, launch_sha):
    guard_file_reads(out)
    from prototypes import prepare_shg_configs as configs
    from prototypes import shg_quality as quality
    from prototypes import prepare_sh_configs as old_configs
    from prototypes import sh_quality as old_quality
    from deployment import check_sh_training_results as old_interactions
    import yaml

    launch_path = out / "launch.json"
    if sha(launch_path) != launch_sha:
        raise ValueError("Launch bytes differ")
    launch = json.loads(launch_path.read_text(encoding="utf-8"))
    before = sources()
    if any(before.get(path) != digest for path, digest in launch["source_sha256_before"].items()):
        raise ValueError("Source differs from actual parent launch")
    checks = []
    result = {"schema": "shg.config_quality.synthetic_cpu.v1", "synthetic_only": True,
              "real_quality_read": False, "real_images_or_checkpoints_read": False,
              "gpu_executed": False, "formal_training_eligible": False,
              "actual_training_runs": 0, "pid": os.getpid(), "parent_pid": os.getppid(),
              "command": [sys.executable, *sys.orig_argv[1:]], "cwd": str(Path.cwd().resolve()),
              "launch_sha256": launch_sha, "source_sha256_before": before,
              "scope": "Synthetic arithmetic/identity and draft YAML checks only; A/B and Trainer C remain separate",
              "checks": checks, "all_passed": False}
    def check(name, condition):
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)
    def reject(name, callback):
        try:
            callback()
        except ValueError:
            check(name, True)
        else:
            check(name, False)
    def old_names(value, seed):
        return quality._remap(value, quality.name_mapping(seed))
    old_modules = (old_configs, old_quality, old_interactions)
    old_globals = [globals_signature(module) for module in old_modules]
    rng_before = random.getstate()
    try:
        check("actual parent and child command", launch["pid"] == os.getppid()
              and launch["command"] + ["--launch-sha256", launch_sha] == result["command"]
              and result["cwd"] == launch["cwd"])
        generated = configs.generate(out / "configs")
        check("14 separate draft configs only", len(generated["configs"]) == 14
              and generated["installed"] is False and generated["training_eligible"] is False)
        for seed in (0, 1):
            base = configs.load_template(seed)
            saved_base = copy.deepcopy(base)
            for arm in configs.ARMS:
                value = configs.config(seed, arm, base)
                saved = copy.deepcopy(value)
                configs.validate_config(seed, arm, value, base)
                normalized = copy.deepcopy(value)
                del normalized["RENDERER"][configs.POLICY_KEY]
                normalized["TRAINING"]["MODEL_NAME"] = f"val_sh_{arm}_s{seed}"
                check(f"config/seed{seed}/{arm}/exact old fields",
                      old_configs.same_tree(normalized, old_configs.config(seed, arm, base)))
                check(f"config/seed{seed}/{arm}/YAML bytes",
                      old_configs.same_tree(yaml.safe_load((out / "configs" / (configs.name(seed, arm)+".yaml")).read_bytes()), value))
                check(f"config/seed{seed}/{arm}/no input mutation", base == saved_base and value == saved)
            good = configs.config(seed, "conditional_ir", base)
            changes = [("old name", "TRAINING", "MODEL_NAME", f"val_sh_conditional_ir_s{seed}"),
                       ("model path", "TRAINING", "MODEL_NAME", f"reports/val_shg_conditional_ir_s{seed}"),
                       ("wrong seed", "GLOBAL", "RANDOM_SEED", 1-seed),
                       ("schedule float", "TRAINING", "NUM_ITERATIONS", 30000.),
                       ("extra loss", "TRAINING", "LOSS", {"LAMBDA_L1": .7, "LAMBDA_DSSIM": .3}),
                       ("capacity", "TRAINING", "MAX_GAUSSIANS", 1499999),
                       ("wrong mode", "RENDERER", "RGB_SH_MODE", "native"),
                       ("strict policy", "RENDERER", configs.POLICY_KEY, "strict"),
                       ("wrong data", "DATASET", "PATH", "reports/val_sh_legacy")]
            for label, section, key, replacement in changes:
                value = copy.deepcopy(good)
                value[section][key] = replacement
                reject(f"config/seed{seed}/reject {label}", lambda value=value: configs.validate_config(seed, "conditional_ir", value, base))
            value = copy.deepcopy(good)
            del value["RENDERER"][configs.POLICY_KEY]
            reject(f"config/seed{seed}/missing policy", lambda: configs.validate_config(seed, "conditional_ir", value, base))

            records = {name: {"seed": seed, "E": 2., "P": 30., "V": .2, "SSIM": .8, "Alex": .1}
                       for name in quality.names(seed)}
            candidate = f"val_shg_conditional_ir_s{seed}"
            records[candidate]["E"] = 1.
            original = copy.deepcopy(records)
            adapted = quality.decide(records, seed)
            expected = old_quality.decide(old_names(records, seed), seed)
            comparable = old_names(adapted, seed)
            comparable.update(schema=expected["schema"], scope=expected["scope"])
            check(f"quality/seed{seed}/unchanged entire old decision", comparable == expected)
            check(f"quality/seed{seed}/19 gates new output identities", adapted["accepted"] and len(adapted["gates"]) == 19
                  and "val_sh_" not in json.dumps(adapted) and adapted["schema"] == "shg.scalar_decision.draft.v1")
            check(f"quality/seed{seed}/reference mapping", old_names(quality.references(seed), seed) == old_quality.references(seed))
            check(f"quality/seed{seed}/all outputs detached", records == original
                  and adapted["scalars"][candidate] is not records[candidate])
            check(f"quality/seed{seed}/unique pair input", quality.decide(list(records.items()), seed) == adapted)
            for gate in adapted["gates"]:
                changed = copy.deepcopy(records)
                metric, ref = gate["metric"], gate["reference"]
                changed[ref][metric] = (1. if metric == "E" else 30.1001 if metric == "P" else .1999)
                value = quality.decide(changed, seed)
                check(f"quality/seed{seed}/reject gate {gate['id']}", not value["accepted"]
                      and not next(item for item in value["gates"] if item["id"] == gate["id"])["passed"])
            boundary = copy.deepcopy(records)
            for row in boundary.values():
                row["P"] = .1
            boundary[candidate]["P"] = 0.
            check(f"quality/seed{seed}/inclusive P and V boundary", quality.decide(boundary, seed)["accepted"])
            boundary[candidate]["P"] = math.nextafter(0., -math.inf)
            check(f"quality/seed{seed}/original binary subtraction",
                  quality.decide(boundary, seed)["accepted"] == (boundary[candidate]["P"]-.1 >= -.1))
            for label, mutate in (
                    ("missing", lambda value: value.pop(candidate)),
                    ("mixed v1", lambda value: value.__setitem__(f"val_sh_conditional_ir_s{seed}", value.pop(candidate))),
                    ("path name", lambda value: value.__setitem__("reports/"+candidate, value.pop(candidate))),
                    ("mixed seed", lambda value: value[candidate].__setitem__("seed", 1-seed)),
                    ("nan", lambda value: value[candidate].__setitem__("E", float("nan"))),
                    ("bool metric", lambda value: value[candidate].__setitem__("E", True)),
                    ("row path", lambda value: value[candidate].__setitem__("path", "reports/val_sh_old/metrics.json")),
                    ("unexpected reference", lambda value: value.__setitem__(f"val_shape_raw_ir_s{seed}", value[candidate]))):
                changed = copy.deepcopy(records)
                mutate(changed)
                reject(f"quality/seed{seed}/{label}", lambda changed=changed: quality.decide(changed, seed))
            reject(f"quality/seed{seed}/duplicate", lambda: quality.decide([*records.items(), (candidate, records[candidate])], seed))
            metrics = {"regions": {"dark_thermal_structure": {"gradient_MAE": 1.}},
                       "full": {"PSNR": 30., "LPIPS_VGG": .2, "SSIM": .8, "LPIPS_ALEX": .1}}
            check(f"quality/seed{seed}/scalar extraction unchanged", quality.metrics_to_record(metrics, seed)
                  == old_quality.metrics_to_record(metrics, seed))

            counts = [0 if index % 13 == 0 else 3*(index % 5+1) for index in range(92)]
            errors = {name: [n*((index+1)*.001+(frame % 7)*.00001) for frame, n in enumerate(counts)]
                      for index, name in enumerate(quality.names(seed))}
            original_errors = copy.deepcopy(errors)
            actual = quality.pooled_interactions(errors, counts, seed)
            expected = old_interactions.pooled_interactions(old_names(errors, seed), counts, seed)
            check(f"interaction/seed{seed}/all coefficients points and CIs unchanged", old_names(actual, seed) == expected)
            check(f"interaction/seed{seed}/10 expressions and fixed bootstrap", len(actual["expressions"]) == 10
                  and (actual["block_size"], actual["repetitions"], actual["seed"]) == (4, 2000, 20261114)
                  and actual["shared_indices_for_all_expressions"] is True and "val_sh_" not in json.dumps(actual))
            check(f"interaction/seed{seed}/coefficient adapter", old_names(quality.interaction_coefficients(seed), seed)
                  == old_interactions.interaction_coefficients(seed))
            seven = {name: errors[name] for name in quality.names(seed)[:7]}
            check(f"interaction/seed{seed}/complete trio optional", quality.pooled_interactions(seven, counts, seed) == actual)
            check(f"interaction/seed{seed}/repeatable and no mutation", quality.pooled_interactions(errors, counts, seed) == actual
                  and errors == original_errors)
            for label, value in (("missing arm", {key: row for key, row in seven.items() if key != candidate}),
                                 ("partial references", {**seven, f"val_ir_s{seed}": errors[f"val_ir_s{seed}"]}),
                                 ("v1 matrix", old_names(seven, seed)),
                                 ("duplicate", [*seven.items(), (candidate, seven[candidate])])):
                reject(f"interaction/seed{seed}/{label}", lambda value=value: quality.pooled_interactions(value, counts, seed))
            for label, replacement in (("bool", True), ("negative", -1), ("float", 3.)):
                bad_counts = counts.copy()
                bad_counts[1] = replacement
                reject(f"interaction/seed{seed}/counts {label}", lambda bad_counts=bad_counts: quality.pooled_interactions(seven, bad_counts, seed))
            for label, replacement in (("bool", True), ("nan", float("nan")), ("negative", -1.)):
                changed = copy.deepcopy(seven)
                changed[candidate][1] = replacement
                reject(f"interaction/seed{seed}/errors {label}", lambda changed=changed: quality.pooled_interactions(changed, counts, seed))
            changed = copy.deepcopy(seven)
            changed[candidate][0] = 1.
            reject(f"interaction/seed{seed}/zero count nonzero error", lambda: quality.pooled_interactions(changed, counts, seed))
            reject(f"interaction/seed{seed}/all empty ROI", lambda: quality.pooled_interactions({key: [0.] for key in seven}, [0], seed))

        for seed in (-1, 2, True, 0., "0"):
            reject("config invalid seed "+repr(seed), lambda seed=seed: configs.name(seed, "conditional_ir"))
            reject("quality invalid seed "+repr(seed), lambda seed=seed: quality.names(seed))
            reject("interaction invalid seed "+repr(seed), lambda seed=seed: quality.interaction_coefficients(seed))
        reject("unknown arm", lambda: configs.name(0, "unknown_ir"))
        reject("reject original draft path", lambda: configs.generate(old_configs.DRAFT_ROOT / "synthetic_rejected"))
        reject("reject installed config path", lambda: configs.generate(ROOT / "configs/val_shg_conditional_ir_s0.yaml"))
        reject("drafts never overwrite", lambda: configs.generate(out / "configs"))
        check("old module globals unchanged", [globals_signature(module) for module in old_modules] == old_globals)
        check("global RNG unchanged", random.getstate() == rng_before)
        check("no Torch Framework native or image decoder import", not any(name in sys.modules for name in
              ("torch", "Framework", "FasterGS4DCudaBackend", "FasterGS4DCudaBackend._C", "PIL.Image")))
        after = sources()
        check("all source and template bytes unchanged", before == after)
        result.update(source_sha256_after=after, all_passed=True,
                      draft_manifest={"path": str(out / "configs/manifest.json"), "sha256": sha(out / "configs/manifest.json")},
                      torch_imported=False, actual_guard_engineering_eligible=False)
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(),
                      source_sha256_after=sources())
        raise
    finally:
        write(out / "result.json", result)
    print(json.dumps({"synthetic_only": True, "all_passed": True, "checks": len(checks), "out": str(out)}))


def launch(out):
    if out.exists() or not out.is_relative_to(OUT_ROOT.resolve()) or out == OUT_ROOT.resolve():
        raise ValueError("Fresh synthetic attempt below reports/shg_training_preparation_draft required")
    out.mkdir(parents=True)
    command = [sys.executable, "-B", "-u", str(SELF), "--worker", "--out", str(out)]
    # The launch hash itself is appended after writing, avoiding a circular hash.
    meta = {"schema": "shg.config_quality.synthetic_cpu_launch.v1", "synthetic_only": True,
            "pid": os.getpid(), "cwd": str(ROOT), "command": command.copy(),
            "source_sha256_before": sources(), "started_utc": utc()}
    write(out / "launch.json", meta)
    command += ["--launch-sha256", sha(out / "launch.json")]
    start = time.perf_counter()
    with (out / "stdout.txt").open("xb") as stdout, (out / "stderr.txt").open("xb") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
        code = process.wait()
    receipt = {"schema": "shg.config_quality.synthetic_cpu_process.v1", "synthetic_only": True,
               "parent_pid": os.getpid(), "pid": process.pid, "command": command, "cwd": str(ROOT),
               "actual_exit_code": code, "wall_seconds": time.perf_counter()-start,
               "started_utc": meta["started_utc"], "finished_utc": utc(),
               "launch_path": str(out / "launch.json"), "launch_sha256": sha(out / "launch.json"),
               "stdout_path": str(out / "stdout.txt"), "stdout_sha256": sha(out / "stdout.txt"),
               "stderr_path": str(out / "stderr.txt"), "stderr_sha256": sha(out / "stderr.txt"),
               "source_sha256_before": meta["source_sha256_before"],
               "source_sha256_after": sources(), "formal_training_eligible": False}
    result_path = out / "result.json"
    if result_path.is_file():
        receipt.update(result_path=str(result_path), result_sha256=sha(result_path))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        receipt["worker_identity_verified"] = (result["pid"] == process.pid and result["parent_pid"] == os.getpid()
            and result["command"] == command and result["launch_sha256"] == receipt["launch_sha256"])
        receipt["worker_all_passed"] = result["all_passed"]
    receipt["success"] = (code == 0 and receipt.get("worker_identity_verified") is True
                          and receipt.get("worker_all_passed") is True
                          and receipt["source_sha256_before"] == receipt["source_sha256_after"])
    write(out / "process.json", receipt)
    print(json.dumps({"synthetic_only": True, "actual_exit_code": code, "success": receipt["success"], "out": str(out)}))
    return 0 if receipt["success"] else (code or 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--launch-sha256", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.worker:
        worker(out, args.launch_sha256)
        return 0
    return launch(out)


if __name__ == "__main__":
    raise SystemExit(main())
