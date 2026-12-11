"""Execute only the fixed synthetic scalar/config cases in the bound README."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
DRAFT = Path(__file__).resolve().parent
SPEC = DRAFT / "README_zh.md"
QUALITY = ROOT / "prototypes/sh_quality.py"
PREPARE = ROOT / "prototypes/prepare_sh_configs.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(DRAFT) or out == DRAFT:
        raise ValueError("Fresh result directory within draft required")
    if sha(SPEC) != args.spec_sha256:
        raise ValueError("Predefined test specification SHA mismatch")
    out.mkdir(parents=True)
    result = {"schema": "sh.preparation_cpu_checks.draft.v1", "complete": False, "all_passed": False,
              "synthetic_only": True, "real_quality_read": False, "gpu_used": False,
              "training_runs": 0, "configs_installed": False, "spec_path": str(SPEC),
              "spec_sha256": args.spec_sha256, "checks": [], "argv": sys.argv,
              "python": sys.executable, "cwd": str(Path.cwd().resolve())}
    paths = [SPEC, Path(__file__).resolve(), DRAFT / "run_checks.ps1", QUALITY, PREPARE,
             ROOT / "reports/CONDITIONAL_SH_TRAINING_PROTOCOL_DRAFT.md",
             ROOT / "configs/val_ir_s0.yaml", ROOT / "configs/val_ir_s1.yaml",
             ROOT / "src/Methods/FasterGS4D/Trainer.py", ROOT / "deployment/evaluate.py"]
    before = {str(p): sha(p) for p in paths}
    result["source_sha256_before"] = before

    def check(name, fn, **details):
        try:
            passed = bool(fn())
            result["checks"].append({"name": name, "passed": passed, **details})
        except Exception:
            result["checks"].append({"name": name, "passed": False, "error": traceback.format_exc(), **details})

    def rejected(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    try:
        q, prepare = load("sh_quality_draft", QUALITY), load("prepare_sh_draft", PREPARE)
        def matrix(seed=0):
            rows = {name: {"seed": seed, "E": 2., "P": 0., "V": .25, "SSIM": .75, "Alex": .25}
                    for name in q.names(seed)}
            rows[f"val_sh_conditional_ir_s{seed}"].update(E=1., V=.125)
            return rows
        baseline = matrix()
        initial = q.decide(baseline, 0)
        result["all_pass_synthetic_decisions"] = [q.decide(matrix(seed), seed) for seed in (0, 1)]
        expected_primary = ["val_ir_s0", "val_uniform_s0", "val_sh_native_ir_s0", "val_sh_raw_bridge_rgb_s0",
                            "val_sh_raw_bridge_ir_s0", "val_sh_conditional_rgb_s0", "val_sh_conditional_wrongtime_s0"]
        expected_guarded = [name for name in expected_primary if name != "val_uniform_s0"]
        expected_ids = [metric+"/"+name for metric, refs in (("E", expected_primary), ("P", expected_guarded), ("V", expected_guarded)) for name in refs]
        for seed in (0, 1):
            decision = q.decide(matrix(seed), seed)
            check(f"all_pass_seed{seed}", lambda d=decision, s=seed: d["accepted"] and d["passed_count"] == 19
                  and d["candidate"] == f"val_sh_conditional_ir_s{s}"
                  and [x["id"] for x in d["gates"]] == [name.replace("_s0", f"_s{s}") for name in expected_ids])

        def failures(rows):
            decision = q.decide(rows, 0)
            return [g["id"] for g in decision["gates"] if not g["passed"]]

        for gate in initial["gates"]:
            metric, ref, gate_id = gate["metric"], gate["reference"], gate["id"]
            rows = copy.deepcopy(baseline)
            value = {"E": .5, "P": .2, "V": 0.}[metric]
            rows[ref][metric] = value
            check("single_failure/"+gate_id, lambda r=rows, g=gate_id: failures(r) == [g], mutation={"model": ref, "field": metric, "value": value})
        for metric, refs, value in (("E", expected_primary, 1.), ("P", expected_guarded, .1), ("V", expected_guarded, .125)):
            for ref in refs:
                rows = copy.deepcopy(baseline)
                rows[ref][metric] = value
                expected = ["E/"+ref] if metric == "E" else []
                check(f"equality/{metric}/{ref}", lambda r=rows, e=expected: failures(r) == e,
                      reference_value=value, expected_failed_ids=expected)
        for metric, direction, boundary in (("P", math.inf, .1), ("V", -math.inf, .125)):
            for ref in expected_guarded:
                rows = copy.deepcopy(baseline)
                rows[ref][metric] = math.nextafter(boundary, direction)
                check(f"one_ulp_failure/{metric}/{ref}", lambda r=rows, m=metric, n=ref: failures(r) == [m+"/"+n],
                      reference_value=rows[ref][metric])
        candidate = "val_sh_conditional_ir_s0"
        for field in q.FIELDS:
            for value in (float("nan"), float("inf"), float("-inf")):
                rows = copy.deepcopy(baseline)
                rows[candidate][field] = value
                check(f"reject_nonfinite/{field}/{value}", lambda r=rows: rejected(lambda: q.decide(r, 0)))
            rows = copy.deepcopy(baseline)
            rows[candidate][field] = True
            check("reject_bool_metric/"+field, lambda r=rows: rejected(lambda: q.decide(r, 0)))
            rows = copy.deepcopy(baseline)
            del rows[candidate][field]
            check("reject_missing_metric/"+field, lambda r=rows: rejected(lambda: q.decide(r, 0)))
        for field, value in (("E", -.1), ("V", -.1), ("Alex", -.1), ("SSIM", 1.1)):
            rows = copy.deepcopy(baseline)
            rows[candidate][field] = value
            check("reject_domain/"+field, lambda r=rows: rejected(lambda: q.decide(r, 0)))
        for name in q.names(0):
            rows = copy.deepcopy(baseline)
            del rows[name]
            check("reject_missing_model/"+name, lambda r=rows: rejected(lambda: q.decide(r, 0)))
            rows = copy.deepcopy(baseline)
            rows[name]["seed"] = 1
            check("reject_mixed_row_seed/"+name, lambda r=rows: rejected(lambda: q.decide(r, 0)))
        rows = copy.deepcopy(baseline)
        rows["val_ir_s1"] = rows.pop("val_ir_s0")
        check("reject_mixed_model_name", lambda: rejected(lambda: q.decide(rows, 0)))
        rows = copy.deepcopy(baseline)
        rows["extra_model"] = copy.deepcopy(rows[candidate])
        check("reject_extra_model", lambda: rejected(lambda: q.decide(rows, 0)))
        rows = copy.deepcopy(baseline)
        del rows[candidate]["seed"]
        check("reject_missing_row_seed", lambda: rejected(lambda: q.decide(rows, 0)))
        rows = copy.deepcopy(baseline)
        rows[candidate]["seed"] = False
        check("reject_bool_row_seed", lambda: rejected(lambda: q.decide(rows, 0)))
        for seed in (-1, 2, True):
            check("reject_top_seed/"+repr(seed), lambda s=seed: rejected(lambda: q.decide(baseline, s)))
        for name in ("val_sh_raw_bridge_wrongtime_s0", "val_rgb_s0"):
            for better in (False, True):
                rows = copy.deepcopy(baseline)
                rows[name].update(E=0. if better else 100., P=100. if better else -100., V=0. if better else 100.)
                decision = q.decide(rows, 0)
                check(f"report_only/{name}/better{better}", lambda d=decision, n=name, r=rows: d["gates"] == initial["gates"]
                      and d["accepted"] and d["scalars"][n] == r[n])
        rows = copy.deepcopy(baseline)
        rows["val_uniform_s0"].update(P=100., V=0.)
        check("uniform_has_no_P_V_guards", lambda: q.decide(rows, 0)["gates"] == initial["gates"])
        metrics = {"regions": {"dark_thermal_structure": {"gradient_MAE": 1.}},
                   "full": {"PSNR": 0., "LPIPS_VGG": .125, "SSIM": .75, "LPIPS_ALEX": .25}}
        check("metrics_helper_exact", lambda: q.metrics_to_record(metrics, 0) == baseline[candidate])
        for path in (("regions", "dark_thermal_structure", "gradient_MAE"), ("full", "PSNR"), ("full", "LPIPS_VGG")):
            value = copy.deepcopy(metrics)
            parent = value
            for key in path[:-1]:
                parent = parent[key]
            del parent[path[-1]]
            check("metrics_helper_missing/"+"/".join(path), lambda v=value: rejected(lambda: q.metrics_to_record(v, 0)))
        check("metrics_helper_bad_seed", lambda: rejected(lambda: q.metrics_to_record(metrics, True)))
        invalid_metrics = copy.deepcopy(metrics)
        invalid_metrics["full"]["LPIPS_ALEX"] = float("inf")
        check("metrics_helper_nonfinite", lambda: rejected(lambda: q.metrics_to_record(invalid_metrics, 0)))

        manifest = prepare.generate(out / "configs")
        result["configuration_manifest_path"] = str(out / "configs/manifest.json")
        result["configuration_manifest_sha256"] = sha(out / "configs/manifest.json")
        check("14_draft_configs_only", lambda: len(manifest["configs"]) == 14 and manifest["installed"] is False
              and manifest["training_eligible"] is False and manifest["actual_training_runs"] == 0
              and [r["name"] for r in manifest["configs"]] == [f"val_sh_{arm}_s{s}" for s in (0, 1) for arm in q.ARMS])
        for record in manifest["configs"]:
            seed, arm = record["seed"], record["arm"]
            base = prepare.load_template(seed)
            unchanged = copy.deepcopy(base)
            config = prepare.yaml.safe_load(Path(record["path"]).read_text(encoding="utf-8"))
            prepare.validate_config(seed, arm, config, base)
            check("config_exact/"+record["name"], lambda b=base, u=unchanged, c=config, r=record, a=arm:
                  prepare.same_tree(b, u) and c["RENDERER"]["RGB_SH_MODE"] == prepare.MODES[a]
                  and c["TRAINING"]["THERMAL_WEIGHT"] == (0. if a.endswith("_rgb") else .1)
                  and sha(r["path"]) == r["sha256"]
                  and prepare.same_tree(c, prepare.yaml.safe_load(prepare.yaml.safe_dump(c, sort_keys=False))))
        base = prepare.load_template(0)
        legal = prepare.config(0, "conditional_ir", base)
        mutations = [(("TRAINING", "MODEL_NAME"), "val_other_s0"), (("GLOBAL", "RANDOM_SEED"), 1),
                     (("RENDERER", "RGB_SH_MODE"), "other"), (("TRAINING", "THERMAL_WEIGHT"), .2),
                     (("DATASET", "PATH"), "other"), (("TRAINING", "THERMAL_DYNAMIC"), True),
                     (("TRAINING", "THERMAL_PROJECT"), True), (("TRAINING", "THERMAL_BATCH_MODE"), "all"),
                     (("TRAINING", "CAPACITY_MODE"), "ir"), (("TRAINING", "CAPACITY_COUNT_PLAN"), "other"),
                     (("TRAINING", "CAPACITY_SEQUENCE"), "other"), (("TRAINING", "MOMENT_MODE"), "sumsq"),
                     (("TRAINING", "DENSIFICATION_SHAPE_MODE"), "conditional"), (("TRAINING", "DENSIFICATION_SHAPE_AUDIT"), True),
                     (("TRAINING", "GUIDANCE_MODE"), "uniform"), (("TRAINING", "OPTIMIZER", "LEARNING_RATE_SH_COEFFICIENTS_0"), .005),
                     (("TRAINING", "NUM_ITERATIONS"), 1000), (("TRAINING", "MAX_GAUSSIANS"), 1000),
                     (("TRAINING", "BATCH_SIZE"), 1), (("TRAINING", "DENSIFICATION_INTERVAL"), 50),
                     (("TRAINING", "OPACITY_RESET_INTERVAL"), 1000), (("TRAINING", "MORTON_ORDERING_INTERVAL"), 1000),
                     (("TRAINING", "LOSS", "LAMBDA_L1"), .7), (("RENDERER", "SCALE_MODIFIER"), .5),
                     (("TRAINING", "SAMPLER"), "fixed"), (("TRAINING", "NUM_ITERATIONS"), 30000.)]
        for index, (path, value) in enumerate(mutations):
            config = copy.deepcopy(legal)
            parent = config
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            check(f"reject_config_mutation/{index}/"+"/".join(path), lambda c=config: rejected(lambda: prepare.validate_config(0, "conditional_ir", c, base)), value=value)
        check("no_training_runtime_import", lambda: "torch" not in sys.modules and "Framework" not in sys.modules)
        result["complete"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        result["source_sha256_after"] = {p: sha(p) for p in before}
        check("bound_sources_unchanged", lambda: result["source_sha256_after"] == before)
        result["failed_checks"] = [row["name"] for row in result["checks"] if not row["passed"]]
        result["all_passed"] = result["complete"] and "error" not in result and not result["failed_checks"]
        result["artifacts"] = [{"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha(p)}
                               for p in sorted(out.rglob("*")) if p.is_file()]
        (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"complete": result["complete"], "all_passed": result["all_passed"],
                      "checks": len(result["checks"]), "failed_checks": result["failed_checks"]}))
    if "error" in result:
        print(result["error"], file=sys.stderr)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
