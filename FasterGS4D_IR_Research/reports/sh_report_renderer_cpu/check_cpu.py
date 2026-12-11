"""CPU-only synthetic decision rendering; no real quality or checker imports."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPT = ROOT / "analysis_scripts/report_sh_training.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    spec = importlib.util.spec_from_file_location("sh_report_synthetic", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(r, seed):
    required, history = r.names(seed), list(r.PHASE10) if seed == 0 else []
    all_names = required+history
    errors = [.0094, .0093, .0091, .0098, .0102, .0085, .0096, .0095, .0100, .0099, .0108, .0104, .0112]
    rows, summaries, provenance, inputs, views, costs, paired_rows = {}, {}, {}, {}, {}, {}, {}
    candidate = f"val_sh_conditional_ir_s{seed}"
    for index, name in enumerate(all_names):
        row = {"seed": seed, "E": errors[index], "P": 27.6 if name == candidate else 27.5,
               "V": .18 if name == candidate else .2, "SSIM": .87+index*.001, "Alex": .11+index*.002}
        if seed == 1 and name == "val_sh_raw_bridge_rgb_s1":
            row["P"] = 28.
        if name in required:
            rows[name] = row
        summaries[name] = {"frames": 92, "protocol": {"lpips_skipped": False},
                           "full": {"PSNR": row["P"], "LPIPS_VGG": row["V"], "SSIM": row["SSIM"],
                                    "LPIPS_ALEX": row["Alex"], "gradient_MAE": row["E"]*.75},
                           "regions": {region: {"gradient_MAE": row["E"]*factor, "PSNR_pooled": row["P"]-.3,
                                       "MAE": .03+index*.001, "coverage": .2, "gradient_samples": 123456,
                                       "pixels": 706560, "gradient_coverage": .19, "nonempty_frames": 92}
                                       for region, factor in (("dark", 1.1), ("thermal_structure", .9), (r.REGION, 1.))}}
        for filename in ("run.json", "metrics.json", "metrics_per_view.json", "git_lfs_checkpoint.json",
                         "train_process.json", "render_process.json", "evaluate_process.json", "evaluation_receipt.json"):
            path = str(r.ROOT / "reports" / name / filename)
            inputs[path] = r.digest_text("synthetic:"+path)
        path = str(r.ROOT / "reports" / name / "metrics_per_view.json")
        views[name] = {"path": path, "sha256": inputs[path]}
        if name.startswith("val_sh_"):
            proof = {"schema": "sh_training.optimizer_state.v1", "group_steps": {key: 30000 for key in
                     (*r.GROUPS, *(("thermal_dc",) if "_rgb_" not in name else ()))},
                     "parameter_aliases_valid": True, "parameters_and_moments_finite": True,
                     "gaussians_before_cleanup": 1490000+index*1000}
            provenance[name] = {"actual_processes_verified": True, "completion": proof,
                                "initialization": {"root_from_dataset": True, "synthetic": True}, "checkpoint": {"synthetic": True}}
            costs[name] = {"seconds_including_preload_and_save": 1800.+index*43,
                           "wall_time_scope": "SYNTHETIC current training process segment", "wall_time_covers_full_training": index != 3,
                           "peak_allocated_gib": 6.5+index*.1, "peak_reserved_gib": 7.+index*.1,
                           "gaussians": 1450000+index*1000, "checkpoint": {"bytes": 300000000+index*1000000},
                           "final_recovery": {"next_iteration": 30000, "optimizer_validation": copy.deepcopy(proof)}}
        else:
            provenance[name] = {"scope": "SYNTHETIC historical provenance; incomplete launch evidence",
                                "legacy_ir_seed0_incomplete_launch_provenance": name == "val_ir_s0"}
        reference = errors[7]
        difference = row["E"]-reference
        improvement = 100*(reference-row["E"])/reference
        paired_rows[name] = {"primary_comparison": {"gradient_MAE": row["E"], "reference_gradient_MAE": reference,
                            "ci95_gradient_MAE": [row["E"]-.0002, row["E"]+.0003],
                            "difference_run_minus_reference": difference, "ci95_difference_run_minus_reference": [difference-.0003, difference+.0003],
                            "improvement_percent": improvement, "ci95_improvement_percent": [improvement-2., improvement+2.],
                            "valid_repetitions": 2000}}
    primary = [f"val_ir_s{seed}", f"val_uniform_s{seed}"]+[f"val_sh_{arm}_s{seed}" for arm in
               ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "conditional_rgb", "conditional_wrongtime")]
    guarded = [name for name in primary if name != f"val_uniform_s{seed}"]
    gates = []
    # Only artificial fixture construction evaluates these formulas. The report
    # module itself consumes stored flags without recalculating quality gates.
    for metric, refs in (("E", primary), ("P", guarded), ("V", guarded)):
        for name in refs:
            c, ref = rows[candidate][metric], rows[name][metric]
            difference = c-ref
            passed = c < ref if metric == "E" else difference >= -.1 if metric == "P" else difference <= 0
            gates.append({"id": metric+"/"+name, "metric": metric, "reference": name, "candidate_value": c,
                          "reference_value": ref, "difference": difference, "passed": passed,
                          "criterion": "candidate < reference" if metric == "E" else "candidate - reference >= -0.1 dB" if metric == "P" else "candidate - reference <= 0"})
    scalar = {"schema": "sh.scalar_decision.draft.v1", "seed": seed, "candidate": candidate, "required_names": required,
              "primary_references": primary, "guarded_references": guarded, "scalars": copy.deepcopy(rows),
              "gates": gates, "passed_count": sum(g["passed"] for g in gates), "accepted": all(g["passed"] for g in gates)}
    interaction_rows = {}
    for key, coefficients in r.expressions(seed).items():
        point = sum(rows[name]["E"]*coefficient for name, coefficient in coefficients.items())
        interaction_rows[key] = {"coefficients": coefficients, "point": point, "percentile95": [point-.0004, point+.0004]}
    checker_sha, metadata_sha = r.sha(r.CHECKER), r.digest_text("synthetic-metadata")
    inputs[str(r.CHECKER)], inputs[str(r.METADATA)] = checker_sha, metadata_sha
    return {"schema": "sh_training.decision.v1", "_synthetic_fixture": True, "stage": f"seed{seed}",
            "status": "eligible" if scalar["accepted"] else "rejected", "rejection_scope": None if scalar["accepted"] else "quality",
            "candidate_quality_gates_evaluated": True, "all_nineteen_passed": scalar["accepted"], "all_inputs_unchanged_after_check": True,
            "official_test_eligibility": False, "overall_method_success_claimed": False, "DTG_win_claimed": False,
            "required_runs": required, "historical_phase10_names": history, "phase10_seed1": "not available; seed0 rows are never copied into seed1",
            "unrounded_metrics": rows, "scalar_decision": scalar, "full_metric_summaries": summaries,
            "per_view_artifacts": views, "provenance": provenance, "actual_png_audits": {name: {"synthetic": True} for name in all_names},
            "cost_reports": costs, "interactions": {"expressions": interaction_rows, "block_size": 4, "repetitions": 2000,
                        "seed": 20261114, "valid_repetitions": 2000, "zero_sample_repetitions": 0, "shared_indices_for_all_expressions": True},
            "paired_comparison": {"reference": f"val_ir_s{seed}", "frames": 92, "input_validation": {"passed": True},
                        "bootstrap_protocol": {"block_size_evaluated_frames": 4, "repetitions": 2000, "seed": 20261114},
                        "runs": paired_rows, "warnings": []},
            "limitations": ["SYNTHETIC historical provenance limitation", "SYNTHETIC same-scene / joint-forward-backward limitation"],
            "next_stage": "SYNTHETIC ONLY — no real training authorization",
            "checker_sha256": checker_sha, "metadata_sha256": metadata_sha, "input_sha256": inputs,
            "source_sha256_before": {str(r.CHECKER): checker_sha}, "source_sha256_after": {str(r.CHECKER): checker_sha}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(HERE) or out == HERE:
        raise ValueError("Fresh CPU output required")
    out.mkdir(parents=True)
    paths = [SCRIPT, Path(__file__).resolve(), HERE / "README_zh.md"]
    before = {str(p): sha(p) for p in paths}
    result = {"schema": "sh_report_renderer.cpu.v1", "complete": False, "all_passed": False,
              "synthetic_only": True, "real_quality_read": False, "gpu_used": False,
              "source_sha256_before": before, "checks": [], "renders": []}
    def check(name, condition):
        result["checks"].append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)
    def reject(value, synthetic=True):
        try:
            renderer.validate(value, synthetic)
        except (ValueError, KeyError, TypeError):
            return True
        return False
    try:
        renderer = load()
        from PIL import Image, ImageStat
        data = fixture(renderer, 0)
        for seed in (0, 1):
            value = fixture(renderer, seed)
            path = out / f"SYNTHETIC_seed{seed}_decision.json"
            path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            report_dir = out / f"SYNTHETIC_seed{seed}_report"
            manifest = renderer.render(path, sha(path), report_dir, synthetic=True)
            result["renders"].append({"seed": seed, "report": str(report_dir), "manifest_sha256": sha(report_dir / "manifest.json")})
            text = (report_dir / "report.md").read_text(encoding="utf-8")
            check(f"seed{seed}/state_and_all_models", value["status"] in text and all(n in text for n in value["required_runs"])
                  and manifest["decision_status"] == value["status"] and manifest["gates_recomputed"] is False)
            check(f"seed{seed}/all_gates_interactions", all(g["id"] in text for g in value["scalar_decision"]["gates"])
                  and all(key in text and str(item["point"]) in text and renderer.ci(item["percentile95"]) in text
                          for key, item in value["interactions"]["expressions"].items()))
            check(f"seed{seed}/synthetic_source_exact", "SYNTHETIC" in text and (report_dir / "decision_source.json").read_bytes() == path.read_bytes())
            with Image.open(report_dir / "metrics.png") as img:
                check(f"seed{seed}/png_dimensions_nonblank", img.width >= 2000 and img.height >= 1000 and max(ImageStat.Stat(img.convert("RGB")).stddev) > 10)
            svg = (report_dir / "metrics.svg").read_text(encoding="utf-8")
            check(f"seed{seed}/svg_and_status", "SYNTHETIC" in svg and value["status"] in svg and "Historical uniform" in svg)
            check(f"seed{seed}/history_scope", all(n in text for n in renderer.PHASE10) if seed == 0 else
                  "seed1没有Phase10历史三组" in text and not any(n in text for n in renderer.PHASE10))
        mutations = [(("status",), "pending"), (("status",), "technical_rejected"),
                     (("candidate_quality_gates_evaluated",), False), (("all_inputs_unchanged_after_check",), False),
                     (("source_sha256_after",), {}), (("scalar_decision", "candidate"), "val_sh_conditional_rgb_s0"),
                     (("unrounded_metrics", "val_ir_s0", "seed"), 1),
                     (("provenance", "val_sh_native_ir_s0", "completion", "group_steps", "spatial_means"), 29999),
                     (("interactions", "expressions", "D_rgb", "coefficients"), {}),
                     (("input_sha256",), {})]
        for keys, replacement in mutations:
            changed = copy.deepcopy(data)
            obj = changed
            for key in keys[:-1]:
                obj = obj[key]
            obj[keys[-1]] = replacement
            check("reject/"+"/".join(keys), reject(changed))
        for field, key in (("full_metric_summaries", "val_sh_raw_bridge_wrongtime_s0"),
                           ("cost_reports", "val_sh_native_ir_s0"), ("provenance", "val_sh_conditional_ir_s0")):
            changed = copy.deepcopy(data)
            del changed[field][key]
            check("reject_missing/"+field, reject(changed))
        changed = copy.deepcopy(data)
        changed["scalar_decision"]["gates"].pop()
        check("reject_missing_gate", reject(changed))
        changed = copy.deepcopy(data)
        changed["interactions"]["expressions"].pop("D_ir")
        check("reject_missing_interaction", reject(changed))
        check("reject_synthetic_as_real", reject(data, False))
        changed = copy.deepcopy(data)
        changed["_synthetic_fixture"] = False
        check("reject_real_as_synthetic", reject(changed, True))
        changed = copy.deepcopy(data)
        changed["interactions"]["expressions"]["D_ir"]["percentile95"] = None
        check("missing_CI_explicit_not_zero", "N/A（无有效区间）" in renderer.markdown(changed, True))
        check("no_torch_or_checker_import", "torch" not in sys.modules and "check_sh_training_results" not in sys.modules)
        result["complete"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        result["source_sha256_after"] = {str(p): sha(p) for p in paths}
        result["all_passed"] = result["complete"] and before == result["source_sha256_after"] and all(row["passed"] for row in result["checks"])
        (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"complete": result["complete"], "all_passed": result["all_passed"], "checks": len(result["checks"]), "renders": result["renders"]}))
    if "error" in result:
        print(result["error"], file=sys.stderr)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
