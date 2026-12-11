"""Render a complete frozen SH decision; never evaluate runs or change gates.

The sole data input is one SHA-bound decision JSON. Source-file SHA is checked
for real reports, but referenced model/metric/image artifacts are not reopened.
Only eligible or quality-rejected complete matrices are renderable. Synthetic
fixtures require a separate flag and remain visibly marked in every output.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "deployment/check_sh_training_results.py"
METADATA = ROOT / "reports/sh_training_metadata.json"
TEST_ROOT = ROOT / "reports/sh_report_renderer_cpu"
ARMS = ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "raw_bridge_wrongtime",
        "conditional_rgb", "conditional_ir", "conditional_wrongtime")
PHASE10 = tuple("val_shape_raw_"+arm+"_s0" for arm in ("rgb", "ir", "wrongtime"))
FIELDS = ("E", "P", "V", "SSIM", "Alex")
REGION = "dark_thermal_structure"
GROUPS = ("spatial_means", "temporal_means", "spatial_scales", "temporal_scales",
          "left_isoclinic_rotations", "right_isoclinic_rotations", "opacities",
          "sh_coefficients_0", "sh_coefficients_rest")
LABELS = ("Native + IR", "Raw bridge + RGB", "Raw bridge + IR", "Raw bridge + wrong IR",
          "Conditional + RGB", "Conditional + IR [candidate]", "Conditional + wrong IR",
          "Historical IR", "Historical uniform", "Historical RGB")
LIMITATIONS = (
    "新增native控制只覆盖正确IR列；历史RGB/错配不能补成同一发布版本缺失的析因单元。",
    "条件方向的前向读出与完整颜色反向链联合检验；没有detach方向控制，不能单独归因于新增颜色到几何梯度。",
    "这是通用RGB表示假设；正交互或通过19项也不证明IR专属机制、真实几何或因果梯度链。",
    "相同迭代数、分辨率和高斯上限不等于相同N轨迹、实际容量积分、随机数消耗或计算成本。",
    "旧IR seed0缺少完整历史launch来源证据；当前工件字节绑定不能补足当时证据。",
    "同场景、长期复用的92帧留出集；不是未见测试或跨场景泛化，也不构成DTG胜出。",
    "块区间只描述固定模型在该序列上的采样不确定性；不是训练seed区间，不新增显著性门槛。",
    "桌面GPU共享负载及各臂高斯轨迹不同，墙钟和显存只作本次成本记录，不作算法速度排名。",
)


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def names(seed):
    return [f"val_sh_{arm}_s{seed}" for arm in ARMS] + [f"val_{arm}_s{seed}" for arm in ("ir", "uniform", "rgb")]


def expressions(seed):
    name = lambda arm: f"val_sh_{arm}_s{seed}"
    rows = {"D_"+m: {name("raw_bridge_"+m): 1, name("conditional_"+m): -1} for m in ("rgb", "ir", "wrongtime")}
    for mode in ("raw_bridge", "conditional"):
        rows["I_"+mode] = {name(mode+"_rgb"): 1, name(mode+"_ir"): -1}
        rows["J_"+mode] = {name(mode+"_wrongtime"): 1, name(mode+"_ir"): -1}
    for key, other in (("I_conditional_minus_I_raw_bridge", "rgb"), ("J_conditional_minus_J_raw_bridge", "wrongtime")):
        rows[key] = {name("conditional_"+other): 1, name("conditional_ir"): -1,
                     name("raw_bridge_"+other): -1, name("raw_bridge_ir"): 1}
    rows["bridge_ir_minus_native_ir"] = {name("raw_bridge_ir"): 1, name("native_ir"): -1}
    return rows


def interval(value):
    return value is None or (isinstance(value, list) and len(value) == 2 and all(number(x) for x in value) and value[0] <= value[1])


def validate(data, synthetic=False):
    """Validate serialized completeness/provenance claims, not quality formulas."""
    require(data.get("schema") == "sh_training.decision.v1" and data.get("stage") in ("seed0", "seed1"), "Not a formal SH decision schema/stage")
    require(data.get("_synthetic_fixture", False) is synthetic, "Synthetic/real mode mismatch")
    require(data.get("status") in ("eligible", "rejected") and data.get("candidate_quality_gates_evaluated") is True
            and data.get("all_inputs_unchanged_after_check") is True, "Incomplete, pending, technical, or source-unverified decision cannot produce a matrix report")
    require(data.get("rejection_scope") == (None if data["status"] == "eligible" else "quality"), "Quality/technical status mismatch")
    require(not data.get("DTG_win_claimed") and not data.get("overall_method_success_claimed")
            and not data.get("official_test_eligibility"), "Unexpected broader success claim")
    seed = int(data["stage"][-1])
    required, history = names(seed), list(PHASE10) if seed == 0 else []
    require(data["required_runs"] == required and data["historical_phase10_names"] == history, "Incomplete or reordered registered matrix/history")
    all_names = required+history
    for field in ("full_metric_summaries", "per_view_artifacts", "provenance", "actual_png_audits"):
        require(set(data[field]) == set(all_names), "Missing or unexpected models in "+field)
    require(set(data["unrounded_metrics"]) == set(required), "Missing, extra, or mixed-seed scalar rows")
    primary = [f"val_ir_s{seed}", f"val_uniform_s{seed}"] + [f"val_sh_{arm}_s{seed}" for arm in
               ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "conditional_rgb", "conditional_wrongtime")]
    guarded = [name for name in primary if name != f"val_uniform_s{seed}"]
    scalar = data["scalar_decision"]
    require(scalar["seed"] == seed and scalar["candidate"] == f"val_sh_conditional_ir_s{seed}"
            and scalar["required_names"] == required and scalar["primary_references"] == primary
            and scalar["guarded_references"] == guarded and scalar["scalars"] == data["unrounded_metrics"], "Scalar identity/reference set differs")
    expected_ids = [metric+"/"+ref for metric, refs in (("E", primary), ("P", guarded), ("V", guarded)) for ref in refs]
    require([g["id"] for g in scalar["gates"]] == expected_ids, "Not the fixed complete 19 gates")
    for gate in scalar["gates"]:
        require(type(gate["passed"]) is bool and all(number(gate[key]) for key in ("candidate_value", "reference_value", "difference")), "Invalid serialized gate")
        require(gate["id"] == gate["metric"]+"/"+gate["reference"]
                and gate["candidate_value"] == data["unrounded_metrics"][scalar["candidate"]][gate["metric"]]
                and gate["reference_value"] == data["unrounded_metrics"][gate["reference"]][gate["metric"]], "Gate values do not match original scalars")
    count = sum(g["passed"] for g in scalar["gates"])
    require(type(scalar["passed_count"]) is int and scalar["passed_count"] == count
            and scalar["accepted"] is (count == 19) and data["all_nineteen_passed"] is scalar["accepted"]
            and (data["status"] == "eligible") == scalar["accepted"], "Decision status contradicts its recorded gate flags")
    inputs, before, after = data["input_sha256"], data["source_sha256_before"], data["source_sha256_after"]
    require(inputs and before and before == after and all(valid_sha(x) for x in inputs.values())
            and all(valid_sha(x) for x in before.values()), "Missing/changed source bindings")
    require(valid_sha(data["checker_sha256"]) and valid_sha(data["metadata_sha256"])
            and inputs.get(str(CHECKER)) == before.get(str(CHECKER)) == data["checker_sha256"]
            and inputs.get(str(METADATA)) == data["metadata_sha256"], "Checker/metadata provenance absent")
    if not synthetic:
        require(sha(CHECKER) == data["checker_sha256"], "Decision was not produced for the current frozen checker bytes")
    for name in all_names:
        summary = data["full_metric_summaries"][name]
        require(summary["frames"] == 92 and summary["protocol"]["lpips_skipped"] is False, "Incomplete metric summary")
        values = {"E": summary["regions"][REGION]["gradient_MAE"], "P": summary["full"]["PSNR"],
                  "V": summary["full"]["LPIPS_VGG"], "SSIM": summary["full"]["SSIM"], "Alex": summary["full"]["LPIPS_ALEX"]}
        require(all(number(v) for v in values.values()), "Nonfinite scalar data")
        if name in required:
            row = data["unrounded_metrics"][name]
            require(type(row["seed"]) is int and row["seed"] == seed and all(row[k] == v for k, v in values.items()), "Summary/scalar/seed mismatch")
        for filename in ("run.json", "metrics.json", "metrics_per_view.json", "git_lfs_checkpoint.json"):
            require(str(ROOT / "reports" / name / filename) in inputs, "Missing bound report artifact")
        view = data["per_view_artifacts"][name]
        require(view["path"] == str(ROOT / "reports" / name / "metrics_per_view.json") and inputs[view["path"]] == view["sha256"], "Unbound per-view artifact")
        if name.startswith("val_sh_"):
            provenance = data["provenance"][name]
            proof = provenance["completion"]
            groups = set(GROUPS) | (set() if "_rgb_" in name else {"thermal_dc"})
            require(provenance["actual_processes_verified"] is True and provenance["initialization"]["root_from_dataset"] is True
                    and proof["parameter_aliases_valid"] is True and proof["parameters_and_moments_finite"] is True
                    and set(proof["group_steps"]) == groups and all(type(x) is int and x == 30000 for x in proof["group_steps"].values()), "Incomplete verified training provenance")
            for filename in ("train_process.json", "render_process.json", "evaluate_process.json", "evaluation_receipt.json"):
                require(str(ROOT / "reports" / name / filename) in inputs, "Missing bound actual process evidence")
    require(set(data["cost_reports"]) == set(required[:7]), "Missing cost rows")
    interaction = data["interactions"]
    require(interaction["block_size"] == 4 and interaction["repetitions"] == 2000 and interaction["seed"] == 20261114
            and interaction["shared_indices_for_all_expressions"] is True and set(interaction["expressions"]) == set(expressions(seed)), "Changed/missing interaction definitions")
    for key, coefficients in expressions(seed).items():
        row = interaction["expressions"][key]
        require(row["coefficients"] == coefficients and number(row["point"]) and interval(row["percentile95"]), "Invalid interaction/CI: "+key)
    paired = data["paired_comparison"]
    require(paired["reference"] == f"val_ir_s{seed}" and paired["frames"] == 92 and paired["input_validation"]["passed"] is True
            and set(paired["runs"]) == set(all_names), "Incomplete paired comparisons")
    require(paired["bootstrap_protocol"]["block_size_evaluated_frames"] == 4
            and paired["bootstrap_protocol"]["repetitions"] == 2000 and paired["bootstrap_protocol"]["seed"] == 20261114, "Changed paired CI protocol")
    for name in all_names:
        comparison = paired["runs"][name]["primary_comparison"]
        require(number(comparison["gradient_MAE"]) and interval(comparison["ci95_gradient_MAE"])
                and interval(comparison["ci95_difference_run_minus_reference"])
                and interval(comparison["ci95_improvement_percent"]), "Missing paired CI fields")
    return seed, required, history


def cell(value):
    if value is None:
        return "N/A（未提供）"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return ["| "+" | ".join(headers)+" |", "|"+"|".join("---" for _ in headers)+"|"] + ["| "+" | ".join(cell(v) for v in row)+" |" for row in rows]


def ci(value):
    return "N/A（无有效区间）" if value is None else "["+", ".join(str(x) for x in value)+"]"


def markdown(data, synthetic):
    seed, required, history = validate(data, synthetic)
    scalar, summaries = data["scalar_decision"], data["full_metric_summaries"]
    mark = "SYNTHETIC — 合成示例，非实验结果\n\n" if synthetic else ""
    lines = ["# "+("SYNTHETIC · " if synthetic else "")+f"条件位置SH七臂报告 · seed{seed}", "", mark.rstrip(),
             f"**原decision状态：{data['status']}；19项通过 {scalar['passed_count']}/19。唯一候选：{scalar['candidate']}。**", "",
             "本报告仅呈现已完成decision，保留其通过/拒绝状态；没有重算判定、选择其他候选或新增门槛。", "",
             "主E为暗区∩热结构ROI上RGB残差的前向x/y梯度绝对误差，按有效通道边充分统计池化；归一化RGB单位，越低越好。PSNR单位dB，越高越好；LPIPS-VGG/Alex越低越好，SSIM越高越好。", "",
             "表格保留JSON数值的往返表示；图中仅显示格式化标签，不参与判定。", "",
             "## 七新臂和匹配seed的三项历史参考", ""]
    lines += table(["运行", "角色", "E ↓", "PSNR dB ↑", "VGG ↓", "SSIM ↑", "Alex ↓", "全图gradient MAE ↓"],
                   [[name, LABELS[i], *[data["unrounded_metrics"][name][key] for key in FIELDS], summaries[name]["full"].get("gradient_MAE")]
                    for i, name in enumerate(required)])
    lines += ["", "![完整E、PSNR与VGG对比](metrics.png)", "", "[PNG](metrics.png) · [SVG](metrics.svg)", "",
              "图中顺序固定为七新臂再列匹配seed历史IR/uniform/RGB；虚线为匹配历史IR。E横线为输入decision已有95%块区间。颜色区分方法，不编码成功或失败。", "",
              "## 全部19项原始门槛", ""]
    lines += table(["门槛ID", "候选原值", "参考原值", "原差值 C−R", "登记条件", "原通过状态"],
                   [[g["id"], g["candidate_value"], g["reference_value"], g["difference"], g["criterion"], g["passed"]] for g in scalar["gates"]])
    lines += ["", "raw_bridge_wrongtime及旧RGB完整报告，但不加入门槛；旧uniform只参与E门槛。", "",
              "## 全部预定义交互及差中差", "", "B=raw_bridge，C=conditional，wrong=wrongtime。以下均为E的绝对差，不相减百分比；所有正/负值及跨零区间完整保留。", "",
              "D_m=E(B_m)−E(C_m)，正值表示该监督列条件方向误差更低。I_A=E(A_RGB)−E(A_IR)，J_A=E(A_wrong)−E(A_IR)，正值分别表示IR增益、正确配对优势。", "",
              "I_C−I_B=D_IR−D_RGB；J_C−J_B=D_IR−D_wrong。bridge_ir_minus_native_ir=E(B_IR)−E(native_IR)，该项正值表示桥接误差更高。", ""]
    lines += table(["预定义量", "原点估计（E单位）", "原95%块区间", "完整系数"],
                   [[key, data["interactions"]["expressions"][key]["point"], ci(data["interactions"]["expressions"][key]["percentile95"]), coefficients]
                    for key, coefficients in expressions(seed).items()])
    it = data["interactions"]
    lines += ["", f"块长={it['block_size']}个评估帧；重采样={it['repetitions']}；固定seed={it['seed']}；有效次数={it['valid_repetitions']}，空ROI抽样次数={it['zero_sample_repetitions']}。同一差值/差中差共享块索引，每次先池化再计算。本报告不重采样。", "",
              "## 相对匹配历史IR的完整配对结果", ""]
    def paired_rows(selected):
        rows = []
        for name in selected:
            row = data["paired_comparison"]["runs"][name]["primary_comparison"]
            rows.append([name, row["difference_run_minus_reference"], ci(row["ci95_difference_run_minus_reference"]),
                         row["improvement_percent"], ci(row["ci95_improvement_percent"]), row["valid_repetitions"]])
        return rows
    paired_headers = ["运行", "E(run)−E(old IR)", "95%区间", "相对误差降低 %（正更好）", "95%区间 %", "有效次数"]
    lines += table(paired_headers, paired_rows(required))
    for warning in data["paired_comparison"].get("warnings", []):
        lines += ["", "原比较警告："+cell(warning)]
    lines += ["", "## 七新臂成本", "", "时间只按输入字段原范围报告；恢复运行若仅记录当前段，不将其冒称全程墙钟。GiB为2^30字节。旧三项参考成本不在decision中，未补造。", ""]
    cost_rows = []
    for name in required[:7]:
        row = data["cost_reports"][name]
        proof = (row.get("final_recovery") or {}).get("optimizer_validation", {})
        cost_rows.append([name, row.get("seconds_including_preload_and_save"), row.get("wall_time_covers_full_training"),
                          row.get("peak_allocated_gib"), row.get("peak_reserved_gib"), proof.get("gaussians_before_cleanup"),
                          row.get("gaussians"), (row.get("checkpoint") or {}).get("bytes")])
    lines += table(["运行", "记录时间 s", "覆盖全程？", "峰值allocated GiB", "峰值reserved GiB", "清理前N", "最终N", "final.pt字节"], cost_rows)
    lines += [""] + ["- "+name+"："+cell(data["cost_reports"][name].get("wall_time_scope")) for name in required[:7]]
    lines += ["", "## 全部原区域指标", "", "各区域全部已有字段逐项列出；N/A表示输入未提供，不替换成0。", ""]
    def regions(selected):
        output = []
        region_names = sorted(set().union(*(set(summaries[name]["regions"]) for name in selected)))
        for region in region_names:
            output += ["### "+region, ""]
            columns = sorted(set().union(*(set(summaries[name]["regions"].get(region, {})) for name in selected)))
            output += table(["运行", *columns], [[name, *[summaries[name]["regions"].get(region, {}).get(k) for k in columns]] for name in selected])+[""]
        return output
    lines += regions(required)
    lines += ["## Phase10历史区块（独立列示）", ""]
    if history:
        lines += ["仅seed0三组历史原生RGB/IR/wrongtime；不作为本轮缺失的新native析因单元，也不加入19门槛。", ""]
        lines += table(["历史运行", "E ↓", "PSNR dB ↑", "VGG ↓", "SSIM ↑", "Alex ↓", "全图gradient MAE ↓"],
                       [[name, summaries[name]["regions"][REGION]["gradient_MAE"], *[summaries[name]["full"].get(k) for k in
                         ("PSNR", "LPIPS_VGG", "SSIM", "LPIPS_ALEX", "gradient_MAE")]] for name in history])
        lines += [""] + table(paired_headers, paired_rows(history)) + [""] + regions(history)
    else:
        lines += ["**seed1没有Phase10历史三组；未复制seed0，也未补造。**", "", "原decision说明："+cell(data["phase10_seed1"]), ""]
    lines += ["## 来源和解释边界", "", "数据输入仅为完整decision JSON；本渲染器核其状态、矩阵完整性、来源完成标志和checker SHA，不重新打开模型、metrics、逐帧文件或图片。原工件验证沿用正式checker，不能以本报告替代真实进程凭据。", "",
              "[原decision完整字节副本](decision_source.json) · [输出及输入SHA清单](manifest.json)", "",
              "所有完整指标summary、原逐帧路径/SHA、来源审计、成本细项和判定输入绑定保留在decision副本中。", ""]
    lines += ["- "+item for item in LIMITATIONS]
    lines += ["", "decision原限定（不删改）：", ""] + ["- "+cell(x) for x in data["limitations"]]
    lines += ["", "原后续状态："+cell(data["next_stage"])+"。", ""]
    return "\n".join(lines)


def plot(data, out, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    seed, required, _ = validate(data, synthetic)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    colors = ["#333333", "#0072B2", "#0072B2", "#0072B2", "#D55E00", "#D55E00", "#D55E00", "#777777", "#777777", "#777777"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 7), sharey=True)
    for ax, metric, title in zip(axes, ("E", "P", "V"), ("ROI gradient MAE  (lower is better)", "PSNR / dB  (higher is better)", "LPIPS-VGG  (lower is better)")):
        values = [data["unrounded_metrics"][name][metric] for name in required]
        ax.axvline(data["unrounded_metrics"][f"val_ir_s{seed}"][metric], color="#888888", ls="--", lw=1, zorder=0)
        for index, (name, value, color) in enumerate(zip(required, values, colors)):
            if metric == "E":
                bounds = data["paired_comparison"]["runs"][name]["primary_comparison"]["ci95_gradient_MAE"]
                if bounds is not None:
                    ax.hlines(index, *bounds, color=color, lw=1.6, alpha=.8)
            ax.scatter([value], [index], color=color, marker="D" if index == 5 else "o", s=55 if index == 5 else 35,
                       edgecolors="black" if index == 5 else "none", linewidths=.7, zorder=3)
            ax.annotate(format(value, ".5g"), (value, index), xytext=(6, -12), textcoords="offset points", fontsize=8, color=color)
        ax.set_title(title, fontsize=10.5, pad=12)
        ax.grid(axis="x", alpha=.18)
        ax.axhline(6.5, color="#cccccc", lw=.8)
        ax.margins(x=.28)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[0].set_yticks(range(len(required)), LABELS)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Normalized RGB residual gradient")
    axes[1].set_xlabel("dB")
    axes[2].set_xlabel("LPIPS-VGG")
    title = ("SYNTHETIC — NOT EXPERIMENTAL RESULTS | " if synthetic else "")+f"Seed {seed} | recorded decision: {data['status']} | {data['scalar_decision']['passed_count']}/19 gates"
    fig.suptitle(title, fontsize=13, y=.98)
    fig.legend(handles=[Line2D([0], [0], color="#0072B2", marker="o", lw=0, label="Raw bridge"),
                        Line2D([0], [0], color="#D55E00", marker="o", lw=0, label="Conditional"),
                        Line2D([0], [0], color="#888888", ls="--", label="Matched historical IR reference")],
               loc="lower center", bbox_to_anchor=(.59, .065), ncol=3, frameon=False)
    fig.text(.02, .025, "Fixed row order; no winner selection. ROI intervals: existing paired 4-frame block 95% intervals.\nEligibility is internal screening, not a DTG or cross-scene superiority claim.", fontsize=8)
    fig.subplots_adjust(left=.245, right=.985, top=.88, bottom=.19, wspace=.2)
    fig.savefig(out / "metrics.png", dpi=180)
    fig.savefig(out / "metrics.svg", metadata={"Title": title, "Description": "All ten required runs; unchanged input decision; synthetic fixture" if synthetic else "All ten required runs; unchanged input decision"})
    plt.close(fig)
    return matplotlib.__version__


def render(decision, expected_sha, out, synthetic=False):
    decision, out = Path(decision).resolve(), Path(out).resolve()
    require(sha(decision) == expected_sha, "Decision SHA mismatch")
    data = json.loads(decision.read_text(encoding="utf-8"))
    seed, _, _ = validate(data, synthetic)
    if synthetic:
        require(decision.is_relative_to(TEST_ROOT) and out.is_relative_to(TEST_ROOT), "Synthetic input/output must stay in the CPU fixture directory")
    else:
        require(decision == ROOT / f"reports/sh_training_seed{seed}_decision.json", "Real report requires the canonical formal checker decision")
    require(out.is_relative_to(ROOT / "reports") and not out.exists(), "Fresh report output required")
    out.mkdir(parents=True)
    before = {str(decision): expected_sha, str(Path(__file__).resolve()): sha(__file__)}
    if not synthetic:
        before[str(CHECKER)] = sha(CHECKER)
    (out / "decision_source.json").write_bytes(decision.read_bytes())
    (out / "report.md").write_text(markdown(data, synthetic), encoding="utf-8")
    version = plot(data, out, synthetic)
    after = {path: sha(path) for path in before}
    require(before == after, "Rendering input/source changed")
    manifest = {"schema": "sh_training.report.v1", "synthetic": synthetic, "seed": seed, "decision_status": data["status"],
                "decision_path": str(decision), "decision_sha256": expected_sha, "checker_sha256": data["checker_sha256"],
                "metadata_sha256": data["metadata_sha256"], "gates_recomputed": False, "new_quality_thresholds": False,
                "source_sha256_before": before, "source_sha256_after": after, "matplotlib_version": version,
                "artifacts": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(out.iterdir())]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--decision-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    result = render(args.decision, args.decision_sha256, args.out, args.synthetic)
    print(json.dumps({"out": str(args.out), "synthetic": result["synthetic"], "status": result["decision_status"], "gates_recomputed": False}))


if __name__ == "__main__":
    main()
