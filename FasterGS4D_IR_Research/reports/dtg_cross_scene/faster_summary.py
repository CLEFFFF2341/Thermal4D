"""Summarize independently scored FasterGS4D+IR scenes and the approved measured DTG controls."""
import gzip
import json
from pathlib import Path, PureWindowsPath
import statistics

from deployment.generalization_faster import digest, read, save
from reports.dtg_cross_scene.evaluate_suite import PSNR, EDGE
from reports.dtg_cross_scene.suite import SCENES

HERE = Path(__file__).resolve().parent
STAGES = ("base", "refined")


def check(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def validate_four(scene, scores):
    folder = HERE / scene
    comparison = read(folder / "comparison.json")
    check(comparison["scene"] == scene and comparison["geometry_sha256"] == scores["geometry_sha256"]
          and comparison["metric_source_sha256"] == scores["metric_source_sha256"]
          and comparison["times"]["faster"] == scores["times"], f"{scene} comparison protocol")
    predictions = {PureWindowsPath(k).as_posix(): v for k, v in comparison["prediction_sha256"].items()}
    check(all(predictions[k] == v for k, v in scores["prediction_sha256"].items()), f"{scene} native archives")
    four_rows = folder / "rows.json.gz"
    check(digest(four_rows) == comparison["rows_sha256"], four_rows)
    reference = json.loads(gzip.decompress(four_rows.read_bytes()))
    independent = json.loads(gzip.decompress((folder / "faster/metric_rows.json.gz").read_bytes()))
    for split, rows in independent.items():
        for direct, four in zip(rows, reference[split], strict=True):
            check(all(value == four[key] for key, value in direct.items()), (scene, split, direct["index"]))
        for cam, group in scores["splits"][split].items():
            against = comparison["splits"][split][cam]
            check(all(group[k] == against[k] for k in ("frames", "mask_fraction", "gradient_samples")), cam)
            check(all(against["models"][k] == v for k, v in group["models"].items()), cam)
    return comparison


def average(values):
    eligible = [v for v in values if v is not None]
    return statistics.mean(eligible) if eligible else None


def number(value, digits):
    return "无有效样本" if value is None else f"{value:.{digits}f}"


def time_cell(times):
    lo, hi = times.get("cumulative_all_attempts_bounds", [times["cumulative_all_attempts"]]*2)
    return f"{lo/60:.2f}–{hi/60:.2f}" if lo != hi else f"{lo/60:.2f}"


def summary(partial=False):
    approved_dtg = read(HERE / "execution_scope.json")["dtg_scenes"]
    check(isinstance(approved_dtg, list) and all(scene in SCENES for scene in approved_dtg)
          and len(approved_dtg) == len(set(approved_dtg)), "Invalid DTG comparison scenes in execution_scope.json")
    completed, four, records, sensitivity = {}, {}, {}, []
    for scene in SCENES:
        metrics = HERE / scene / "faster/metrics.json"
        if not metrics.is_file():
            continue
        record = read(metrics)
        rows = metrics.with_name("metric_rows.json.gz")
        geo = HERE / "geometry" / scene / "ready.json"
        check(record["scene"] == scene and record["status"] == "complete" and digest(rows) == record["rows_sha256"]
              and digest(geo) == record["geometry_sha256"], scene)
        for stem, signature in record["receipt_sha256"].items():
            check(digest(metrics.with_name(stem + ".json")) == signature, (scene, stem))
        completed[scene] = record
        if "sensitivity" in read(geo).get("geometry_quality", "").lower():
            sensitivity.append(scene)
        records[scene] = {"faster_metrics_sha256": digest(metrics)}
        comparison = HERE / scene / "comparison.json"
        if scene in approved_dtg and comparison.is_file():
            four[scene] = validate_four(scene, record)
            records[scene]["four_model_comparison_sha256"] = digest(comparison)
    check(completed, "No completed FasterGS4D+IR scenes")
    missing = [s for s in SCENES if s not in completed]
    missing_dtg = [s for s in approved_dtg if s not in four]
    if not partial:
        check(not missing and not missing_dtg, f"Missing Faster scenes {missing}; missing approved DTG comparisons {missing_dtg}")
    groups = {s: r["splits"]["test"]["all"] for s, r in completed.items()}
    macro = {stage: {m: average(g["models"]["faster_"+stage][m] for g in groups.values())
                     for m in (PSNR, EDGE)} for stage in STAGES}
    eligible = sum(group["gradient_samples"] > 0 for group in groups.values())
    counts = {}
    for metric in (PSNR, EDGE):
        diffs = [g["models"]["faster_refined"][metric] - g["models"]["faster_base"][metric]
                 for g in groups.values() if g["models"]["faster_base"][metric] is not None]
        counts[metric] = dict(improved=sum(d > 0 if metric == PSNR else d < 0 for d in diffs), scenes=len(diffs),
                              mean_refined_minus_base=average(diffs))
    measured = {}
    for scene, comp in four.items():
        all_test = comp["splits"]["test"]["all"]
        measured[scene] = dict(models=all_test["models"], times=comp["times"], differences={
            k: all_test["differences"][k] for k in ("faster_minus_dtg_30k", "faster_minus_dtg_refined")})
    duration_keys = ("train", "polish", "cumulative", "train_all_attempts", "cumulative_all_attempts")
    totals = {k:sum(r["times"][k] for r in completed.values()) for k in duration_keys}
    main = f"已完成 {len(completed)}/{len(SCENES)} 个场景，共 {sum(g['frames'] for g in groups.values()):,} 张官方留出帧。"
    lines = ["# FasterGS4D＋IR 在 DTG 其余场景上的验证", "", main +
             "各场单独用种子 0 从校准后的相机和稀疏点云开始，使用红外权重 0.1 训练 30,000 步。"
             "随后只用训练 RGB 更新高斯中心三轮。指标取自两版模型在同一官方留出集上的 320×240 原生渲染。", ""]
    if missing:
        lines.extend(["待完成 FasterGS4D＋IR 的场景为 " + "、".join(missing) + "。", ""])
    lines.extend(["## FasterGS4D＋IR 留出集成绩", "",
                  "| 场景 | 留出帧 | 有效梯度样本 | 初训 PSNR（dB） | 精修 PSNR（dB） | 初训暗部热边缘误差 | 精修暗部热边缘误差 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for scene, group in groups.items():
        cells = [number(group["models"]["faster_"+stage][m], 4 if m == PSNR else 7) for m in (PSNR, EDGE) for stage in STAGES]
        lines.append("| " + " | ".join([f"[{scene}]({scene}/faster/metrics.json)", str(group["frames"]),
                                          f"{group['gradient_samples']:,}", *cells]) + " |")
    means = [number(macro[stage][m], 4 if m == PSNR else 7) for m in (PSNR, EDGE) for stage in STAGES]
    lines.append("| 场景等权平均 | — | — | " + " | ".join(means) + " |")
    lines.extend(["", "全图 PSNR 按帧平均，越高越好。暗部热边缘误差按掩码内有效 RGB 梯度样本汇总，越低越好。"
                  f"暗部热边缘宏平均覆盖 {eligible} 个有样本的场景。三轮精修后，"
                  f"{counts[PSNR]['improved']}/{counts[PSNR]['scenes']} 场的全图 PSNR 上升，"
                  f"{counts[EDGE]['improved']}/{eligible} 场的暗部热边缘误差下降。", "",
                  "## FasterGS4D＋IR 耗时（分钟）", "",
                  "| 场景 | 3 万步初训 | 三轮精修及导出 | 精修后累计 | 含全部初训尝试及精修 |",
                  "|---|---:|---:|---:|---:|"])
    for scene, timing in [*((s, r["times"]) for s, r in completed.items()), ("各场合计", totals)]:
        cells = [number(timing[k]/60, 2) for k in ("train", "polish", "cumulative")]
        lines.append("| " + " | ".join([scene, *cells, time_cell(timing)]) + " |")
    lines.extend(["", "初训用时包含数据加载和模型存盘，累计用时加上三轮精修及导出。末列含启动开销和失败尝试。"
                  "共用几何准备、渲染评分及排队用时另计。", "", "## 同场实测的 DTG 对照", "",
                  f"{len(measured)} 个场景已有四组原生实测结果。下表的差值均为 FasterGS4D＋IR 减去同阶段 DTG。", "",
                  "| 场景 | 阶段 | DTG PSNR（dB） | PSNR 差（dB） | DTG 暗部热边缘误差 | 边缘误差差值 | DTG 该阶段累计（分） | Faster＋IR 该阶段累计（分） |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for scene, data in measured.items():
        for stage, label, contrast, time_key in (("base", "初训", "faster_minus_dtg_30k", "train"),
                                                 ("refined", "精修", "faster_minus_dtg_refined", "cumulative")):
            dtg, diff = data["models"]["dtg_"+stage], data["differences"][contrast]
            cells = [number(dtg[PSNR], 4), number(diff[PSNR]["difference"], 4),
                     number(dtg[EDGE], 7), number(diff[EDGE]["difference"], 7),
                     number(data["times"]["dtg"][time_key]/60, 2), number(data["times"]["faster"][time_key]/60, 2)]
            lines.append("| " + " | ".join([f"[{scene}]({scene}/comparison.json)", label, *cells]) + " |")
    for scene, data in measured.items():
        if "cumulative_all_attempts_bounds" in data["times"]["dtg"]:
            cert = HERE / scene / "dtg/pause_timing.json"
            pause = read(cert) if cert.is_file() else {}
            if pause.get("stage") == "train":
                low, high = data["times"]["dtg"]["cumulative_all_attempts_bounds"]
                lines.extend(["", f"{scene} 的 DTG 初训已扣除用户暂停的 {pause['pause_seconds']:.3f} 秒。"
                              f"计入全部尝试及精修后累计为 {low/60:.4f} 至 {high/60:.4f} 分钟，"
                              f"上下界沿用[暂停计时记录]({scene}/dtg/pause_timing.json)。", ""])
            else:
                lines.extend(["", f"{scene} 的 DTG 训练曾中断。计入全部尝试及精修后累计为 "
                              f"{time_cell(data['times']['dtg'])} 分钟，区间由中断前最后日志和主机重启时间确定。", ""])
    if missing_dtg:
        lines.extend(["", "完整四组实测对照尚待 " + "、".join(missing_dtg) + "。"])
    if sensitivity:
        lines.extend(["", "以下场景的训练相机配准触发了预设的几何敏感标记：" + "、".join(sensitivity) + "。"])
    lines.extend(["", "PourHotWater 的独立对照另见[此前的实测报告](../pourhotwater_sfm_dtg/RESULTS_zh.md)。"])
    save(HERE / "faster_summary.json", dict(status="partial" if missing or missing_dtg else "complete",
         expected=list(SCENES), completed=list(completed), pending=missing, approved_dtg=approved_dtg,
         measured_dtg=measured, pending_dtg=missing_dtg, results={s:dict(test=g,times_seconds=completed[s]["times"])
         for s,g in groups.items()}, scene_equal_weight_macro=macro, edge_eligible_scenes=eligible,
         refinement_gains=counts, totals_seconds=totals, geometry_sensitivity=sensitivity, receipts=records,
         summary_source_sha256=digest(__file__)))
    target = HERE / "FASTER_RESULTS_zh.md"
    temporary = target.with_suffix(".tmp")
    temporary.write_text("\n".join(lines)+"\n", encoding="utf8")
    temporary.replace(target)
