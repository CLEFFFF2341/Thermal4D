"""Aggregate the fixed six-scene reference-density experiment and independently sampled source audit."""
from risk import ALL_SCENES, DATA, RISK
from experiment import HERE, ROOT, read, save, sha
import numpy as np


def depict(pair):
    return f"{pair['psnr_db']:.3f} / {pair['dark_thermal_edge_gradient_mae']:.6f}"


def main():
    rows = {}
    for scene in ALL_SCENES:
        fit = read(RISK / f"{scene}_fit.json")
        experiment = read(RISK / f"{scene}.json")
        audit = read(RISK / f"{scene}_source_audit.json")
        assert audit["fit_sha256"] == experiment["fit_sha256"] == sha(RISK / f"{scene}_fit.json")
        rendered = read(DATA / scene / "render.json")
        assert sha(DATA / scene / "render.json") == experiment["render_sha256"] and rendered["target_rgb_and_ir_labels_read"] == 0
        compare = ROOT / (f"reports/dtg_cross_scene/{scene}/comparison.json" if scene != "PourHotWater"
                         else "reports/pourhotwater_sfm_dtg/comparison.json")
        native = read(compare)["splits"]
        row = {"native_train_minus_test_psnr_db": {m: native["train"]["all"]["models"][m]["psnr_db"] -
               native["test"]["all"]["models"][m]["psnr_db"] for m in ("faster_base", "dtg_base")},
               "fit_sha256": experiment["fit_sha256"], "source_code_sha256": fit["source_code_sha256"],
               "v2_fit_sha256": fit["prior_fit_sha256"], "render_receipt_sha256": experiment["render_sha256"],
               "fit_seconds_including_native_diagnostic": fit["seconds_including_diagnostic_native_train_scores"], "densities": {}}
        for stride in (1, 4):
            prefix = str(stride) + "_"
            tr = [r for r in fit["training_pseudo_diagnosis"] if r["stride"] == stride]
            s = {"train_query_source_median_steps": float(np.median([v for r in tr for v in r["absolute_steps"]])),
                 "train_query_source_p90_steps": float(np.quantile([v for r in tr for v in r["absolute_steps"]], .9)),
                 "test_source_info": experiment["source_info"][str(stride)],
                 "prediction_sha256": rendered["bank_strides"][str(stride)]["prediction_sha256"],
                 "inference_wall_seconds_all_six_methods": rendered["bank_strides"][str(stride)]["seconds_all_methods_including_io"],
                 "source_audit": {split: audit["summary"][split][str(stride)] for split in ("train", "test")},
                 "metrics": {k[len(prefix):]: v for k, v in experiment["metrics"].items() if k.startswith(prefix)},
                 "candidate_comparisons": {}}
            for other in ("faster_v2", "dtg_v3", "reference_v2", "reference_v3", "dtg_v2"):
                ci = experiment["contrasts"][f"{stride}_faster_v3_minus_{stride}_{other}"]
                p, e = (ci[k] for k in ("psnr_db", "dark_thermal_edge_gradient_mae"))
                s["candidate_comparisons"][other] = {
                    "positive_point_both": p["difference"] > 0 and e["difference"] < 0,
                    "paired_ci_both": p["ci95"][0] > 0 and e["ci95"][1] < 0, "paired_metrics": ci}
            row["densities"][str(stride)] = s
        rows[scene] = row
    counts = {}
    for s in ("1", "4"):
        counts[s] = {}
        for c in ("faster_v2", "dtg_v3", "reference_v2", "reference_v3", "dtg_v2"):
            counts[s][c] = {field: sum(r["densities"][s]["candidate_comparisons"][c][field] for r in rows.values())
                            for field in ("positive_point_both", "paired_ci_both")}
    save(RISK / "summary.json", {"scenes": rows, "six_scene_counts": counts})
    lines = ["# 缩减训练参考图对重建的影响", "",
             "固定已训练的 Faster 和 DTG 底座，改变推理时能用的训练图。完整库包含所有训练图，四分之一库按各物理相机的时间顺序每四张保留一张。两组在训练时都使用了原有全部训练数据。V3 用三种参考密度的训练伪查询估计各频带的参考误差，再用它决定像素应混入多少原生渲染。全部模型使用相同位姿、时间和参考库。官方留出图仅用于评分。"
             "本次是基于已有六场 V2 结果开展的后续实验。锁定规则见 [实验协议](RISK_PROTOCOL.md)。", "",
             "## 全部留出帧", "",
             "每格为全图 PSNR / 暗部热边缘梯度 MAE。纯参考 V2 和 V3 均只用训练 RGB、相机与稀疏几何。", "",
             "| 场景 | 可用参考库 | Faster＋V2 | Faster＋V3 | DTG＋V3 | 纯参考 V2 | 纯参考 V3 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for scene, row in rows.items():
        for stride, s in row["densities"].items():
            lines.append("| " + " | ".join([scene, "完整" if stride == "1" else "1/4",
                 *(depict(s["metrics"][n]) for n in ("faster_v2", "faster_v3", "dtg_v3", "reference_v2",
                                                     "reference_v3"))]) + " |")
    lines.extend(["", "## 双指标配对比较", "",
                  "下表为 Faster＋V3 在同一密度下同时提高 PSNR 且降低边缘 MAE 的场景数，每格为点估计占优 / 两项 95% 区间均排除零。共 6 场。区间采用 2000 次配对的连续 32 帧分组重采样。", "",
                  "| 同资源对照 | 完整参考库 | 1/4 参考库 |", "|---|---:|---:|"])
    for label, c in (("Faster＋V2", "faster_v2"), ("DTG＋V3", "dtg_v3"), ("DTG＋V2", "dtg_v2"),
                     ("纯参考 V2", "reference_v2"), ("纯参考 V3", "reference_v3")):
        cells = [counts[s][c] for s in ("1", "4")]
        lines.append(f"| {label} | " + " | ".join(f"{v['positive_point_both']} / {v['paired_ci_both']}" for v in cells) + " |")
    lines.extend(["", "完整参考库下，V3 相对同层 DTG 的双指标优势仅在 PourHotWater 的配对区间排除零。四分之一参考库下符合这一条件的场景是 HairDryerDark 和 PourHotWater。对原有 Faster＋V2，完整库下在 Covers 和 Heatingtable 同时获得全图和暗边收益，Bacon 和 HotPressMachine 均出现全图改善、暗边退化。四分之一库下两个开发场景的两项指标均改善，但与相同资源的 DTG 仍有差距。单一规则在不同场景和参考密度下的效果不一致，主报告仍使用锁定的 V2。",
        "", "## 训练伪查询和正式查询的参考间隔与误差", "",
        "参考距离以原始时间步数计。每个场景的 48 张训练伪查询独立于 V2 拟合伪查询，正式查询距离使用全部留出图。单张前序与后序参考图的质量另在 48 个留出时间分箱中各取中点计算，只读真值做比较。以下的合并参考采用稀疏几何和双向光流。", "",
        "| 场景 | 库 | 训练/正式查询参考距离中位数 | 训练/正式几何光流合并 PSNR | 正式前序/后序参考 PSNR | Faster 训练/测试原生分差 | DTG 训练/测试原生分差 |",
        "|---|---|---:|---:|---:|---:|---:|"])
    for scene, row in rows.items():
        for stride, s in row["densities"].items():
            a = s["source_audit"]
            train, test = (a[p]["psnr_db"] for p in ("train", "test"))
            diff = row["native_train_minus_test_psnr_db"]
            lines.append(f"| {scene} | {'完整' if stride == '1' else '1/4'} | {s['train_query_source_median_steps']:.1f} / "
                         f"{s['test_source_info']['median_steps']:.1f} | {train['geometry_flow']:.2f} / "
                         f"{test['geometry_flow']:.2f} | {test['earlier']:.2f} / {test['later']:.2f} | "
                         f"{diff['faster_base']:+.2f} | {diff['dtg_base']:+.2f} |")
    lines.extend(["", "本表最后两列在全训练和全留出图上分别计算全图平均 PSNR 后取差，同一底座在两种参考库条件下相同。"
        "参考图储存、逐场间隔分位数、同一物理相机比例、逐方向参考分数和原生／几何参考残差相似度见 [汇总数据](risk_results/summary.json)。"
        "各场 JSON 同时提供与原有 Faster、同层 DTG、两组纯参考和原有 DTG 融合的配对区间。",
        "", "## Bacon 满库的暗边退化",
        "", "按真值中各 RGB 通道的有符号水平或竖直梯度绝对值分箱。绝对梯度 1–3 和 4–11 码值的样本分别贡献新增误差 0.0002205 和 0.0002447，两者占满库 V3 相对 V2 暗边净退化的 85.0%。这两组中预测梯度的绝对幅度均略升，沿真值方向的平均分量却下降。该现象与局部梯度方向偏差相符。此分析在评分后进行，各分箱贡献精确还原官方总误差。"
        "[Bacon 逐梯度分解](risk_results/Bacon_edge_diagnosis.json) · [HotPressMachine 分解](risk_results/HotPressMachine_edge_diagnosis.json)"])
    (HERE / "RISK_RESULTS_zh.md").write_bytes(("\n".join(lines) + "\n").encode("utf8"))
    print(counts)


if __name__ == "__main__":
    main()
