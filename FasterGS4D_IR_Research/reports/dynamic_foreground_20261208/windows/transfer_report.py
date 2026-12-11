"""Summarize the six archived transfers relative to their matched native Faster controls."""
from replicate import SUITE, grouped_frames
from transfer import HERE, SCENES, INVENTORY, read, bound, digest, save, require
from reports.dynamic_foreground_20261208.sequence_stability import SCENES as PRIMARY_SCENES, BLOCK, REPLICATES, compare

PSNR = "psnr_db"
EDGE = "dark_thermal_edge_gradient_mae"


def fmt_scores(scores):
    return f"{scores[PSNR]:.3f} / {scores[EDGE]:.6f}"


def fmt_contrast(record, digits):
    low, high = record["ci95"]
    return f"{record['difference']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def whitefoam_breakdown(rows):
    def summarize_delta(group):
        support=sum(r["gradient_samples"] for r in group)
        models=[r["models"] for r in group]
        psnr=sum(m["candidate"][PSNR]-m["faster_ir"][PSNR] for m in models)/len(group)
        numerator=sum(m["candidate"]["gradient_sum_u8"]-m["faster_ir"]["gradient_sum_u8"] for m in models)
        return dict(start_index=group[0]["index"], end_index=group[-1]["index"], frames=len(group),
                    gradient_samples=support, gradient_u8_difference=numerator,
                    psnr_difference=psnr, edge_difference=numerator/(255*support))
    by_camera={camera:summarize_delta([r for r in rows if r["camera"]==camera]) for camera in ("left","right")}
    by_block=[summarize_delta(rows[i:i+BLOCK]) for i in range(0,len(rows),BLOCK)]
    overall=summarize_delta(rows)
    for divisions in (by_camera.values(),by_block):
        for key in ("frames","gradient_samples","gradient_u8_difference"):
            require(sum(r[key] for r in divisions)==overall[key],"WhiteFoamCovers aggregation")
        require(abs(sum(r["frames"]*r["psnr_difference"] for r in divisions)/
                    overall["frames"]-overall["psnr_difference"])<1e-9,"WhiteFoamCovers PSNR aggregation")
    return dict(overall=overall,by_camera=by_camera,by_block=by_block)


def main():
    summary_path = HERE/"transfer_results.json"
    summary = read(summary_path)
    inventory = read(bound(INVENTORY, summary["inventory_sha256"]))
    records = summary["records"]
    require(summary["status"] == "complete" and not summary["matched_dtg"], "wrong transfer cohort")
    require([r["scene"] for r in records] == list(SCENES) and len(SCENES) == len(PRIMARY_SCENES) == 6,
            "familywise intervals cover six scenes and two metrics")
    blocks = {}
    whitefoam = None
    lines = ["# 其余六个场景的原生时间窗实验", "",
             f"六场合计 {summary['total_official_test_frames']:,} 张官方留出图。这些场景有已核验的原版 FasterGS4D＋IR 对照，同几何的 DTG 对照位于另一组六个场景。每场独立训练种子 0，三窗与原单窗模型均训练 30,000 步、最多 150 万个高斯。单窗和三窗的栏位均为全图 PSNR / 暗部热边缘梯度 MAE。", "",
             "| 场景 | 留出帧 | 单窗 Faster＋IR | 三窗 Faster＋IR | ΔPSNR [95%] | Δ暗边 MAE [95%] | 单窗 / 三窗训练（分） |",
             "|---|---:|---:|---:|---|---|---:|"]
    for r, control in zip(records,inventory["scenes"],strict=True):
        name = r["scene"]
        require(name==control["scene"] and r["total_steps"] == 30000, "transfer result and inventory")
        metric_path=HERE.parents[2]/r["metrics"]
        metric=read(bound(metric_path,r["metrics_sha256"]))
        rows=grouped_frames(metric,metric_path)
        require(len(rows) == r["test_frames"], "frames")
        require(r["scores"]["faster_ir"] == control["reference_scores"], "audited baseline changed")
        diff=r["candidate_minus_faster_same_seed"]
        baseline_train=read(SUITE/name/"faster/train.json")
        require(baseline_train["seed"]==r["seed"]==0 and baseline_train["iterations"]==r["total_steps"]
                and baseline_train["geometry_sha256"]==control["geometry_sha256"], "training time identity")
        minutes=baseline_train["seconds_including_preload_and_save"]/60
        lines.append(f"| [{name}](../results/{name}/time_windows/seed0/base/metrics.json) | {len(rows)} | {fmt_scores(r['scores']['faster_ir'])} | {fmt_scores(r['scores']['candidate'])} | {fmt_contrast(diff[PSNR],3)} | {fmt_contrast(diff[EDGE],6)} | {minutes:.2f} / {r['training_seconds']/60:.2f} |")
        blocks[name]=compare(name,native=True,native_baseline="faster_ir")
        if name=="WhiteFoamCovers":
            whitefoam=whitefoam_breakdown(rows)
    stats_path=HERE/"transfer_stability.json"
    save(stats_path,dict(summary_sha256=digest(summary_path),baseline="single-window native FasterGS4D+IR seed 0",
                         candidate="three-window native FasterGS4D+IR seed 0",frame_block=BLOCK,replicates=REPLICATES,
                         method="Bonferroni-adjusted paired percentile block bootstrap across twelve contrasts",
                         scenes=blocks,whitefoam_breakdown=whitefoam))
    n=len(records)
    wins_psnr=sum(r["candidate_minus_faster_same_seed"][PSNR]["difference"]>0 for r in records)
    wins_edge=sum(r["candidate_minus_faster_same_seed"][EDGE]["difference"]<0 for r in records)
    joint=sum(r["family95_psnr_gain"][0]>0 and r["family95_edge_reduction"][0]>0 for r in blocks.values())
    nblocks=sum(r["blocks"] for r in blocks.values())
    both=sum(r["positive_both_blocks"] for r in blocks.values())
    lines.extend(["", f"逐场点估计中，{wins_psnr}/{n} 场的全图 PSNR 上升，{wins_edge}/{n} 场的暗边误差降低。表中差值为三窗减单窗，区间以 32 帧为块作 2,000 次配对重采样。对六场十二项比较另作 100,000 次重采样并校正多重比较后，{joint}/{n} 场的同时 95% 区间仍支持两项改善。逐个时间块计数，{both}/{nblocks} 块两项同时改善。",
                  "", "训练耗时取各自成功运行的加载、优化和保存记录。单次种子与固定场景决定了本组结果的适用范围。",
                  "", "[六场权重、渲染与逐帧结果收据](transfer_results.json) · [时间块及同时区间](transfer_stability.json) · [实验方案](TRANSFER_zh.md) · [有同几何 DTG 对照的六个场景](RESULTS_zh.md)"])
    subset=whitefoam["by_block"]
    left,right=(whitefoam["by_camera"][c] for c in ("left","right"))
    better=sum(r["psnr_difference"]>0 for r in subset)
    worse=sum(r["psnr_difference"]<0 for r in subset)
    worst=min(subset,key=lambda r:r["psnr_difference"])
    best=max(subset,key=lambda r:r["psnr_difference"])
    lines.extend(["","## WhiteFoamCovers 的时间与机位差异","",
        f"在已登记的连续 32 帧块中，全图 PSNR 有 {better} 块上升、{worse} 块下降。"
        f"最好一块为第 {best['start_index']}–{best['end_index']} 帧（{best['psnr_difference']:+.3f} dB），"
        f"最差一块为第 {worst['start_index']}–{worst['end_index']} 帧（{worst['psnr_difference']:+.3f} dB，帧号从零开始）。"
        f"左右机位各 {left['frames']} 帧，左侧全图 {left['psnr_difference']:+.3f} dB、右侧 {right['psnr_difference']:+.3f} dB，"
        f"两侧相抵后全场仅 {whitefoam['overall']['psnr_difference']:+.4f} dB。"
        f"暗边 MAE 在左右机位分别变化 {left['edge_difference']:+.6f} 和 {right['edge_difference']:+.6f}，"
        f"分别有 {left['gradient_samples']:,} 和 {right['gradient_samples']:,} 条有效通道梯度。"
        f"这两侧共同形成全场的暗边改善，十二项联合校正后该场的两项区间均跨零。"
        "这些留出图能定位收益变化的时段和机位，具体视觉成因仍待检验。[各块支持数与误差分子](transfer_stability.json)"])
    (HERE/"TRANSFER_RESULTS_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
