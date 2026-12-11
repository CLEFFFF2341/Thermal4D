"""Summarize the original comparison, independent seeds and the matched three-window IR contrast."""
from windows import HERE,ROOT,read

EDGE="dark_thermal_edge_gradient_mae"


def write_report():
    main=read(HERE/"native_replication.json")
    lines=["# 原生时间窗的跨场景验证","","使用同一相机、点云、320×240 分辨率和官方留出集。三个原生模型总计 30,000 步，最多 150 万个高斯。查询使用权重、相机和时间。训练时间含各模型加载、优化和保存，独立的数据准备、预测导出与评分另计。每格依次为全图 PSNR / 暗部热边缘 MAE。","",
           "| 场景 | 帧数 | 原版 DTG | 原单窗 Faster＋IR | 三窗 Faster＋IR | 对 DTG 的 ΔPSNR | DTG / 三窗训练（分） |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(m):
        return f"{m['psnr_db']:.3f} / {m[EDGE]:.6f}"
    for scene,seeded in main["scenes"].items():
        r=seeded["0"]
        train=(ROOT/"reports/pourhotwater_sfm_dtg/train.json" if scene=="PourHotWater" else ROOT/"reports/dtg_cross_scene"/scene/"dtg/train.json")
        dtg=read(train)["seconds_including_preload_and_save"]
        models=r["scores"]
        d=r["contrasts"]["dtg"]["psnr_db"]["difference"]
        lines.append(f"| [{scene}](../results/{scene}/time_windows/seed0/base/metrics.json) | {r['frames']} | {fmt(models['dtg'])} | {fmt(models['faster_ir'])} | {fmt(models['candidate'])} | {d:+.3f} dB | {dtg/60:.2f} / {r['training_seconds']/60:.2f} |")
    stability=HERE.parent/"native_sequence_stability.json"
    if stability.is_file():
        blocks=read(stability)["scenes"]
        supported=sum(r["family95_psnr_gain"][0]>0 and r["family95_edge_reduction"][0]>0 for r in blocks.values())
        psnr_blocks=sum(r["positive_psnr_blocks"] for r in blocks.values())
        both_blocks=sum(r["positive_both_blocks"] for r in blocks.values())
        count=sum(r["blocks"] for r in blocks.values())
        lines.extend(["",f"对六场十二项比较作同时 95% 区间校正后，{supported}/6 场仍在两项指标上领先原版 DTG。按连续 32 帧聚合，{psnr_blocks}/{count} 块的 PSNR 更高，{both_blocks}/{count} 块两项同时改善。[时间块与同时区间](../native_sequence_stability.json)"])
    lines.extend(["","## 相对于三轮 RGB 精修后的 DTG","","三窗 Faster＋IR 使用初训权重，DTG 使用此前同一场景三轮精修的终点。区间来自同一批留出帧的配对重采样。误差差值小于零表示三窗的误差较低。","",
                  "| 场景 | 精修 DTG 的 PSNR / 暗边 | 三窗 ΔPSNR [95%] | 三窗 ΔMAE [95%] |","|---|---|---|---|"])
    def bounds(v,digits):
        center,(lo,hi)=v["difference"],v["ci95"]
        return f"{center:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
    for scene,seeded in main["scenes"].items():
        r=seeded["0"]
        d=r["contrasts"]["dtg_refined"]
        lines.append(f"| {scene} | {fmt(r['scores']['dtg_refined'])} | {bounds(d['psnr_db'],3)} | {bounds(d[EDGE],6)} |")
    lines.extend(["","## 两个独立 Faster 种子","","区间是相对原版 DTG 种子 0 的连续 32 帧配对时间块区间。该区间反映帧的采样变动。两次独立训练的结果逐行列出。","",
      "| 场景 | 种子 | 三窗 PSNR / 暗边 | 对 DTG 的 ΔPSNR [95%] | 对 DTG 的 ΔMAE [95%] |","|---|---:|---:|---|---|"])
    for scene in ("Bacon","HotPressMachine"):
        for seed,r in main["scenes"][scene].items():
            diff=r["contrasts"]["dtg"]
            lines.append(f"| {scene} | {seed} | {fmt(r['scores']['candidate'])} | {bounds(diff['psnr_db'],3)} | {bounds(diff[EDGE],6)} |")
    lines.extend(["","## 在时间窗底座中单独开关红外","","每对实验只更改原生训练的热监督开关及对应热系数。种子、窗口和采样计划均相同。差值为三窗 IR 减三窗 RGB。","",
      "| 场景 | 种子 | 纯 RGB 三窗 | 加 IR 的三窗 | ΔPSNR [95%] | ΔMAE [95%] |","|---|---:|---:|---:|---|---|"])
    paired=HERE/"infrared_seeds.json"
    infrared=read(paired) if paired.is_file() else {s:{"0":r} for s,r in main["infrared"].items()}
    for scene,seeds in infrared.items():
        for seed,values in seeds.items():
            d=values["ir_minus_rgb"]
            lines.append(f"| {scene} | {seed} | {fmt(values['rgb_only']['scores']['candidate'])} | {fmt(main['scenes'][scene][seed]['scores']['candidate'])} | {bounds(d['psnr_db'],3)} | {bounds(d[EDGE],6)} |")
    cross=HERE.parent/"Bacon_crossed_seeds.json"
    if cross.exists():
        lines.extend(["","## Bacon 独立重训 DTG 的复核","","| Faster 种子 | DTG 种子 | DTG PSNR / 暗边 | 三窗 ΔPSNR [95%] | 三窗 ΔMAE [95%] |",
          "|---:|---:|---:|---|---|"])
        for s,r in read(cross)["native_window_seeds"].items():
            for k in ("0","1"):
                name="dtg_seed"+k
                d=r["candidate_minus"][name]
                lines.append(f"| {s} | {k} | {fmt(r['models'][name])} | {bounds(d['psnr_db'],3)} | {bounds(d[EDGE],6)} |")
    transfer=HERE/"transfer_results.json"
    if transfer.is_file():
        cohort=read(transfer)
        assert cohort["status"]=="complete" and not cohort["matched_dtg"] and cohort["scene_count"]==6
        lines.extend(["","## 另六个场景对原生单窗 Faster＋IR 的迁移验证","",
                      f"六场共 {cohort['total_official_test_frames']:,} 张留出图，使用种子 0、相同相机与 3 万步预算。这六场目前可比较的基线是原生单窗 Faster＋IR。误差差值小于零表示三窗更好。[逐场收据与归档](transfer_results.json)","",
                      "| 场景 | 留出帧 | 单窗 PSNR / 暗边 | 三窗 PSNR / 暗边 | ΔPSNR [95%] | ΔMAE [95%] |",
                      "|---|---:|---:|---:|---|---|"])
        for row in cohort["records"]:
            d=row["candidate_minus_faster_same_seed"]
            lines.append(f"| {row['scene']} | {row['test_frames']} | {fmt(row['scores']['faster_ir'])} | {fmt(row['scores']['candidate'])} | {bounds(d['psnr_db'],3)} | {bounds(d[EDGE],6)} |")
    lines.extend(["","[全部数值、权重和预测散列](native_replication.json) · [Bacon 固定区域及窗口边界检查](diagnosis/Bacon_zh.md) · [独立推理](USAGE_zh.md)"])
    (HERE/"RESULTS_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    write_report()
