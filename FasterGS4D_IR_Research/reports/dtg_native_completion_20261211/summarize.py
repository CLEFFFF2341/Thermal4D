"""Compare original DTG with the frozen three-window Faster+IR across all twelve scenes."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read
from reports.dynamic_foreground_20261208.evaluation.evaluate import BLOCK, EDGE, PSNR, bound, publish, require, summarize

HISTORICAL = HERE.parent / "dynamic_foreground_20261208"
OLD = ("Bacon", "HotPressMachine", "Covers", "Heatingtable", "HairDryerDark", "PourHotWater")
NEW = ("DeliverIcePacks", "HairDryer", "Hotwind", "IroningClothes", "LightTheCandles", "WhiteFoamCovers")
REPLICATES, BOOTSTRAP_SEED = 100_000, 20261208
FAMILY_SIZE = 2 * (len(OLD) + len(NEW))


def rows_of(metrics_path, receipt):
    stored = receipt["per_frame"]
    path = bound(metrics_path.parent / stored["file"], stored["sha256"])
    return json.loads(gzip.decompress(path.read_bytes()))


def family_statistics(rows):
    indices = np.array([row["index"] for row in rows])
    require(np.array_equal(indices, np.arange(len(rows))), "incomplete or disordered test sequence")
    blocks = indices // BLOCK
    support = np.array([row["gradient_samples"] for row in rows])
    deltas = [(
        row["models"]["candidate"][PSNR] - row["models"]["dtg"][PSNR],
        row["models"]["candidate"]["gradient_sum_u8"] - row["models"]["dtg"]["gradient_sum_u8"]
    ) for row in rows]
    psnr, edge = np.array(deltas).T
    sums = np.column_stack([np.bincount(blocks), np.bincount(blocks, weights=support),
                            np.bincount(blocks, weights=psnr), np.bincount(blocks, weights=edge)])
    require(np.all(sums[:, 1] > 0), "a time block has no dark-edge support")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty((REPLICATES, 2))
    for start in range(0, REPLICATES, 4000):
        batch = estimates[start:start + 4000]
        drawn = rng.integers(0, len(sums), size=(len(batch), len(sums)))
        total = sums[drawn].sum(axis=1)
        batch[:, 0] = total[:, 2] / total[:, 0]
        batch[:, 1] = total[:, 3] / (255 * total[:, 1])
    tail = .05 / (2 * FAMILY_SIZE)
    intervals = np.quantile(estimates, [tail, 1 - tail], axis=0).T
    return dict(simultaneous_ci95={PSNR: intervals[0].tolist(), EDGE: intervals[1].tolist()},
                psnr_win_frames=int((psnr > 0).sum()), supported_edge_frames=int((support > 0).sum()),
                edge_win_frames=int(((edge < 0) & (support > 0)).sum()),
                both_win_frames=int(((psnr > 0) & (edge < 0) & (support > 0)).sum()),
                psnr_win_blocks=int((sums[:, 2] > 0).sum()), edge_win_blocks=int((sums[:, 3] < 0).sum()),
                both_win_blocks=int(((sums[:, 2] > 0) & (sums[:, 3] < 0)).sum()))


def score_path(scene):
    return HISTORICAL / "results" / scene / "time_windows/seed0/base/metrics.json"


def training_records(scene):
    suite = HERE.parent / "dtg_cross_scene" / scene
    dtg = suite / "dtg/train.json"
    single = suite / "faster/train.json"
    if scene == "PourHotWater":
        dtg = HERE.parent / "pourhotwater_sfm_dtg/train.json"
        single = HERE.parent / "pourhotwater_sfm_ir_s0/run.json"
    windows = HISTORICAL / "windows" / scene / "seed0/train.json"
    return {"dtg": dtg, "faster_ir": single, "time_windows": windows}


def scene_record(scene, replacement_path=None):
    window_path = score_path(scene)
    original = read(window_path)
    window_rows = rows_of(window_path, original)
    require((original["scene"], original["method"], original["seed"], original["stage"]) ==
            (scene, "time_windows", 0, "base"), "unexpected native time-window endpoint")
    new_source = replacement_path is not None or scene in NEW
    metric_path = replacement_path or (HERE / scene / "metrics.json" if scene in NEW else window_path)
    receipt = read(metric_path)
    rows = rows_of(metric_path, receipt)
    common_keys = ("index", "timestamp", "rgb", "thermal", "camera", "masked_pixels", "gradient_samples")
    if new_source:
        for row, old in zip(rows, window_rows, strict=True):
            require(all(row[k] == old[k] for k in common_keys), f"{scene}: held-out camera or support")
            for new, historical in (("time_windows", "candidate"), ("faster_ir", "faster_ir")):
                require(all(row["models"][new][k] == old["models"][historical][k] for k in
                            ("sse_u8", PSNR, "gradient_sum_u8")), f"{scene}: archived Faster render changed")
            row["models"]["candidate"] = row["models"].pop("time_windows")
    full = summarize(rows)
    sources = training_records(scene)
    runs = {k: read(p) for k, p in sources.items()}
    require(all((r["seed"], r["iterations"]) == (0, 30000) for r in runs.values()), f"{scene}: training budget")
    require(runs["time_windows"]["checkpoint_sha256"] == original["source"]["checkpoint_sha256"],
            f"{scene}: window model identity")
    render = read(HISTORICAL / "windows" / scene / "seed0/render_base.json")
    dtg = runs["dtg"]
    cameras = dtg.get("alignment_sha256", dtg.get("corrected_camera_sha256"))
    points = dtg.get("points_sha256", dtg.get("initial_ply_sha256"))
    require((cameras, points, dtg["test_frames"]) == (render["cameras_sha256"], render["points_sha256"], len(rows)),
            f"{scene}: unmatched camera, sparse cloud or frame count")
    scores = {k: full["models"][a] for k, a in (("dtg","dtg"),("faster_ir","faster_ir"),("time_windows","candidate"))}
    expected = receipt["groups"]["all"]
    for key, score in scores.items():
        other = expected["models"]["candidate" if key == "time_windows" and not new_source else key]
        for metric in (PSNR, EDGE):
            require(abs(score[metric] - other[metric]) < 1e-12, f"{scene}: scene metric changed")
    contrasts = full["candidate_minus"]["dtg"]
    former = expected["differences"]["time_windows_minus_dtg"] if new_source else expected["candidate_minus"]["dtg"]
    for field in (PSNR, EDGE):
        require(np.allclose(contrasts[field]["ci95"], former[field]["ci95"], rtol=0, atol=1e-12),
                f"{scene}: paired interval differs from scene evaluation")
    seconds = {k: r["seconds_including_preload_and_save"] for k, r in runs.items()}
    if new_source:
        require((receipt["scene"], receipt["seed"], receipt["stage"], receipt["size"]) == (scene, 0, "base", [320,240]),
                f"{scene}: evaluation endpoint")
        require(all(digest(path) == receipt["sources"][key]["train_receipt_sha256"] for key,path in sources.items()),
                f"{scene}: evaluation has different training receipts")
        require(all(abs(v - receipt["training_seconds"][k]) < 1e-8 for k, v in seconds.items()),
                f"{scene}: training duration mismatch")
    return dict(scene=scene, frames=len(rows), gradient_samples=full["gradient_samples"], blocks=full["blocks"],
                scores=scores, delta=contrasts, training_seconds=seconds, **family_statistics(rows),
                source=metric_path.relative_to(ROOT).as_posix(), source_sha256=digest(metric_path),
                per_frame_sha256=receipt["per_frame"]["sha256"], window_scores_sha256=digest(window_path),
                training_receipts={k: {"path": p.relative_to(ROOT).as_posix(), "sha256": digest(p)} for k, p in sources.items()})


def cohort_summary(records):
    signs = {PSNR: 1, EDGE: -1}
    result = {}
    for metric, sign in signs.items():
        deltas = [r["delta"][metric]["difference"] for r in records]
        ordered = [sorted(sign * x for x in r["simultaneous_ci95"][metric]) for r in records]
        result[metric] = dict(mean_scene_delta=float(np.mean(deltas)), point_wins=sum(sign * d > 0 for d in deltas),
                              significant_wins=sum(lo > 0 for lo, _ in ordered), significant_losses=sum(hi < 0 for _, hi in ordered))
    result["both_point_wins"] = sum(r["delta"][PSNR]["difference"] > 0 and r["delta"][EDGE]["difference"] < 0 for r in records)
    result["both_significant_wins"] = sum(r["simultaneous_ci95"][PSNR][0] > 0 and r["simultaneous_ci95"][EDGE][1] < 0 for r in records)
    for key in ("frames", "gradient_samples", "blocks", "psnr_win_frames", "supported_edge_frames", "edge_win_frames",
                "both_win_frames", "psnr_win_blocks", "edge_win_blocks", "both_win_blocks"):
        result[key] = sum(r[key] for r in records)
    return result


def interval_text(interval, precision):
    return "［" + ", ".join(f"{v:+.{precision}f}" for v in interval) + "］"


def plot_gains(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    chinese_font = Path("C:/Windows/Fonts/msyh.ttc")
    if chinese_font.is_file():
        font_manager.fontManager.addfont(chinese_font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=chinese_font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    names = [n for n in (*NEW,*OLD) if n in records]
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(11.2,6.2),layout="constrained")
    colors = {"new":"#00796B","old":"#506891"}
    for axis, metric, scale, label in zip(axes,(PSNR,EDGE),(1,-1000),
            ("全图 PSNR 增益（dB）","暗部热边缘误差降低量（×0.001）")):
        axis.axvline(0,color="#334155",linewidth=0.9)
        for y,scene in enumerate(names):
            r = records[scene]
            color = colors["new" if scene in NEW else "old"]
            value = r["delta"][metric]["difference"] * scale
            lo,hi = sorted(v*scale for v in r["simultaneous_ci95"][metric])
            axis.plot([lo,hi],[y,y],color=color,linewidth=1.7,solid_capstyle="round")
            axis.scatter(value,y,s=30,color=color,zorder=3)
        if len(names)==12:
            axis.axhline(5.5,color="#AAB3C0",linewidth=.65,linestyle="--")
        axis.set_xlabel(label,fontsize=11)
        axis.grid(axis="x",color="#E3E7EC",linewidth=.65)
        axis.set_axisbelow(True)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.tick_params(axis="y",length=0)
    axes[0].set_yticks(range(len(names)),labels=names)
    axes[0].set_ylim(len(names)-.5,-.5)
    fig.suptitle("三窗 FasterGS4D＋IR 相对于原版 DTG 的增益与同时 95% 区间",fontsize=14)
    handles = [Line2D([],[],marker="o",color=colors[k],lw=1.7,label=t)
               for k,t in (("new","本次六场"),("old","此前六场"))]
    fig.legend(handles=handles,loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(output,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def chinese_report(records, groups):
    total = groups["all_twelve"]
    new = groups["new_six"]
    lines = ["# 十二场原版 DTG 与三窗 FasterGS4D＋IR 对照", "",
             f"本次补齐六场原版 DTG 的 {new['frames']:,} 张留出图。十二场共 {total['frames']:,} 帧，按场景等权计算，三窗相对 DTG 的全图 PSNR 平均变化 {total[PSNR]['mean_scene_delta']:+.3f} dB，暗部热边缘梯度 MAE 平均变化 {total[EDGE]['mean_scene_delta']:+.6f}。"
             f"逐场均值上，{total['both_point_wins']}/12 场两项同时改善。校正十二场的二十四项比较后，{total['both_significant_wins']}/12 场两项同时有利。", "",
             "各场使用相同的校正相机、稀疏点云、官方 320×240 留出图和初训种子 0。原版 DTG 训练 30,000 步。三窗 FasterGS4D＋IR 含三个时间局部的高斯模型，各训练 10,000 步。各表差值均为三窗减 DTG，PSNR 越高越好，暗边 MAE 越低越好。", ""]
    for metric,label in ((PSNR,"全图 PSNR"),(EDGE,"暗边 MAE")):
        sign = 1 if metric == PSNR else -1
        ahead, behind, inconclusive = [], [], []
        for name in NEW:
            lo,hi = sorted(sign*v for v in records[name]["simultaneous_ci95"][metric])
            (ahead if lo>0 else behind if hi<0 else inconclusive).append(name)
        categories = []
        for sites,text in ((ahead,"三窗领先"),(behind,"DTG 领先"),(inconclusive,"同时区间跨零")):
            if sites:
                categories.append(f"{'、'.join(sites)} 的{text}" if text=="同时区间跨零" else f"{'、'.join(sites)} 上{text}")
        lines.append(f"新增六场的{label}比较中，" + "，".join(categories) + "。")
    lines.append("")
    for title, scene_names in (("本次补齐的六场", NEW), ("此前完成的六场", OLD)):
        lines.extend([f"## {title}", "", "原生单窗 Faster 列给出同样使用 IR 监督的底座作为参照。每格指标依次为全图 PSNR（dB）和暗边 MAE。训练列按 DTG、单窗、三窗顺序列出加载、优化和保存的分钟数。", "",
                      "| 场景 | 留出帧 | 原版 DTG | 单窗 Faster＋IR | 三窗 Faster＋IR | ΔPSNR | ΔMAE | 训练（分） |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name in scene_names:
            r = records[name]
            methods = ("dtg","faster_ir","time_windows")
            scores = " | ".join(f"{r['scores'][m][PSNR]:.3f} / {r['scores'][m][EDGE]:.6f}" for m in methods)
            times = " / ".join(f"{r['training_seconds'][m]/60:.2f}" for m in methods)
            link = os.path.relpath(ROOT/r["source"], HERE).replace(os.sep, "/")
            lines.append(f"| [{name}]({link}) | {r['frames']} | {scores} | {r['delta'][PSNR]['difference']:+.3f} | {r['delta'][EDGE]['difference']:+.6f} | {times} |")
        lines.append("")
    lines.extend(["## 配对区间与时间支持", "",
                  "![十二场全图 PSNR 增益与暗部热边缘误差降低量；图中两轴均为正值时表示三窗更好。](paired_gains.png)", "",
                  "每场按同样的 32 帧连续分块作配对重采样，每次保留抽中块的完整帧数与有效梯度条数。单场区间取 2,000 次抽样的 2.5% 和 97.5% 分位数。同时区间使用 100,000 次抽样，对全部二十四项指标用 Bonferroni 分配 5% 的总体错误率。全图 PSNR 对帧等权；暗边按有效通道梯度数加权。区间反映固定种子、固定序列内的采样波动。", "",
                  "| 场景 | ΔPSNR 单场 95% | ΔPSNR 同时 95% | ΔMAE 单场 95% | ΔMAE 同时 95% | PSNR 领先帧 | 双指标领先块 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name in (*NEW, *OLD):
        r = records[name]
        columns = [interval_text(ci, precision) for metric,precision in ((PSNR,3),(EDGE,6))
                   for ci in (r["delta"][metric]["ci95"],r["simultaneous_ci95"][metric])]
        lines.append(f"| {name} | " + " | ".join(columns) + f" | {r['psnr_win_frames']}/{r['frames']} | {r['both_win_blocks']}/{r['blocks']} |")
    lines.extend(["", f"十二场合计 {total['psnr_win_frames']:,}/{total['frames']:,} 帧的 PSNR 高于 DTG。在 {total['supported_edge_frames']:,} 个有暗边支持的留出帧中，{total['edge_win_frames']:,} 帧的暗边误差较低。共有 {total['both_win_blocks']}/{total['blocks']} 个时间块在两项指标上同时改善。", "",
                  "[完整数值、逐场帧支持与源文件 SHA-256](summary.json) · [CPU 汇总与校验程序](summarize.py)"])
    return "\n".join(lines) + "\n"


def main(preflight):
    records = {name: scene_record(name) for name in OLD}
    if preflight:
        alternate = HERE/"regression/Bacon/metrics.json"
        if alternate.exists():
            current = scene_record("Bacon", alternate)
            for key in ("scores", "delta", "training_seconds", "simultaneous_ci95"):
                require(current[key] == records["Bacon"][key], "new-source Bacon regression: " + key)
        print("Historical six scenes verified across", sum(r["frames"] for r in records.values()), "official test frames")
        return
    records.update({name: scene_record(name) for name in NEW})
    groups = {key:cohort_summary([records[n] for n in names]) for key,names in
              (("all_twelve",(*OLD,*NEW)), ("new_six",NEW), ("previous_six",OLD))}
    require((groups["new_six"]["frames"],groups["all_twelve"]["frames"]) == (3872,7259), "incomplete benchmark")
    report = dict(candidate="native three-window FasterGS4D+IR", reference="original DTG",
                  seed=0, steps=30000, resolution=[320,240], frame_block=BLOCK,
                  joint_intervals=dict(family_comparisons=FAMILY_SIZE, error_rate=.05, correction="Bonferroni",
                                       replicates=REPLICATES, seed=BOOTSTRAP_SEED),
                  groups=groups, scenes=records)
    plot_gains(records, HERE/"paired_gains.png")
    publish(HERE/"summary.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    publish(HERE/"RESULTS_zh.md",chinese_report(records,groups).encode())
    print(f"Verified {len(records)} DTG endpoints, {groups['all_twelve']['frames']} frames")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preflight",action="store_true",help="verify the historical endpoints before the new six finish")
    main(cli.parse_args().preflight)
