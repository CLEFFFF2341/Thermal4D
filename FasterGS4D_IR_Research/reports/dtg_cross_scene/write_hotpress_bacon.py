"""Write the two-scene comparison from audited DTG and FasterGS4D+IR results in Git."""
from pathlib import Path
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENES = ("HotPressMachine", "Bacon")
METHODS = {"dtg": "DTG", "faster": "FasterGS4D＋IR"}
STAGES = (("3 万步初训", "faster_minus_dtg_30k"), ("三轮精修后", "faster_minus_dtg_refined"))
PSNR = "psnr_db"
EDGE = "dark_thermal_edge_gradient_mae"


def git_file(revision, name):
    path = (HERE / name).relative_to(ROOT).as_posix()
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)


def interval(effect, digits):
    lo, hi = effect["ci95"]
    return f"{effect['difference']:+.{digits}f} ［{lo:+.{digits}f}, {hi:+.{digits}f}］"


def report(results, pause):
    views = "、".join(f"{scene} {r['splits']['test']['all']['frames']} 张" for scene, r in results.items())
    lines = ["# HotPressMachine 与 Bacon 的 DTG 对照", "",
             f"两种方法在同一组官方留出图上评价（{views}）。每场共用校正相机、稀疏点云和 320×240 输入，种子均为 0。"
             "初训 30,000 步后只用训练 RGB 做相同的三轮高斯中心几何精修。", "",
             "## 留出图上的重建质量", "",
             "| 场景 | 方法 | 初训 PSNR（dB） | 精修 PSNR（dB） | 初训暗部热边缘误差 | 精修暗部热边缘误差 |",
             "|---|---|---:|---:|---:|---:|"]
    for scene, result in results.items():
        models = result["splits"]["test"]["all"]["models"]
        for key, label in METHODS.items():
            base, refined = models[key + "_base"], models[key + "_refined"]
            lines.append(f"| [{scene}]({scene}/comparison.json) | {label} | {base[PSNR]:.4f} | {refined[PSNR]:.4f} | "
                         f"{base[EDGE]:.7f} | {refined[EDGE]:.7f} |")
    lines.extend(["", "## 同阶段的配对差值", "",
                  "差值为 FasterGS4D＋IR 减去 DTG。PSNR 为正、边缘误差为负分别有利于 FasterGS4D＋IR。"
                  "方括号给出按 32 个连续时刻分块、配对重采样 2,000 次得到的 95% 区间。", "",
                  "| 场景 | 阶段 | PSNR 差及区间（dB） | 边缘误差差及区间 |", "|---|---|---:|---:|"])
    for scene, result in results.items():
        for label, contrast in STAGES:
            effect = result["splits"]["test"]["all"]["differences"][contrast]
            lines.append(f"| {scene} | {label} | {interval(effect[PSNR], 4)} | {interval(effect[EDGE], 7)} |")
    lines.extend(["", "## 每种方法的训练耗时", "",
                  "单位为分钟。有效时间包含产出模型的初训（含加载和存盘）及相应精修。含全部尝试的时间另计入原生进程启动和重试。"
                  "共用几何准备、排队、渲染和评分另计。", "",
                  "| 场景 | 方法 | 初训有效 | 初训含全部尝试 | 三轮精修及导出 | 精修后有效累计 | 精修后含全部尝试累计 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    keys = ("train", "train_all_attempts", "polish", "cumulative", "cumulative_all_attempts")
    for scene, result in results.items():
        for key, label in METHODS.items():
            times = result["times"][key]
            cells = [f"{times[k]/60:.2f}" for k in keys]
            lines.append("| " + " | ".join([scene, label, *cells]) + " |")
    low, high = results["Bacon"]["times"]["dtg"]["cumulative_all_attempts_bounds"]
    gap = pause["later_recovery"]
    if gap["deducted_seconds"] != 0:
        raise ValueError("Review accounting for the post-resume KNN call")
    lines.extend(["", f"Bacon 的 DTG 初训扣除了用户暂停的 {pause['pause_seconds']:,.3f} 秒。"
                  f"计入所有尝试和精修的累计时间范围为 {low/60:.4f} 至 {high/60:.4f} 分钟。"
                  f"恢复后一次近邻搜索耗时 {gap['knn_seconds']:.3f} 秒，已完整计入初训及累计用时。"
                  "[暂停及恢复的计时证据](Bacon/dtg/pause_timing.json)"])
    return "\n".join(lines) + "\n"


def main():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    results = {}
    for scene in SCENES:
        raw = git_file(revision, f"{scene}/comparison.json")
        audit = json.loads(git_file(revision, f"integrity/{scene}/audit.json"))
        if audit["status"] != "verified" or audit["comparison_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"{scene} comparison does not match its independent audit")
        results[scene] = json.loads(raw)
    pause = json.loads(git_file(revision, "Bacon/dtg/pause_timing.json"))
    target = HERE / "HOTPRESS_BACON_zh.md"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(report(results, pause), encoding="utf8", newline="\n")
    temporary.replace(target)


if __name__ == "__main__":
    main()
