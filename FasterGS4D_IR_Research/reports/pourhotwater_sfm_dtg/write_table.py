"""Refresh the Chinese results tables from the completed independent PourHotWater comparison."""
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
RESULTS = "## 官方留出集结果"
SETTINGS = "## 对照设置"
MODELS = (
    ("dtg_base", "DTG"),
    ("dtg_refined", "DTG＋三轮 RGB 精修"),
    ("faster_base", "FasterGS4D＋IR"),
    ("faster_refined", "FasterGS4D＋IR＋三轮 RGB 精修"),
)
CONTRASTS = (
    ("dtg_polish_effect", "DTG 精修后减初训"),
    ("faster_polish_effect", "FasterGS4D＋IR 精修后减初训"),
    ("dtg_minus_faster_at_30k", "初训时 DTG 减 FasterGS4D＋IR"),
    ("dtg_minus_faster_after_polish", "精修后 DTG 减 FasterGS4D＋IR"),
)


def duration(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid elapsed time: {seconds}")
    minutes, rest = divmod(math.floor(seconds + 0.5), 60)
    return f"{minutes} 分 {rest:02d} 秒"


def interval(statistic, digits):
    value = statistic["difference"]
    low, high = statistic["ci95"]
    if not all(map(math.isfinite, (value, low, high))) or low > high:
        raise ValueError("Invalid paired difference or confidence interval")
    return f"{value:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def result_text(comparison):
    test = comparison["splits"]["test"]["all"]
    times = comparison["times"]
    if test["frames"] != 808 or set(comparison["test_archive_checks"]) != {key for key, _ in MODELS}:
        raise ValueError("Expected independent verification of all four 808-view test archives")
    lines = [
        RESULTS, "",
        "全图 PSNR 按 808 张留出 RGB 图逐帧计算后取均值。暗部热边缘 MAE 汇总同一批有效区域内的 RGB 梯度绝对误差。"
        "初训与精修耗时分别取训练记录中的秒数，累计后四舍五入至整秒。[独立复算与原始秒数](comparison.json)", "",
        "| 模型与终点 | 全图 PSNR ↑（dB） | 暗部热边缘 MAE ↓ | 初训 | 三轮精修（含导出） | 累计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in MODELS:
        score = test["models"][key]
        psnr, edge = score["psnr_db"], score["dark_thermal_edge_gradient_mae"]
        if score["frames"] != test["frames"] or not all(map(math.isfinite, (psnr, edge))):
            raise ValueError(f"Incomplete test result for {name}")
        time = times[key]
        polish = duration(time["polish_seconds_including_export"]) if key.endswith("_refined") else "—"
        lines.append(f"| {name} | {psnr:.4f} | {edge:.8f} | {duration(time['training_seconds'])} | "
                     f"{polish} | {duration(time['cumulative_seconds'])} |")
    lines += [
        "", "下表以同一时刻的预测成对求差。方括号为按连续 32 个时刻分块、重采样 2,000 次的 95% 区间。"
        "PSNR 差值为正表示表内前者更高，MAE 差值为负表示前者误差更小。", "",
        "| 配对比较 | PSNR 差值及 95% 区间（dB） | 暗部热边缘 MAE 差值及 95% 区间 |",
        "|---|---:|---:|",
    ]
    for key, name in CONTRASTS:
        diff = test["differences"][key]
        lines.append(f"| {name} | {interval(diff['psnr_db'], 4)} | "
                     f"{interval(diff['dark_thermal_edge_gradient_mae'], 8)} |")
    all_training = duration(times["dtg_process_seconds_all_training_attempts"])
    all_stages = duration(times["dtg_cumulative_including_all_training_attempts"])
    lines += ["", f"计入弃用训练段和重试后，DTG 全部初训进程合计 **{all_training}**。"
                  f"再加三轮 RGB 精修及导出，实际累计为 **{all_stages}**。主表采用最终模型保留下来的 30,000 步训练轨迹。"]
    return "\n".join(lines)


def update_report(folder):
    comparison = folder / "comparison.json"
    if not comparison.is_file():
        raise FileNotFoundError(f"Run compare.py before writing results. Missing {comparison}")
    report = folder / "RESULTS_zh.md"
    block = result_text(json.loads(comparison.read_bytes()))
    original = report.read_bytes().decode("utf8")
    settings = list(re.finditer(r"(?m)^" + re.escape(SETTINGS) + r"[ \t]*\r?$", original))
    if len(settings) != 1:
        raise ValueError(f"Expected one {SETTINGS} heading in {report}")
    prefix, rest = original[:settings[0].start()], original[settings[0].start():]
    previous = re.search(r"(?m)^" + re.escape(RESULTS) + r"[ \t]*\r?$", prefix)
    if previous:
        prefix = prefix[:previous.start()]
    newline = "\r\n" if "\r\n" in original else "\n"
    updated = prefix.rstrip("\r\n") + newline * 2 + block.replace("\n", newline) + newline * 2 + rest
    if updated != original:
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(updated.encode("utf8"))
        temporary = Path(tmp.name)
        try:
            temporary.replace(report)
        finally:
            temporary.unlink(missing_ok=True)
    return report


if __name__ == "__main__":
    print(update_report(HERE))
