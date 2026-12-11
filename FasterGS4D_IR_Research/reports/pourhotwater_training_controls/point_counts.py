"""Extract Gaussian counts from completed training logs with their process receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "generalization_20261124/PourHotWater/faster"
UPDATE = re.compile(rb"iteration (\d+): ([\d,]+) Gaussians after density control")


def read_run(folder):
    process = folder / "process/train"
    train = json.loads((folder / "train.json").read_bytes())
    receipt = json.loads((process / "exit.json").read_bytes())
    assert train["iterations"] == 30000 and train["pid"] == receipt["pid"] and receipt["actual_exit_code"] == 0
    path = process / "stdout.log"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == receipt["streams_sha256"][str(path)]
    logged = {int(step):int(count.replace(b",", b"")) for step, count in UPDATE.findall(raw)}
    assert logged and max(logged.values()) <= 1500000
    first = next((step for step, count in sorted(logged.items()) if count >= .99*1500000), None)
    return dict(seed=train["seed"], seconds=train["seconds"], final_count=train["point_count"],
                first_logged_step_at_99_percent_of_budget=first, post_control_counts=logged,
                stdout_sha256=digest, checkpoint_sha256=train["checkpoint_sha256"])


def plot(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams["font.family"] = FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    fig, ax = plt.subplots(figsize=(8.8, 4.3), layout="constrained")
    for key, label, color, style in (("baseline", "原 Faster＋IR", "#2a5269", "-"),
                                     ("lr", "只换位置学习率", "#aa6a26", "--"),
                                     ("density", "只换增密策略", "#8b3862", "-.")):
        if key not in result:
            continue
        series = result[key]["post_control_counts"]
        ax.plot(list(series), [n/10000 for n in series.values()], label=label, color=color,
                linestyle=style, linewidth=2.2)
    ax.axhline(150, color="0.6", linewidth=.7)
    ax.set_ylim(0,160)
    ax.set_xlabel("优化步数（每 1,000 步的增密后记录）")
    ax.set_ylabel("高斯数量（万）")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(HERE/"point_counts.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="Run directories under this study, e.g. lr density")
    args = parser.parse_args()
    result = {"baseline":read_run(ORIGINAL)}
    result.update({name:read_run(HERE/name) for name in args.arms})
    (HERE/"point_counts.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    plot(result)
