"""Plot the measured official comparisons on the same 32-view blocks as the paired intervals."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
REGION = "dark_thermal_structure"
REFERENCES = {
    "dtg": ("DTG", "#905111", "s"),
    "native_ir": ("原 IR 底座", "#336A9A", "o"),
    "pure_rgb": ("纯 RGB ＋ 同预算精修", "#188066", "^"),
}


def differences(rows, reference):
    def scores(group):
        frames = [row[group] for row in rows]
        roi = [frame["regions"][REGION] for frame in frames]
        return (
            sum(r["gradient_abs_error_sum"] for r in roi) / sum(r["gradient_samples"] for r in roi),
            np.mean([frame["full"]["PSNR"] for frame in frames]),
        )

    candidate_error, candidate_psnr = scores("matched_ir")
    reference_error, reference_psnr = scores(reference)
    return 100 * (1 - candidate_error / reference_error), candidate_psnr - reference_psnr


def main():
    quality = HERE / "official/quality"
    result = json.loads((quality / "result.json").read_bytes())
    raw = (quality / "per_view.json").read_bytes()
    if (result["status"] != "complete" or result["split"] != "official"
            or hashlib.sha256(raw).hexdigest() != result["per_view_sha256"]):
        raise ValueError("Official per-view results do not match the completed evaluation")
    by_view = json.loads(raw)
    names = [f"{i:05d}.png" for i in range(736)]
    if list(by_view) != names:
        raise ValueError("Expected 736 consecutive official views")
    rows = [by_view[n] for n in names]
    block_size = result["paired_time_blocks"]["gradient_MAE"]["block_size"]
    if block_size != 32:
        raise ValueError("Expected the registered 32-view blocks")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "thermalgs-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = next((p for p in (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf"))
                 if p.is_file()), None)
    if font:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 1, figsize=(9.3, 6.1), sharex=True)
    centers = np.arange(0, len(rows), block_size) + (block_size - 1) / 2
    for ref, (label, color, marker) in REFERENCES.items():
        values = np.array([differences(rows[i:i + block_size], ref) for i in range(0, len(rows), block_size)])
        for axis, v in zip(axs, values.T, strict=True):
            axis.plot(centers, v, color=color, marker=marker, label=label, lw=1.55, ms=4)
    for ax in axs:
        ax.axhline(0, color="#525252", linewidth=0.85, linestyle="--", zorder=0)
        ax.grid(axis="y", color="#d6dce1", linewidth=0.5, alpha=.8)
        ax.set_xlim(0, 735)
    axs[0].set_ylabel("暗部梯度误差下降（%）")
    axs[1].set_ylabel("全图 PSNR 提升（dB）")
    axs[1].set_xlabel("官方测试帧序号（每点汇总连续 32 帧）")
    axs[1].set_xticks([0, 128, 256, 384, 512, 640, 735])
    fig.suptitle("两阶段红外模型相对三组参照的重建改善", x=.115, y=.97, ha="left", fontsize=17)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.102, .917),
               ncol=3, frameon=False, handlelength=2.3)
    fig.subplots_adjust(left=.125, right=.98, top=.81, bottom=.125, hspace=.16)
    fig.savefig(HERE / "official_time_blocks.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
