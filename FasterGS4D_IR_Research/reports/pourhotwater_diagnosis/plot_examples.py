"""Show a median-gap held-out view for each camera with a common RGB error scale."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from image_errors import ARMS, HERE, ROOT, SCENE, STUDY, image, sha
from plot_fit import font


def main():
    source = ROOT / "reports" / STUDY / SCENE / "native_evaluation/quality"
    inputs = source / "inputs.json"
    reference = json.loads((source / "result.json").read_bytes())
    assert sha(inputs.read_bytes()) == reference["inputs_sha256"]
    bound = json.loads(inputs.read_bytes())
    metric = json.loads((HERE / "image_errors.json").read_bytes())
    assert metric["source_quality_sha256"] == sha((source / "result.json").read_bytes())

    fig, axes = plt.subplots(2, 5, figsize=(14.0, 4.9), layout="constrained")
    for col, title in enumerate(("测试真值", "原版 DTG", "精修 Faster＋IR", "DTG 绝对误差", "Faster＋IR 绝对误差")):
        axes[0, col].set_title(title, fontsize=13, fontproperties=font)
    for row, (side, label) in enumerate((("left", "左相机"), ("right", "右相机"))):
        views = [v for v in metric["per_view"] if v["camera"] == side]
        gap = np.array([v["dtg"] - v["faster_refined"] for v in views])
        view = views[np.argmin(np.abs(gap - np.median(gap)))]
        name = view["view"]
        decoded = {}
        for col, key in enumerate(("gt", *ARMS)):
            path = Path(bound["folders"][key]) / name
            decoded[key] = image(path, bound["png_sha256"][key][name])
            ax = axes[row, col]
            ax.imshow(decoded[key].astype(np.uint8), interpolation="nearest")
            caption = f"{label}  ·  {name[:-4]}" if key == "gt" else f"{view[key]:.2f} dB"
            ax.set_xlabel(caption)
        for col, key in enumerate(ARMS, start=3):
            error = np.abs(decoded[key] - decoded["gt"]).mean(axis=2)
            heatmap = axes[row, col].imshow(error, cmap="inferno", norm=Normalize(0, 50),
                                            interpolation="nearest")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    scale = fig.colorbar(heatmap, ax=axes[:, 3:].ravel().tolist(), shrink=.8, extend="max")
    scale.set_label("每像素 RGB 平均绝对误差（0–255 码值）")
    fig.savefig(HERE / "median_examples.png", dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
