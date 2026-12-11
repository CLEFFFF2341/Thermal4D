"""Show the frozen regional diagnostics on two archived Bacon held-out frames."""
import hashlib
from zipfile import ZipFile

import cv2
import numpy as np
from matplotlib.colors import to_rgba

from figures import HERE, ROOT, SUITE, frame_rows, gap, plt
from spatial import bacon_shapes, secant_weight
from temporal_change import decode, gt_alignment, read


def change_mask(target, neighbors):
    smooth = cv2.GaussianBlur(target.astype(np.float32), (5, 5), 1)
    aligned = [gt_alignment(target, neighbor) for neighbor in neighbors]
    valid = np.logical_and.reduce([covered for _, covered, _ in aligned])
    change = np.mean([np.abs(smooth - warped).mean(axis=2) for warped, _, _ in aligned], axis=0)
    high = valid & (change > np.quantile(change[valid], .8))
    assert abs(high.sum() / valid.sum() - .2) < .001
    return valid, high


def overlay(ax, mask, color, opacity):
    layer = np.zeros((*mask.shape, 4))
    layer[mask] = to_rgba(color, opacity)
    ax.imshow(layer, interpolation="nearest")


def make_figure():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    ready = read(SUITE / "geometry/Bacon/ready.json")
    data = ROOT / ready["faster_dataset"]
    hashes = read(SUITE / "geometry/Bacon/aligned_png_sha256.json")
    manifest = read(data / "alignment.json")
    rows = frame_rows("Bacon")
    root = ROOT / "artifacts/dtg_cross_scene/Bacon"

    def gt(row):
        path = "rgb/" + row["rgb"]
        blob = (data / path).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == hashes[path]
        return decode(blob)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    fig.subplots_adjust(left=.098, right=.988, top=.89, bottom=.16, wspace=.048, hspace=.21)
    fig.suptitle("Bacon 初训留出帧 · 区域与误差对照", x=.098, ha="left", y=.99,
                 fontsize=16, fontweight="bold", color="#223345")
    for ax, title in zip(axes[0], ("桌缘与盘区框", "配准后的时间变化", "逐像素 RGB 误差差值")):
        ax.set_title(title, fontsize=12, color="#25394b", pad=7)
    with ZipFile(root / "faster/base/test_rgb.zip") as faster, ZipFile(root / "dtg/base/test_rgb.zip") as dtg:
        for axs, i in zip(axes, (393, 178)):
            row = rows[i]
            target = gt(manifest["test"][i])
            same_side = [manifest["train"][j] for j in (i-1, i+1)]
            assert all(f"_{row['camera']}_" in obs["rgb"] and abs(obs["timestamp"]-row["timestamp"]) < .005
                       for obs in same_side)
            valid, high = change_mask(target, [gt(obs) for obs in same_side])
            spatial, sensitivity = bacon_shapes(i, row["camera"])
            nominal_tray = sensitivity[3]
            rgb = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
            axs[0].imshow(rgb, interpolation="nearest")
            overlay(axs[0], spatial == 1, "#14c6e9", .32)
            axs[0].contour(spatial == 1, levels=[.5], colors=["#20deff"], linewidths=.85)
            axs[0].contour(nominal_tray, levels=[.5], colors=["#ffe545"], linewidths=1.25)
            axs[1].imshow(rgb, interpolation="nearest")
            overlay(axs[1], ~valid, "#222b33", .8)
            overlay(axs[1], high, "#fc2e8b", .60)
            axs[1].set_xlabel(f"高变化区占全图 {100 * high.mean():.1f}%", fontsize=9, labelpad=3)
            blob = f"{i:05d}.png"
            sf = np.square(decode(faster.read(blob)).astype(np.int32) - target).sum(axis=2)
            sd = np.square(decode(dtg.read(blob)).astype(np.int32) - target).sum(axis=2)
            assert (sf.sum(), sd.sum()) == (row["faster_base"]["sse_u8"], row["dtg_base"]["sse_u8"])
            rmse_diff = np.sqrt(sf / 3) - np.sqrt(sd / 3)
            im = axs[2].imshow(rmse_diff, cmap="RdBu_r", vmin=-24, vmax=24, interpolation="nearest")
            camera = "左" if row["camera"] == "left" else "右"
            axs[0].set_ylabel(f"#{i} · {camera}机位\nDTG 相对 Faster\n{gap(row):+.2f} dB",
                              rotation=0, ha="right", va="center", labelpad=5, color="#203448", fontsize=9)
            for ax in axs:
                ax.set(xlim=(-.5, 319.5), ylim=(239.5, -.5), xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
            db_high = (sf[high] - sd[high]).sum() * secant_weight(sf.sum(), sd.sum())
            print(f"{i} {camera} high={high.sum()}/{valid.sum()} valid, area={high.mean():.6f}, "
                  f"high contribution={db_high:+.6f} dB")

    fig.text(.102, .123, "青色带：桌缘上下各 8 像素　　黄框：盘区估计框向外扩 8 像素",
             fontsize=9, color="#263644")
    fig.text(.102, .084, "玫红：同机位前后邻帧配准后，RGB 变化分数最高的 20% 有效像素　　深灰：配准边界",
             fontsize=9, color="#263644")
    cax = fig.add_axes((.73, .113, .22, .014))
    bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=(-24, 0, 24), extend="both")
    bar.ax.tick_params(labelsize=8, length=2, pad=1)
    fig.text(.84, .055, "蓝：DTG 误差较大　 红：Faster＋IR 误差较大", ha="center", fontsize=9)
    fig.text(.84, .030, "8 位 RGB 的像素 RMSE 之差", ha="center", fontsize=8)
    fig.savefig(HERE / "Bacon_regions.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
