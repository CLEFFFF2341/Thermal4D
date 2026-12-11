"""Compare the three already-diagnosed held-out frames under the locked primary estimator."""
from experiment import ART, HERE, OUT, decode, read_manifest
import gzip
import json
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    scene = "Bacon"
    data, manifest, _ = read_manifest(scene)
    rows = json.loads(gzip.decompress((HERE / "Bacon_bands_rows.json.gz").read_bytes()))
    files = {k: np.load(OUT / "bands/Bacon" / (k + ".npy"), mmap_mode="r") for k in ("reference_ir", "faster_ir")}
    names = ["gt", "faster_base", "dtg_base", "reference_ir", "faster_ir"]
    titles = ["Ground truth", "FasterGS4D + IR", "DTG", "Training views only", "Faster + multiband"]
    fig, axes = plt.subplots(3, 5, figsize=(14, 6.8), layout="constrained")
    with ZipFile(ART / scene / "faster/base/test_rgb.zip") as f, ZipFile(ART / scene / "dtg/base/test_rgb.zip") as d:
        for i, line in zip((119, 393, 593), axes, strict=True):
            images = {"gt": decode((data / "rgb" / manifest["test"][i]["rgb"]).read_bytes()),
                      "faster_base": decode(f.read(f"{i:05d}.png")), "dtg_base": decode(d.read(f"{i:05d}.png")),
                      **{k: a[i] for k, a in files.items()}}
            for j, (ax, k) in enumerate(zip(line, names, strict=True)):
                ax.imshow(images[k])
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i == 119:
                    ax.set_title(titles[j], fontsize=12)
                label = f"Frame {i:03d}" if k == "gt" else f"{rows[i][k]['psnr_db']:.2f} dB"
                ax.set_xlabel(label, fontsize=10)
    fig.savefig(HERE / "Bacon_multiband_examples.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
