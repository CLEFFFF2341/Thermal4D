"""Regression check for the cross-scene exporter against the archived PourHotWater CUDA run."""
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

import faster
from faster import ROOT, digest, read, save


def check():
    source = ROOT / ".runtime/pourhotwater_rgb_sfm/static_keyframes/ready"
    thermal = ROOT / "data/generalization_20261124/PourHotWater/thermal"
    original = ROOT / "artifacts/pourhotwater_sfm_ir_refine/base"
    scores = ROOT / "reports/pourhotwater_sfm_ir_refine/scores/pourhotwater_sfm_ir_s0/base"
    manifest = read(source / "alignment.json")
    indices = (0, 807)
    records = {}
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
        work = Path(temporary)
        data = work / "data"
        for band in ("rgb", "thermal"):
            (data / band).mkdir(parents=True)
        (data / "points3d.ply").hardlink_to(source / "points3d.ply")
        for split in ("train", "test"):
            manifest[split] = [manifest[split][idx] for idx in indices]
            for row in manifest[split]:
                for band, folder in (("rgb", source / "rgb"), ("thermal", thermal)):
                    (data / band / row[band]).hardlink_to(folder / row[band])
        save(data / "alignment.json", manifest)
        pngs = work/"geometry/PourHotWater/aligned_png_sha256.json"
        save(pngs, {f"{band}/{row[band]}":digest(data/band/row[band]) for band in ("rgb","thermal")
                    for split in ("train","test") for row in manifest[split]})
        save(work / "geometry/PourHotWater/ready.json", dict(faster_dataset=str(data), train_frames=2, test_frames=2,
             aligned_png_sha256=digest(pngs), alignment_sha256=digest(data/"alignment.json"), points_sha256=digest(data/"points3d.ply")))
        with patch.object(faster, "HERE", work):
            job = faster.Experiment("PourHotWater")
        job.art = work / "art"
        job.config = work / "config.yaml"
        base = job.art / "base/final.pt"
        base.parent.mkdir(parents=True)
        base.hardlink_to(original / "final.pt")
        job.configure()
        job.record("train", checkpoint_sha256=digest(base))
        job.render("base")
        job.render("base")  # Existing archives must pass the idempotent reload path.
        for split in ("train", "test"):
            frozen = read(scores / (split + ".json"))
            with ZipFile(job.art / "base" / (split+"_rgb.zip")) as archive, ZipFile(original/"test_rgb.zip") as gold:
                for i, idx in enumerate(indices):
                    with Image.open(BytesIO(archive.read(f"{i:05d}.png"))) as image:
                        pred = np.asarray(image, dtype=np.int32)
                    with Image.open(data/"rgb"/manifest[split][i]["rgb"]) as image:
                        gt = np.asarray(image.convert("RGB"), dtype=np.int32)
                    sse = int(np.square(gt - pred).sum(dtype=np.int64))
                    psnr_diff = 10*np.log10(frozen["rows"][idx]["sse_u8"]/sse)
                    assert abs(psnr_diff) < .0002, (split, idx, psnr_diff)
                    row = dict(original_index=idx, psnr_difference_db=float(psnr_diff))
                    if split == "test":
                        with Image.open(BytesIO(gold.read(f"{idx:05d}.png"))) as image:
                            delta = np.abs(pred - np.asarray(image, dtype=np.int32))
                        row.update(max_pixel_code_difference=int(delta.max()), changed_channels=int(np.count_nonzero(delta)))
                        assert delta.max() <= 1 and np.mean(delta != 0) <= .001, row
                    records[f"{split}/{idx}"] = row
    return dict(scene="PourHotWater", checkpoint_sha256=digest(original/"final.pt"),
                native_exporter_sha256=digest(faster.__file__), rows=records, idempotent_rerun_passed=True)


if __name__ == "__main__":
    results = check()
    save(Path(__file__).with_suffix(".json"), results)
    print(results)
