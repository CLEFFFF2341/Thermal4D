"""Compare frozen checkpoints on both observed and held-out cameras at every timestamp."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from render import HERE, OUTPUT, JOB, digest, read
import evaluate_temporal_anchor_filter as metrics
import numpy as np
from PIL import Image

ARMS = ("dtg", "faster_base", "faster_refined")


def decode(raw):
    with Image.open(io.BytesIO(raw)) as image:
        assert image.mode == "RGB" and image.size == (320, 240)
        return np.asarray(image, dtype=np.float32) / np.float32(255)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def summarize(rows, subset):
    selected = [row for row in rows if subset(row)]
    return {arm: float(np.mean([r["psnr"][arm] for r in selected], dtype=np.float32)) for arm in ARMS}


def main():
    previous = JOB.report.parent
    source = {
        "registered_gt": previous / "data/aligned_png_sha256.json",
        "manifest": JOB.manifest,
        "dtg_test": previous / "dtg/render.json",
        "faster_base": JOB.report / "native.json",
        "faster_refined": JOB.report / "refined_native.json",
        "old_frames": previous / "native_evaluation/quality/per_view.json",
        "official_quality": previous / "native_evaluation/quality/result.json",
        "native_dtg_weights": previous / "dtg/train.json",
        "psnr_code": Path(metrics.__file__),
        "render_code": HERE / "render.py",
    }
    for arm in ARMS:
        source[f"{arm}_render_exit"] = HERE / "process" / arm / "exit.json"
        assert read(source[f"{arm}_render_exit"])["actual_exit_code"] == 0
    old_frames = read(source["old_frames"])
    assert digest(source["old_frames"]) == read(source["official_quality"])["per_view_sha256"]
    ref = {arm: read(source[arm]) for arm in ARMS[1:]}
    orig = read(source["dtg_test"])["png_sha256"]
    gt_hashes = read(source["registered_gt"])
    manifest = JOB.split()
    train_root = OUTPUT / "dtg/train/ours_30000/train_rgb"
    test_root = JOB.output / "dtg/test/ours_30000/test_rgb"
    train = {"dtg": train_root / "renders", **{arm: OUTPUT / arm for arm in ARMS[1:]}}
    test = {"dtg": test_root / "renders", **{arm: Path(ref[arm]["pred_root"]) for arm in ARMS[1:]}}
    rows = []
    archive = HERE / "native_train_rgb.zip"
    temporary = archive.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as packed:
        for split, predictions, native_truth in (("train", train, train_root / "gt"), ("test", test, test_root / "gt")):
            for i, item in enumerate(manifest[split]):
                name = f"{i:05d}.png"
                gt = JOB.data / "rgb" / item["rgb"]
                gt_hash = digest(gt)
                assert gt_hash == gt_hashes["rgb/" + item["rgb"]]
                expected = decode(gt.read_bytes())
                assert np.array_equal(expected, decode((native_truth / name).read_bytes()))
                sides = [s for s in ("left", "right") if f"_{s}_" in item["rgb"]]
                assert len(sides) == 1
                assert int(item["rgb"].rsplit("_", 1)[1][:-4]) == i
                psnr, hashes = {}, {}
                for arm, directory in predictions.items():
                    path = directory / name
                    raw = path.read_bytes()
                    hashes[arm] = hashlib.sha256(raw).hexdigest()
                    psnr[arm] = metrics.psnr(decode(raw), expected)
                    if split == "train":
                        packed.writestr(f"{arm}/{name}", raw)
                    else:
                        native_hash = orig["rgb_renders"][name] if arm == "dtg" else ref[arm]["png_sha256"][name]
                        assert hashes[arm] == native_hash
                        if arm in old_frames[name]:
                            assert psnr[arm] == old_frames[name][arm]["full"]["PSNR"]
                rows.append(dict(index=i, split=split, side=sides[0], timestamp=item["timestamp"],
                                 rgb=item["rgb"], gt_sha256=gt_hash, prediction_sha256=hashes, psnr=psnr))
    with temporary.open("rb+") as f:
        os.fsync(f.fileno())
    os.replace(temporary, archive)
    with zipfile.ZipFile(archive) as packed:
        assert len(packed.namelist()) == 3 * 808
        for row in rows[:808]:
            for arm in ARMS:
                assert hashlib.sha256(packed.read(f"{arm}/{row['index']:05d}.png")).hexdigest() == row["prediction_sha256"][arm]
    by_split, contrast = {}, {}
    for split in ("train", "test"):
        by_split[split] = {side: summarize(rows, lambda r: r["split"] == split and (side == "all" or side == r["side"]))
                           for side in ("all", "left", "right")}
    for train, test_view in zip(rows[:808], rows[808:], strict=True):
        assert train["index"] == test_view["index"] and train["timestamp"] == test_view["timestamp"]
        assert train["side"] != test_view["side"]
    for side in ("all", "left", "right"):
        seen, held = (by_split[s][side] for s in ("train", "test"))
        contrast[side] = {
            "train_minus_test": {k: seen[k] - held[k] for k in ARMS},
            "refined_minus_dtg_training_views": seen["faster_refined"] - seen["dtg"],
            "refined_minus_dtg_held_out_views": held["faster_refined"] - held["dtg"],
            "excess_seen_to_held_gap_faster_vs_dtg": (
                seen["faster_refined"] - held["faster_refined"] - seen["dtg"] + held["dtg"]),
        }
    write_json(HERE / "per_view.json", rows)
    write_json(HERE / "result.json", dict(scene=JOB.scene, train_views=808, test_views=808, same_time_pairs=808,
              side_count_per_split={"left":404, "right":404}, metric="arithmetic mean of per-view RGB PSNR, dB",
              psnr=by_split, contrasts=contrast, fit_frames_sha256=digest(HERE / "per_view.json"),
              training_predictions_zip_sha256=digest(archive),
              sources_sha256={k:digest(p) for k,p in source.items()}))


if __name__ == "__main__":
    main()
