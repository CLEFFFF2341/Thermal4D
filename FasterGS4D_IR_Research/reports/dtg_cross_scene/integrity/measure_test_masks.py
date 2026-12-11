"""Count held-out evaluation mask support from the two original bands, without any model input."""
import hashlib
import io
import os
from pathlib import Path
import sys

# Apply before importing NumPy or SciPy, including when invoked directly.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_results as audit


def accumulator():
    return dict(frames=0, nonempty_gradient_frames=0, gradient_samples=0, mask_pixels=0)


def add(result, nframes, nonempty, samples, pixels):
    result["frames"] += nframes
    result["nonempty_gradient_frames"] += nonempty
    result["gradient_samples"] += samples
    result["mask_pixels"] += pixels


def finalize(result, width, height):
    frames = result["frames"]
    result["mean_mask_area_fraction"] = result["mask_pixels"] / (width * height * frames)
    result["nonempty_gradient_frame_fraction"] = result["nonempty_gradient_frames"] / frames
    possible = 3 * (height * (width - 1) + width * (height - 1)) * frames
    result["gradient_sample_fraction_of_full_image_edges"] = result["gradient_samples"] / possible
    return result


def verified_image(source, aligned, key, width, height, raw_sha, aligned_sha):
    band, filename = key.split("/")
    original = (source / band / "images/1x" / filename).read_bytes()
    audit.same(hashlib.sha256(original).hexdigest(), raw_sha[key], key)
    resized = (aligned / key).read_bytes()
    audit.same(hashlib.sha256(resized).hexdigest(), aligned_sha[key], key)
    with Image.open(io.BytesIO(original)) as im:
        audit.same(im.size, (width * 2, height * 2), key)
        pixels = np.asarray(im.resize((width, height)).convert("RGB"))
    audit.require(np.array_equal(pixels, audit.decoded(resized)), ("resized original differs", key))
    return pixels.astype(np.float32) / 255


def measure(scene, archive, region):
    folder = audit.HERE / "geometry" / scene
    ready = archive.json(folder / "ready.json")
    manifest = archive.json(folder / "alignment.json", ready["alignment_sha256"])
    original_hashes = archive.json(folder / "source_png_sha256.json", ready["source_png_sha256"])
    hashes = archive.json(folder / "aligned_png_sha256.json", ready["aligned_png_sha256"])
    width, height = manifest["width"], manifest["height"]
    source, aligned = audit.RAW / scene, Path(ready["faster_dataset"])
    eligible, metadata = {}, {}
    for band in ("rgb", "thermal"):
        for fn in ("dataset.json", "metadata.json"):
            key = f"{band}/{fn}"
            audit.same(audit.sha(source / key), ready["source_split_and_metadata_sha256"][key], key)
        split = audit.read(source / band / "dataset.json")
        ids = set(split["val_ids"])
        audit.require(len(ids) == len(split["val_ids"]) and not ids.intersection(split["train_ids"]), (scene, band))
        eligible[band] = [n for n in split["ids"] if n in ids]
        audit.same(set(eligible[band]), ids, (scene, band))
        metadata[band] = audit.read(source / band / "metadata.json")
    groups = {s:accumulator() for s in ("all", "left", "right")}
    for frame, rgb_id, ir_id in zip(manifest["test"], eligible["rgb"], eligible["thermal"], strict=True):
        audit.same((frame["rgb"], frame["thermal"]), (rgb_id + ".png", ir_id + ".png"), scene)
        rgb_meta, ir_meta = metadata["rgb"][rgb_id], metadata["thermal"][ir_id]
        audit.same((rgb_meta["camera_id"], rgb_meta["warp_id"]), (ir_meta["camera_id"], ir_meta["warp_id"]), rgb_id)
        side = audit.side(rgb_id)
        audit.same(side, audit.side(ir_id), ir_id)
        rgb, thermal = [verified_image(source, aligned, f"{band}/{frame[band]}", width, height, original_hashes, hashes)
                        for band in ("rgb", "thermal")]
        mask = region(rgb, thermal)["dark_thermal_structure"]
        pixels = int(mask.sum())
        samples = 3 * (int((mask[:, :-1] & mask[:, 1:]).sum()) + int((mask[:-1] & mask[1:]).sum()))
        for name in ("all", side):
            add(groups[name], 1, int(samples > 0), samples, pixels)
    audit.same(groups["all"]["frames"], ready["test_frames"], scene)
    return dict(geometry_receipt_sha256=audit.sha(folder / "ready.json"), alignment_sha256=ready["alignment_sha256"],
                original_png_hash_manifest_sha256=ready["source_png_sha256"], resized_png_hash_manifest_sha256=ready["aligned_png_sha256"],
                official_split_and_metadata_sha256=ready["source_split_and_metadata_sha256"],
                totals=finalize(groups["all"], width, height),
                camera={s:finalize(groups[s], width, height) for s in ("left", "right")})


def main():
    reference = audit.git("rev-parse", "HEAD").decode().strip()
    archive = audit.Archive(reference)
    coverage = archive.json(audit.ROOT / "reports/generalization_20261124/PourHotWater/data/roi_coverage.json")
    mask_sha = coverage["metric_source_sha256"]
    region = audit.mask_function(archive.archived_source(audit.METRIC, mask_sha))
    totals = accumulator()
    records = {}
    for scene in audit.official():
        records[scene] = measure(scene, archive, region)
        row = records[scene]["totals"]
        add(totals, row["frames"], row["nonempty_gradient_frames"], row["gradient_samples"], row["mask_pixels"])
        print(scene, row, flush=True)
    report = dict(scope="All eleven additional official DTG held-out RGB/thermal splits, evaluated at 320x240",
                  input_revision=reference, mask_source=audit.rel(audit.METRIC), mask_source_sha256=mask_sha,
                  verification_script_sha256=audit.sha(Path(__file__)), scoring_dependence="Ground truth RGB and palette thermal images only",
                  definition="Count a horizontal or vertical adjacency only when both pixels belong to dark_thermal_structure. Each contributes three RGB-channel gradient samples. Mean area includes every held-out frame.",
                  scenes=records, pooled=finalize(totals, 320, 240),
                  empty_scenes=[s for s,r in records.items() if r["totals"]["gradient_samples"] == 0],
                  scenes_with_empty_frames=[s for s,r in records.items() if r["totals"]["nonempty_gradient_frames"] < r["totals"]["frames"]])
    audit.save(audit.DEST / "test_mask_support.json", report)


if __name__ == "__main__":
    main()
