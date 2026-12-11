"""Partition the native 30k FasterGS4D+IR minus DTG training-view RGB squared-error gap."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from reports.pourhotwater_training_controls.verification import audit as verify
import numpy as np

FIT = HERE.parent / "fit"
MODELS = {"dtg": "dtg", "faster_base": "baseline"}
CAMERAS = ("all", "left", "right")
PIXELS = 320 * 240


def frame_anchors():
    result = {}
    hashes = {}
    for model, name in MODELS.items():
        meta_path = verify.HERE / f"{name}.json"
        meta = verify.read(meta_path)
        path = verify.bound(verify.HERE / f"{name}_frames.json", meta["per_view_sha256"])
        rows = [r for r in verify.read(path) if r["split"] == "train"]
        verify.require([r["index"] for r in rows] == list(range(808)), "Historical training-view order")
        result[model] = rows
        hashes[model] = dict(audit_sha256=verify.sha(meta_path), per_view_sha256=meta["per_view_sha256"])
    return result, hashes


def add_cell(totals, side, partition, name, mask, loss_maps):
    values = np.array([mask.sum(), *(loss[mask].sum(dtype=np.int64) for loss in loss_maps)], dtype=np.int64)
    for key in ("all", side):
        totals[partition, key, name] += values


def group_report(totals, partition, labels):
    pool = totals[partition, "all", "all_pixels"]
    out = {}
    for side in CAMERAS:
        side_total = totals[partition, side, "all_pixels"]
        parts = {}
        for name in ("all_pixels", *labels):
            count, dtg, faster = map(int, totals[partition, side, name])
            parts[name] = dict(pixels=count, dtg_sse=dtg, faster_base_sse=faster, extra_sse=faster-dtg,
                area_share_of_all_pixels=count/int(pool[0]),
                share_of_all_extra_sse=(faster-dtg)/int(pool[2]-pool[1]),
                area_share_within_camera=count/int(side_total[0]),
                extra_sse_share_within_camera=(faster-dtg)/int(side_total[2]-side_total[1]))
        np.testing.assert_array_equal(sum(totals[partition, side, name] for name in labels), side_total)
        out[side] = parts
    return out


def channel_offset_report(cells, offset_numerators):
    # For each frame and channel, the least-squares constant offset is mean(prediction - GT).
    # Its SSE contribution is sum(residual)**2 / image_pixel_count. All frames have equal size.
    report = {}
    for side in CAMERAS:
        full = cells[side]["all_pixels"]
        models = {}
        for arm in MODELS:
            raw = full[arm+"_sse"]
            removed = [int(x)/PIXELS for x in offset_numerators[side, arm]]
            models[arm] = dict(sse_before=raw, explained_sse_rgb=removed, explained_total=sum(removed),
                               explained_share=sum(removed)/raw, centered_sse=raw-sum(removed))
        extra = models["faster_base"]["centered_sse"] - models["dtg"]["centered_sse"]
        report[side] = dict(models=models, original_extra_sse=full["extra_sse"], centered_extra_sse=extra,
                            fraction_of_original_extra_sse_remaining=extra/full["extra_sse"])
    return report


def main():
    manifest, gt_hashes, provenance = verify.ground_truth()
    anchors, anchor_hashes = frame_anchors()
    fit = verify.read(FIT / "result.json")
    fit_views = verify.read(verify.bound(FIT / "per_view.json", fit["fit_frames_sha256"]))
    fit_train = [r for r in fit_views if r["split"] == "train"]
    archive = verify.bound(FIT / "native_train_rgb.zip", fit["training_predictions_zip_sha256"])
    region = verify.reference_functions(verify.METRIC_SOURCE.read_bytes())["region_masks"]

    @lru_cache(maxsize=16)
    def image(split, i, band="rgb"):
        filename = manifest[split][i][band]
        return verify.png((verify.DATA / band / filename).read_bytes(), gt_hashes[band+"/"+filename])

    totals = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    offset_numerators = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    frames = defaultdict(int)
    temporal = (("neighboring_training_gt", "train", 2), ("nearer_heldout_gt", "test", 1))
    with ZipFile(archive) as packed:
        for i, (row, fit_row) in enumerate(zip(manifest["train"], fit_train, strict=True)):
            side = verify.camera(row["rgb"])
            verify.require(row["rgb"] == fit_row["rgb"] and i == fit_row["index"] and side == fit_row["side"],
                           "Manifest and native fit record disagree")
            gt = image("train", i)
            thermal = image("train", i, "thermal")
            roi = region(gt.astype(np.float32)/255, thermal.astype(np.float32)/255)["dark_thermal_structure"]
            whole = np.ones_like(roi)
            loss_maps = []
            for arm in MODELS:
                native = verify.png(packed.read(f"{arm}/{i:05d}.png"), fit_row["prediction_sha256"][arm])
                residual = native.astype(np.int16) - gt
                loss = np.square(residual, dtype=np.int32).sum(axis=2, dtype=np.int32)
                anchor = anchors[arm][i]
                verify.require(anchor["rgb"] == row["rgb"] and anchor["sse_u8"] == int(loss.sum(dtype=np.int64)),
                               f"Original per-frame integer SSE mismatch: {arm} {i}")
                loss_maps.append(loss)
                channel_numerators = np.square(residual.sum(axis=(0, 1), dtype=np.int64))
                for key in ("all", side):
                    offset_numerators[key, arm] += channel_numerators
                if i == 0:
                    centered = residual - residual.mean(axis=(0, 1))
                    np.testing.assert_allclose(np.square(centered).sum(),
                                               anchor["sse_u8"] - channel_numerators.sum()/PIXELS, rtol=1e-12)
            frames["roi"] += 1
            for label, mask in (("all_pixels", whole), ("inside", roi), ("outside", ~roi)):
                add_cell(totals, side, "roi", label, mask, loss_maps)
            for partition, split, offset in temporal:
                if not offset <= i < len(manifest[split])-offset:
                    continue
                neighbors = (i-offset, i+offset)
                verify.require(all(verify.camera(manifest[split][j]["rgb"]) == side for j in neighbors),
                               "Temporal comparison used different camera locations")
                delta = np.abs(image(split, neighbors[0]).astype(np.int16) - image(split, neighbors[1])).sum(axis=2)
                frames[partition] += 1
                for label, mask in (("all_pixels", whole), ("le4", delta <= 12),
                                    ("4to16", (delta > 12) & (delta <= 48)), ("gt16", delta > 48)):
                    add_cell(totals, side, partition, label, mask, loss_maps)

    cells = group_report(totals, "roi", ("inside", "outside"))
    verify.require(dict(frames) == {"roi":808, "neighboring_training_gt":804, "nearer_heldout_gt":806},
                   "Unexpected group frame count")
    output = dict(scene="PourHotWater", models=["DTG 30k", "FasterGS4D+IR 30k seed 0, before RGB refinement"],
        size=[320, 240], frame_counts=dict(frames), side_frames={"left":404, "right":404},
        units="Pooled RGB SSE in squared uint8 codes. Extra SSE = FasterGS4D+IR minus DTG, signed.",
        provenance=dict(**provenance, train_archive_sha256=fit["training_predictions_zip_sha256"],
                        fit_views_sha256=fit["fit_frames_sha256"], frame_sse=anchor_hashes,
                        audit_script_sha256=verify.sha(Path(__file__))),
        dark_thermal_structure=cells,
        temporal_definition="Same camera. Mean absolute RGB channel difference of the two neighboring GT images, in codes. "
                            "Training neighbors use i-2 and i+2. Held-out neighbors use i-1 and i+1 for post-hoc grouping. "
                            "Each denominator uses only frames with both neighbors.",
        temporal_variation={label:group_report(totals, label, ("le4","4to16","gt16")) for label, _, _ in temporal},
        color_offset_definition="Post-hoc least-squares constant offset for each model, image and RGB channel, "
                                "estimated from that image's GT. Continuous centered values without clipping. "
                                "Frozen model predictions and official scores are unchanged.",
        per_frame_channel_offsets=channel_offset_report(cells, offset_numerators))
    verify.save(HERE / "audit.json", output)
    for side, r in output["per_frame_channel_offsets"].items():
        print(side, "centered/original extra SSE:", r["fraction_of_original_extra_sse_remaining"])
    print("Outside ROI:", cells["all"]["outside"]["share_of_all_extra_sse"])


if __name__ == "__main__":
    main()
