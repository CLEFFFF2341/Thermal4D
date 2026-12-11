"""Independently verify the saved RGB predictions and score the corrected-camera 2×2 comparison."""
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import save
from reports.pourhotwater_training_controls.verification import audit
from reports.pourhotwater_rgb_repair.compare import geometry_error
from reports.pourhotwater_rgb_only.evaluate import summarize

RGB = "pourhotwater_sfm_rgb_s0"
IR = "pourhotwater_sfm_ir_s0"
REPAIR = ROOT / "reports/pourhotwater_rgb_repair"
SPLITS = ("train", "test")
CONTRASTS = {
    "IR_before_refinement": {"ir_base": 1, "rgb_base": -1},
    "IR_after_refinement": {"ir_refined": 1, "rgb_refined": -1},
    "refinement_with_IR": {"ir_refined": 1, "ir_base": -1},
    "refinement_without_IR": {"rgb_refined": 1, "rgb_base": -1},
    "combined_vs_rgb_base": {"ir_refined": 1, "rgb_base": -1},
    "combined_vs_published_dtg": {"ir_refined": 1, "original_dtg": -1},
    "interaction": {"ir_refined": 1, "ir_base": -1, "rgb_refined": -1, "rgb_base": 1},
}


def load_stages(origins):
    stages, sources = {}, {}
    for arm, folder in (
            ("rgb_base", REPAIR/RGB),
            ("rgb_refined", HERE/"scores"/RGB/"rgb_refined"),
            ("ir_base", HERE/"scores"/IR/"base"),
            ("ir_refined", HERE/"scores"/IR/"refined")):
        stages[arm], sources[arm] = {}, {}
        for split in SPLITS:
            file = folder / (f"{split}_30000.json" if arm == "rgb_base" else f"{split}.json")
            record = audit.read(file)
            assert record["origins"] == origins and record["split"] == split
            stages[arm][split] = record
            sources[arm][split] = audit.sha(file)
    dtg_path = audit.HERE / "dtg.json"
    dtg = audit.read(dtg_path)
    assert all(dtg[key] == value for key, value in origins.items())
    rows_path = audit.bound(audit.HERE/"dtg_frames.json", dtg["per_view_sha256"])
    rows = audit.read(rows_path)
    stages["original_dtg"] = {}
    for split in SPLITS:
        split_rows = [dict(r, psnr_db=r["psnr"]) for r in rows if r["split"] == split]
        means = dtg["summary"][split]
        scores = {side: dict(frames=d["frames"], psnr_db=d["psnr"], dark_thermal_edge_gradient_mae=d["roi_gradient_mae"])
                  for side, d in means.items()}
        stages["original_dtg"][split] = dict(rows=split_rows, score=scores)
    sources["original_dtg"] = dict(receipt=audit.sha(dtg_path), rows=dtg["per_view_sha256"])
    for arm in ("rgb_refined", "ir_refined"):
        baseline = arm.replace("refined", "base")
        for split in SPLITS:
            assert stages[arm][split]["base_sha256"] == stages[baseline][split]["checkpoint_sha256"]
    return stages, sources


def verify_test_archives(stages, manifest, hashes):
    masks = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    names = {f"{i:05d}.png" for i in range(808)}
    archive_hashes = {}
    with ExitStack() as stack:
        archives = {}
        for arm in ("rgb_base", "rgb_refined", "ir_base", "ir_refined"):
            info = stages[arm]["test"]["predictions"]
            file = audit.bound(ROOT/info["path"], info["sha256"])
            archive_hashes[arm] = info["sha256"]
            archive = stack.enter_context(ZipFile(file))
            assert set(archive.namelist()) == names and len(archive.namelist()) == len(names)
            archives[arm] = archive
        for index, frame in enumerate(manifest["test"]):
            ground = {}
            for kind in ("rgb", "thermal"):
                key = f"{kind}/{frame[kind]}"
                ground[kind] = audit.png((audit.DATA/key).read_bytes(), hashes[key])
            target = ground["rgb"]
            mask = masks(target.astype(np.float32)/255, ground["thermal"].astype(np.float32)/255)["dark_thermal_structure"]
            mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
            for arm, archive in archives.items():
                with Image.open(BytesIO(archive.read(f"{index:05d}.png"))) as image:
                    assert image.size == (320, 240) and image.mode == "RGB"
                    actual = geometry_error(target, np.asarray(image), mx, my)
                row = stages[arm]["test"]["rows"][index]
                assert row["gradient_samples"] == 3*int(mx.sum()+my.sum())
                assert actual["sse_u8"] == row["sse_u8"] and actual["gradient_sum_u8"] == row["gradient_sum_u8"]
                assert abs(actual["psnr_db"] - row["psnr_db"]) < 1e-10
    return archive_hashes


def compare(rows, side):
    selected = {arm: [r for r in part if side == "all" or r["camera"] == side] for arm, part in rows.items()}
    mapped = selected["rgb_base"]
    blocks = np.array([r["index"]//32 for r in mapped])
    draws = np.random.default_rng(20261114).integers(0, int(blocks.max())+1, size=(2000, int(blocks.max())+1))

    def sampled_sum(values):
        return np.bincount(blocks, weights=values)[draws].sum(axis=1)

    pixel_counts = np.array([r["gradient_samples"] for r in mapped])
    boot_pixels = sampled_sum(pixel_counts)
    boot_frames = sampled_sum(np.ones(len(mapped)))
    models, reps = {}, {}
    for arm, part in selected.items():
        models[arm] = summarize(part)
        psnr = np.array([r["psnr_db"] for r in part])
        grad = np.array([r["gradient_sum_u8"] for r in part])
        reps[arm] = dict(psnr_db=sampled_sum(psnr)/boot_frames,
                         dark_thermal_edge_gradient_mae=sampled_sum(grad)/(255*boot_pixels))
    contrasts = {}
    for name, weights in CONTRASTS.items():
        stats = {}
        for metric in ("psnr_db", "dark_thermal_edge_gradient_mae"):
            diff = sum(models[arm][metric]*coef for arm, coef in weights.items())
            draws_diff = sum(reps[arm][metric]*coef for arm, coef in weights.items())
            stats[metric] = dict(difference=diff, ci95=np.quantile(draws_diff, [.025, .975]).tolist())
        contrasts[name] = stats
    return dict(frames=len(mapped), gradient_samples=int(pixel_counts.sum()), models=models, differences=contrasts)


def main():
    manifest, hashes, origins = audit.ground_truth()
    stages, sources = load_stages(origins)
    archive_hashes = verify_test_archives(stages, manifest, hashes)
    groups = {}
    for split in SPLITS:
        rows = {arm: value[split]["rows"] for arm, value in stages.items()}
        reference = rows["rgb_base"]
        for arm, part in rows.items():
            for index, (row, orig, frame) in enumerate(zip(part, reference, manifest[split], strict=True)):
                assert row["index"] == orig["index"] == index and row["rgb"] == orig["rgb"] == frame["rgb"]
                assert row["camera"] == orig["camera"] == audit.camera(frame["rgb"])
                assert row["gradient_samples"] == orig["gradient_samples"]
        groups[split] = {side: compare(rows, side) for side in ("all", "left", "right")}
        for side, results in groups[split].items():
            for arm, actual in results["models"].items():
                previous = stages[arm][split]["score"][side]
                assert actual["frames"] == previous["frames"]
                for metric in ("psnr_db", "dark_thermal_edge_gradient_mae"):
                    assert abs(actual[metric]-previous[metric]) < 1e-9
    result = dict(splits=groups, archive_sha256=archive_hashes, readings_sha256=sources,
                  scorer_sha256=audit.sha(__file__), origins=origins, contrasts=CONTRASTS,
                  bootstrap="2,000 paired draws of chronological nonoverlapping 32-time-index blocks, seed 20261114. "
                            "Per camera, use its frames within the same sampled blocks. Intervals describe this sequence.")
    save(HERE/"comparison.json", result)
    print(json.dumps(groups["test"]["all"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
