"""Check all four native PNG archives and pair DTG and FasterGS4D+IR by official camera/time."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import save
from reports.pourhotwater_rgb_repair.compare import geometry_error
from reports.pourhotwater_sfm_dtg.score import decode, model_files
from reports.pourhotwater_rgb_only.evaluate import summarize
from reports.pourhotwater_training_controls.verification import audit

FASTER = ROOT / "reports/pourhotwater_sfm_ir_refine"
MODEL = "pourhotwater_sfm_ir_s0"
PAIRS = {
    "dtg_minus_faster_at_30k": ("dtg_base", "faster_base"),
    "dtg_minus_faster_after_polish": ("dtg_refined", "faster_refined"),
    "dtg_polish_effect": ("dtg_refined", "dtg_base"),
    "faster_polish_effect": ("faster_refined", "faster_base"),
}


def load_records(manifest, origins):
    records, signatures = {}, {}
    sparse = audit.read(ROOT/"reports/pourhotwater_rgb_repair/selection.json")["candidates"]["pourhotwater_sfm_rgb_s0"]
    faster_train = audit.read(ROOT/"reports"/MODEL/"run.json")
    for family in ("dtg", "faster"):
        for stage in ("base", "refined"):
            label = family+"_"+stage
            parent = (HERE/"scores" if family == "dtg" else FASTER/"scores"/MODEL)/stage
            records[label], signatures[label] = {}, {}
            for split in ("train", "test"):
                path = parent / (split+".json")
                record = audit.read(path)
                assert record["stage"] == stage and record["split"] == split and record["origins"] == origins
                assert record["cameras_sha256"] == sparse["cameras_sha256"]
                assert record["points_sha256"] == sparse["initial_points_sha256"]
                if family == "dtg":
                    assert record["model_sha256"] == model_files(stage)
                    audit.bound(HERE/("train.json" if stage == "base" else "polish.json"), record["weights_receipt_sha256"])
                    assert record["original_ground_truth_pixel_parity"] and record["camera_checks"]["finite_rgb_and_thermal"]
                else:
                    assert record["base_sha256"] == faster_train["checkpoint"]["sha256"]
                    expected = faster_train["checkpoint"]["sha256"] if stage == "base" else audit.read(FASTER/"refine_ir.json")["checkpoint_sha256"]
                    assert record["checkpoint_sha256"] == expected
                for index, (row, frame) in enumerate(zip(record["rows"], manifest[split], strict=True)):
                    assert row["index"] == index and row["rgb"] == frame["rgb"] and row["camera"] == audit.camera(frame["rgb"])
                records[label][split] = record
                signatures[label][split] = audit.sha(path)
    return records, signatures


def verify_test(records, manifest, hashes):
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    names = [f"{i:05d}.png" for i in range(808)]
    verified = {}
    with ExitStack() as stack:
        archives = {}
        for label, splits in records.items():
            binding = splits["test"]["predictions"]
            archive = stack.enter_context(ZipFile(audit.bound(ROOT/binding["path"], binding["sha256"])))
            assert sorted(archive.namelist()) == names
            archives[label] = archive
            verified[label] = binding
        for index, (frame, name) in enumerate(zip(manifest["test"], names, strict=True)):
            targets = {}
            for kind in ("rgb", "thermal"):
                key = kind+"/"+frame[kind]
                targets[kind] = audit.png((audit.DATA/key).read_bytes(), hashes[key])
            gt = targets["rgb"]
            mask = region(gt.astype(np.float32)/255, targets["thermal"].astype(np.float32)/255)["dark_thermal_structure"]
            mx, my = mask[:,1:] & mask[:,:-1], mask[1:] & mask[:-1]
            for label, archive in archives.items():
                row = records[label]["test"]["rows"][index]
                check = geometry_error(gt, decode(archive.read(name)), mx, my)
                assert check["sse_u8"] == row["sse_u8"] and check["gradient_sum_u8"] == row["gradient_sum_u8"]
                assert 3*int(mx.sum()+my.sum()) == row["gradient_samples"] and abs(check["psnr_db"]-row["psnr_db"]) < 1e-10
    return verified


def group(records, split, side):
    groups = {model:[r for r in partitions[split]["rows"] if side == "all" or r["camera"] == side]
              for model, partitions in records.items()}
    anchor = groups["dtg_base"]
    mask_counts = np.asarray([r["gradient_samples"] for r in anchor], dtype=np.int64)
    blocks = np.asarray([r["index"]//32 for r in anchor], dtype=np.int64)
    block_count = int(blocks.max())+1
    draws = np.random.default_rng(20261114).integers(0, block_count, size=(2000, block_count))

    def block_sums(data):
        return np.bincount(blocks, weights=data, minlength=block_count)[draws].sum(axis=1)

    nframes = block_sums(np.ones(len(anchor)))
    ngrad = block_sums(mask_counts)
    means, sample_scores = {}, {}
    for model, part in groups.items():
        assert all(a["index"] == b["index"] and a["gradient_samples"] == b["gradient_samples"]
                   for a,b in zip(anchor,part,strict=True))
        means[model] = summarize(part)
        previous = records[model][split]["score"][side]
        assert means[model]["frames"] == previous["frames"]
        assert all(abs(means[model][k]-previous[k]) < 1e-9 for k in ("psnr_db", "dark_thermal_edge_gradient_mae"))
        sample_scores[model] = dict(psnr_db=block_sums([r["psnr_db"] for r in part])/nframes,
                                   dark_thermal_edge_gradient_mae=block_sums([r["gradient_sum_u8"] for r in part])/(255*ngrad))
    diffs = {}
    for contrast, (a,b) in PAIRS.items():
        diffs[contrast] = {metric:dict(difference=means[a][metric]-means[b][metric],
                            ci95=np.quantile(sample_scores[a][metric]-sample_scores[b][metric], [.025,.975]).tolist())
                           for metric in ("psnr_db", "dark_thermal_edge_gradient_mae")}
    return dict(frames=len(anchor), gradient_samples=int(mask_counts.sum()), models=means, differences=diffs)


def timings():
    records = [HERE/"train.json", HERE/"polish.json", ROOT/"reports"/MODEL/"run.json", FASTER/"refine_ir.json"]
    dtg, polish, faster, refined = [audit.read(path) for path in records]
    result = {}
    arms = (("dtg", dtg, polish), ("faster", faster, refined))
    for label, base, endpoint in arms:
        initial = float(base["seconds_including_preload_and_save"])
        solver = float(endpoint["seconds"])
        export_total = float(endpoint["seconds_including_export"])
        assert initial > 0 and export_total >= solver > 0
        result[label+"_base"] = dict(training_seconds=initial, cumulative_seconds=initial)
        result[label+"_refined"] = dict(training_seconds=initial, polish_seconds_without_export=solver,
                                         polish_seconds_including_export=export_total, cumulative_seconds=initial+export_total)
    result["dtg_process_seconds_all_training_attempts"] = float(dtg["all_attempts_seconds"])
    result["dtg_cumulative_including_all_training_attempts"] = float(dtg["all_attempts_seconds"])+result["dtg_refined"]["polish_seconds_including_export"]
    result["source_sha256"] = {p.relative_to(ROOT).as_posix():audit.sha(p) for p in records}
    return result


def main():
    manifest, hashes, origins = audit.ground_truth()
    records, signatures = load_records(manifest, origins)
    archive_checks = verify_test(records, manifest, hashes)
    scores = {split:{side:group(records, split, side) for side in ("all","left","right")} for split in ("train","test")}
    final = dict(splits=scores, times=timings(), test_archive_checks=archive_checks, score_sha256=signatures,
                 origins=origins, script_sha256=audit.sha(__file__),
                 error_convention="Mean framewise 8-bit RGB PSNR; absolute signed-gradient difference pooled across three channels and valid adjacent masked pixels.",
                 timing_convention="Per-model retained 30k wall seconds including preload/save, plus three training-only RGB passes including export. Camera/PLY preparation, parity checks, rendering, scoring are excluded.",
                 bootstrap="2,000 paired resamples of chronological 32-time-index blocks; seed 20261114.")
    save(HERE/"comparison.json", final)
    print(json.dumps(dict(test=scores["test"]["all"], times=final["times"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
