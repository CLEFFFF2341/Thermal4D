"""Score native FasterGS4D+IR predictions independently of a DTG run and summarize the eleven scenes."""
import argparse
import ctypes
import gzip
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
if __name__ == "__main__" and os.name == "nt":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read, save
from reports.dtg_cross_scene import evaluate_suite as evaluator
from reports.dtg_cross_scene.suite import SCENES
from deployment.run_center_mixture_split import split_lock

MODELS = ("faster_base", "faster_refined")
PSNR, EDGE = evaluator.PSNR, evaluator.EDGE
SPLITS = ("train", "test")


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def aggregate(rows):
    count = sum(row["gradient_samples"] for row in rows)
    models = {}
    for model in MODELS:
        numerator = sum(row[model]["gradient_sum_u8"] for row in rows)
        models[model] = {PSNR: float(np.mean([row[model][PSNR] for row in rows])),
                         EDGE: numerator / (255 * count) if count else None}
    return dict(frames=len(rows), gradient_samples=count,
                mask_fraction=sum(row["masked_pixels"] for row in rows)/(320*240*len(rows)),
                models=models)


def score_scene(scene):
    report = HERE / scene / "faster"
    geo_file = HERE / "geometry" / scene / "ready.json"
    geo = read(geo_file)
    data = ROOT / geo["faster_dataset"]
    png_file = geo_file.with_name("aligned_png_sha256.json")
    require(digest(png_file) == geo["aligned_png_sha256"], png_file)
    require(digest(data / "alignment.json") == geo["alignment_sha256"], "camera digest")
    require(digest(data / "points3d.ply") == geo["points_sha256"], "sparse points")
    manifest, hashes = read(data / "alignment.json"), read(png_file)
    receipt_files = {name: report / (name + ".json") for name in ("train", "polish", "render_base", "render_refined")}
    records = {name: read(path) for name, path in receipt_files.items()}
    receipt_sha = {name: digest(path) for name, path in receipt_files.items()}
    geo_sha = digest(geo_file)
    config_sha = digest(ROOT / "configs/dtg_cross_scene" / scene / "faster.yaml")
    for record in records.values():
        require((record["status"], record["scene"], record["geometry_sha256"], record["points_sha256"],
                 record["cameras_sha256"], record["config_sha256"]) ==
                ("complete", scene, geo_sha, geo["points_sha256"], geo["alignment_sha256"], config_sha), "method geometry")
    train, polish = records["train"], records["polish"]
    expected_rgb = {row["rgb"]: hashes["rgb/" + row["rgb"]] for row in manifest["train"]}
    require((train["seed"], train["iterations"], train["thermal_weight"]) == (0, 30000, .1), "training budget")
    require(polish["training_receipt_sha256"] == receipt_sha["train"]
            and polish["source_checkpoint_sha256"] == train["checkpoint_sha256"], "refinement base model")
    require((polish["optimization_epochs"], polish["rgb_view_visits"], polish["thermal_images_opened"],
             polish["test_images_opened"], polish["changed_parameter"]) ==
            (3, 3*len(expected_rgb), 0, 0, "gaussians._spatial_means"), "three RGB-only passes")
    require({Path(k).name:v for k,v in polish["training_rgb_sha256"].items()} == expected_rgb, "refinement images")

    sources = {}
    archives = {split: {} for split in SPLITS}
    for stage, source in (("base", "train"), ("refined", "polish")):
        render = records["render_" + stage]
        art = ROOT / "artifacts/dtg_cross_scene" / scene / "faster" / stage
        require(render["stage"] == stage and render["weights_receipt_sha256"] == receipt_sha[source], stage)
        require(digest(art / "final.pt") == render["checkpoint_sha256"] == records[source]["checkpoint_sha256"], "weights")
        for split in SPLITS:
            entry = render["predictions"][split]
            path = art / (split + "_rgb.zip")
            require(path == ROOT / entry["path"] and digest(path) == entry["sha256"] and
                    entry["frames"] == len(manifest[split]) == geo[split+"_frames"] == train[split+"_frames"], path)
            sources[path.relative_to(ROOT).as_posix()] = entry["sha256"]
            archives[split]["faster_" + stage] = path

    rows = {split: evaluator.score_split(data, manifest[split], hashes, archives[split]) for split in SPLITS}
    groups = {}
    for split, items in rows.items():
        groups[split] = {"all": aggregate(items)}
        for camera in dict.fromkeys(r["camera"] for r in items):
            groups[split][camera] = aggregate([r for r in items if r["camera"] == camera])
    t = train["seconds_including_preload_and_save"]
    p = polish["seconds_including_export"]
    require(t + p == polish["cumulative_seconds"], "cumulative wall time")
    times = dict(train=t, polish=p, cumulative=t+p, train_all_attempts=train["all_attempts_seconds"],
                 cumulative_all_attempts=train["all_attempts_seconds"]+p)
    packed = gzip.compress(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    dest = report / "metric_rows.json.gz"
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(packed)
    temp.replace(dest)
    save(report / "metrics.json", dict(status="complete", scene=scene, seed=0, iterations=30000, optimization_epochs=3,
         geometry_sha256=geo_sha, config_sha256=config_sha, receipt_sha256=receipt_sha, prediction_sha256=sources,
         rows_sha256=digest(dest), splits=groups, times=times, metric_source_sha256=digest(evaluator.audit.METRIC_SOURCE),
         source_sha256={Path(p).resolve().relative_to(ROOT).as_posix():digest(p) for p in
             (__file__, evaluator.__file__, ROOT/"reports/pourhotwater_rgb_repair/compare.py")}))
    print(scene, groups["test"]["all"], times, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("scene", nargs="?", choices=SCENES)
    choice.add_argument("--summary", action="store_true")
    cli.add_argument("--partial", action="store_true", help="Allow an explicitly incomplete summary")
    args = cli.parse_args()
    if args.partial and not args.summary:
        cli.error("--partial requires --summary")
    runtime = ROOT / "output/dtg_cross_scene"
    if args.summary:
        from faster_summary import summary
        with split_lock(runtime / "faster_summary.lock"):
            summary(partial=args.partial)
    else:
        with split_lock(runtime / args.scene / "faster/metrics.lock"):
            score_scene(args.scene)
