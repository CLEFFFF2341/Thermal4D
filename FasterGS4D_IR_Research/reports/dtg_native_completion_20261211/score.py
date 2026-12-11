"""Score three native prediction archives against the same calibrated test RGB and IR images."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from reports.dtg_cross_scene import dtg
from reports.dynamic_foreground_20261208.evaluation import evaluate as metric

SUITE = ROOT / "reports/dtg_cross_scene"
PREVIOUS = ROOT / "reports/dynamic_foreground_20261208"
SCENES = ("DeliverIcePacks", "HairDryer", "Hotwind", "IroningClothes", "LightTheCandles", "WhiteFoamCovers")
FRAME_KEYS = ("index", "rgb", "thermal", "timestamp", "camera", "masked_pixels", "gradient_samples")


def original_dtg(scene, provenance, frames):
    directory = SUITE / scene / "dtg"
    train_path, render_path = directory / "train.json", directory / "render-base.json"
    train, render = metric.read(train_path), metric.read(render_path)
    metric.require((train["scene"], train["method"], train["seed"], train["iterations"], train["status"]) ==
                   (scene, "DTG", 0, 30000, "complete"), "expected original DTG endpoint")
    metric.require((render["scene"], render["stage"]) == (scene, "base"), "unexpected DTG render")
    for key in ("alignment_sha256", "points_sha256"):
        metric.require(train[key] == render[key] == provenance[key], key)
    metric.require(train["geometry_sha256"] == provenance["geometry_sha256"], "DTG geometric calibration differs")
    artifact = ROOT / "artifacts/dtg_cross_scene" / scene / "dtg"
    metric.require(render["model_files"] == train["files"] and set(train["files"]) == set(dtg.INFERENCE),
                   "DTG render weights differ from exported training endpoint")
    for member, checksum in train["files"].items():
        metric.bound(artifact/"base"/member, checksum)
    metric.bound(artifact/"state/chkpnt30000.pth", train["full_checkpoint_sha256"])
    camera = render["camera_checks"]
    metric.require(train["test_frames"] == frames and camera["verified_views"] == train["train_frames"] + frames
                   and camera["max_pose_error"] < 5e-6 and camera["finite_rgb_and_thermal"] is True, "DTG camera checks")
    archive = metric.bound(artifact/"base/test_rgb.zip", render["archives"]["test_rgb.zip"])
    source = dict(train_receipt_sha256=metric.digest(train_path), render_receipt_sha256=metric.digest(render_path),
                  test_rgb_sha256=render["archives"]["test_rgb.zip"], weights=train["files"], camera_checks=camera,
                  full_checkpoint_sha256=train["full_checkpoint_sha256"])
    return dict(archive=archive, stage="base"), source, train["seconds_including_preload_and_save"]


def faster(scene, test, provenance, windows):
    directory = PREVIOUS/"windows"/scene/"seed0" if windows else SUITE/scene/"faster"
    train_path = directory/"train.json"
    render_path = directory/"render_base.json"
    render = metric.read(render_path)
    train_hash = render["train_receipt_sha256" if windows else "weights_receipt_sha256"]
    train = metric.read(metric.bound(train_path, train_hash))
    run = metric.validate_run(render_path, render, test, provenance)
    metric.require((train["scene"], train["seed"], train["iterations"]) == (scene, 0, 30000), "Faster training identity")
    metric.require((run["method"], run["seed"], run["stage"]) ==
                   ("time_windows" if windows else "faster_ir", 0, "base"), "unexpected Faster endpoint")
    metric.require(train["geometry_sha256"] == provenance["geometry_sha256"] and
                   train["checkpoint_sha256"] == run["source"]["checkpoint_sha256"], "Faster checkpoint lineage")
    if windows:
        metric.require(train["method"] == "time_windows" and len(train["experts"]) == 3 and
                       all(e["thermal_weight"] == .1 and e["iterations"] == 10000 for e in train["experts"]),
                       "unexpected window training or IR supervision")
    else:
        metric.require(train["thermal_weight"] == .1, "unexpected native IR supervision")
    source = dict(train_receipt_sha256=train_hash, test_rgb_sha256=run["source"]["archive_sha256"], **run["source"])
    return run, source, train["seconds_including_preload_and_save"]


def frozen_windows(scene, regression):
    if regression:
        index = PREVIOUS/"windows/native_replication.json"
        expected = metric.read(index)["scenes"][scene]["0"]["metrics_sha256"]
    else:
        index = PREVIOUS/"windows/transfer_results.json"
        record, = (r for r in metric.read(index)["records"] if r["scene"] == scene and r["seed"] == 0)
        expected = record["metrics_sha256"]
    path = PREVIOUS/"results"/scene/"time_windows/seed0/base/metrics.json"
    result = metric.read(metric.bound(path, expected))
    table = result["per_frame"]
    file = metric.bound(path.with_name(table["file"]), table["sha256"])
    return result, json.loads(gzip.decompress(file.read_bytes())), expected


def summarize(rows):
    windows, single = [], []
    for row in rows:
        shared = dict(index=row["index"], gradient_samples=row["gradient_samples"])
        m = row["models"]
        windows.append(dict(**shared, models=dict(candidate=m["time_windows"], dtg=m["dtg"], faster_ir=m["faster_ir"])))
        single.append(dict(**shared, models=dict(candidate=m["faster_ir"], dtg=m["dtg"])))
    summary = metric.summarize(windows)
    values = summary.pop("candidate_minus")
    summary["models"]["time_windows"] = summary["models"].pop("candidate")
    summary["differences"] = dict(time_windows_minus_dtg=values["dtg"], time_windows_minus_faster_ir=values["faster_ir"],
                                  faster_ir_minus_dtg=metric.summarize(single)["candidate_minus"]["dtg"])
    return summary


def score(scene, regression=False):
    test, ref, data, hashes, references = metric.load_references(scene, allow_missing=True)
    old, old_rows, old_hash = frozen_windows(scene, regression)
    geometry = {key: references[key] for key in ("geometry_sha256","alignment_sha256","points_sha256","aligned_png_sha256")}
    metric.require(all(old["references"][k] == value for k, value in geometry.items()) and
                   old["references"]["metric_source_sha256"] == references["metric_source_sha256"] and len(old_rows) == len(test),
                   "frozen geometry, metric definition or frame count changed")
    runs = dict(dtg=original_dtg(scene, geometry, len(test)), faster_ir=faster(scene, test, geometry, False),
                time_windows=faster(scene, test, geometry, True))
    tables = metric.score_scene([r[0] for r in runs.values()], test, ref, data, hashes)
    rows = []
    for current, previous in zip(zip(*tables, strict=True), old_rows, strict=True):
        meta = {key: previous[key] for key in FRAME_KEYS}
        models = {}
        for method, entry in zip(runs, current, strict=True):
            metric.require(all(meta[k] == entry[k] for k in FRAME_KEYS), f"frame alignment at {meta['index']}")
            models[method] = entry["models"]["candidate"]
        expected = previous["models"]
        metric.require(models["time_windows"] == expected["candidate"] and models["faster_ir"] == expected["faster_ir"],
                       f"previous Faster predictions differ at {meta['index']}")
        if regression:
            metric.require(models["dtg"] == expected["dtg"], f"previous DTG prediction differs at {meta['index']}")
        rows.append(dict(**meta, models=models))
    groups = {"all": summarize(rows)}
    for camera in ("left", "right"):
        groups[camera] = summarize([r for r in rows if r["camera"] == camera])
    for camera, group in groups.items():
        diffs = group["differences"]
        expected = old["groups"][camera]["candidate_minus"]
        metric.require(diffs["time_windows_minus_faster_ir"] == expected["faster_ir"], "old paired interval mismatch")
        if regression:
            metric.require(diffs["time_windows_minus_dtg"] == expected["dtg"], "old DTG paired interval mismatch")
    output = (HERE/"regression" if regression else HERE)/scene
    output.mkdir(parents=True, exist_ok=True)
    packed = gzip.compress(json.dumps(metric.json_safe(rows), separators=(",",":"), allow_nan=False).encode(), mtime=0)
    checksum = hashlib.sha256(packed).hexdigest()
    frame_file = output/f"frames-{checksum}.json.gz"
    metric.publish(frame_file, packed)
    report = dict(scene=scene, seed=0, stage="base", split="official test", size=list(metric.SIZE),
                  sources={key: item[1] for key, item in runs.items()}, training_seconds={key: item[2] for key,item in runs.items()},
                  geometry=geometry, matched_dtg=True, historical_references=references,
                  frozen_window_metrics_sha256=old_hash, scorer_sha256=metric.digest(__file__),
                  shared_evaluator_sha256=metric.digest(metric.__file__), paired_blocks=dict(frames=metric.BLOCK,
                  draws=metric.DRAWS,seed=metric.BOOT_SEED), groups=groups,
                  per_frame=dict(file=frame_file.name, sha256=checksum), regression=regression)
    path = output/"metrics.json"
    metric.publish(path,(json.dumps(metric.json_safe(report),indent=2,allow_nan=False)+"\n").encode())
    print(path, groups["all"]["models"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=(*SCENES, "Bacon"))
    parser.add_argument("--regression", action="store_true", help="reproduce the archived Bacon scores under regression/Bacon")
    args = parser.parse_args()
    if args.regression != (args.scene == "Bacon"):
        parser.error("Use --regression Bacon for the read-only verification of a historical control")
    score(args.scene, args.regression)
