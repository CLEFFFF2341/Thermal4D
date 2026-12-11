"""Run the registered three-pass RGB center update on one corrected 30k FasterGS4D arm."""
import argparse
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import sys
import tempfile
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOY = ROOT / "deployment"
ARTIFACTS = ROOT / "artifacts" / HERE.name
sys.path.insert(0, str(DEPLOY))
from fit_native_rgb_polish import optimize, array_sha, dependencies
from gaussian_cpu_geometry import load_model
from generalization_faster import digest, read, save
from render_gaussian_center_update import export_candidate
from render_rgb_thermal_centers import export_rgb
from run_center_mixture_split import split_lock


def inputs(arm):
    name = f"pourhotwater_sfm_{arm}_s0"
    config = ROOT / "configs" / (name + ".yaml")
    run_path = ROOT / "reports" / name / "run.json"
    run = read(run_path)
    cfg = yaml.safe_load(config.read_bytes())
    if (run["iterations"] != 30000 or run["resumed_from"] is not None or run["seed"] != 0
            or run["thermal_weight"] != (0.1 if arm == "ir" else 0.)
            or run["config_sha256"] != digest(config)
            or run["name"] != name or cfg["GLOBAL"]["METHOD_TYPE"] != "FasterGS4D"):
        raise ValueError("Expected the registered seed-0 native 30k model")
    baseline = ROOT / "reports/pourhotwater_rgb_repair/selection.json"
    selection = read(baseline)
    selected = selection["candidates"][selection["selected"]]
    data = Path(cfg["DATASET"]["PATH"])
    manifest = data / "alignment.json"
    if (digest(manifest) != selected["cameras_sha256"]
            or digest(data / "points3d.ply") != selected["initial_points_sha256"]):
        raise ValueError("Camera or initial point cloud differs from the selected sparse SfM input")
    base = (ARTIFACTS / "base/final.pt" if arm == "ir" else
            ROOT / "artifacts/pourhotwater_rgb_repair" / selection["selected"] / "final.pt")
    if arm == "rgb" and selected["checkpoint_sha256"] != run["checkpoint"]["sha256"]:
        raise ValueError("Original pure RGB checkpoint no longer agrees with selection")
    metadata = read(manifest)
    original = ROOT / "data/generalization_20261124/PourHotWater/alignment.json"
    names = [r["rgb"] for r in read(original)["train"]]
    if (len(names) != len(set(names)) or len(names) != 808
            or names != [r["rgb"] for r in metadata["train"]]
            or set(names).intersection(r["rgb"] for r in metadata["test"])
            or (metadata["width"], metadata["height"]) != (320, 240)):
        raise ValueError("Unexpected training partition, ordering, or resolution")
    rows = [dict(c2w=r["c2w"], focal=r["focal"], timestamp=r["timestamp"],
                 rgb=str(data / "rgb" / r["rgb"])) for r in metadata["train"]]
    original_hashes = read(ROOT / "reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json")
    hashes = {row["rgb"]: original_hashes["rgb/" + n] for row, n in zip(rows, names, strict=True)}
    return base, rows, hashes, run, dict(config_sha256=digest(config), run_sha256=digest(run_path),
        manifest_sha256=selected["cameras_sha256"], initial_points_sha256=selected["initial_points_sha256"],
        selection_sha256=digest(baseline), original_manifest_sha256=digest(original))


def polish(arm):
    started = time.monotonic()
    wall_start = datetime.now(timezone.utc).isoformat()
    report = HERE / f"refine_{arm}.json"
    final = ARTIFACTS / ("refined" if arm == "ir" else "rgb_refined") / "final.pt"
    delta_path = ARTIFACTS / ("delta.npz" if arm == "ir" else "rgb_delta.npz")
    source, rows, expected, train, bindings = inputs(arm)
    source_hash = train["checkpoint"]["sha256"]
    if report.exists():
        record = read(report)
        if (record["source_checkpoint_sha256"] != source_hash or digest(final) != record["checkpoint_sha256"]
                or digest(delta_path) != record["delta_sha256"] or digest(source) != source_hash):
            raise ValueError("Existing refinement receipt disagrees with its artifacts")
        print(f"Verified completed {arm} refinement", flush=True)
        return
    base = load_model(source, source_hash, rgb_only=arm == "rgb")
    points = len(base["means"])
    if points != train["gaussians"]:
        raise ValueError("Unexpected base checkpoint point count")
    protocol = ROOT / "reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md"
    sources = dependencies(protocol)
    for file in (Path(__file__), DEPLOY / "render_gaussian_center_update.py",
                 DEPLOY / "render_rgb_thermal_centers.py", DEPLOY / "render_gaussian_ir_consensus.py"):
        sources[str(file)] = digest(file)
    initial_hash = array_sha(base["means"])
    used = {}
    delta, epochs = optimize(base, rows, used)
    if (used != expected or len(epochs) != 3 or delta.dtype != np.float32
            or array_sha(delta) != epochs[-1]["total_sha256"]
            or any(not 0 <= e["step"]["max_stored_bound_px"] <= 0.25 for e in epochs)):
        raise ValueError("Training RGB, pass count, or center trust bound differs")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as tmp:
        staged = Path(tmp) / "delta.npz"
        np.savez_compressed(staged, delta_means=delta)
        with np.load(staged, allow_pickle=False) as archive:
            if not np.array_equal(archive["delta_means"], delta):
                raise ValueError("Exported displacement differs")
        solver_seconds = time.monotonic() - started
        means = np.add(base["means"], delta, dtype=np.float32)
        del base, delta
        gc.collect()
        candidate = Path(tmp) / "checkpoint/final.pt"
        export = export_candidate if arm == "ir" else export_rgb
        receipt = export(source, source_hash, means, candidate)
        if any(digest(Path(path)) != signature for path, signature in sources.items()):
            raise ValueError("Solver or export sources changed during refinement")
        final.parent.mkdir(parents=True, exist_ok=True)
        candidate.replace(final)
        staged.replace(delta_path)
    receipt["path"] = str(final)
    wall_seconds = time.monotonic() - started
    record = dict(arm=arm, status="complete", source_checkpoint_sha256=source_hash,
                  checkpoint_sha256=receipt["sha256"], delta_sha256=digest(delta_path),
                  export=receipt, **bindings, point_count=points, optimization_epochs=3,
                  rgb_view_visits=3 * len(rows), thermal_images_opened=0, test_images_opened=0,
                  initial_centers_sha256=initial_hash, final_centers_sha256=array_sha(means),
                  changed_parameter="gaussians._spatial_means", epochs=epochs, training_rgb_sha256=used,
                  seconds=solver_seconds, seconds_including_export=wall_seconds,
                  cumulative_seconds_including_preload_and_export=train["seconds_including_preload_and_save"]+wall_seconds,
                  started_utc=wall_start, source_sha256=sources)
    save(report, record)
    print(f"Saved {arm} three-pass refinement to {final} in {wall_seconds:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("ir", "rgb"), default="ir")
    args = parser.parse_args()
    with split_lock(ROOT / ".runtime" / f"pourhotwater_sfm_refine_{args.arm}.lock"):
        polish(args.arm)
