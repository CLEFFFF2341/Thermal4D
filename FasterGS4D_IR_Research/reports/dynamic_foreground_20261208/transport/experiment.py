"""Render from training data only, or score previously materialized predictions separately."""
from transport import Camera, Transport
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUITE = ROOT / "reports/dtg_cross_scene"
ART = ROOT / "artifacts/dtg_cross_scene"
OUT = ROOT / ".runtime/dynamic_foreground_20261208/transport"
SCENES = ("Bacon", "HotPressMachine", "Covers", "Heatingtable", "HairDryerDark")
FAMILIES = ("faster", "dtg")
OUTPUTS = ("reference_only", "faster_transport", "dtg_transport")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def decode(blob):
    rgb = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape != (240, 320, 3):
        raise ValueError("Invalid archived RGB")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def read_manifest(scene):
    ready = read(SUITE / "geometry" / scene / "ready.json")
    data = Path(ready["faster_dataset"])
    if sha(data / "alignment.json") != ready["alignment_sha256"] or sha(data / "points3d.ply") != ready["points_sha256"]:
        raise ValueError("Camera or sparse geometry provenance mismatch")
    return data, read(data / "alignment.json"), ready


def render(scene):
    start = perf_counter()
    data, manifest, ready = read_manifest(scene)
    output = OUT / scene
    output.mkdir(parents=True, exist_ok=True)
    hashes_path = SUITE / "geometry" / scene / "aligned_png_sha256.json"
    assert sha(hashes_path) == ready["aligned_png_sha256"]
    hashes = read(hashes_path)
    cameras = [Camera.from_row(row) for row in manifest["train"]]
    targets = [Camera.from_row(row) for row in manifest["test"]]
    train_paths = [data / "rgb" / row["rgb"] for row in manifest["train"]]
    assert len(train_paths) == len(set(train_paths))
    train_colors = []
    for p in train_paths:
        blob = p.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == hashes["rgb/" + p.name]
        train_colors.append(decode(blob))
    ply = PlyData.read(data / "points3d.ply")["vertex"].data
    points = np.stack([ply[k] for k in "xyz"], axis=-1)
    estimator = Transport(cameras, train_colors, points)
    source_native, target_archives, archive_hashes, source_bytes = {}, {}, {}, {}
    prep_seconds = {}
    with ExitStack() as stack:
        for method in FAMILIES:
            prep = perf_counter()
            base = ART / scene / method / "base"
            receipt = read(SUITE / scene / method / ("render_base.json" if method == "faster" else "render-base.json"))
            source_bytes[method] = (base / "train_rgb.zip").stat().st_size
            archive_hashes[method] = {}
            for split in ("train", "test"):
                name = f"{split}_rgb.zip"
                digest = sha(base / name)
                recorded = (receipt["predictions"][split]["sha256"] if method == "faster" else receipt["archives"][name])
                assert digest == recorded
                archive_hashes[method][split] = digest
            with ZipFile(base / "train_rgb.zip") as z:
                source_native[method] = [decode(z.read(f"{i:05d}.png")) for i in range(len(cameras))]
            target_archives[method] = stack.enter_context(ZipFile(base / "test_rgb.zip"))
            prep_seconds[method] = perf_counter() - prep
        predictions = {name: np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype="u1",
                       shape=(len(targets), *train_colors[0].shape)) for name in OUTPUTS}
        initialization = perf_counter() - start
        common_time = 0.
        fusion_time = dict.fromkeys(FAMILIES, 0.)
        query_records = []
        for i, target in enumerate(targets):
            clock = perf_counter()
            motion = estimator.forward(target)
            common_time += perf_counter() - clock
            assert all(abs(cameras[j].t - target.t) > 1e-8 for j in motion.indices)
            predictions["reference_only"][i] = np.rint(motion.reference).clip(0, 255).astype("u1")
            for model in FAMILIES:
                base = decode(target_archives[model].read(f"{i:05d}.png"))
                clock = perf_counter()
                predictions[model + "_transport"][i] = motion.hybrid(base, source_native[model])
                fusion_time[model] += perf_counter() - clock
            query_records.append({"train_indices": list(map(int, motion.indices)), "confidence": float(motion.confidence.mean())})
        for preds in predictions.values():
            preds.flush()
    hashes = {name: sha(output / f"{name}.npy") for name in OUTPUTS}
    record = {"scene": scene, "query_frames": len(targets), "train_frames": len(cameras),
              "train_rgb_png_bytes": sum(p.stat().st_size for p in train_paths),
              "points_ply_bytes": (data / "points3d.ply").stat().st_size,
              "training_native_rgb_cache_bytes": source_bytes, "source_archives_sha256": archive_hashes,
              "geometry_sha256": ready["alignment_sha256"], "points_sha256": ready["points_sha256"],
              "train_gt_only_during_render": True, "same_time_reference_count": 0,
              "opencv_threads": cv2.getNumThreads(), "opencv_version": cv2.__version__,
              "algorithm_sha256": sha(HERE / "transport.py"), "prediction_sha256": hashes,
              "initialization_s_both_families_including_hashes": initialization, "archive_load_s": prep_seconds,
              "reference_geometry_flow_s": common_time, "hybrid_extra_s": fusion_time,
              "total_invocation_s_including_export_and_verification": perf_counter() - start,
              "median_frame_mean_confidence": float(np.median([v["confidence"] for v in query_records]))}
    save(output / "render.json", record)
    with (output / "source_indices.json.gz").open("wb") as f:
        f.write(gzip.compress(json.dumps(query_records, separators=(",", ":")).encode(), mtime=0))
    print("Rendered", scene, "in", round(record["total_invocation_s_including_export_and_verification"], 1), "s", flush=True)


def score(scene):
    sys.path.insert(0, str(ROOT))
    from reports.pourhotwater_rgb_repair.compare import geometry_error
    from reports.pourhotwater_training_controls.verification import audit
    data, manifest, _ = read_manifest(scene)
    output = OUT / scene
    result = read(output / "render.json")
    assert result["algorithm_sha256"] == sha(HERE / "transport.py")
    preds = {}
    for name in OUTPUTS:
        path = output / (name + ".npy")
        assert result["prediction_sha256"][name] == sha(path)
        preds[name] = np.load(path, mmap_mode="r")
    with gzip.open(SUITE / scene / "rows.json.gz", "rt") as f:
        old = json.load(f)["test"]
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    rows = []
    sources = json.loads(gzip.decompress((output / "source_indices.json.gz").read_bytes()))
    for i, r in enumerate(manifest["test"]):
        rgb = decode((data / "rgb" / r["rgb"]).read_bytes())
        ir = decode((data / "thermal" / r["thermal"]).read_bytes())
        mask = region(rgb.astype("f4") / 255, ir.astype("f4") / 255)["dark_thermal_structure"]
        mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
        count = 3 * (int(mx.sum()) + int(my.sum()))
        assert old[i]["rgb"] == r["rgb"] and old[i]["gradient_samples"] == count
        rec = {"i": i, "gradient_samples": count, **sources[i]}
        for n in OUTPUTS:
            rec[n] = geometry_error(rgb, preds[n][i], mx, my)
        for m in ("faster_base", "dtg_base", "faster_refined", "dtg_refined"):
            rec[m] = old[i][m]
        rows.append(rec)
    keys = (*OUTPUTS, "faster_base", "dtg_base", "faster_refined", "dtg_refined")
    denom = 255 * sum(r["gradient_samples"] for r in rows)
    result["metrics"] = {
        n: {"mean_frame_psnr_db": float(np.mean([r[n]["psnr_db"] for r in rows])),
            "dark_thermal_edge_gradient_mae": sum(r[n]["gradient_sum_u8"] for r in rows) / denom}
        for n in keys}
    result["paired_ci95"] = {}
    group = np.arange(len(rows)) // 32
    nblocks = int(group[-1]) + 1
    samples = np.random.default_rng(20261114).integers(0, nblocks, (2000, nblocks))
    def block(values):
        return np.bincount(group, weights=values, minlength=nblocks)[samples].sum(axis=1)
    for challenger in ("dtg_base", "dtg_refined", "reference_only", "dtg_transport", "faster_base"):
        vals = {}
        for field in ("psnr_db", "gradient_sum_u8"):
            d = block([r["faster_transport"][field] - r[challenger][field] for r in rows])
            divisor = block([1.] * len(rows)) if field == "psnr_db" else 255 * block([r["gradient_samples"] for r in rows])
            vals[field] = np.quantile(d[divisor > 0] / divisor[divisor > 0], [.025, .975]).tolist()
        result["paired_ci95"]["faster_transport_minus_" + challenger] = vals
    with (HERE / (scene + "_rows.json.gz")).open("wb") as f:
        f.write(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
    save(HERE / (scene + ".json"), result)
    print(scene, result["metrics"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("render", "score"))
    cli.add_argument("scenes", nargs="+", choices=SCENES)
    args = cli.parse_args()
    for scene in args.scenes:
        (render if args.action == "render" else score)(scene)
