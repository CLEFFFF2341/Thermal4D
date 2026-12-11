"""Score native RGB archives on the frozen DTG cross-scene test protocol, on CPU."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import glob
import gzip
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUITE = ROOT / "reports/dtg_cross_scene"
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read, save
from reports.dtg_cross_scene.evaluate_suite import EDGE, PSNR, SCENES, audit, geometry_error

SIZE = (320, 240)
BLOCK = 32
DRAWS = 2000
BOOT_SEED = 20261114


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def bound(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def load_references(scene, allow_missing):
    folder = SUITE / scene
    geo_file = SUITE / "geometry" / scene / "ready.json"
    geo = read(geo_file)
    matched = (folder / "comparison.json").is_file()
    if not matched:
        require(allow_missing, f"{scene} has no matched DTG. Pass --allow-missing-dtg to score against Faster only.")
        require(not (SUITE / "integrity" / scene / "audit.json").exists(), "missing previously audited comparison")
    report_path, rows_path, audit_name = (
        (folder / "comparison.json", folder / "rows.json.gz", "audit.json") if matched else
        (folder / "faster/metrics.json", folder / "faster/metric_rows.json.gz", "faster_audit.json"))
    audit_path = SUITE / "integrity" / scene / audit_name
    integrity = read(audit_path)
    require((integrity["status"], integrity["scene"]) == ("verified", scene), audit_path)
    bound(report_path, integrity["comparison_sha256"])
    bound(geo_file, integrity["geometry_sha256"])
    report = read(report_path)
    require(report["scene"] == geo["scene"] == scene and report["seed"] == 0, "invalid controls")
    require(report["geometry_sha256"] == integrity["geometry_sha256"], "reference geometry")
    require(integrity["alignment_sha256"] == geo["alignment_sha256"] and
            integrity["points_sha256"] == geo["points_sha256"], "registration or sparse cloud mismatch")
    bound(audit.METRIC_SOURCE, report["metric_source_sha256"])
    bound(rows_path, report["rows_sha256"])
    data = Path(geo["faster_dataset"])
    manifest = read(bound(data / "alignment.json", geo["alignment_sha256"]))
    bound(data / "points3d.ply", geo["points_sha256"])
    hashes = read(bound(geo_file.with_name("aligned_png_sha256.json"), geo["aligned_png_sha256"]))
    rows = json.loads(gzip.decompress(rows_path.read_bytes()))["test"]
    require((manifest["width"], manifest["height"]) == SIZE, "resolution")
    require(len(rows) == len(manifest["test"]) == geo["test_frames"] > 0, "test length")
    for i, (row, cam) in enumerate(zip(rows, manifest["test"], strict=True)):
        require((row["index"], row["rgb"], row["thermal"], row["timestamp"], row["camera"]) ==
                (i, cam["rgb"], cam["thermal"], cam["timestamp"], audit.camera(cam["rgb"])), f"reference frame {i}")
    provenance = dict(reference_seed=0, dtg_matched=matched, geometry_sha256=integrity["geometry_sha256"],
                      alignment_sha256=geo["alignment_sha256"], points_sha256=geo["points_sha256"],
                      aligned_png_sha256=geo["aligned_png_sha256"], metric_source_sha256=report["metric_source_sha256"],
                      audit_sha256=digest(audit_path), comparison_sha256=integrity["comparison_sha256"],
                      reference_rows_sha256=report["rows_sha256"])
    return manifest["test"], rows, data, hashes, provenance


def validate_native_views(views, test):
    require(isinstance(views, list) and len(views) == len(test), "native test mapping length")
    for i, (view, row) in enumerate(zip(views, test, strict=True)):
        pose = np.asarray(view["c2w"])
        require(pose.shape in ((3, 4), (4, 4)) and
                np.allclose(pose[:3], row["c2w"][:3], atol=1e-6, rtol=0) and
                abs(view["focal"] - row["focal"]) <= 1e-6 and
                abs(view["timestamp"] - row["timestamp"]) <= 1e-7 and
                view["rgb"] == row["rgb"] and
                view.get("member", f"{i:05d}.png") == f"{i:05d}.png", f"native test camera mismatch at {i}")


def validate_run(path, rec, test, provenance):
    scene, stage = rec["scene"], rec["stage"]
    require(stage in ("base", "refined"), f"unknown stage {stage}")
    require(rec["status"] == "complete" and rec["geometry_sha256"] == provenance["geometry_sha256"]
            and rec["cameras_sha256"] == provenance["alignment_sha256"]
            and rec["points_sha256"] == provenance["points_sha256"], f"render geometry or status: {path}")
    archive = rec["predictions"]["test"]
    zp = ROOT / archive["path"]
    require(zp.name == "test_rgb.zip" and archive["frames"] == len(test), "test archive length/name")
    bound(zp, archive["sha256"])
    bound(ROOT / rec.get("checkpoint_path", zp.with_name("final.pt")), rec["checkpoint_sha256"])
    legacy_path = SUITE / scene / "faster" / f"render_{stage}.json"
    receipt_sha = digest(path)
    if path == legacy_path:
        integrity = read(SUITE / "integrity" / scene / "faster_audit.json")
        old = read(bound(legacy_path.with_name("metrics.json"), integrity["comparison_sha256"]))
        require(integrity["status"] == "verified" and integrity["geometry_sha256"] == provenance["geometry_sha256"]
                and old["receipt_sha256"]["render_" + stage] == receipt_sha, "unverified legacy native mapping")
        method, seed = "faster_ir", old["seed"]
        mapping = dict(validation="audited native Faster renderer", audit_sha256=digest(
            SUITE / "integrity" / scene / "faster_audit.json"))
    else:
        method, seed = rec["method"], rec["seed"]
        views = rec["native_test_views"]
        if isinstance(views, dict):
            views = read(bound(ROOT / views["path"], views["sha256"]))
        validate_native_views(views, test)
        mapping = dict(validation="observed native views checked against each official test camera", frames=len(views))
    require(isinstance(method, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", method)
            and type(seed) is int and seed >= 0, "invalid method/seed")
    return dict(method=method, seed=seed, stage=stage, archive=zp, source=dict(render_receipt_sha256=receipt_sha,
                archive_sha256=archive["sha256"], checkpoint_sha256=rec["checkpoint_sha256"], native_mapping=mapping))


def png(blob, description):
    require(blob[12:16] == b"IHDR" and blob[24:26] == bytes((8, 2)), f"expected 8-bit truecolor PNG: {description}")
    with Image.open(BytesIO(blob)) as im:
        require(im.format == "PNG" and im.size == SIZE and im.mode == "RGB", f"invalid native RGB PNG: {description}")
        return np.array(im)


def score_scene(runs, test, references, data, hashes):
    masks = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    names = [f"{i:05d}.png" for i in range(len(test))]
    all_rows = [[] for _ in runs]
    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(run["archive"])) for run in runs]
        for z in archives:
            require(sorted(z.namelist()) == names, f"unexpected or duplicate ZIP members: {z.filename}")
        for i, (row, ref) in enumerate(zip(test, references, strict=True)):
            images = []
            for band in ("rgb", "thermal"):
                key = band + "/" + row[band]
                blob = (data / key).read_bytes()
                require(hashlib.sha256(blob).hexdigest() == hashes[key], key)
                images.append(png(blob, key))
            rgb, ir = images
            mask = masks(rgb.astype(np.float32)/255, ir.astype(np.float32)/255)["dark_thermal_structure"]
            mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
            count = 3 * int(mx.sum() + my.sum())
            require((int(mask.sum()), count) == (ref["masked_pixels"], ref["gradient_samples"]), f"mask frame {i}")
            meta = {k: ref[k] for k in ("index", "rgb", "thermal", "timestamp", "camera", "masked_pixels", "gradient_samples")}
            for run, z, rows in zip(runs, archives, all_rows, strict=True):
                pred = png(z.read(names[i]), names[i])
                score = (dict(sse_u8=0, psnr_db=float("inf"), gradient_sum_u8=0) if np.array_equal(rgb, pred)
                         else geometry_error(rgb, pred, mx, my))
                models = {"candidate": score, "faster_ir": ref["faster_" + run["stage"]]}
                if "dtg_" + run["stage"] in ref:
                    models["dtg"] = ref["dtg_" + run["stage"]]
                    other = "dtg_refined" if run["stage"] == "base" else "dtg_base"
                    models[other] = ref[other]
                rows.append({**meta, "models": {k: {**v, EDGE: v["gradient_sum_u8"]/(255*count) if count else None}
                                               for k, v in models.items()}})
    return all_rows


def summarize(rows):
    ids = np.array([r["index"] // BLOCK for r in rows])
    blocks = int(ids.max()) + 1
    draws = np.random.default_rng(BOOT_SEED).integers(0, blocks, size=(DRAWS, blocks))
    def resample(values):
        return np.bincount(ids, weights=values, minlength=blocks)[draws].sum(axis=1)
    samples = [r["gradient_samples"] for r in rows]
    support, frame_weight, sample_weight = sum(samples), resample(np.ones(len(rows))), resample(samples)
    models, replicates, comparisons = {}, {}, {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for model in rows[0]["models"]:
            values = [r["models"][model] for r in rows]
            psnr = [v[PSNR] for v in values]
            edge = [v["gradient_sum_u8"] for v in values]
            models[model] = {PSNR: float(np.mean(psnr)), EDGE: sum(edge)/(255*support) if support else None}
            replicates[model] = {PSNR: resample(psnr)/frame_weight, EDGE: resample(edge)/(255*sample_weight)}
        for ref in (name for name in models if name != "candidate"):
            comparisons[ref] = {}
            for metric in (PSNR, EDGE):
                vals = replicates["candidate"][metric] - replicates[ref][metric]
                finite = vals[np.isfinite(vals)]
                a, b = models["candidate"][metric], models[ref][metric]
                comparisons[ref][metric] = dict(difference=(a-b if a is not None and b is not None else None),
                    ci95=np.quantile(finite, [.025, .975]).tolist() if len(finite) else None,
                    bootstrap_finite_draws=len(finite))
    return dict(frames=len(rows), gradient_samples=support, blocks=blocks, models=models, candidate_minus=comparisons)


def json_safe(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None if math.isnan(obj) else ("+Infinity" if obj > 0 else "-Infinity")
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    return obj


def publish(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
        except Exception:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_evaluation(paths, output, allow_missing=False):
    grouped = defaultdict(list)
    for path in paths:
        path = Path(path).resolve()
        rec = read(path)
        require(rec["scene"] in SCENES, f"unknown scene: {rec['scene']}")
        grouped[rec["scene"]].append((path, rec))
    reports = []
    for scene, receipts in grouped.items():
        test, refs, data, hashes, provenance = load_references(scene, allow_missing)
        runs = [validate_run(path, rec, test, provenance) for path, rec in receipts]
        keys = [(r["method"], r["seed"], r["stage"]) for r in runs]
        require(len(set(keys)) == len(runs), f"duplicate method/seed/stage in {scene}")
        for run, rows in zip(runs, score_scene(runs, test, refs, data, hashes), strict=True):
            method, seed, stage = run["method"], run["seed"], run["stage"]
            folder = output / scene / method / f"seed{seed}" / stage
            folder.mkdir(parents=True, exist_ok=True)
            packed = gzip.compress(json.dumps(json_safe(rows), separators=(",", ":"), allow_nan=False).encode(), mtime=0)
            rows_sha = hashlib.sha256(packed).hexdigest()
            rows_file = folder / f"frames-{rows_sha}.json.gz"
            if not rows_file.exists():
                publish(rows_file, packed)
            bound(rows_file, rows_sha)
            groups = {"all": summarize(rows)}
            for side in sorted({r["camera"] for r in rows}):
                groups[side] = summarize([r for r in rows if r["camera"] == side])
            result = dict(scene=scene, method=method, seed=seed, stage=stage, split="official test", size=list(SIZE),
                          source=run["source"], references=provenance, evaluator_sha256=digest(__file__),
                          bootstrap=dict(block_frames=BLOCK, draws=DRAWS, seed=BOOT_SEED, scope="within-scene paired time blocks"),
                          groups=groups, per_frame=dict(file=rows_file.name, sha256=rows_sha))
            dest = folder / "metrics.json"
            publish(dest, (json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n").encode())
            reports.append(dest)
            print(f"{scene}/{method}/seed{seed}/{stage}  {groups['all']['models']['candidate']}  {dest}", flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", action="append", required=True, help="native render receipt or glob; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-missing-dtg", action="store_true", help="use the audited same-stage Faster control alone")
    args = parser.parse_args()
    paths = []
    for pattern in args.receipt:
        matches = sorted(glob.glob(pattern, recursive=True))
        require(matches, f"no receipt matched: {pattern}")
        paths.extend(matches)
    run_evaluation(paths, args.output, args.allow_missing_dtg)


if __name__ == "__main__":
    main()
