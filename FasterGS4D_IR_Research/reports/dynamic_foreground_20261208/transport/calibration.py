"""Fit on strict-neighbor pseudo-queries within training; render and score in independent commands."""
from bands import Bank, MODES, MODELS, apply, moments, weights_for
from experiment import ART, Camera, FAMILIES, HERE, OUT, ROOT, SCENES, SUITE, decode, read, read_manifest, save, sha
import argparse
import gzip
import hashlib
import json
import sys
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(ROOT))
from reports.pourhotwater_rgb_repair.compare import geometry_error
from reports.pourhotwater_training_controls.verification import audit

BANDS_OUT = OUT / "bands"
MODE_NAMES = [f"{m}_{k}" for m in MODELS for k in MODES]


def lock():
    return {f: sha(HERE / f) for f in ("transport.py", "bands.py", "calibration.py", "experiment.py")}


def save_rows(path, values):
    with path.open("wb") as f:
        f.write(gzip.compress(json.dumps(values, separators=(",", ":")).encode(), mtime=0))


def region_fn():
    return audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]


def fit(scene):
    started = perf_counter()
    bank = Bank(scene, load_native_train=True)
    region = region_fn()
    hashes = read(SUITE / "geometry" / scene / "aligned_png_sha256.json")
    rng = np.random.default_rng(20261208)
    bins = np.array_split(np.arange(len(bank.cameras)), min(96, len(bank.cameras)))
    indices = [int(ids[rng.integers(len(ids))]) for ids in bins]
    grams = {m: [None] * 4 for m in MODELS}
    records = []
    for i in indices:
        query = bank.cameras[i]
        gt = bank.colors[i]
        thermal_name = bank.rows["train"][i]["thermal"]
        thermal_blob = (bank.data / "thermal" / thermal_name).read_bytes()
        assert hashlib.sha256(thermal_blob).hexdigest() == hashes["thermal/" + thermal_name]
        ir = decode(thermal_blob)
        mask = region(gt.astype("f4") / 255, ir.astype("f4") / 255)["dark_thermal_structure"]
        common, gates, refs, _ = bank.refs(query)
        assert i not in refs
        yy = rng.integers(0, gt.shape[0] - 1, 1024)
        xx = rng.integers(0, gt.shape[1] - 1, 1024)
        fold = (i // 32) % 4
        for model in MODELS:
            base = None if model == "reference" else bank.native[model][i]
            calculated = moments(bank.options(common, base), gates, gt, mask, yy, xx)
            if grams[model][fold] is None:
                grams[model][fold] = calculated
            else:
                for previous, term in zip(grams[model][fold], calculated, strict=True):
                    previous += term
        records.append({"train_query": i, "other_train_sources": [int(r) for r in refs],
                        "block_fold": fold, "thermal_mask_sample_count": int(mask[yy, xx].sum())})
    weights, cv_losses = weights_for(grams)
    path = HERE / (scene + "_bands_fit.json")
    result = {"scene": scene, "inputs": "official training RGBs, training IR labels for IR arm only, training poses, "
              "training SfM cloud, immutable pre-existing native renders at training viewpoints",
              "heldout_images_or_poses_used_in_fit": 0, "same_time_source_or_query_image_reuse": 0,
              "native_backbones_fit_on_full_official_train": True, "source_code_sha256": lock(),
              "per_fold_train_objective_oof_sums": cv_losses, "pseudo_query_records": records, "weights": weights,
              "seconds_including_io_all_six_controls": perf_counter() - started}
    save(path, result)
    print("Calibration complete", scene, round(result["seconds_including_io_all_six_controls"], 2), flush=True)


def render(scene):
    start = perf_counter()
    fit_path = HERE / (scene + "_bands_fit.json")
    fitted = read(fit_path)
    assert fitted["source_code_sha256"] == lock()
    bank = Bank(scene)
    targets = [Camera.from_row(r) for r in bank.rows["test"]]
    out = BANDS_OUT / scene
    out.mkdir(parents=True, exist_ok=True)
    timings = {m: 0. for m in MODELS}
    common_seconds = 0.
    records = []
    with ExitStack() as stack:
        native = {m: stack.enter_context(ZipFile(ART / scene / m / "base/test_rgb.zip")) for m in FAMILIES}
        files = {k: np.lib.format.open_memmap(out / (k + ".npy"), dtype="u1", mode="w+",
                 shape=(len(targets), *bank.colors[0].shape)) for k in MODE_NAMES}
        for i, q in enumerate(targets):
            begin = perf_counter()
            common, gates, refs, pose_conf = bank.refs(q)
            common_seconds += perf_counter() - begin
            records.append({"i": i, "train_sources": [int(r) for r in refs], "pose_confidence": float(pose_conf)})
            for m in MODELS:
                value = None if m == "reference" else decode(native[m].read(f"{i:05d}.png"))
                begin = perf_counter()
                images = apply(bank.options(common, value), gates, fitted["weights"][m], pose_conf, value)
                timings[m] += perf_counter() - begin
                for k, pred in images.items():
                    files[f"{m}_{k}"][i] = pred
        for mmap in files.values():
            mmap.flush()
    save_rows(out / "references.json.gz", records)
    result = {"scene": scene, "fit_sha256": sha(fit_path), "source_code_sha256": lock(),
              "unique_training_references_used": len({j for r in records for j in r["train_sources"]}),
              "test_rgb_or_ir_used_in_inference": 0, "same_time_training_observation_count": 0, "frames": len(targets),
              "per_prediction_sha256": {k: sha(out / (k + ".npy")) for k in MODE_NAMES},
              "shared_reference_seconds": common_seconds, "extra_seconds_per_backbone_for_both_losses": timings,
              "seconds_all_six_predictions_including_io": perf_counter() - start}
    save(out / "render.json", result)
    print("Multiband render complete", scene, round(result["seconds_all_six_predictions_including_io"], 2), flush=True)


def score(scene):
    out = BANDS_OUT / scene
    fit_path = HERE / (scene + "_bands_fit.json")
    result = read(out / "render.json")
    assert result["source_code_sha256"] == lock() and result["fit_sha256"] == sha(fit_path)
    data, manifest, ready = read_manifest(scene)
    test = manifest["test"]
    region = region_fn()
    files = {}
    for k in MODE_NAMES:
        path = out / (k + ".npy")
        assert sha(path) == result["per_prediction_sha256"][k]
        files[k] = np.load(path, mmap_mode="r")
    previous = json.loads(gzip.decompress((HERE / (scene + "_rows.json.gz")).read_bytes()))
    records = json.loads(gzip.decompress((out / "references.json.gz").read_bytes()))
    names = (*MODE_NAMES, "faster_base", "dtg_base", "dtg_refined", "faster_transport", "reference_only")
    for i, r in enumerate(test):
        gt = decode((data / "rgb" / r["rgb"]).read_bytes())
        ir = decode((data / "thermal" / r["thermal"]).read_bytes())
        mask = region(gt.astype("f4") / 255, ir.astype("f4") / 255)["dark_thermal_structure"]
        mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
        count = 3 * int(mx.sum() + my.sum())
        assert records[i]["i"] == previous[i]["i"] == i and count == previous[i]["gradient_samples"]
        records[i]["gradient_samples"] = count
        for k in names:
            records[i][k] = geometry_error(gt, files[k][i], mx, my) if k in files else previous[i][k]
    count = 255 * sum(r["gradient_samples"] for r in records)
    result["metrics"] = {k: {"psnr_db": float(np.mean([r[k]["psnr_db"] for r in records])),
                             "dark_thermal_edge_gradient_mae": sum(r[k]["gradient_sum_u8"] for r in records) / count}
                         for k in names}
    blocks = np.arange(len(records)) // 32
    n = blocks[-1] + 1
    draws = np.random.default_rng(20261114).integers(0, n, size=(2000, n))
    def sums(values):
        return np.bincount(blocks, weights=values, minlength=n)[draws].sum(axis=1)
    result["paired_ci95_faster_ir_minus"] = {}
    for k in names:
        if k == "faster_ir":
            continue
        vals = {}
        for metric in ("psnr_db", "gradient_sum_u8"):
            delta = sums([r["faster_ir"][metric] - r[k][metric] for r in records])
            div = sums([1] * len(records)) if metric == "psnr_db" else 255 * sums([r["gradient_samples"] for r in records])
            vals[metric] = np.quantile(delta[div > 0] / div[div > 0], [.025, .975]).tolist()
        result["paired_ci95_faster_ir_minus"][k] = vals
    result["source_points_sha256"] = ready["points_sha256"]
    save(HERE / (scene + "_bands.json"), result)
    save_rows(HERE / (scene + "_bands_rows.json.gz"), records)
    print(scene, "bands", result["metrics"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("fit", "render", "score"))
    cli.add_argument("scene", choices=SCENES)
    args = cli.parse_args()
    {"fit": fit, "render": render, "score": score}[args.step](args.scene)
