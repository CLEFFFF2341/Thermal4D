"""Score frozen native PNGs and measure the rotated temporal covariance of the 30k model."""
import gc
import os
from pathlib import Path
import sys
import zipfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from control import BASE, HERE, ROOT, TemporalSplit, digest, read, save
import stages
from archive_generalization_faster import pack_predictions
from gaussian_cpu_geometry import _read_arrays, load_model, temporal_gate


def quantiles(values):
    return {str(p): float(np.percentile(values, p)) for p in (10, 50, 90)}


def temporal_support(job):
    record = job.verify_stage("train")
    model = load_model(job.base, record["checkpoint_sha256"])
    arrays, _ = _read_arrays(job.base, record["checkpoint_sha256"])
    frames = job.split()["test"]
    n = len(frames)
    assert n == 808 and all(abs(v["timestamp"] - i/n) < 1e-7 for i, v in enumerate(frames))
    valid = model["valid"] & (model["opacity"] >= 1/255)
    sigma = np.sqrt(model["temporal_variance"])
    raw = np.exp(arrays["log_t"][:, 0])
    center = model["means_t"]
    half = np.sqrt(2 * model["temporal_variance"] * np.log(np.maximum(1., np.minimum(20., 255.*model["opacity"]))))
    span = np.where(valid, np.maximum(0, np.minimum((n-1)/n, center+half) - np.maximum(0, center-half)), 0.) * n
    indices = np.linspace(1, n-2, 32, dtype=int).tolist()
    counts, adjacent = [], []
    for i in indices:
        before, active, after = [temporal_gate(model, frames[k]["timestamp"])[0] for k in (i-1, i, i+1)]
        counts.append(int(active.sum()))
        adjacent.append(float(np.sum(before & active & after) / np.sum(active)))
    return dict(checkpoint_sha256=record["checkpoint_sha256"], gaussians=len(center), valid=int(valid.sum()),
                sample_indices=indices, active_count_by_time=counts, mean_active=float(np.mean(counts)),
                adjacent_persistence=float(np.mean(adjacent)), support_frame_intervals=quantiles(span),
                raw_fourth_axis_sigma=quantiles(raw[valid]), physical_t_variance=quantiles(model["temporal_variance"][valid]),
                physical_t_sigma_frame_intervals=quantiles(sigma[valid]*n),
                physical_sigma_over_raw_fourth_axis=quantiles(sigma[valid]/raw[valid]))


def evaluate(job, *, original):
    native = job.verify_stage("native")
    binding = BASE.report.parent / "data/aligned_png_sha256.json"
    validation = read(BASE.report.parent / "data/validation.json")
    assert validation["aligned_png_sha256"] == digest(binding) and validation["alignment_sha256"] == native["manifest_sha256"]
    truth_hashes = read(binding)
    fit_path = HERE.parent / "fit/per_view.json"
    fit_receipt = read(HERE.parent / "fit/result.json")
    assert digest(fit_path) == fit_receipt["fit_frames_sha256"]
    original_rows = {(r["split"], r["index"]):r for r in read(fit_path)}
    zip_path = HERE.parent / "fit/native_train_rgb.zip"
    assert digest(zip_path) == fit_receipt["training_predictions_zip_sha256"]
    masks = stages.reference_functions(stages.METRIC_SOURCE.read_bytes())["region_masks"]
    result, per_view = {}, []
    data = job.split()
    with zipfile.ZipFile(zip_path) as z:
        for split in ("train", "test"):
            result[split] = {}
            if original:
                folder = zipfile.Path(z, "faster_base/") if split == "train" else Path(native["pred_root"])
            else:
                folder = job.output / "native" / split
            for i, row in enumerate(data[split]):
                name = f"{i:05d}.png"
                ref = original_rows[split, i]
                assert ref["timestamp"] == row["timestamp"] and ref["rgb"] == row["rgb"]
                checksum = ref["prediction_sha256"]["faster_base"] if original else native["frames"][split][name]
                img = stages.image(folder / name, checksum)
                rgb, ir = [stages.image(job.data / field / row[field], truth_hashes[f"{field}/{row[field]}"]) for field in ("rgb","thermal")]
                region = masks(rgb, ir)[stages.ROI]
                mx, my = region[:, 1:] & region[:, :-1], region[1:] & region[:-1]
                psnr, err = stages.residual_scores(img, rgb, mx, my)
                if original:
                    assert psnr == ref["psnr"]["faster_base"]
                per_view.append(dict(index=i, split=split, camera=ref["side"], psnr=psnr, error_sum=err,
                                     gradient_samples=3*int(mx.sum()+my.sum())))
            for camera in ("all", "left", "right"):
                rows = [r for r in per_view if r["split"] == split and (camera == "all" or r["camera"] == camera)]
                result[split][camera] = dict(n=len(rows), psnr=stages.mean([r["psnr"] for r in rows]),
                                             gradient_mae=sum(r["error_sum"] for r in rows)/sum(r["gradient_samples"] for r in rows))
    return per_view, result


def baseline():
    base_rows, baseline_metrics = evaluate(BASE, original=True)
    existing = read(HERE.parent / "stages_PourHotWater.json")["all"]["scores"]["faster_base"]
    assert baseline_metrics["test"]["all"]["psnr"] == existing["psnr"]
    assert abs(baseline_metrics["test"]["all"]["gradient_mae"] - existing["gradient_mae"]) < 1e-12
    support = temporal_support(BASE)
    previous = read(HERE.parent / "temporal_support.json")[BASE.scene]
    assert support["active_count_by_time"] == previous["temporal_active_counts"]
    assert support["support_frame_intervals"]["50"] == previous["median_in_range_temporal_support_in_frame_intervals"]
    save(HERE / "baseline_per_view.json", base_rows)
    save(HERE / "baseline.json", dict(summary=baseline_metrics, support=support,
         per_view_sha256=digest(HERE / "baseline_per_view.json"), metric_source_sha256=digest(stages.METRIC_SOURCE),
         train_receipt_sha256=digest(BASE.report / "train.json"), manifest_sha256=digest(BASE.manifest)))


def score(job):
    baseline_result = read(HERE / "baseline.json")
    assert baseline_result["train_receipt_sha256"] == digest(BASE.report / "train.json")
    assert baseline_result["metric_source_sha256"] == digest(stages.METRIC_SOURCE)
    assert baseline_result["per_view_sha256"] == digest(HERE / "baseline_per_view.json")
    assert baseline_result["manifest_sha256"] == digest(job.manifest)
    native = job.verify_stage("native")
    rows, summary = evaluate(job, original=False)
    old = read(HERE / "baseline_per_view.json")
    assert len(old) == len(rows) == 1616
    assert all((a["index"], a["split"], a["camera"], a["gradient_samples"]) ==
               (b["index"], b["split"], b["camera"], b["gradient_samples"]) for a,b in zip(old,rows))
    contrasts = {}
    for split, cameras in summary.items():
        contrasts[split] = {c:{k:v[k]-baseline_result["summary"][split][c][k] for k in ("psnr","gradient_mae")}
                            for c,v in cameras.items()}
    save(HERE / "per_view.json", rows)
    gc.collect()
    support = temporal_support(job)
    groups = {s:(job.output/"native"/s, native["frames"][s]) for s in ("train","test")}
    archive = job.artifacts / "native_rgb.zip"
    pack_predictions(archive, groups, {f"{i:05d}.png" for i in range(808)})
    job.record("score", summary=summary, candidate_minus_original=contrasts, checkpoint_sha256=native["checkpoint_sha256"],
               baseline_sha256=digest(HERE/"baseline.json"), per_view_sha256=digest(HERE/"per_view.json"),
               support=support, archive=str(archive), archive_sha256=digest(archive))


if __name__ == "__main__":
    TemporalSplit().configure()
    baseline()
