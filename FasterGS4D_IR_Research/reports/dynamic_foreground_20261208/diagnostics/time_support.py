"""Audit Bacon seed-0 endpoint support and occlusion-weighted time-local coverage on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUITE = ROOT/"reports/dtg_cross_scene"
DIAG = ROOT/"reports/dtg_pair_diagnosis"
sys.path[:0] = [str(ROOT/"deployment"), str(DIAG)]
from generalization_faster import digest, read, save
from gaussian_cpu_geometry import MIN_ALPHA, MIN_MARGINAL, load_model, temporal_gate
from gaussian_cpu_render import _rgb_sh, blend, project, to_png_codes
from bacon_region_figure import change_mask
from spatial import bacon_shapes
from temporal_change import decode


def checked(path, signature):
    if digest(path) != signature:
        raise ValueError(f"Digest mismatch: {path}")
    return path


def geometry():
    geo = SUITE/"geometry/Bacon"
    ready = read(geo/"ready.json")
    audited = read(SUITE/"integrity/Bacon/audit.json")
    checked(geo/"ready.json", audited["geometry_sha256"])
    data = Path(ready["faster_dataset"])
    manifest = read(checked(data/"alignment.json", ready["alignment_sha256"]))
    hashes = read(checked(geo/"aligned_png_sha256.json", ready["aligned_png_sha256"]))
    def gt(row):
        key = "rgb/" + row["rgb"]
        blob = (data/key).read_bytes()
        if hashlib.sha256(blob).hexdigest() != hashes[key]:
            raise ValueError("GT hash: " + key)
        return decode(blob)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    times = np.array([r["timestamp"] for r in manifest["test"]])
    # Both physical views at adjacent times around the midpoint of each chronological octile.
    centers = [2 * (len(times) * (2*j+1) // 32) for j in range(8)]
    sample = []
    for i in (k+d for k in centers for d in (0, 1)):
        row = manifest["test"][i]
        side = "left" if "_left_" in row["rgb"] else "right"
        neighbors = [manifest["train"][j] for j in (i-1, i+1)]
        if any(f"_{side}_" not in n["rgb"] for n in neighbors):
            raise ValueError("neighbor camera")
        target = gt(row)
        valid, high = change_mask(target, [gt(n) for n in neighbors])
        shapes, _ = bacon_shapes(i, side)
        regions = {"full": np.ones_like(valid), "high_change": high, "other_valid": valid & ~high,
                   "table_edge": shapes == 1, "above_table_edge": shapes == 0}
        sample.append((i, side, row, regions, target[:, :, ::-1]))
    return sample, times, audited["geometry_sha256"], ready["points"]


def dtg_summary():
    train = read(SUITE/"Bacon/dtg/train.json")
    base = ROOT/"artifacts/dtg_cross_scene/Bacon/dtg/base"
    files = train["files"]
    for rel, sha in files.items():
        checked(base / rel, sha)
    with (base/"point_cloud/iteration_30000/point_cloud.ply").open("rb") as f:
        header = []
        while (line := f.readline()) and line.strip() != b"end_header":
            header.append(line.decode("ascii").strip())
    vertices, = [int(x.split()[2]) for x in header if x.startswith("element vertex ")]
    if vertices != train["verified_export"]["points"]:
        raise ValueError("DTG point count")
    return dict(iterations=train["iterations"], seed=train["seed"], gaussians=vertices, files=files,
                temporal_parameterization="time-conditioned deformation MLP and modality routing; no direct per-Gaussian 4D covariance or matching temporal sigma")


def quantiles(values):
    return {str(q): float(np.quantile(values, q)) for q in (.01, .10, .25, .50, .75, .90, .99)}


def run(method, output):
    scene, seed = "Bacon", 0
    if method == "faster_ir":
        report = SUITE/scene/"faster"
        checkpoint = ROOT/"artifacts/dtg_cross_scene/Bacon/faster/base/final.pt"
        config = ROOT/"configs/dtg_cross_scene/Bacon/faster.yaml"
    else:
        report = HERE.parent/"native/Bacon/seed0"
        checkpoint = ROOT/read(report/"train.json")["checkpoint"]
        config = report/"config.yaml"
    train = read(report/"train.json")
    if (train["seed"], train["iterations"]) != (seed, 30000):
        raise ValueError("requires seed 0 and 30k")
    render = read(report/"render_base.json")
    sample, times, geo_sha, sfm_points = geometry()
    if render["geometry_sha256"] != geo_sha or render["checkpoint_sha256"] != train["checkpoint_sha256"]:
        raise ValueError("misbound render")
    prediction = render["predictions"]["test"]
    zp = checked(ROOT/prediction["path"], prediction["sha256"])
    cfg = yaml.safe_load(checked(config, train["config_sha256"]).read_bytes())
    if cfg["RENDERER"]["SCALE_MODIFIER"] != 1 or cfg["TRAINING"]["USE_RANDOM_BACKGROUND_COLOR"]:
        raise ValueError("requires stock scale and black background")
    model = load_model(checkpoint, train["checkpoint_sha256"])
    sigma = np.sqrt(model["temporal_variance"].astype(np.float64))
    n = len(sigma)
    if n != train.get("final_gaussians", train.get("gaussians")):
        raise ValueError("checkpoint count")
    eligible = model["valid"] & (model["opacity"] >= MIN_ALPHA)
    # Native marginal and effective alpha culling both apply. Intersect support with tested duration.
    cutoff = np.maximum(float(MIN_MARGINAL), float(MIN_ALPHA)/np.maximum(model["opacity"], 1e-30))
    half = sigma * np.sqrt(-2 * np.log(np.minimum(1., cutoff)))
    start = np.maximum(times.min(), model["means_t"]-half)
    end = np.minimum(times.max(), model["means_t"]+half)
    duration = np.where(eligible, np.maximum(0., end-start)/np.ptp(times), 0.)
    any_time = eligible & (start <= end)
    counts = {str(cut): int(np.sum(any_time & (sigma <= cut))) for cut in (.026, .05, .085, .10)}
    support = dict(total=n, peak_capacity=cfg["TRAINING"]["MAX_GAUSSIANS"], ever_active=int(any_time.sum()),
                   sigma_quantiles=quantiles(sigma[any_time]),
                   count_with_sigma_at_most=counts, duration_fraction_quantiles=quantiles(duration[any_time]),
                   count_with_nonempty_support_at_most_tenth_of_test_span=int(np.sum(any_time & (duration <= .1))))
    initialization = dict(sfm_points=sfm_points, extra_stereo_points=0)
    cuts = (.026, .05, .085)
    if method != "faster_ir":
        cloud = ROOT/"artifacts/dynamic_foreground_20261208/native/Bacon/seed_cloud.npz"
        with np.load(checked(cloud, train["initialization_sha256"])) as archive:
            initial_sigma = archive["sigma_time"]
        if (len(initial_sigma), train["initializer_sfm_points"]) != (train["initializer_stereo_points"], sfm_points):
            raise ValueError("initial cloud counts")
        initialization.update(extra_stereo_points=len(initial_sigma), cloud_sha256=train["initialization_sha256"],
                              extra_counts_by_sigma={f"{s:.3f}":int(np.sum(initial_sigma == s))
                                                     for s in np.unique(initial_sigma)})
        log = report/"attempts"/train["completed_attempt"]/"iterations.jsonl"
        samples = [entry for line in log.read_bytes().splitlines() if "iteration" in (entry := json.loads(line))]
        log_sha = digest(log)
    else:
        samples = train["cuda_cache"]["samples"]
        log_sha = train["cuda_cache"]["sha256"]
    if ([s["iteration"] for s in samples] != list(range(0, 30000, 100))
            or samples[0]["gaussians"] != sfm_points + initialization["extra_stereo_points"]):
        raise ValueError("invalid topology trace")
    cap = cfg["TRAINING"]["MAX_GAUSSIANS"]
    milestones = {
        "report_sha256": digest(report/"train.json"), "log_sha256": log_sha, "sampling_interval_steps": 100,
        "first_sample_at_capacity_fraction": {str(c):next((s["iteration"] for s in samples
                    if s["gaussians"] >= cap*c), None) for c in (.5, .9, .99)},
        "samples": {str(s["iteration"]):s["gaussians"] for s in samples if s["iteration"] in
                    (0, 1000, 2000, 3000, 5000, 10000, 15000, 29900)}}
    frames = []
    with ZipFile(zp) as archive:
        for i, side, row, masks, gt in sample:
            ids, params, position = project(model, row)
            rgb = _rgb_sh(model, ids, position)
            short = sigma[ids] <= .05
            label = np.column_stack([rgb, *(sigma[ids] <= cut for cut in cuts)])
            image, trans = blend(params, label, np.zeros(label.shape[1], np.float32), 240, 320)
            native = decode(archive.read(f"{i:05d}.png"))[:, :, ::-1]
            discrepancy = np.abs(to_png_codes(image[:, :, :3]).astype(np.int16) - native)
            squared = np.square(native.astype(np.int32)-gt).sum(axis=2)
            regions = {}
            for name, mask in masks.items():
                alpha = 1 - trans[mask]
                local = image[mask, 3:].sum(axis=0, dtype=np.float64)
                regions[name] = dict(pixels=int(mask.sum()), alpha_sum=float(alpha.sum(dtype=np.float64)),
                                     local_alpha_sums=local.tolist(), rgb_sse_u8=int(squared[mask].sum()))
            frames.append(dict(index=i, camera=side, timestamp=row["timestamp"], rgb=row["rgb"],
                               temporally_active=int(temporal_gate(model, row["timestamp"])[0].sum()),
                               projected=len(ids), projected_short=int(short.sum()),
                               mean_abs_channel_codes_vs_native=float(discrepancy.mean()),
                               fraction_channel_error_gt2=float((discrepancy > 2).mean()), regions=regions))
    max_mean = max(f["mean_abs_channel_codes_vs_native"] for f in frames)
    max_gt2 = max(f["fraction_channel_error_gt2"] for f in frames)
    if max_mean > .25 or max_gt2 > .001:
        raise ValueError(f"CPU projection disagrees with native PNG: mean={max_mean}, >2={max_gt2}")
    region_summary = {}
    for k in frames[0]["regions"]:
        values = [f["regions"][k] for f in frames]
        count = sum(v["pixels"] for v in values)
        alpha = sum(v["alpha_sum"] for v in values)
        local = np.sum([v["local_alpha_sums"] for v in values], axis=0)
        sse = sum(v["rgb_sse_u8"] for v in values)
        region_summary[k] = dict(pixels=count, mean_alpha=alpha/count, mean_alpha_from_sigma_le_0_05=local[1]/count,
                                 fraction_of_alpha_from_sigma_at_most={str(cut): val/alpha for cut, val in zip(cuts, local)},
                                 pooled_rgb_psnr_db=float(10*np.log10(255**2*(3*count)/sse)))
    save(output, dict(scene=scene, method=method, seed=seed, stage="base", step=30000, geometry_sha256=geo_sha,
         checkpoint_sha256=train["checkpoint_sha256"], test_zip_sha256=prediction["sha256"], script_sha256=digest(__file__),
         config_sha256=train["config_sha256"], normalized_test_time=[float(times.min()), float(times.max())],
         initialization=initialization, topology_milestones=milestones, temporal_support=support, alpha_sigma_cutoffs=list(cuts),
         region_summary=region_summary, frames=frames, dtg_context=dtg_summary(),
         native_replay=dict(max_frame_mean_abs_codes=max_mean, max_frame_fraction_error_gt2=max_gt2),
         definitions=dict(sigma="sqrt of the rotated 4D time-time marginal covariance in normalized time",
             support="native temporal marginal >= 0.05 and effective opacity >= 1/255 within test span",
             local_alpha="occlusion-weighted native alpha composite with label 1 for sigma <= the indicated cutoff",
             high_change="top 20% change in jointly valid area after same-side neighbor homography alignment",
             sample="the paired central test times of eight fixed chronological octiles (16 frames)",
             lineage="pruning, densification and reordering remove persistent row identity; endpoint classification counts all learned primitives")))
    print(method, support, region_summary["high_change"], "native replay max mean codes", max_mean, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("faster_ir", "stereo_temporal"))
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    run(opts.method, opts.output or HERE / f"Bacon_{opts.method}_seed0.json")
