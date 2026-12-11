"""One optimization pass over training images for four fixed-geometry SH0 updates."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from train_ir_detail_filter import blur, gradients, read, sha
import cv2
import numpy as np

from gaussian_cpu_adjoint import backproject
from gaussian_cpu_render import ROOT, HEIGHT, WIDTH, _rgb_sh, blend, load_model, project, split_paths
from prepare_ir_wrongtime import frame_identity

ARMS = ("uniform", "rgb_only", "candidate", "wrongtime")
C0 = np.float32(.28209479177387814)
REPORT_ROOT = ROOT / "reports/gaussian_ir_consensus_20261118"
WEIGHT_ROOT = ROOT / "artifacts/gaussian_ir_consensus"


def train_pairs(manifest, split):
    data = json.loads(manifest.read_bytes())
    if (data["width"], data["height"]) != (WIDTH, HEIGHT):
        raise ValueError("Unexpected training resolution")
    rows, identities = [], []
    for original in data["train"]:
        row = dict(original)
        for band in ("rgb", "thermal"):
            path = Path(row[band])
            row[band] = str(path if path.is_absolute() else manifest.parent / band / path)
        identities.append(frame_identity(row))
        rows.append(row)
    expected = [i for i in range(736) if split == "official" or i % 16 not in (6, 9)]
    if [index for _, index in identities] != expected:
        raise ValueError("Unexpected optimization frame identities or sequence")
    by_key = dict(zip(identities, rows, strict=True))
    return [(row, camera, frame, by_key[camera, (frame+368) % 736]["thermal"])
            for row, (camera, frame) in zip(rows, identities, strict=True)]


def read_bound(path, digests):
    # Bind the same bytes that PIL decodes, including the second use of each
    # thermal image in the wrong-time arm.
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digests.setdefault(path, digest) != digest:
        raise ValueError(f"Training image changed during fit: {path}")
    return read(io.BytesIO(data))


def rank_weights(error):
    # Ascending average 1-based ranks for all pixels, including ties.
    _, inverse, counts = np.unique(error.ravel(), return_inverse=True, return_counts=True)
    mid = np.cumsum(counts) - .5 * (counts - 1)
    values = (1.75 - 1.5 * (mid - .5) / error.size).astype(np.float32)
    return values[inverse].reshape(error.shape)


def reliability(prediction, target):
    dx, dy = gradients(np.clip(prediction, 0, 1) - target)
    rms = np.sqrt(np.mean(dx*dx + dy*dy, axis=2))
    return rank_weights(blur(rms, 1.))


def update_view(num, den, ids, splats, rgb_colors, image, rgb, ir, shifted_ir):
    residual = rgb - image[:,:,:3]
    high = residual - blur(residual, 1.2)
    weights = [np.ones(residual.shape[:2], np.float32), reliability(image[:,:,:3], rgb),
               reliability(image[:,:,3:], ir), reliability(image[:,:,3:], shifted_ir)]
    h, w = weights[0].shape
    attributes = np.empty((h, w, len(ARMS), 4), dtype=np.float32)
    for arm, weight in enumerate(weights):
        attributes[:,:,arm,:3] = weight[:,:,None] * high
        attributes[:,:,arm,3] = weight
    response, _, _ = backproject(splats, attributes.reshape(h,w,-1))
    response = response.reshape(len(ids), len(ARMS), 4)
    active = rgb_colors[:,None,:] > 0
    num[ids] += response[:,:,:3] * active
    den[ids] += response[:,:,3:4] * active
    return weights


def finish(num, den):
    delta = np.clip(num / (den + 1.), -.05, .05).astype(np.float32)
    return (delta / C0)[:,None,:], {
        "positive_denominator_points": int(np.count_nonzero(np.any(den > 0, axis=1))),
        "positive_denominator_channels": int(np.count_nonzero(den > 0)),
        "nonzero_delta_points": int(np.count_nonzero(np.any(delta != 0, axis=1))),
        "clipped_channels_including_equal_boundary": int(np.count_nonzero(np.abs(delta) == np.float32(.05))),
        "mean_abs_delta_all_channels": float(np.mean(np.abs(delta), dtype=np.float64)),
        "max_abs_delta": float(np.max(np.abs(delta), initial=0)),
    }


def validated_bindings(split, checkpoint, manifest):
    calibration = ROOT / f"reports/gaussian_cpu_render_20261118/{split}.json"
    adjoint_check = ROOT / "reports/gaussian_cpu_adjoint_20261118/verification.json"
    base = json.loads(calibration.read_bytes())
    check = json.loads(adjoint_check.read_bytes())
    if (base["split"] != split or not base["pass"] or len(base["frames"]) != 4 or
            not all(frame["passed"] for frame in base["frames"]) or
            base["checkpoint_sha256"] != checkpoint["sha256"] or base["manifest_sha256"] != sha(manifest)):
        raise ValueError("Forward calibration does not bind the requested model and split")
    if check["returncode"] != 0 or not check["bindings_unchanged"]:
        raise ValueError("Adjoint verification failed")
    bindings = {str(Path(p)): d for p,d in base["sources"].items()}
    for p, digest in check["bindings_sha256"].items():
        path = str((ROOT / p).resolve())
        if bindings.setdefault(path, digest) != digest:
            raise ValueError(f"Calibration receipts disagree: {path}")
    for p,d in bindings.items():
        if sha(p) != d:
            raise ValueError(f"Calibrated input hash mismatch: {p}")
    for p in (Path(__file__).resolve(), Path(__file__).with_name("train_ir_detail_filter.py"),
              Path(__file__).with_name("prepare_ir_wrongtime.py"), calibration, adjoint_check, manifest):
        bindings[str(p)] = sha(p)
    return bindings


def measure_weights(weights, stats):
    for i, weight in enumerate(weights):
        rec = stats[i]
        total = float(np.sum(weight, dtype=np.float64))
        if abs(total / weight.size - 1) > 1e-7:
            raise ArithmeticError("Frame reliability weights lost unit mean")
        rec["pixels"] += weight.size
        rec["sum"] += total
        rec["sum_sq"] += float(np.sum(np.square(weight, dtype=np.float64)))
        rec["min"] = min(rec["min"], float(np.min(weight)))
        rec["max"] = max(rec["max"], float(np.max(weight)))
        bucket = np.clip(((weight-.25)*(8/1.5)).astype(np.int32), 0, 7)
        rec["histogram"] += np.bincount(bucket.ravel(), minlength=8)


def fit(split, weights_dir, report):
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    if report.exists() or any((weights_dir/f"{arm}.npz").exists() for arm in ARMS):
        raise FileExistsError("Training report or output parameters already exist")
    checkpoint, _, manifest = split_paths(split)
    pairs = train_pairs(manifest, split)
    bindings = validated_bindings(split, checkpoint, manifest)
    model = load_model(checkpoint["path"], checkpoint["sha256"])
    points = len(model["means"])
    num = np.zeros((points, len(ARMS), 3), dtype=np.float64)
    den = np.zeros_like(num)
    stats = [dict(pixels=0, sum=0., sum_sq=0., min=2., max=0., histogram=np.zeros(8,np.int64)) for _ in ARMS]
    digests, inputs = {}, []
    for index,(row, camera, frame, shifted_path) in enumerate(pairs):
        rgb, ir, shifted_ir = [read_bound(p, digests) for p in (row["rgb"], row["thermal"], shifted_path)]
        ids, splats, position = project(model, row)
        rgb_colors = _rgb_sh(model, ids, position)
        ir_colors = np.maximum(0, .5 + C0*model["thermal_dc"][ids, 0])
        image, _ = blend(splats, np.column_stack((rgb_colors, ir_colors)), np.zeros(6,np.float32), HEIGHT, WIDTH)
        weights = update_view(num, den, ids, splats, rgb_colors, image, rgb, ir, shifted_ir)
        measure_weights(weights, stats)
        inputs.append(dict(row=index, camera=camera, original_frame=frame, wrong_frame=(frame+368)%736,
                           rgb=row["rgb"], thermal=row["thermal"], wrong_thermal=shifted_path,
                           projected=len(ids)))
        if (index + 1) % 32 == 0 or index + 1 == len(pairs):
            print(f"{split} {index+1}/{len(pairs)} training views, {time.monotonic()-started:.1f}s", flush=True)
    if len(digests) != 2 * len(pairs) or not np.isfinite(num).all() or not np.isfinite(den).all():
        raise ValueError("Incomplete inputs or nonfinite accumulated statistics")
    weights_dir.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    coverage, distribution, hashes = {}, {}, {}
    with tempfile.TemporaryDirectory(prefix="fit-", dir=weights_dir) as tmp:
        stage = Path(tmp)
        for i,arm in enumerate(ARMS):
            sh0, coverage[arm] = finish(num[:,i], den[:,i])
            np.savez_compressed(stage/f"{arm}.npz", delta_sh0=sh0)
            hashes[arm] = sha(stage/f"{arm}.npz")
            rec = stats[i]
            mean = rec["sum"]/rec["pixels"]
            distribution[arm] = dict(pixels=rec["pixels"], mean=mean, min=rec["min"], max=rec["max"],
                                     std=max(0.,rec["sum_sq"]/rec["pixels"]-mean*mean)**.5,
                                     histogram=rec["histogram"].tolist())
        if any(sha(p) != d for p,d in bindings.items()):
            raise ValueError("Training dependencies changed during fit")
        for arm in ARMS:
            (stage/f"{arm}.npz").rename(weights_dir/f"{arm}.npz")
    result = dict(status="complete", split=split, checkpoint_path=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"],
                  manifest_path=str(manifest), manifest_sha256=bindings[str(manifest)], optimization_views=len(pairs),
                  optimization_epochs=1, point_count=points, arms=ARMS, weights_dir=str(weights_dir.resolve()),
                  weights_sha256=hashes, coverage=coverage, pixel_weight_distribution=distribution,
                  histogram_edges=np.linspace(.25,1.75,9).tolist(), inputs=inputs, training_image_sha256=digests,
                  source_sha256=bindings, started_utc=utc, seconds=time.monotonic()-started, pid=os.getpid(),
                  numpy=np.__version__, opencv=cv2.__version__, fit_space="fixed-geometry native-clamped RGB, additive SH0",
                  highpass_sigma=1.2, reliability_rms_blur_sigma=1., ridge=1., max_radiance_delta=.05, sh_c0=float(C0))
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Saved {len(ARMS)} heads for {len(pairs)} training views in {result['seconds']:.1f}s", flush=True)


def self_check():
    error = np.array([[1,1,2,7]], np.float32)
    np.testing.assert_array_equal(rank_weights(error), [[1.375,1.375,.8125,.4375]])
    np.testing.assert_array_equal(rank_weights(np.zeros((3,4),np.float32)), 1.)
    h, w = 9, 11
    rng = np.random.default_rng(20261118)
    rgb, ir, shifted, pred_ir = rng.uniform(0,1,(4,h,w,3)).astype(np.float32)
    ids = np.array([3,1])
    splat = np.array([[4.5,5.5,.31,.06,.65,.9],[4.5,3.5,.42,.12,.32,.31]], np.float32)
    colors = np.array([[2.5,.7,0.],[0.,.1,.2]], np.float32)
    pred_rgb, _ = blend(splat, colors, np.zeros(3), h,w)
    assert pred_rgb.max() > 1
    num = np.zeros((5,4,3),np.float64)
    den = np.zeros_like(num)
    weights = update_view(num, den, ids, splat, colors, np.dstack((pred_rgb,pred_ir)), rgb, ir, shifted)
    dense, _ = blend(splat, np.eye(len(ids)), np.zeros(len(ids)), h,w)
    r = rgb-pred_rgb
    high = r-blur(r,1.2)
    for i,weight in enumerate(weights):
        assert abs(weight.mean(dtype=np.float64)-1.) < 1e-7
        expected_num = np.einsum("hwp,hwc->pc",dense.astype(np.float64),high*weight[:,:,None]) * (colors>0)
        expected_den = np.einsum("hwp,hw->p",dense.astype(np.float64),weight)[:,None] * (colors>0)
        np.testing.assert_allclose(num[ids,i], expected_num, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(den[ids,i], expected_den, rtol=1e-12, atol=1e-12)
        assert not den[[0,2,4]].any()
        sh0, _ = finish(num[:,i], den[:,i])
        np.testing.assert_allclose(C0*sh0[ids,0], np.clip(expected_num/(expected_den+1),-.05,.05), atol=1e-8)
    if np.array_equal(weights[2], weights[3]):
        raise ValueError("Wrong-time synthetic weights coincide")
    metas = [ROOT/"data/validation/alignment.json", ROOT.parent/"FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"]
    counts = {s:len(train_pairs(p,s)) for s,p in zip(("seed0","official"),metas,strict=True)}
    print(json.dumps(dict(synthetic_pass=True, optimization_rows=counts, rank_ties=True, image_pixels_read=0)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--split", choices=("seed0","seed1","official"))
    action.add_argument("--self-check", action="store_true")
    cli.add_argument("--weights-dir", type=Path)
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    if args.self_check:
        self_check()
    else:
        fit(args.split, args.weights_dir or WEIGHT_ROOT/args.split, args.report or REPORT_ROOT/args.split/"training.json")
