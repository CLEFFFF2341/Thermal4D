"""Fit a rank-one RGB detail gain with training-only thermal supervision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
if os.name == "nt":
    dll = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HEADS = ("rgb_only", "correct_ir", "wrongtime_ir")
LUMA = np.array([.2126, .7152, .0722], np.float32)
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with Image.open(path) as image:
        if image.size != (320, 240) or image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Unexpected RGB input: {path}")
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def quantize(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def gradients(image):
    return tuple(cv2.Sobel(image, cv2.CV_32F, x, y, scale=.125, borderType=cv2.BORDER_REFLECT)
                 for x, y in ((1, 0), (0, 1)))


def energy_feature(power):
    return np.log1p(255 * np.sqrt(np.maximum(power, 0)))


def features(image):
    luma = image @ LUMA
    low = blur(image, 1)
    detail = image - low
    power = np.mean(detail ** 2, axis=2)
    local_power = blur(power, 1)
    gx, gy = gradients(luma)
    xx, yy, xy = (blur(term, 1) for term in (gx * gx, gy * gy, gx * gy))
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1 / 255**2)
    middle = np.mean((low - blur(image, 2)) ** 2, axis=2)
    ratio = np.log1p(power / (local_power + 1 / 255**2))
    matrix = np.stack((luma, np.ptp(image, axis=2), energy_feature(power),
                       energy_feature(local_power), energy_feature(xx + yy),
                       coherence, energy_feature(middle), ratio), axis=-1)
    return matrix, detail


def thermal_target(image):
    gx, gy = gradients(image)
    return energy_feature(np.mean(gx * gx + gy * gy, axis=-1))


def solve(cov, mean, scale, target_ids):
    features_count = 8
    reg = cov[:features_count, :features_count] + np.eye(features_count) * .001
    cross = cov[:features_count, target_ids]
    chol = np.linalg.cholesky(reg)
    whitened_cross = np.linalg.solve(chol, cross)
    u, values, vh = np.linalg.svd(whitened_cross, full_matrices=False)
    rank_one = (u[:, :1] * values[0]) @ vh[:1]
    standardized = np.linalg.solve(chol.T, rank_one)[:, 0]
    coeff = standardized * scale[8] / scale[:features_count]
    bias = mean[8] - mean[:features_count] @ coeff
    return dict(coefficients=coeff.tolist(), intercept=float(bias), singular_values=values.tolist())


def fit(output):
    start = time.monotonic()
    manifests = [ROOT / "data" / key / "alignment.json" for key in ("validation", "validation_wrongtime")]
    correct, wrong = [json.loads(p.read_text())["train"] for p in manifests]
    if len(correct) != 644 or len(wrong) != 644 or {r["thermal"] for r in correct} != {r["thermal"] for r in wrong}:
        raise ValueError("Expected registered optimization-only permutations")
    rng = np.random.Generator(np.random.PCG64(20261118))
    count = 0
    sums = np.zeros(11)
    products = np.zeros((11, 11))
    inputs = {}
    for index, (row, shifted) in enumerate(zip(correct, wrong, strict=True)):
        if row["rgb"] != shifted["rgb"] or row["thermal"] == shifted["thermal"]:
            raise ValueError(f"Wrong pair at row {index}")
        for path in (row["rgb"], row["thermal"], shifted["thermal"]):
            if path not in inputs:
                inputs[path] = sha(path)
        clean = read(row["rgb"])
        sample = (slice(index % 8, None, 8), slice(index // 8 % 8, None, 8))
        labels = [thermal_target(read(p))[sample] for p in (row["thermal"], shifted["thermal"])]
        for base, noise in ((blur(clean, .8), 1), (clean, 3)):
            z = quantize(base + rng.standard_normal(clean.shape, dtype=np.float32) * (noise / 255)).astype(np.float32) / 255
            x, d = features(z)
            gain = np.sum(d * (clean - z), axis=2) / (np.sum(d * d, axis=2) + 3 / 255**2)
            xs = x[sample]
            samples = np.concatenate((xs, np.stack((np.clip(gain[sample], -1, 1), *labels), axis=-1)), axis=-1)
            samples = samples[xs[..., 0] < .36].astype(np.float64)
            count += len(samples)
            sums += samples.sum(axis=0)
            products += samples.T @ samples
    mean = sums / count
    cov = products / count - np.outer(mean, mean)
    scale = np.sqrt(np.maximum(np.diag(cov), 0))
    scale[scale == 0] = 1
    cov /= np.outer(scale, scale)
    heads = {name: solve(cov, mean, scale, ids) for name, ids in zip(HEADS, ([8], [8, 9], [8, 10]), strict=True)}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(heads=heads, sample_count=count, train_rows=len(correct), seconds=time.monotonic()-start,
                       means=mean.tolist(), scales=scale.tolist(), manifest_sha256={str(p): sha(p) for p in manifests},
                       inputs_sha256=inputs, implementation_sha256=sha(__file__), numpy=np.__version__,
                       opencv=cv2.__version__, pid=os.getpid()), stream, indent=2, allow_nan=False)
    print(f"Fit {len(heads)} heads on {count} samples from {len(correct)} training frames", flush=True)


def render(weights, source, output):
    record = json.loads(weights.read_text())
    if record["implementation_sha256"] != sha(__file__):
        raise ValueError("Fitting and inference must use the same implementation")
    frames = sorted(source.glob("*.png"))
    if len(frames) != 92 or output.exists():
        raise ValueError("Expected 92 validation renders and a fresh output directory")
    for head in HEADS:
        (output / head).mkdir(parents=True)
    for path in frames:
        rgb = read(path)
        x, d = features(rgb)
        gate = np.clip((.36 - x[..., 0]) / .16, 0, 1)
        for name, head in record["heads"].items():
            a = x @ np.asarray(head["coefficients"]) + head["intercept"]
            result = quantize(rgb + (gate * np.clip(a, -.5, .5))[..., None] * d)
            Image.fromarray(result).save(output / name / path.name)
    print(f"Wrote {len(frames)} images for each of {len(HEADS)} heads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fit_cli = actions.add_parser("fit")
    fit_cli.add_argument("--out", type=Path, required=True)
    render_cli = actions.add_parser("render")
    render_cli.add_argument("--weights", type=Path, required=True)
    render_cli.add_argument("--source", type=Path, required=True)
    render_cli.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.out)
    else:
        render(args.weights, args.source, args.out)
