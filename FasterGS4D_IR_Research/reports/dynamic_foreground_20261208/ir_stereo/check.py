"""Check train-only RGB stereo seeds against independent thermal epipolar patch matches."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native"))
sys.path.insert(0, str(HERE.parent / "motion"))
from seed_cloud import ROOT, camera, destination, digest, save_json
from velocity import project

sys.path.insert(0, str(ROOT))
from reports.pourhotwater_training_controls.verification import audit

PATCH = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-3, 4)), -1).reshape(-1, 2)
SHIFTS = np.arange(-10, 11)
REGIONS = {"all": lambda r: np.ones(len(r), bool),
           "thermal_structure": lambda r: r >= 1,
           "non_thermal_structure": lambda r: r == 0,
           "dark_thermal_structure": lambda r: r == 2}


def grids(xyz, source, target):
    """Project a frontoparallel source patch, then search away/toward the anchor camera."""
    uv, depth = project(xyz, source)
    k, cam = camera(source)
    offsets = PATCH / np.diag(k)[:2]
    plane = xyz[:, None, :] + depth[:, None, None] * (offsets @ cam[:3, :2].T)
    proj, patch_z = project(plane.reshape(-1, 3), target)
    proj = proj.reshape(len(xyz), len(PATCH), 2)
    center, _ = project(xyz, target)
    closer, _ = project(.9 * xyz + .1 * cam[:3, 3], target)
    direction = closer - center
    norm = np.linalg.norm(direction, axis=1)
    direction /= np.maximum(norm[:, None], 1e-5)
    src = uv[:, None, :] + PATCH
    dst = proj[:, None, :, :] + direction[:, None, None, :] * SHIFTS[None, :, None, None]
    def valid(grid):
        flat = grid.reshape(len(xyz), -1, 2)
        return np.all((flat >= 0) & (flat < (319, 239)), axis=(1, 2))
    keep = valid(src) & valid(dst) & (norm > 1e-5) & (patch_z.reshape(len(xyz), -1).min(axis=1) > 0)
    return keep, src[keep].astype(np.float32), dst[keep].astype(np.float32)


def sample_patches(image, coords):
    shape = coords.shape[:-1]
    coords = coords.reshape(-1, shape[-1], 2)
    pixel = cv2.remap(image, coords, None, cv2.INTER_LINEAR).reshape(*shape, 3).astype(np.float32)
    centered = pixel - np.mean(pixel, axis=-2, keepdims=True)
    rms = np.sqrt(np.mean(centered**2, axis=(-2, -1)))
    return centered, rms


def match(image, other, src, dst):
    a, ra = sample_patches(image, src)
    b, rb = sample_patches(other, dst)
    # Remove local per-channel offsets. Compare RGB against RGB, thermal PNG against thermal PNG.
    dot = np.mean(a[:, None, :, :] * b, axis=(-2, -1))
    ncc = dot / np.maximum(ra[:, None] * rb, 1e-8)
    ncc[rb < 3] = -2
    center = len(SHIFTS) // 2
    best = ncc.argmax(axis=1)
    peak = ncc[np.arange(len(a)), best]
    away = abs(SHIFTS - SHIFTS[best, None]) >= 3
    runner = np.max(np.where(away, ncc, -2), axis=1)
    textured = (ra >= 3) & (rb[:, center] >= 3)
    confident = (ra >= 3) & (peak >= .75) & (runner > -2) & (peak - runner >= .05) & (abs(SHIFTS[best]) < 10)
    return np.column_stack((textured, confident, SHIFTS[best], ncc[:, center]))


def median(values):
    return float(np.median(values)) if len(values) else None


def single_stats(a):
    textured, conf, shift, ncc = a.T
    good = conf.astype(bool)
    close = np.abs(shift[good]) <= 2
    return dict(pairs=len(a), textured_zero=int(textured.sum()), confident=int(good.sum()),
                confident_within_2px=int(close.sum()),
                confident_fraction=float(good.mean()),
                within_2px_fraction_of_confident=float(close.mean()) if len(close) else None,
                ncc_at_rgb_depth_median_if_textured=median(ncc[textured.astype(bool)]),
                signed_shift_median_if_confident=median(shift[good]),
                signed_shift_histogram_minus_9_to_9=np.bincount(shift[good].astype(int) + 9, minlength=19).tolist())


def double_stats(p):
    a, b = p[:, :2], p[:, 2:]
    both = (a[:, 0] == 1) & (b[:, 0] == 1)
    x, y = a[both, 1], b[both, 1]
    close = (abs(x) <= 2) & (abs(y) <= 2)
    return dict(paired_seeds=len(p), both_confident=len(x), both_confident_and_within_2px=int(close.sum()),
                both_within_2px_fraction_of_both_confident=float(close.mean()) if len(x) else None,
                median_abs_mean_shift_px=median(abs(x+y)/2),
                median_half_disagreement_px=median(abs(x-y)/2))


def summarize(parts, analyze, by_camera=False):
    out = {}
    for (lag, band), items in parts.items():
        rows = np.concatenate(items)
        for name, mask in REGIONS.items():
            group = rows[mask(rows[:, 0])]
            if len(group):
                root = out.setdefault(str(lag), {}).setdefault(band, {})
                if by_camera:
                    root[name] = {side: analyze(group[group[:, 1] == i, 2:])
                                  for i, side in enumerate(("left", "right"))}
                else:
                    root[name] = analyze(group[:, 2:])
    return out


def check(scene):
    cv2.setNumThreads(2)
    geom = ROOT / "reports/dtg_cross_scene/geometry" / scene
    ready = json.loads((geom / "ready.json").read_bytes())
    data = Path(ready["faster_dataset"])
    assert digest(data / "alignment.json") == ready["alignment_sha256"]
    assert digest(geom / "aligned_png_sha256.json") == ready["aligned_png_sha256"]
    rows = json.loads((data / "alignment.json").read_bytes())["train"]
    hashes = json.loads((geom / "aligned_png_sha256.json").read_bytes())
    receipt = json.loads((HERE.parent / "native" / scene / "cloud.json").read_bytes())
    assert receipt["cloud_sha256"] == digest(destination(scene))
    with np.load(destination(scene)) as cloud:
        xyz, times = cloud["xyz"], cloud["timestamp"].reshape(-1)
    mask_fn = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    unique = set()
    @lru_cache(maxsize=24)
    def image(index, band):
        rel = f"{band}/{rows[index][band]}"
        path = data / rel
        assert digest(path) == hashes[rel]
        unique.add(rel)
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    singles, doubles = defaultdict(list), defaultdict(list)
    rng = np.random.default_rng(8321)
    total = 0
    for frame in receipt["frames"]:
        i = frame["index"]
        indices = np.flatnonzero(np.isclose(times, rows[i]["timestamp"], rtol=0, atol=1e-7))
        assert len(indices) == frame["seeds"]
        indices = rng.choice(indices, min(192, len(indices)), replace=False)
        pts = xyz[indices]
        total += len(pts)
        cols, lines = np.round(project(pts, rows[i])[0]).astype(int).T
        masks = mask_fn(image(i, "rgb").astype(np.float32)/255, image(i, "thermal").astype(np.float32)/255)
        regions = (masks["thermal_structure"][lines, cols].astype(int)
                   + masks["dark_thermal_structure"][lines, cols])
        for lag in (1, 3):
            offsets = [-lag, lag]
            both = {band: [] for band in ("rgb", "thermal")}
            for offset in offsets:
                j = i + offset
                if not 0 <= j < len(rows):
                    continue
                assert audit.camera(rows[i]["rgb"]) != audit.camera(rows[j]["rgb"])
                valid, a, b = grids(pts, rows[i], rows[j])
                for band in both:
                    matched = match(image(i, band), image(j, band), a, b)
                    side = int(audit.camera(rows[i]["rgb"]) == "right")
                    singles[lag, band].append(np.column_stack([regions[valid], np.full(valid.sum(), side), matched]))
                    corr = np.full((len(indices), 2), np.nan)
                    corr[valid] = matched[:, 1:3]
                    both[band].append(corr)
            for band, directions in both.items():
                if len(directions) == 2:
                    z = np.column_stack([regions, np.full(len(regions), side), *directions])
                    doubles[lag, band].append(z[np.isfinite(z).all(axis=1)])
    return dict(scene=scene, generator_sha256=digest(Path(__file__)), sampled_seed_count=total,
                seed_count=len(xyz), anchors=len(receipt["frames"]), checked_unique_train_pngs=len(unique),
                heldout_images_read=0, cloud_sha256=receipt["cloud_sha256"],
                alignment_sha256=ready["alignment_sha256"], aligned_png_sha256=ready["aligned_png_sha256"],
                mask_source_sha256=digest(audit.METRIC_SOURCE),
                sample="Uniform up to 192 seeds per anchor, RNG 8321, complete 7x7 patch and [-10,10] epipolar search in bounds.",
                match="RGB-to-RGB and palette-thermal-to-palette-thermal independently. Zero-mean RGB NCC, per-channel centered, RMS >= 3/255 both patches, peak >= .75, 3px-separated runner gap >= .05, absolute winner <10px.",
                shift="Signed toward closer anchor depth. Zero is the prediction of the frozen RGB triangulation. ±1 uses an RGB depth-fitting view, ±3 is an independent opposite-camera training frame for both bands.",
                denominator="Single neighbor counts point-frame pairs. Paired counts count each sampled point once per absolute lag if both full searches in bounds. Regions overlap only through all and dark subset.",
                pairs=summarize(singles, single_stats), bilateral=summarize(doubles, double_stats),
                camera_pairs=summarize(singles, single_stats, by_camera=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=["Bacon", "HotPressMachine"])
    args = cli.parse_args()
    save_json(HERE / (args.scene + ".json"), check(args.scene))
