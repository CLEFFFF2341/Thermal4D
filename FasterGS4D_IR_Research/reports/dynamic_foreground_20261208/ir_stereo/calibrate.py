"""Fit sensor-to-RGB structural alignment on one set of training blocks and test on the other."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import check as diag
import cv2
import numpy as np
from scipy.optimize import minimize

from seed_cloud import ROOT, camera, destination, digest, save_json
from velocity import project

HERE = Path(__file__).resolve().parent
H, W = 240, 320
CENTER = np.array([W/2, H/2])
IDENTITY = np.array([0., 0., 1.])
BINS = 8
CAP = 6.
BLOCK = 76


def forward(xy, param):
    """RGB image coordinate to the heat sensor coordinate of the same physical camera."""
    return CENTER + (xy-CENTER) * param[2] + param[:2]


def inverse(xy, param):
    return CENTER + (xy-CENTER-param[:2]) / param[2]


def contours(image):
    """Thin pseudo-color or RGB edges with their unsigned maximal three-channel gradient orientation."""
    smooth = cv2.GaussianBlur(image.astype(np.float32), (5, 5), .8)
    gx = cv2.Sobel(smooth, -1, 1, 0, scale=1/8)
    gy = cv2.Sobel(smooth, -1, 0, 1, scale=1/8)
    xx = (gx**2).mean(axis=-1)
    yy = (gy**2).mean(axis=-1)
    xy = (gx*gy).mean(axis=-1)
    theta = .5 * np.arctan2(2*xy, xx-yy)
    mag = np.sqrt(.5*(xx+yy+np.hypot(xx-yy, 2*xy)))
    y, x = np.mgrid[:H, :W].astype(np.float32)
    delta_x, delta_y = np.cos(theta), np.sin(theta)
    lo = cv2.remap(mag, x-delta_x, y-delta_y, cv2.INTER_LINEAR)
    hi = cv2.remap(mag, x+delta_x, y+delta_y, cv2.INTER_LINEAR)
    selected = (mag >= lo) & (mag >= hi) & (mag > max(1.5, np.quantile(mag, .75)))
    bins = np.round(theta * (BINS / np.pi)).astype(int) % BINS
    return selected, bins


def anchors(rgb, ir, rng):
    edge, orientation = contours(rgb)
    volume = []
    for angle in range(BINS):
        distance = np.abs(orientation-angle)
        target = edge & (np.minimum(distance, BINS-distance) <= 1)
        dist = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        volume.append(np.round(np.minimum(dist, CAP)*40).astype(np.uint8))
    thermal, angle = contours(ir)
    y, x = np.nonzero(thermal)
    # Fixed unwarped interior avoids winning by moving hard-to-match contours out of bounds.
    valid = (x >= 55) & (x < W-55) & (y >= 50) & (y < H-50)
    y, x = y[valid], x[valid]
    ids = rng.choice(len(x), min(192, len(x)), replace=False)
    return np.stack(volume), np.column_stack([x[ids], y[ids]]), angle[y[ids], x[ids]]


class EdgeCost:
    def __init__(self, frames):
        self.volume = np.stack([f["dist"] for f in frames]).reshape(-1)
        self.uv = np.concatenate([f["uv"] for f in frames])
        self.base = np.concatenate([(i*BINS + f["bins"])*W*H for i, f in enumerate(frames)])
        self.frame = np.concatenate([np.full(len(f["uv"]), f["index"]) for f in frames])

    def residual(self, param):
        uv = inverse(self.uv, param)
        x = np.clip(uv[:, 0], 0, W-1.001)
        y = np.clip(uv[:, 1], 0, H-1.001)
        ix, iy = x.astype(int), y.astype(int)
        idx = self.base + iy*W + ix
        tx, ty = x-ix, y-iy
        top = self.volume[idx]*(1-tx) + self.volume[idx+1]*tx
        bottom = self.volume[idx+W]*(1-tx) + self.volume[idx+W+1]*tx
        return ((1-ty)*top + ty*bottom) / 40

    def fit(self):
        def score(p):
            return self.residual(p).mean()
        grid = [(score((x, y, scale)), (x, y, scale)) for scale in (.8, .9, 1., 1.1, 1.2)
                for x in range(-28, 29, 4) for y in range(-28, 29, 4)]
        best = []
        for loss, p in sorted(grid):
            if all(np.linalg.norm((np.asarray(p)-q) * (1, 1, 75)) > 6 for q in best):
                best.append(np.array(p))
            if len(best) == 3:
                break
        out = [(score(p), p) for p in best]
        for p in best:
            trial = minimize(score, p, method="Nelder-Mead",
                bounds=[(-28, 28), (-28, 28), (.8, 1.2)],
                options=dict(initial_simplex=np.array([p, p+(2., 0, 0), p+(0, 2., 0), p+(0, 0, .025)]),
                             maxiter=240, xatol=.008, fatol=1e-6))
            out.append((trial.fun, trial.x))
        return min(out, key=lambda pair: pair[0])[1]


def image_grid(xyz, source, target, src_param, dst_param):
    """Hold the source IR patch fixed and recompute its target through the calibrated RGB depth plane."""
    su, z = project(xyz, source)
    src = su[:, None, :] + diag.PATCH
    corrected = inverse(src, src_param)
    k, cam = camera(source)
    xy = (corrected - k[:2, 2]) / np.diag(k)[:2]
    local = np.concatenate([xy, np.ones_like(xy[:, :, :1])], axis=-1) * z[:, None, None]
    world = local @ cam[:3, :3].T + cam[:3, 3]
    tu, tz = project(world.reshape(-1, 3), target)
    dst = forward(tu.reshape(len(xyz), -1, 2), dst_param)
    def inside(uv):
        return np.all((uv >= (0, 0)) & (uv < (319, 239)), axis=(1, 2))
    valid = inside(src) & inside(dst) & (tz.reshape(len(xyz), -1).min(axis=1) > 0)
    return src.astype(np.float32), dst.astype(np.float32), valid


def compare(source, target, src, orig, corr):
    def sample(im, grid):
        return cv2.remap(im, grid, None, cv2.INTER_LINEAR).astype(np.float32)
    anchor = sample(source, src)
    centered = anchor-anchor.mean(axis=1, keepdims=True)
    rms = np.sqrt((centered**2).mean(axis=(1, 2)))
    results = []
    for grid in (orig, corr):
        neighbor = sample(target, grid)
        relative = neighbor-neighbor.mean(axis=1, keepdims=True)
        other_rms = np.sqrt((relative**2).mean(axis=(1, 2)))
        ncc = (centered*relative).mean(axis=(1, 2))/np.maximum(rms*other_rms, 1e-8)
        mae = np.minimum(abs(anchor-neighbor), 30.).mean(axis=(1, 2))
        results.append((other_rms, ncc, mae))
    valid = (rms >= 3) & (results[0][0] >= 3) & (results[1][0] >= 3)
    return np.column_stack([valid, results[0][1], results[1][1], results[0][2], results[1][2]])


def stats(rows):
    valid = rows[:, 0].astype(bool)
    n = rows[valid, 1:3]
    mae = rows[:, 3:5].mean(axis=0)
    return dict(pairs=len(rows), jointly_textured=int(valid.sum()),
                original_ncc=float(n[:, 0].mean()) if len(n) else None,
                corrected_ncc=float(n[:, 1].mean()) if len(n) else None,
                delta_ncc=float((n[:, 1]-n[:, 0]).mean()) if len(n) else None,
                ncc_gain_fraction=float((n[:, 1] > n[:, 0]).mean()) if len(n) else None,
                capped_mae_8bit_original=float(mae[0]), capped_mae_8bit_corrected=float(mae[1]))


def run(scene):
    cv2.setNumThreads(2)
    geom = ROOT / "reports/dtg_cross_scene/geometry" / scene
    ready = json.loads((geom / "ready.json").read_bytes())
    data = Path(ready["faster_dataset"])
    assert digest(data/"alignment.json") == ready["alignment_sha256"]
    rows = json.loads((data / "alignment.json").read_bytes())["train"]
    assert digest(geom/"aligned_png_sha256.json") == ready["aligned_png_sha256"]
    hashes = json.loads((geom/"aligned_png_sha256.json").read_bytes())
    opened = set()
    @lru_cache(maxsize=16)
    def image(i, band):
        rel = f"{band}/{rows[i][band]}"
        assert digest(data / rel) == hashes[rel]
        opened.add(rel)
        return cv2.cvtColor(cv2.imread(str(data / rel)), cv2.COLOR_BGR2RGB)
    cloud_reg = json.loads((HERE.parent/"native"/scene/"cloud.json").read_bytes())
    assert digest(destination(scene)) == cloud_reg["cloud_sha256"]
    with np.load(destination(scene)) as cloud:
        xyz = cloud["xyz"]
        times = cloud["timestamp"].ravel()
        changing = cloud["sigma_time"].ravel() < .05
    rng = np.random.default_rng(24591)
    group = defaultdict(list)
    source = []
    for f in cloud_reg["frames"]:
        i = f["index"]
        side = diag.audit.camera(rows[i]["rgb"])
        vol, uv, bins = anchors(image(i, "rgb"), image(i, "thermal"), rng)
        group[side].append(dict(index=i, fold=i//BLOCK%2, dist=vol, uv=uv, bins=bins))
        indices = np.flatnonzero(np.isclose(times, rows[i]["timestamp"], atol=1e-7, rtol=0))
        indices = rng.choice(indices, min(300, len(indices)), replace=False)
        source.append((i, side, indices, project(xyz[indices], rows[i])[1]))
    geometry, edge_results = {}, {}
    for side, frames in group.items():
        folds = [[f for f in frames if f["fold"] == fnum] for fnum in (0, 1)]
        geometry[side] = {}
        edge_results[side] = {}
        for key, train in (("0", folds[0]), ("1", folds[1]), ("all", frames)):
            param = EdgeCost(train).fit()
            geometry[side][key] = param.tolist()
            if key == "all":
                continue
            held = EdgeCost(folds[1-int(key)])
            ref, adjusted = held.residual(IDENTITY), held.residual(param)
            blocks = {}
            for block in np.unique(held.frame//BLOCK):
                keep = held.frame//BLOCK == block
                blocks[str(block)] = [float(ref[keep].mean()), float(adjusted[keep].mean())]
            edge_results[side][key] = dict(heldout_fold=1-int(key), pixels=len(ref),
                 original_mean_capped_distance_px=float(ref.mean()), corrected_mean_capped_distance_px=float(adjusted.mean()),
                 per_block_original_corrected_px=blocks)
        print(scene, side, geometry[side], flush=True)
    near, far = np.quantile(np.concatenate([s[3] for s in source]), [1/3, 2/3])
    accum = defaultdict(list)
    for i, side, indices, depth in source:
        fold = i//BLOCK%2
        fit = str(1-fold)
        for j in (i-3, i+3):
            if not 0 <= j < len(rows) or i//BLOCK != j//BLOCK:
                continue
            other = diag.audit.camera(rows[j]["rgb"])
            assert side != other
            pts = xyz[indices]
            src, orig, v0 = image_grid(pts, rows[i], rows[j], IDENTITY, IDENTITY)
            _, corr, v1 = image_grid(pts, rows[i], rows[j], geometry[side][fit], geometry[other][fit])
            keep = v0 & v1
            z = compare(image(i, "thermal"), image(j, "thermal"), src[keep], orig[keep], corr[keep])
            groups = {"all": np.ones(keep.sum(), bool), "camera_"+side: np.ones(keep.sum(), bool),
                      "block_"+str(i//BLOCK): np.ones(keep.sum(), bool),
                      "near": depth[keep] <= near, "middle": (depth[keep] > near) & (depth[keep] <= far),
                      "far": depth[keep] > far, "change": changing[indices][keep], "quiet": ~changing[indices][keep]}
            for name, mask in groups.items():
                if mask.any():
                    accum[fold, name].append(z[mask])
    validations = {}
    for (fold, name), arrays in accum.items():
        validations.setdefault(str(fold), {})[name] = stats(np.concatenate(arrays))
    improve_edges = all(a["corrected_mean_capped_distance_px"] < a["original_mean_capped_distance_px"]
                        for item in edge_results.values() for a in item.values())
    improve_stereo = all(s["all"]["delta_ncc"] > 0 for s in validations.values())
    camera_consistent = all(s["camera_"+k]["delta_ncc"] > 0 for s in validations.values() for k in group)
    return dict(scene=scene, generator_sha256=digest(Path(__file__)), protocol_sha256=digest(HERE/"PROTOCOL_zh.md"),
                alignment_sha256=ready["alignment_sha256"], source_cloud_sha256=cloud_reg["cloud_sha256"],
                aligned_png_sha256=ready["aligned_png_sha256"], unique_train_pngs=len(opened), heldout_png_reads=0,
                model="Per camera RGB-to-IR [dx_pixels, dy_pixels, isotropic_scale]; center=(160,120), positive x right/down y.",
                crossmodal="Capped 6px unoriented-sign Chamfer from thin thermal contours to RGB contours within one 22.5deg orientation bin; source central ROI. Labels 0/1 under parameters and direct_edge refer to fitting fold. Stereo keys are scoring folds.",
                stereo_definition="Same fixed source thermal patches. Exclusive alternate training blocks, RGB-triangulation-independent ±3 opposite-camera views, common 7x7 inbounds. Mean NCC on identical jointly textured patches (RMS>=3/255). Capped per-channel MAE 30/255 for all common valid samples.",
                depth_tercile_camera_units=[float(near), float(far)], quiet_marker="Original RGB change score below 7/255; may contain real motion.",
                parameters=geometry, direct_edge=edge_results, stereo=validations,
                crossmodal_improved_in_both_cameras_both_folds=improve_edges,
                full_stereo_improved_in_both_folds=improve_stereo,
                stereo_improved_for_each_camera_in_both_folds=camera_consistent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("Bacon", "HotPressMachine"))
    args = parser.parse_args()
    save_json(HERE / (args.scene+"_calibration.json"), run(args.scene))
