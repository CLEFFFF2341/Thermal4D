"""Attribute the frozen RGB gap to pixels that change across consecutive same-camera GTs."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUITE = ROOT / "reports/dtg_cross_scene"
PERCENTILES = (10, 50, 90)


def read(path):
    return json.loads(path.read_bytes())


def gt_alignment(current, neighbor):
    """Estimate neighbor -> current homography from forward/backward checked tracks."""
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    other = cv2.cvtColor(neighbor, cv2.COLOR_BGR2GRAY)
    features = cv2.goodFeaturesToTrack(gray, 600, .008, 6, blockSize=5)
    kwargs = dict(winSize=(19, 19), maxLevel=3)
    forward, ok0, _ = cv2.calcOpticalFlowPyrLK(gray, other, features, None, **kwargs)
    back, ok1, _ = cv2.calcOpticalFlowPyrLK(other, gray, forward, None, **kwargs)
    valid = (ok0[:, 0] != 0) & (ok1[:, 0] != 0) & (np.linalg.norm(back-features, axis=2)[:, 0] < .8)
    src, dest = forward[valid], features[valid]
    mat, inliers = cv2.findHomography(src, dest, cv2.RANSAC, 1.5, maxIters=1500) if len(src) >= 12 else (None, None)
    if mat is None or int(inliers.sum()) < 12:
        raise ValueError(f"Insufficient same-camera GT support: {len(src)}")
    # Reject a degenerate fit or a single compact object explaining the entire transform.
    xy = dest[inliers.ravel().astype(bool)].reshape(-1, 2)
    hull_fraction = cv2.contourArea(cv2.convexHull(xy)) / gray.size
    if hull_fraction < .2 or not np.isfinite(mat).all():
        raise ValueError(f"Insufficient spatial support: {hull_fraction}")
    size = gray.shape[::-1]
    smooth = cv2.GaussianBlur(neighbor.astype(np.float32), (5, 5), 1)
    projected = cv2.warpPerspective(smooth, mat, size, flags=cv2.INTER_LINEAR)
    interior = np.ones_like(gray, dtype=np.uint8)
    interior[:3] = interior[-3:] = interior[:, :3] = interior[:, -3:] = 0
    coverage = cv2.warpPerspective(interior.astype(np.float32), mat, size, flags=cv2.INTER_LINEAR) > .999
    return projected, (coverage & (interior > 0)), [len(src), int(inliers.sum()), hull_fraction]


def decode(blob):
    a = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if a is None or a.shape != (240, 320, 3):
        raise ValueError("Unexpected native RGB dimensions")
    return a


def scene_result(name):
    folder = SUITE / name
    comp = read(folder / "comparison.json")
    geom = SUITE / "geometry" / name
    ready = read(geom / "ready.json")
    dataset = Path(ready["faster_dataset"])
    alignment = read(dataset / "alignment.json")
    hashes = read(geom / "aligned_png_sha256.json")
    report = {"comparison_sha256": hashlib.sha256((folder / "comparison.json").read_bytes()).hexdigest()}

    @lru_cache(maxsize=8)
    def rgb(filename):
        blob = (dataset / "rgb" / filename).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == hashes["rgb/" + filename]
        return decode(blob)

    paths = [ROOT / "artifacts/dtg_cross_scene" / name / family / "base/test_rgb.zip" for family in ("faster", "dtg")]
    for path in paths:
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == comp["prediction_sha256"][str(path.relative_to(ROOT))]
    labels = ("joint_warp_border", "lower_change_weak_edge", "lower_change_strong_edge",
              "upper_change_weak_edge", "upper_change_strong_edge")
    frames, observations = [], []
    cross, alternatives = [], {}
    with ZipFile(paths[0]) as fast, ZipFile(paths[1]) as dtg:
        for i, row in enumerate(alignment["test"]):
            target = rgb(row["rgb"])
            side = "left" if "_left_" in row["rgb"] else "right"
            smooth = cv2.GaussianBlur(target.astype(np.float32), (5, 5), 1)
            neighbors, coverages = [], []
            for j in (i-1, i+1):
                if 0 <= j < len(alignment["train"]):
                    other = alignment["train"][j]
                    assert f"_{side}_" in other["rgb"] and abs(other["timestamp"] - row["timestamp"]) < .005
                    pred, support, fit = gt_alignment(target, rgb(other["rgb"]))
                    neighbors.append(pred)
                    coverages.append(support)
                    observations.append(fit)
            valid = np.logical_and.reduce(coverages)
            change = np.mean([np.abs(smooth-pred).mean(axis=2) for pred in neighbors], axis=0)
            cutoff = np.quantile(change[valid], .8)
            high = change > cutoff
            gray = cv2.cvtColor(target.astype(np.float32), cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            grad = np.hypot(gx, gy)
            strong = grad > np.quantile(grad[valid], .8)
            entry = f"{i:05d}.png"
            gt = target.astype(np.int32)
            sf = np.square(decode(fast.read(entry)) - gt).sum(axis=2)
            sd = np.square(decode(dtg.read(entry)) - gt).sum(axis=2)
            df = sf - sd
            total_sse, ref_sse = sf.sum(), sd.sum()
            gap = 10 * np.log10(total_sse / ref_sse)
            factor = gap / df.sum() if df.sum() else 10 / (np.log(10) * ref_sse)
            group = np.where(valid, 1 + 2 * high + strong, 0).ravel()
            areas = np.bincount(group, minlength=len(labels)) / df.size
            db = np.bincount(group, weights=df.ravel(), minlength=len(labels)) * factor
            assert np.isclose(db.sum(), gap, atol=1e-11)
            frames.append((side, gap, areas, db, cutoff))
            high_upper = (valid & high)[:target.shape[0]//2]
            cross.append((high_upper.sum()/df.size, factor * df[:high_upper.shape[0]][high_upper].sum()))
            scores = {"target_to_neighbors": change}
            if len(neighbors) == 2:
                # The central RGB values do not enter this difference. The two
                # neighbor GTs are independently registered to the central view.
                scores["previous_to_next"] = np.abs(neighbors[0]-neighbors[1]).mean(axis=2)
            for mode, values in scores.items():
                for upper in (.1,.2,.3):
                    cut = np.quantile(values[valid], 1-upper)
                    region = valid & (values > cut)
                    alternatives.setdefault((mode,upper),[]).append(
                        (float(gap), float(region.mean()), float(df[region].sum()*factor)))
    for side in ("all", "left", "right"):
        subset = [r for r in frames if side == "all" or r[0] == side]
        _, gap, areas, parts, cutoffs = zip(*subset)
        area, contrib = np.mean(areas, axis=0), np.mean(parts, axis=0)
        report[side] = dict(frames=len(subset), gap_db=float(np.mean(gap)),
                            cutoff_rgb_mae_u8_p10_p50_p90=np.percentile(cutoffs, PERCENTILES).tolist(),
                            partitions={key:dict(area_fraction=float(a), contribution_db=float(d))
                                        for key, a, d in zip(labels, area, contrib)})
    obs = np.array(observations)
    report["homographies"] = dict(count=len(obs), minimum_inliers=int(obs[:, 1].min()),
                                  minimum_hull_fraction=float(obs[:, 2].min()),
                                  retained_fraction_p10_p50_p90=np.percentile(obs[:, 1]/obs[:, 0], PERCENTILES).tolist())
    area, contribution = np.mean(cross, axis=0)
    report["higher_change_in_upper_half"] = dict(area_fraction=area, contribution_db=contribution)
    report["sensitivity"] = []
    for (mode,upper),values in alternatives.items():
        target_gap,area,part = np.mean(values,axis=0)
        report["sensitivity"].append(dict(score=mode,upper_fraction_of_valid=upper,frames=len(values),
                                         total_gap_db=target_gap,area_fraction=area,contribution_db=part,
                                         net_fraction=part/target_gap))
    expected = comp["splits"]["test"]["all"]["differences"]["faster_minus_dtg_30k"]["psnr_db"]["difference"]
    assert abs(report["all"]["gap_db"] + expected) < 1e-10
    return report


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    results = {s: scene_result(s) for s in ("Bacon", "HotPressMachine")}
    results["definition"] = ("GT-only temporal-change score: mean absolute 8-bit RGB difference after sigma=1 "
        "smoothing and dominant-homography alignment to same-camera neighboring timestamps, one before and "
        "one after except at endpoints. Top quintile within joint valid support; report signed additive dB "
        "for DTG-minus-Faster, per-frame log-SSE secant times pixel SSE difference. A separate sensitivity "
        "uses previous versus next aligned GT colors on interior frames. Change includes motion, illumination "
        "changes, blur, occlusion and residual parallax; it is not an object motion mask.")
    (HERE / "temporal_change.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
