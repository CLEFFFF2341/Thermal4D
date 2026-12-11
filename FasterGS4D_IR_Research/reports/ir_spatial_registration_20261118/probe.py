"""Training-only cross-spectral image alignment. See the frozen protocol."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[1] / "data/validation/alignment.json"
CAMERAS = ("left", "right")
ARMS = ("zero", "correct_constant", "wrong_constant", "correct_varying", "wrong_varying")
REGIONS = ("full", "dark")
BLOCKS = tuple(range(0, 23, 3))
SHA = lambda data: hashlib.sha256(data).hexdigest()
Y, X = slice(10, 50), slice(16, 64)
RX, RY = 12, 6
TAU = 2 / 255


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def indexed_rows(data):
    manifest = json.loads(data)
    if (manifest["width"], manifest["height"], len(manifest["train"])) != (320, 240, 644):
        raise ValueError("Expected internal 320×240 optimization manifest")
    rows = {}
    for i, row in enumerate(manifest["train"]):
        paths = {}
        identities = []
        for mode in ("rgb", "thermal"):
            path = Path(row[mode])
            name = re.fullmatch(r"Hair_dryer_dark_(left|right)_" + mode + r"_(\d{4})\.png", path.name)
            if name is None:
                raise ValueError(path)
            identities.append((name[1], int(name[2])))
            paths[mode] = path
        k, second = identities
        if k != second or not 0 <= k[1] < 736 or k in rows:
            raise ValueError(identities)
        if abs(row["timestamp"] * 736 - k[1]) > 1e-4:
            raise ValueError(("timestamp", k))
        rows[k] = (i, paths)
    for cam, t in rows:
        twin = (t + 368) % 736
        if (cam, twin) not in rows or block(t) != block(twin):
            raise ValueError(("split not closed", cam, t))
    return rows


def block(t):
    return (t % 368) // 16


def filter_rgb(rgb):
    coarse = cv2.resize(rgb, (80, 60), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(coarse, (5, 5), .8, borderType=cv2.BORDER_REFLECT_101)


def load(path, digests):
    raw = path.read_bytes()
    digests[path.as_posix()] = SHA(raw)
    array = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if array is None or array.shape != (240, 320, 3) or array.dtype != np.uint8:
        raise ValueError(f"Expected a three-channel 320×240 8-bit image: {path}")
    return filter_rgb(cv2.cvtColor(array, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)


def grad(image):
    return tuple(cv2.Sobel(image, cv2.CV_32F, dx, dy, ksize=3, scale=.125,
                           borderType=cv2.BORDER_REFLECT_101) for dx, dy in ((1, 0), (0, 1)))


def visible(rgb):
    luma = rgb @ np.array([.2126, .7152, .0722], np.float32)
    gx, gy = grad(luma)
    gx, gy = gx[Y, X], gy[Y, X]
    mag2 = gx * gx + gy * gy
    weight = 1 / np.maximum(mag2, np.finfo(np.float32).tiny)
    axes = np.stack(((gx * gx - gy * gy) * weight, 2 * gx * gy * weight), axis=-1)
    edge = mag2 >= TAU**2
    return axes, {"full": edge, "dark": edge & (luma[Y, X] < .2)}


def thermal(rgb):
    gx, gy = grad(rgb)
    xx = (gx * gx).sum(axis=-1)
    yy = (gy * gy).sum(axis=-1)
    scale = 1 / (xx + yy + 3 * TAU**2)
    return np.stack(((xx - yy) * scale, (2 * gx * gy).sum(axis=-1) * scale), axis=-1)


def score_surface(axes, mask, h):
    """CCORR exactly sums the two masked dot-product components at each offset."""
    count = int(mask.sum())
    if count < 16:
        return None
    field = h[Y.start-RY:Y.stop+RY, X.start-RX:X.stop+RX]
    score = cv2.matchTemplate(field, axes * mask[..., None], cv2.TM_CCORR)
    return score.astype(np.float64) / count


def best(surface):
    iy, ix = np.nonzero(surface >= surface.max() - 1e-7)
    _, dy, dx = min((int((x-RX)**2 + (y-RY)**2), int(y-RY), int(x-RX)) for y, x in zip(iy, ix))
    return [dx * 4, dy * 4]


def value(surface, displacement):
    dx, dy = displacement
    return float(surface[RY + dy//4, RX + dx//4])


def displacement_maps(fit_t, surfaces, hold_t):
    constant = {name: best(surfaces[:, i].mean(axis=0)) for i, name in enumerate(("correct", "wrong"))}
    predictions = {}
    for t in hold_t:
        w = np.exp(-.5 * ((fit_t - t) / 16.)**2)
        maps = {"zero": [0, 0]}
        for i, name in enumerate(("correct", "wrong")):
            maps[name + "_constant"] = constant[name]
            maps[name + "_varying"] = best(np.average(surfaces[:, i], axis=0, weights=w))
        predictions[t] = maps
    return predictions


def summarize(frames):
    stats = {}
    rng = np.random.default_rng(20261118)
    draws = rng.integers(len(BLOCKS), size=(20000, len(BLOCKS)))
    terms = [(a, None) for a in ARMS]
    for family in ("constant", "varying"):
        correct, wrong = "correct_" + family, "wrong_" + family
        terms.extend([(correct, "zero"), (correct, wrong), (wrong, "zero")])
    terms.append(("correct_varying", "correct_constant"))
    for region in REGIONS:
        means = np.full((len(ARMS), 2, len(BLOCKS)), np.nan, np.float64)
        blocks = {}
        for camera_i, camera in enumerate(CAMERAS):
            for block_i, b in enumerate(BLOCKS):
                group = [r for r in frames if r["cam"] == camera and r["block"] == b]
                selected = [r for r in group if r["scores"][region] is not None]
                cell = {"held": len(group), "eligible": len(selected),
                        "edge_pixels": sum(r["counts"][region] for r in group)}
                if selected:
                    mean = [np.mean([r["scores"][region][a] for r in selected]) for a in ARMS]
                    means[:, camera_i, block_i] = mean
                    cell["scores"] = dict(zip(ARMS, mean))
                blocks[f"{camera}_{b}"] = cell
        output = {"blocks": blocks, "comparisons": {}, "criterion": {}}
        for a, other in terms:
            name = a if other is None else f"{a}_minus_{other}"
            scores = means[ARMS.index(a)].copy()
            if other:
                scores -= means[ARMS.index(other)]
            by_group = {"left": scores[0], "right": scores[1],
                        "overall": scores.mean(axis=0), "left_minus_right": scores[0]-scores[1]}
            result = {}
            for key, x in by_group.items():
                if np.isfinite(x).all():
                    lo, hi = np.percentile(x[draws].mean(axis=1), [2.5, 97.5])
                    result[key] = dict(mean=float(x.mean()), lo=float(lo), hi=float(hi))
                else:
                    result[key] = None
            output["comparisons"][name] = result
        for family in ("constant", "varying"):
            comparisons = [output["comparisons"][f"correct_{family}_minus_{other}"]
                           for other in ("zero", "wrong_" + family)]
            output["criterion"][family] = (None if not np.isfinite(means).all() else
                all(c["overall"]["lo"] > 0 and c["left"]["mean"] > 0 and c["right"]["mean"] > 0
                    for c in comparisons))
        stats[region] = output
    return stats


def self_test():
    rng = np.random.default_rng(3041)
    texture = rng.random((60, 80, 1), dtype=np.float32)
    raw = np.tile(np.repeat(np.repeat(texture, 4, 0), 4, 1), (1, 1, 3))
    source = filter_rgb(raw)
    axes, masks = visible(source)
    assert np.all(masks["dark"] <= masks["full"])
    displacement = [20, -12]
    shifted = np.roll(raw, (displacement[1], displacement[0]), axis=(0, 1))
    h = thermal(filter_rgb(1 - shifted))
    s = score_surface(axes, masks["full"], h)
    assert best(s) == displacement
    err = 0.
    for dx, dy in ((-48, -24), (48, 24), (0, 0), tuple(displacement)):
        sub = h[Y.start + dy//4:Y.stop + dy//4, X.start + dx//4:X.stop + dx//4]
        direct = np.sum((sub * axes).sum(axis=-1)[masks["full"]], dtype=np.float64) / masks["full"].sum()
        err = max(err, abs(direct-value(s, [dx, dy])))
    assert err < 2e-6
    flat = score_surface(axes, masks["full"], thermal(np.zeros_like(source)))
    assert best(flat) == [0, 0] and np.all(flat == 0)
    assert score_surface(axes, np.zeros_like(masks["full"]), h) is None
    stack = np.stack([np.stack((s, flat)), np.stack((flat, s))])
    varying = displacement_maps(np.array([32, 300]), stack, [30, 298])
    assert varying[30]["correct_varying"] == displacement and varying[298]["wrong_varying"] == displacement
    return {"passed": True, "max_direct_dot_error": float(err), "known_shift_recovered": best(s),
            "flat_thermal_tie": best(flat), "opencv_threads": cv2.getNumThreads(), "opencl": cv2.ocl.useOpenCL()}


def run():
    start = time.perf_counter()
    selfcheck = self_test()
    manifest_data = MANIFEST.read_bytes()
    rows = indexed_rows(manifest_data)
    digests, plots, frozen_maps, fit_summary, frames = {}, {}, {}, {}, []
    for cam in CAMERAS:
        fit = sorted(t for c, t in rows if c == cam and block(t) not in BLOCKS)
        hold = sorted(t for c, t in rows if c == cam and block(t) in BLOCKS)
        # Both correct and wrong thermal inputs are indexed exclusively by fit time.
        hs = {t: thermal(load(rows[cam, t][1]["thermal"], digests)) for t in fit}
        included, surfaces, edges = [], [], {}
        for t in fit:
            axes, masks = visible(load(rows[cam, t][1]["rgb"], digests))
            mask = masks["full"]
            edges[str(t)] = int(mask.sum())
            if edges[str(t)] >= 16:
                included.append(t)
                surfaces.append([score_surface(axes, mask, hs[s]) for s in (t, (t+368)%736)])
        del hs
        fit_t, matrix = np.array(included), np.array(surfaces)
        frozen_maps[cam] = displacement_maps(fit_t, matrix, hold)
        plots[cam + "_times"] = fit_t
        plots[cam + "_surfaces_correct_wrong"] = matrix
        fit_summary[cam] = {"requested": len(fit), "included": len(included),
                            "holdout": len(hold), "fit_edge_counts_by_time": edges}
    fit_elapsed = time.perf_counter() - start
    for cam in CAMERAS:
        counts = {arm: Counter() for arm in ARMS}
        for t, maps in frozen_maps[cam].items():
            i, paths = rows[cam, t]
            axes, masks = visible(load(paths["rgb"], digests))
            h = thermal(load(paths["thermal"], digests))
            scores = {}
            for region, mask in masks.items():
                s = score_surface(axes, mask, h)
                scores[region] = None if s is None else {a: value(s, maps[a]) for a in ARMS}
            for arm, (dx, dy) in maps.items():
                counts[arm]["x"] += int(abs(dx) == 48)
                counts[arm]["y"] += int(abs(dy) == 24)
                counts[arm]["any"] += int(abs(dx) == 48 or abs(dy) == 24)
            frames.append(dict(manifest_train_index=i, cam=cam, t=t, block=block(t), maps=maps,
                               counts={k: int(v.sum()) for k,v in masks.items()}, scores=scores))
        fit_summary[cam]["grid_boundary_frames"] = {k: dict(v) for k,v in counts.items()}
    assert len(digests) == 2 * len(rows)
    np.savez_compressed(HERE / "fit_surfaces.npz", **plots)
    save("optimization_inputs.json", digests)
    save("per_view.json", frames)
    summary = summarize(frames)
    report = dict(status="complete", self_test=selfcheck, manifest=MANIFEST.as_posix(), manifest_sha256=SHA(manifest_data),
                  input_count=len(digests), opencv=cv2.__version__, numpy=np.__version__, python=sys.version,
                  fit=fit_summary, results=summary, seconds_to_freeze_maps=fit_elapsed,
                  seconds_to_finish_statistics=time.perf_counter()-start,
                  source_and_product_sha256={n: SHA((HERE/n).read_bytes()) for n in
                    ("protocol.md", "probe.py", "fit_surfaces.npz", "optimization_inputs.json", "per_view.json")})
    save("result.json", report)
    print(json.dumps({r: {k: v["overall"] for k, v in summary[r]["comparisons"].items()}
                      for r in REGIONS}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        run()
