"""Out-of-block prediction of thermal stereo reliability from same-view RGB and thermal edges."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import check as diag
import cv2
import numpy as np

from calibrate import BLOCK, IDENTITY, image_grid
from seed_cloud import ROOT, camera, destination, digest, save_json
from velocity import project

HERE = Path(__file__).resolve().parent


def gradient(im):
    blur = cv2.GaussianBlur(im.astype(np.float32), (5, 5), .8)
    x = cv2.Sobel(blur, -1, 1, 0, scale=1/8)
    y = cv2.Sobel(blur, -1, 0, 1, scale=1/8)
    xx, yy, xy = (x**2).mean(-1), (y**2).mean(-1), (x*y).mean(-1)
    axis = .5*np.arctan2(2*xy, xx-yy)
    return np.sqrt(.5*(xx+yy+np.hypot(xx-yy, 2*xy))), axis


def confidence(rgb, ir):
    a, t = gradient(rgb)
    b, u = gradient(ir)
    dot = cv2.blur(a*b*np.cos(t-u)**2, (7, 7))
    norm = np.sqrt(np.maximum(0, cv2.blur(a**2,(7,7))*cv2.blur(b**2,(7,7))))
    return np.clip(dot/np.maximum(norm, 1e-7), 0, 1)


def summary(rows):
    if len(rows) == 0:
        return dict(pairs=0, ncc=None, margin=None, positive_margin_fraction=None)
    return dict(pairs=len(rows), ncc=float(rows[:, -2].mean()), margin=float(rows[:, -1].mean()),
                positive_margin_fraction=float((rows[:, -1] > 0).mean()))


def thresholds(rows):
    result = {}
    for side in (0, 1):
        for rid, code in (("dark_thermal_structure", 2), ("thermal_structure", 1)):
            available = (rows[:, 1] == side) & (rows[:, 2] >= code)
            subset = rows[available]
            result[side, rid] = np.quantile(subset[:, 3:5], [1/3, 2/3], axis=0)
    return result


def measure(test, cuts, rid, code):
    rows = test[test[:, 2] >= code]
    side = rows[:, 1].astype(int)
    q_edges = np.stack([cuts[s, rid][:, 0] for s in (0, 1)])
    rms_edges = np.stack([cuts[s, rid][:, 1] for s in (0, 1)])
    band = (rows[:, 3, None] >= q_edges[side]).sum(axis=1)
    bright = (rows[:, 4, None] >= rms_edges[side]).sum(axis=1)
    results = {}
    strips = {"all": np.ones(len(rows), bool), "left": side == 0, "right": side == 1}
    strips.update({f"block_{i}": rows[:, 0]//BLOCK == i for i in np.unique(rows[:, 0]//BLOCK).astype(int)})
    for name, keep in strips.items():
        group = {k: summary(rows[keep & (band == j)]) for j, k in enumerate(("low", "middle", "high"))}
        comparisons = []
        for n in range(3):
            a, b = (summary(rows[keep & (bright == n) & (band == j)]) for j in (0, 2))
            if a["pairs"] and b["pairs"]:
                comparisons.append(dict(rms_tercile=n, low_pairs=a["pairs"], high_pairs=b["pairs"],
                                        delta_ncc=b["ncc"]-a["ncc"], delta_margin=b["margin"]-a["margin"]))
        group["contrast_matched"] = comparisons
        for key in ("delta_ncc", "delta_margin"):
            group["contrast_balanced_"+key] = float(np.mean([a[key] for a in comparisons])) if comparisons else None
        results[name] = group
    return results


def run(scene):
    cv2.setNumThreads(2)
    geom = ROOT / "reports/dtg_cross_scene/geometry" / scene
    ready = json.loads((geom/"ready.json").read_bytes())
    data = Path(ready["faster_dataset"])
    assert digest(data/"alignment.json") == ready["alignment_sha256"]
    rows = json.loads((data/"alignment.json").read_bytes())["train"]
    hp = geom/"aligned_png_sha256.json"
    assert digest(hp) == ready["aligned_png_sha256"]
    hashes = json.loads(hp.read_bytes())
    opened = set()
    @lru_cache(maxsize=18)
    def image(i, kind):
        key = f"{kind}/{rows[i][kind]}"
        assert hashes[key] == digest(data/key)
        opened.add(key)
        return cv2.cvtColor(cv2.imread(str(data/key)), cv2.COLOR_BGR2RGB)
    cloud_doc = json.loads((HERE.parent/"native"/scene/"cloud.json").read_bytes())
    assert digest(destination(scene)) == cloud_doc["cloud_sha256"]
    with np.load(destination(scene)) as d:
        xyz, times = d["xyz"], d["timestamp"].ravel()
    mask_for = diag.audit.reference_functions(diag.audit.METRIC_SOURCE.read_bytes())["region_masks"]
    points, observed = [], []
    for frame in cloud_doc["frames"]:
        i = frame["index"]
        side = int(diag.audit.camera(rows[i]["rgb"]) == "right")
        pos = xyz[np.isclose(times, rows[i]["timestamp"], atol=1e-7, rtol=0)]
        assert len(pos) == frame["seeds"]
        uv, _ = project(pos, rows[i])
        x, y = np.round(uv).astype(int).T
        rgb, ir = image(i,"rgb"), image(i,"thermal")
        mask = mask_for(rgb.astype(np.float32)/255, ir.astype(np.float32)/255)
        region = mask["thermal_structure"][y,x].astype(int) + mask["dark_thermal_structure"][y,x]
        keep = (region > 0) & (x >= 4) & (x < 316) & (y >= 4) & (y < 236)
        pos, uv, region = pos[keep], uv[keep], region[keep]
        q = confidence(rgb,ir)[y[keep],x[keep]]
        src = (uv[:,None,:] + diag.PATCH).astype(np.float32)
        anchor, rms = diag.sample_patches(ir, src)
        base = np.column_stack((np.full(len(q),i),np.full(len(q),side),region,q,rms))
        points.append(base[rms>=3])
        for j in (i-3, i+3):
            if not 0<=j<len(rows) or i//BLOCK != j//BLOCK:
                continue
            assert int(diag.audit.camera(rows[j]["rgb"]) == "right") != side
            _, expected, valid = image_grid(pos,rows[i],rows[j],IDENTITY,IDENTITY)
            center,_ = project(pos,rows[j])
            near,_ = project(pos*.9 + camera(rows[i])[1][:3,3]*.1,rows[j])
            delta = near-center
            delta /= np.maximum(1e-7, np.linalg.norm(delta,axis=1,keepdims=True))
            scores = []
            valid &= rms>=3
            for dpx in (0, -6, 6):
                grid = (expected + delta[:,None,:]*dpx).astype(np.float32)
                valid &= np.all((grid>=0) & (grid<(319,239)),axis=(1,2))
                b, r = diag.sample_patches(image(j,"thermal"), grid)
                valid &= r>=3
                scores.append((anchor*b).mean(axis=(1,2))/np.maximum(r*rms,1e-8))
            margin = scores[0]-np.maximum(scores[1],scores[2])
            observed.append(np.column_stack((base,scores[0],margin))[valid])
    point, obs = np.concatenate(points), np.concatenate(observed)
    scores, meta, passed = {}, {}, True
    for held in (0,1):
        cuts = thresholds(point[(point[:,0]//BLOCK)%2 != held])
        meta[str(held)] = {f"{side}_{k}": v.tolist() for (side,k),v in cuts.items()}
        scores[str(held)] = {}
        for rid,code in (("dark_thermal_structure",2),("thermal_structure",1)):
            group = measure(obs[(obs[:,0]//BLOCK)%2 == held],cuts,rid,code)
            scores[str(held)][rid] = group
            if code == 2:
                a = group["all"]
                passed &= min(a["low"]["pairs"],a["high"]["pairs"]) >= 100
                passed &= all(a["high"][k] > a["low"][k] for k in ("ncc","margin"))
                passed &= all(group[s]["contrast_balanced_delta_ncc"] > 0 for s in ("left","right"))
    return dict(scene=scene, calibration_passed=bool(passed), protocol_sha256=digest(HERE/"LOCAL_PROTOCOL_zh.md"),
                entry_sha256=digest(Path(__file__)), patch_source_sha256=digest(Path(diag.__file__)),
                projection_source_sha256=digest(HERE/"calibrate.py"), mask_source_sha256=digest(diag.audit.METRIC_SOURCE),
                alignment_sha256=ready["alignment_sha256"], cloud_sha256=cloud_doc["cloud_sha256"],
                aligned_png_sha256=ready["aligned_png_sha256"], opened_train_pngs=len(opened), test_images=0,
                eligible_source_points=len(point), eligible_point_neighbor_pairs=len(obs),
                thresholds_other_fold=meta, scoring_fold=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("Bacon","HotPressMachine"))
    args = parser.parse_args()
    save_json(HERE / (args.scene+"_local.json"), run(args.scene))
