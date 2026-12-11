"""Generate train-only calibrated surface candidates for residual-driven slot relocation."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from reports.dynamic_foreground_20261208.native import seed_cloud as stereo
from reports.dynamic_foreground_20261208.virtual.prepare import SUITE, read, save, sha
from reports.pourhotwater_training_controls.verification import audit


def archive_path(scene):
    return ROOT / "artifacts/dynamic_foreground_20261208/relocation" / scene / "surfaces.npz"


def prepare(scene):
    started = time.perf_counter()
    destination = archive_path(scene)
    receipt = HERE / scene / "proposals.json"
    if receipt.exists():
        assert sha(destination) == read(receipt)["sha256"] and read(receipt)["script_sha256"] == sha(Path(__file__))
        return
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    geometry = SUITE / "geometry" / scene
    ready = read(geometry / "ready.json")
    data = Path(ready["faster_dataset"])
    hashes = read(geometry / "aligned_png_sha256.json")
    assert sha(data / "points3d.ply") == ready["points_sha256"]
    assert sha(data / "alignment.json") == ready["alignment_sha256"]
    views = read(data / "alignment.json")["train"]
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    points = PlyData.read(data / "points3d.ply")["vertex"]
    world = np.column_stack([points[k] for k in "xyz"])
    rng = np.random.default_rng(521)

    @lru_cache(14)
    def image(i, band="rgb"):
        key = band + "/" + views[i][band]
        assert sha(data / key) == hashes[key]
        return cv2.imread(str(data / key), cv2.IMREAD_COLOR)

    results = {}
    anchors = np.unique([*range(0, len(views), 3), len(views) - 1])
    for a, i in enumerate(anchors):
        row = views[i]
        source = image(i)
        k, camera = stereo.camera(row)
        depth = ((world - camera[:3, 3]) @ camera[:3, :3])[:, 2]
        near, far = np.quantile(depth[depth > .2], [.02, .98]) * [.55, 1.6]
        neighbors = [j for j in (i-1, i+1) if 0 <= j < len(views)]
        assert all(("_left_" in views[j]["rgb"].lower()) != ("_left_" in row["rgb"].lower()) for j in neighbors)
        depths = [stereo.stereo(row, views[j], source, image(j), near, far) for j in neighbors]
        z = depths[0]
        if len(depths) == 2:
            good = np.abs(z-depths[1]) < .14 * np.minimum(z, depths[1])
            z = np.where(good, .5*(z+depths[1]), np.nan)
        valid = np.isfinite(z)
        depth = np.where(valid, z, near)
        rays = np.stack(((stereo.X-160)/k[0, 0], (stereo.Y-120)/k[1, 1], np.ones_like(depth)), axis=-1)
        xyz = (rays * depth[..., None]) @ camera[:3, :3].T + camera[:3, 3]
        others = [(views[j], image(j)) for j in (i-10, i+10) if 0 <= j < len(views)]
        change = stereo.change_score(xyz, source, others)
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype("f4")
        edge = cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
        score = np.minimum(change, 35) + .10*np.minimum(edge, 80) + rng.uniform(0, 9, depth.shape)
        score[~valid] = -1
        blocks = score.reshape(60, 4, 80, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
        chosen = blocks.argmax(axis=1)
        tiles = np.flatnonzero(blocks.max(axis=1) >= 0)
        y = tiles//80*4 + chosen[tiles]//4
        x = tiles%80*4 + chosen[tiles]%4
        thermal = image(i, "thermal")[..., ::-1].copy()
        rgb = source[..., ::-1].copy()
        dark = region(rgb.astype("f4")/255, thermal.astype("f4")/255)["dark_thermal_structure"]
        n = len(x)
        values = dict(anchor=np.full(n, i, np.int32), batch=np.full(n, a%4, np.uint8),
                      xy=np.stack((x, y), axis=1).astype("i2"), xyz=xyz[y, x].astype("f4"),
                      rgb=rgb[y, x], thermal=thermal[y, x], dark=dark[y, x].astype(bool),
                      t=np.full(n, row["timestamp"], np.float32),
                      sigma_t=np.where(change[y, x] >= 7, .026, .085).astype("f4"),
                      sigma_xyz=(depth[y, x]*2/k[0, 0]).astype("f4"))
        for key, values_for_frame in values.items():
            results.setdefault(key, []).append(values_for_frame)
    joined = {key: np.concatenate(val) for key, val in results.items()}
    assert np.isfinite(joined["xyz"]).all() and np.all(joined["sigma_xyz"] > 0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".pending.npz")
    np.savez_compressed(pending, **joined)
    pending.replace(destination)
    save(receipt, dict(scene=scene, candidates=len(joined["xy"]), training_anchors=len(anchors),
         dark_edge_candidates=int(joined["dark"].sum()), splits=np.bincount(joined["batch"]).tolist(),
         test_images_read=0, seconds=time.perf_counter()-started, sha256=sha(destination),
         script_sha256=sha(Path(__file__)), stereo_source_sha256=sha(Path(stereo.__file__)),
         cameras_sha256=ready["alignment_sha256"], points_sha256=ready["points_sha256"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    prepare(cli.parse_args().scene)
