"""Build native temporal sampling covariates and training edge masks without model predictions."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import sys

import cv2
import numpy as np
from plyfile import PlyData

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from deployment.render_temporal_fusion import digest, read
from reports.dynamic_foreground_20261208.thermal_time.check import change_summary, project
from reports.pourhotwater_training_controls.verification import audit

NAMES = ["left_camera", "dark_rgb_fraction", "rgb_mean", "rgb_p90", "rgb_dark_mean", "rgb_dark_p90",
         "ir_mean", "ir_p90", "ir_dark_mean", "ir_dark_p90"]


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode())


def prepare(scene):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    folder = HERE / "features"
    folder.mkdir(exist_ok=True)
    geometry = ROOT / "reports/dtg_cross_scene/geometry" / scene
    ready = read(geometry / "ready.json")
    data = Path(ready["faster_dataset"])
    hashes = read(geometry / "aligned_png_sha256.json")
    assert digest(data / "alignment.json") == ready["alignment_sha256"]
    assert digest(data / "points3d.ply") == ready["points_sha256"]
    rows = read(data / "alignment.json")["train"]
    p = PlyData.read(data / "points3d.ply")["vertex"]
    vertices = np.stack([p[k] for k in "xyz"], axis=1)
    projected = [project(vertices, r) for r in rows]
    cameras = [(r["rgb"].lower().rsplit("_", 2)[0].rsplit("_", 1)[-1]) for r in rows]
    assert set(cameras) == {"left", "right"}
    neighbors = {}
    for cam in set(cameras):
        order = sorted((i for i, name in enumerate(cameras) if name == cam), key=lambda i: rows[i]["timestamp"])
        for k, i in enumerate(order):
            neighbors[i] = order[max(0, k-1):k] + order[k+1:k+2]

    @lru_cache(16)
    def image(i, band):
        key = band + "/" + rows[i][band]
        assert digest(data / key) == hashes[key]
        return cv2.cvtColor(cv2.imread(str(data / key)), cv2.COLOR_BGR2RGB)

    interior = np.zeros((240,320), dtype="u1")
    interior[3:-3,3:-3] = 1
    features, edges, counts = [], [], []
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    for i, row in enumerate(rows):
        rgb, ir = image(i, "rgb"), image(i, "thermal")
        masks = region(rgb.astype("f4")/255, ir.astype("f4")/255)
        edge = masks["dark_thermal_structure"]
        edges.append(np.packbits(edge.reshape(-1)))
        counts.append(3 * int((edge[:,1:] & edge[:,:-1]).sum() + (edge[1:] & edge[:-1]).sum()))
        a, sa = projected[i]
        samples = []
        for j in neighbors[i]:
            b, sb = projected[j]
            visible = sa & sb
            mat, inliers = cv2.findHomography(b[visible], a[visible], cv2.RANSAC, 2.)
            assert mat is not None and inliers.sum() >= 12
            valid = (cv2.warpPerspective(interior.astype("f4"), mat, (320,240)) > .999) & (interior != 0)
            values = []
            for band, current in (("rgb", rgb), ("thermal", ir)):
                previous = cv2.GaussianBlur(image(j, band).astype("f4"), (5,5), 1)
                residual = cv2.warpPerspective(previous, mat, (320,240)) - cv2.GaussianBlur(current.astype("f4"), (5,5), 1)
                values.extend(change_summary(abs(residual).mean(axis=2), valid, masks["dark"]))
            samples.append(values)
        features.append([float(cameras[i] == "left"), masks["dark"].mean(), *np.mean(samples, axis=0)])
    dest = folder / (scene + ".npz")
    np.savez_compressed(dest, features=np.asarray(features, dtype="f8"), packed_edges=np.asarray(edges),
                        edge_counts=np.asarray(counts, dtype="i8"), names=np.array([r["rgb"] for r in rows]))
    record = dict(scene=scene, alignment_sha256=ready["alignment_sha256"], points_sha256=ready["points_sha256"],
                  images_manifest_sha256=digest(geometry/"aligned_png_sha256.json"), training_views=len(rows),
                  test_rgb_or_ir_images_read=0, pretrained_predictions_read=0, features=NAMES,
                  positive_mask_views=int(np.count_nonzero(counts)), array_sha256=digest(dest),
                  metric_source_sha256=digest(audit.METRIC_SOURCE), preparation_sha256=digest(__file__),
                  geometry_feature_functions_sha256=digest(HERE/"check.py"), protocol_sha256=digest(HERE/"SAMPLING_PROTOCOL.md"))
    write_json(folder / (scene + ".json"), record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    prepare(cli.parse_args().scene)
