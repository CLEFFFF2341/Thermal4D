"""Recompute the camera radii, point scales and xyz schedules from the two native runs on CPU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
import torch
import yaml

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2]
RUN = "generalization_20261124"
STEPS = (0, 1, 10000, 20000, 30000)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def radius(centers):
    return float(1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())


def schedule(radius_value, initial, final, steps):
    # Both native schedules log-interpolate and clamp; both use default delay_steps=0.
    return {str(i): radius_value * initial * (final / initial) ** min(i / steps, 1) for i in STEPS}


def scene(name):
    data = RESEARCH / "data" / RUN / name
    report = RESEARCH / "reports" / RUN / name
    model = RESEARCH / "output" / RUN / name / "dtg"
    dtg_record = read(report / "dtg/train.json")
    protocol = report / "dtg/protocol.json"
    assert digest(protocol) == dtg_record["protocol_sha256"]
    protocol = read(protocol)
    raw = Path(protocol["source"]) / "rgb"
    fg = read(report / "faster/train.json")
    assert digest(data / "alignment.json") == fg["manifest_sha256"]
    assert digest(report / "faster/ir.yaml") == fg["config_sha256"]
    cfg = yaml.safe_load((report / "faster/ir.yaml").read_bytes())
    assert cfg["DATASET"]["NORMALIZE_CUBE"] is None and not cfg["DATASET"]["NORMALIZE_RECENTER"]
    rows = read(data / "alignment.json")["train"]
    matrices = np.asarray([row["c2w"] for row in rows])
    for row, matrix in zip(rows, matrices, strict=True):
        camera = read(raw / "camera" / (Path(row["rgb"]).stem + ".json"))
        np.testing.assert_array_equal(matrix[:3, :3], np.asarray(camera["orientation"]).T)
        np.testing.assert_array_equal(matrix[:3, 3], camera["position"])

    positions = matrices[:, :3, 3].astype(np.float32)
    rotation = matrices[:, :3, :3].astype(np.float32)
    # hyper_loader.py stores R = orientation.T and T = -position @ R (float32).
    translation = -(positions[:, None, :] @ rotation).squeeze(1)
    # getNerfppNorm directly concatenates [R|T]. Actual DTG projection uses [R.T|T].
    dtg_centers = -np.linalg.solve(rotation.astype(float), translation.astype(float)[..., None]).squeeze(-1)
    dtg_radius = radius(dtg_centers)
    faster_radius = radius(positions)
    # Cross-check DTG's scalar and scheduled endpoint against the final saved native optimizer.
    checkpoint = model / "chkpnt30000.pth"
    assert digest(checkpoint) == dtg_record["model_sha256"][str(checkpoint)]
    state, iteration = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    assert iteration == 30000 and math.isclose(float(state[-1]), dtg_radius, rel_tol=1e-7)
    faster_log = (report / "faster/process/train/stdout.log").read_text(encoding="utf8", errors="replace")
    assert f"training cameras extent: {faster_radius:.2f}" in faster_log
    dtg_opt = protocol["effective_config"]["OptimizationParams"]
    faster_opt = cfg["TRAINING"]["OPTIMIZER"]
    dtg_lr = schedule(dtg_radius, dtg_opt["position_lr_init"], dtg_opt["position_lr_final"], dtg_opt["position_lr_max_steps"])
    faster_lr = schedule(faster_radius, faster_opt["LEARNING_RATE_MEANS_INIT"], faster_opt["LEARNING_RATE_MEANS_FINAL"],
                         faster_opt["LEARNING_RATE_MEANS_MAX_STEPS"])
    saved_xyz, = [g["lr"] for g in state[-2]["param_groups"] if g["name"] == "xyz"]
    assert math.isclose(float(saved_xyz), dtg_lr["30000"], rel_tol=1e-7)

    ply = data / "points3d.ply"
    signature = digest(ply)
    assert signature == digest(raw / "points3D.ply") == digest(model / "input.ply") == fg["initial_points_sha256"]
    vertex = PlyData.read(ply)["vertex"].data
    xyz = np.column_stack([vertex[k] for k in "xyz"])
    assert f"number of Gaussians at initialization: {len(xyz):,}" in faster_log
    # Analytic CPU distances from the shared PLY, without running either CUDA KNN kernel.
    distances = cKDTree(xyz).query(xyz, k=4, workers=1)[0][:, 1:]
    sigma = np.sqrt(np.maximum((distances ** 2).mean(axis=1), 1e-7))
    info = read(raw / "scene.json")
    bbox = np.asarray(info["bbox"])
    return dict(
        train_cameras=len(positions), camera_position_span_xyz=np.ptp(positions, axis=0).tolist(),
        source_scene_bbox_diagonal=float(np.linalg.norm(bbox[1] - bbox[0])), source_scene_scale=info["scale"],
        initial_ply_sha256=signature, initial_points=len(xyz), initial_xyz_min=xyz.min(0).tolist(),
        initial_xyz_max=xyz.max(0).tolist(), initial_xyz_p01_p99=np.quantile(xyz, [.01, .99], axis=0).tolist(),
        initial_sigma_faster_cpu_p10_p50_p90_p99_max=np.quantile(sigma, [.1, .5, .9, .99, 1]).tolist(),
        initial_sigma_dtg_ceiling=math.e, initial_points_above_dtg_sigma_ceiling=int(np.count_nonzero(sigma > math.e)),
        faster_geometric_radius=faster_radius, faster_log_radius=float(re.search(r"training cameras extent: ([\d.]+)", faster_log)[1]),
        dtg_radius_recomputed=dtg_radius, dtg_radius_in_saved_checkpoint=float(state[-1]),
        faster_xyz_decay_steps=faster_opt["LEARNING_RATE_MEANS_MAX_STEPS"], dtg_xyz_decay_steps=dtg_opt["position_lr_max_steps"],
        faster_xyz_lr=faster_lr, dtg_xyz_lr=dtg_lr, faster_over_dtg_xyz_lr={k: faster_lr[k] / dtg_lr[k] for k in faster_lr},
        dtg_saved_final_xyz_lr=float(saved_xyz), dtg_checkpoint_sha256=dtg_record["model_sha256"][str(checkpoint)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Write scene_scale.json beside this script")
    args = parser.parse_args()
    report = {name: scene(name) for name in ("PourHotWater", "Heatingtable")}
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.save:
        target = HERE / "scene_scale.json"
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", encoding="utf8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    else:
        print(payload, end="")
