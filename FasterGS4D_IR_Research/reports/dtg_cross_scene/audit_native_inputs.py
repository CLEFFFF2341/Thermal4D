"""Check each frozen DTG scene through the installed, stock Nerfies and Camera loaders."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DTG = ROOT.parent / "DTG"
OUTPUT = HERE / "native_inputs"
BANDS = ("rgb", "thermal")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def bound(path, signature):
    if digest(path) != signature:
        raise ValueError(f"Frozen file digest changed: {path}")
    return path


def source_metadata(scene, ready):
    result = {}
    for band in BANDS:
        names = {}
        for name in ("dataset.json", "metadata.json"):
            path = ROOT.parent / "dataset/dtg" / scene / band / name
            names[name] = read(bound(path, ready["source_split_and_metadata_sha256"][f"{band}/{name}"]))
        packed = names["dataset.json"]
        identifiers = {key: set(packed[key]) for key in ("train_ids", "val_ids")}
        result[band] = {split: [idx for idx in packed["ids"] if idx in identifiers[key]]
                        for split, key in (("train", "train_ids"), ("test", "val_ids"))}
        result[band]["metadata"] = names["metadata.json"]
    return result


def worker(scene):
    import numpy as np
    from PIL import Image
    from plyfile import PlyData
    import torch
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import loadCamHyper
    from utils.graphics_utils import fov2focal

    torch.set_num_threads(2)
    if torch.cuda.is_available() or torch.cuda.is_initialized():
        raise RuntimeError("Run the CPU audit with CUDA_VISIBLE_DEVICES=-1")
    folder = HERE / "geometry" / scene
    geometry = read(folder / "ready.json")
    assert geometry["scene"] == scene
    faster, dtg = (Path(geometry[k]) for k in ("faster_dataset", "dtg_dataset"))
    checks = read(bound(folder / "aligned_png_sha256.json", geometry["aligned_png_sha256"]))
    common = read(bound(faster / "alignment.json", geometry["alignment_sha256"]))
    official = source_metadata(scene, geometry)
    cloud = bound(faster / "points3d.ply", geometry["points_sha256"])
    for band in BANDS:
        bound(dtg / band / "points3D.ply", geometry["points_sha256"])
    assert (common["width"], common["height"]) == (320, 240)
    native = sceneLoadTypeCallbacks["Nerfies"](str(dtg), False, True)
    assert Path(native.ply_path).samefile(dtg / "rgb/points3D.ply")
    pcd = PlyData.read(cloud)["vertex"].data
    xyz = np.column_stack([pcd[key] for key in "xyz"])
    colors = np.column_stack([pcd[key] for key in ("red", "green", "blue")]) / 255.
    assert len(xyz) == geometry["points"] and np.array_equal(native.point_cloud.points, xyz)
    assert np.array_equal(native.point_cloud.colors, colors)

    counts, split_times = {}, {}
    for view in native.video_cameras:
        view.rgb_image.close()
        view.thermal_image.close()
    with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
        for split, views in (("train", native.train_cameras), ("test", native.test_cameras)):
            assert len(views) == geometry[f"{split}_frames"] == len(common[split])
            stats = {"c2w": 0., "rotation": 0., "center": 0., "focal": 0., "time": 0.}
            sides, native_ids, source_ids = Counter(), Counter(), Counter()
            split_times[split] = {}
            pixels = {band: sha256() for band in BANDS}
            for i, (view, row) in enumerate(zip(views, common[split], strict=True)):
                camera = loadCamHyper(SimpleNamespace(resolution=2), i, view, 1.)
                assert camera.uid == i and camera.image_name == row["rgb"]
                assert camera.rayo is None and camera.rayd is None and view.cxr == view.cyr == 0.
                assert (camera.image_width, camera.image_height) == (camera.thermal_width, camera.thermal_height) == (320, 240)
                assert camera.world_view_transform.device.type == "cpu"
                c2w = np.linalg.inv(camera.world_view_transform.T.numpy().astype(np.float64))
                difference = np.abs(c2w - np.array(row["c2w"]))
                stats["c2w"] = max(stats["c2w"], float(difference.max()))
                stats["rotation"] = max(stats["rotation"], float(difference[:3, :3].max()))
                stats["center"] = max(stats["center"], float(difference[:3, 3].max()))
                stats["focal"] = max(stats["focal"], abs(row["focal"] - fov2focal(camera.FoVx, 320)),
                                     abs(row["focal"] - fov2focal(camera.FoVy, 240)))
                stats["time"] = max(stats["time"], abs(camera.time - row["timestamp"]))
                native_ids[int(camera.cam_no)] += 1
                frame_identity = None
                for band, actual_name, value in (("rgb", view.rgb_name, camera.original_image),
                                                 ("thermal", view.thermal_name, camera.thermal_image)):
                    name = official[band][split][i]
                    assert name + ".png" == actual_name == row[band], (scene, split, i, band)
                    side, sensor, frame_number = name.lower().rsplit("_", 3)[-3:]
                    assert sensor == band and side in ("left", "right")
                    meta = official[band]["metadata"][name]
                    assert meta["time_id"] == meta["warp_id"] == camera.frame_no == int(frame_number)
                    assert camera.time == camera.frame_no / len(common["train"])
                    identity = (side, camera.frame_no, int(meta["camera_id"]))
                    if band == "rgb":
                        frame_identity = identity
                        sides[side] += 1
                        source_ids[identity[2]] += 1
                        split_times[split][identity[1]] = side
                    else:
                        assert identity == frame_identity
                    key = f"{band}/{row[band]}"
                    blob = (faster / key).read_bytes()
                    assert sha256(blob).hexdigest() == checks[key]
                    with Image.open(BytesIO(blob)) as im:
                        assert im.size == (320, 240) and im.mode == "RGB"
                        expected = np.asarray(im)
                    assert value.device.type == "cpu" and value.dtype == torch.float32
                    actual = value.mul(255).round().byte().permute(1, 2, 0).numpy()
                    if not np.array_equal(actual, expected):
                        raise ValueError(f"Supervision byte mismatch at {scene}/{split}/{key}")
                    pixels[band].update(actual.tobytes())
                view.rgb_image.close()
                view.thermal_image.close()
            assert all(np.isfinite(list(stats.values())))
            if stats["c2w"] >= 5e-6 or stats["focal"] >= 1e-4 or stats["time"] != 0.:
                raise ValueError(f"Native calibration disagreement at {scene}/{split}: {stats}")
            counts[split] = dict(frames=len(views), physical_sides=sides, native_camera_number=native_ids,
                                 published_camera_id=source_ids, max_abs_error=stats,
                                 ordered_rgb_and_thermal_pixel_sha256={k: h.hexdigest() for k,h in pixels.items()})
    assert split_times["train"].keys() == split_times["test"].keys()
    assert all(side != split_times["test"][key] for key, side in split_times["train"].items())
    centers = np.array([r["c2w"] for r in common["train"]])[:, :3, 3]
    radius = 1.1 * np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=1))
    assert not torch.cuda.is_initialized()
    files = [DTG / "scene" / n for n in ("dataset_readers.py", "hyper_loader.py", "cameras.py")]
    files.extend(DTG / "utils" / n for n in ("camera_utils.py", "general_utils.py", "graphics_utils.py"))
    record = dict(scene=scene, status="verified", geometry_receipt_sha256=digest(folder / "ready.json"),
                  alignment_sha256=geometry["alignment_sha256"], points_sha256=geometry["points_sha256"],
                  expected_png_hashes_sha256=geometry["aligned_png_sha256"], points=len(pcd),
                  initial_xyz_and_rgb_identical=True, width=320, height=240, splits=counts,
                  maximum_supervision_pixel_difference=0, images_verified=2*sum(len(v) for v in split_times.values()),
                  native_radius=float(native.nerf_normalization["radius"]), camera_center_radius=float(radius),
                  worker_cpu_threads=torch.get_num_threads(),cuda_initialized=False,
                  native_loading="Stock Nerfies loader, dual-data formatter, loadCamHyper and Camera constructor; Tensor.cuda maps to CPU for matrix construction.",
                  physical_identity="The left/right filename, per-time opposite split, official IDs and actual pose bind the physical camera. Stock DTG supplies cam_no=0 for both physical sides.",
                  native_sources_sha256={p.relative_to(DTG).as_posix(): digest(p) for p in files},
                  audit_sha256=digest(Path(__file__)))
    save(OUTPUT / (scene + ".json"),record)
    print("VERIFIED", scene, record["images_verified"], counts["train"]["max_abs_error"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", metavar="SCENE")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    matrix = read(HERE / "downloads/source_matrix.json")
    scenes = sorted(set(matrix) - {"PourHotWater"})
    assert len(scenes) == 11
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", DTG_CPU_THREADS="2",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    logs = ROOT / "output/dtg_cross_scene/native_input_audit"
    logs.mkdir(parents=True,exist_ok=True)
    rows = {}
    for scene in scenes:
        path = OUTPUT / (scene + ".json")
        geometry = HERE / "geometry" / scene / "ready.json"
        if not path.is_file() or read(path)["audit_sha256"] != digest(Path(__file__)) or read(path)["geometry_receipt_sha256"] != digest(geometry):
            print("Checking",scene,flush=True)
            with (logs/(scene+".log")).open("wb") as stream:
                subprocess.run([sys.executable, "-B", "-X", "utf8", str(DTG/"deployment/run.py"),
                                str(Path(__file__).resolve()), "--worker", scene], env=env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
        rows[scene] = read(path)
    n = sum(r["images_verified"] for r in rows.values())
    splits = [s for r in rows.values() for s in r["splits"].values()]
    record = dict(scenes=len(scenes), images_verified=n, max_abs_camera_error={
        k:max(s["max_abs_error"][k] for s in splits) for k in ("c2w","rotation","center","focal","time")},
        maximum_supervision_pixel_difference=max(r["maximum_supervision_pixel_difference"] for r in rows.values()),
        native_initial_clouds_identical=all(r["initial_xyz_and_rgb_identical"] for r in rows.values()),
        receipts={s:digest(OUTPUT/(s+".json")) for s in scenes}, source_matrix_sha256=digest(HERE/"downloads/source_matrix.json"))
    save(OUTPUT / "summary.json", record)
    print(json.dumps(record),flush=True)


if __name__ == "__main__":
    main()
