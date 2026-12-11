"""Check corrected RGB and IR through stock DTG's scene loader and image conversion on CPU."""
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData
import torch

# Invoke through DTG/deployment/run.py for the native DTG package search path.
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils import camera_utils
from utils.graphics_utils import fov2focal


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main():
    torch.set_num_threads(1)
    staged = read(ROOT / "reports/pourhotwater_rgb_repair/dtg_dataset_sparse.json")
    faster = read(ROOT / "reports/pourhotwater_sfm_ir_refine/inputs.json")
    corrected = ROOT / "reports/pourhotwater_rgb_sfm/dataset"
    path = Path(staged["dataset"])
    truth = ROOT / "data/generalization_20261124/PourHotWater"
    gold_hash_file = ROOT / "reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json"
    assert sha(gold_hash_file) == faster["aligned_images_manifest_sha256"]
    hashes = read(gold_hash_file)
    assert staged["variant"] == "sparse"
    assert sha(corrected / "alignment.json") == staged["source_alignment_sha256"] == faster["camera_sha256"]
    assert sha(corrected / "points3d.ply") == staged["initial_ply_sha256"] == faster["initial_cloud_sha256"]
    manifest = read(corrected / "alignment.json")
    original = read(truth / "alignment.json")
    width, height = manifest["width"], manifest["height"]
    assert (width, height) == (320, 240)
    for band in ("rgb", "thermal"):
        assert sha(path / band / "points3D.ply") == faster["initial_cloud_sha256"]

    scene = sceneLoadTypeCallbacks["Nerfies"](str(path), False, True)
    assert Path(scene.ply_path).samefile(path / "rgb/points3D.ply")
    pcd = PlyData.read(corrected / "points3d.ply")["vertex"].data
    assert len(pcd) == staged["points"] == 6851
    assert np.array_equal(scene.point_cloud.points, np.stack([pcd[k] for k in "xyz"], axis=1))
    colors = np.stack([pcd[k] for k in ("red", "green", "blue")], axis=1) / 255.0
    assert np.array_equal(scene.point_cloud.colors, colors)

    max_pose_diff = 0.0
    max_focal_diff = 0.0
    counts = {}
    # Keep only the camera matrix tensors on CPU while executing the stock Camera constructor.
    # The optimization run and all reported model renders use the ordinary CUDA path.
    with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
        for split, views in (("train", scene.train_cameras), ("test", scene.test_cameras)):
            assert len(views) == len(manifest[split]) == 808
            counts[split] = len(views)
            for i, (view, row, official) in enumerate(zip(views, manifest[split], original[split], strict=True)):
                cam = camera_utils.loadCamHyper(SimpleNamespace(resolution=2), i, view, 1.0)
                assert cam.uid == i and cam.frame_no == i and cam.time == row["timestamp"] == i / 808
                assert (view.rgb_name, view.thermal_name) == (row["rgb"], row["thermal"]) == (official["rgb"], official["thermal"])
                assert view.cxr == view.cyr == 0 and cam.rayo is None and cam.rayd is None
                assert (cam.image_width, cam.image_height) == (cam.thermal_width, cam.thermal_height) == (width, height)
                c2w = np.linalg.inv(cam.world_view_transform.T.numpy().astype(np.float64))
                max_pose_diff = max(max_pose_diff, float(np.max(np.abs(c2w - row["c2w"]))))
                max_focal_diff = max(max_focal_diff, abs(row["focal"] - fov2focal(cam.FoVx, width)),
                                     abs(row["focal"] - fov2focal(cam.FoVy, height)))
                for band, t in (("rgb", cam.original_image), ("thermal", cam.thermal_image)):
                    key = band + "/" + row[band]
                    data = (truth / key).read_bytes()
                    assert sha256(data).hexdigest() == hashes[key]
                    with Image.open(BytesIO(data)) as im:
                        assert im.mode == "RGB" and im.size == (width, height)
                        pixels = np.asarray(im)
                    actual = t.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
                    assert np.array_equal(actual, pixels)
                view.rgb_image.close()
                view.thermal_image.close()
    assert max_pose_diff < 5e-6 and max_focal_diff < 1e-4
    positions = np.array([row["c2w"] for row in manifest["train"]])[:, :3, 3]
    actual_radius = 1.1 * np.max(np.linalg.norm(positions - positions.mean(axis=0), axis=1))

    receipt = dict(
        dtg_dataset=str(path), source_calibration_sha256=faster["camera_sha256"],
        initial_cloud_sha256=faster["initial_cloud_sha256"], official_gt_sha256=sha(gold_hash_file),
        script_sha256=sha(Path(__file__)), dataset_loader_sha256=sha(ROOT.parent/"DTG/scene/dataset_readers.py"),
        paired_loader_sha256=sha(ROOT.parent/"DTG/scene/hyper_loader.py"),
        camera_pipeline_sha256=sha(ROOT.parent/"DTG/utils/camera_utils.py"),
        camera_constructor_sha256=sha(ROOT.parent/"DTG/scene/cameras.py"),
        point_count=len(pcd), native_loaded_xyz_and_rgb_equal_faster_initial_cloud=True,
        native_frame_counts=counts, camera_focal_at_evaluation_size_max_abs_difference=max_focal_diff,
        render_c2w_max_abs_difference=max_pose_diff, native_image_size=[width, height],
        two_modalities_verified_per_split=True, number_of_decoded_images_verified=2 * sum(counts.values()),
        max_pixel_difference_in_both_modalities=0, dtg_native_cameras_extent=float(scene.nerf_normalization["radius"]),
        radius_of_actual_training_camera_centers=float(actual_radius),
        camera_check="DTG-native Nerfies scene loader and Camera constructor through the final world-view matrix and "
                     "supervision tensors. The audit kept the camera matrix tensors on CPU.",
        normalization="Stock DTG computes a radius using [R|T] while its renderer calls getWorld2View2 "
                      "with [R.T|T]. Scene JSON center/scale are not applied to the loaded world coordinates.",
    )
    (HERE / "inputs.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
