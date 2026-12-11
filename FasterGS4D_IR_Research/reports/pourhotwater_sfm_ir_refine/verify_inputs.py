"""Verify the calibration, official training pairs and exact IR intervention on CPU."""
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE = "PourHotWater"
ORIGINAL = ROOT / "data/generalization_20261124" / SCENE
SOURCE = ROOT.parent / "dataset/dtg" / SCENE
RECEIPTS = ROOT / "reports/generalization_20261124" / SCENE / "data"
IR_MODEL = "pourhotwater_sfm_ir_s0"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    selection_path = ROOT / "reports/pourhotwater_rgb_repair/selection.json"
    choice = read(selection_path)
    rgb_name = choice["selected"]
    assert rgb_name == "pourhotwater_sfm_rgb_s0"
    selected = choice["candidates"][rgb_name]
    rgb_path = ROOT / "configs" / (rgb_name + ".yaml")
    ir_path = ROOT / "configs" / (IR_MODEL + ".yaml")
    rgb = yaml.safe_load(rgb_path.read_bytes())
    ir = yaml.safe_load(ir_path.read_bytes())
    assert sha(rgb_path) == selected["config_sha256"]
    assert rgb["TRAINING"]["THERMAL_WEIGHT"] == 0 and rgb["TRAINING"]["MODEL_NAME"] == rgb_name
    expected = copy.deepcopy(rgb)
    expected["TRAINING"].update(MODEL_NAME=IR_MODEL, THERMAL_WEIGHT=0.1)
    assert expected == ir
    data = Path(ir["DATASET"]["PATH"])
    image_roots = dict(rgb=data / "rgb", thermal=Path(ir["TRAINING"]["THERMAL_ROOT"]))
    assert all(path.samefile(ORIGINAL / modality) for modality, path in image_roots.items())
    assert sha(data / "alignment.json") == selected["cameras_sha256"]
    assert sha(data / "points3d.ply") == selected["initial_points_sha256"]

    reference = read(RECEIPTS / "validation.json")
    assert sha(ORIGINAL / "alignment.json") == reference["alignment_sha256"]
    assert sha(RECEIPTS / "aligned_png_sha256.json") == reference["aligned_png_sha256"]
    assert sha(RECEIPTS / "download_manifest.json") == reference["original_files_manifest_sha256"]
    original_hashes = {r["file"]: r["sha256"] for r in read(RECEIPTS / "download_manifest.json")["files"]}
    aligned_hashes = read(RECEIPTS / "aligned_png_sha256.json")
    calibrated = read(data / "alignment.json")
    original = read(ORIGINAL / "alignment.json")
    size = (calibrated["width"], calibrated["height"])
    assert size == (320, 240)
    training = calibrated["train"]
    assert len(training) == len(calibrated["test"]) == 808
    metadata = {}
    for modality in image_roots:
        for name in ("dataset.json", "metadata.json"):
            rel = f"{modality}/{name}"
            assert sha(SOURCE / rel) == original_hashes[rel]
        metadata[modality] = read(SOURCE / modality / "metadata.json")
        splits = read(SOURCE / modality / "dataset.json")
        ids = {}
        for group, key in (("train", "train_ids"), ("test", "val_ids")):
            ids[group] = {Path(row[modality]).stem for row in calibrated[group]}
            assert len(ids[group]) == 808 and ids[group] == set(splits[key])
        assert not ids["train"] & ids["test"]

    train_pair_hash = hashlib.sha256()
    for row, published in zip(training, original["train"], strict=True):
        assert all(row[k] == published[k] for k in ("rgb", "thermal", "timestamp", "focal"))
        assert row["rgb"].replace("_rgb_", "_thermal_") == row["thermal"]
        pose_pair = []
        pair = {}
        for modality, folder in image_roots.items():
            name = row[modality]
            assert Path(name).name == name
            aligned_hash = aligned_hashes[f"{modality}/{name}"]
            payload = (folder / name).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == aligned_hash
            native_rel = f"{modality}/images/1x/{name}"
            native = (SOURCE / native_rel).read_bytes()
            assert hashlib.sha256(native).hexdigest() == original_hashes[native_rel]
            with Image.open(BytesIO(payload)) as aligned, Image.open(BytesIO(native)) as raw:
                assert aligned.size == size and aligned.mode == "RGB" and raw.size == (640, 480)
                assert aligned.tobytes() == raw.resize(size).convert("RGB").tobytes()
            image_id = Path(name).stem
            cam = f"{modality}/camera/{image_id}.json"
            assert sha(SOURCE / cam) == original_hashes[cam]
            pose_pair.append(read(SOURCE / cam))
            pair[modality] = [name, aligned_hash]
        assert pose_pair[0] == pose_pair[1]
        visible = metadata["rgb"][Path(row["rgb"]).stem]
        thermal = metadata["thermal"][Path(row["thermal"]).stem]
        assert (visible["camera_id"], visible["warp_id"]) == (thermal["camera_id"], thermal["warp_id"])
        assert row["timestamp"] == visible["warp_id"] / 808
        train_pair_hash.update((json.dumps(pair, sort_keys=True) + "\n").encode())

    receipt = dict(
        selected_rgb=rgb_name, candidate=IR_MODEL, selection_sha256=sha(selection_path),
        rgb_config_sha256=sha(rgb_path), ir_config_sha256=sha(ir_path),
        config_changes={"TRAINING.MODEL_NAME": [rgb_name, IR_MODEL], "TRAINING.THERMAL_WEIGHT": [0, 0.1]},
        camera_sha256=sha(data / "alignment.json"), initial_cloud_sha256=sha(data / "points3d.ply"),
        official_alignment_sha256=reference["alignment_sha256"],
        official_source_manifest_sha256=reference["original_files_manifest_sha256"],
        aligned_images_manifest_sha256=reference["aligned_png_sha256"], training_pairs=len(training),
        training_pair_filename_and_png_hash_stream_sha256=train_pair_hash.hexdigest(),
        training_pixels_verified_against_official_1x_pil_resize=True, aligned_rgb_thermal_size=list(size),
        published_rgb_thermal_camera_dictionaries_equal_for_training_pairs=len(training),
        training_test_filename_overlap={"rgb": 0, "thermal": 0}, test_images_decoded=0,
        thermal_pose_assumption="A training pair shares the recovered RGB camera and pixel grid. "
                                "No independent RGB-to-thermal registration was estimated.",
    )
    (HERE / "inputs.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
