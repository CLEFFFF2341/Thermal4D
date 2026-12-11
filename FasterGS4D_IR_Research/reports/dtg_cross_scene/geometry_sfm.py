"""Reconstruct a calibrated sparse map from official training RGB only, one DTG scene at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT.parent / "dataset/dtg"
WORK = ROOT / ".runtime/dtg_cross_scene"
REPORT = HERE / "geometry"
if os.name == "nt":
    dll = Path(sys.prefix) / "Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
sys.path.insert(0, str(ROOT / ".runtime/rgb_pycolmap"))
import cv2
import numpy as np
import pycolmap as p
from PIL import Image

cv2.setNumThreads(2)
p.logging.minloglevel = p.logging.WARNING


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def side(name):
    matches = re.findall(r"(?:^|_)(left|right)(?=_|$)", Path(name).stem, flags=re.IGNORECASE)
    if len(matches) != 1:
        raise ValueError(f"Cannot identify a unique physical camera in {name}")
    return matches[0].lower()


def inputs(scene):
    if not scene.isalnum() or not list((ROOT.parent/"DTG/arguments").glob(f"*/{scene}.py")):
        raise ValueError(f"Unknown DTG scene {scene}")
    source = RAW / scene
    bands = ("rgb", "thermal")
    splits = {b:read(source/b/"dataset.json") for b in bands}
    metadata = {b:read(source/b/"metadata.json") for b in bands}
    for d in splits.values():
        assert len(d["ids"]) == len(set(d["ids"]))
        assert not set(d["train_ids"]) & set(d["val_ids"])
        assert set(d["train_ids"]) | set(d["val_ids"]) == set(d["ids"])
    timestamps = sorted({metadata["rgb"][s]["warp_id"] for s in splits["rgb"]["ids"]})
    assert timestamps == list(range(len(timestamps)))
    result = {"train":[], "test":[]}
    shapes = set()
    for subset, key in (("train","train_ids"), ("test","val_ids")):
        order = {}
        for b in bands:
            members = set(splits[b][key])
            order[b] = [n for n in splits[b]["ids"] if n in members]
        for rgb, therm in zip(order["rgb"], order["thermal"], strict=True):
            mr, mt = metadata["rgb"][rgb], metadata["thermal"][therm]
            assert mr["warp_id"] == mt["warp_id"] and mr["camera_id"] == mt["camera_id"]
            assert side(rgb) == side(therm)
            cam = read(source/"rgb/camera"/(rgb+".json"))
            w,h = map(int,cam["image_size"])
            assert w%2 == h%2 == 0 and np.allclose(cam["principal_point"],[w/2,h/2])
            assert float(cam.get("skew",0)) == 0 and float(cam.get("pixel_aspect_ratio",1)) == 1
            shapes.add((w//2,h//2))
            row = dict(rgb=rgb+".png",thermal=therm+".png",timestamp=mr["warp_id"]/len(timestamps),
                       focal=float(cam["focal_length"])/2, clock=mr["warp_id"], side=side(rgb))
            if subset == "train":
                row["published_center"] = cam["position"]
            result[subset].append(row)
    (w,h), = shapes
    return dict(width=w,height=h,**result)


def stage_rgb(scene, data):
    root = WORK/scene/"sfm"
    images = root/"train_images"
    images.mkdir(parents=True, exist_ok=True)
    for row in data["train"]:
        src = RAW/scene/"rgb/images/1x"/row["rgb"]
        target = images/row["rgb"]
        if not target.exists():
            with Image.open(src) as im:
                assert im.size == (data["width"]*2,data["height"]*2)
                im.resize((data["width"],data["height"])).convert("RGB").save(target)
    assert {v.name for v in images.iterdir()} == {r["rgb"] for r in data["train"]}
    return images


def keyframes(data, step):
    rows = data["train"]
    indices = set()
    for camera in {r["side"] for r in rows}:
        ids = sorted((i for i,r in enumerate(rows) if r["side"] == camera),key=lambda i:rows[i]["clock"])
        times = np.array([rows[i]["clock"] for i in ids])
        assert len(set(times)) == len(times)
        indices.update([ids[0],ids[-1]])
        for start in range(int(times[0]), int(times[-1])+1, step):
            indices.add(ids[np.searchsorted(times, start)])
    return sorted(indices)


def extract(data, rows, db, images, stage, mask):
    if not rows:
        return
    w,h = data["width"],data["height"]
    focals = {row["focal"] for row in data["train"]}
    if len(focals) != 1:
        raise ValueError("Published focal length varies by image; allocate matching calibrated camera IDs")
    focal, = focals
    reader = p.ImageReaderOptions(camera_model="PINHOLE", camera_params=f"{focal},{focal},{w/2},{h/2}")
    if mask:
        y,x = np.mgrid[:h,:w]
        background = (y < .13*h) | ((y < .7*h)&((x < .24*w)|(x > .76*w))) | (y > .78*h)
        filepath = stage/"background.png"
        cv2.imwrite(str(filepath), background.astype(np.uint8)*255)
        reader.camera_mask_path = str(filepath)
    features = p.FeatureExtractionOptions(num_threads=3,use_gpu=False)
    features.sift.max_num_features = 4096
    features.sift.peak_threshold = .0033
    p.extract_features(db, images, [r["rgb"] for r in rows],p.CameraMode.SINGLE,reader,features,p.Device.cpu)


def map_keyframes(scene, profile="border12"):
    data = inputs(scene)
    images = stage_rgb(scene, data)
    rows = data["train"]
    step = int(re.search(r"\d+$",profile)[0])
    keys = keyframes(data,step)
    stage = WORK/scene/"sfm"/profile
    stage.mkdir(parents=True, exist_ok=True)
    receipt = REPORT/scene/(profile+"_map.json")
    if receipt.exists() and (stage/"models").is_dir():
        return read(receipt)
    db = stage/"features.db"
    extract(data, [rows[i] for i in keys],db,images,stage,profile.startswith("border"))
    pairs = [(a,b) for j,a in enumerate(keys) for b in keys[j+1:]
             if abs(rows[b]["clock"]-rows[a]["clock"]) <= 8*step or
             (rows[a]["clock"]//step%9 == 0 and rows[b]["clock"]//step%9 == 0)]
    pairfile = stage/"pairs.txt"
    pairfile.write_text("".join(f"{rows[a]['rgb']} {rows[b]['rgb']}\n" for a,b in pairs), encoding="utf8")
    matching = p.FeatureMatchingOptions(num_threads=3, use_gpu=False)
    matching.sift.max_ratio = .8
    verify = p.TwoViewGeometryOptions(min_num_inliers=14)
    verify.ransac.max_error = 2.
    p.match_image_pairs(db,matching,p.ImportedPairingOptions(match_list_path=pairfile),verify,p.Device.cpu)
    opts = p.IncrementalPipelineOptions(num_threads=3,random_seed=7123,max_num_models=4,min_model_size=12)
    opts.ba_refine_focal_length = False
    opts.ba_refine_extra_params = False
    opts.ba_use_gpu = False
    opts.ba_local_max_num_iterations = 20
    opts.ba_global_max_num_iterations = 35
    opts.ba_global_max_refinements = 2
    opts.mapper.init_min_num_inliers = 42
    opts.mapper.init_min_tri_angle = 4.
    opts.mapper.init_max_error = 2.
    opts.mapper.abs_pose_min_num_inliers = 15
    opts.mapper.abs_pose_min_inlier_ratio = .12
    opts.mapper.abs_pose_max_error = 3.
    opts.mapper.abs_pose_refine_focal_length = False
    opts.mapper.abs_pose_refine_extra_params = False
    opts.mapper.filter_max_reproj_error = 2.
    opts.triangulation.min_angle = 1.
    opts.min_num_matches = 14
    opts.max_runtime_seconds = 480
    opts.image_names = [rows[i]["rgb"] for i in keys]
    models = stage/"models"
    models.mkdir(exist_ok=True)
    print(scene, profile, len(keys), "training keyframes,", len(pairs), "matched pairs",flush=True)
    solved = p.incremental_mapping(db, images, models, opts)
    records = []
    idx = {r["rgb"]:i for i,r in enumerate(rows)}
    for n,model in solved.items():
        indices = sorted(idx[im.name] for im in model.images.values() if im.has_pose)
        side_by_id = {int(im.image_id):side(im.name) for im in model.images.values() if im.has_pose}
        mixed = sum(len({side_by_id[e.image_id] for e in point.track.elements}) > 1 for point in model.points3D.values())
        coverage = {s:sum(rows[i]["side"]==s for i in indices) for s in set(side_by_id.values())}
        records.append(dict(model=n,registered=indices,per_side=coverage,mixed_tracks=mixed,points=model.num_points3D(),
                            mean_reprojection_error=float(model.compute_mean_reprojection_error())))
    record = dict(scene=scene,profile=profile,step=step,pycolmap=p.__version__,width=data["width"],height=data["height"],
                  training_keyframe_indices=keys,pair_count=len(pairs),models=records)
    save(receipt, record)
    print([(r["model"],r["per_side"],r["mixed_tracks"],r["points"]) for r in records], flush=True)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    cli.add_argument("--profile", choices=("border12","full12","full6"), default="border12")
    args = cli.parse_args()
    map_keyframes(args.scene, args.profile)
