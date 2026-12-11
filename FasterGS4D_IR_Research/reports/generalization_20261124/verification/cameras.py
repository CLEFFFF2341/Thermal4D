"""Inspect the official raw RGB/thermal camera files and compare them to the actual model inputs."""
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_data_coverage import read, sha, side


def summarize(values):
    arr = np.asarray(values)
    return dict(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())


def distances(a, b):
    return np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)


def angles(a, b):
    trace = np.einsum("nji,nji->n", a[:, :3, :3], b[:, :3, :3])
    return np.rad2deg(np.arccos(np.clip((trace - 1.) / 2., -1., 1.)))


def quantiles(values):
    return dict(zip(("min", "median", "max"), np.quantile(values, (0., .5, 1.)).tolist()))


def camera_scores(identities, scores):
    by_side = {}
    for name in ("left", "right"):
        values = [r for r, camera in zip(scores, identities, strict=True) if side(camera) == name]
        n_samples = sum(x["gradient_samples"] for x in values)
        by_side[name] = dict(frames=len(values), gradient_samples=n_samples,
                psnr=float(np.mean([r["psnr"] for r in values], dtype=np.float32)),
                roi_gradient_mae=sum(r["error_sum"] for r in values) / n_samples)
    return by_side


def inspect(scene):
    raw = ROOT.parent / "dataset/dtg" / scene
    data = ROOT / "data/generalization_20261124" / scene
    published = read(raw / "download_manifest.json")
    digests = {row["file"]:row["sha256"] for row in published["files"]}
    aligned = read(data / "alignment.json")
    dtg = ROOT.parent / "DTG"
    faster = ROOT.parent / "FasterGS4D_DTG_Aligned/src"
    sources = [dtg / "scene/hyper_loader.py", dtg / "scene/utils.py", dtg / "utils/camera_utils.py",
               dtg / "utils/graphics_utils.py", faster / "Datasets/DTGAligned.py",
               faster / "Cameras/Perspective.py", faster / "Methods/FasterGS4D/Renderer.py",
               ROOT / "deployment/prepare_generalization_dtg.py"]
    out = dict(scene=scene, alignment_sha256=sha(data / "alignment.json"),
               official_camera_manifest_sha256=sha(raw / "download_manifest.json"),
               loader_sha256={str(p):sha(p) for p in sources}, bands_equal_pairs=0,
               total_pairs=0, splits={}, calibration={})
    labels = ("focal_length", "principal_point", "skew", "pixel_aspect_ratio",
              "radial_distortion", "tangential_distortion", "image_size")
    profiles = {name:{} for name in ("left", "right")}
    pose = {name:{} for name in profiles}
    previous = {}
    for phase in ("train", "test"):
        counts = {"even":Counter(), "odd":Counter()}
        rows = aligned[phase]
        for i,row in enumerate(rows):
            cams = {}
            for band in ("rgb","thermal"):
                rel = f"{band}/camera/{Path(row[band]).stem}.json"
                assert sha(raw / rel) == digests[rel]
                cams[band] = read(raw / rel)
            warp = int(Path(row["rgb"]).stem.rsplit("_",1)[-1])
            assert warp == i and np.isclose(row["timestamp"], warp / len(rows))
            physical = side(row["rgb"])
            assert physical == side(row["thermal"])
            counts["odd" if warp % 2 else "even"][physical] += 1
            out["total_pairs"] += 1
            out["bands_equal_pairs"] += int(cams["rgb"] == cams["thermal"])
            cam=cams["rgb"]
            c2w=np.asarray(row["c2w"])
            pose[physical][warp]=c2w
            orientation,position=np.asarray(cam["orientation"]),np.asarray(cam["position"])
            assert np.array_equal(c2w[:3,:3],orientation.T) and np.array_equal(c2w[:3,3],position)
            assert row["focal"] == cam["focal_length"]/2 and cam["principal_point"] == [320,240]
            assert cam["image_size"] == [640,480] and cam["skew"]==0 and cam["pixel_aspect_ratio"]==1
            intrinsic = {name:cam[name] for name in labels}
            key = json.dumps(intrinsic, sort_keys=True)
            group = profiles[physical].setdefault(key,{"params":intrinsic,"train":0,"test":0})
            group[phase] += 1
            previous.setdefault(phase,{})[warp]=physical
        out["splits"][phase] = {k:dict(v) for k,v in counts.items()}
    assert all(previous["train"][i] != previous["test"][i] for i in previous["train"])
    for physical,values in profiles.items():
        entries=list(values.values())
        out["calibration"][physical]=dict(
            profiles=len(entries),
            train_test_share_all_profiles=all(x["train"] and x["test"] for x in entries),
            halfres_focal_range=summarize([x["params"]["focal_length"]/2 for x in entries]),
            parameter_ranges={k:summarize([x["params"][k] for x in entries]) for k in labels},
            exact_profiles=entries if len(entries)<=8 else None,
        )
    out["same_intrinsics_by_side"]=profiles["left"].keys()==profiles["right"].keys()
    ordered={name:np.stack([xs[i] for i in range(len(xs))]) for name,xs in pose.items()}
    out["pose"] = {name:dict(unique_centers=len(np.unique(xs[:,:3,3],axis=0)),
        unique_orientations=len(np.unique(xs[:,:3,:3].reshape(len(xs),9),axis=0)),
        adjacent_center_distance_scene_units=quantiles(distances(xs[1:],xs[:-1])),
        adjacent_rotation_degrees=quantiles(angles(xs[1:],xs[:-1]))) for name,xs in ordered.items()}
    left,right=ordered["left"],ordered["right"]
    out["same_timestamp_camera_center_distance_scene_units"]=quantiles(distances(left,right))
    out["same_timestamp_camera_rotation_degrees"]=quantiles(angles(left,right))
    return out


if __name__=="__main__":
    for scene in ("Heatingtable","PourHotWater"):
        info=inspect(scene)
        dest=HERE / (scene + "_cameras.json")
        dest.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print(scene, info["splits"], info["bands_equal_pairs"], info["total_pairs"],
              {k:(v["profiles"],v["halfres_focal_range"]) for k,v in info["calibration"].items()})
