"""Generate intermediate supervision strictly from adjacent observations in the training split."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUITE = ROOT / "reports/dtg_cross_scene"
STORE = ROOT / ".runtime/dynamic_foreground_20261208/virtual"
sys.path.insert(0, str(ROOT / "deployment"))
from ir_temporal_anchors import interpolate


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


def prepare(scene):
    started = time.perf_counter()
    ready = read(SUITE / "geometry" / scene / "ready.json")
    data = Path(ready["faster_dataset"])
    if sha(data / "alignment.json") != ready["alignment_sha256"]:
        raise ValueError("Camera manifest changed")
    manifest = read(data / "alignment.json")
    digests = read(SUITE / "geometry" / scene / "aligned_png_sha256.json")
    tracks = defaultdict(list)
    for i, row in enumerate(manifest["train"]):
        tracks[re.search(r"_(left|right)_rgb_", row["rgb"])[1]].append((i, row))
    path = STORE / scene
    path.mkdir(parents=True, exist_ok=True)
    def color(row):
        filename = data / "rgb" / row["rgb"]
        if sha(filename) != digests["rgb/" + row["rgb"]]:
            raise ValueError(f"Training input changed: {filename}")
        return cv2.cvtColor(cv2.imread(str(filename)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255

    labels = []
    for side, entries in sorted(tracks.items()):
        entries.sort(key=lambda entry: entry[1]["timestamp"])
        first = color(entries[0][1])
        for j, ((ia, a), (ib, b)) in enumerate(zip(entries, entries[1:])):
            fraction = .375 if j % 2 == 0 else .625
            second = color(b)
            image = interpolate(first, second, fraction)
            pose_a, pose_b = np.array(a["c2w"]), np.array(b["c2w"])
            pose = np.eye(4)
            delta = Rotation.from_matrix(pose_a[:3,:3].T @ pose_b[:3,:3]).as_rotvec()
            pose[:3,:3] = pose_a[:3,:3] @ Rotation.from_rotvec(fraction * delta).as_matrix()
            pose[:3,3] = (1-fraction)*pose_a[:3,3] + fraction*pose_b[:3,3]
            assert a["focal"] == b["focal"] and a["timestamp"] < b["timestamp"]
            target = path / f"{side}_{j:05d}.png"
            bgr = cv2.cvtColor(np.rint(255 * image).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(target), bgr):
                raise OSError(target)
            labels.append(dict(train_source_indices=[ia,ib], fraction=fraction, name=target.name,
                               sha256=sha(target), c2w=pose.tolist(), focal=a["focal"],
                               timestamp=(1-fraction)*a["timestamp"] + fraction*b["timestamp"]))
            first = second
    assert len(labels) == len(manifest["train"]) - len(tracks)
    save(path / "labels.json", labels)
    result = dict(scene=scene, training_frames=len(manifest["train"]), virtual_frames=len(labels),
                  cameras_sha256=ready["alignment_sha256"], source_sha256=sha(Path(__file__)),
                  interpolation_sha256=sha(Path(sys.modules[interpolate.__module__].__file__)),
                  labels_sha256=sha(path / "labels.json"), seconds=time.perf_counter()-started,
                  target_images_read=0, thermal_images_read=0)
    save(HERE / scene / "prepare.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene", nargs="+")
    for scene_name in p.parse_args().scene:
        prepare(scene_name)
