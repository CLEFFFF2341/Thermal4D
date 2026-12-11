"""Training-only leave-one-out RGB midpoint interpolation on 32 fixed PourHotWater views."""
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/generalization_20261124/PourHotWater"
sys.path.insert(0, str(ROOT / "deployment"))
from ir_temporal_anchors import interpolate


def estimate(left, right):
    # interpolate() uses DIS medium in both directions and a 1.5-pixel
    # forward-backward/inverse-flow consistency threshold as binary weights.
    a, b = (image.astype(np.float32) / 255. for image in (left, right))
    return np.uint8(np.floor(interpolate(a, b, .5) * 255 + .5))


def sse(image, target):
    return int(np.square(image.astype(np.int32) - target).sum(dtype=np.int64))


def main():
    manifest = DATA / "alignment.json"
    train = json.loads(manifest.read_bytes())["train"]
    assert len(train) == 808
    train_names = {r["rgb"] for r in train}
    hashes = {}

    def read_train(index):
        filename = train[index]["rgb"]
        assert Path(filename).name == filename and filename in train_names
        raw = (DATA / "rgb" / filename).read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as image:
            assert image.mode == "RGB" and image.size == (320, 240)
            return np.asarray(image).copy()

    rows = []
    bounds = np.linspace(0, len(train), num=17, dtype=int)
    for start, stop in zip(bounds[:-1], bounds[1:]):
        first = (int(start) + int(stop)) // 2
        for t in (first, first + 1):
            row, a, b = train[t], train[t - 2], train[t + 2]
            side = "left" if "_left_" in row["rgb"] else "right"
            assert all(f"_{side}_" in r["rgb"] for r in (row, a, b))
            assert abs((row["timestamp"]-a["timestamp"])/(b["timestamp"]-a["timestamp"])-.5) < 1e-7
            left, right = read_train(t - 2), read_train(t + 2)
            midpoint = estimate(left, right)
            blend = ((left.astype(np.uint16) + right + 1) // 2).astype(np.uint8)
            target = read_train(t)
            values = {name: sse(im, target) for name, im in
                      (("previous", left), ("next", right), ("blend", blend), ("dis", midpoint))}
            rows.append(dict(index=t, side=side, target=row["rgb"], previous=a["rgb"], next=b["rgb"],
                             sse_u8=values, psnr_db={k: float(10*np.log10(255**2*target.size/v))
                                                    for k, v in values.items()}))
    assert len(rows) == 32 and sum(r["side"] == "left" for r in rows) == 16 and len(hashes) == 96
    def summarize(subset):
        return {key: float(np.mean([r["psnr_db"][key] for r in subset])) for key in rows[0]["psnr_db"]}
    result = dict(scene="PourHotWater", prediction="RGB-only DIS optical-flow midpoint; no scene model",
                  sampling="16 consecutive blocks; middle two train views of each, neighbors t-2 and t+2",
                  split="training views only", physical_camera_counts={"left": 16, "right": 16},
                  resolution=[320,240], cv2_version=cv2.__version__, cv2_threads=cv2.getNumThreads(),
                  interpolation_sha256=hashlib.sha256((ROOT/"deployment/ir_temporal_anchors.py").read_bytes()).hexdigest(),
                  alignment_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  mean_frame_psnr_db=summarize(rows),
                  by_camera={side:summarize([r for r in rows if r["side"] == side]) for side in ("left","right")},
                  training_rgb_sha256=hashes, rows=rows)
    (HERE/"train_only.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(result["mean_frame_psnr_db"], result["by_camera"])


if __name__ == "__main__":
    main()
