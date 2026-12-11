"""Build the bidirectional training-RGB optical-flow observations used by FasterGS4DFlow."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

from ir_temporal_anchors import GRID, _dis_pair, _fb, warp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/generalization_20261124/PourHotWater"
CACHE = ROOT / "output/pourhotwater_training_flows"


def pack(first, second, ab, ba):
    landing, _, _, reliable = _fb(ab, ba, GRID)
    # Use correspondences with measurable local texture and matching RGB.
    gray = cv2.cvtColor(first, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8)
    textured = cv2.blur(np.hypot(gx, gy), (5, 5)) > 3/255
    photometric = np.abs(warp(second, landing)-first).mean(axis=2) < 20/255
    values = np.empty((*ab.shape[:2], 3), np.int16)
    values[..., :2] = np.round(ab*32).clip(-32767,32767).astype(np.int16)
    values[..., 2] = reliable & textured & photometric
    return values


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    manifest = DATA / "alignment.json"
    train = json.loads(manifest.read_bytes())["train"]
    identity = dict(scene="PourHotWater", split="train", manifest_sha256=digest(manifest),
                    prepare_sha256=digest(Path(__file__)), dis_source_sha256=digest(ROOT/"deployment/ir_temporal_anchors.py"),
                    cv2_version=cv2.__version__, rgb_files=[r["rgb"] for r in train])
    if CACHE.exists():
        saved = json.loads((CACHE/"manifest.json").read_bytes())
        if all(saved.get(k) == v for k,v in identity.items()) and digest(CACHE/"flow.npy")==saved["flow_sha256"]:
            print("Verified", CACHE, flush=True)
            return
        raise FileExistsError(f"A different flow cache already exists at {CACHE}")
    assert len(train) == len(set(identity["rgb_files"])) == 808
    hashes, coverage = {}, []
    def image(i):
        name = train[i]["rgb"]
        assert Path(name).name == name
        raw = (DATA/"rgb"/name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size == (320,240) and im.mode == "RGB"
            return np.asarray(im, dtype=np.float32)/255

    CACHE.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as temp:
        directory = Path(temp)/"flow"
        directory.mkdir()
        file = directory/"flow.npy"
        flows = np.lib.format.open_memmap(file, mode="w+", dtype=np.int16, shape=(806,2,240,320,3))
        for i in range(806):
            side = "left" if "_left_" in train[i]["rgb"] else "right"
            assert f"_{side}_" in train[i+2]["rgb"] and train[i+2]["timestamp"]-train[i]["timestamp"] > 0
            a,b = image(i), image(i+2)
            forward,backward = _dis_pair(a,b)
            flows[i,0] = pack(a,b,forward,backward)
            flows[i,1] = pack(b,a,backward,forward)
            coverage.append(float(flows[i,...,2].mean()))
        flows.flush()
        del flows
        saved = dict(**identity, rgb_sha256=hashes, shape=[806,2,240,320,3], flow_sha256=digest(file),
                     valid_fraction=float(np.mean(coverage)), fixedpoint_scale=32,
                     description="Delta OpenCV pixel x,y at the source center, plus a 0/1 correspondence validity flag.")
        (directory/"manifest.json").write_text(json.dumps(saved,indent=2)+"\n",encoding="utf8")
        os.rename(directory,CACHE)
    print(f"Prepared {len(coverage)} bidirectional train pairs, {saved['valid_fraction']:.3%} valid", flush=True)


if __name__ == "__main__":
    main()
