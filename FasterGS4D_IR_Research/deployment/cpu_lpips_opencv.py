"""OpenCV CPU implementation of the two frozen DTG LPIPS v0.1 distances.

The CLI only calibrates one known pair against previously saved Torch CPU values.
Use as a distinct evaluator backend. DTG's published protocol takes [0,1] RGB
with normalize=False and still applies the v0.1 scaling layer.
"""
import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import struct
import sys
import time
import zipfile

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
if os.name == "nt":
    dll_handle = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT = Path(__file__).resolve().parents[1]
DTG = ROOT.parent / "DTG/.runtime"
PROBE = ROOT.parent / "research/ir_rgb_20261114_diagnosis/lpips_probe"
BACKBONES = {"vgg": "vgg16-397923af.pth", "alex": "alexnet-owt-7be5be79.pth"}
HASHES = {
    "alexnet-owt-7be5be79.pth": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    "vgg16-397923af.pth": "93c2958ff2024aa69b8b1ed8d613088623423b1ff1ec49db0855bd09d4f1c1e9",
    "alex.pth": "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    "vgg.pth": "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
}
CALIBRATION_TOLERANCE = 1e-5


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class TensorMetadata:
    storage: tuple
    offset: int
    shape: tuple
    strides: tuple


def tensor_metadata(storage, offset, shape, strides, *ignored):
    return TensorMetadata(storage, offset, shape, strides)


class MetadataReader(pickle.Unpickler):
    """Decode only tensor layouts and dictionaries from the fixed archives."""

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "float32",
            ("torch._utils", "_rebuild_tensor_v2"): tensor_metadata,
            ("torch._utils", "_rebuild_parameter"): lambda tensor, *_: tensor,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unexpected pickle global {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, ref):
        kind, dtype, key, _, size, *view = ref
        if kind != "storage" or dtype != "float32" or (view and view != [None]):
            raise ValueError(f"Unexpected storage metadata: {ref}")
        return str(key), size


def unpack_tensor(meta, data):
    key, size = meta.storage
    flat = np.frombuffer(data, dtype="<f4")
    if len(flat) != size or meta.offset or math.prod(meta.shape) != size:
        raise ValueError(f"Unexpected storage layout for {key}")
    value = flat.reshape(meta.shape)
    if tuple(s // flat.itemsize for s in value.strides) != tuple(meta.strides):
        raise ValueError(f"Expected contiguous tensor at {key}")
    return value


def conv_weights(path):
    with zipfile.ZipFile(path) as archive:
        header, = (p for p in archive.namelist() if p.endswith("/data.pkl"))
        base = header.rsplit("/", 1)[0]
        layouts = MetadataReader(io.BytesIO(archive.read(header))).load()
        return {k: unpack_tensor(meta, archive.read(f"{base}/data/{meta.storage[0]}"))
                for k, meta in layouts.items() if k.startswith("features.")}


def calibration_weights(path):
    with path.open("rb") as f:
        # PyTorch legacy serialization starts with magic, version and sys_info.
        for _ in range(3):
            MetadataReader(f).load()
        layouts = MetadataReader(f).load()
        order = MetadataReader(f).load()
        storages = {}
        for key in order:
            count, = struct.unpack("<q", f.read(8))
            if not 0 < count <= 512:
                raise ValueError("Unexpected calibration channel count")
            storages[str(key)] = f.read(4 * count)
        if f.read(1):
            raise ValueError("Trailing calibration data")
    return [unpack_tensor(meta, storages[meta.storage[0]]).reshape(-1, 1, 1)
            for meta in (layouts[f"lin{i}.model.1.weight"] for i in range(5))]


def architecture(net):
    # Tuples are torchvision feature indices and the original conv stride/pad.
    if net == "alex":
        return (((0, 4, 2),), ((3, 1, 2),), ((6, 1, 1),), ((8, 1, 1),), ((10, 1, 1),))
    return tuple(tuple((i, 1, 1) for i in indices) for indices in
                 ((0, 2), (5, 7), (10, 12, 14), (17, 19, 21), (24, 26, 28)))


class OpenCVLPIPS:
    def __init__(self, name):
        backbone = DTG / "torch/hub/checkpoints" / BACKBONES[name]
        linear = DTG / "packages/lpips/weights/v0.1" / f"{name}.pth"
        for path in (backbone, linear):
            if sha(path) != HASHES[path.name]:
                raise ValueError(f"Unexpected weights: {path}")
        weights = conv_weights(backbone)
        self.linear = calibration_weights(linear)
        self.net = cv2.dnn.Net()
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.net.enableFusion(False)
        self.net.enableWinograd(False)
        self.outputs = []
        for block, convolutions in enumerate(architecture(name)):
            if (name == "vgg" and block > 0) or (name == "alex" and block in (1, 2)):
                self.net.addLayerToPrev(f"pool{block}", "Pooling", cv2.CV_32F,
                                        dict(pool="MAX", kernel_size=2 if name == "vgg" else 3,
                                             stride=2, pad=0, ceil_mode=False))
            for index, stride, pad in convolutions:
                weight, bias = (weights[f"features.{index}.{param}"] for param in ("weight", "bias"))
                layer = self.net.addLayerToPrev(f"conv{index}", "Convolution", cv2.CV_32F,
                                                dict(num_output=len(bias), kernel_size=weight.shape[2],
                                                     stride=stride, pad=pad, bias_term=True))
                self.net.getLayer(layer).blobs = (weight, bias)
                self.net.addLayerToPrev(f"relu{index}", "ReLU", cv2.CV_32F, {})
            self.outputs.append(f"relu{convolutions[-1][0]}")

    def features(self, rgb):
        if rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected HWC float32 RGB")
        if not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 1:
            raise ValueError("Expected finite RGB in [0,1]")
        z = (rgb - np.array([-.030, -.088, -.188], np.float32)) / np.array([.458, .448, .450], np.float32)
        self.net.setInput(np.ascontiguousarray(z.transpose(2, 0, 1)[None]))
        values = self.net.forward(self.outputs)
        return [v[0] / (np.sqrt(np.sum(v[0] ** 2, axis=0, keepdims=True)) + np.float32(1e-10))
                for v in values]

    def distance(self, a, b):
        return float(np.sum([np.mean(np.sum(w * (x - y) ** 2, axis=0))
                             for w, x, y in zip(self.linear, a, b, strict=True)], dtype=np.float32))


def read_image(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.float32) / np.float32(255)


def calibrate():
    reference_path = PROBE / "result.json"
    ref = json.loads(reference_path.read_text())
    if ref["frames"] != 1 or ref["device"] != "cpu":
        raise ValueError("Expected historical single-frame CPU reference")
    paths = [PROBE / kind / "00000.png" for kind in ("renders", "gt")]
    rgb, target = map(read_image, paths)
    target_digest = hashlib.sha256(b"00000.png" + target.tobytes()).hexdigest()
    if target_digest != ref["gt_sha256"]:
        raise ValueError("Ground truth differs from historical CPU pair")
    scores = {}
    for key in ("vgg", "alex"):
        start = time.monotonic()
        model = OpenCVLPIPS(key)
        value = model.distance(model.features(rgb), model.features(target))
        expected = ref["full"][f"LPIPS_{key.upper()}"]
        delta = value - expected
        scores[key] = dict(value=value, torch_cpu_reference=expected, delta=delta,
                           within_tolerance=abs(delta) <= CALIBRATION_TOLERANCE, seconds=time.monotonic()-start)
        del model
    return dict(scope="One historical DTG render/GT pair, RGB [0,1], LPIPS v0.1",
                image_sha256={str(path): sha(path) for path in paths}, script_sha256=sha(Path(__file__)),
                historical_result_path=str(reference_path), historical_result_sha256=sha(reference_path),
                expected_weight_sha256=HASHES, atol=CALIBRATION_TOLERANCE, scores=scores, pid=os.getpid(),
                opencv=cv2.__version__, numpy=np.__version__, torch_imported="torch" in sys.modules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = calibrate()
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["scores"]), flush=True)
    sys.exit(0 if all(v["within_tolerance"] for v in result["scores"].values()) else 1)
