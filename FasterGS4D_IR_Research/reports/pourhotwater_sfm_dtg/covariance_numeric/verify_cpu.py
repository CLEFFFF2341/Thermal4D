"""Check binary loading and backward routing in the native DTG runtime without CUDA execution."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import torch
from diff_gaussian_rasterization import _C as native
from backward_entry import raster_backward


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if torch.cuda.is_initialized():
        raise RuntimeError("This check must run on the CPU")
    receipt = json.loads((HERE / "build.json").read_bytes())
    binary = ROOT / receipt["extension"]
    installed = Path(native.__file__).resolve()
    assert digest(installed) == receipt["installed_native_sha256_before_after"]
    assert digest(binary) == receipt["extension_sha256"]
    forward, backward = native.rasterize_gaussians, native.rasterize_gaussians_backward
    with raster_backward(binary):
        assert native.rasterize_gaussians is forward
        assert native.rasterize_gaussians_backward is not backward
    assert native.rasterize_gaussians is forward and native.rasterize_gaussians_backward is backward
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(
        native_path=str(installed), variant_path=str(binary),
        native_forward_identity_preserved=True, backward_replaced_and_restored=True,
        torch_cuda_initialized=torch.cuda.is_initialized(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    ), indent=2))


if __name__ == "__main__":
    main()
