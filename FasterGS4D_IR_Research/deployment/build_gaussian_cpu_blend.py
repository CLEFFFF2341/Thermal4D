"""Build the MSVC CPU compositor, or import blend(splats, colors, bg, height, width).

Build and run the synthetic checks with: python -B deployment/build_gaussian_cpu_blend.py
The wrapper returns (image[height,width,channels], transmittance[height,width]).
Supply front-to-back splats and preclamp RGB SH colors to their native lower bound.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).with_name("gaussian_cpu_blend.cpp")
BUILD = ROOT / ".runtime/gaussian_cpu_blend"
DLL = BUILD / "gaussian_cpu_blend.dll"
RECEIPT = BUILD / "build.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compiler_env():
    if shutil.which("cl.exe") and os.environ.get("LIB") and os.environ.get("INCLUDE"):
        return os.environ.copy()
    program_files = Path(os.environ["ProgramFiles(x86)"])
    locator = program_files / "Microsoft Visual Studio/Installer/vswhere.exe"
    location = subprocess.check_output([
        str(locator), "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
    ], text=True).strip()
    batch = Path(location) / "VC/Auxiliary/Build/vcvars64.bat"
    if not location or not batch.is_file():
        raise FileNotFoundError("MSVC x64 build environment is unavailable")
    command = f'"{os.environ["COMSPEC"]}" /d /c call "{batch}" >nul && set'
    lines = subprocess.check_output(command, text=True, errors="replace").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("="))


def build():
    env = compiler_env()
    compiler_path = shutil.which("cl.exe", path=next(v for k, v in env.items() if k.upper() == "PATH"))
    if not compiler_path:
        raise FileNotFoundError("cl.exe")
    BUILD.mkdir(parents=True, exist_ok=True)
    command = [compiler_path, "/nologo", "/O2", "/fp:precise", "/std:c++17", "/EHsc",
               "/LD", str(SOURCE), f"/Fe:{DLL.name}", "/link", "/INCREMENTAL:NO"]
    subprocess.run(command, cwd=BUILD, env=env, check=True)
    receipt = dict(command=command, source_sha256=sha(SOURCE), dll_sha256=sha(DLL))
    RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


@lru_cache(maxsize=1)
def _function():
    import numpy as np

    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    if receipt["source_sha256"] != sha(SOURCE) or receipt["dll_sha256"] != sha(DLL):
        raise RuntimeError("CPU compositor changed; rebuild the library")
    fn = ctypes.CDLL(str(DLL)).gaussian_cpu_blend
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [ctypes.c_int] * 4 + [array] * 5
    fn.restype = ctypes.c_int
    return fn


def blend(splats, colors, bg, height, width):
    """Blend sorted projected primitives. This function never loads CUDA or Torch."""
    import numpy as np

    splats, colors, bg = [np.require(value, dtype=np.float32, requirements=["C", "A"])
                          for value in (splats, colors, bg)]
    if splats.ndim != 2 or splats.shape[1] != 6 or colors.ndim != 2 or len(colors) != len(splats):
        raise ValueError("Expected splats[N,6] and colors[N,K]")
    n, channels = colors.shape
    if (bg.shape != (channels,) or min(height, width, channels) <= 0 or
            max(height, width, channels, n) >= 2**31):
        raise ValueError("Invalid dimensions or background")
    image = np.empty((height, width, channels), dtype=np.float32)
    transmittance = np.empty((height, width), dtype=np.float32)
    status = _function()(n, height, width, channels, splats, colors, bg, image, transmittance)
    if status != 0:
        raise ValueError(f"Invalid compositor inputs (status={status})")
    return image, transmittance


def check_toy():
    """Compare against full-image front-to-back compositing with no bounding boxes."""
    import numpy as np

    rng = np.random.default_rng(20261118)
    n, h, w, k = 71, 19, 31, 6
    centers = rng.uniform([-5, -4], [w + 5, h + 4], (n, 2))
    factors = rng.normal(size=(n, 2, 2))
    conics = factors @ factors.transpose(0, 2, 1) + .07 * np.eye(2)
    opacity = rng.uniform(0, 1, n)
    splats = np.column_stack((centers, conics[:, 0, 0], conics[:, 0, 1], conics[:, 1, 1],
                              opacity)).astype(np.float32)
    features = rng.uniform(-2, 2, (n, k)).astype(np.float32)
    bg = rng.uniform(-1, 1, k).astype(np.float32)
    actual, t = blend(splats, features, bg, h, w)
    yy, xx = np.mgrid[:h, :w] + .5
    expected = np.zeros_like(actual)
    remaining = np.ones_like(t)
    for (mx, my, a, b, d, o), row in zip(splats, features, strict=True):
        dx, dy = mx - xx, my - yy
        alpha = (o * np.exp(-.5 * (a*dx*dx + 2*b*dx*dy + d*dy*dy))).astype(np.float32)
        alpha[(alpha < np.float32(1/255)) | (remaining < np.float32(1e-4))] = 0
        expected += (alpha * remaining)[:, :, None] * row
        remaining *= 1 - alpha
    expected += remaining[:, :, None] * bg
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(t, remaining, rtol=1e-6, atol=1e-6)
    # The fragment which crosses the T threshold is included. The next one
    # is skipped. The alpha==1/255 boundary is also inclusive.
    one = [[.5, .5, 1, 0, 1, .99995], [.5, .5, 1, 0, 1, 1]]
    result, tail = blend(one, [[-2], [999]], [0], 1, 1)
    assert result.item() == -2 * np.float32(.99995) and 0 < tail.item() < 1.e-4
    cut = np.float32(1 / 255)
    pair = [[.5, .5, 1, 0, 1, np.nextafter(cut, np.float32(0))], [.5, .5, 1, 0, 1, cut]]
    result, _ = blend(pair, [[99], [1]], [0], 1, 1)
    assert result.item() == cut
    result, tail = blend(np.empty((0, 6)), np.empty((0, k)), bg, h, w)
    assert np.all(result == bg) and np.all(tail == 1)
    return {"full_image_max_error": float(np.max(np.abs(actual-expected))),
            "transmittance_max_error": float(np.max(np.abs(t-remaining))),
            "signed_channels_thresholds_and_empty_scene_pass": True}


if __name__ == "__main__":
    print(json.dumps({"build": build(), "toy": check_toy()}, indent=2))
