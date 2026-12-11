"""Local per-Gaussian screen-center Gauss–Newton equations for a fixed-order CPU render."""
from functools import lru_cache
import ctypes
import json
from pathlib import Path
import shutil
import subprocess

from build_gaussian_cpu_blend import compiler_env, sha

SOURCE = Path(__file__).with_suffix(".cpp")
BUILD = SOURCE.parents[1] / ".runtime/gaussian_cpu_center_grad"
DLL = BUILD / "gaussian_cpu_center_grad.dll"
RECEIPT = BUILD / "build.json"
COUNTS = ("accepted_fragments", "near_one_alpha_fragments", "unit_alpha_fragments",
          "early_stopped_pixels", "peak_tile_fragments", "below_opacity_primitives")


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    env = compiler_env()
    cl = shutil.which("cl.exe", path=next(v for k, v in env.items() if k.upper() == "PATH"))
    if not cl:
        raise FileNotFoundError("MSVC x64 compiler")
    command = [cl, "/nologo", "/O2", "/fp:precise", "/std:c++17", "/EHsc",
               "/LD", str(SOURCE), f"/Fe:{DLL.name}", "/link", "/INCREMENTAL:NO"]
    subprocess.run(command, cwd=BUILD, env=env, check=True)
    receipt = dict(command=command, source_sha256=sha(SOURCE), dll_sha256=sha(DLL), threads=1)
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


@lru_cache(maxsize=1)
def _function():
    import numpy as np
    receipt = json.loads(RECEIPT.read_bytes())
    if receipt["source_sha256"] != sha(SOURCE) or receipt["dll_sha256"] != sha(DLL):
        raise ValueError("Rebuild the CPU center-gradient DLL for the active source")
    function = ctypes.CDLL(str(DLL)).gaussian_cpu_center_grad
    def pointer(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
    function.argtypes = [ctypes.c_int]*4 + [pointer(np.float32)]*5 + [pointer(np.float64)]*2 + [
        pointer(np.uint64), pointer(np.float64)]
    function.restype = ctypes.c_int
    return function


def center_grad(splats, colors, image, target, background=None):
    """Return J.T@(target-image), local J.T@J blocks and counters. No normalization.

    splats[N,6] are depth sorted, columns (mean_x,mean_y,conic_xx,conic_xy,conic_yy,opacity).
    colors[N,3G] are the exact preclamped features used for the forward image.
    image[H,W,3G] is the *unclipped* compositor output, target has the same shape.
    background[3G] defaults to black. Inputs are FP32. Outputs are FP64 in Gaussian
    input order: [N,G,(u,v)] and [N,G,(uu,uv,vv)]. Every channel and pixel counts once.
    The per-point blocks fix the active set, point order, opacity, conic, and color;
    inter-Gaussian Hessian terms and effects of center-dependent colors are omitted.
    The stats compare the supplied image to independently reverse-composited colors.
    """
    import numpy as np
    if image.ndim != 3:
        raise ValueError("Expected HxWx(3G) forward image")
    h, w, k = image.shape
    if (splats.ndim != 2 or splats.shape[1] != 6 or target.shape != image.shape or
            colors.shape != (len(splats), k) or k % 3 or min(h,w,k) < 1 or max(h,w,k,len(splats)) >= 2**31):
        raise ValueError("Incompatible center-gradient shapes")
    if background is None:
        background = np.zeros(k, np.float32)
    if background.shape != (k,):
        raise ValueError("Background must match all feature channels")
    inputs = [np.require(x, requirements=["C", "A"]) for x in (splats, colors, image, target, background)]
    if any(x.dtype != np.float32 for x in inputs):
        raise ValueError("Use the same FP32 values as the forward CPU compositor")
    jtr = np.empty((len(splats), k//3, 2), np.float64)
    jtj = np.empty((len(splats), k//3, 3), np.float64)
    counts, errors = np.empty(len(COUNTS), np.uint64), np.empty(2, np.float64)
    status = _function()(len(splats), h, w, k, *inputs, jtr, jtj, counts, errors)
    if status:
        raise ValueError(f"CPU center-gradient error {status} (1: shape, 2: invalid data, 3: allocation)")
    stats = dict(zip(COUNTS, map(int, counts), strict=True),
                 forward_max_abs_difference=float(errors[0]), forward_rms_difference=float(errors[1]))
    return jtr, jtj, stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
