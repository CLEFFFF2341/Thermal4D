"""Single-threaded fixed-geometry FasterGS4D color adjoint.

Run this file once to build its independent Windows MSVC DLL. backproject takes
the exact depth-sorted splats passed to blend and an HxW or HxWxK residual
of arbitrary signed attributes. Results are float64 sums in the splat order.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
import subprocess

from build_gaussian_cpu_blend import compiler_env, sha, SOURCE as FORWARD_SOURCE


SOURCE = Path(__file__).with_suffix(".cpp")
BUILD = SOURCE.parents[1] / ".runtime/gaussian_cpu_adjoint"
DLL = BUILD / "gaussian_cpu_adjoint.dll"
BUILD_RECEIPT = BUILD / "build.json"


def _geometry_expressions(path):
    # Check duplicated geometry at build time without modifying or rebuilding
    # the previously calibrated forward DLL. Whitespace and comments may differ.
    code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf8"))
    expressions = []
    for first, last in (
            ("constexpr float min_alpha", 'static_cast<int>(std::clamp(value, 0.0, static_cast<double>(extent)));'),
            ("const double x = row[0]", "const float weight = t * alpha;"),
            ("transmittance[p] = t *", ";")):
        start = code.index(first)
        end = code.index(last, start) + len(last)
        expressions.append("".join(code[start:end].split()))
    return expressions


def build():
    if _geometry_expressions(SOURCE) != _geometry_expressions(FORWARD_SOURCE):
        raise ValueError("Forward and adjoint footprint/weight expressions differ")
    env = compiler_env()
    search_path = next(value for k, value in env.items() if k.upper() == "PATH")
    compiler = shutil.which("cl.exe", path=search_path)
    if not compiler:
        raise FileNotFoundError("cl.exe")
    BUILD.mkdir(parents=True, exist_ok=True)
    command = [compiler, "/nologo", "/O2", "/fp:precise", "/std:c++17", "/EHsc", "/LD",
               str(SOURCE), f"/Fe:{DLL.name}", "/link", "/INCREMENTAL:NO"]
    result = subprocess.run(command, cwd=BUILD, env=env, check=True)
    receipt = dict(command=command, exit_code=result.returncode, dll_sha256=sha(DLL),
                   source_sha256=sha(SOURCE), forward_source_sha256=sha(FORWARD_SOURCE))
    BUILD_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    return receipt


@lru_cache(maxsize=1)
def _function():
    import numpy as np

    receipt = json.loads(BUILD_RECEIPT.read_text(encoding="utf8"))
    if (receipt["source_sha256"] != sha(SOURCE) or receipt["dll_sha256"] != sha(DLL)
            or receipt["forward_source_sha256"] != sha(FORWARD_SOURCE)):
        raise RuntimeError("Adjoint or forward compositor changed; rebuild the adjoint")
    fn = ctypes.CDLL(str(DLL)).gaussian_cpu_adjoint
    flags = ("C_CONTIGUOUS", "ALIGNED")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=flags)
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=flags)
    fn.argtypes = [ctypes.c_int] * 4 + [f32] * 3 + [f64] * 3
    fn.restype = ctypes.c_int
    return fn


def backproject(splats, residual):
    """Return (A.T @ residual [N,K], A.T @ ones [N], diag(A.T @ A) [N]).

    A[p,i] is the actual FP32 forward weight. A fixed background contributes
    no derivative with respect to foreground colors. For raw SH parameters or
    clipped RGB outputs, the caller applies the corresponding chain rule.
    """
    import numpy as np

    splats, residual = [np.require(value, dtype=np.float32, requirements=("C", "A"))
                        for value in (splats, residual)]
    if residual.ndim == 2:
        residual = residual[:, :, None]
    if residual.ndim != 3 or splats.ndim != 2 or splats.shape[1] != 6:
        raise ValueError("Expected splats[N,6] and residual[H,W] or residual[H,W,K]")
    h, w, k = residual.shape
    n = len(splats)
    if min(h, w, k) <= 0 or max(n, h, w, k) >= 2**31:
        raise ValueError("Invalid adjoint dimensions")
    accum = np.empty((n, k), np.float64)
    weight_sum = np.empty(n, np.float64)
    weight_square_sum = np.empty(n, np.float64)
    scratch = np.empty((h, w), np.float32)
    status = _function()(n, h, w, k, splats, residual, scratch, accum, weight_sum, weight_square_sum)
    if status:
        raise ValueError(f"Invalid adjoint input (status={status})")
    return accum, weight_sum, weight_square_sum


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
