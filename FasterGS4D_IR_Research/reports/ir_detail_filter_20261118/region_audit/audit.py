"""Single-thread verification of the preregistered ROI and an independent NumPy PSNR."""
import ast
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
if os.name == "nt":
    dll_handle = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))

import numpy as np
import scipy
from PIL import Image
from scipy.ndimage import binary_dilation, sobel

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / "deployment/evaluate.py"
MANIFEST = OUT.parent / "seed0/inputs.json"
GROUPS = ("identity", "val_rgb", "val_uniform", "rgb_only", "correct_ir", "wrongtime_ir")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference_functions(source):
    functions = {"region_masks", "gradient_error", "read_rgb"}
    tree = ast.parse(source)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
    if {node.name for node in selected} != functions:
        raise ValueError("Missing fixed evaluator function")
    context = dict(np=np, Path=Path, math=math, Image=Image, sobel=sobel, binary_dilation=binary_dilation)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), context)
    return context


def read_bound(path, expected, decoder):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"PNG checksum differs from common manifest: {path}")
    image = decoder(io.BytesIO(data))
    if image.shape != (240, 320, 3) or image.dtype != np.float32:
        raise ValueError(f"Invalid image: {path}")
    return image


def psnr(prediction, target):
    residual = np.ascontiguousarray((prediction - target).transpose(2, 0, 1))
    mse = np.mean(residual ** 2, dtype=np.float32)
    return float(np.float32(20) * np.log10(np.float32(1) / np.sqrt(mse)))


def write_new(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def main():
    start = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    source = SOURCE.read_bytes()
    bound_bytes = MANIFEST.read_bytes()
    binding = json.loads(bound_bytes)
    assert binding["evaluation_source_sha256"][str(SOURCE)] == digest(source)
    f = reference_functions(source)
    gt_set = binding["gt_png_sha256"]
    render_set = binding["render_png_sha256"]
    base = Path(binding["gt_root"])
    frames = sorted(gt_set["gt"])
    assert binding["seed"] == 0 and len(frames) == 92 and set(render_set) == set(GROUPS)
    folders = {k: Path(binding["render_dirs"][k]) for k in GROUPS}
    for table in (gt_set["thermal"], *render_set.values()):
        assert sorted(table) == frames
    for folder in (base / "gt", base / "thermal", *folders.values()):
        assert sorted(p.name for p in folder.glob("*.png")) == frames
    per_view = {}
    for name in frames:
        gt, thermal = [read_bound(base / key / name, gt_set[key][name], f["read_rgb"])
                       for key in ("gt", "thermal")]
        mask = f["region_masks"](gt, thermal)["dark_thermal_structure"]
        row = {"roi_pixels": int(mask.sum()), "groups": {}}
        for key in GROUPS:
            pred = read_bound(folders[key] / name, render_set[key][name], f["read_rgb"])
            row["groups"][key] = dict(**f["gradient_error"](pred, gt, mask), PSNR_numpy=psnr(pred, gt))
        per_view[name] = row

    table = {}
    for key in GROUPS:
        values = [row["groups"][key] for row in per_view.values()]
        count = sum(v["gradient_samples"] for v in values)
        error = sum(v["gradient_abs_error_sum"] for v in values)
        table[key] = dict(frames=len(values), roi_gradient_samples=count, roi_gradient_abs_error_sum=error,
                          roi_gradient_MAE=error/count, PSNR_numpy=float(np.mean(
                              [v["PSNR_numpy"] for v in values], dtype=np.float32)))

    candidate = table["correct_ir"]["roi_gradient_MAE"]
    gates = {key: candidate < row["roi_gradient_MAE"] for key, row in table.items() if key != "correct_ir"}
    assert len(gates) == 5 and "torch" not in sys.modules and MANIFEST.read_bytes() == bound_bytes
    views_path = OUT / "per_view.json"
    write_new(views_path, per_view)
    result = dict(scope="Five of the preregistered comparisons using the original pooled ROI functions; full-image PSNR independently implemented with NumPy float32 in CHW order, with backend-dependent reduction and log10 rounding.",
                  started_utc=started_utc, finished_utc=datetime.now(timezone.utc).isoformat(),
                  pid=os.getpid(), seconds=time.monotonic()-start, python=sys.version,
                  numpy=np.__version__, scipy=scipy.__version__, torch_imported="torch" in sys.modules,
                  script_sha256=digest(Path(__file__).read_bytes()), inputs_manifest=str(MANIFEST),
                  inputs_sha256=digest(bound_bytes), evaluator_sha256=digest(source),
                  per_view_sha256=digest(views_path.read_bytes()), total_roi_pixels=sum(v["roi_pixels"] for v in per_view.values()),
                  table=table, correct_ir_E_lt_reference=gates, roi_conditions_passed=sum(gates.values()))
    write_new(OUT / "result.json", result)
    print(json.dumps({"table": table, "roi_conditions": gates}, indent=2), flush=True)


if __name__ == "__main__":
    main()
