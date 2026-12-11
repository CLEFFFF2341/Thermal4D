"""Fit the three-pass FasterGS4D RGB center update on DTG's native canonical centers."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import dtg_polish_forward as forward
import dtg_polish_raster as raster
import fit_rgb_thermal_centers as gn
from fit_gaussian_ir_consensus import read_bound
from fit_native_rgb_polish import ROOT, array_sha, training_rows
from run_center_mixture_split import hashes, sha, split_lock, verify


REPORT = ROOT / "reports/dtg_polish_20261123/official/training.json"
WEIGHTS = ROOT / "artifacts/dtg_rgb_polish/official/delta.npz"
MANIFEST = ROOT.parent / "FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"
ORIGINAL = ROOT.parent / "DTG/output/hairdryer_dark_30k_s0/point_cloud/iteration_30000"
FILE_IDENTITIES = {
    "point_cloud.ply": "1d546f040c6c8681a887191a2e25d5521c7351f5427ab96ead5889bae038b925",
    "deformation.pth": "f605bdd9b6b77d671d7a2eaec894a3fdf6a4249c476946726719d670a97bde52",
}


def optimize(base, rows, digests):
    """Apply the same RGB normal equations once per complete pass over the supplied training views."""
    means = base["means"]
    if means.dtype != np.float32 or means.ndim != 2 or means.shape[1] != 3 or not np.isfinite(means).all():
        raise ValueError("Unexpected canonical DTG positions")
    means.flags.writeable = False
    total = np.zeros_like(means)
    epochs = []
    for epoch in range(3):
        started = time.monotonic()
        scene = base if epoch == 0 else dict(base, means=np.add(means, total, dtype=np.float32))
        stats = gn.accumulators(len(total), False)
        for n, row in enumerate(rows, start=1):
            target = read_bound(row["rgb"], digests)
            ids, splats, colors, jacobian = forward.project_scene(scene, row)
            _, b, h = raster.evaluate(splats, colors, target)
            gn.accumulate(stats, ids, jacobian, b, h, (0,), False)
            if n % 64 == 0 or n == len(rows):
                print(f"DTG RGB center pass {epoch+1}/3: {n}/{len(rows)} training views", flush=True)
        step, diagnostics = gn.solve_step(stats, None, "rgb_only", False)
        del stats
        if diagnostics["positive_curvature_points"] == 0 or diagnostics["nonzero_step_points"] == 0:
            raise ArithmeticError("No supported position update")
        total = np.add(total, step, dtype=np.float32)
        epochs.append(dict(step=diagnostics, total_sha256=array_sha(total), seconds=time.monotonic()-started))
    return total, epochs


def train():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    began = datetime.now(timezone.utc).isoformat()
    clock = time.monotonic()
    sources = hashes([
        Path(__file__), Path(forward.__file__), Path(raster.__file__),
        Path(raster.__file__).with_suffix(".cpp"), raster.DLL, raster.RECEIPT, Path(gn.__file__),
        ROOT / "deployment/gaussian_cpu_geometry.py", ROOT / "deployment/gaussian_cpu_render.py",
        ROOT / "deployment/fit_native_rgb_polish.py", ROOT / "deployment/fit_gaussian_ir_consensus.py",
        ROOT / "reports/dtg_polish_20261123/PROTOCOL_zh.md", ROOT / "reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md",
    ])
    inputs = {str(ORIGINAL / name): h for name, h in FILE_IDENTITIES.items()}
    verify(inputs)
    rows, manifest_sha = training_rows(MANIFEST, "official")
    base = forward.load_scene(ORIGINAL / "point_cloud.ply")
    means = base["means"]
    initial_sha = array_sha(means)
    digests = {}
    total, epochs = optimize(base, rows, digests)
    if (len(digests) != 736 or len(rows) != 736 or array_sha(means) != initial_sha
            or sha(MANIFEST) != manifest_sha):
        raise ValueError("Training inputs or base positions changed")
    verify(inputs)
    verify(sources)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as temp:
        staged = Path(temp)/"delta.npz"
        np.savez_compressed(staged, delta_means=total)
        digest = sha(staged)
        check = gn.read_npz(staged, "delta_means", digest, means.shape)
        if not np.array_equal(check, total):
            raise ValueError("Stored delta differs from the trained update")
        final = np.add(means, total, dtype=np.float32)
        if not np.isfinite(final).all():
            raise ArithmeticError("Nonfinite final DTG positions")
        rec = dict(schema="dtg_rgb_polish.training.v1", status="complete", split="official",
                   pid=os.getpid(), mode="fresh_three_passes", point_count=len(total), threads=1,
                   optimization_epochs=3, optimization_views=len(rows), rgb_view_visits=3*len(rows),
                   thermal_images_opened=0, optimization_rgb_order=[row["rgb"] for row in rows],
                   training_rgb_sha256=digests, manifest_path=str(MANIFEST), manifest_sha256=manifest_sha,
                   base_sha256=inputs, initial_means_sha256=initial_sha, final_means_sha256=array_sha(final),
                   delta_means_sha256=array_sha(total), weights_path=str(WEIGHTS), weights_sha256=digest,
                   source_sha256=sources, epochs=epochs, trust_px=gn.GUARD, numpy=np.__version__,
                   started_utc=began, finished_utc=datetime.now(timezone.utc).isoformat(),
                   seconds=time.monotonic()-clock)
        receipt = Path(temp)/"training.json"
        receipt.write_text(json.dumps(rec, indent=2, allow_nan=False)+"\n", encoding="utf8")
        if WEIGHTS.exists():
            if sha(WEIGHTS) != digest:
                raise FileExistsError(f"Conflicting DTG displacement: {WEIGHTS}")
        else:
            staged.rename(WEIGHTS)
        receipt.rename(REPORT)
    print(f"DTG three-pass RGB center fit completed in {rec['seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    with split_lock(ROOT / ".runtime/dtg_rgb_polish_official.lock"):
        train()
