"""Verify final.pt loading and the pre-camera temporal gate on one training time."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
import gaussian_cpu_geometry as geo
import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def independent_reference(arrays, ids):
    # Use independent FP64 matrix products of the two isoclinic factor matrices
    # in FasterGS4D/utils.py:55-116, rather than the kernel's expanded entries.
    left, right = [np.asarray(arrays[k][ids], dtype=np.float64) for k in ("left", "right")]
    a, b, c, d = (left / np.linalg.norm(left, axis=1, keepdims=True)).T
    p, q, r, s = (right / np.linalg.norm(right, axis=1, keepdims=True)).T
    lmat = np.array([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]]).transpose(2, 0, 1)
    rmat = np.array([[p, -q, -r, -s], [q, p, s, -r], [r, -s, p, q], [s, r, -q, p]]).transpose(2, 0, 1)
    rot = lmat @ rmat
    variance = np.exp(2 * np.column_stack((arrays["log_xyz"][ids], arrays["log_t"][ids])).astype(np.float64))
    sigma = (rot * variance[:, None]) @ rot.transpose(0, 2, 1)
    var_t = sigma[:, 3, 3]
    velocity = sigma[:, :3, 3] / var_t[:, None]
    cov = sigma[:, :3, :3] - velocity[:, :, None] * sigma[:, 3:4, :3]
    i, j = np.triu_indices(3)
    return sigma, var_t, velocity, cov[:, i, j]


def check():
    run_path = ROOT / "reports/val_ir_s0/run.json"
    alignment = ROOT / "data/validation/alignment.json"
    run = json.loads(run_path.read_bytes())
    ckpt = run["checkpoint"]
    row = json.loads(alignment.read_bytes())["train"][0]
    started = time.perf_counter()
    model = geo.load_model(ckpt["path"], ckpt["sha256"])
    elapsed_load = time.perf_counter() - started
    started = time.perf_counter()
    mask, opacity = geo.temporal_gate(model, row["timestamp"])
    elapsed_gate = time.perf_counter() - started
    assert len(mask) == run["gaussians"] and mask.any()
    ids = np.sort(np.random.default_rng(20261118).choice(np.flatnonzero(model["valid"]), 4096, replace=False))
    raw, degree = geo._read_arrays(ckpt["path"], ckpt["sha256"])
    sigma, var_t, vel, q = independent_reference(raw, ids)
    dt = float(row["timestamp"]) - raw["means_t"][ids, 0].astype(np.float64)
    ref_opacity = 1 / (1 + np.exp(-raw["logit"][ids, 0].astype(np.float64)))
    marginal = np.exp(-0.5 * dt * dt / var_t)
    ref_mask = (ref_opacity >= 1/255) & (marginal >= .05) & (ref_opacity * marginal >= 1/255)
    # Bound residuals relative to the relevant source magnitude when cancellation
    # makes the conditional covariance itself nearly zero.
    scale_cov = np.max(np.abs(sigma[:, :3, :3]), axis=(1, 2))
    scale_vel = np.sqrt(scale_cov / var_t)
    actual, expected, scales = {}, {}, {}
    for name, calc, target, scale in (
            ("temporal_variance", model["temporal_variance"][ids], var_t, var_t),
            ("velocity", model["velocity"][ids], vel, scale_vel[:, None]),
            ("covariance", model["covariance"][ids], q, scale_cov[:, None]),
            ("opacity", model["opacity"][ids], ref_opacity, 1.0),
            ("effective_opacity", opacity[ids], ref_opacity * marginal, 1.0)):
        delta = np.abs(calc - target)
        actual[name] = float(delta.max())
        scales[name] = float((delta / scale).max())
        assert scales[name] <= 1e-5, (name, scales[name])
    assert np.array_equal(mask[ids], ref_mask)
    mean = model["means"][ids] + model["velocity"][ids] * dt.astype(np.float32)[:, None]
    expected_mean = raw["means"][ids].astype(np.float64) + vel * dt[:, None]
    assert np.allclose(mean, expected_mean, rtol=1e-5, atol=1e-5)
    for name in ("means", "sh0", "shrest", "thermal_dc"):
        assert np.array_equal(model[name][ids], raw[name][ids])
    valid = np.ones(3, bool)
    rot = geo._rotation(np.array([[0,0,0,0], [1,0,0,0], [1,0,0,0]], np.float32),
                        np.array([[1,0,0,0], [1e-5,0,0,0], [1,0,0,0]], np.float32), valid)
    assert valid.tolist() == [False, False, True] and np.isfinite(rot).all()
    artificial = dict(temporal_variance=np.ones(5, np.float32),
                      means_t=np.array([0,0,0,2,3], np.float32),
                      opacity=np.array([1,geo.MIN_ALPHA,0,.01,1], np.float32),
                      valid=np.array([False,True,True,True,True]))
    synthetic, _ = geo.temporal_gate(artificial, 0.)
    assert synthetic.tolist() == [False,True,False,False,False]
    try:
        geo._MetadataReader(io.BytesIO(b"cos\nsystem\n.")).load()
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected pickle global accepted")
    assert "torch" not in sys.modules
    include = ROOT / "src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include"
    sources = [run_path, alignment, Path(geo.__file__), Path(__file__), include/"kernels_forward.cuh",
               include/"rasterization_config.h", ROOT/"src/Methods/FasterGS4D/utils.py"]
    return {
        "checkpoint": ckpt, "bindings_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
        "numpy": np.__version__, "point_count": len(mask), "input_finite_scan": "all 10 tensors",
        "sh_degree": degree, "static_valid": int(model["valid"].sum()),
        "train_timestamp": row["timestamp"], "train_rgb_identity": row["rgb"],
        "train_timestamp_active_before_camera": int(mask.sum()),
        "elapsed_seconds": {"load_including_sha": elapsed_load, "temporal_gate": elapsed_gate},
        "arrays": {k: [list(v.shape), str(v.dtype)] for k, v in model.items() if isinstance(v, np.ndarray)},
        "independent_reference": "NumPy FP64 separate left and right isoclinic matrices, full 4D covariance and Schur complement",
        "sample_count": len(ids), "rng": "NumPy default_rng(20261118), valid rows without replacement, sorted",
        "sample_ids_sha256_int64_le": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "max_abs_error": actual, "max_scaled_error": scales, "scaled_tolerance": 1e-5,
        "max_abs_conditional_center": float(np.max(np.abs(mean - expected_mean))),
        "sample_gate_disagreements": int(np.count_nonzero(mask[ids] != ref_mask)),
        "synthetic_invalid_quaternions_and_gate_checks": True, "unknown_pickle_global_rejected": True,
        "torch_imported": False, "scope": "geometry loading and time gate; no projection, images, or validation quality read",
    }


if __name__ == "__main__":
    receipt = check()
    path = Path(__file__).with_name("verification.json")
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("point_count", "static_valid", "train_timestamp_active_before_camera",
                                              "elapsed_seconds", "max_scaled_error", "sample_gate_disagreements")}))
