"""Synthetic fixed-geometry color adjoint, using the separately built forward DLL."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "deployment"))
import gaussian_cpu_adjoint as adjoint
import build_gaussian_cpu_blend as forward
import numpy as np


def dense_weights(splats, height, width):
    # Full grid, original quadratic, no support bounding boxes or factored conic.
    yy, xx = np.mgrid[0:height, 0:width] + .5
    tail = np.ones((height, width), np.float32)
    weights = []
    for x, y, a, b, d, opacity in splats.astype(np.float64):
        dx, dy = xx - x, yy - y
        power = a * dx * dx + 2 * b * dx * dy + d * dy * dy
        alpha = (opacity * np.exp(-.5*power)).astype(np.float32)
        alpha[(tail < np.float32(1e-4)) | (alpha < np.float32(1/255))] = 0
        weights.append(tail * alpha)
        tail *= 1 - alpha
    if not weights:
        return np.empty((height * width, 0), np.float64), tail
    return np.stack(weights, axis=-1).reshape(height * width, -1).astype(np.float64), tail


def max_abs(x):
    return float(np.max(np.abs(x), initial=0))


def check_case(rng, name, splats, h, w, k):
    splats = np.asarray(splats, np.float32).reshape(-1, 6)
    n = len(splats)
    features = rng.uniform(-2, 2, size=(n, k)).astype(np.float32)
    residual = rng.normal(size=(h, w, k)).astype(np.float32)
    bg = rng.uniform(-1, 1, k).astype(np.float32)
    actual, weight_sum, diagonal = adjoint.backproject(splats, residual[:,:,0] if k == 1 else residual)
    assert actual.shape == (n, k) and actual.dtype == weight_sum.dtype == diagonal.dtype == np.float64
    rendered, tail = forward.blend(splats, features, bg, h, w)
    linear, _ = forward.blend(splats, features, np.zeros_like(bg), h, w)
    dense, ref_tail = dense_weights(splats, h, w)
    if n:
        # Each channel renders a distinct one-hot point attribute. Every pixel
        # has at most one nonzero add per channel, giving the exact FP32 A[p,i].
        columns, _ = forward.blend(splats, np.eye(n, dtype=np.float32), np.zeros(n, np.float32), h, w)
        matrix = columns.reshape(h*w, n).astype(np.float64)
    else:
        matrix = dense
    ref_grad = matrix.T @ residual.reshape(h*w, k).astype(np.float64)
    ref_sum = matrix.sum(0)
    ref_diag = (matrix**2).sum(0)
    np.testing.assert_allclose(actual, ref_grad, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weight_sum, ref_sum, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(diagonal, ref_diag, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dense, matrix, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(tail, ref_tail, rtol=1e-6, atol=1e-7)
    lhs = np.sum(linear.astype(np.float64) * residual)
    rhs = np.sum(features.astype(np.float64) * actual)
    lhs_fixed_bg = np.sum((rendered.astype(np.float64) - tail[:,:,None]*bg) * residual)
    np.testing.assert_allclose([lhs, lhs_fixed_bg], rhs, rtol=2e-6, atol=2e-6)
    assert np.all(diagonal >= 0) and np.all(weight_sum >= diagonal)
    return dict(name=name, n=n, height=h, width=w, attribute_channels=k,
                adjoint_vs_forward_columns_max_abs=max_abs(actual-ref_grad),
                weight_sum_max_abs=max_abs(weight_sum-ref_sum), diagonal_max_abs=max_abs(diagonal-ref_diag),
                independent_dense_weights_max_abs=max_abs(dense-matrix),
                dot_abs=float(abs(lhs-rhs)), fixed_background_dot_abs=float(abs(lhs_fixed_bg-rhs)),
                zero_support_rows=int(np.sum(weight_sum==0)), halted_pixels=int(np.sum(tail < 1e-4)))


def verify():
    rng = np.random.default_rng(20261118)
    n, h, w = 47, 19, 31
    centers = rng.uniform([-4,-3], [w+3,h+4], (n,2))
    factors = rng.normal(size=(n,2,2))
    conics = factors @ factors.transpose(0,2,1) + .07 * np.eye(2)
    random_splats = np.column_stack((centers, conics[:,0,0], conics[:,0,1], conics[:,1,1], rng.uniform(.1,1,n)))
    cut = np.float32(1/255)
    below = np.nextafter(cut, np.float32(0))
    occlusion = [[.5,.5,1,0,1,.99995],[.5,.5,.4,.03,.6,.75],
                 [.5,.5,1,0,1,1],[100,100,1,0,1,.9],[.5,.5,1,0,1,below]]
    cases = [check_case(rng, "random_signed_attributes", random_splats, h, w, 7),
             check_case(rng, "occlusion_signed_scalar", occlusion, 5, 6, 1),
             check_case(rng, "threshold_and_early_termination",
                        [[.5,.5,1,0,1,below],[.5,.5,1,0,1,cut],[.5,.5,1,0,1,.99995],[.5,.5,1,0,1,1]], 1, 1, 4),
             check_case(rng, "no_primitives", [], 7, 8, 13)]
    assert cases[1]["halted_pixels"] > 0 and cases[1]["zero_support_rows"] == 2
    assert cases[2]["zero_support_rows"] == 2 and cases[2]["halted_pixels"] == 1
    args = np.array([[.5,.5,1,0,1,.99995],[.5,.5,1,0,1,1]], np.float32)
    actual, ws, diag = adjoint.backproject(args, [[-3.]])
    correct = np.array([float(args[0,5]), 0.])
    assert np.array_equal(actual[:,0], -3*correct)
    assert np.array_equal(ws, correct) and np.array_equal(diag, correct*correct)
    assert "torch" not in sys.modules
    return dict(rng="numpy.default_rng(20261118)", numpy=np.__version__, python=sys.version,
                cases=cases, saturated_fragment_included_and_follower_skipped=True,
                dense_reference_tolerance=dict(rtol=1e-6, atol=1e-7),
                forward_column_reference_tolerance=dict(rtol=1e-12, atol=1e-12),
                dot_tolerance=dict(rtol=2e-6, atol=2e-6), torch_imported=False,
                threads=1, real_scene_data_accessed=False)


def run_and_record():
    files = [adjoint.SOURCE, Path(adjoint.__file__), adjoint.DLL, adjoint.BUILD_RECEIPT,
             forward.SOURCE, Path(forward.__file__), forward.DLL, forward.RECEIPT, Path(__file__).resolve()]
    bindings = {str(p.relative_to(ROOT)): forward.sha(p) for p in files}
    now = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--child"]
    child = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    after = {str(p.relative_to(ROOT)): forward.sha(p) for p in files}
    receipt = dict(command=cmd, returncode=child.returncode, started_utc=now,
                   finished_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter()-start,
                   stderr=child.stderr, bindings_sha256=bindings, bindings_unchanged=bindings==after,
                   build=json.loads(adjoint.BUILD_RECEIPT.read_text(encoding="utf8")))
    if child.returncode == 0:
        receipt["verification"] = json.loads(child.stdout)
    else:
        receipt["stdout"] = child.stdout
    (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt.get("verification", {})))
    if child.stderr:
        print(child.stderr, file=sys.stderr)
    return child.returncode or int(bindings != after)


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        print(json.dumps(verify(), allow_nan=False))
    else:
        raise SystemExit(run_and_record())
