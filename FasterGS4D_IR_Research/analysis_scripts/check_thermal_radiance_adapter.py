"""Small synthetic numerical checks for the training-only radiance adapter."""
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
if os.name == "nt":
    dll = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment"))
import cv2
import numpy as np
import thermal_radiance_adapter as adapter


def main():
    rng = np.random.default_rng(20261118)
    q = rng.random((27, 29, 3), dtype=np.float32) * .42
    g = np.stack((1-q[..., 2], q[..., 1] * .3, q[..., 0]), axis=-1)
    b = adapter.basis(q, g)
    # Independent direct Gaussian-weighted moments at one interior pixel.
    def center_patch(x, radius):
        return x[13-radius:14+radius, 14-radius:15+radius].astype(np.float64)
    def gaussian_weights(sigma):
        kernel = cv2.getGaussianKernel(8*sigma+1, sigma)
        return (kernel @ kernel.T).reshape(-1, 1)
    q17 = center_patch(q, 8).reshape(-1, 3)
    g17 = center_patch(g, 8).reshape(-1, 3)
    weights = gaussian_weights(2)
    dq, dg = q17 - (weights*q17).sum(0), g17 - (weights*g17).sum(0)
    covariance = dq.T @ (weights*dg)
    slopes = covariance / ((weights*dg**2).sum(0) + .025**2)
    detail_g = g[13,14] - (gaussian_weights(1)*center_patch(g,4).reshape(-1,3)).sum(0)
    direct = (slopes @ detail_g) / 3
    basis_error = float(np.max(np.abs(b[13,14,:,1]-direct)))
    assert basis_error < 2e-6 and slopes[2,0] < 0
    np.testing.assert_allclose(adapter.basis(q, 1-g)[...,1], b[...,1], atol=2e-6)
    np.testing.assert_allclose(adapter.basis(q,g[...,::-1])[...,1], b[...,1], atol=2e-6)
    gate = np.clip((.4-q @ adapter.LUMA)/.2,0,1)
    np.testing.assert_allclose(b[...,2:],b[...,:2]*gate[...,None,None],rtol=0,atol=0)

    stats = adapter.new_stats()
    terms = [([],[]) for _ in range(3)]
    for rgb in (q,q[:23,:18]):
        x = adapter.basis(rgb, g[:rgb.shape[0],:rgb.shape[1]])
        y = rng.standard_normal(rgb.shape).astype(np.float32)*.015
        adapter.accumulate(stats,x,y)
        for (xs,ys),axis in zip(terms,(None,1,0),strict=True):
            feature = x if axis is None else np.diff(x,axis=axis)
            label = y if axis is None else np.diff(y,axis=axis)
            xs.append(feature.reshape(-1,4).astype(np.float64))
            ys.append(label.ravel().astype(np.float64))
    designs, labels = [], []
    for i,(xs,ys) in enumerate(terms):
        xx, yy = np.concatenate(xs), np.concatenate(ys)
        assert yy.size == stats.count[i]
        designs.append(xx/np.sqrt(yy.size))
        labels.append(yy/np.sqrt(yy.size))
    design, target = np.concatenate(designs), np.concatenate(labels)
    lam = .001*(design**2).sum()/4
    ref = np.linalg.lstsq(np.vstack((design,np.sqrt(lam)*np.eye(4))),np.r_[target,np.zeros(4)],rcond=None)[0]
    solve_error = float(np.max(np.abs(adapter.solve(stats)-ref)))
    assert solve_error < 1e-10

    zero = adapter.solve(adapter.accumulate(adapter.new_stats(),b,np.zeros_like(q)))
    assert np.array_equal(zero,np.zeros(4)) and np.array_equal(adapter.predict(q,b,zero),q)
    flat = np.full_like(q,.315)
    flat_b = adapter.basis(flat,flat)
    assert not flat_b.any()
    assert not adapter.solve(adapter.accumulate(adapter.new_stats(),flat_b,q)).any()
    near_limits = np.tile(np.array([.01,.99,.5],np.float32),(2,2,1))
    constant_basis = np.zeros(near_limits.shape + (4,),np.float32)
    constant_basis[...,0] = (-1.,1.,1.)
    result = adapter.predict(near_limits,constant_basis,[10.,0.,0.,0.])
    np.testing.assert_array_equal(result,np.tile(np.array([0.,1.,.55],np.float32),(2,2,1)))
    print(json.dumps(dict(checks="signed covariance, guide reversal/permutation, gates, pooled augmented least squares, null and clipping",
                          max_basis_error=basis_error,max_solve_error=solve_error,samples_per_term=stats.count.tolist(),
                          module_sha256=hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
