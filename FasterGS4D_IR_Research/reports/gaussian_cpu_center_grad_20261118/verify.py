"""Numerical checks with synthetic Gaussians only. No scene/checkpoint or sensor data."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
import numpy as np
import build_gaussian_cpu_blend as forward
import gaussian_cpu_center_grad as center


def explicit_jacobian(splats, colors, bg, h, w):
    """Brute-force FP64 forward-mode differentiation across all pixels, in front-to-back order."""
    n, k = colors.shape
    y, x = np.mgrid[:h, :w] + .5
    t = np.ones((h,w), np.float32)
    dt = np.zeros((n,2,h,w), np.float64)
    jac = np.zeros((*dt.shape,k), np.float64)
    active = 0
    for i, (u,v,a,b,c,opacity) in enumerate(splats.astype(np.float64)):
        dx, dy = x-u, y-v
        alpha = (opacity*np.exp(-.5*(a*dx**2 + 2*b*dx*dy + c*dy**2))).astype(np.float32)
        mask = (t >= np.float32(1e-4)) & (alpha >= np.float32(1/255))
        active += int(mask.sum())
        alpha = np.where(mask, alpha, 0)
        da = np.stack([alpha*(a*dx + b*dy), alpha*(b*dx + c*dy)])
        dw = dt * alpha
        dw[i] += t * da
        jac += dw[...,None]*colors[i]
        dt *= 1.-alpha.astype(np.float64)
        dt[i] -= t*da
        t *= 1.-alpha
    jac += dt[...,None]*bg
    return jac, active


def equations(jac, residual):
    n, _, h, w, k = jac.shape
    j = jac.reshape(n,2,h,w,k//3,3)
    r = residual.reshape(h,w,k//3,3)
    rhs = np.einsum("ndhwgc,hwgc->ngd", j, r)
    full = np.einsum("ndhwgc,nehwgc->ngde", j, j)
    return rhs, full[:,:,(0,0,1),(0,1,1)]


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def check(splats, colors, target, bg, fd):
    h,w,k = target.shape
    image, _ = forward.blend(splats,colors,bg,h,w)
    rhs, hessian, counts = center.center_grad(splats,colors,image,target,bg)
    jac, accepted = explicit_jacobian(splats,colors,bg,h,w)
    truth_rhs, truth_h = equations(jac, target.astype(np.float64)-image)
    assert rhs.shape == (len(splats),k//3,2) and hessian.shape == (len(splats),k//3,3)
    np.testing.assert_allclose(rhs,truth_rhs,atol=1e-10,rtol=2e-11)
    np.testing.assert_allclose(hessian,truth_h,atol=1e-10,rtol=2e-11)
    assert accepted == counts["accepted_fragments"] and counts["forward_max_abs_difference"] < 2e-6
    rec = dict(stats=counts, max_jtr_difference=float(np.max(np.abs(rhs-truth_rhs))),
               max_jtj_difference=float(np.max(np.abs(hessian-truth_h))))
    if fd:
        # These broad footprints remain active over the entire image under both perturbations.
        numeric = np.zeros_like(jac)
        for i in range(len(splats)):
            for axis in (0,1):
                plus, minus = splats.copy(), splats.copy()
                plus[i,axis] += .005
                minus[i,axis] -= .005
                stepsize = float(plus[i,axis])-float(minus[i,axis])
                a, _ = forward.blend(plus,colors,bg,h,w)
                b, _ = forward.blend(minus,colors,bg,h,w)
                numeric[i,axis] = (a.astype(np.float64)-b)/stepsize
        b, a = equations(numeric, target.astype(np.float64)-image)
        rec.update(fd_step=.005, relative_jacobian=relative(jac,numeric),
                   relative_jtr=relative(rhs,b),relative_jtj=relative(hessian,a))
        assert max(rec["relative_jacobian"],rec["relative_jtr"],rec["relative_jtj"]) < .002
    return rec, image, rhs, hessian


def verify():
    started = time.monotonic()
    h,w = 19,33
    rng = np.random.default_rng(20261118)
    s = np.array([[15.7,8.2,.009,.002,.014,.82], [16.4,9.6,.013,-.003,.01,.74],
                  [12.9,7.,.01,.001,.014,.65], [18.2,12.3,.012,-.002,.013,.57]], np.float32)
    rgb = rng.uniform(.1,2.,(len(s),3)).astype(np.float32)
    ir = rng.uniform(.02,1.3,(len(s),3)).astype(np.float32)
    colors = np.column_stack([rgb,ir,ir])
    bg = np.array([.05,.16,.27,.08,.3,.12,.08,.3,.12],np.float32)
    y = rng.uniform(.05,1.8,(h,w,9)).astype(np.float32)
    main, image, rhs, gram = check(s,colors,y,bg,True)
    assert float(image.max()) > 1 and np.array_equal(gram[:,1],gram[:,2]) and not np.allclose(rhs[:,1],rhs[:,2])
    rev, image_rev, _, _ = check(s[::-1],colors[::-1],y,bg,True)
    order_image_delta = float(np.max(np.abs(image-image_rev)))
    assert order_image_delta > .05 and main["stats"]["accepted_fragments"] == len(s)*h*w
    mismatch = center.center_grad(s,colors,np.clip(image,0,1),y,bg)[2]["forward_max_abs_difference"]
    assert mismatch > .01
    # Exact threshold primitive is accepted at its center only; the next smaller FP32 is wholly skipped.
    min_alpha = np.float32(1/255)
    border = np.array([[15.5,9.5,1,0,1,np.nextafter(min_alpha,np.float32(0))],
                       [15.5,9.5,.5,0,.7,min_alpha], [15.5,9.5,1,.2,.8,1],
                       [17.5008,9.5,.6,.2,.75,1], [16.4,9.6,.5,-.07,.4,.9]],np.float32)
    c = rng.uniform(0,1,(len(border),9)).astype(np.float32)
    edge, _, _, _ = check(border,c,y,bg,False)
    a = edge["stats"]
    assert a["unit_alpha_fragments"] >= 1 and a["near_one_alpha_fragments"] > a["unit_alpha_fragments"]
    assert a["early_stopped_pixels"] >= 2 and a["below_opacity_primitives"] == 1
    only, _, _, _ = check(border[1:2],c[1:2],y,bg,False)
    assert only["stats"]["accepted_fragments"] == 1
    z = np.zeros((2,3,3),np.float32)
    empty = center.center_grad(np.empty((0,6),np.float32),np.empty((0,3),np.float32),z,z)
    assert empty[0].shape == (0,1,2) and empty[2]["forward_max_abs_difference"] == 0.
    files = (Path(__file__), Path(center.__file__), center.SOURCE, center.DLL, center.RECEIPT,
             Path(forward.__file__),forward.SOURCE,forward.DLL,forward.RECEIPT)
    return dict(passed=True, single_thread=True, seed=20261118, pid=os.getpid(),
                elapsed_seconds=time.monotonic()-started, completed_utc=datetime.now(timezone.utc).isoformat(),
                sources_sha256={str(p.relative_to(ROOT)): forward.sha(p) for p in files},
                original_order=main, reversed_order=rev, reordered_image_max_change=order_image_delta,
                clipped_input_audit_difference=mismatch, boundaries=edge, threshold_only=only, empty=empty[2])


if __name__ == "__main__":
    result = verify()
    path = Path(__file__).with_name("verification.json")
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("passed","elapsed_seconds","original_order","boundaries")}))
