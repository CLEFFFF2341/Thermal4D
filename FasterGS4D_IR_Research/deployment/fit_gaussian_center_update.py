"""One training-only block Gauss–Newton step in FasterGS4D spatial means."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from fit_gaussian_ir_consensus import C0, read_bound, train_pairs
from train_ir_detail_filter import sha
from gaussian_cpu_render import ROOT, WIDTH, HEIGHT, _rgb_sh, blend, load_model, project, split_paths
from gaussian_cpu_center_grad import center_grad

ARMS = ("rgb_only", "candidate", "wrongtime", "curvature_only")
PACK = ((0,0), (0,1), (0,2), (1,1), (1,2), (2,2))
IR_WEIGHT, STEP, TRUST = .1, .25, .25
CHUNK = 32768


def center_jacobian(model, ids, row):
    """Unclamped pinhole mean projection derivative, evaluated at conditional XYZ."""
    pose = np.asarray(row["c2w"], np.float64)
    rotation = pose[:3,:3].T
    shift = (-rotation @ pose[:3,3]).astype(np.float32)
    rotation = rotation.astype(np.float32)
    dt = (np.float32(row["timestamp"]) - model["means_t"][ids])[:,None]
    xyz = model["means"][ids] + dt*model["velocity"][ids]
    camera = (xyz @ rotation.T + shift).astype(np.float64)
    z = camera[:,2]
    if np.any(z <= 0) or not np.isfinite(camera).all():
        raise ValueError("Projected point outside positive camera depth")
    xy = camera[:,:2] / z[:,None]
    return ((float(np.float32(row["focal"]))/z)[:,None,None] *
            (rotation[None,:2,:] - xy[:,:,None]*rotation[None,2:3,:]))


def accumulators(n):
    # Correct/wrong thermal predictions coincide. H has only two distinct
    # physical blocks; b has three. The mixed arms share the same Jacobian bound.
    return (np.zeros((n,3,3),np.float64), np.zeros((n,2,6),np.float64),
            np.zeros((n,2),np.float64))


def accumulate(totals, ids, j, b, h):
    sb, sh, maxima = totals
    if not np.isfinite(b).all() or not np.isfinite(h).all() or not np.isfinite(j).all():
        raise ArithmeticError("Nonfinite center normal equation")
    if not np.array_equal(h[:,1],h[:,2]):
        raise ValueError("Correct and wrong-time IR lack identical model-side curvature")
    ux, uy = j[:,0], j[:,1]
    sb[ids] += b[:,:,:1]*ux[:,None,:] + b[:,:,1:2]*uy[:,None,:]
    huu, huv, hvv = h[:,:2,0], h[:,:2,1], h[:,:2,2]
    for col,(i,k) in enumerate(PACK):
        sh[ids,:,col] += (huu*(ux[:,i]*ux[:,k])[:,None]
                          + huv*(ux[:,i]*uy[:,k]+uy[:,i]*ux[:,k])[:,None]
                          + hvv*(uy[:,i]*uy[:,k])[:,None])
    trace = huu + hvv
    if np.any(trace < 0):
        raise ArithmeticError("Negative image-space Gram trace")
    active_rgb = trace[:,0] > 0
    active_mixed = active_rgb | (trace[:,1] > 0)
    frobenius = np.sqrt(np.sum(j*j,axis=(1,2)))
    for col,mask in enumerate((active_rgb,active_mixed)):
        selected = ids[mask]
        maxima[selected,col] = np.maximum(maxima[selected,col],frobenius[mask])
    return int(active_rgb.sum()), int(active_mixed.sum())


def solve_arm(totals, arm):
    sb, sh, maxima = totals
    mixed = arm != "rgb_only"
    answer = np.empty((len(sb),3),np.float32)
    active = clipped = 0
    max_uncapped = max_capped = normal_error = 0.
    for start in range(0,len(sb),CHUNK):
        idx = slice(start,min(start+CHUNK,len(sb)))
        packed = sh[idx,0].copy()
        rhs = sb[idx,0].copy()
        if mixed:
            packed += IR_WEIGHT*sh[idx,1]
        if arm in ("candidate","wrongtime"):
            rhs += IR_WEIGHT*sb[idx,1 if arm == "candidate" else 2]
        matrix = np.empty((len(rhs),3,3),np.float64)
        for col,(i,k) in enumerate(PACK):
            matrix[:,i,k] = matrix[:,k,i] = packed[:,col]
        trace = packed[:,0] + packed[:,3] + packed[:,5]
        damping = .05*trace/3 + .001
        if np.any(damping <= 0) or not np.isfinite(rhs).all() or not np.isfinite(matrix).all():
            raise ArithmeticError("Invalid accumulated system")
        for d in range(3):
            matrix[:,d,d] += damping
        raw = np.linalg.solve(matrix,rhs[:,:,None])[:,:,0]
        equation_error = np.abs((matrix @ raw[:,:,None])[:,:,0] - rhs)
        normal_error = max(normal_error,float(np.max(equation_error/(1+np.abs(rhs)),initial=0)))
        step = STEP*raw
        max_j = maxima[idx,int(mixed)]
        demand = np.linalg.norm(step,axis=1)*max_j
        if np.any((max_j == 0) & np.any(rhs != 0,axis=1)):
            raise ArithmeticError("Unsupported point has a center gradient")
        step *= (TRUST/np.maximum(TRUST,demand))[:,None]
        saved = step.astype(np.float32)
        bound = np.linalg.norm(saved.astype(np.float64),axis=1)*max_j
        # Inward rounding only for FP32 storage that crosses the registered cap.
        rounded_out = bound > TRUST
        if np.any(rounded_out):
            saved[rounded_out] *= np.nextafter(np.float32(1),np.float32(0))
            bound = np.linalg.norm(saved.astype(np.float64),axis=1)*max_j
        if not np.isfinite(saved).all() or np.any(bound > TRUST):
            raise ArithmeticError("Saved FP32 center displacement violates pixel cap")
        answer[idx] = saved
        active += int(np.count_nonzero(max_j))
        clipped += int(np.count_nonzero(demand>TRUST))
        max_uncapped = max(max_uncapped,float(np.max(demand,initial=0)))
        max_capped = max(max_capped,float(np.max(bound,initial=0)))
    length = np.sqrt(np.einsum("ij,ij->i",answer,answer,dtype=np.float64))
    return answer, dict(positive_curvature_points=active, nonzero_displacement_points=int(np.count_nonzero(length)),
                        step_limited_points=clipped, max_before_cap_px=max_uncapped, max_stored_bound_px=max_capped,
                        max_world_norm=float(length.max(initial=0)), mean_world_norm=float(length.mean()),
                        rms_world_norm=float(np.sqrt(np.mean(length**2))),
                        world_norm_p50_p95_p99=np.quantile(length,[.5,.95,.99]).tolist(),
                        max_relative_damped_equation_residual=normal_error)


def bindings_for(split, checkpoint, manifest):
    calibration = ROOT/f"reports/gaussian_cpu_render_20261118/{split}.json"
    check_path = ROOT/"reports/gaussian_cpu_center_grad_20261118/verification.json"
    base, check = [json.loads(p.read_bytes()) for p in (calibration,check_path)]
    if (not check["passed"] or not base["pass"] or base["split"] != split or len(base["frames"]) != 4
            or not all(frame["passed"] for frame in base["frames"])
            or base["checkpoint_sha256"] != checkpoint["sha256"] or base["manifest_sha256"] != sha(manifest)):
        raise ValueError("Forward/gradient calibration does not bind this split")
    bindings = dict(base["sources"])
    for p,d in check["sources_sha256"].items():
        if bindings.setdefault(str((ROOT/p).resolve()),d) != d:
            raise ValueError(f"Calibration source mismatch: {p}")
    if any(sha(p)!=d for p,d in bindings.items()):
        raise ValueError("Calibrated source or binary changed")
    for p in (calibration,check_path,manifest,Path(__file__).resolve(),Path(__file__).with_name("fit_gaussian_ir_consensus.py"),
              Path(__file__).with_name("train_ir_detail_filter.py"),Path(__file__).with_name("prepare_ir_wrongtime.py")):
        bindings[str(p)] = sha(p)
    return bindings


def fit(split, weights_dir, report):
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    if report.exists() or any((weights_dir/f"{arm}.npz").exists() for arm in ARMS):
        raise FileExistsError("Center fit report or output parameters already exist")
    checkpoint, _, manifest = split_paths(split)
    pairs = train_pairs(manifest,split)
    bindings = bindings_for(split,checkpoint,manifest)
    model = load_model(checkpoint["path"],checkpoint["sha256"])
    n = len(model["means"])
    totals = accumulators(n)
    inputs, images = [], {}
    for i,(row,camera,frame,wrong_path) in enumerate(pairs):
        target = np.dstack([read_bound(p,images) for p in (row["rgb"],row["thermal"],wrong_path)])
        ids, splats, position = project(model,row)
        rgb = _rgb_sh(model,ids,position)
        ir = np.maximum(0,.5+C0*model["thermal_dc"][ids,0])
        colors = np.column_stack((rgb,ir,ir))
        image, _ = blend(splats,colors,np.zeros(9,np.float32),HEIGHT,WIDTH)
        b,h,stats = center_grad(splats,colors,image,target)
        if not np.isfinite([stats["forward_max_abs_difference"],stats["forward_rms_difference"]]).all():
            raise ArithmeticError("Nonfinite gradient backend forward replay")
        rgb_support, mixed_support = accumulate(totals,ids,center_jacobian(model,ids,row),b,h)
        inputs.append(dict(row=i,camera=camera,original_frame=frame,wrong_frame=(frame+368)%736,
                           rgb=row["rgb"],thermal=row["thermal"],wrong_thermal=wrong_path,projected=len(ids),
                           positive_curvature_rgb=rgb_support,positive_curvature_mixed=mixed_support,backend=stats))
        if (i+1)%16 == 0 or i+1 == len(pairs):
            print(f"{split} {i+1}/{len(pairs)} training views, {time.monotonic()-started:.1f}s",flush=True)
    if len(images) != 2*len(pairs):
        raise ValueError("Incomplete optimization image identities")
    fit_seconds = time.monotonic()-started
    weights_dir.mkdir(parents=True,exist_ok=True)
    report.parent.mkdir(parents=True,exist_ok=True)
    summaries, hashes = {}, {}
    with tempfile.TemporaryDirectory(prefix="center-fit-",dir=weights_dir) as tmp:
        stage = Path(tmp)
        for arm in ARMS:
            delta, summaries[arm] = solve_arm(totals,arm)
            file = stage/f"{arm}.npz"
            np.savez_compressed(file,delta_means=delta)
            hashes[arm] = sha(file)
        if any(sha(p)!=d for p,d in bindings.items()):
            raise ValueError("Bound source changed during center fit")
        for arm in ARMS:
            (stage/f"{arm}.npz").rename(weights_dir/f"{arm}.npz")
    result = dict(status="complete",split=split,checkpoint_path=checkpoint["path"],checkpoint_sha256=checkpoint["sha256"],
                  manifest_path=str(manifest),manifest_sha256=bindings[str(manifest)],optimization_views=len(pairs),
                  optimization_epochs=1,arms=ARMS,point_count=n,weights_dir=str(weights_dir.resolve()),weights_sha256=hashes,
                  inputs=inputs,training_image_sha256=images,source_sha256=bindings,started_utc=utc,pid=os.getpid(),
                  seconds=time.monotonic()-started,seconds_through_last_view=fit_seconds,step_summary=summaries,
                  update_field="means [N,3], additive float32 delta_means",numpy=np.__version__,threads=1,
                  local_derivative="screen-center only, fixed conic/color/order/support; full rendering uses moved 4D centers",
                  modality_weight=IR_WEIGHT,step_multiplier=STEP,trust_radius_px=TRUST,
                  damping="0.05 * trace(H)/3 + 0.001",
                  max_replayed_forward_error=max(row["backend"]["forward_max_abs_difference"] for row in inputs),
                  accumulator_bytes=sum(a.nbytes for a in totals))
    with report.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(f"Saved {len(ARMS)} center updates for {split} in {result['seconds']:.1f}s",flush=True)


def self_check():
    rng = np.random.default_rng(20261118)
    n = 11
    ids = np.arange(n)
    model = dict(means=rng.uniform(.3,2,(n,3)).astype(np.float32),velocity=rng.uniform(-.1,.1,(n,3)).astype(np.float32),
                 means_t=rng.uniform(0,1,n).astype(np.float32))
    angle = .23
    pose = np.eye(4)
    pose[:3,:3] = [[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
    pose[:3,3] = [.1,-.2,-2.]
    totals = accumulators(n)
    expected = {arm:[np.zeros((n,3)),np.zeros((n,3,3)),np.zeros(n)] for arm in ARMS}
    for t in (0.,.72):
        row = dict(timestamp=t,focal=450.,c2w=pose)
        j = center_jacobian(model,ids,row)
        xyz = (model["means"] + (np.float32(t)-model["means_t"])[:,None]*model["velocity"]).astype(np.float64)
        def pinhole(x):
            cam = (x-pose[:3,3])@pose[:3,:3]
            return 450.*cam[:,:2]/cam[:,2:3]
        for axis,unit in enumerate(np.eye(3)):
            fd = (pinhole(xyz+1e-5*unit)-pinhole(xyz-1e-5*unit))/2e-5
            np.testing.assert_allclose(j[:,:,axis],fd,rtol=1e-6,atol=1e-4)
        deriv = rng.normal(size=(n,3,3,2))
        deriv[:,2] = deriv[:,1]
        deriv[-1] = 0
        deriv[0,0] = 0
        target = 10*rng.normal(size=(n,3,3))
        b = np.einsum("ngci,ngc->ngi",deriv,target)
        matrix = np.einsum("ngci,ngcj->ngij",deriv,deriv)
        h = matrix[:,:,[0,0,1],[0,1,1]]
        accumulate(totals,ids,j,b,h)
        for arm,(rb,rh,rmax) in expected.items():
            mixed = arm != "rgb_only"
            jac = deriv @ j[:,None,:,:]
            rb += np.einsum("nci,nc->ni",jac[:,0],target[:,0])
            rh += jac[:,0].transpose(0,2,1) @ jac[:,0]
            if mixed:
                rh += IR_WEIGHT*(jac[:,1].transpose(0,2,1)@jac[:,1])
            if arm in ("candidate","wrongtime"):
                idx = 1 if arm=="candidate" else 2
                rb += IR_WEIGHT*np.einsum("nci,nc->ni",jac[:,idx],target[:,idx])
            supported = np.any(deriv[:,0]!=0,axis=(1,2)) | (mixed & np.any(deriv[:,1]!=0,axis=(1,2)))
            np.maximum(rmax,np.where(supported,np.linalg.norm(j,axis=(1,2)),0),out=rmax)
    for arm,(rb,rh,rmax) in expected.items():
        damp = .001 + .05*np.trace(rh,axis1=1,axis2=2)/3
        raw = STEP*np.linalg.solve(rh+damp[:,None,None]*np.eye(3),rb[:,:,None])[:,:,0]
        ref = raw*(TRUST/np.maximum(TRUST,np.linalg.norm(raw,axis=1)*rmax))[:,None]
        delta, rec = solve_arm(totals,arm)
        np.testing.assert_allclose(delta,ref,rtol=2e-6,atol=1e-10)
        assert rec["max_stored_bound_px"]<=TRUST and not delta[-1].any() and rec["step_limited_points"]>0
    # The true color center-gradient interface must drive an isolated displaced
    # feature towards the target for positive J^T(Y-I), with raw forward values.
    splat = np.array([[5.5,5.5,.3,0,.4,.75]],np.float32)
    moved = splat.copy()
    moved[:,0] += .1
    color = np.array([[2,.2,.7, .4,.8,.1, .4,.8,.1]],np.float32)
    bg = np.zeros(9,np.float32)
    image,_ = blend(splat,color,bg,11,11)
    target,_ = blend(moved,color,bg,11,11)
    assert image.max()>1
    b,h,_ = center_grad(splat,color,image,target)
    tiny = accumulators(1)
    accumulate(tiny,np.array([0]),np.array([[[30,0,0],[0,30,0]]]),b,h)
    d,_ = solve_arm(tiny,"candidate")
    assert 0 < 30*d[0,0] < .1
    moved[:,0] = splat[:,0]+30*d[0,0]
    new,_ = blend(moved,color,bg,11,11)
    assert np.sum((target-new)**2) < np.sum((target-image)**2)
    print(json.dumps(dict(passed=True,synthetic_multiview=True,on_screen_step_px=float(30*d[0,0]),
                          real_images_read=0,parameter_images_read=0)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",choices=("seed0","seed1","official"))
    mode.add_argument("--self-check",action="store_true")
    cli.add_argument("--weights-dir",type=Path)
    cli.add_argument("--report",type=Path)
    args = cli.parse_args()
    if args.self_check:
        self_check()
    else:
        fit(args.split,args.weights_dir or ROOT/"artifacts/gaussian_center_update"/args.split,
            args.report or ROOT/"reports/gaussian_center_update_20261118"/args.split/"training.json")
