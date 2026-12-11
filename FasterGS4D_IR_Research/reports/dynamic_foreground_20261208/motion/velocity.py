"""Initialize 4D Gaussian velocities from motion beyond calibrated camera reprojection."""
import argparse
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "2"
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"native"))
from seed_cloud import ROOT, camera, destination, digest, save_json


def project(world, row):
    k, c = camera(row)
    cam = (world - c[:3, 3]) @ c[:3, :3]
    uv = cam @ k.T
    return (uv[:, :2] / np.maximum(uv[:, 2:], .01)).astype(np.float32), cam[:,2]


def inside(uv, margin):
    return (uv[:,0] >= margin) & (uv[:,0] < 320-margin) & (uv[:,1] >= margin) & (uv[:,1] < 240-margin)


def track(gray, other, xy, static_prediction):
    """Bidirectionally checked image correspondences with static camera compensation as LK's start."""
    a, init = xy[:,None,:].copy(), static_prediction[:,None,:].copy()
    settings = dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.02),
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
    forward, ok, err = cv2.calcOpticalFlowPyrLK(gray,other,a,init,**settings)
    reverse, ok2, _ = cv2.calcOpticalFlowPyrLK(other,gray,forward,a.copy(),**settings)
    out = forward[:,0]
    valid = ok[:,0].astype(bool) & ok2[:,0].astype(bool) & (err[:,0]<23) & inside(out,5) & inside(xy,5)
    valid &= np.linalg.norm(reverse[:,0]-xy,axis=1)<.65
    return out, valid


def fit_velocity(i, pos, rows, gray):
    row = rows[i]
    anchor, _ = project(pos,row)
    estimates, support, shifts = [], [], []
    for j in (i-2,i+2):
        if not 0 <= j < len(rows):
            continue
        assert ("_left_" in row["rgb"].lower()) == ("_left_" in rows[j]["rgb"].lower())
        projected, z = project(pos,rows[j])
        tracking, valid = track(gray(i),gray(j),anchor,projected)
        delta = tracking-projected
        dt = rows[j]["timestamp"]-row["timestamp"]
        k,c = camera(rows[j])
        in_plane = delta * (z[:,None]/np.diag(k)[:2])
        velocity = in_plane @ c[:3,:2].T / dt
        length = np.linalg.norm(delta,axis=1)
        valid &= (length < 12) & inside(projected,2)
        estimates.append(velocity)
        shifts.append(delta * np.sign(dt))
        support.append(valid)
    mask = np.stack(support)
    number = np.maximum(1, mask.sum(axis=0))
    v = (np.stack(estimates)*mask[:,:,None]).sum(axis=0)/number[:,None]
    avg = (np.stack(shifts)*mask[:,:,None]).sum(axis=0)/number[:,None]
    accepted = (mask.sum(axis=0)==len(estimates)) & (np.linalg.norm(avg,axis=1)>.55)
    if len(estimates)==2:
        err = np.linalg.norm(shifts[0]-shifts[1],axis=1)
        accepted &= err < .9 + .7*np.linalg.norm(avg,axis=1)
    # Shrink low-confidence depth/velocity estimates towards the stationary prior.
    return np.where(accepted[:,None], .85*v, 0), accepted


def bases():
    terms = []
    for a,b,c,d in np.eye(4):
        left = np.array([[a,-b,-c,-d],[b,a,-d,c],[c,d,a,-b],[d,-c,b,a]])
        for p,q,r,s in np.eye(4):
            right = np.array([[p,-q,-r,-s],[q,p,s,-r],[r,-s,p,q],[s,r,-q,p]])
            terms.append(left@right)
    return np.asarray(terms).reshape(4,4,4,4)


def decompose(velocity, spatial_sigma, temporal_sigma):
    """Joint covariance with conditioned spatial variance s²I, time variance t² and slope velocity."""
    v = velocity.astype(np.float64)
    s,t = spatial_sigma.astype(np.float64),temporal_sigma.astype(np.float64)
    cov = np.zeros((len(v),4,4))
    cov[:,:3,:3] = np.eye(3)[None,:,:]*s[:,None,None]**2
    cov[:,3,3] = t**2
    cov[:,:3,:3] += v[:,:,None]*v[:,None,:]*t[:,None,None]**2
    cov[:,:3,3] = cov[:,3,:3] = v*t[:,None]**2
    eigen, r = np.linalg.eigh(cov)
    assert np.min(eigen)>0
    r[:,:,0] *= np.linalg.det(r)[:,None]
    # Left/right quaternion products form an orthogonal 16-matrix basis.
    # In this basis a rotation's 4x4 coefficient matrix is exactly left ⊗ right.
    b = bases()
    coef = np.einsum("nxy,ijxy->nij", r,b)/4
    pivot = np.argmax(np.square(coef).sum(axis=2),axis=1)
    right = coef[np.arange(len(v)),pivot].copy()
    right /= np.linalg.norm(right,axis=1,keepdims=True)
    left = np.einsum("nab,nb->na",coef,right)
    reconstruction = np.einsum("na,nb,abij->nij",left,right,b,optimize=True)
    assert np.max(np.abs(r-reconstruction)) < 1e-9
    scales = np.sqrt(eigen)
    zero = np.all(v==0,axis=1)
    left[zero] = right[zero] = np.array([1.,0,0,0])
    scales[zero,:3] = s[zero,None]
    scales[zero,3] = t[zero]
    return tuple(a.astype(np.float32) for a in (scales,left,right))


def native_verify(v, s, t, scales, lq, rq):
    """Validate the fitted coefficients against the independent native covariance row algebra."""
    import torch
    torch.set_num_threads(2)
    path = ROOT/"src/Methods/FasterGS4D/ConditionalSH.py"
    spec = importlib.util.spec_from_file_location("native_conditional_sh",path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sf, left, right = map(torch.from_numpy, (scales,lq,rq))
    log = sf.log()
    with torch.no_grad():
        native = mod._conditional_position(torch.zeros((len(v),3)),torch.zeros((len(v),1)),
                      log[:,:3],log[:,3:],left,right,torch.tensor(1.)).numpy()
    r = np.einsum("na,nb,abij->nij",lq,rq,bases().astype(np.float32),optimize=True).astype(np.float64)
    cov = (r*np.square(scales.astype(np.float64))[:,None,:]) @ r.transpose(0,2,1)
    cond = cov[:,:3,:3] - cov[:,:3,3:] @ cov[:,3:,:3] / cov[:,3:,3:]
    v_err = float(np.max(np.abs(native-v)))
    t_err = float(np.max(np.abs(np.sqrt(cov[:,3,3])/t-1)))
    s_err = float(np.max(np.abs(cond/s[:,None,None]**2-np.eye(3))))
    assert v_err < .01 and t_err < .001 and s_err < .005
    return dict(native_conditional_velocity_max_abs=v_err, temporal_sigma_max_relative=t_err,
                conditional_spatial_covariance_max_relative=s_err, independent_native_source_sha256=digest(path))


def pixel_accuracy(samples):
    vals = np.concatenate(samples)
    result={}
    for key,mask in (("all_reliable",np.ones(len(vals),dtype=bool)),("assigned_velocity",vals[:,0]>0),
                     ("static_projection_error_above_2px",vals[:,1]>2)):
        a=vals[mask,1:]
        if len(a):
            result[key]=dict(tracks=len(a), static_mean_px=float(a[:,0].mean()),
                        moving_mean_px=float(a[:,1].mean()),static_median_px=float(np.median(a[:,0])),
                        moving_median_px=float(np.median(a[:,1])),moving_better_fraction=float((a[:,1]<a[:,0]).mean()))
    return result


def prepare(scene):
    cv2.setNumThreads(3)
    started=time.monotonic()
    data=ROOT/".runtime/dtg_cross_scene"/scene/"faster"
    rows=json.loads((data/"alignment.json").read_bytes())["train"]
    geom=ROOT/"reports/dtg_cross_scene/geometry"/scene
    hashes=json.loads((geom/"aligned_png_sha256.json").read_bytes())
    opened = set()
    @lru_cache(maxsize=16)
    def gray(i):
        path=data/"rgb"/rows[i]["rgb"]
        assert digest(path)==hashes["rgb/"+path.name]
        opened.add(i)
        return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    with np.load(destination(scene)) as cloud:
        xyz, times, s, t = (cloud[k].copy() for k in ("xyz","timestamp","sigma_xyz","sigma_time"))
    original = json.loads((HERE.parent/"native"/scene/"cloud.json").read_bytes())
    assert digest(destination(scene)) == original["cloud_sha256"]
    velocities=np.zeros_like(xyz)
    samples=[]
    for anchor in original["frames"]:
        i=anchor["index"]
        chosen=np.isclose(times,rows[i]["timestamp"],rtol=0,atol=1e-7)
        assert int(chosen.sum())==anchor["seeds"]
        pos=xyz[chosen]
        v,assigned=fit_velocity(i,pos,rows,gray)
        velocities[chosen]=v
        xy,_=project(pos,rows[i])
        for j in (i-6,i+6):
            if not 0 <= j < len(rows):
                continue
            static,_=project(pos,rows[j])
            gt,good=track(gray(i),gray(j),xy,static)
            moving,_=project(pos+v*(rows[j]["timestamp"]-rows[i]["timestamp"]),rows[j])
            good &= inside(static,2)&inside(moving,2)
            samples.append(np.column_stack([assigned,np.linalg.norm(gt-static,axis=1),np.linalg.norm(gt-moving,axis=1)])[good])
    scaled,left,right=decompose(velocities,s,t)
    check=native_verify(velocities,s,t,scaled,left,right)
    art=ROOT/"artifacts/dynamic_foreground_20261208/motion"/scene/"motion.npz"
    art.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(art, velocity=velocities, scales4d=scaled, left=left, right=right)
    result=dict(scene=scene, native_stereo_cloud_sha256=original["cloud_sha256"], motion_sha256=digest(art),
                generator_sha256=digest(Path(__file__)), points=len(xyz), nonzero_velocity=int(np.any(velocities!=0,axis=1).sum()),
                train_only=True,fit_lag=[-2,2], independent_training_frame_check_lag=[-6,6], train_rgb_opened=len(opened),
                test_pixels_read=0, track_errors=pixel_accuracy(samples), numeric_checks=check, seconds=time.monotonic()-started)
    save_json(HERE/scene/"geometry_check.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    prepare(parser.parse_args().scene)
