"""A compact trajectory-conditioned dynamic radiance field to complement a frozen 4DGS render."""
import os
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from reports.dynamic_foreground_20261208.transport.transport import Camera, project, warp

cv2.setNumThreads(1)
SIZE = (320,240)
GRID = np.stack(np.meshgrid(np.arange(320),np.arange(240)),axis=-1).astype("f4")
CENTER = np.array([160.,120.],dtype="f4")


def coefficients(rgb):
    """Approximate the full-resolution image in a half-resolution cubic basis."""
    target = rgb.astype("f4")
    small = cv2.resize(target,(160,120),interpolation=cv2.INTER_AREA)
    for _ in range(2):
        restored = cv2.resize(small,SIZE,interpolation=cv2.INTER_CUBIC)
        small += .8*cv2.resize(target-restored,(160,120),interpolation=cv2.INTER_AREA)
    return np.rint(small).clip(0,255).astype("u1")


def fit_flow(first, second):
    a,b = [cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY) for rgb in (first,second)]
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    estimator.setFinestScale(0)
    out = []
    for f,s in ((a,b),(b,a)):
        flow = estimator.calc(f,s,None)
        coarse = cv2.resize(flow,(80,60),interpolation=cv2.INTER_AREA)
        out.append(np.rint(coarse*8).clip(-32767,32767).astype("i2"))
    return np.stack(out)


def interp_camera(a,b,f):
    h = np.eye(4,dtype="f4")
    rot = Rotation.from_matrix(a.pose[:3,:3].T @ b.pose[:3,:3]).as_rotvec()
    h[:3,:3] = a.pose[:3,:3] @ Rotation.from_rotvec(f*rot).as_matrix()
    h[:3,3] = (1-f)*a.pose[:3,3]+f*b.pose[:3,3]
    return Camera(h,(1-f)*a.focal+f*b.focal,(1-f)*a.t+f*b.t)


def pose_distance(cloud, query, nominal):
    xy,z = project(cloud,query,CENTER)
    uv,depth = project(cloud,nominal,CENTER)
    keep = ((z>.2)&(depth>.2)&(xy[:,0]>0)&(xy[:,0]<320)&(xy[:,1]>0)&(xy[:,1]<240))
    if keep.sum()<12:
        return np.inf
    return float(np.median(np.linalg.norm((xy-uv)[keep],axis=1)))


def partial_map(pair, phase):
    forward = cv2.resize(pair[0].astype("f4")/8,SIZE,interpolation=cv2.INTER_LINEAR)
    backward = cv2.resize(pair[1].astype("f4")/8,SIZE,interpolation=cv2.INTER_LINEAR)
    mapping = GRID.copy()
    for _ in range(3):
        mapping = GRID - phase*warp(forward,mapping)
    motion = warp(forward,mapping)
    end = mapping+motion
    fb = np.linalg.norm(motion+warp(backward,end),axis=2)
    valid = ((mapping[:,:,0]>=0)&(mapping[:,:,0]<320)&(mapping[:,:,1]>=0)&(mapping[:,:,1]<240))
    return mapping,valid * np.exp(-np.minimum(fb,15)/2.)


def radiance(a,b,pair,phase):
    # Sample the learned color basis directly at the inverse moving coordinate.
    m1,w1 = partial_map(pair,phase)
    m2,w2 = partial_map(pair[::-1],1-phase)
    def cubic(coefs,m):
        sample = (m+.5)/2-.5
        return cv2.remap(coefs.astype("f4"),sample,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    first,second = cubic(a,m1),cubic(b,m2)
    left,right = (1-phase)*(.03+w1),phase*(.03+w2)
    value = (first*left[:,:,None]+second*right[:,:,None])/(left+right)[:,:,None]
    difference = np.abs(first-second).mean(2)
    reliability = np.exp(-difference/40.) * (.4+.6*((1-phase)*w1+phase*w2))
    return value,reliability


def basis(rgb):
    rgb = rgb.astype("f4")
    mid = cv2.GaussianBlur(rgb,(0,0),.85)
    low = cv2.GaussianBlur(rgb,(0,0),3)
    return [low,mid-low,rgb-mid]


def design(native, field, confidence):
    # A separate coefficient for low/high temporal consistency in each spatial band.
    return np.stack([d*g[:,:,None] for n,f in zip(basis(native),basis(field))
                     for d in [f-n] for g in (confidence,1-confidence)],axis=-1)


def choose(tracks, cameras, query, cloud):
    choices = []
    for ids in tracks:
        times = [cameras[int(i)].t for i in ids]
        j = int(np.clip(np.searchsorted(times,query.t)-1,0,len(ids)-2))
        ia,ib = (int(i) for i in ids[j:j+2])
        a,b = cameras[ia],cameras[ib]
        if min(abs(a.t-query.t),abs(b.t-query.t)) < 1e-9:
            continue
        phase = float(np.clip((query.t-a.t)/(b.t-a.t),0,1))
        nominal = interp_camera(a,b,phase)
        distance = pose_distance(cloud,query,nominal)
        extra = abs(query.t-nominal.t)/(b.t-a.t)
        choices.append((distance+8*extra,ia,ib,phase))
    return min(choices) if choices else (np.inf,0,0,0.)
