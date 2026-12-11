"""CPU RGB forward for the registered 30k DTG HairDryerDark model.

Centers in scene["means"] are canonical and may be replaced before each GN pass.
The two embedding networks and both thermal-to-geometry branches remain frozen.
"""
import argparse
import io
import json
import os
from pathlib import Path
import time
import zipfile

for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from plyfile import PlyData
from build_gaussian_cpu_blend import sha
from gaussian_cpu_geometry import _MetadataReader
from gaussian_cpu_render import ROOT, WIDTH, HEIGHT, _rgb_sh, compare_native

DTG = ROOT.parent/"DTG/output/hairdryer_dark_30k_s0"
MODEL = DTG/"point_cloud/iteration_30000"
MANIFEST = ROOT.parent/"FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"
PLY_SHA = "1d546f040c6c8681a887191a2e25d5521c7351f5427ab96ead5889bae038b925"
DEFORM_SHA = "f605bdd9b6b77d671d7a2eaec894a3fdf6a4249c476946726719d670a97bde52"
OUT = ROOT/"reports/dtg_polish_20261123"


def weights(path, expected_sha=DEFORM_SHA):
    if sha(path) != expected_sha:
        raise ValueError("Unexpected native deformation network")
    with zipfile.ZipFile(path) as z:
        pkl, = [k for k in z.namelist() if k.endswith("/data.pkl")]
        prefix = pkl.rsplit("/",1)[0]
        info = _MetadataReader(io.BytesIO(z.read(pkl))).load()
        arrays = {}
        for k,v in info.items():
            a = np.frombuffer(z.read(f"{prefix}/data/{v.storage[0]}"),np.float32)
            if v.offset or len(a) != np.prod(v.shape):
                raise ValueError(f"Unexpected tensor layout: {k}")
            arrays[k] = a.reshape(v.shape)
    if np.any(arrays["offsets"] != 0):
        raise ValueError("Training and inference require distinct time offsets for this network")
    return arrays


def load_scene(ply_path=None, *, deformation_sha=DEFORM_SHA, expected_routes=(30606,27281),
               temporal_levels=(74,370)):
    path = Path(ply_path) if ply_path is not None else MODEL/"point_cloud.ply"
    if ply_path is None and sha(path)!=PLY_SHA:
        raise ValueError("Original centers do not match official PLY")
    data = PlyData.read(path)["vertex"].data
    cols = lambda names: np.ascontiguousarray(np.column_stack([data[n] for n in names]),np.float32)
    field = lambda k,n: cols([f"{k}_{i}" for i in range(n)])
    ids = np.flatnonzero(np.argmax(field("logit_modality",3),axis=1)!=2)
    if expected_routes is not None and (len(data),len(ids))!=expected_routes:
        raise ValueError("Unexpected DTG hard route counts")
    net = weights(path.parent/"deformation.pth", deformation_sha)
    coarse, fine = temporal_levels
    if not (1 < coarse <= fine) or net["weight"].shape != (fine,256):
        raise ValueError("Temporal embedding dimensions differ from the training configuration")
    head_inputs = {}
    for s in ("c","f"):
        for modality, embkey in ((1,"embedding"),(2,"thermal_embedding")):
            prefix = f"feature_out_{s}_{modality}.0"
            w = net[prefix+".weight"]
            head_inputs[s,modality] = field(embkey,32)[ids] @ w[:,256:].T + net[prefix+".bias"]
    xyz = cols(["x","y","z"])
    sh = np.concatenate((field("f_dc",3)[ids,None,:], field("f_rest",45)[ids].reshape(-1,3,15).transpose(0,2,1)),axis=1)
    return dict(means=xyz, ids=ids, scale=field("scale",3)[ids], rotation=field("rot",4)[ids],
                opacity=field("opacity",1)[ids], sh=sh, net=net, head_inputs=head_inputs,
                temporal_levels=temporal_levels)


def temporal(embed,t,count):
    # Sample the learned grid after the native align_corners=True resize.
    def row(i):
        u = np.float32(i)*np.float32((len(embed)-1)/(count-1))
        lo = int(np.floor(u))
        return embed[lo]+(embed[min(lo+1,len(embed)-1)]-embed[lo])*(u-lo)
    u = np.float32(t)*np.float32(count-1)
    i = int(np.floor(u))
    return row(i)+(row(min(i+1,count-1))-row(i))*(u-i)


def deform(scene,t):
    w = scene["net"]
    xyz = scene["means"][scene["ids"]].copy()
    scale, rot, opacity, sh = (scene[key].copy() for key in ("scale","rotation","opacity","sh"))
    for s,count in zip(("c","f"),scene["temporal_levels"],strict=True):
        emb = temporal(w["weight"],t,count)
        for mod in (1,2):
            v = scene["head_inputs"][s,mod] + (w[f"feature_out_{s}_{mod}.0.weight"][:,:256] @ emb)
            v = np.maximum(v,0)
            def head(name):
                prefix = f"{name}_deform_{s}."
                u = np.maximum(v @ w[prefix+"1.weight"].T+w[prefix+"1.bias"],0)
                return u @ w[prefix+"3.weight"].T + w[prefix+"3.bias"]
            xyz += head("pos")
            scale += head("scales")
            rot += head("rotations")
            if mod==1:
                opacity += head("opacity")
                sh += head("rgb").reshape(-1,16,3)
    # The native sigmoid underflows to zero for strongly suppressed points.
    with np.errstate(over="ignore"):
        amplitude=1/(1+np.exp(-opacity[:,0]))
    return xyz,np.exp(scale),rot/np.linalg.norm(rot,axis=1,keepdims=True),amplitude,sh


def project_scene(scene,row):
    xyz,scales,rot,op,sh = deform(scene,np.float32(row["timestamp"]))
    pose = np.asarray(row["c2w"],np.float64)
    R = pose[:3,:3].T.astype(np.float32)
    trans = (-pose[:3,:3].T@pose[:3,3]).astype(np.float32)
    cam = xyz@R.T+trans
    live = np.flatnonzero((cam[:,2]>.2)&(op>=1/255))
    camera=cam[live]
    z=camera[:,2]
    focal=np.float32(row["focal"])
    size=np.array([WIDTH,HEIGHT],np.float32)
    xy=camera[:,:2]/z[:,None]
    center=camera[:,:2]*(focal/(z+1e-7))[:,None]+size*.5
    clipped=np.clip(xy,-.65*size/focal,.65*size/focal)
    j=(focal/z)[:,None,None]
    # Match the FasterGS normal equations: the native camera-space center is
    # FP32 and its unclamped perspective Jacobian is evaluated in FP64.
    cp=camera.astype(np.float64)
    proj=(float(focal)/cp[:,2])[:,None,None]*(R[None,:2,:]-(cp[:,:2]/cp[:,2:])[:,:,None]*R[None,2:3])
    jc=j*(R[None,:2,:]-clipped[:,:,None]*R[None,2:3])
    r,x,y,q=rot[live].T
    rotation=np.stack((1-2*(y*y+q*q),2*(x*y-r*q),2*(x*q+r*y),
                       2*(x*y+r*q),1-2*(x*x+q*q),2*(y*q-r*x),
                       2*(x*q-r*y),2*(y*q+r*x),1-2*(x*x+y*y)),axis=1).reshape(-1,3,3)
    factors=(jc @ rotation)*scales[live,None,:]
    a=np.sum(factors[:,0]**2,axis=1)+.3
    b=np.sum(factors[:,0]*factors[:,1],axis=1)
    c=np.sum(factors[:,1]**2,axis=1)+.3
    det=a*c-b*b
    mid=(a+c)*.5
    radius=np.ceil(3*np.sqrt(mid+np.sqrt(np.maximum(.1,mid*mid-det))))
    cuda_center=center-.5
    lo=np.clip(np.trunc((cuda_center-radius[:,None])/16),0,[WIDTH//16,HEIGHT//16])
    hi=np.clip(np.trunc((cuda_center+radius[:,None]+15)/16),0,[WIDTH//16,HEIGHT//16])
    take=np.flatnonzero((det>0)&(hi>lo).all(axis=1))
    order=take[np.argsort(z[take],kind="stable")]
    ids=live[order]
    qdet=det[order]
    splats=np.ascontiguousarray(np.column_stack((cuda_center[order],c[order]/qdet,-b[order]/qdet,
                                                 a[order]/qdet,op[ids],lo[order],hi[order])),np.float32)
    rgb=_rgb_sh(dict(means=xyz,sh0=sh[:,:1,:],shrest=sh[:,1:,:],sh_degree=3),ids,pose[:3,3].astype(np.float32))
    return scene["ids"][ids],splats,rgb,proj[order]


def render_scene(scene,row):
    from dtg_polish_raster import render
    _,splats,rgb,_=project_scene(scene,row)
    return render(splats,rgb)


def calibrate(indices):
    scene=load_scene()
    manifest=json.loads(MANIFEST.read_bytes())
    native=DTG/"test/ours_30000/test_rgb/renders"
    start=time.monotonic()
    results=[]
    for i in indices:
        rgb=render_scene(scene,manifest["test"][i])
        results.append(dict(index=i,**compare_native(rgb,native/f"{i:05d}.png")))
        if len(results)%64==0 or len(indices)<10: print(i,results[-1],flush=True)
    rec=dict(frames=results,passed=all(row["passed"] for row in results),count=len(results),seconds=time.monotonic()-start,
             manifest_sha256=sha(MANIFEST),base_sha256=PLY_SHA,deformation_sha256=DEFORM_SHA,
             forward_sha256=sha(Path(__file__)),native=str(native))
    OUT.mkdir(parents=True,exist_ok=True)
    name="baseline_calibration.json" if len(results)==736 else "sample_calibration.json"
    (OUT/name).write_text(json.dumps(rec,indent=2)+"\n",encoding="utf8")
    print(name, rec["count"],rec["passed"],rec["seconds"],flush=True)
    return not rec["passed"]


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--all",action="store_true")
    args=ap.parse_args()
    raise SystemExit(calibrate(range(736) if args.all else [0,1,184,553,735]))
