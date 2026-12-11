"""Test temporal color models on independently tracked observations within the training split."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"motion"))
from velocity import project, track
from seed_cloud import ROOT, destination, digest, save_json


def sample(image, xy):
    return cv2.remap(image,xy[:,None,:],None,cv2.INTER_LINEAR)[:,0].astype(np.float32)


def evaluate(scene):
    data=ROOT/".runtime/dtg_cross_scene"/scene/"faster"
    rows=json.loads((data/"alignment.json").read_bytes())["train"]
    hashes=json.loads((ROOT/"reports/dtg_cross_scene/geometry"/scene/"aligned_png_sha256.json").read_bytes())
    @lru_cache(maxsize=16)
    def image(i):
        path=data/"rgb"/rows[i]["rgb"]
        assert digest(path)==hashes["rgb/"+path.name]
        rgb=cv2.imread(str(path))
        return rgb,cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    source=json.loads((HERE.parent/"native"/scene/"cloud.json").read_bytes())
    movement=json.loads((HERE.parent/"motion"/scene/"geometry_check.json").read_bytes())
    motion_path=ROOT/"artifacts/dynamic_foreground_20261208/motion"/scene/"motion.npz"
    assert digest(motion_path)==movement["motion_sha256"] and digest(destination(scene))==source["cloud_sha256"]
    with np.load(destination(scene)) as cloud, np.load(motion_path) as motion:
        xyz, ts = cloud["xyz"].copy(), cloud["timestamp"].copy()
        velocity=motion["velocity"].copy()
    cv2.setNumThreads(2)
    stats=[]
    for anchor in source["frames"]:
        i=anchor["index"]
        # A complete symmetric fit gives both models the same three color observations.
        if i<8 or i+8>=len(rows):
            continue
        selected=np.isclose(ts,rows[i]["timestamp"],atol=1e-7,rtol=0)
        pos,v=xyz[selected],velocity[selected]
        xy,_=project(pos,rows[i])
        rgb,gray=image(i)
        c0=sample(rgb,xy)
        def observe(lag):
            j=i+lag
            assert ("_left_" in rows[j]["rgb"].lower()) == ("_left_" in rows[i]["rgb"].lower())
            color,other=image(j)
            static,_=project(pos,rows[j])
            observed,ok=track(gray,other,xy,static)
            return sample(color,observed),ok
        cm, vm=observe(-8)
        cp, vp=observe(8)
        mean=(cm+c0+cp)/3
        slope=(cp-cm)/16
        changing=(v!=0).any(axis=1)
        for lag in (-6,-4,4,6):
            truth, reliable=observe(lag)
            valid=vm&vp&reliable
            estimate=(mean+lag*slope).clip(0,255)
            linear_between=c0+abs(lag)/8*((cp if lag>0 else cm)-c0)
            pred=[mean,estimate,c0,linear_between]
            metrics=[]
            for p in pred:
                e=p-truth
                metrics.extend([np.abs(e).mean(axis=1),np.square(e).mean(axis=1)])
            stats.append(np.column_stack([changing,np.full(len(valid),abs(lag)),*metrics])[valid])
    a=np.concatenate(stats)
    names=["fitted_constant","fitted_linear","center_color","piecewise_linear"]
    results={}
    for label,sel in (("all",np.ones(len(a),dtype=bool)),("assigned_motion",a[:,0]>0),
                      ("zero_motion",a[:,0]==0),("lag4",a[:,1]==4),("lag6",a[:,1]==6)):
        x=a[sel,2:]
        result={}
        for m,name in enumerate(names):
            mae,mse=x[:,2*m:2*m+2].mean(axis=0)
            result[name]=dict(mae_8bit=float(mae),mse_8bit=float(mse),patch_sample_psnr_db=float(10*np.log10(255**2/mse)))
        results[label]=dict(point_observations=len(x),models=result,
             fraction_linear_better_than_fitted_constant=float(np.mean(x[:,2]<x[:,0])))
    out=dict(scene=scene, train_split_only=True, fit_lags=[-8,0,8], evaluation_lags=[-6,-4,4,6],
             protocol="Train-only probe on fixed forward/backward-consistent same-camera LK trajectories from calibrated static projections. "
                      "Fitted constant and fitted linear share all three observations, with equal fitting weights. "
                      "The piecewise linear curve interpolates the same observations. The estimates use no evaluation-lag colors.",
             unit="Point-track RGB samples; these are not full-frame rendering PSNRs.",
             source_cloud_sha256=source["cloud_sha256"],source_motion_sha256=movement["motion_sha256"],
             script_sha256=digest(Path(__file__)),groups=results)
    save_json(HERE/scene/"train_tracks.json",out)
    print(scene,results["all"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    evaluate(cli.parse_args().scene)
