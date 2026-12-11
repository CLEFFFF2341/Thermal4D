"""Measure incremental train-only thermal information about difficult RGB reconstruction times."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from plyfile import PlyData
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from deployment.render_temporal_fusion import read,write,digest
from reports.pourhotwater_training_controls.verification import audit
from reports.pourhotwater_rgb_repair.compare import geometry_error
from reports.dynamic_foreground_20261208.native.seed_cloud import camera


def project(xyz,row):
    k,c=camera(row)
    q=(xyz-c[:3,3])@c[:3,:3]@k.T
    pix=q[:,:2]/np.maximum(.01,q[:,2:])
    ok=(q[:,2]>.2)&(pix[:,0]>4)&(pix[:,0]<316)&(pix[:,1]>4)&(pix[:,1]<236)
    return pix,ok


def change_summary(delta,valid,dark):
    a=delta[valid]
    d=delta[valid&dark]
    if len(d)<32:
        d=a
    return [float(a.mean()),float(np.quantile(a,.9)),float(d.mean()),float(np.quantile(d,.9))]


def regress(x,y,mask):
    train,hold=x[mask],x[~mask]
    mu,std=train.mean(axis=0),train.std(axis=0).clip(1e-8)
    train,hold=(train-mu)/std,(hold-mu)/std
    mean=y[mask].mean()
    coef=np.linalg.solve(train.T@train+5*np.eye(x.shape[1]),train.T@(y[mask]-mean))
    return mean+hold@coef


def examine(scene):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if scene=="PourHotWater":
        spec=read(HERE.parent/"transport/variants/pour0/binding.json")
        data=Path(spec["frame_root"])
        directory=Path(spec["files"]["alignment"]["path"]).parent
        hashes=read(spec["files"]["image_hashes"]["path"])
        source=Path(spec["files"]["faster_train"]["path"])
        expected=spec["files"]["faster_train"]["sha256"]
    else:
        geo=HERE.parents[1]/"dtg_cross_scene/geometry"/scene
        directory=data=Path(read(geo/"ready.json")["faster_dataset"])
        hashes=read(geo/"aligned_png_sha256.json")
        record=read(HERE.parents[1]/"dtg_cross_scene"/scene/"faster/render_base.json")["predictions"]["train"]
        source,expected=ROOT/record["path"],record["sha256"]
    assert digest(source)==expected
    rows=read(directory/"alignment.json")["train"]
    p=PlyData.read(directory/"points3d.ply")["vertex"]
    vertices=np.stack([p[k] for k in "xyz"],axis=1)
    projected=[project(vertices,r) for r in rows]
    @lru_cache(16)
    def load(i,band):
        key=band+"/"+rows[i][band]
        path=data/key
        assert digest(path)==hashes[key]
        value=cv2.imread(str(path),cv2.IMREAD_COLOR)
        return cv2.cvtColor(value,cv2.COLOR_BGR2RGB)
    region=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    feats,y=[],[]
    interior=np.zeros((240,320),dtype=np.uint8)
    interior[3:-3,3:-3]=1
    with ZipFile(source) as archive:
        for i,row in enumerate(rows):
            a,ok=projected[i]
            rgb,ir=load(i,"rgb"),load(i,"thermal")
            masks=region(rgb.astype("f4")/255,ir.astype("f4")/255)
            edge=masks["dark_thermal_structure"]
            x,yedge=edge[:,1:]&edge[:,:-1],edge[1:]&edge[:-1]
            n=3*int(x.sum()+yedge.sum())
            native=cv2.imdecode(np.frombuffer(archive.read(f"{i:05d}.png"),"u1"),cv2.IMREAD_COLOR)[...,::-1]
            target=geometry_error(rgb,native,x,yedge)["gradient_sum_u8"]/(255*n) if n else np.nan
            records=[]
            for j in (i-2,i+2):
                if not 0<=j<len(rows):
                    continue
                assert ("_left_" in row["rgb"].lower())==("_left_" in rows[j]["rgb"].lower())
                b,ok2=projected[j]
                both=ok&ok2
                mat,inliers=cv2.findHomography(b[both],a[both],cv2.RANSAC,2.0)
                assert mat is not None and inliers.sum()>=12
                coverage=cv2.warpPerspective(interior.astype("f4"),mat,(320,240))>.999
                valid=coverage&(interior>0)
                values=[]
                for band,image in (("rgb",rgb),("thermal",ir)):
                    previous=cv2.GaussianBlur(load(j,band).astype("f4"),(5,5),1)
                    corrected=cv2.warpPerspective(previous,mat,(320,240))
                    difference=np.abs(corrected-cv2.GaussianBlur(image.astype("f4"),(5,5),1)).mean(axis=2)
                    values.extend(change_summary(difference,valid,masks["dark"]))
                records.append(values)
            feats.append([float("_left_" in row["rgb"].lower()),float(masks["dark"].mean()),*np.mean(records,axis=0)])
            y.append(target)
    feat=np.asarray(feats)
    y=np.asarray(y)
    finite=np.isfinite(y)
    fold=(np.arange(len(y))//76)%2
    answer={}
    for mode,xvar in (("rgb",feat[:,:6]),("rgb_ir",feat)):
        preds=np.full(len(y),np.nan)
        errors=[]
        for h in (0,1):
            subset=finite&(fold!=h)
            predictions=regress(xvar[finite],y[finite],subset[finite])
            test=finite&(fold==h)
            preds[test]=predictions
            errors.append(float(np.abs(predictions-y[test]).mean()))
        answer[mode]=dict(heldout_train_mae=errors,rank_correlation=float(spearmanr(preds[finite],y[finite]).statistic))
    relative=1-np.asarray(answer["rgb_ir"]["heldout_train_mae"])/np.asarray(answer["rgb"]["heldout_train_mae"])
    passes=bool(np.all(relative>=.03) and answer["rgb_ir"]["rank_correlation"]>answer["rgb"]["rank_correlation"])
    write(HERE/f"{scene}.json",dict(scene=scene,source="training RGB/IR, corrected training geometry and archived Faster training predictions",
        training_views=len(rows),valid_edge_labels=int(finite.sum()),test_images_read=0,partial_source_sha256=expected,
        study=answer,relative_mae_improvement=relative.tolist(),meets_predeclared_test=passes))
    print(scene,relative,passes,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenes",nargs="+")
    for name in cli.parse_args().scenes:
        examine(name)
