"""Calibrated CPU structure from motion from the official training RGB in PourHotWater."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/"data/generalization_20261124/PourHotWater"
WORK = ROOT/".runtime/pourhotwater_rgb_sfm"
WHEEL = ROOT/".runtime/rgb_pycolmap"
if os.name == "nt":
    dll = Path(sys.prefix)/"Library/bin"
    handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
sys.path.insert(0,str(WHEEL))
import cv2
import numpy as np
import pycolmap as p

cv2.setNumThreads(2)
p.logging.minloglevel=p.logging.WARNING
rows=json.loads((DATA/"alignment.json").read_bytes())["train"]
assert len(rows)==808 and all(r["timestamp"]==i/808 for i,r in enumerate(rows))
assert all(r["focal"]==rows[0]["focal"] for r in rows)
names=[r["rgb"] for r in rows]


def dirs(tag):
    root=WORK/tag
    db=root/"keyframes.db"
    images=root/"images"
    models=root/"models"
    for d in (root,images,models):
        d.mkdir(parents=True,exist_ok=True)
    return root,db,images,models


def extract(indices,db,images,root):
    for i in indices:
        path=images/names[i]
        if not path.exists():
            path.hardlink_to(DATA/"rgb"/names[i])
    Y,X=np.mgrid[:240,:320]
    # Outer static furniture / wall and the lower table. Most moving person pixels are in the centre.
    mask=(Y<.13*240)|((Y<.70*240)&((X<.24*320)|(X>.76*320)))|(Y>.78*240)
    mask_path=root/"background.png"
    cv2.imwrite(str(mask_path),mask.astype(np.uint8)*255)
    reader=p.ImageReaderOptions(camera_model="PINHOLE",camera_params=f'{rows[0]["focal"]},{rows[0]["focal"]},160,120',
                                camera_mask_path=mask_path)
    opts=p.FeatureExtractionOptions(num_threads=3,use_gpu=False)
    opts.sift.max_num_features=4096
    opts.sift.peak_threshold=.0033
    p.extract_features(db,images,[names[i] for i in indices],p.CameraMode.SINGLE,reader,opts,p.Device.cpu)


def run(tag,step):
    root,db,images,models=dirs(tag)
    keys=sorted(set([i for start in range(0,808,step) for i in (start,start+1) if i<808]+[806,807]))
    extract(keys,db,images,root)
    pairs=[(a,b) for k,a in enumerate(keys) for b in keys[k+1:]
           if b-a<=step*8 or ((a//step)%9==0 and (b//step)%9==0)]
    pair_file=root/"pairs.txt"
    pair_file.write_text("".join(f"{names[a]} {names[b]}\n" for a,b in pairs),encoding="utf8")
    matcher=p.FeatureMatchingOptions(num_threads=3,use_gpu=False)
    matcher.sift.max_ratio=.80
    verify=p.TwoViewGeometryOptions(min_num_inliers=14)
    verify.ransac.max_error=2.
    p.match_image_pairs(db,matcher,p.ImportedPairingOptions(match_list_path=pair_file),verify,p.Device.cpu)
    print(f"Calibrated mapper, {len(keys)} training views, {len(pairs)} pairs",flush=True)
    opts=p.IncrementalPipelineOptions(num_threads=3,random_seed=7123,max_num_models=4, min_model_size=12)
    opts.ba_refine_focal_length=False
    opts.ba_refine_extra_params=False
    opts.ba_use_gpu=False
    opts.ba_local_max_num_iterations=20
    opts.ba_global_max_num_iterations=35
    opts.ba_global_max_refinements=2
    opts.mapper.init_min_num_inliers=42
    opts.mapper.init_min_tri_angle=4.
    opts.mapper.init_max_error=2.
    opts.mapper.abs_pose_min_num_inliers=15
    opts.mapper.abs_pose_min_inlier_ratio=.12
    opts.mapper.abs_pose_max_error=3.
    opts.mapper.abs_pose_refine_focal_length=False
    opts.mapper.abs_pose_refine_extra_params=False
    opts.mapper.filter_max_reproj_error=2.
    opts.triangulation.min_angle=1.
    opts.min_num_matches=14
    opts.max_runtime_seconds=240
    opts.image_names=[names[i] for i in keys]
    recon=p.incremental_mapping(db,images,models,opts)
    report=[]
    for key,model in recon.items():
        archived=HERE/(tag+"_model")/str(key)
        archived.mkdir(parents=True,exist_ok=True)
        model.write_binary(archived)
        ids={int(im.image_id):names.index(im.name) for im in model.images.values() if im.has_pose}
        times=np.array(list(ids.values()))
        tracks=[]
        near_cross=[]
        for point in model.points3D.values():
            obs=np.array([ids[t.image_id] for t in point.track.elements])
            if np.any(obs%2==0) and np.any(obs%2==1):
                tracks.append(int(len(obs)))
                near_cross.append(bool(np.min(np.abs(obs[obs%2==0,None]-obs[obs%2==1]))<=4))
        report.append(dict(model=key, registered=len(ids),left=int(np.sum(times%2==0)),right=int(np.sum(times%2==1)),
                           points=model.num_points3D(), mixed_tracks=len(tracks),near_time_mixed_tracks=int(sum(near_cross)),
                           reported_error=float(model.compute_mean_reprojection_error()),registered_indices=sorted(ids.values())))
    result=dict(pycolmap_version=p.__version__,tag=tag,calibration="single shared published PINHOLE; no external poses or points",
                image_size=[320,240],keyframes=keys,feature_matching_pairs=len(pairs),models=report)
    (HERE/(tag+".json")).write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print([{k:v for k,v in r.items() if k!="registered_indices"} for r in report],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--tag",default="static_keyframes")
    cli.add_argument("--step",type=int,default=12)
    args=cli.parse_args()
    run(args.tag,args.step)
