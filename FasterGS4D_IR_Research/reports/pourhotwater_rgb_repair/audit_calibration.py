"""Independently verify training-image membership, query-pose interpolation and cross-side validation counts."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import numpy as np
from scipy.spatial.transform import Rotation

if os.name=="nt":
    dll=Path(sys.prefix)/"Library/bin"
    handle=os.add_dll_directory(str(dll))
    os.environ["PATH"]=str(dll)+os.pathsep+os.environ["PATH"]
import cv2
cv2.setNumThreads(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SFM=ROOT/"reports/pourhotwater_rgb_sfm"
SOURCE=ROOT/"data/generalization_20261124/PourHotWater"
WORK=ROOT/".runtime/pourhotwater_rgb_sfm/static_keyframes"


def main():
    origin=json.loads((SOURCE/"alignment.json").read_bytes())
    result=json.loads((SFM/"dataset/alignment.json").read_bytes())
    reg=json.loads((SFM/"registration.json").read_bytes())
    mapping=json.loads((SFM/"static_keyframes.json").read_bytes())
    keys=set(mapping["keyframes"])
    train=result["train"]
    names=[r["rgb"] for r in train]
    test={r["rgb"] for r in result["test"]}
    assert len(names)==len(test)==808 and set(names).isdisjoint(test)
    for split in ("train","test"):
        for a,b in zip(origin[split],result[split],strict=True):
            assert {k:v for k,v in a.items() if k!="c2w"}=={k:v for k,v in b.items() if k!="c2w"}
    db=sqlite3.connect("file:"+str((WORK/"keyframes.db").resolve().as_posix())+"?mode=ro",uri=True)
    db_names=dict(db.execute("select name,image_id from images"))
    disk={p.name for p in (WORK/"images").glob("*.png")}
    assert set(names)==set(db_names)==disk
    assert keys==set(mapping["models"][0]["registered_indices"])
    registered=set(r["index"] for r in reg["per_training_view"] if r["accepted"])
    assert len(keys)==138 and set(range(808))==keys|registered and keys.isdisjoint(registered)
    pose=np.array([r["c2w"] for r in train])
    source=np.array([r["c2w"] for r in origin["train"]])
    expected=[]
    for i,q in enumerate(result["test"]):
        series=np.arange(int("_right_" in q["rgb"]),len(pose),2)
        j=min(max(np.searchsorted(series,i)-1,0),len(series)-2)
        a,b=series[j:j+2]
        u=(i-a)/(b-a)
        A,B=Rotation.from_matrix(pose[[a,b],:3,:3])
        M=np.eye(4)
        M[:3,:3]=(A*Rotation.from_rotvec(u*(A.inv()*B).as_rotvec())).as_matrix()
        M[:3,3]=pose[a,:3,3]+u*(pose[b,:3,3]-pose[a,:3,3])
        expected.append(M)
    delta=float(np.abs(np.array(expected)-np.array([r["c2w"] for r in result["test"]])).max())
    assert delta<1e-12
    def extent(T):
        pos=T[:,:3,3]
        return float(np.linalg.norm(pos-pos.mean(0),axis=1).max()*1.1)
    assert abs(extent(pose)-extent(source))<1e-10
    @lru_cache(maxsize=32)
    def get(i):
        row=db_names[names[i]]
        desc=db.execute("select rows,cols,data from descriptors where image_id=?",(row,)).fetchone()
        kp=db.execute("select rows,cols,data from keypoints where image_id=?",(row,)).fetchone()
        return (np.frombuffer(kp[2],np.float32).reshape(kp[:2])[:,:2],
                np.frombuffer(desc[2],np.uint8).reshape(desc[:2]).astype(np.float32))
    candidates=[i for i in range(807) if i not in keys and i+1 not in keys]
    selected=np.unique(np.linspace(0,len(candidates)-1,min(140,len(candidates))).astype(int))
    counts=dict(non_keyframe_adjacent_pairs=len(candidates),tested_pairs=len(selected),mutual_ratio_matches=0,
                matches_in_both_pnp_validation_masks=0,unique_source_cells_xy_decimals1=0,pairs_contributing=0)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def ratio(d,e):
        return {a.queryIdx:a.trainIdx for a,b in bf.knnMatch(d,e,k=2) if a.distance<.74*b.distance}
    def independent(x):
        a,b=(np.floor(x/4).astype(int)).T
        return (a*29+b*71+a*b)%7<2
    for ix in selected:
        i=candidates[ix]
        a,d=get(i);b,e=get(i+1)
        f,rev=ratio(d,e),ratio(e,d)
        pairs=[(q,t) for q,t in f.items() if rev.get(t)==q]
        counts["mutual_ratio_matches"]+=len(pairs)
        if not pairs:
            continue
        q,t=np.array(pairs).T
        x,y=a[q],b[t]
        kept=x[independent(x)&independent(y)]
        counts["matches_in_both_pnp_validation_masks"]+=len(kept)
        n=len(np.unique(np.round(kept,1),axis=0))
        counts["unique_source_cells_xy_decimals1"]+=n
        counts["pairs_contributing"]+=int(n>0)
    assert counts["unique_source_cells_xy_decimals1"]==697
    db.close()
    file=SFM/"dataset/points3d.ply"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==reg["points_sha256"]
    out=dict(database_image_names_equal_official_train=True,workspace_image_files_equal_official_train=True,
             train=808,test_appearance_files_in_sfm_db=0,registered_keyframes=len(keys),
             registered_by_pnp=len(registered),max_query_pose_difference_from_independent_train_interpolation=delta,
             published_training_extent=extent(source),recovered_training_extent=extent(pose),
             selection_cross_side_lag_1=counts,pose_only_sfm_sparse_ply_sha256=reg["points_sha256"])
    (HERE/"calibration_audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
