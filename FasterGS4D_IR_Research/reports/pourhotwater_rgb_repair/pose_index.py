"""Test a fixed set of simple published-training-pose indexing hypotheses against independent RGB matches."""
import json
import sys
from pathlib import Path
from functools import lru_cache
from PIL import Image
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"reports/pourhotwater_rgb_sfm"))
import epipolar as epi
import recover as r
import cv2


def main():
    raw=ROOT.parent/"dataset/dtg/PourHotWater/rgb"
    # Match each official training identifier directly to both its raw camera file and raw image pixels.
    pos_error=[]
    rot_error=[]
    image_matches=0
    nominal=np.array([row["c2w"] for row in r.rows])
    for i,row in enumerate(r.rows):
        name=Path(row["rgb"])
        c=json.loads((raw/"camera"/name.with_suffix(".json")).read_bytes())
        pos_error.append(np.max(np.abs(np.array(c["position"])-nominal[i,:3,3])))
        rot_error.append(np.max(np.abs(np.array(c["orientation"]).T-nominal[i,:3,:3])))
        assert 2*row["focal"]==c["focal_length"]
        with Image.open(raw/"images/1x"/name) as full, Image.open(r.DATA/"rgb"/name) as aligned:
            image_matches+=int(np.array_equal(np.asarray(full.resize((320,240)).convert("RGB")),np.asarray(aligned.convert("RGB"))))
    assert image_matches==808
    assert max(pos_error)<1e-8 and max(rot_error)<1e-8
    n=len(r.rows)
    key=set(json.loads((r.HERE/"static_keyframes.json").read_bytes())["keyframes"])
    recovered=np.array([row["c2w"] for row in json.loads((r.HERE/"dataset/alignment.json").read_bytes())["train"]])
    K=np.array([[r.rows[0]["focal"],0,160],[0,r.rows[0]["focal"],120],[0,0,1.]])
    idx=np.arange(n)
    maps=dict(published=idx,swap_adjacent_sides=idx^1,reverse_entire_stream=idx[::-1],
              reverse_time_within_each_side=2*(n//2-1-idx//2)+idx%2,
              shift_half_sequence=(idx+n//2)%n,shift_one_observation_earlier=(idx-2)%n,
              shift_one_observation_later=(idx+2)%n,
              source_side_major_instead_of_time_major=(idx%2)*(n//2)+idx//2,
              source_time_major_instead_of_side_major=(idx%(n//2))*2+idx//(n//2))
    poses={k:nominal[v] for k,v in maps.items()}
    poses["transpose_camera_rotations"]=nominal.copy()
    poses["transpose_camera_rotations"][:,:3,:3]=nominal[:,:3,:3].transpose(0,2,1)
    poses["rgb_sfm"]=recovered
    _,db_path,_,_=r.dirs("static_keyframes")
    db=r.p.Database.open(db_path)
    @lru_cache(maxsize=64)
    def load(i):
        im=db.read_image_with_name(r.names[i])
        return db.read_keypoints(im.image_id)[:,:2],db.read_descriptors(im.image_id).data.astype(np.float32)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def ratio(a,b):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(a,b,k=2) if m.distance<.74*n.distance}
    answer={}
    for lag in (1,59):
        pairs=[i for i in range(n-lag) if i not in key and i+lag not in key]
        pool={label:[] for label in poses}
        undefined={label:0 for label in poses}
        total=0
        for k in np.unique(np.linspace(0,len(pairs)-1,140).astype(int)):
            i=pairs[k]; j=i+lag
            x,d=load(i);y,e=load(j)
            f,b=ratio(d,e),ratio(e,d)
            matches=np.array([(a,v) for a,v in f.items() if b.get(v)==a])
            if not len(matches):
                continue
            x,y=x[matches[:,0]],y[matches[:,1]]
            ok=epi.validation_cells(x)&epi.validation_cells(y)
            x,y=x[ok],y[ok]
            _,ix=np.unique(np.round(x,1),axis=0,return_index=True)
            x,y=x[ix],y[ix]
            if not len(x):
                continue
            total+=len(x)
            for label,T in poses.items():
                e=epi.residual(x,y,T[i],T[j],K)
                if e is None:
                    undefined[label]+=len(x)
                else:
                    pool[label].extend(e.tolist())
        answer[str(lag)]={}
        for label,v in pool.items():
            e=np.array(v)
            answer[str(lag)][label]=dict(total_correspondences=total,usable=len(v),undefined=undefined[label],
                   median_sampson_px=float(np.median(e)),fraction_below_1px=float(np.sum(e<1)/total))
    db.close()
    res=dict(inputs="808 training poses only; no new camera fitting; no query files",
             same_name_camera_json_max_abs_rotation=max(rot_error),same_name_camera_json_max_abs_position=max(pos_error),
             same_name_original_training_rgb_resized_equal=image_matches,results=answer)
    (HERE/"pose_index.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print({k:{m:(round(x["median_sampson_px"],2),x["usable"]) for m,x in v.items()} for k,v in answer.items()})


if __name__=="__main__":
    main()
