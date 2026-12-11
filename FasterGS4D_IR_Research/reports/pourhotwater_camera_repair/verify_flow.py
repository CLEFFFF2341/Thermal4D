"""Check training-background tracks against the calibrated epipolar lines without seed depths."""
import json
from pathlib import Path
import cv2
import numpy as np

from prepare import SOURCE, HERE, background_mask, write_json


def skew(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def epipolar_distance(a,b,x,y,focal):
    T=np.linalg.inv(b)@a
    invK=np.linalg.inv([[focal,0,159.5],[0,focal,119.5],[0,0,1]])
    fundamental=invK.T@skew(T[:3,3])@T[:3,:3]@invK
    l=np.c_[x,np.ones(len(x))]@fundamental.T
    # For coincident optical centers the fundamental matrix is not defined.
    if np.linalg.norm(T[:3,3])<1e-5:
        return None
    d=np.abs(np.sum(l*np.c_[y,np.ones(len(y))],1))/np.maximum(1e-12,np.linalg.norm(l[:,:2],axis=1))
    return float(np.median(d))


def main():
    train=json.loads((SOURCE/"alignment.json").read_bytes())["train"]
    corrected=json.loads((HERE/"corrected_cameras.json").read_bytes())["train"]
    assert [r["rgb"] for r in train]==[r["rgb"] for r in corrected]
    raws=[np.array(r["c2w"]) for r in train]
    fixed=[np.array(r["c2w"]) for r in corrected]
    # Every 16 frames and both sides. Measure the independent backgrounds on two time scales.
    masks=background_mask(); records=[]
    for lag in (2,8):
        for start in range(0,800,16):
            for side in (0,1):
                i=start+side
                im,other=(cv2.imread(str(SOURCE/"rgb"/train[k]["rgb"]),cv2.IMREAD_GRAYSCALE) for k in (i,i+lag))
                pts=cv2.goodFeaturesToTrack(im,500,.005,5)[:,0,:]
                nxt,status,_=cv2.calcOpticalFlowPyrLK(im,other,pts,None,winSize=(17,17))
                back,status2,_=cv2.calcOpticalFlowPyrLK(other,im,nxt,None,winSize=(17,17))
                xy=np.rint(pts).astype(int).clip([0,0],[319,239])
                stable=(status[:,0]>0)&(status2[:,0]>0)&(np.linalg.norm(back-pts,axis=1)<.5)&(masks[xy[:,1],xy[:,0]]>0)
                x,y=pts[stable],nxt[stable]
                select=np.arange(len(x))%2==0
                h,_=cv2.findHomography(x[select],y[select],cv2.RANSAC,1.)
                hp=cv2.perspectiveTransform(x[~select,None,:],h)[:,0]
                f=train[i]["focal"]
                records.append(dict(index=i,lag=lag,side=("left","right")[side],
                           tracks=len(x),observed_flow=float(np.median(np.linalg.norm(y-x,axis=1))),
                           local_h_on_alternate_tracks=float(np.median(np.linalg.norm(hp-y[~select],axis=1))),
                           original_epipolar=epipolar_distance(raws[i],raws[i+lag],x,y,f),
                           corrected_epipolar=epipolar_distance(fixed[i],fixed[i+lag],x,y,f)))
    summary={}
    for lag in (2,8):
        for side in ("left","right"):
            rows=[r for r in records if r["lag"]==lag and r["side"]==side]
            summary[f"{side}_lag{lag}"]={k:(float(np.median([r[k] for r in rows if r[k] is not None]))
                                           if any(r[k] is not None for r in rows) else None)
                                           for k in ("tracks","observed_flow","local_h_on_alternate_tracks",
                                                     "original_epipolar","corrected_epipolar")}
    write_json(HERE/"epipolar.json",dict(units="median pixel distance; coincident-camera essential matrices omitted",
                                         summary=summary,pairs=records))
    print(summary)


if __name__=="__main__":
    main()
