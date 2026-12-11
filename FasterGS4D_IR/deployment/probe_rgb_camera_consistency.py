"""Training-only static-border optical tracking versus provided SfM reprojection."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

ROOT=Path(__file__).resolve().parents[1]
data_root=ROOT/'dataset/dtg_prepared/HairDryerDark'
data=json.loads((data_root/'transforms_train.json').read_text())
frames=data['frames']
cloud=PlyData.read(str(data_root/'points3d.ply'))['vertex']
xyz=np.stack([cloud[k] for k in ['x','y','z']],1).astype(np.float64)
width,height=data['w'],data['h']
cv2.setNumThreads(1);cv2.setRNGSeed(731)


def training(i):
    return 0<=i<len(frames) and not 24<=round(frames[i]['time']*735)%64<32


def border(points):
    x,y=points.T
    return (x>=3)&(x<width-3)&(y>=3)&(y<height-3)&((x<48)|(x>248)|(y<20)|(y>198))


def project(index):
    w2c=np.linalg.inv(np.array(frames[index]['transform_matrix'])@np.diag([1.,-1.,-1.,1.]))
    camera=xyz@w2c[:3,:3].T+w2c[:3,3]
    pixels=camera[:,:2]/np.maximum(camera[:,2:3],1e-10)*[data['fl_x'],data['fl_y']]+[data['cx'],data['cy']]
    return pixels,camera[:,2]


@lru_cache(maxsize=32)
def gray(index):
    assert training(index)
    image=cv2.imread(str(data_root/(frames[index]['file_path']+'.png')))
    assert image is not None
    image=np.uint8(np.round(255*(image/255)**.55))
    return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)


rows=[]
for gap in [2,8,16]:
    for rig in [0,1]:
        for i in range(rig,736-gap,32):
            j=i+gap
            if not training(i) or not training(j):
                continue
            a,z0=project(i);b,z1=project(j)
            candidates=np.where((z0>0)&(z1>0)&border(a)&border(b))[0]
            if len(candidates)<20:
                continue
            corner=cv2.cornerMinEigenVal(gray(i),3)
            location=np.rint(a[candidates]).astype(int)
            strength=corner[location[:,1],location[:,0]]
            candidates=candidates[np.argsort(strength)[-min(600,len(candidates)):]]
            p0=a[candidates].astype(np.float32).reshape(-1,1,2)
            p1,ok1,err1=cv2.calcOpticalFlowPyrLK(gray(i),gray(j),p0,None,winSize=(21,21),maxLevel=3)
            back,ok2,_=cv2.calcOpticalFlowPyrLK(gray(j),gray(i),p1,None,winSize=(21,21),maxLevel=3)
            p0,p1,back=p0[:,0],p1[:,0],back[:,0]
            good=(ok1[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(p0-back,axis=1)<.75)&(err1[:,0]<20)&border(p1)
            if good.sum()<20:
                continue
            p0,p1,pred=p0[good],p1[good],b[candidates][good]
            error=np.linalg.norm(p1-pred,axis=1)
            identity=np.linalg.norm(p1-p0,axis=1)
            # Fit on alternating tracks, report only the other half. Homography
            # is a 2D local diagnostic, not a ground-truth camera calibration.
            fit=np.arange(len(p0))%2==0
            H,inlier=cv2.findHomography(p0[fit],p1[fit],cv2.RANSAC,1.5)
            homography=None
            if H is not None:
                prediction=cv2.perspectiveTransform(p0[None,~fit],H)[0]
                homography=float(np.median(np.linalg.norm(prediction-p1[~fit],axis=1)))
            rows.append(dict(first=i,second=j,gap=gap,rig=rig,tracks=len(p0),
                sfm_reprojection_median=float(np.median(error)),sfm_reprojection_p90=float(np.quantile(error,.9)),
                identity_motion_median=float(np.median(identity)),held_track_homography_median=homography))
    print(json.dumps(dict(gap=gap,completed_pairs=sum(r['gap']==gap for r in rows))),flush=True)
summary={}
for gap in [2,8,16]:
    part=[r for r in rows if r['gap']==gap]
    summary[gap]=dict(pairs=len(part),
        **{key:float(np.median([r[key] for r in part if r[key] is not None])) for key in
           ['sfm_reprojection_median','sfm_reprojection_p90','identity_motion_median','held_track_homography_median']})
result=dict(official_test_or_main_validation_images_used=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    border_rule='x<48 or x>248 or y<20 or y>198, with 3-pixel image margins; fixed before probe',
    caveats='Sparse SfM points, static-border assumption, repeated checkerboards and LK tracking are imperfect. These residuals are diagnostics, not calibrated camera ground truth. No pose is changed.',
    summary=summary,pairs=rows)
(ROOT/'reports/thermal_v2/rgb_camera_consistency.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
