"""Training-only six-DOF pose diagnostic using disjoint fit/check border tracks.

This does not write dataset poses or fit to reconstruction validation/test images.
SfM seed depth, occlusion and repeated-pattern ambiguity remain confounding factors.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from plyfile import PlyData

ROOT=Path(__file__).resolve().parents[1]
data_root=ROOT/'dataset/dtg_prepared/HairDryerDark'
data=json.loads((data_root/'transforms_train.json').read_text());frames=data['frames']
cloud=PlyData.read(str(data_root/'points3d.ply'))['vertex']
xyz=np.stack([cloud[k] for k in ['x','y','z']],1).astype(np.float64)
width,height=data['w'],data['h']
intrinsics=np.array([[data['fl_x'],0.,data['cx']],[0.,data['fl_y'],data['cy']],[0.,0.,1.]])
cv2.setNumThreads(1);cv2.setRNGSeed(731)


def training(i):
    return 0<=i<len(frames) and not 24<=round(frames[i]['time']*735)%64<32


def border(points):
    x,y=points.T
    return (x>=3)&(x<width-3)&(y>=3)&(y<height-3)&((x<48)|(x>248)|(y<20)|(y>198))


def pose(index):
    return np.linalg.inv(np.array(frames[index]['transform_matrix'])@np.diag([1.,-1.,-1.,1.]))


def project(index):
    w2c=pose(index);camera=xyz@w2c[:3,:3].T+w2c[:3,3]
    pixels=camera[:,:2]/np.maximum(camera[:,2:3],1e-10)*[data['fl_x'],data['fl_y']]+[data['cx'],data['cy']]
    return pixels,camera[:,2]


@lru_cache(maxsize=32)
def gray(index):
    assert training(index)
    image=cv2.imread(str(data_root/(frames[index]['file_path']+'.png')))
    assert image is not None
    return cv2.cvtColor(np.uint8(np.round(255*(image/255)**.55)),cv2.COLOR_BGR2GRAY)


rows=[];failures=[]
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
            p0,p1,pred,points=p0[good],p1[good],b[candidates][good],xyz[candidates][good]
            fit=np.arange(len(p0))%2==0;check=~fit
            original_pose=pose(j)
            rvec=cv2.Rodrigues(original_pose[:3,:3])[0];tvec=original_pose[:3,3].copy().reshape(3,1)
            success,rvec,tvec,inliers=cv2.solvePnPRansac(np.ascontiguousarray(points[fit]),
                np.ascontiguousarray(p1[fit],dtype=np.float64),intrinsics,None,rvec,tvec,True,
                iterationsCount=1000,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
            if not success or inliers is None or len(inliers)<6:
                failures.append(dict(first=i,second=j,gap=gap,reason='PnP RANSAC failed'))
                continue
            idx=inliers[:,0]
            success,rvec,tvec=cv2.solvePnP(np.ascontiguousarray(points[fit][idx]),
                np.ascontiguousarray(p1[fit][idx],dtype=np.float64),intrinsics,None,rvec,tvec,
                useExtrinsicGuess=True,flags=cv2.SOLVEPNP_ITERATIVE)
            if not success:
                failures.append(dict(first=i,second=j,gap=gap,reason='PnP refinement failed'))
                continue
            projected=cv2.projectPoints(points[check],rvec,tvec,intrinsics,None)[0][:,0]
            rotation=cv2.Rodrigues(rvec)[0]
            center=-rotation.T@tvec[:,0]
            old_center=-original_pose[:3,:3].T@original_pose[:3,3]
            angle=np.rad2deg(np.arccos(np.clip((np.trace(rotation@original_pose[:3,:3].T)-1)/2,-1,1)))
            depth=(points[check]@rotation.T+tvec[:,0])[:,2]
            H,_=cv2.findHomography(p0[fit],p1[fit],cv2.RANSAC,1.5)
            homography=None if H is None else float(np.median(np.linalg.norm(
                cv2.perspectiveTransform(p0[None,check],H)[0]-p1[check],axis=1)))
            rows.append(dict(first=i,second=j,gap=gap,rig=rig,fit_tracks=int(fit.sum()),
                check_tracks=int(check.sum()),fit_inliers=len(inliers),
                sfm_held_track_median=float(np.median(np.linalg.norm(pred[check]-p1[check],axis=1))),
                pnp_held_track_median=float(np.median(np.linalg.norm(projected-p1[check],axis=1))),
                pnp_held_track_p90=float(np.quantile(np.linalg.norm(projected-p1[check],axis=1),.9)),
                homography_held_track_median=homography,rotation_correction_degrees=float(angle),
                center_correction_prepared_units=float(np.linalg.norm(center-old_center)),
                held_track_in_front_fraction=float(np.mean(depth>0))))
    print(json.dumps(dict(gap=gap,successful_pairs=sum(r['gap']==gap for r in rows))),flush=True)

summary={}
for gap in [2,8,16]:
    part=[r for r in rows if r['gap']==gap]
    keys=['sfm_held_track_median','pnp_held_track_median','pnp_held_track_p90',
        'homography_held_track_median','rotation_correction_degrees','center_correction_prepared_units']
    summary[gap]=dict(successful_pairs=len(part),failed_pairs=sum(r['gap']==gap for r in failures),
        pnp_improves_fraction=float(np.mean([r['pnp_held_track_median']<r['sfm_held_track_median'] for r in part])),
        **{key:float(np.median([r[key] for r in part if r[key] is not None])) for key in keys})
result=dict(official_test_or_main_validation_images_used=False,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    border_rule='x<48 or x>248 or y<20 or y>198, with 3-pixel image margins',
    method='Known SfM points seed forward/backward LK; fit second-view six-DOF pose on alternating tracks with RANSAC, evaluate only disjoint check tracks. No image-space affine fit is used by PnP.',
    caveats='Held tracks are not independent temporal/image validation. Inaccurate seed depths, occlusions and repeated checkerboards confound camera correction. Per-pair corrections are not a globally consistent calibration. This probe changes no training data or pose.',
    summary=summary,pairs=rows,failures=failures)
(ROOT/'reports/thermal_v2/rgb_pose_refinement_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
