"""Check three RGB image/pose conventions on identical train-only background tracks."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from plyfile import PlyData

ROOT=Path(__file__).resolve().parents[1]
prepared=ROOT/'dataset/dtg_prepared/HairDryerDark'
original=ROOT/'dataset/dtg/HairDryerDark/rgb'
data=json.loads((prepared/'transforms_train.json').read_text())
frames=data['frames']
cloud=PlyData.read(str(prepared/'points3d.ply'))['vertex']
xyz=np.stack([cloud[k] for k in ['x','y','z']],1).astype(np.float64)
modes=['rectified','raw_pinhole','raw_distorted']
cv2.setNumThreads(1);cv2.setRNGSeed(731)


def training(i):
    return 0<=i<len(frames) and not 24<=round(frames[i]['time']*735)%64<32


def border(p):
    x,y=p.T
    return (x>=3)&(x<293)&(y>=3)&(y<213)&((x<48)|(x>248)|(y<20)|(y>198))


def project(i,mode):
    w2c=np.linalg.inv(np.array(frames[i]['transform_matrix'])@np.diag([1.,-1.,-1.,1.]))
    camera=xyz@w2c[:3,:3].T+w2c[:3,3]
    K=np.array([[data['fl_x'],0,data['cx']],[0,data['fl_y'],data['cy']],[0,0,1.]])
    if mode=='raw_distorted':
        name=Path(frames[i]['file_path']).name
        cam=json.loads((original/'camera'/(name+'.json')).read_text())
        k1,k2,k3=cam['radial_distortion']
        distortion=np.array([k1,k2,*cam['tangential_distortion'],k3])
        pixel=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,distortion)[0][:,0]
    else:
        pixel=camera[:,:2]/np.maximum(camera[:,2:3],1e-10)*[data['fl_x'],data['fl_y']]+[data['cx'],data['cy']]
    return pixel,camera[:,2]


@lru_cache(maxsize=24)
def gray(i,mode):
    assert training(i)
    if mode=='rectified':
        image=cv2.imread(str(prepared/(frames[i]['file_path']+'.png')))
    else:
        image=cv2.imread(str(original/'images/2x'/(Path(frames[i]['file_path']).name+'.png')))[12:-12,12:-12]
    return cv2.cvtColor(np.uint8(np.round(255*(image/255)**.55)),cv2.COLOR_BGR2GRAY)


rows=[]
for rig in [0,1]:
    for i in range(rig,728,32):
        j=i+8
        if not training(i) or not training(j):
            continue
        projections={m:(project(i,m),project(j,m)) for m in modes}
        valid=np.ones(len(xyz),dtype=bool)
        for (a,za),(b,zb) in projections.values():
            valid&=(za>0)&(zb>0)&border(a)&border(b)
        candidates=np.where(valid)[0]
        if len(candidates)<20:
            continue
        position=np.rint(projections['rectified'][0][0][candidates]).astype(int)
        quality=cv2.cornerMinEigenVal(gray(i,'rectified'),3)[position[:,1],position[:,0]]
        candidates=candidates[np.argsort(quality)[-min(600,len(candidates)):]]
        tracks={};common=np.ones(len(candidates),dtype=bool)
        for mode in modes:
            p0=projections[mode][0][0][candidates].astype(np.float32).reshape(-1,1,2)
            p1,ok1,err=cv2.calcOpticalFlowPyrLK(gray(i,mode),gray(j,mode),p0,None,winSize=(21,21),maxLevel=3)
            back,ok2,_=cv2.calcOpticalFlowPyrLK(gray(j,mode),gray(i,mode),p1,None,winSize=(21,21),maxLevel=3)
            p0,p1,back=p0[:,0],p1[:,0],back[:,0]
            common&=(ok1[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(p0-back,axis=1)<.75)&(err[:,0]<20)&border(p1)
            tracks[mode]=p1
        if common.sum()<20:
            continue
        row=dict(first=i,second=j,rig=rig,common_tracks=int(common.sum()))
        for mode in modes:
            error=np.linalg.norm(tracks[mode][common]-projections[mode][1][0][candidates][common],axis=1)
            row[mode]=dict(median=float(np.median(error)),p90=float(np.quantile(error,.9)))
        rows.append(row)
summary={m:{key:float(np.median([r[m][key] for r in rows])) for key in ['median','p90']} for m in modes}
result=dict(official_test_or_main_validation_images_used=False,gap=8,pairs=len(rows),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    note='Identical 3D seeds and common valid LK tracks across all three models. Diagnostic only; sparse cloud/visibility, border and optical tracking assumptions prevent treating residuals as pose ground truth.',
    summary=summary,records=rows)
(ROOT/'reports/thermal_v2/rgb_observation_model_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
