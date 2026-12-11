"""Calibrate continuous physical-camera pose corrections using only training RGB correspondences."""
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import cv2
import numpy as np
from plyfile import PlyData
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "data/generalization_20261124/PourHotWater"
WORK = ROOT / "output/pourhotwater_camera_repair"
cv2.setNumThreads(1)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def physical(row):
    return "left" if "_left_" in row["rgb"] else "right"


def nearest_depth(cam, points, xy, focal):
    y = (points - cam[:3,3]) @ cam[:3,:3]
    valid = (y[:,2] > .2) & (y[:,2] < 100.)
    y = y[valid]
    uv = focal*y[:,:2]/y[:,2:3] + [159.5,119.5]
    inside = (uv[:,0]>-3)&(uv[:,0]<323)&(uv[:,1]>-3)&(uv[:,1]<243)
    dist, ix = cKDTree(uv[inside]).query(xy, k=5)
    depth = np.median(y[inside,2][ix],axis=1)
    support = (dist[:,0]<2.5)&(dist[:,4]<6)
    return depth, support


def background_mask():
    y,x=np.mgrid[:240,:320]
    return np.uint8((y>184)|(x<55)|(x>272))*255


def collect(manifest):
    # Never open a held-out RGB/IR. The official train/test alternation is checked before any matching.
    train = manifest["train"]
    ply = PlyData.read(str(SOURCE/"points3d.ply"))["vertex"]
    points = np.stack([ply[k] for k in ("x","y","z")],axis=1).astype(float)
    masks = background_mask()
    table = []
    sift = cv2.SIFT_create(nfeatures=340)
    for i,r in enumerate(train):
        assert physical(r) == ("left","right")[i%2]
        frame=cv2.imread(str(SOURCE/"rgb"/r["rgb"]),cv2.IMREAD_GRAYSCALE)
        assert frame.shape==(240,320)
        xy=cv2.goodFeaturesToTrack(frame,220,.005,6,mask=masks)[:,0]
        depth,valid=nearest_depth(np.array(r["c2w"]),points,xy,r["focal"])
        keys,desc=sift.detectAndCompute(frame,masks)
        sx=np.array([k.pt for k in keys],np.float32)
        sd,sv=nearest_depth(np.array(r["c2w"]),points,sx,r["focal"])
        table.append((frame,xy[valid],depth[valid],sx,sd,sv,desc))
    cols=[[] for _ in range(6)]
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    cams=np.array([r["c2w"] for r in train]); f=train[0]["focal"]
    assert all(r["focal"]==f for r in train)
    for a,(im,x,z,sx,sz,sv,desc) in enumerate(table):
        for lag in (2,8,24,64,128,1):
            b=a+lag
            if b>=len(train) or (lag in (1,64,128) and a%8>1):
                continue
            other=table[b][0]
            if lag<=24 and lag!=1:
                tx,st,_=cv2.calcOpticalFlowPyrLK(im,other,x,None,winSize=(17,17))
                back,st2,_=cv2.calcOpticalFlowPyrLK(other,im,tx,None,winSize=(17,17))
                good=(st.ravel()>0)&(st2.ravel()>0)&(np.linalg.norm(x-back,axis=1)<.5)
                org,target,depth=x[good],tx[good],z[good]
            else:
                pairs=matcher.knnMatch(desc,table[b][-1],k=2)
                pairs=[p for p,q in pairs if p.distance<.76*q.distance and sv[p.queryIdx]]
                if len(pairs)<12: continue
                k=np.array([p.queryIdx for p in pairs]); l=np.array([p.trainIdx for p in pairs])
                org,target,depth=sx[k],table[b][3][l],sz[k]
            keep=(target[:,0]>=0)&(target[:,0]<320)&(target[:,1]>=0)&(target[:,1]<240)
            ix=np.rint(target[keep]).astype(int).clip([0,0],[319,239])
            keep[keep]=masks[ix[:,1],ix[:,0]]>0
            org,target,depth=org[keep],target[keep],depth[keep]
            if len(org)<12: continue
            # Most background points follow one local plane under short-baseline motion. Reject gross moving tracks.
            H,inlier=cv2.findHomography(org,target,cv2.RANSAC,3.0,maxIters=500)
            if H is None or inlier.sum()<12: continue
            pred=cv2.perspectiveTransform(org[:,None],H)[:,0]
            ray=np.c_[(org-[159.5,119.5])/f,np.ones(len(org))]*depth[:,None]
            xyz=ray@cams[a,:3,:3].T+cams[a,:3,3]
            q=(xyz-cams[b,:3,3])@cams[b,:3,:3]
            prior=f*q[:,:2]/q[:,2:3]+[159.5,119.5]
            good=(np.linalg.norm(target-pred,axis=1)<4)&(np.linalg.norm(target-prior,axis=1)<30)&(q[:,2]>.2)
            if good.sum()<10: continue
            # At most 44 evenly spaced spatial tracks per edge, balanced across images and time lags.
            ids=np.flatnonzero(good)
            ids=ids[np.argsort(org[ids,0]+.13*org[ids,1])]
            ids=ids[np.linspace(0,len(ids)-1,min(len(ids),44),dtype=int)]
            n=len(ids)
            for bucket,item in zip(cols,(np.full(n,a),np.full(n,b),ray[ids],org[ids],target[ids],np.full(n,lag))):
                bucket.append(item)
    return tuple(np.concatenate(c) for c in cols)


def skew_batch(v):
    a,b,c=v.T
    out=np.zeros((len(v),3,3))
    out[:,0,1]=-c; out[:,1,0]=c
    out[:,0,2]=b; out[:,2,0]=-b
    out[:,1,2]=-a; out[:,2,1]=a
    return out


def interpolated(values,support,original_rows,target_rows):
    result=np.empty((len(target_rows),values.shape[1]))
    for side in ("left","right"):
        source=np.array([physical(r)==side for r in original_rows])&support
        target=np.array([physical(r)==side for r in target_rows])
        ix=np.flatnonzero(source)
        t=np.array([original_rows[i]["timestamp"] for i in ix])
        query=[r["timestamp"] for r,flag in zip(target_rows,target) if flag]
        for j in range(values.shape[1]):
            result[target,j]=np.interp(query,t,values[ix,j])
    return result


def apply(cameras,params,f):
    # Rotations use local camera axes. One optimization unit is one pixel of angular deflection.
    rot=cameras[:,:3,:3]@Rotation.from_rotvec(params[:,:3]/f).as_matrix()
    ctr=cameras[:,:3,3].copy()
    if params.shape[1]==6:
        ctr+=params[:,3:]*(18./f)
    return rot,ctr


def linearize(cameras,f,params,edge,jacobian=False):
    a,b,ray,xy,target,lag=edge
    rot,ctr=apply(cameras,params,f)
    ra,rb=rot[a],rot[b].transpose(0,2,1)
    R=rb@ra
    q=(R@ray[:,:,None]+rb@(ctr[a]-ctr[b])[:,:,None]).squeeze(2)
    pred=f*q[:,:2]/q[:,2:3]+[159.5,119.5]
    error=pred-target
    if not jacobian: return error
    n=len(a)
    P=np.zeros((n,2,3))
    P[:,0,0]=P[:,1,1]=f/q[:,2]; P[:,:,2]=-f*q[:,:2]/q[:,2:3]**2
    A=P@(-R@skew_batch(ray))/f
    B=P@skew_batch(q)/f
    if params.shape[1]==6:
        shift=P@rb*(18./f)
        A=np.concatenate((A,shift),axis=2); B=np.concatenate((B,-shift),axis=2)
    return error,A,B


def fit(cameras,f,edge,support,d):
    e=tuple(v[support] for v in edge)
    a,b=e[:2]; n=len(cameras); N=len(a)
    frames,counts=np.unique(np.stack((a,b),axis=1),axis=0,return_counts=True)
    lens={int(i)*n+int(j):int(count) for (i,j),count in zip(frames,counts)}
    edge_weight=np.array([1/lens[int(i)*n+int(j)] for i,j in zip(a,b)])
    # Per camera soft prior (pixel units) and local-in-time regularity. Independent corrections on physical sides.
    prior=np.tile([.012]*3+([.045]*3 if d==6 else []),n)
    idx=np.arange((n-2)*d)
    smooth=coo_matrix((np.r_[np.full(len(idx),.32),np.full(len(idx),-.32)],
                      (np.r_[idx,idx],np.r_[idx,idx+2*d])),shape=((n-2)*d,n*d)).tocsr()
    normal_prior=diags(prior**2)+smooth.T@smooth
    params=np.zeros((n,d))
    ridx=np.broadcast_to(np.arange(2*N).reshape(N,2,1),(N,2,d)).ravel()
    jcol=lambda ic:np.broadcast_to((ic[:,None]*d+np.arange(d))[:,None,:],(N,2,d)).ravel()
    rr=np.r_[ridx,ridx]; cc=np.r_[jcol(a),jcol(b)]
    for iteration in range(8):
        residual,A,B=linearize(cameras,f,params,e,True)
        scale=np.sqrt(edge_weight*np.minimum(1.,1.5/(np.linalg.norm(residual,axis=1)+1e-9)))
        vv=np.r_[(A*scale[:,None,None]).ravel(),(B*scale[:,None,None]).ravel()]
        mat=coo_matrix((vv,(rr,cc)),shape=(2*N,n*d)).tocsr()
        lhs=mat.T@mat+normal_prior+eye(n*d)*.00005
        rhs=-mat.T@(residual*scale[:,None]).ravel()-normal_prior@params.ravel()
        delta=spsolve(lhs,rhs).reshape(n,d)
        params+=delta
        if np.max(np.abs(delta))<.02: break
    return params


def score(err,select,edge):
    norms=np.linalg.norm(err,axis=1)
    groups={"all":select,"left_source":select&(edge[0]%2==0),"right_source":select&(edge[0]%2==1)}
    groups.update({f"lag_{j}":select&(edge[-1]==j) for j in np.unique(edge[-1])})
    return {k:dict(n=int(s.sum()),median_px=float(np.median(norms[s])),p90_px=float(np.percentile(norms[s],90)))
            for k,s in groups.items() if np.any(s)}


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((SOURCE/"alignment.json").read_bytes())
    train=manifest["train"]; f=train[0]["focal"]
    cameras=np.array([r["c2w"] for r in train])
    edge=collect(manifest)
    a,b=edge[:2]; all_observations=np.full(len(a),True)
    hold=(((np.arange(len(train))//2)%8)==4)
    cv_train=(~hold[a])&(~hold[b])
    cv_test=~cv_train
    base=linearize(cameras,f,np.zeros((len(train),3)),edge)
    cv={"original":score(base,cv_test,edge)}
    for d in (3,6):
        trial=fit(cameras,f,edge,cv_train,d)
        params=interpolated(trial,~hold,train,train)
        cv[str(d)]=score(linearize(cameras,f,params,edge),cv_test,edge)
        print("held-out train frames:",d,cv[str(d)]["all"],flush=True)
    chosen=min(("original","3","6"),key=lambda k:cv[k]["all"]["median_px"])
    dims=6 if chosen=="6" else 3
    params=fit(cameras,f,edge,all_observations,dims) if chosen!="original" else np.zeros((len(train),3))
    mapping={}
    for split in ("train","test"):
        rows=manifest[split]
        p=interpolated(params,np.ones(len(train),bool),train,rows)
        matrices=np.array([r["c2w"] for r in rows])
        rotation,center=apply(matrices,p,f)
        matrices[:,:3,:3]=rotation; matrices[:,:3,3]=center
        mapping[split]=[dict(rgb=row["rgb"],c2w=cam.tolist()) for row,cam in zip(rows,matrices)]
    target=HERE/"corrected_cameras.json"
    write_json(target,mapping)
    # Each train image supplies features; no validation RGB or IR path is ever opened.
    result=dict(split_sha256=file_hash(SOURCE/"alignment.json"),ply_sha256=file_hash(SOURCE/"points3d.ply"),
                train_rgb_frames=len(train),official_test_rgb_opened=0,thermal_images_opened=0,
                camera_count=len(train),held_training_frames=int(hold.sum()),method_selected=chosen,
                point_depth="median of 5 spatially nearest projected PLY seeds in the source view",
                cv_on_edges_touching_held_training_frames=cv,
                final_train_before=score(base,all_observations,edge),
                final_train_after=score(linearize(cameras,f,params,edge),all_observations,edge),
                rotation_degrees_p50_p95_max=np.percentile(np.linalg.norm(params[:,:3],axis=1)*180/(np.pi*f),[50,95,100]).tolist(),
                center_shift_world_p50_p95_max=(np.percentile(np.linalg.norm(params[:,3:],axis=1)*(18/f),[50,95,100]).tolist()
                                                if dims==6 else [0.,0.,0.]),
                corrected_cameras_sha256=file_hash(target),script_sha256=file_hash(Path(__file__)))
    write_json(HERE/"quality.json",result)
    print("selected:",chosen,result["final_train_after"]["all"],flush=True)


if __name__=="__main__":
    main()
