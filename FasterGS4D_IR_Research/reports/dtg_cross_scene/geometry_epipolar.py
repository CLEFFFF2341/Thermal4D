"""Compare published and recovered camera pairs on SIFT features withheld from both training PnP fits."""
import argparse
from functools import lru_cache
import geometry_sfm as sfm
from geometry_sfm import cv2, np, p, read, save


def errors(x,y,ca,cb,ki,kj):
    rel=np.linalg.inv(cb)@ca
    t=rel[:3,3]
    if np.linalg.norm(t)<1e-7:
        return None
    cross=np.array([[0.,-t[2],t[1]],[t[2],0.,-t[0]],[-t[1],t[0],0.]])
    f=np.linalg.inv(kj).T@cross@rel[:3,:3]@np.linalg.inv(ki)
    a=np.column_stack([x,np.ones(len(x))])
    b=np.column_stack([y,np.ones(len(y))])
    la,lb=a@f.T,b@f
    denom=np.sqrt(np.sum(la[:,:2]**2+lb[:,:2]**2,axis=1))
    return None if np.any(denom<=1e-15) else np.abs(np.sum(b*la,axis=1))/denom


def validation_xy(xy):
    cell=np.floor(xy/4).astype(np.int64)
    return (cell[:,0]*29+cell[:,1]*71+cell[:,0]*cell[:,1])%7<2


def verify(scene):
    report=sfm.REPORT/scene
    r=read(report/"ready.json")
    m=read(report/"alignment.json")
    rows=m["train"]
    assert len(rows)==r["train_frames"]
    db=p.Database.open(sfm.WORK/scene/"sfm"/r["profile"]/"features.db")
    @lru_cache(maxsize=64)
    def load(index):
        row=rows[index]
        im=db.read_image_with_name(row["rgb"])
        xy=db.read_keypoints(im.image_id)[:,:2]
        desc=db.read_descriptors(im.image_id).data.astype(np.float32)
        camera=read(sfm.RAW/scene/"rgb/camera"/(im.name[:-4]+".json"))
        h=np.eye(4)
        h[:3,:3]=np.asarray(camera["orientation"]).T
        h[:3,3]=camera["position"]
        focal=row["focal"]
        k=np.array([[focal,0.,m["width"]/2],[0.,focal,m["height"]/2],[0.,0.,1.]])
        return xy,desc,h,np.asarray(row["c2w"]),k
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def match(a,b):
        if min(len(a),len(b))<2:
            return {}
        return {u.queryIdx:u.trainIdx for u,v in matcher.knnMatch(a,b,k=2) if u.distance<.74*v.distance}
    key=set(read(report/(r["profile"]+"_map.json"))["training_keyframe_indices"])
    results={}
    for lag in (1,2,12,59):
        pairs=[(i,i+lag) for i in range(len(rows)-lag) if i not in key and i+lag not in key]
        selected=np.unique(np.linspace(0,len(pairs)-1,min(96,len(pairs))).astype(int))
        pooled=[]
        degenerate=0
        used=0
        for idx in selected:
            i,j=pairs[idx]
            x,d,pi,si,ki=load(i)
            y,e,pj,sj,kj=load(j)
            f,b=match(d,e),match(e,d)
            mutual=[(u,v) for u,v in f.items() if b.get(v)==u]
            if not mutual:
                continue
            ix,iy=np.asarray(mutual).T
            x,y=x[ix],y[iy]
            keep=validation_xy(x)&validation_xy(y)
            x,y=x[keep],y[keep]
            if not len(x):
                continue
            _,ind=np.unique(np.round(x,1),axis=0,return_index=True)
            x,y=x[ind],y[ind]
            old=errors(x,y,pi,pj,ki,kj)
            fitted=errors(x,y,si,sj,ki,kj)
            if old is None or fitted is None:
                degenerate+=1
                continue
            used+=1
            pooled.extend(zip(old,fitted))
        result=dict(candidate_pairs=len(pairs),sampled_pairs=len(selected),used_pairs=used,degenerate_pairs=degenerate,matches=len(pooled))
        if pooled:
            for n,v in zip(("published","recovered"),np.asarray(pooled).T):
                result[n]=dict(median_px=float(np.median(v)),p90_px=float(np.quantile(v,.9)),under_1px=float((v<1).mean()))
        results[str(lag)]=result
    db.close()
    save(report/"epipolar.json",dict(scene=scene,alignment_sha256=r["alignment_sha256"],profile=r["profile"],
         metric="Sampson distance in half-resolution pixels on mutual Lowe-ratio .74 SIFT pairs, both in withheld PnP cells, non-keyframe train views",
         train_index_lags=results))
    print(scene,[(lag,x["matches"],x.get("published",{}).get("median_px"),x.get("recovered",{}).get("median_px"))
                  for lag,x in results.items()],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenes",nargs="+")
    for name in cli.parse_args().scenes:
        verify(name)
