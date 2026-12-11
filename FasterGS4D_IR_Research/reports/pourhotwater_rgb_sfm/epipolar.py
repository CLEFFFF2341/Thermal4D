"""Compare official vs recovered epipolar residuals on independent training feature matches."""
import json
from functools import lru_cache
import numpy as np
import cv2
import recover as r


def validation_cells(x):
    cell=np.floor(x/4).astype(np.int64)
    return (cell[:,0]*29+cell[:,1]*71+cell[:,0]*cell[:,1])%7<2


def residual(x,y,a,b,K):
    rel=np.linalg.inv(b)@a
    R,t=rel[:3,:3],rel[:3,3]
    T=np.array([[0.,-t[2],t[1]],[t[2],0.,-t[0]],[-t[1],t[0],0.]])
    F=np.linalg.inv(K).T@T@R@np.linalg.inv(K)
    xx=np.column_stack([x,np.ones(len(x))])
    yy=np.column_stack([y,np.ones(len(x))])
    line=xx@F.T
    other=yy@F
    denom=np.sqrt(np.sum(line[:,:2]**2+other[:,:2]**2,axis=1))
    # Translation so small relative to floating-point precision can make epipolar direction undefined.
    if np.linalg.norm(t)<1e-7 or np.any(denom<=1e-15):
        return None
    return np.abs(np.sum(yy*line,axis=1))/denom


def main():
    _,db_path,_,_=r.dirs("static_keyframes")
    db=r.p.Database.open(db_path)
    @lru_cache(maxsize=64)
    def load(i):
        img=db.read_image_with_name(r.names[i])
        return db.read_keypoints(img.image_id)[:,:2], db.read_descriptors(img.image_id).data.astype(np.float32)
    key=set(json.loads((r.HERE/"static_keyframes.json").read_bytes())["keyframes"])
    estimated=np.asarray([v["c2w"] for v in json.loads((r.HERE/"dataset/alignment.json").read_bytes())["train"]])
    published=np.asarray([v["c2w"] for v in r.rows])
    K=np.array([[r.rows[0]["focal"],0,160.],[0,r.rows[0]["focal"],120.],[0,0,1.]])
    bf=cv2.BFMatcher(cv2.NORM_L2)
    out={}
    def ratios(a,b):
        return {x.queryIdx:x.trainIdx for x,y in bf.knnMatch(a,b,k=2) if x.distance<.74*y.distance}
    for lag in (1,2,12,59):
        pooled=[]
        candidates=[i for i in range(808-lag) if i not in key and i+lag not in key]
        failed=0
        for idx in np.unique(np.linspace(0,len(candidates)-1,min(len(candidates),140)).astype(int)):
            i=candidates[idx]; j=i+lag
            x,d=load(i);y,e=load(j)
            f,b=ratios(d,e),ratios(e,d)
            pairs=[(k,v) for k,v in f.items() if b.get(v)==k]
            if not pairs:continue
            ix,iy=np.array(pairs).T
            x,y=x[ix],y[iy]
            keep=validation_cells(x)&validation_cells(y)
            x,y=x[keep],y[keep]
            if not len(x):continue
            _,ind=np.unique(np.round(x,1),axis=0,return_index=True)
            x,y=x[ind],y[ind]
            a=residual(x,y,published[i],published[j],K)
            b=residual(x,y,estimated[i],estimated[j],K)
            if a is None or b is None:
                failed+=1
                continue
            pooled.extend(np.stack([a,b],axis=1).tolist())
        errors=np.array(pooled)
        out[str(lag)]=dict(matches=len(pooled),degenerate_pairs=failed,
                           original_median_px=float(np.median(errors[:,0])),recovered_median_px=float(np.median(errors[:,1])),
                           original_fraction_lt_1=float((errors[:,0]<1).mean()),recovered_fraction_lt_1=float((errors[:,1]<1).mean()),
                           original_p90_px=float(np.quantile(errors[:,0],.9)),recovered_p90_px=float(np.quantile(errors[:,1],.9)))
    db.close()
    (r.HERE/"epipolar.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":
    main()
