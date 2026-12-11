"""Use training RGB matches to test rigid background homographies, by camera and time lag."""
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "1"
if os.name == "nt":
    dll = Path(sys.prefix)/"Library/bin"
    handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
import cv2
import numpy as np

cv2.setNumThreads(2)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/"data/generalization_20261124/PourHotWater"
rows = json.loads((DATA/"alignment.json").read_bytes())["train"]
assert len(rows)==808 and all(row["timestamp"] == i/808 for i,row in enumerate(rows))
W, H = 320, 240
CORNERS = np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])
features, digests = {}, {}


def region(uv):
    x,y = uv.T
    far = (y < .45*H) & ((x < W*.24) | (x > W*.76))
    near = y > .81*H
    return np.where(far, 1, np.where(near, 2, 0))


def load_features():
    sift = cv2.SIFT_create(nfeatures=1300, contrastThreshold=.015)
    yy,xx = np.mgrid[:H,:W]
    mask = (region(np.stack([xx.ravel(),yy.ravel()],axis=1)).reshape(H,W)>0).astype(np.uint8)*255
    for i,row in enumerate(rows):
        raw = (DATA/"rgb"/row["rgb"]).read_bytes()
        digests[row["rgb"]] = hashlib.sha256(raw).hexdigest()
        gray = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        kp, desc = sift.detectAndCompute(gray,mask)
        uv = np.array([k.pt for k in kp],dtype=np.float32)
        features[i] = (uv,desc)


def match(a,b):
    pa, da = features[a]
    pb, db = features[b]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    def ratio(da,db):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(da,db,k=2) if m.distance < .78*n.distance}
    f, back = ratio(da,db),ratio(db,da)
    pairs = [(i,j) for i,j in f.items() if back.get(j)==i]
    if not pairs:
        return np.empty((0,2),np.float32),np.empty((0,2),np.float32)
    left,right = np.array(pairs).T
    x, y = pa[left],pb[right]
    # Duplicate SIFT orientations at one keypoint must not enter opposite fit/validation splits.
    _, ix=np.unique(np.round(x,2),axis=0,return_index=True)
    x,y = x[ix],y[ix]
    good=(region(x)==region(y)) & (region(x)!=0)
    return x[good],y[good]


def independent_split(uv):
    # A keypoint and any nearly identical orientations live in the same 3-pixel cell.
    cell=np.floor(uv/3).astype(np.int64)
    return (cell[:,0]*29 + cell[:,1]*71 + cell[:,0]*cell[:,1]) % 7 < 2


def apply(h, coords):
    homogeneous=np.column_stack([coords, np.ones(len(coords))]) @ h.T
    with np.errstate(divide="ignore",invalid="ignore"):
        uv=homogeneous[:,:2]/homogeneous[:,2:]
    return np.nan_to_num(uv,nan=1e6,posinf=1e6,neginf=-1e6)


def fit(x,y):
    if len(x)<6:
        return None,0
    cv2.setRNGSeed(1701)
    h,inside=cv2.findHomography(x,y,cv2.RANSAC,1.6,maxIters=1500,confidence=.995)
    if h is None or np.sum(inside)<6 or np.linalg.cond(h)>1e8:
        return None,0
    return h/h[2,2], int(np.sum(inside))


def ref_rotation(a,b):
    ca,cb=(np.array(rows[i]["c2w"])[:3,:3] for i in (a,b))
    def K(i):
        f=rows[i]["focal"]
        return np.array([[f,0,159.5],[0,f,119.5],[0,0,1]])
    return K(b) @ cb.T @ ca @ np.linalg.inv(K(a))


class Pair:
    def __init__(self,a,b):
        x,y=match(a,b)
        val=independent_split(x)
        reg=region(x)
        self.H,self.nfit=fit(x[~val],y[~val])
        self.by_plane={}
        for plane in (1,2):
            mask=(~val)&(reg==plane)
            self.by_plane[plane]=fit(x[mask],y[mask])[0]
        self.test_x,self.test_y,self.region=x[val],y[val],reg[val]
        self.rotation=ref_rotation(a,b)
        self.matches=len(x)
        self.cameras=(a,b)


cache={}
def pair(a,b):
    k=(a,b)
    if k not in cache:
        assert (a%2)==(b%2)
        cache[k]=Pair(a,b)
    return cache[k]


def stats(values):
    values=np.asarray(values)
    return dict(n=len(values),p50=float(np.median(values)),p90=float(np.quantile(values,.9)),
                pct_lt_2=float(np.mean(values<2))) if len(values) else dict(n=0)


def summarize(pairs, h_getter=None):
    all_errors={g:{m:[] for m in ("one_H","plane_H","calibrated_rotation")} for g in ("wall","table")}
    per_pair=[]
    for p in pairs:
        h = p.H if h_getter is None else h_getter(p)
        row=dict(a=p.cameras[0],b=p.cameras[1],mutual_matches=p.matches,fit_inliers=p.nfit)
        for plane,key in ((1,"wall"),(2,"table")):
            idx=p.region==plane
            x,y=p.test_x[idx],p.test_y[idx]
            row[key]={"independent_matches":len(x)}
            for k,matrix in (("one_H",h),("plane_H",p.by_plane[plane]),("calibrated_rotation",p.rotation)):
                if matrix is not None and len(x):
                    errors=np.minimum(1000,np.linalg.norm(apply(matrix,x)-y,axis=1))
                    all_errors[key][k].extend(errors.tolist())
                    row[key][k+"_p50"]=float(np.median(errors))
        per_pair.append(row)
    result={k:{m:stats(err) for m,err in group.items()} for k,group in all_errors.items()}
    result.update(pairs=len(pairs),both_regions_with_at_least_3=sum(min(x["wall"]["independent_matches"],x["table"]["independent_matches"])>=3 for x in per_pair),
                  robust_fit_success=sum(p.H is not None for p in pairs))
    return result,per_pair


def midpoint(h):
    dst=(CORNERS+apply(h,CORNERS))*.5
    out=cv2.getPerspectiveTransform(CORNERS,dst.astype(np.float32))
    return out/out[2,2]


def main():
    load_features()
    summary={}
    detail={}
    close_h=np.full((808,3,3),np.nan)
    next_h=np.full_like(close_h,np.nan)
    for side,parity in (("left",0),("right",1)):
        obs=np.arange(parity,808,2,dtype=int).tolist()
        assert all(("_"+side+"_") in rows[i]["rgb"] for i in obs)
        result={}
        for n in (1,2,4,8,16,32,64,128,256):
            # Cover the full sequence at each lag. All adjacent transforms are needed for interpolation.
            starts=np.arange(len(obs)-n) if n==1 else np.unique(np.linspace(0,len(obs)-n-1,50).astype(int))
            selected=[pair(obs[k],obs[k+n]) for k in starts]
            result[str(n*2)],detail[f"{side}-{n*2}"]=summarize(selected)
        # Freeze a central reference before matching. Evaluate if a single H is supported for the entire sequence.
        ref=obs[len(obs)//2]
        across=[pair(ref,i) for i in obs if i!=ref]
        result["central_reference"],detail[side+"-central"]=summarize(across)
        result["reference_train_index"]=ref
        # Simulate an unseen midpoint using two bracketing training images and validate with an independent middle train image.
        valsets=[]
        midpoint_mats={}
        for k in np.unique(np.linspace(0,len(obs)-3,68).astype(int)):
            a,m,b=obs[k:k+3]
            ab=pair(a,b)
            am,bm=pair(a,m),pair(b,m)
            for key,probe,h in ((0,am,ab.H),(1,bm,None if ab.H is None else np.linalg.inv(ab.H))):
                if h is not None:
                    midpoint_mats[probe.cameras]=midpoint(h)
                    valsets.append(probe)
        result["simulated_midpoint"],detail[side+"-midpoint"]=summarize(valsets,lambda p:midpoint_mats[p.cameras])
        for a,b in zip(obs,obs[1:]):
            h=pair(a,b).H
            if h is not None:
                close_h[a]=midpoint(h)
                next_h[a]=midpoint(np.linalg.inv(h))
        summary[side]=result
    # Index i is the first training image for that side. H maps its (or the next training image i+2's)
    # observed pixel coordinate into the estimated midpoint i+1 of that same physical camera.
    np.savez_compressed(HERE/"local_homographies.npz",from_i_to_i_plus_1=close_h,
                        from_i_plus_2_to_i_plus_1=next_h)
    (HERE/"pair_details.json").write_text(json.dumps(detail,separators=(",",":"))+"\n",encoding="utf8")
    result=dict(source="official training RGB only",sha256_input_rgb=digests,summary=summary)
    (HERE/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    for s in ("left","right"):
        print(s,[(d,summary[s][d]["wall"]["one_H"],summary[s][d]["table"]["one_H"]) for d in ("2","16","64","256","central_reference","simulated_midpoint")],flush=True)


if __name__=="__main__":
    main()
