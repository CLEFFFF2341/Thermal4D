"""Quantify non-planar parallax in the supplied training camera poses using the initial static cloud."""
import json
import numpy as np
from plyfile import PlyData
import check as c

v=PlyData.read(c.DATA/"points3d.ply")["vertex"].data
pts=np.column_stack([v[k] for k in "xyz"])


def project(i):
    mat=np.array(c.rows[i]["c2w"])
    d=(pts-mat[:3,3])@mat[:3,:3]
    uv=d[:,:2]/np.maximum(.01,d[:,2:])*c.rows[i]["focal"]+[159.5,119.5]
    ok=(d[:,2]>.2)&(uv[:,0]>=1)&(uv[:,0]<319)&(uv[:,1]>=1)&(uv[:,1]<239)
    return uv.astype(np.float32), ok


def main():
    result={}
    for side,parity in (("left",0),("right",1)):
        obs=np.arange(parity,808,2)
        result[side]={}
        for lag in (1,2,4,8,16,32,64,128,256):
            group={g:{m:[] for m in ("one_H","pure_rotation")} for g in ("wall","table")}
            kept=0
            translations=[]
            for j in np.unique(np.linspace(0,len(obs)-lag-1,50).astype(int)):
                a,b=obs[j],obs[j+lag]
                ca,cb=[np.array(c.rows[i]["c2w"])[:3,3] for i in (a,b)]
                translations.append(np.linalg.norm(ca-cb))
                x,vx=project(a);y,vy=project(b)
                reg=c.region(x)
                both=vx & vy & (reg==c.region(y)) & (reg>0)
                x,y,reg=x[both],y[both],reg[both]
                if len(x)<12:
                    continue
                # Fixed stratified decimation bounds runtime and preserves independent spatial-cell split.
                step=max(1,len(x)//500)
                x,y,reg=x[::step],y[::step],reg[::step]
                test=c.independent_split(x)
                h,_=c.fit(x[~test],y[~test])
                if h is None:
                    continue
                kept+=1
                for n,g in ((1,"wall"),(2,"table")):
                    good=test&(reg==n)
                    for label,mat in (("one_H",h),("pure_rotation",c.ref_rotation(a,b))):
                        errors=np.linalg.norm(c.apply(mat,x[good])-y[good],axis=1)
                        group[g][label].extend(errors.tolist())
            result[side][str(2*lag)]={g:{m:c.stats(val) for m,val in mm.items()} for g,mm in group.items()}
            result[side][str(2*lag)].update(usable_pairs=kept,median_published_camera_translation=float(np.median(translations)))
    (c.HERE/"parallax.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    for s in result:
        print(s,[(lag,round(result[s][lag]["median_published_camera_translation"],2),{r:result[s][lag][r]["one_H"].get("p90") for r in ("wall","table")}) for lag in ("2","16","64","256")])


if __name__=="__main__":
    main()
