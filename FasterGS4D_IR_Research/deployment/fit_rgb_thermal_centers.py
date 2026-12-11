"""Fit three damped center updates on a native RGB-only FasterGS4D scene."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from fit_gaussian_center_update import PACK, center_jacobian
from fit_gaussian_ir_consensus import C0, read_bound, train_pairs
from gaussian_cpu_center_grad import center_grad
from gaussian_cpu_render import ROOT, HEIGHT, WIDTH, _rgb_sh, blend, project
from train_ir_detail_filter import sha

METHOD="rgb_thermal_alternation"
ARMS=("rgb_only","candidate","wrongtime")
HEADS=("candidate","wrongtime")
GUARD=.25
CHUNK=32768


def roots(split):
    return ROOT/f"reports/{METHOD}_20261118"/split, ROOT/"artifacts"/METHOD/split


def read_npz(path,key,digest,shape):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError(f"Changed parameter file {path}")
        f.seek(0)
        with np.load(f,allow_pickle=False) as z:
            if z.files!=[key]:
                raise ValueError(f"Unexpected fields in {path}")
            value=z[key]
    if value.shape!=shape or value.dtype!=np.float32 or not np.isfinite(value).all():
        raise ValueError(f"Invalid {key} parameters in {path}")
    return value


def darkness(sh0):
    color=np.clip(.5+C0*sh0[:,0,:],0,1)
    luminance=color @ np.array([.2126,.7152,.0722],np.float32)
    return np.clip(1-luminance/.2,0,1)


def accumulators(n,shared):
    # Three distinct normal equations even on the common first-round centers.
    return (np.zeros((n,3,3),np.float64),np.zeros((n,3,6),np.float64),
            np.zeros((n,1 if shared else 3),np.float64))


def accumulate(totals,ids,j,b,h,groups,shared):
    sb,sh,bound=totals
    if not all(np.isfinite(x).all() for x in (j,b,h)):
        raise ValueError("Nonfinite normal-equation inputs")
    u,v=j[:,0],j[:,1]
    norm=np.sqrt(np.sum(j*j,axis=(1,2)))
    active_union=np.zeros(len(ids),bool)
    for k,g in enumerate(groups):
        sb[ids,g]+=b[:,k,0,None]*u+b[:,k,1,None]*v
        huu,huv,hvv=h[:,k].T
        for c,(i,l) in enumerate(PACK):
            sh[ids,g,c]+=huu*u[:,i]*u[:,l]+huv*(u[:,i]*v[:,l]+v[:,i]*u[:,l])+hvv*v[:,i]*v[:,l]
        trace=huu+hvv
        if np.any(trace<0):
            raise ArithmeticError("Negative screen curvature")
        active=trace>0
        if shared:
            active_union|=active
        else:
            rows=ids[active]
            bound[rows,g]=np.maximum(bound[rows,g],norm[active])
    if shared:
        rows=ids[active_union]
        bound[rows,0]=np.maximum(bound[rows,0],norm[active_union])


def unpack(p):
    m=np.empty((len(p),3,3),np.float64)
    for i,(a,b) in enumerate(PACK):
        m[:,a,b]=m[:,b,a]=p[:,i]
    return m


def lin_solve(matrix,rhs):
    return np.linalg.solve(matrix,rhs[:,:,None])[:,:,0]


def protect_rgb(b,e):
    # Scale the direction before its norm-squared to preserve weak nonzero b.
    scale=np.max(np.abs(b),axis=1)
    d=b/np.where(scale>0,scale,1)[:,None]
    dot=np.sum(d*e,axis=1)
    n=np.sum(d*d,axis=1)
    negative=dot<0
    result=e.copy()
    result[negative]-=(dot[negative]/n[negative])[:,None]*d[negative]
    return result,negative


def solve_step(totals,base_dark,arm,shared):
    sb,sh,bound=totals
    g=ARMS.index(arm)
    out=np.empty((len(sb),3),np.float32)
    support=limited=removed=0
    max_raw=max_stored=0.
    for start in range(0,len(sb),CHUNK):
        at=slice(start,min(start+CHUNK,len(sb)))
        rgb_group=0 if shared else g
        hr=unpack(sh[at,rgb_group])
        br=sb[at,rgb_group]
        lam=.05*np.trace(hr,axis1=1,axis2=2)/3+.001
        hr[:,range(3),range(3)]+=lam[:,None]
        d=lin_solve(hr,br)
        if shared and g:
            ht=unpack(sh[at,g])
            resid=sb[at,g]-(ht@d[:,:,None])[:,:,0]
            e=lin_solve(hr+.1*ht,.1*resid)
            e,negative=protect_rgb(br,e)
            removed+=int(negative.sum())
            d+=base_dark[at,None]*e
        limit=bound[at,0 if shared else g]
        if np.any((limit==0)&np.any(d!=0,axis=1)):
            raise ArithmeticError("Nonzero update on a point without curvature support")
        d*=.25
        demand=limit*np.linalg.norm(d,axis=1)
        d*=(GUARD/np.maximum(GUARD,demand))[:,None]
        saved=d.astype(np.float32)
        realized=limit*np.linalg.norm(saved.astype(np.float64),axis=1)
        rounded=realized>GUARD
        if rounded.any():
            saved[rounded]*=np.nextafter(np.float32(1),np.float32(0))
            realized=limit*np.linalg.norm(saved.astype(np.float64),axis=1)
        if not np.isfinite(saved).all() or np.any(realized>GUARD):
            raise ArithmeticError("Nonfinite or out-of-trust-region saved step")
        out[at]=saved
        limited+=int(np.count_nonzero(demand>GUARD))
        support+=int(np.count_nonzero(limit))
        max_raw=max(max_raw,float(demand.max(initial=0)))
        max_stored=max(max_stored,float(realized.max(initial=0)))
    return out,dict(positive_curvature_points=support,step_limited_points=limited,
                    inverse_rgb_projection_removed_points=removed,max_before_cap_px=max_raw,max_stored_bound_px=max_stored,
                    nonzero_step_points=int(np.any(out!=0,axis=1).sum()),step_sha256=hashlib.sha256(memoryview(out).cast("B")).hexdigest())


def bind(split):
    from gaussian_rgb_base import rgb_paths, verified_calibration
    from gaussian_cpu_geometry import load_model
    report,art=roots(split)
    headfile=report/"heads.json"
    head=json.loads(headfile.read_bytes())
    ckpt,_,manifest=rgb_paths(split)
    verified_calibration(split)
    pairs=train_pairs(manifest,split)
    model=load_model(ckpt["path"],ckpt["sha256"],rgb_only=True)
    directory=art/"heads"
    if (head["schema"]!=METHOD+".heads.v1" or head["status"]!="complete" or head["split"]!=split
            or head["checkpoint_sha256"]!=ckpt["sha256"] or head["manifest_sha256"]!=sha(manifest)
            or head["optimization_views"]!=len(pairs) or head["point_count"]!=len(model["means"])
            or head["protocol_sha256"]!=sha(ROOT/"reports/RGB_THERMAL_ALTERNATION_PROTOCOL_zh.md")
            or Path(head["weights_dir"]).resolve()!=directory.resolve()
            or set(head["weights_sha256"])!=set(HEADS)):
        raise ValueError("Thermal heads do not match pure RGB model and optimization fold")
    thermal_inputs=head["inputs_sha256"]
    if {Path(k).resolve() for k in thermal_inputs}!={Path(row["thermal"]).resolve() for row,_,_,_ in pairs}:
        raise ValueError("Thermal heads used a different set of optimization images")
    for i,(used,(row,camera,frame,shifted)) in enumerate(zip(head["inputs"],pairs,strict=True)):
        if (used["row"],used["camera"],used["original_frame"],used["wrong_frame"],
                Path(used["thermal"]),Path(used["wrong_thermal"]))!=(i,camera,frame,(frame+368)%736,Path(row["thermal"]),Path(shifted)):
            raise ValueError(f"Thermal head training pair changed at row {i}")
    if any(sha(p)!=d for p,d in head["source_sha256"].items()):
        raise ValueError("Thermal fitting source changed")
    heads={a:read_npz(directory/f"{a}.npz","thermal_dc",head["weights_sha256"][a],(len(model["means"]),1,3)) for a in HEADS}
    check=ROOT/"reports/gaussian_cpu_center_grad_20261118/verification.json"
    verification=json.loads(check.read_bytes())
    if not verification["passed"] or any(sha(ROOT/p)!=d for p,d in verification["sources_sha256"].items()):
        raise ValueError("Unverified CPU center-gradient backend")
    deps=[Path(__file__).resolve(),manifest,headfile,check,ROOT/"reports/RGB_THERMAL_ALTERNATION_PROTOCOL_zh.md",
          ROOT/f"reports/gaussian_rgb_base_20261118/{split}.json",ROOT/f"reports/gaussian_rgb_base_20261118/{split}_process.json",
          *(Path(__file__).with_name(name) for name in ("fit_gaussian_center_update.py","fit_gaussian_ir_consensus.py",
          "train_ir_detail_filter.py","prepare_ir_wrongtime.py","gaussian_rgb_base.py","gaussian_cpu_render.py","gaussian_cpu_geometry.py"))]
    sources={str(p):sha(p) for p in deps}
    sources.update({str((ROOT/p).resolve()):d for p,d in verification["sources_sha256"].items()})
    return model,heads,pairs,ckpt,manifest,headfile,head,sources


def fit(split):
    started=time.monotonic()
    utc=datetime.now(timezone.utc).isoformat()
    root,art=roots(split)
    result=root/"training.json"
    if result.exists() or (art/"centers").exists() or (art/"first_step").exists():
        raise FileExistsError("Existing geometry fit outputs")
    model,heads,pairs,ckpt,manifest,headfile,head,sources=bind(split)
    dark=darkness(model["sh0"])
    deltas={g:np.zeros_like(model["means"],subok=False) for g in ARMS}
    image_sha={}
    inputs=[dict(row=i,camera=camera,original_frame=t,wrong_frame=(t+368)%736,rgb=row["rgb"],thermal=row["thermal"],
                 wrong_thermal=wrong) for i,(row,camera,t,wrong) in enumerate(pairs)]
    rounds=[]
    artifacts={}
    with tempfile.TemporaryDirectory(prefix="geometry-",dir=art) as tmp:
        stage=Path(tmp)
        for epoch in range(3):
            begin=time.monotonic()
            shared=epoch==0
            models=[model] if shared else [dict(model,means=np.add(model["means"],deltas[g],dtype=np.float32)) for g in ARMS]
            totals=accumulators(len(dark),shared)
            calls=0
            fragments=0
            replay_max=0.
            for i,(row,camera,t,wrong) in enumerate(pairs):
                target=read_bound(row["rgb"],image_sha)
                if shared:
                    target=np.dstack((target,read_bound(row["thermal"],image_sha),read_bound(wrong,image_sha)))
                for s,scene in enumerate(models):
                    ids,splat,pos=project(scene,row)
                    color=_rgb_sh(scene,ids,pos)
                    if shared:
                        color=np.column_stack((color,*(np.maximum(0,.5+C0*heads[g][ids,0]) for g in HEADS)))
                    rendered,_=blend(splat,color,np.zeros(color.shape[1],np.float32),HEIGHT,WIDTH)
                    b,h,stats=center_grad(splat,color,rendered,target)
                    if not np.isfinite(stats["forward_max_abs_difference"]):
                        raise ArithmeticError("Nonfinite reverse-compositing replay")
                    accumulate(totals,ids,center_jacobian(scene,ids,row),b,h,range(3) if shared else (s,),shared)
                    calls+=1
                    fragments+=stats["accepted_fragments"]
                    replay_max=max(replay_max,stats["forward_max_abs_difference"])
                if (i+1)%32==0 or i+1==len(pairs):
                    print(f"{split} center round {epoch+1}: {i+1}/{len(pairs)} views",flush=True)
            if shared and any(image_sha.get(str(Path(p)))!=d and image_sha.get(p)!=d for p,d in head["inputs_sha256"].items()):
                raise ValueError("Head fitting and geometry fitting observed different thermal PNG bytes")
            subdir="first_step" if shared else ("centers" if epoch==2 else None)
            if subdir:
                (stage/subdir).mkdir()
                artifacts[subdir]={}
            stats_arm={}
            for g in ARMS:
                step,stats_arm[g]=solve_step(totals,dark,g,shared)
                deltas[g]=np.add(deltas[g],step,dtype=np.float32)
                stats_arm[g]["total_delta_sha256"]=hashlib.sha256(memoryview(deltas[g]).cast("B")).hexdigest()
                stats_arm[g]["nonzero_total_points"]=int(np.any(deltas[g]!=0,axis=1).sum())
                if subdir:
                    path=stage/subdir/f"{g}.npz"
                    np.savez_compressed(path,delta_means=deltas[g])
                    artifacts[subdir][g]=sha(path)
            rounds.append(dict(round=epoch+1,modality="RGB+separate frozen heat heads" if shared else "RGB only",
                               views=len(pairs),gradient_calls=calls,accepted_fragments=fragments,max_replay_error=replay_max,
                               arms=stats_arm,seconds=time.monotonic()-begin))
            del totals,models
        if len(image_sha)!=2*len(pairs) or any(sha(p)!=d for p,d in sources.items()):
            raise ValueError("Incomplete training inputs or changed source")
        for k in ("first_step","centers"):
            (stage/k).rename(art/k)
    rec=dict(schema=METHOD+".training.v1",status="complete",split=split,checkpoint_path=str(ckpt["path"]),checkpoint_sha256=ckpt["sha256"],
             manifest_path=str(manifest),manifest_sha256=sha(manifest),optimization_views=len(pairs),optimization_epochs=3,point_count=len(dark),
             arms=ARMS,weights_dir=str(art/"centers"),weights_sha256=artifacts["centers"],first_step_dir=str(art/"first_step"),
             first_step_sha256=artifacts["first_step"],heads_receipt=str(headfile),heads_receipt_sha256=sha(headfile),
             thermal_sidecars_sha256=head["weights_sha256"],inputs=inputs,training_image_sha256=image_sha,rounds=rounds,source_sha256=sources,
             cpu_threads=1,started_utc=utc,seconds=time.monotonic()-started,pid=os.getpid(),numpy=np.__version__,
             dark_gain_nonzero=int(np.count_nonzero(dark)),trust_px=GUARD)
    with result.open("x",encoding="utf8") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
    print(f"Saved first and final three-arm center updates in {rec['seconds']:.1f}s",flush=True)


def self_check():
    rng=np.random.default_rng(20261118)
    n=43
    ids=np.arange(n)
    gains=np.linspace(0,1,n,dtype=np.float32)
    refh=np.zeros((n,3,3,3))
    refb=np.zeros((n,3,3))
    maxj=np.zeros(n)
    total=accumulators(n,True)
    for _ in range(3):
        j=rng.normal(size=(n,2,3))*5
        D=rng.normal(size=(n,3,3,2))
        D[0,:,]=0
        D[1,0]=0
        y=rng.normal(size=(n,3,3))*10
        b=np.einsum("ngci,ngc->ngi",D,y)
        h=np.einsum("ngci,ngcj->ngij",D,D)
        accumulate(total,ids,j,b,h[:,:,[0,0,1],[0,1,1]],range(3),True)
        dj=D@j[:,None]
        refh+=np.einsum("ngci,ngcj->ngij",dj,dj)
        refb+=np.einsum("ngci,ngc->ngi",dj,y)
        maxj=np.maximum(maxj,np.where(np.any(D!=0,axis=(1,2,3)),np.linalg.norm(j,axis=(1,2)),0))
    for a,arm in enumerate(ARMS):
        saved,rec=solve_step(total,gains,arm,True)
        for i in ids:
            damping=np.eye(3)*(.001+.05*np.trace(refh[i,0])/3)
            d=np.linalg.solve(refh[i,0]+damping,refb[i,0])
            if a:
                e=np.linalg.solve(refh[i,0]+.1*refh[i,a]+damping,.1*(refb[i,a]-refh[i,a]@d))
                force=refb[i,0]
                if force @ e<0:
                    e-=force*(force@e)/(force@force)
                d+=float(gains[i])*e
            step=.25*d
            step*=GUARD/max(GUARD,np.linalg.norm(step)*maxj[i])
            np.testing.assert_allclose(saved[i],step,atol=1e-8,rtol=1e-6)
        assert rec["max_stored_bound_px"]<=GUARD and rec["step_limited_points"]>0
        if a:
            assert rec["inverse_rgb_projection_removed_points"]>0
    # Pure RGB later rounds use distinct geometry per arm and exclude thermal.
    t2=accumulators(n,False)
    for g in range(3):
        j=rng.normal(size=(n,2,3))
        D=rng.normal(size=(n,3,2))
        b=np.einsum("nci,nc->ni",D,rng.normal(size=(n,3)))
        h=D.transpose(0,2,1)@D
        accumulate(t2,ids,j,b[:,None],h[:,None,[0,0,1],[0,1,1]],(g,),False)
        actual,_=solve_step(t2,gains,ARMS[g],False)
        dj=D@j
        hf=dj.transpose(0,2,1)@dj
        hf[:,range(3),range(3)]+=(.001+.05*np.trace(hf,axis1=1,axis2=2)/3)[:,None]
        ordinary=.25*lin_solve(hf,np.einsum("nai,na->ni",j,b))
        ordinary*=(GUARD/np.maximum(GUARD,np.linalg.norm(j,axis=(1,2))*np.linalg.norm(ordinary,axis=1)))[:,None]
        np.testing.assert_allclose(actual,ordinary,rtol=1e-6,atol=1e-8)
    a=darkness(np.array([[[-.5/C0]*3],[[0.]*3],[[(-.4)/C0]*3]],np.float32))
    np.testing.assert_allclose(a,[1,0,.5],atol=1e-6)
    print(json.dumps(dict(passed=True,independent_modalities=True,zero_and_opposed_rgb_force_tested=True,
                          first_round_shared_cap=True,pure_rgb_rounds_checked=True,real_images_read=0)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split",choices=("seed0","seed1","official"),default="seed0")
    cli.add_argument("--self-check",action="store_true")
    args=cli.parse_args()
    self_check() if args.self_check else fit(args.split)
