"""Fit native RGB SH0 with pixel and registered directional-gradient observations."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from fit_gaussian_ir_consensus import C0, read_bound, train_pairs
from gaussian_cpu_adjoint import backproject
from gaussian_cpu_render import ROOT, HEIGHT, WIDTH, _rgb_sh, blend, load_model, project, split_paths
from run_center_mixture_split import read, sha, write

ARMS=("candidate","raw_ir","wrongtime","rgb_orientation","isotropic","rgb_pixel")
SCALES=(.25,.5,1.)
REPORTS=ROOT/"reports/registered_ir_structure_20261118"
ARTIFACTS=ROOT/"artifacts/registered_ir_structure"
PROTOCOL=ROOT/"reports/REGISTERED_IR_STRUCTURE_PROTOCOL_zh.md"


def bind(split, manifest, checkpoint):
    import registered_structure_loss as loss
    import registered_ir_training_operator as op
    base_path=REPORTS/split/"base_calibration.json"
    base=read(base_path)
    if (base["split"]!=split or base["pass"] is not True or len(base["frames"])!=4
            or not all(f["passed"] for f in base["frames"]) or base["checkpoint_sha256"]!=checkpoint["sha256"]
            or base["manifest_sha256"]!=sha(manifest)):
        raise ValueError("Pure forward renderer did not pass the four native IR-checkpoint views")
    check=ROOT/"reports/gaussian_cpu_adjoint_20261118/verification.json"
    back=read(check)
    if back["returncode"]!=0 or not back["bindings_unchanged"]:
        raise ValueError("Visibility adjoint was not verified")
    sources={**base["sources"],**{str((ROOT/p).resolve()):d for p,d in back["bindings_sha256"].items()}}
    operator=op.load_operator(split)
    for p in (base_path,check,manifest,PROTOCOL,op.operator_path(split),op.verification_path(split),
              Path(__file__),Path(loss.__file__),Path(op.__file__),Path(__file__).with_name("ir_training_registration.py"),
              Path(__file__).with_name("fit_gaussian_ir_consensus.py"),Path(__file__).with_name("prepare_ir_wrongtime.py"),
              Path(__file__).with_name("train_ir_detail_filter.py")):
        sources[str(Path(p).resolve())]=sha(p)
    if any(sha(path)!=d for path,d in sources.items()):
        raise ValueError("A calibrated source changed")
    return loss,operator,base_path,sources


def sample(pair,model,op,loss,digests):
    row,cam,t,wrong=pair
    if (Path(row["thermal"]).resolve()!=op.source(cam,t,"correct").resolve()
            or Path(wrong).resolve()!=op.source(cam,t,"wrongtime").resolve()):
        raise ValueError("Operator and optimization-row thermal identities differ")
    rgb,ir,shifted=(read_bound(p,digests) for p in (row["rgb"],row["thermal"],wrong))
    metrics=loss.make_metrics(rgb,ir,shifted,op.displacement(cam,t,"correct"),op.displacement(cam,t,"wrongtime"))
    ids,splats,camera=project(model,row)
    return rgb,metrics,ids,splats,camera


def candidates(model,ids,camera,proposals):
    """Re-evaluate native SH, including the pointwise lower clamp, for each proposal scale."""
    subset={name:model[name][ids] for name in ("means","sh0","shrest")}
    subset["sh_degree"]=model["sh_degree"]
    local=np.arange(len(ids))
    base=subset["sh0"]
    cols=[]
    for arm in ARMS:
        delta=proposals[arm][ids]
        for scale in SCALES:
            subset["sh0"]=np.add(base,np.float32(scale)*delta,dtype=np.float32)
            cols.append(_rgb_sh(subset,local,camera))
    return np.column_stack(cols)


def fit(split):
    start=time.monotonic()
    utc=datetime.now(timezone.utc).isoformat()
    receipt=REPORTS/split/"training.json"
    weights=ARTIFACTS/split/"weights"
    if receipt.exists():
        raise FileExistsError(receipt)
    checkpoint,_,manifest=split_paths(split)
    loss,operator,base_path,sources=bind(split,manifest,checkpoint)
    pairs=train_pairs(manifest,split)
    model=load_model(checkpoint["path"],checkpoint["sha256"])
    n=len(model["means"])
    force=np.zeros((n,len(ARMS),3),np.float64)
    support=np.zeros((n,3),np.float64)
    totals=np.zeros((len(ARMS),1+len(SCALES),2),np.float64)
    images={}
    for i,pair in enumerate(pairs,1):
        gt,metrics,ids,splats,camera=sample(pair,model,operator,loss,images)
        col=_rgb_sh(model,ids,camera)
        image,_=blend(splats,col,np.zeros(3,np.float32),HEIGHT,WIDTH)
        residual=gt-image
        response=np.concatenate([loss.normal_residual(residual,metrics[arm]) for arm in ARMS],axis=2)
        projected,mass,_=backproject(splats,response)
        active=col>0
        force[ids]+=projected.reshape(len(ids),len(ARMS),3)*active[:,None,:]
        support[ids]+=mass[:,None]*active
        for j,arm in enumerate(ARMS):
            totals[j,0]+=loss.objective_terms(residual,metrics[arm])
        if i%64==0 or i==len(pairs):
            print(f"{split} training adjoint {i}/{len(pairs)}",flush=True)
    proposals={}
    penalty={}
    for j,arm in enumerate(ARMS):
        radiance=np.clip(force[:,j]/(support+1.),-.1,.1).astype(np.float32)
        delta=np.ascontiguousarray((radiance/C0)[:,None,:])
        if not np.isfinite(delta).all():
            raise ArithmeticError("Nonfinite native SH proposal")
        proposals[arm]=delta
        penalty[arm]=float(np.einsum("ijk,ijk->",delta,delta,dtype=np.float64))*float(C0)**2
    del force,support
    for i,pair in enumerate(pairs,1):
        gt,metrics,ids,splats,camera=sample(pair,model,operator,loss,images)
        features=candidates(model,ids,camera,proposals)
        imgs,_=blend(splats,features,np.zeros(features.shape[1],np.float32),HEIGHT,WIDTH)
        batch=imgs.reshape(HEIGHT,WIDTH,len(ARMS),len(SCALES),3)
        for j,arm in enumerate(ARMS):
            for k in range(len(SCALES)):
                residual=gt-batch[:,:,j,k,:]
                totals[j,k+1]+=loss.objective_terms(residual,metrics[arm])
        if i%64==0 or i==len(pairs):
            print(f"{split} exact training scale selection {i}/{len(pairs)}",flush=True)
    if (not np.isfinite(totals).all() or len(images)!=2*len(pairs)
            or any(sha(p)!=d for p,d in sources.items())):
        raise ValueError("Incomplete training image identities, nonfinite loss, or a changed source")
    scales=(0.,*SCALES)
    hashes,chosen,history={},{},{}
    weights.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=weights) as temp:
        for j,arm in enumerate(ARMS):
            records=[]
            for k,scale in enumerate(scales):
                pixel,directional=totals[j,k]
                ridge=penalty[arm]*scale**2
                records.append(dict(scale=scale,pixel_squared_error=pixel,directional_squared_error=directional,
                                    penalty=ridge,total=pixel+directional+ridge))
            best=min(records,key=lambda v:v["total"])
            chosen[arm]=best["scale"]
            history[arm]=records
            p=Path(temp)/f"{arm}.npz"
            np.savez_compressed(p,delta_sh0=np.float32(chosen[arm])*proposals[arm])
            hashes[arm]=sha(p)
            dest=weights/p.name
            if dest.exists():
                if sha(dest)!=hashes[arm]:
                    raise FileExistsError(dest)
            else:
                p.rename(dest)
    inputs=[dict(row=i,camera=cam,original_frame=t,wrong_frame=(t+368)%736,rgb=row["rgb"],thermal=row["thermal"],
                 wrong_thermal=other) for i,(row,cam,t,other) in enumerate(pairs)]
    result=dict(schema="registered_ir_structure.training.v1",split=split,status="complete",arms=ARMS,point_count=n,
                optimization_views=len(pairs),optimization_passes=2,checkpoint_path=checkpoint["path"],
                checkpoint_sha256=checkpoint["sha256"],manifest_path=str(manifest),manifest_sha256=sha(manifest),
                base_calibration=str(base_path),base_calibration_sha256=sha(base_path),source_sha256=sources,
                inputs=inputs,training_image_sha256=images,weights_dir=str(weights.resolve()),weights_sha256=hashes,
                scales=chosen,training_objective=history,threads=1,numpy=np.__version__,
                started_utc=utc,finished_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),seconds=time.monotonic()-start)
    write(receipt,result)
    print(f"Saved six native SH0 updates; chosen scales {chosen}",flush=True)


def self_check():
    import registered_structure_loss as loss
    rng=np.random.default_rng(208)
    n=6
    model=dict(means=rng.uniform(1,2,(n,3)).astype(np.float32),sh_degree=3,
               sh0=np.full((n,1,3),-.35/C0,np.float32),
               shrest=rng.normal(0,.04,(n,15,3)).astype(np.float32))
    ids=np.arange(n)[::-1].copy()
    xy=rng.uniform([112,90],[180,127],(n,2))
    splats=np.column_stack((xy,np.tile([.03,0.,.04,.8],(n,1)))).astype(np.float32)
    camera=np.zeros(3,np.float32)
    color=_rgb_sh(model,ids,camera)
    rendered,_=blend(splats,color,np.zeros(3,np.float32),HEIGHT,WIDTH)
    target,_=blend(splats,.85*color,np.zeros(3,np.float32),HEIGHT,WIDTH)
    metrics=loss.make_metrics(target,target,np.roll(target,3,axis=0),(0,0),(4,0))
    proposals={}
    for arm in ARMS:
        force,mass,_=backproject(splats,loss.normal_residual(target-rendered,metrics[arm]))
        raw=np.zeros((n,1,3),np.float32)
        raw[ids,0,:]=(np.clip(force*(color>0)/(1+mass[:,None]*(color>0)),-.1,.1)/C0).astype(np.float32)
        proposals[arm]=raw
    cols=candidates(model,ids,camera,proposals)
    packed,_=blend(splats,cols,np.zeros(cols.shape[1],np.float32),HEIGHT,WIDTH)
    packed=packed.reshape(HEIGHT,WIDTH,len(ARMS),len(SCALES),3)
    for j,arm in enumerate(ARMS):
        initial=loss.objective(target-rendered,metrics[arm])
        values=[]
        for k,t in enumerate(SCALES):
            moved=dict(model,sh0=model["sh0"]+np.float32(t)*proposals[arm])
            single,_=blend(splats,_rgb_sh(moved,ids,camera),np.zeros(3,np.float32),HEIGHT,WIDTH)
            np.testing.assert_array_equal(packed[:,:,j,k,:],single)
            values.append(loss.objective(target-single,metrics[arm])+np.sum((C0*t*proposals[arm])**2,dtype=np.float64))
        if not min(values)<initial:
            raise AssertionError(f"No improving bounded scale on the known synthetic target for {arm}")
    print("Verified six visibility adjoints on a synthetic target and 18 exact native SH renders.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",choices=("seed0","seed1","official"))
    mode.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    self_check() if args.self_check else fit(args.split)
