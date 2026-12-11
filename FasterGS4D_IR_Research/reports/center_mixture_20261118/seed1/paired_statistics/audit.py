"""Independent seed1 verification from all 12 scored PNG sets; matched temporal intervals on 92 views."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
HERE=Path(__file__).resolve().parent
RUN=HERE.parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/"deployment"))
from PIL import Image
import numpy as np
from compare_results import paired_block_bootstrap
from evaluate_temporal_anchor_filter import reference_functions, METRIC_SOURCE, psnr

ROI="dark_thermal_structure"
MODELS=("identity","val_rgb","val_uniform","full_candidate","full_curvature_only","full_rgb_only","full_wrongtime",
        "candidate","curvature_only","rgb_only","wrongtime","cpu_base")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    start=time.monotonic()
    q=RUN/"quality"
    files=[q/"result.json",q/"inputs.json",q/"per_view.json",RUN/"render/render.json",RUN/"training.json"]
    result,inp,arch,render,fit=[json.loads(p.read_bytes()) for p in files]
    if (result["method"]!=inp["method"] or inp["method"]!="center_mixture" or
            any(d["split"]!="seed1" for d in (result,inp,render,fit)) or
            result["inputs_sha256"]!=sha(files[1].read_bytes()) or result["per_view_sha256"]!=sha(files[2].read_bytes()) or
            sha(files[3].read_bytes())!=inp["sources_sha256"][str(files[3])] or
            render["fit_receipt_sha256"]!=sha(files[4].read_bytes()) or
            fit["status"]!="complete" or render["status"]!="complete" or not render["quality_claims_allowed"]):
        raise ValueError("Seed1 training, rendering and scoring receipts disagree")
    names=[f"{i:05d}.png" for i in range(92)]
    folders={a:Path(p) for a,p in inp["folders"].items()}
    if (set(folders)!={"gt","thermal",*MODELS} or set(result["table"])!=set(MODELS) or list(arch)!=names or
            names!=[r["filename"] for r in render["frames"]] or any(list(d)!=names for d in inp["png_sha256"].values())):
        raise ValueError("Expected all 12 model predictions and their 92 paired views")
    prior_stats=ROOT/"reports/center_mixture_20261118/seed0/paired_statistics/statistics.json"
    sampler=ROOT/"deployment/compare_results.py"
    if sha(sampler.read_bytes())!=json.loads(prior_stats.read_bytes())["source_sha256"][str(sampler)]:
        raise ValueError("The paired block sampler differs from the one used with seed0")
    for source in (METRIC_SOURCE,ROOT/"deployment/evaluate_temporal_anchor_filter.py"):
        if sha(source.read_bytes())!=inp["sources_sha256"][str(source)]:
            raise ValueError(f"The archived score implementation differs at {source}")
    functions=reference_functions(METRIC_SOURCE.read_bytes())
    errors={a:[] for a in MODELS}
    rates={a:[] for a in MODELS}
    samples=[]; roi_pixels=0; details={}
    pixels={a:dict(differing_frames=0,byte_identical_frames=0,differing_pixels=0,differing_channels=0,
                   roi_differing_pixels=0,roi_differing_channels=0) for a in MODELS if a!="candidate"}
    decoded_hashes={k:hashlib.sha256() for k in ("gt","thermal")}
    for i,name in enumerate(names):
        images={}; cache={}; digests={}
        for a,folder in folders.items():
            data=(folder/name).read_bytes()
            digest=sha(data)
            if digest!=inp["png_sha256"][a][name]:
                raise ValueError(f"PNG no longer matches scoring receipt: {a}/{name}")
            if digest not in cache:
                with Image.open(io.BytesIO(data)) as im:
                    if im.size!=(320,240) or im.mode not in ("RGB","RGBA"):
                        raise ValueError(f"Invalid PNG layout: {a}/{name}")
                    cache[digest]=np.asarray(im.convert("RGB"))
            images[a]=cache[digest]; digests[a]=digest
        gt,ir=[images[k].astype(np.float32)/255 for k in ("gt","thermal")]
        for k,x in (("gt",gt),("thermal",ir)):
            decoded_hashes[k].update(name.encode()); decoded_hashes[k].update(x.tobytes())
        mask=functions["region_masks"](gt,ir)[ROI]
        count=3*(int((mask[:,:-1]&mask[:,1:]).sum())+int((mask[:-1,:]&mask[1:,:]).sum()))
        samples.append(count); m=int(mask.sum()); roi_pixels+=m
        details[name]=dict(roi_pixels=m,gradient_samples=count,models={})
        measured={}
        for a in MODELS:
            digest=digests[a]
            if digest not in measured:
                pred=images[a].astype(np.float32)/255
                stat=functions["gradient_error"](pred,gt,mask)
                measured[digest]=(stat["gradient_abs_error_sum"],psnr(pred,gt))
            error,db=measured[digest]; row=arch[name][a]; reg=row["regions"][ROI]
            if (reg["pixels"]!=m or reg["gradient_samples"]!=count or reg["gradient_abs_error_sum"]!=error or row["full"]["PSNR"]!=db):
                raise ValueError(f"Independent scores disagree at {name}/{a}")
            errors[a].append(error); rates[a].append(db)
            detail=dict(roi_gradient_abs_error_sum=error,PSNR=db)
            if a!="candidate":
                diff=images["candidate"]!=images[a]; per_pixel=diff.any(axis=2)
                for key,v in dict(differing_frames=bool(per_pixel.any()),byte_identical_frames=digests["candidate"]==digest,
                                  differing_pixels=per_pixel.sum(),differing_channels=diff.sum(),
                                  roi_differing_pixels=per_pixel[mask].sum(),roi_differing_channels=diff[mask].sum()).items():
                    detail[key]=int(v); pixels[a][key]+=int(v)
            details[name]["models"][a]=detail
    if any(d.hexdigest()!=inp[k+"_sha256"] for k,d in decoded_hashes.items()):
        raise ValueError("Decoded GT dataset identity differs")
    total=sum(samples)
    scores={a:dict(gradient_MAE=sum(errors[a])/total,PSNR=float(np.mean(rates[a],dtype=np.float32))) for a in MODELS}
    for a,s in scores.items():
        expected=result["table"][a]
        if s["gradient_MAE"]!=expected["regions"][ROI]["gradient_MAE"] or s["PSNR"]!=expected["full"]["PSNR"]:
            raise ValueError(f"Independent aggregate disagrees for {a}")
    comparisons={}
    for a in pixels:
        args=dict(block_size=4,repetitions=2000,seed=20261114)
        eb=paired_block_bootstrap(errors[a],errors["candidate"],samples,**args)
        pb=paired_block_bootstrap(rates[a],rates["candidate"],[1]*92,**args)
        if min(eb["valid_repetitions"],pb["valid_repetitions"])!=2000 or eb["blocks"]!=23:
            raise ValueError("Incomplete 23-block temporal resampling")
        delta=np.asarray(errors["candidate"])-errors[a]; dpsnr=np.asarray(rates["candidate"])-rates[a]
        comparisons[a]=dict(pixel_counts=pixels[a],exactly_equal_all_decoded_pixels=pixels[a]["differing_channels"]==0,
                            gradient_bootstrap=eb,gradient_difference_points=scores["candidate"]["gradient_MAE"]-scores[a]["gradient_MAE"],
                            registered_psnr_delta_db=scores["candidate"]["PSNR"]-scores[a]["PSNR"],
                            paired_psnr_difference_f64_db=pb["difference_run_minus_reference"],
                            ci95_paired_psnr_difference_db=pb["ci95_difference_run_minus_reference"],
                            gradient_wins_ties_losses=[int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())],
                            psnr_wins_ties_losses=[int((dpsnr>0).sum()),int((dpsnr==0).sum()),int((dpsnr<0).sum())])
    files += [Path(__file__),prior_stats,sampler,ROOT/"deployment/evaluate_temporal_anchor_filter.py",
              METRIC_SOURCE,ROOT/"reports/center_mixture_20261118/seed0/paired_statistics/audit.py"]
    return dict(scope="Independent descriptive seed1 paired statistics on the registered 8-bit predictions",
                split="seed1",method="center_mixture",ROI=ROI,frames=92,model_sets=len(MODELS),verified_prediction_pngs=92*len(MODELS),
                roi_pixels=roi_pixels,roi_gradient_samples=total,verified_frozen_aggregate_and_per_frame=True,
                source_sha256={str(p):sha(p.read_bytes()) for p in files},scores=scores,comparisons=comparisons,
                frame_records=details,pid=os.getpid(),seconds=time.monotonic()-start)


if __name__=="__main__":
    result=verify()
    with (HERE/"statistics.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("Verified",result["verified_prediction_pngs"],"seed1 scored model PNGs")
