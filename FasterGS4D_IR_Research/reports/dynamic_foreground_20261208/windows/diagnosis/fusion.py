"""Compare fixed hard and raised-cosine routing with the same Bacon native trained experts."""
from contextlib import ExitStack
import gc
import gzip
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT),str(ROOT/"deployment")]
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import project, _rgb_sh, blend, to_png_codes
from deployment.generalization_faster import digest,read
from reports.dynamic_foreground_20261208.evaluation.evaluate import EDGE,geometry_error,png,summarize
from reports.pourhotwater_training_controls.verification import audit
from reports.dynamic_foreground_20261208.windows.windows import WINDOWS

import numpy as np
from PIL import Image


def scores_for(rgb, ir, values, samples, masks):
    mask=masks(rgb.astype(np.float32)/255,ir.astype(np.float32)/255)["dark_thermal_structure"]
    mx,my=mask[:,1:] & mask[:,:-1],mask[1:,:] & mask[:-1,:]
    assert 3*(int(mx.sum())+int(my.sum())) == samples
    result={}
    for key, image in values.items():
        s=geometry_error(rgb,image,mx,my)
        result[key]=dict(**s,**{EDGE:s["gradient_sum_u8"]/(255*samples)})
    return result


def store_png(archive,key,image):
    buf=BytesIO()
    Image.fromarray(image).save(buf,format="PNG")
    archive.writestr(ZipInfo(key),buf.getvalue())


def predict(gaussian,camera):
    ids,params,pos=project(gaussian,camera)
    rgb,_=blend(params,_rgb_sh(gaussian,ids,pos),np.zeros(3,np.float32),240,320)
    return np.clip(rgb,0,1)


def run():
    report=HERE.parent/"Bacon/seed0"
    render=read(report/"render_base.json")
    bund=ROOT/render["checkpoint_path"]
    native=ROOT/render["predictions"]["test"]["path"]
    assert digest(bund)==render["checkpoint_sha256"] and digest(native)==render["predictions"]["test"]["sha256"]
    metric_dir=HERE.parents[1]/"results/Bacon/time_windows/seed0/base"
    metric=read(metric_dir/"metrics.json")
    scores_file=metric_dir/metric["per_frame"]["file"]
    assert digest(scores_file)==metric["per_frame"]["sha256"]
    published=json.loads(gzip.decompress(scores_file.read_bytes()))
    ready=read(ROOT/"reports/dtg_cross_scene/geometry/Bacon/ready.json")
    data=Path(ready["faster_dataset"])
    assert digest(data/"alignment.json")==ready["alignment_sha256"]==render["cameras_sha256"]
    query=read(data/"alignment.json")["test"]
    gt_sha=ROOT/"reports/dtg_cross_scene/geometry/Bacon/aligned_png_sha256.json"
    assert digest(gt_sha)==ready["aligned_png_sha256"]
    hashes=read(gt_sha)
    region_masks=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    def target(key):
        raw=(data/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[key]
        return png(raw,key)
    out=ROOT/"artifacts/dynamic_foreground_20261208/windows/diagnosis/Bacon_s0"
    out.mkdir(parents=True,exist_ok=True)
    names=("hard_overlap","cosine_overlap")
    all_rows, extra=[],[]
    with tempfile.TemporaryDirectory() as temp, ExitStack() as managed:
        archive=managed.enter_context(ZipFile(bund))
        gpu=managed.enter_context(ZipFile(native))
        temp_zips=[out/(n+".tmp") for n in names]
        outputs=[managed.enter_context(ZipFile(path,"w")) for path in temp_zips]
        spec=json.loads(archive.read("model.json"))
        assert spec["windows"]==[list(w) for w in WINDOWS]
        models=[]
        for j,expert in enumerate(spec["experts"]):
            local=Path(temp)/f"w{j}.pt"
            with archive.open(expert["file"]) as src,local.open("wb") as dest:
                shutil.copyfileobj(src,dest,1<<20)
            models.append(load_model(local,expert["sha256"]))
        lo,hi=spec["training_time_domain"]
        for i,(view,row) in enumerate(zip(query,published,strict=True)):
            assert view["rgb"]==row["rgb"] and view["timestamp"]==row["timestamp"] and i==row["index"]
            t=np.clip((view["timestamp"]-lo)/(hi-lo),0.,1.)
            active=[k for k,(a,b) in enumerate(WINDOWS) if a<=t<=b]
            old=row["models"]["candidate"]
            result=dict(candidate=old,hard=old,native_cosine=old)
            if len(active)==2:
                a,b=WINDOWS[active[1]][0],WINDOWS[active[0]][1]
                right=float(math.sin(.5*math.pi*((t-a)/(b-a)))**2)
                distances=[abs(t-np.mean(WINDOWS[k])) for k in active]
                winner=0 if distances[0]<=distances[1] else 1
                components=[]
                for k in active:
                    start,stop=WINDOWS[k]
                    components.append(predict(models[k],{**view,"timestamp":(t-start)/(stop-start)}))
                hard=to_png_codes(components[winner])
                cosine=to_png_codes(components[0]*(1.-right)+components[1]*right)
                key=f"{i:05d}.png"
                original=png(gpu.read(key),key)
                rgb=target("rgb/"+row["rgb"])
                ir=target("thermal/"+row["thermal"])
                result=scores_for(rgb,ir,dict(candidate=cosine,hard=hard,native_cosine=original),
                                  row["gradient_samples"],region_masks)
                assert all(result["native_cosine"][k]==old[k] for k in ("sse_u8","gradient_sum_u8"))
                error=np.abs(cosine.astype(np.int16)-original)
                extra.append(dict(index=i,experts=active,hard_expert=active[winner],right_weight=right,
                     mean_abs_code=float(error.mean()),max_abs_code=int(error.max()),fraction_over2=float((error>2).mean()),
                     hard_psnr=result["hard"]["psnr_db"],cosine_psnr=result["candidate"]["psnr_db"],
                     gpu_cosine_psnr=result["native_cosine"]["psnr_db"],
                     hard_edge_sum=result["hard"]["gradient_sum_u8"],cosine_edge_sum=result["candidate"]["gradient_sum_u8"],
                     gpu_cosine_edge_sum=result["native_cosine"]["gradient_sum_u8"]))
                for z,img in zip(outputs,(hard,cosine),strict=True):
                    store_png(z,key,img)
            else:
                assert len(active)==1
            all_rows.append({**row,"models":{**result,"faster_ir":row["models"]["faster_ir"],"dtg":row["models"]["dtg"]}})
        assert len(extra)==76 and len(all_rows)==608
        del models
        gc.collect()
    assert max(v["mean_abs_code"] for v in extra)<.25 and max(v["fraction_over2"] for v in extra)<.001
    archives={}
    for n,source in zip(names,temp_zips,strict=True):
        final=out/(n+".zip")
        with ZipFile(source) as z:
            assert z.testzip() is None and z.namelist()==[f"{v['index']:05d}.png" for v in extra]
        source.replace(final)
        archives[n]=dict(path=final.relative_to(ROOT).as_posix(),sha256=digest(final))
    ids={v["index"] for v in extra}
    groups={"all":all_rows,"overlap":[v for v in all_rows if v["index"] in ids]}
    for j in (0,1):
        segment={a["index"] for a in extra if a["experts"][0]==j}
        groups[f"overlap_{j}_{j+1}"]=[v for v in all_rows if v["index"] in segment]
    res=dict(scene="Bacon",seed=0,stage="base",native_base=render["predictions"]["test"],
         checkpoint_sha256=digest(bund),metric_rows_sha256=digest(scores_file),source_sha256=digest(Path(__file__)),
         physical_pose_sha256=ready["alignment_sha256"],metric_source_sha256=digest(audit.METRIC_SOURCE),
         definition="Only the 76 overlapping query frames were replayed twice with the same two native experts. candidate=CPU raised cosine; hard=CPU nearest window center, choose earlier expert in exact tie; native_cosine=archived native GPU. 532 remaining frames reuse the same archived native scores. Full-set bootstrap uses original 32-frame blocks.",
         replacement_archives=archives,replayed_expert_forwards=2*len(extra),
         maximum_mean_abs_code=max(v["mean_abs_code"] for v in extra),
         maximum_fraction_over2=max(v["fraction_over2"] for v in extra),
         groups={k:summarize(v) for k,v in groups.items()},overlap_rows=extra)
    (HERE/"Bacon_cosine_vs_hard.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    run()
