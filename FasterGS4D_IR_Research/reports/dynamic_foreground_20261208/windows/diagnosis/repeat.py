"""Repeat the frozen Bacon region analysis on native seed 1 without a new render."""
from contextlib import ExitStack
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np

from bacon import HERE, ROOT, MODELS, PAIRS, NPIX, signed
from deployment.generalization_faster import read, digest
from reports.dtg_pair_diagnosis.spatial import bacon_shapes, classify
from reports.dtg_cross_scene.evaluate_suite import decode
from reports.pourhotwater_training_controls.verification import audit

sys.path.insert(0,str(ROOT/"reports/dtg_pair_diagnosis"))
from bacon_region_figure import change_mask


def scored(method,receipt):
    score_dir=HERE.parents[1]/"results/Bacon"/method/"seed1/base"
    score=read(score_dir/"metrics.json")
    assert score["source"]["render_receipt_sha256"]==digest(receipt)
    row_path,=score_dir.glob("frames-*.json.gz")
    assert digest(row_path) in row_path.name
    rend=read(receipt)
    assert rend["scene"]=="Bacon" and rend["seed"]==1 and rend["method"]==method
    zipfile=ROOT/rend["predictions"]["test"]["path"]
    assert digest(zipfile)==score["source"]["archive_sha256"]
    rows=json.loads(gzip.decompress(row_path.read_bytes()))
    return zipfile,rows


def analyze():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    report=HERE.parents[1]
    old=ROOT/"reports/dtg_pair_diagnosis"
    geo=ROOT/"reports/dtg_cross_scene/geometry/Bacon"
    ready=read(geo/"ready.json")
    data=Path(ready["faster_dataset"])
    assert digest(data/"alignment.json")==ready["alignment_sha256"]
    assert digest(geo/"aligned_png_sha256.json")==ready["aligned_png_sha256"]
    align=read(data/"alignment.json")
    hashes=read(geo/"aligned_png_sha256.json")
    base,base_rows=scored("faster_ir_native",report/"virtual/Bacon/native_s1/render.json")
    candidate,new_rows=scored("time_windows",report/"windows/Bacon/seed1/render_base.json")
    dtg=ROOT/"artifacts/dtg_cross_scene/Bacon/dtg/base/test_rgb.zip"
    old_control=read(ROOT/"reports/dtg_cross_scene/Bacon/comparison.json")
    assert digest(dtg)==old_control["prediction_sha256"][str(dtg.relative_to(ROOT))]
    masks=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    predefined={m["index"]:m for m in read(old/"example_frames.json")["Bacon"] if m["index"] in (178,393,593)}
    vfile=read(report/"windows/Bacon/seed1/render_base.json")["native_test_views"]
    assert digest(ROOT/vfile["path"])==vfile["sha256"]
    views=read(ROOT/vfile["path"])
    @lru_cache(12)
    def image(band, name):
        rel=f"{band}/{name}"
        raw=(data/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[rel]
        return decode(raw)
    def summarize(records):
        out={}
        for name in records[0]["parts"]:
            area,*contrib=np.mean([r["parts"][name] for r in records],axis=0)
            out[name]=dict(area_fraction=float(area/NPIX),**{k:float(d) for (_,_,k),d in zip(PAIRS,contrib)})
        models={}
        for j,name in enumerate(MODELS):
            edge=sum(r["grad"][j] for r in records)/(255*sum(r["samples"] for r in records))
            models[name]=dict(psnr_db=float(np.mean([r["psnr"][j] for r in records])),dark_thermal_edge_mae=float(edge))
        return dict(frames=len(records),models=models,regions=out,
                    window_wins_dtg_frames=sum(int(r["psnr"][2]>r["psnr"][1]) for r in records))
    rows,examples=[],[]
    with ExitStack() as stack:
        stores=[stack.enter_context(ZipFile(p)) for p in (base,dtg,candidate)]
        for i,(test,base_row,scored_row,view) in enumerate(zip(align["test"],base_rows,new_rows,views,strict=True)):
            assert test["rgb"]==base_row["rgb"]==scored_row["rgb"]==view["rgb"]
            rgb=image("rgb",test["rgb"])
            ir=image("thermal",test["thermal"])
            side=scored_row["camera"]
            row_models=[base_row["models"]["candidate"],scored_row["models"]["dtg"],scored_row["models"]["candidate"]]
            images=np.array([decode(z.read(f"{i:05d}.png")) for z in stores],dtype=np.int32)
            energy=np.square(images-rgb).sum(axis=3,dtype=np.int32)
            sse=energy.sum(axis=(1,2),dtype=np.int64)
            assert np.array_equal(sse,[r["sse_u8"] for r in row_models])
            phys,_=bacon_shapes(i,side)
            near=[cv2.cvtColor(image("rgb",align["train"][j]["rgb"]),cv2.COLOR_RGB2BGR)
                  for j in (i-1,i+1) if 0<=j<len(align["train"])]
            valid,moving=change_mask(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),near)
            spatial={"full":np.ones_like(valid),"above_table":phys==0,"table_band":phys==1,
                     "below_outside_tray":phys==2,"below_inside_tray":phys==3,"registered_top20_change":moving,
                     "lower_change":valid&~moving,"warp_border":~valid,"above_and_top20_change":(phys==0)&moving,
                     "dark_thermal_structure":classify(rgb,ir,masks)>=6}
            parts={k:signed(energy,sse,v) for k,v in spatial.items()}
            assert np.allclose(parts["full"],sum(parts[k] for k in ("above_table","table_band","below_outside_tray","below_inside_tray")))
            assert np.allclose(parts["full"],sum(parts[k] for k in ("registered_top20_change","lower_change","warp_border")))
            psnr=[r["psnr_db"] for r in row_models]
            rows.append(dict(side=side,overlap=len(view["experts"])==2,parts=parts,psnr=psnr,
                             grad=[r["gradient_sum_u8"] for r in row_models],samples=scored_row["gradient_samples"]))
            if i in predefined:
                x,y,x1,y1=predefined[i]["xyxy"]
                local=np.mean(energy[:,y:y1,x:x1],axis=(1,2))/3
                examples.append(dict(index=i,xyxy=[x,y,x1,y1],
                    full_psnr_db=dict(zip(MODELS,psnr)),crop_psnr_db=dict(zip(MODELS,(10*np.log10(255**2/local)).tolist()))))
    grouped={"all":summarize(rows)}
    for side in ("left","right"):
        grouped[side]=summarize([r for r in rows if r["side"]==side])
    for selected,name in ((False,"single"),(True,"overlap")):
        grouped[name]=summarize([r for r in rows if r["overlap"]==selected])
    seed0=read(HERE/"Bacon_regions.json")
    for k,reg in grouped["all"]["regions"].items():
        assert abs(reg["area_fraction"]-seed0["groups"]["all"]["regions"][k]["area_fraction"])<1e-10
    assert len(rows)==608 and len(examples)==3
    out=dict(scene="Bacon",stage="base",seeds={"faster_ir":1,"dtg":0,"candidate":1},
        analysis="Frozen pre-existing masks and examples; no training or render. Positive contributions increase whole-frame PSNR.",
        groups=grouped,examples=examples,source_sha256=digest(Path(__file__)),region_source_sha256=digest(HERE/"bacon.py"),
        old_temporal_mask_source_sha256=digest(old/"bacon_region_figure.py"),seed0_diagnosis_sha256=digest(HERE/"Bacon_regions.json"),
        archives={name:digest(p) for name,p in zip(MODELS,(base,dtg,candidate))})
    (HERE/"Bacon_seed1_regions.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    analyze()
