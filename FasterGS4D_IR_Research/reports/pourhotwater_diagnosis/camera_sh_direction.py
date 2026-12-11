"""Pairwise frozen-model test of using the time-conditioned center for FasterGS4D RGB SH directions."""
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import blend, project, _rgb_sh, to_png_codes, HEIGHT, WIDTH, DLL, sha
from render_native_rgb_polish import audit_codes


def read(p):
    return json.loads(p.read_bytes())


def psnr(codes, target):
    delta=(codes.astype(np.float64)-target.astype(np.float64))/255
    return float(-10*np.log10(np.mean(delta*delta)))


def rank_summary(rows):
    return dict(frames=len(rows),
                native_psnr=float(np.mean([v["native"] for v in rows])),
                original_cpu_psnr=float(np.mean([v["cpu_original"] for v in rows])),
                conditional_cpu_psnr=float(np.mean([v["cpu_conditional"] for v in rows])),
                paired_change_db=float(np.mean([v["cpu_conditional"]-v["cpu_original"] for v in rows])),
                per_view_change_range_db=[float(x) for x in np.quantile(
                    [v["cpu_conditional"]-v["cpu_original"] for v in rows],[0,1])],
                mean_abs_image_change_8bit=float(np.mean([v["mean_abs_code_effect"] for v in rows])))


def run():
    scene="PourHotWater"
    directory=ROOT/"reports/generalization_20261124"/scene/"faster"
    native=read(directory/"refined_native.json")
    fit=read(directory/"refine.json")
    assert native["checkpoint_sha256"]==fit["checkpoint_sha256"]
    data=ROOT/"data/generalization_20261124"/scene
    rows=read(data/"alignment.json")["test"]
    assert sha(data/"alignment.json")==native["manifest_sha256"]
    gt_record=read(directory.parent/"data/aligned_png_sha256.json")
    model=load_model(ROOT/"artifacts/generalization_20261124"/scene/"faster/refined/final.pt",fit["checkpoint_sha256"])
    results=[]
    for i,row in enumerate(rows):
        view={k:row[k] for k in ("timestamp","c2w","focal")}
        ids,splat,camera=project(model,view)
        learned=_rgb_sh(model,ids,camera)
        # Compute the same SH coefficients with a new direction for each splat.
        changed={k:model[k][ids] for k in ("means","sh0","shrest")}
        changed["means"]+= (np.float32(row["timestamp"])-model["means_t"][ids])[:,None]*model["velocity"][ids]
        changed["sh_degree"]=model["sh_degree"]
        alt=_rgb_sh(changed,np.arange(len(ids)),camera)
        codes=to_png_codes(blend(splat,np.column_stack([learned,alt]),np.zeros(6,np.float32),HEIGHT,WIDTH)[0])
        baseline,conditional=codes[:,:,:3],codes[:,:,3:]
        name=f"{i:05d}.png"
        native_path=Path(native["pred_root"])/name
        audit=audit_codes(baseline,native_path)
        assert audit["native_sha256"]==native["png_sha256"][name]
        ref_path=data/"rgb"/row["rgb"]
        assert sha(ref_path)==gt_record["rgb/"+row["rgb"]]
        with Image.open(native_path) as im:
            current=np.array(im.convert("RGB"))
        with Image.open(ref_path) as im:
            target=np.array(im.convert("RGB"))
        results.append(dict(index=i,side=row["rgb"].rsplit("_",3)[-3],
                            native=psnr(current,target),cpu_original=psnr(baseline,target),
                            cpu_conditional=psnr(conditional,target),baseline_calibrated=audit["passed"],
                            mean_abs_code_effect=float(np.mean(np.abs(baseline.astype(np.int16)-conditional)))))
        if (i+1)%200==0:
            print(i+1,flush=True)
    out=dict(weights_sha256=fit["checkpoint_sha256"],orig_native_receipt=sha(directory/"refined_native.json"),
             gt_ledger=sha(directory.parent/"data/aligned_png_sha256.json"),
             code_sha256={str(p):sha(p) for p in [Path(__file__),ROOT/"deployment/gaussian_cpu_render.py",
                     ROOT/"deployment/gaussian_cpu_geometry.py",ROOT/"deployment/render_native_rgb_polish.py",DLL]},
             all=rank_summary(results),passed=rank_summary([v for v in results if v["baseline_calibrated"]]),
             left=rank_summary([v for v in results if v["side"]=="left"]),
             right=rank_summary([v for v in results if v["side"]=="right"]),per_view=results)
    (HERE/"camera_sh_direction.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(out["all"],out["passed"],flush=True)


if __name__=="__main__":
    run()
