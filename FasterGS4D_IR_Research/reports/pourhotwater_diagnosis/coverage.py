"""Locate native RGB reconstruction error relative to the final FasterGS4D transmittance."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import blend, project, _rgb_sh, to_png_codes, DLL, sha

SCENE="PourHotWater"
TARGETS=[i for begin in range(0,808,32) for i in (begin,begin+1) if i<808]


def read(path):
    return json.loads(path.read_bytes())


def image(raw,expected):
    assert hashlib.sha256(raw).hexdigest()==expected
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size==(320,240) and im.mode=="RGB"
        return np.array(im)


def contributions(mask, gt, faster, dtg, oracle_gain):
    fy=faster[mask]
    dy=dtg[mask]
    truth=gt[mask]
    diff_f=fy-truth
    diff_d=dy-truth
    fsq=np.sum(diff_f*diff_f,axis=-1)
    dsq=np.sum(diff_d*diff_d,axis=-1)
    return dict(pixels=int(np.sum(mask)),faster_sse=float(fsq.sum()),dtg_sse=float(dsq.sum()),
                positive_excess_sse=float(np.maximum(fsq-dsq,0).sum()),
                signed_faster_bias_sum=float(diff_f.sum()),additive_background_oracle_gain_cpu=float(oracle_gain[mask].sum()))


def summarize(rows):
    grouped={}
    for region in ("all","T_gt_0.1","T_gt_0.5"):
        keys=rows[0]["regions"][region].keys()
        grouped[region]={k:sum(r["regions"][region][k] for r in rows) for k in keys}
    total=grouped["all"]
    summary={}
    for region,x in grouped.items():
        summary[region]=dict(**x,pixel_fraction=x["pixels"]/total["pixels"],faster_sse_share=x["faster_sse"]/total["faster_sse"],
                             signed_excess_sse_share=(x["faster_sse"]-x["dtg_sse"])/(total["faster_sse"]-total["dtg_sse"]),
                             positive_excess_sse_share=x["positive_excess_sse"]/total["positive_excess_sse"],
                             mean_faster_signed_bias_8bit=x["signed_faster_bias_sum"]*255/(3*x["pixels"]) if x["pixels"] else None)
    return dict(frames=len(rows),left=sum(r["side"]=="left" for r in rows),right=sum(r["side"]=="right" for r in rows),
                mean_transmittance=np.mean([r["mean_t"] for r in rows]),
                per_view_top_1pct_transmittance_median=np.median([r["p99_t"] for r in rows]),regions=summary)


def run():
    previous=ROOT/"reports/generalization_20261124"/SCENE
    data=ROOT/"data/generalization_20261124"/SCENE
    inputs=data/"alignment.json"
    native=read(previous/"faster/refined_native.json")
    fit=read(previous/"faster/refine.json")
    assert native["manifest_sha256"]==sha(inputs) and native["checkpoint_sha256"]==fit["checkpoint_sha256"]
    manifest=read(inputs)
    frozen=ROOT/"artifacts/generalization_20261124"/SCENE/"faster/refined/final.pt"
    model=load_model(frozen,fit["checkpoint_sha256"])
    train_zip=HERE/"fit/native_train_rgb.zip"
    per_view=HERE/"fit/per_view.json"
    fit_result=read(HERE/"fit/result.json")
    assert fit_result["fit_frames_sha256"]==sha(per_view) and fit_result["training_predictions_zip_sha256"]==sha(train_zip)
    records={(r["split"],r["index"]):r for r in read(per_view)}
    dtg_test=ROOT/"output/generalization_20261124"/SCENE/"dtg/test/ours_30000/test_rgb/renders"
    rows=[]
    background_stats={}
    background_test={}
    background_grid=np.linspace(0,1,33,dtype=np.float32)
    grid_sse={}
    with zipfile.ZipFile(train_zip) as packed:
        for split in ("train","test"):
            for i in TARGETS:
                frame=manifest[split][i]
                ref=records[split,i]
                assert ref["timestamp"]==frame["timestamp"] and ref["rgb"]==frame["rgb"]
                truth=image((data/"rgb"/frame["rgb"]).read_bytes(),ref["gt_sha256"])
                name=f"{i:05d}.png"
                if split=="test":
                    dr=(dtg_test/name).read_bytes()
                    fr=(Path(native["pred_root"])/name).read_bytes()
                else:
                    dr=packed.read("dtg/"+name)
                    fr=packed.read("faster_refined/"+name)
                dtg=image(dr,ref["prediction_sha256"]["dtg"])
                faster=image(fr,ref["prediction_sha256"]["faster_refined"])
                ids,splat,cam=project(model,frame)
                # A fourth channel filled with one integrates alpha; check it against the stored T.
                color=np.column_stack((_rgb_sh(model,ids,cam),np.ones(len(ids),np.float32)))
                rgba,t=blend(splat,color,np.zeros(4,np.float32),240,320)
                assert np.allclose(rgba[:,:,3],1-t,atol=1e-5,rtol=0) and t.shape==(240,320)
                rgb_unclamped=rgba[:,:,:3].astype(np.float64)
                diff=np.abs(to_png_codes(rgb_unclamped.astype(np.float32)).astype(np.int16)-faster)
                mean_code=float(diff.mean())
                share_large=float(np.mean(diff>2))
                gt=truth.astype(np.float64)/255
                if split=="train":
                    background_stats[i]=(np.sum(t[:,:,None]*(gt-rgb_unclamped),axis=(0,1)),float(np.sum(t.astype(float)**2)))
                    grid_sse[i]=np.stack([np.sum((np.clip(rgb_unclamped+t[:,:,None]*val,0,1)-gt)**2,
                                                axis=(0,1)) for val in background_grid])
                else:
                    background_test[i]=(rgba[:,:,:3].copy(),t.copy(),truth)
                # Oracle positive RGB fill from a separate background color for every ray. For black-background
                # compositing, the largest available addition for one channel is T. This uses GT only for diagnosis.
                current=np.clip(rgb_unclamped,0,1)
                bg_adjustment=np.clip(gt-rgb_unclamped,0,t[:,:,None])
                best=np.clip(rgb_unclamped+bg_adjustment,0,1)
                gain=np.sum((gt-current)**2-(gt-best)**2,axis=2)
                regions={}
                for region,mask in (("all",np.ones_like(t,bool)),("T_gt_0.1",t>.1),("T_gt_0.5",t>.5)):
                    regions[region]=contributions(mask,gt,faster.astype(np.float64)/255,dtg.astype(np.float64)/255,gain)
                rows.append(dict(index=i,split=split,side=ref["side"],baseline_native_calibrated=mean_code<=.25 and share_large<=.001,
                                 mean_abs_rgb_code_delta=mean_code,share_rgb_delta_above_2=share_large,
                                 mean_t=float(t.mean(dtype=np.float64)),p99_t=float(np.quantile(t,.99)),regions=regions))
    good={(r["split"],r["index"]) for r in rows if r["baseline_native_calibrated"]}
    paired=[i for i in TARGETS if ("train",i) in good and ("test",i) in good]
    out=dict(scene=SCENE,schedule="first two timestamps of each 32-timestamp block",target_indices=TARGETS,
             paired_calibrated_indices=paired,checkpoint_sha256=fit["checkpoint_sha256"],inputs_sha256={
                 str(p):sha(p) for p in [inputs,per_view,HERE/"fit/result.json",previous/"faster/refined_native.json",
                     Path(__file__),ROOT/"deployment/gaussian_cpu_render.py",ROOT/"deployment/gaussian_cpu_geometry.py",DLL]},
             diagnostic_cpu_gates=dict(max_mean_abs_rgb_8bit=.25,max_fraction_above_2_codes=.001),
             primary_paired={},all_diagnostic={},per_view=rows)
    for split in ("train","test"):
        subset=[r for r in rows if r["split"]==split]
        out["primary_paired"][split]=summarize([r for r in subset if r["index"] in paired])
        out["all_diagnostic"][split]=summarize(subset)
    # Fit one RGB background solely on the retained training images. Forward compositing
    # is affine before clipping; quantize only the held-out rerender, exactly like the PNGs.
    numerator=sum(background_stats[i][0] for i in paired)
    denominator=sum(background_stats[i][1] for i in paired)
    color=np.clip(numerator/denominator,0,1).astype(np.float32)
    grid_color=background_grid[np.argmin(sum(grid_sse[i] for i in paired),axis=0)]
    psnrs=[]
    for i in paired:
        rgb,t,gt=background_test[i]
        codes=[to_png_codes(a) for a in (rgb,rgb+t[:,:,None]*color,rgb+t[:,:,None]*grid_color)]
        mse=[np.mean(((a.astype(float)-gt)/255)**2) for a in codes]
        psnrs.append((-10*np.log10(mse)).tolist())
    scores=np.mean(psnrs,axis=0)
    out["global_background_held_out"]=dict(fitted_constant_rgb_0_1=color.tolist(),pixels_used_to_fit=320*240*len(paired),
            test_frames=len(paired),original_cpu_psnr=float(scores[0]),background_cpu_psnr=float(scores[1]),
            change_db=float(scores[1]-scores[0]),clipped_train_grid_step=1/32,clipped_grid_rgb=grid_color.tolist(),
            clipped_grid_test_psnr=float(scores[2]),clipped_grid_change_db=float(scores[2]-scores[0]),
            paired_test_psnr_by_index=dict(zip(paired,psnrs)))
    (HERE/"coverage.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for split,x in out["primary_paired"].items():
        print(split,x["frames"],[(k,v["pixel_fraction"],v["faster_sse_share"],v["signed_excess_sse_share"]) for k,v in x["regions"].items()])


if __name__=="__main__":
    run()
