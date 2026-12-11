"""Read archived seed0 PNGs to audit quantization, matched ROI errors and paired intervals."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0,str(ROOT/"deployment"))
from compare_results import paired_block_bootstrap
from evaluate_temporal_anchor_filter import reference_functions, METRIC_SOURCE, psnr
from PIL import Image
import numpy as np

ROI = "dark_thermal_structure"
REFS = ("curvature_only","rgb_only","wrongtime","full_rgb_only","identity")
ARMS = ("candidate",*REFS)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decoded(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.mode not in ("RGB","RGBA") or im.size != (320,240):
            raise ValueError("Unexpected PNG dimensions or mode")
        return np.asarray(im.convert("RGB"))


def qerrors(pred,gt,h,v):
    remainder = pred.astype(np.int16) - gt
    return np.concatenate((np.abs(np.diff(remainder,axis=1))[h].ravel(),
                           np.abs(np.diff(remainder,axis=0))[v].ravel()))


def hist(values):
    return np.bincount(values.reshape(-1),minlength=256)


def identical_parameters(coeff, current, other, full_fit):
    files = {"curvature_only":current/"curvature_only.npz","wrongtime":current/"wrongtime.npz",
             "rgb_only":current/"rgb_only.npz","full_rgb_only":Path(full_fit["weights_dir"])/"rgb_only.npz"}
    raw = {name:p.read_bytes() for name,p in files.items()}
    for name,blob in raw.items():
        assert sha(blob)==(full_fit["weights_sha256"]["rgb_only"] if name=="full_rgb_only" else other[name])
    left,right=map(np.asarray,(coeff["curvature_only"],coeff["wrongtime"]))
    return dict(npz_sha256={k:sha(v) for k,v in raw.items()},
                curvature_vs_wrongtime_npz_bytes_equal=raw["curvature_only"]==raw["wrongtime"],
                rgb_vs_fullrgb_npz_bytes_equal=raw["rgb_only"]==raw["full_rgb_only"],
                curvature_vs_wrongtime_float64_coefficient_entries_different=int(np.count_nonzero(left!=right)),
                max_abs_coefficient_difference=float(np.abs(left-right).max()),
                max_wrongtime_specific_coefficient=float(right[:,3].max()),
                calibration_coefficients=coeff)


def run():
    start=time.monotonic()
    paths=[RUN/"quality"/f"{n}.json" for n in ("result","per_view","inputs")]
    paths.extend([RUN/"training.json",RUN/"render/render.json"])
    result,per_view,inputs,fit,render=[json.loads(p.read_bytes()) for p in paths]
    assert result["method"]==inputs["method"]=="center_mixture" and result["split"]==fit["split"]=="seed0"
    assert result["per_view_sha256"]==sha(paths[1].read_bytes()) and result["inputs_sha256"]==sha(paths[2].read_bytes())
    assert render["fit_receipt_sha256"]==sha(paths[3].read_bytes()) and fit["status"]==render["status"]=="complete"
    full=Path(fit["full_proposals"]["receipt"])
    assert sha(full.read_bytes())==fit["full_proposals"]["sha256"]
    full_fit=json.loads(full.read_bytes())
    parameter=identical_parameters(fit["coefficients"],Path(fit["weights_dir"]),fit["weights_sha256"],full_fit)
    original=reference_functions(METRIC_SOURCE.read_text(encoding="utf8"))
    folders={k:Path(inputs["folders"][k]) for k in ("gt","thermal",*ARMS)}
    order=[f"{i:05d}.png" for i in range(92)]
    assert list(per_view)==order==[f["filename"] for f in render["frames"]]
    assert all(list(inputs["png_sha256"][k])==order for k in folders)
    errors={arm:[] for arm in ARMS}
    psnr_frames={arm:[] for arm in ARMS}
    per_frame={}
    totalhist={ref:np.zeros((2,256),np.int64) for ref in REFS}
    sample_counts=[]
    npixels=0
    match_wrong=match_full=0
    for i,filename in enumerate(order):
        data={k:(d/filename).read_bytes() for k,d in folders.items()}
        images={}
        cache={}
        for k,blob in data.items():
            d=sha(blob)
            assert d==inputs["png_sha256"][k][filename]
            if k in ("candidate","curvature_only","wrongtime","rgb_only"):
                assert d==render["frames"][i]["png_sha256"][k]
            if k=="identity":
                assert d==render["frames"][i]["native_audit"]["native_sha256"]
            if d not in cache:
                cache[d]=decoded(blob)
            images[k]=cache[d]
        match_wrong+=int(data["wrongtime"]==data["curvature_only"])
        match_full+=int(data["rgb_only"]==data["full_rgb_only"])
        target=images["gt"].astype(np.float32)/255
        thermal=images["thermal"].astype(np.float32)/255
        mask=original["region_masks"](target,thermal)[ROI]
        h,v=mask[:,:-1]&mask[:,1:],mask[:-1,:]&mask[1:,:]
        pixels=int(mask.sum())
        samples=3*(int(h.sum())+int(v.sum()))
        npixels+=pixels
        sample_counts.append(samples)
        row=dict(roi_pixels=pixels,gradient_samples=samples,per_reference={})
        qcandidate=qerrors(images["candidate"],images["gt"],h,v)
        for arm in ARMS:
            pred=images[arm].astype(np.float32)/255
            pvalue=psnr(pred,target)
            assert pvalue==per_view[filename][arm]["full"]["PSNR"]
            psnr_frames[arm].append(pvalue)
            e=original["gradient_error"](pred,target,mask)
            frozen=per_view[filename][arm]["regions"][ROI]
            assert (pixels==frozen["pixels"] and samples==e["gradient_samples"]==frozen["gradient_samples"]
                    and e["gradient_abs_error_sum"]==frozen["gradient_abs_error_sum"])
            errors[arm].append(e["gradient_abs_error_sum"])
            if arm=="candidate":
                continue
            diff=np.abs(images[arm].astype(np.int16)-images["candidate"])
            roi=diff[mask]
            totalhist[arm][0]+=hist(diff)
            totalhist[arm][1]+=hist(roi)
            dg=qcandidate-qerrors(images[arm],images["gt"],h,v)
            row["per_reference"][arm]=dict(bytes_different=data["candidate"]!=data[arm],
                changed_pixels=int(np.count_nonzero(np.any(diff!=0,axis=2))),
                changed_channels=int(np.count_nonzero(diff)),roi_changed_pixels=int(np.count_nonzero(np.any(roi!=0,axis=1))),
                roi_changed_channels=int(np.count_nonzero(roi)),maximum_code_difference=int(diff.max()),
                roi_error_delta_float=float(errors["candidate"][-1]-e["gradient_abs_error_sum"]),
                effective_gradient_improved_codes=int(np.count_nonzero(dg<0)),effective_gradient_worsened_codes=int(np.count_nonzero(dg>0)),
                effective_gradient_abs_error_delta_code_sum=int(dg.sum()))
        per_frame[filename]=row
    aggregate={}
    registered_psnr={k:float(np.mean(v,dtype=np.float32)) for k,v in psnr_frames.items()}
    assert all(result["table"][arm]["full"]["PSNR"]==registered_psnr[arm] for arm in ARMS)
    for ref in REFS:
        boot=paired_block_bootstrap(errors[ref],errors["candidate"],sample_counts,block_size=4,repetitions=2000,seed=20261114)
        assert boot["blocks"]==23 and boot["valid_repetitions"]==2000
        rows=[r["per_reference"][ref] for r in per_frame.values()]
        sums={k:sum(r[k] for r in rows) for k in ("changed_pixels","changed_channels","roi_changed_pixels","roi_changed_channels",
              "effective_gradient_improved_codes","effective_gradient_worsened_codes","effective_gradient_abs_error_delta_code_sum")}
        scales=["full_channel_code_histogram","roi_channel_code_histogram"]
        histograms={key:{int(i):int(v) for i,v in enumerate(bins) if v} for key,bins in zip(scales,totalhist[ref],strict=True)}
        assert sum(totalhist[ref][0])==92*320*240*3 and sum(totalhist[ref][1])==3*npixels
        assert int(totalhist[ref][0,1:].sum())==sums["changed_channels"]
        assert int(totalhist[ref][1,1:].sum())==sums["roi_changed_channels"]
        assert math.isclose(boot["gradient_MAE"],result["table"]["candidate"]["regions"][ROI]["gradient_MAE"],rel_tol=1e-12)
        assert math.isclose(boot["reference_gradient_MAE"],result["table"][ref]["regions"][ROI]["gradient_MAE"],rel_tol=1e-12)
        aggregate[ref]=dict(**sums,**histograms,frames_with_different_bytes=sum(r["bytes_different"] for r in rows),
            registered_psnr_difference_db=registered_psnr["candidate"]-registered_psnr[ref],
            mean_paired_frame_psnr_difference_float64_db=math.fsum(x-y for x,y in zip(psnr_frames["candidate"],psnr_frames[ref]))/92,
            frames_with_different_pixels=sum(r["changed_pixels"]>0 for r in rows),
            frames_with_different_roi_pixels=sum(r["roi_changed_pixels"]>0 for r in rows),
            frames_with_changed_roi_gradient_error_sum=sum(r["roi_error_delta_float"]!=0 for r in rows),
            frames_with_lower_roi_error=sum(r["roi_error_delta_float"]<0 for r in rows),
            frames_with_higher_roi_error=sum(r["roi_error_delta_float"]>0 for r in rows),
            pooled_float_abs_error_sum_delta=math.fsum(r["roi_error_delta_float"] for r in rows),bootstrap=boot)
    files=paths+[full,Path(__file__).resolve(),ROOT/"deployment/compare_results.py",METRIC_SOURCE,ROOT/"deployment/evaluate_temporal_anchor_filter.py"]
    return dict(method="center_mixture",split="seed0",frames=92,roi=ROI,pixels=92*320*240,
                roi_pixels=npixels,roi_gradient_samples=sum(sample_counts),parameters=parameter,
                wrongtime_curvature_byte_identical_frames=match_wrong,rgb_fullrgb_byte_identical_frames=match_full,
                source_sha256={str(p):sha(p.read_bytes()) for p in files},recalculated_sae_exactly_matches_per_view=True,
                recalculated_psnr_exactly_matches_per_view=True,registered_psnr_db=registered_psnr,
                references=aggregate,frames_detailed=per_frame,threads=1,seconds=time.monotonic()-start)


if __name__=="__main__":
    d=run()
    (HERE/"statistics.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("ROI, samples, duplicates",d["roi_pixels"],d["roi_gradient_samples"],d["wrongtime_curvature_byte_identical_frames"],d["rgb_fullrgb_byte_identical_frames"])
    for k,r in d["references"].items():
        print(k,json.dumps({j:v for j,v in r.items() if j!="bootstrap"}))
        print(k,json.dumps({j:r["bootstrap"][j] for j in ("difference_run_minus_reference","ci95_difference_run_minus_reference","improvement_percent","ci95_improvement_percent")}))
    print("coeffs",d["parameters"]["curvature_vs_wrongtime_float64_coefficient_entries_different"],d["parameters"]["max_abs_coefficient_difference"])
