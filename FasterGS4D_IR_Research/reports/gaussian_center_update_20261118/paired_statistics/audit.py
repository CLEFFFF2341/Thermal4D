"""Paired temporal bootstrap on closed center-update seed0 sufficient statistics."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"deployment"))
from compare_results import paired_block_bootstrap

RUN = HERE.parent/"seed0"
REFS = ("identity","rgb_only","curvature_only","wrongtime")
REGIONS = ("dark_thermal_structure","dark")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    paths = [RUN/"quality"/f"{name}.json" for name in ("result","inputs","per_view")]
    paths.append(RUN/"render/render.json")
    result,inputs,per_view,render = [json.loads(p.read_bytes()) for p in paths]
    assert result["inputs_sha256"] == sha(paths[1]) and result["per_view_sha256"] == sha(paths[2])
    assert result["method"] == inputs["method"] == "gaussian_center_update"
    assert result["split"] == inputs["split"] == render["split"] == "seed0" and render["status"] == "complete"
    order = [f"{i:05d}.png" for i in range(92)]
    assert list(per_view) == order and [f["filename"] for f in render["frames"]] == order
    names = ("candidate",*REFS)
    png = inputs["png_sha256"]
    for name in (*names,"gt","thermal"):
        assert list(png[name]) == order and all(re.fullmatch(r"[a-f0-9]{64}",h) for h in png[name].values())
    views = []
    for i,(name,receipt) in enumerate(zip(order,render["frames"],strict=True)):
        m = re.search(r"_(left|right)_rgb_(\d+)\.png$", receipt["manifest_rgb_identity"])
        camera,frame = m[1],int(m[2])
        assert receipt["index"] == i and abs(receipt["timestamp"]-frame/736)<1e-12
        assert camera == ("left" if frame%2==0 else "right")
        assert png["identity"][name] == receipt["native_audit"]["native_sha256"]
        for arm in ("candidate","rgb_only","curvature_only","wrongtime"):
            assert png[arm][name] == receipt["png_sha256"][arm]
        views.append(dict(index=i,file=name,camera=camera,frame=frame,quarter=frame//184))
    assert [v["frame"] for v in views] == [i for i in range(736) if i%16 in (6,9)]
    results = {}
    for region in REGIONS:
        arm_errors = {arm:[] for arm in names}
        pixels,samples=[],[]
        for view in views:
            row = per_view[view["file"]]
            count = row["candidate"]["regions"][region]["gradient_samples"]
            pixel_count = row["candidate"]["regions"][region]["pixels"]
            assert count>0 and pixel_count>0
            samples.append(count)
            pixels.append(pixel_count)
            for arm in names:
                r=row[arm]["regions"][region]
                assert r["gradient_samples"]==count and r["pixels"]==pixel_count
                sae=r["gradient_abs_error_sum"]
                assert math.isclose(sae/count,r["gradient_MAE"],rel_tol=1e-12,abs_tol=1e-15)
                arm_errors[arm].append(sae)
        for arm in names:
            r=result["table"][arm]["regions"][region]
            assert r["gradient_samples"]==sum(samples) and r["pixels"]==sum(pixels)
            assert math.isclose(math.fsum(arm_errors[arm])/sum(samples),r["gradient_MAE"],rel_tol=1e-12)
        intervals={}
        for ref in REFS:
            audit=paired_block_bootstrap(arm_errors[ref],arm_errors["candidate"],samples,
                                         block_size=4,repetitions=2000,seed=20261114)
            assert audit["blocks"]==23 and audit["last_block_frames"]==4 and audit["valid_relative_repetitions"]==2000
            audit["candidate_lower_frames"]=sum(c<r for c,r in zip(arm_errors["candidate"],arm_errors[ref]))
            intervals[ref]=audit
        subsets={cam:[v["index"] for v in views if v["camera"]==cam] for cam in ("left","right")}
        subsets.update({f"quarter_{q+1}":[v["index"] for v in views if v["quarter"]==q] for q in range(4)})
        context={}
        for key,idx in subsets.items():
            n=sum(samples[i] for i in idx)
            mae={arm:math.fsum(arm_errors[arm][i] for i in idx)/n for arm in names}
            context[key]=dict(frames=len(idx),gradient_samples=n,pixels=sum(pixels[i] for i in idx),
                              original_frame_minmax=[views[idx[0]]["frame"],views[idx[-1]]["frame"]],mae=mae,
                              candidate_minus_ref={ref:mae["candidate"]-mae[ref] for ref in REFS},
                              relative_decrease_percent={ref:100*(1-mae["candidate"]/mae[ref]) for ref in REFS})
        results[region]=dict(pixels=sum(pixels),gradient_samples=sum(samples),paired=intervals,context=context)
    files=paths+[ROOT/"deployment/compare_results.py",Path(__file__).resolve()]
    return dict(split="seed0",scene="HairDryerDark",frames=92,method="gaussian_center_update",
                primary="dark_thermal_structure",supplement="dark",source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
                inputs_verified="stored receipts, ordered PNG identities, per-frame equal support and aggregate sums",
                scale="candidate minus reference; relative reduction=100*(1-E_candidate/E_ref)",
                protocol="Python random.Random(20261114); 23 nonoverlapping contiguous blocks of 4 evaluated frames;"
                         " 2000 paired draws of 23 blocks; pooled gradient sufficient statistics; 2.5/97.5 percentile CI",
                quarter_bins="t=[0,.25),[.25,.5),[.5,.75),[.75,1), from original frame / 736",
                results=results,frame_order=views,no_new_gate=True)


if __name__=="__main__":
    record=run()
    (HERE/"statistics.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for reg,r in record["results"].items():
        print(reg,r["gradient_samples"])
        for k,v in r["paired"].items():
            print(k,v["difference_run_minus_reference"],v["ci95_difference_run_minus_reference"],
                  v["improvement_percent"],v["ci95_improvement_percent"],v["candidate_lower_frames"])
        for k,v in r["context"].items():
            print(k,v["frames"],v["gradient_samples"],[round(v["relative_decrease_percent"][ref],4) for ref in REFS])
