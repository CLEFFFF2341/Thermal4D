"""Auxiliary seed0-only floating-point replay of five frozen center-mixture models."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
if os.name == "nt":
    dlls = os.add_dll_directory(str(Path(sys.prefix)/"Library/bin"))
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = OUT.parents[3]
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_temporal_anchor_filter as scorer
import render_gaussian_center_update as center
from gaussian_cpu_render import to_png_codes

GROUPS = ("cpu_base","rgb_only","curvature_only","candidate","wrongtime")
REFERENCES = ("rgb_only","wrongtime")
Q = (.5,.9,.95,.99,.999,1.)


class Differences:
    """Store all scalar absolute changes once, with ROI samples at the front and the rest at the back."""
    def __init__(self, count):
        self.values = np.empty(count,np.float32)
        self.front = 0
        self.back = count
        self.signed = {"full":0.,"roi":0.}

    def add(self, candidate, other, mask):
        delta = candidate-other
        self.signed["full"] += float(np.sum(delta,dtype=np.float64))
        self.signed["roi"] += float(np.sum(delta[mask],dtype=np.float64))
        np.abs(delta,out=delta)
        inside,outside = delta[mask].ravel(),delta[~mask].ravel()
        self.values[self.front:self.front+len(inside)] = inside
        self.values[self.back-len(outside):self.back] = outside
        self.front += len(inside)
        self.back -= len(outside)
        if self.front > self.back:
            raise RuntimeError("Too many RGB samples")

    def finish(self):
        if self.front != self.back:
            raise RuntimeError("Incomplete difference coverage")
        result = {}
        for name,vals in (("roi",self.values[:self.front]),("full",self.values)):
            if not len(vals):
                raise ValueError("Empty radiance difference population")
            result[name] = dict(samples=len(vals),nonzero_fraction=float(np.count_nonzero(vals)/len(vals)),
                                fraction_ge_half_code=float(np.count_nonzero(vals >= .5/255)/len(vals)),
                                signed_mean=self.signed[name]/len(vals),mean_absolute=float(vals.mean(dtype=np.float64)),
                                abs_quantiles=dict(zip(map(str,Q),np.quantile(vals,Q,method="linear",overwrite_input=True).tolist(),strict=True)))
        return result


def scored_codes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Scored input SHA changed: {path}")
    with Image.open(io.BytesIO(data)) as img:
        if img.mode not in ("RGB","RGBA") or img.size != (320,240):
            raise ValueError(f"Unexpected scored PNG layout: {path}")
        return np.asarray(img.convert("RGB"),np.uint8)


def measure(p, gt, mask, gradient):
    s = gradient(p,gt,mask)
    mse = np.mean(np.square(p.astype(np.float64)-gt),dtype=np.float64)
    return dict(**s,PSNR=scorer.psnr(p,gt),PSNR64=float(-10*np.log10(mse)))


def table(rows):
    result = {}
    for arm in GROUPS:
        v = [r["floating"][arm] for r in rows]
        count = sum(s["gradient_samples"] for s in v)
        result[arm] = dict(E=sum(s["gradient_abs_error_sum"] for s in v)/count,gradient_samples=count,
                           PSNR=float(np.mean([s["PSNR"] for s in v],dtype=np.float32)),
                           PSNR64=float(np.mean([s["PSNR64"] for s in v],dtype=np.float64)))
    return result


def paired(rows, summary):
    result = {}
    for arm in GROUPS:
        if arm == "candidate":
            continue
        rec = {}
        for name,row_key,sign in (("E","gradient_MAE",-1),("PSNR","PSNR",1),("PSNR64","PSNR64",1)):
            delta = np.array([r["floating"]["candidate"][row_key]-r["floating"][arm][row_key] for r in rows])
            rec[name] = dict(candidate_minus_control=summary["candidate"][name]-summary[arm][name],
                             wins=int((sign*delta>0).sum()),ties=int((delta==0).sum()),losses=int((sign*delta<0).sum()))
        result[arm] = rec
    return result


def audit():
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    records = (RUN/"training.json",RUN/"render/render.json",RUN/"quality/inputs.json",
               RUN/"quality/result.json",RUN/"quality/per_view.json")
    sources = {str(p):center.sha(p) for p in (*records,Path(__file__),OUT/"PLAN_zh.md")}
    fit,render,inputs,quality,previous = [json.loads(p.read_bytes()) for p in records]
    if (fit["schema"] != "center_mixture.training.v1" or render["schema"] != "center_mixture.render.v1"
            or any(d["split"] != "seed0" for d in (fit,render,inputs,quality))
            or any(d["method"] != "center_mixture" for d in (inputs,quality))
            or render["status"] != "complete" or fit["status"] != "complete"
            or render["fit_receipt_sha256"] != sources[str(records[0])]
            or quality["inputs_sha256"] != sources[str(records[2])] or quality["per_view_sha256"] != sources[str(records[4])]
            or render["weights_sha256"] != fit["weights_sha256"] or not render["quality_claims_allowed"]):
        raise ValueError("Mixture render/fit/scoring receipts disagree")
    checkpoint,_,manifest = center.renderer.split_paths("seed0")
    if (render["checkpoint"]["sha256"] != fit["checkpoint_sha256"] or fit["checkpoint_sha256"] != checkpoint["sha256"]
            or fit["manifest_sha256"] != center.sha(manifest) or render["manifest_sha256"] != fit["manifest_sha256"]):
        raise ValueError("Checkpoint or seed0 manifest changed")
    for p,digest in render["sources_sha256"].items():
        if center.sha(Path(p)) != digest:
            raise ValueError(f"Renderer source changed since original predictions: {p}")
        sources[p] = digest
    for p in (scorer.METRIC_SOURCE,Path(scorer.__file__)):
        if inputs["sources_sha256"][str(p)] != center.sha(p):
            raise ValueError(f"Evaluator source changed: {p}")
        sources[str(p)] = inputs["sources_sha256"][str(p)]
    functions = scorer.reference_functions(scorer.METRIC_SOURCE.read_bytes())
    model = center.geometry.load_model(checkpoint["path"],checkpoint["sha256"])
    models = center.load_updates(model,Path(fit["weights_dir"]),fit["weights_sha256"])
    rows = json.loads(manifest.read_bytes())["test"]
    if len(rows) != 92 or len(render["frames"]) != 92 or set(models) != set(GROUPS):
        raise ValueError("Incorrect internal sample or model count")
    diff = {a:Differences(len(rows)*320*240*3) for a in REFERENCES}
    frames = []
    bins = {a:[] for a in GROUPS}
    for i,(row,source_frame) in enumerate(zip(rows,render["frames"],strict=True)):
        name = f"{i:05d}.png"
        if (source_frame["index"] != i or source_frame["filename"] != name or row["rgb"] != source_frame["manifest_rgb_identity"]
                or row["timestamp"] != source_frame["timestamp"]):
            raise ValueError(f"Render frame identity differs: {i}")
        gt,ir = [scored_codes(Path(inputs["folders"][k])/name,inputs["png_sha256"][k][name]).astype(np.float32)/255
                 for k in ("gt","thermal")]
        mask = functions["region_masks"](gt,ir)[scorer.ROI]
        images,_ = center.render_groups(models,row)
        scores,audits = {},{}
        for a in GROUPS:
            digest = inputs["png_sha256"][a][name]
            if source_frame["png_sha256"][a] != digest:
                raise ValueError(f"Scoring and render PNG identity differs: {a}/{name}")
            png = scored_codes(Path(inputs["folders"][a])/name,digest)
            codes = to_png_codes(images[a])
            unequal = int(np.count_nonzero(png!=codes))
            if unequal:
                raise ValueError(f"Floating replay disagrees with {a}/{name} at {unequal} channel samples")
            quantized = measure(codes.astype(np.float32)/255,gt,mask,functions["gradient_error"])
            ref = previous[name][a]
            original = ref["regions"][scorer.ROI]
            if (quantized["PSNR"] != ref["full"]["PSNR"] or
                    any(quantized[k] != original[k] for k in ("gradient_samples","gradient_abs_error_sum","gradient_MAE"))):
                raise ValueError(f"Requantized frame scores differ for {a}/{name}")
            scores[a] = measure(images[a],gt,mask,functions["gradient_error"])
            bins[a].append(quantized)
            audits[a] = dict(scored_png_sha256=digest,unequal_channel_samples=unequal)
        for a in REFERENCES:
            diff[a].add(images["candidate"],images[a],mask)
        frames.append(dict(index=i,filename=name,roi_pixels=int(mask.sum()),floating=scores,quantization=audits))
        if (i+1)%16==0:
            print(f"Auxiliary float replay {i+1}/92",flush=True)
    summary = table(frames)
    quant_table = table([dict(floating={a:bins[a][i] for a in GROUPS}) for i in range(len(rows))])
    for a,q in quant_table.items():
        if q["PSNR"] != quality["table"][a]["full"]["PSNR"] or q["E"] != quality["table"][a]["regions"][scorer.ROI]["gradient_MAE"]:
            raise ValueError(f"Requantized aggregate scores differ for {a}")
    distributions = {a:diff[a].finish() for a in REFERENCES}
    return dict(status="complete",scope="auxiliary seed0 float sensitivity only",pid=os.getpid(),started_utc=utc,
                finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                checkpoint=checkpoint,weights_sha256=fit["weights_sha256"],sources_sha256=sources,
                floating=summary,requantized=quant_table,comparisons=paired(frames,summary),frames=frames,
                verified_pngs=len(rows)*len(GROUPS),verified_channel_samples=len(rows)*len(GROUPS)*320*240*3,
                differences=distributions)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true")
    if parser.parse_args().check_only:
        mask = np.array([[True,False]])
        x = np.array([[[0.,.5,.25],[.1,.2,.3]]],np.float32)
        d = Differences(12)
        d.add(x,np.zeros_like(x),mask)
        d.add(np.zeros_like(x),x,mask)
        dist = d.finish()
        assert dist["full"]["signed_mean"] == 0 and dist["roi"]["samples"] == 6
        np.testing.assert_allclose(list(dist["full"]["abs_quantiles"].values()),np.quantile(np.tile(x.ravel(),2),Q))
        print("Synthetic pooled difference and ROI quantiles match.")
    else:
        result = OUT/"result.json"
        if result.exists():
            raise FileExistsError(result)
        rec = audit()
        with result.open("x",encoding="utf-8") as f:
            json.dump(rec,f,indent=2,allow_nan=False)
