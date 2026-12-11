"""Verify the learned color slopes and pair official rows with their exact fixed-geometry control."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/"native"))
from seed_cloud import digest,save_json
from reports.dynamic_foreground_20261208.evaluation.evaluate import summarize


def score_rows(method):
    folder=HERE.parent/"results/Bacon"/method/"seed0/base"
    d=json.loads((folder/"metrics.json").read_bytes())
    f=folder/d["per_frame"]["file"]
    assert digest(f)==d["per_frame"]["sha256"]
    return d,json.loads(gzip.decompress(f.read_bytes()))


def run():
    selected=json.loads((HERE/"Bacon/selection.json").read_bytes())["selected_geometry"]
    base,b_rows=score_rows(selected)
    score,rows=score_rows(selected+"_timecolor")
    assert score["references"]==base["references"]
    paired=[]
    for a,b in zip(rows,b_rows,strict=True):
        assert all(a[k]==b[k] for k in ("index","rgb","thermal","camera","timestamp","gradient_samples"))
        paired.append({**a,"models":{"candidate":a["models"]["candidate"],"same_geometry":b["models"]["candidate"]}})
    z=summarize(paired)
    doc=json.loads((HERE/"Bacon/render_base.json").read_bytes())
    path=ROOT/doc["checkpoint_path"]
    assert digest(path)==doc["checkpoint_sha256"]
    train=ROOT/doc["checkpoint_path"].replace("artifacts/","reports/")
    tr=json.loads(train.with_name("train.json").read_bytes())
    assert tr["checkpoint_sha256"]==doc["checkpoint_sha256"] and tr["iterations"]==30000
    state=torch.load(path,map_location="cpu",weights_only=False,mmap=True)["model_state_dict"]
    packed=state["gaussians._sh_coefficients_0"].numpy()
    assert packed.shape==(tr["final_gaussians"],1,8) and np.isfinite(packed).all()
    # One unclipped local temporal sigma shifts the RGB intercept by SH_C0 * slope.
    slope=packed[:,0,3:6]
    codes=np.sqrt((slope**2).mean(axis=1))*np.float32(0.28209479177387814*255)
    q=(.1,.5,.9,.99)
    fit=dict(gaussians=len(packed),nonzero_slopes=int(np.any(slope!=0,axis=1).sum()),
             quantile_probabilities=q,one_local_sigma_raw_rgb_rms_8bit_quantiles=np.quantile(codes,q).tolist(),
             parametric_units="Before clipping/visibility/compositing; these are per-Gaussian color changes, not image-space gains.")
    save_json(HERE/"Bacon/slope_comparison.json",dict(scene="Bacon",seed=0,stage="base",
        selection_sha256=digest(HERE/"Bacon/selection.json"),matched_geometry=selected,trained_rgb_effect=fit,
        checkpoint_sha256=doc["checkpoint_sha256"],script_sha256=digest(Path(__file__)),
        color_rows_sha256=score["per_frame"]["sha256"],reference_rows_sha256=base["per_frame"]["sha256"],
        paired_32_frame_blocks=z))


if __name__=="__main__":
    run()
