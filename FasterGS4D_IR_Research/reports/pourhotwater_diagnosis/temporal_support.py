"""Measure temporal support of the learned 4D Gaussians before camera visibility culling."""
import gc
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
from gaussian_cpu_geometry import load_model, temporal_gate


def measure(scene):
    report=ROOT/"reports/generalization_20261124"/scene/"faster"
    rec=json.loads((report/"train.json").read_bytes())
    man=json.loads((ROOT/"data/generalization_20261124"/scene/"alignment.json").read_bytes())
    m=load_model(Path(rec["checkpoint"]),rec["checkpoint_sha256"])
    n=len(man["test"])
    samples=np.linspace(1,n-2,32,dtype=int).tolist()
    active_counts=[]
    continuity=[]
    for i in samples:
        active,_=temporal_gate(m,man["test"][i]["timestamp"])
        prev,_=temporal_gate(m,man["test"][i-1]["timestamp"])
        nxt,_=temporal_gate(m,man["test"][i+1]["timestamp"])
        active_counts.append(int(active.sum()))
        continuity.append(float((active & prev & nxt).sum()/active.sum()))
    half_width=np.sqrt(2*m["temporal_variance"]*np.log(np.maximum(1,np.minimum(20.,255.*m["opacity"]))))
    center=m["means_t"]
    valid=(m["valid"] & (m["opacity"]>=1/255))
    span=np.where(valid,np.maximum(0.,np.minimum((n-1)/n,center+half_width)-np.maximum(0.,center-half_width)),0.)*n
    return dict(gaussians=len(center),checkpoint_sha256=rec["checkpoint_sha256"],
                sampled_test_indices=samples,temporal_active_counts=active_counts,mean_active=float(np.mean(active_counts)),
                median_in_range_temporal_support_in_frame_intervals=float(np.median(span)),
                mean_fraction_active_at_both_adjacent_times_given_active_now=float(np.mean(continuity)))


if __name__=="__main__":
    scores={}
    for scene in ("PourHotWater","Heatingtable"):
        scores[scene]=measure(scene)
        gc.collect()
    print({s:(v["mean_active"],v["median_in_range_temporal_support_in_frame_intervals"],v["mean_fraction_active_at_both_adjacent_times_given_active_now"]) for s,v in scores.items()})
    (HERE/"temporal_support.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n",encoding="utf8")
