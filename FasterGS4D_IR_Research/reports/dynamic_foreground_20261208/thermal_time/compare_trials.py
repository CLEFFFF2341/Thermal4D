"""Join the strictly matched HotPress timing-predictor runs and release the next GPU job."""
import gzip
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from deployment.render_temporal_fusion import digest,read,write
from reports.dynamic_foreground_20261208.evaluation.evaluate import summarize


def main():
    scope=HERE.parent/"results/HotPressMachine"
    arms={"candidate":"time_windows_sampling_joint","rgb_motion":"time_windows_sampling_rgb","uniform":"time_windows"}
    tables={}
    sources={}
    for key,method in arms.items():
        path=scope/method/"seed0/base/metrics.json"
        rec=read(path)
        assert rec["method"]==method and rec["seed"]==0 and rec["scene"]=="HotPressMachine"
        file=path.parent/rec["per_frame"]["file"]
        assert digest(file)==rec["per_frame"]["sha256"]
        sources[key]=dict(metrics_sha256=digest(path),weights=rec["source"]["checkpoint_sha256"])
        tables[key]=json.loads(gzip.decompress(file.read_bytes()))
    rows=[]
    for i,(j,r,u) in enumerate(zip(*tables.values(),strict=True)):
        assert all(row["index"]==i and row["rgb"]==j["rgb"] and row["gradient_samples"]==j["gradient_samples"] for row in (r,u))
        rows.append(dict(index=i,gradient_samples=j["gradient_samples"],models={
            "candidate":j["models"]["candidate"],"rgb_motion":r["models"]["candidate"],
            "uniform":u["models"]["candidate"],"dtg":u["models"]["dtg"]}))
    all_scores=summarize(rows)
    for row in rows:
        m=row["models"]
        row["models"]={"candidate":m["rgb_motion"],"uniform":m["uniform"]}
    out=HERE/"HotPressMachine_sampling_results.json"
    write(out,dict(scene="HotPressMachine",seed=0,inputs=sources,primary=all_scores,
         rgb_motion_vs_uniform=summarize(rows)["candidate_minus"]["uniform"]))
    write(HERE/"queue_done.json",dict(scene="HotPressMachine",status="finished",metrics_sha256=digest(out)))


if __name__=="__main__":
    main()
