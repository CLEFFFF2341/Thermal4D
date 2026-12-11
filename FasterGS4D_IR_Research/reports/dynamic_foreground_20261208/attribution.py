"""Locate the gains of a frozen Bacon candidate using exactly the earlier diagnostic regions."""
import argparse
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from reports.dtg_pair_diagnosis.temporal_change import gt_alignment, decode
from reports.dtg_pair_diagnosis.spatial import bacon_shapes
from reports.dynamic_foreground_20261208.virtual.prepare import sha, read, save
from reports.pourhotwater_training_controls.verification import audit


def compare(candidate, signature, tag):
    assert sha(candidate) == signature
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    src = ROOT / "reports/dtg_cross_scene"
    scene = "Bacon"
    ready = read(src/"geometry"/scene/"ready.json")
    data = Path(ready["faster_dataset"])
    manifest = read(data/"alignment.json")
    digests = read(src/"geometry"/scene/"aligned_png_sha256.json")
    expected = read(src/scene/"comparison.json")["prediction_sha256"]
    with gzip.open(src/scene/"rows.json.gz","rt") as f:
        old = json.load(f)["test"]
    @lru_cache(maxsize=10)
    def gt(key):
        blob=(data/key).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==digests[key]
        return decode(blob)
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    records=[]
    with ExitStack() as stack:
        originals={}
        for model in ("faster","dtg"):
            path = ROOT/"artifacts/dtg_cross_scene"/scene/model/"base/test_rgb.zip"
            assert sha(path)==expected[str(path.relative_to(ROOT))]
            originals[model]=stack.enter_context(ZipFile(path))
        if candidate.suffix==".zip":
            archive=stack.enter_context(ZipFile(candidate))
        else:
            array=np.load(candidate,mmap_mode="r")
            assert array.shape==(len(old),240,320,3) and array.dtype==np.uint8
        for i,row in enumerate(manifest["test"]):
            target=gt("rgb/"+row["rgb"])
            ir=gt("thermal/"+row["thermal"])
            thermal=region(target[:,:,::-1].astype("f4")/255,ir[:,:,::-1].astype("f4")/255)["dark_thermal_structure"]
            aligned=[gt_alignment(target,gt("rgb/"+manifest["train"][j]["rgb"])) for j in (i-1,i+1) if 0<=j<len(old)]
            interior=np.logical_and.reduce([x[1] for x in aligned])
            smooth=cv2.GaussianBlur(target.astype("f4"),(5,5),1)
            score=np.mean([abs(smooth-x[0]).mean(2) for x in aligned],axis=0)
            change=interior & (score>np.quantile(score[interior],.8))
            zones,_=bacon_shapes(i,old[i]["camera"])
            masks={"all":np.ones_like(change),"high_change":change,"remaining":~change,"above_table":zones==0,
                   "thermal_edge":thermal}
            name=f"{i:05d}.png"
            rgb=decode(archive.read(name)) if candidate.suffix==".zip" else array[i,:,:,::-1]
            err=np.square(rgb.astype("i4")-target).sum(2,dtype=np.int64)
            r={}
            for label,z in originals.items():
                base=np.square(decode(z.read(name)).astype("i4")-target).sum(2,dtype=np.int64)
                total=base.sum()
                assert total==old[i][label+"_base"]["sse_u8"]
                gap=10*np.log10(total/err.sum())
                factor=gap/(total-err.sum()) if total!=err.sum() else 10/(np.log(10)*total)
                r[label]={n:float((base-err)[m].sum()*factor) for n,m in masks.items()}
                assert abs(r[label]["high_change"]+r[label]["remaining"]-gap)<1e-10
            records.append(r)
    groups={}
    ix=np.arange(len(records))
    for name,idx in {"all":ix,"originally_difficult_intervals":ix[(ix<=151)|((ix>=380)&(ix<=455))|(ix>=532)],
                     "reverse_interval_152_227":ix[152:228], "frame_593":[593]}.items():
        groups[name]={model:{reg:float(np.mean([records[i][model][reg] for i in idx]))
                            for reg in records[0][model]} for model in originals}
    save(HERE/"attribution"/f"{tag}.json",dict(scene=scene,frames=len(records),candidate_sha256=signature,
         sign="candidate minus native comparator, signed contributions in per-frame mean dB",groups=groups))
    print(tag,groups["all"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("candidate",type=Path)
    p.add_argument("sha256")
    args=p.parse_args()
    compare(args.candidate,args.sha256,args.tag)
