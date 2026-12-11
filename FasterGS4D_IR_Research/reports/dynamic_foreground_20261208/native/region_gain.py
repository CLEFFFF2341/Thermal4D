"""Measure where a new native Bacon run gained against its controls on the declared development split."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from seed_cloud import HERE, ROOT, digest, save_json
sys.path.insert(0,str(ROOT))
from reports.dtg_cross_scene.evaluate_suite import decode
from reports.dtg_pair_diagnosis.spatial import bacon_shapes, classify, secant_weight
from reports.pourhotwater_training_controls.verification import audit


def analyze(receipt):
    rec=json.loads(receipt.read_bytes())
    scene=rec["scene"]
    assert rec["stage"]=="base"
    suite=ROOT/"reports/dtg_cross_scene"
    ref=json.loads(gzip.decompress((suite/scene/"rows.json.gz").read_bytes()))["test"]
    geo=suite/"geometry"/scene
    data=ROOT/".runtime/dtg_cross_scene"/scene/"faster"
    rows=json.loads((data/"alignment.json").read_bytes())["test"]
    assert digest(data/"alignment.json")==rec["cameras_sha256"]
    hashes=json.loads((geo/"aligned_png_sha256.json").read_bytes())
    predictions=ROOT/"artifacts/dtg_cross_scene"/scene
    base=predictions/"faster/base/test_rgb.zip"
    dtg=predictions/"dtg/base/test_rgb.zip"
    variant=ROOT/rec["predictions"]["test"]["path"]
    assert digest(variant)==rec["predictions"]["test"]["sha256"]
    baseline=json.loads((suite/scene/"comparison.json").read_bytes())["prediction_sha256"]
    assert all(digest(p)==baseline[str(p.relative_to(ROOT))] for p in (base,dtg))
    masks=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    names=["full","dark_thermal_structure","strong_rgb_edge","upper_half"]
    if scene=="Bacon":
        names+=["above_table_rear_edge","edge_band","below_outside_tray","below_inside_tray"]
    accum=[]
    with ExitStack() as stack:
        zips=[stack.enter_context(ZipFile(p)) for p in (base,variant,dtg)]
        for i,row in enumerate(rows):
            arrays=[]
            for band in ("rgb","thermal"):
                key=f"{band}/{row[band]}"
                pixels=(data/key).read_bytes()
                assert hashlib.sha256(pixels).hexdigest()==hashes[key]
                arrays.append(decode(pixels))
            rgb,ir=arrays
            labels=classify(rgb,ir,masks)
            regions=[np.ones_like(labels,dtype=bool),labels>=6,labels%2==1,np.indices(labels.shape)[0]<120]
            if scene=="Bacon":
                physical,_=bacon_shapes(i,ref[i]["camera"])
                regions += [physical==code for code in range(4)]
            error=np.stack([np.square(decode(z.read(f"{i:05d}.png")).astype(np.int32)-rgb).sum(axis=2,dtype=np.int32)
                           for z in zips])
            sums=error.sum(axis=(1,2),dtype=np.int64)
            assert sums[0]==ref[i]["faster_base"]["sse_u8"] and sums[2]==ref[i]["dtg_base"]["sse_u8"]
            w=np.array([secant_weight(*sums[:2]),secant_weight(*sums[1:])])
            values=[]
            for region in regions:
                subtotal=error[:,region].sum(axis=1,dtype=np.int64)
                values.append((subtotal[:-1]-subtotal[1:])*w)
            accum.append(values)
    matrix=np.array(accum)
    def summary(indices):
        avg=matrix[indices].mean(axis=0)
        return {name:{"gain_vs_old_faster_db":float(gain),"remaining_deficit_to_dtg_db":float(deficit)}
                for name,(gain,deficit) in zip(names,avg,strict=True)}
    out=dict(scene=scene,method=rec["method"],seed=rec["seed"],receipt_sha256=digest(receipt),source_sha256=digest(Path(__file__)),
             formulation="Individual frame signed PSNR contributions use the common whole-frame secant multiplier for each comparison. "
                         "RGB edges, dark thermal and screen coordinates overlap. Bacon's last four regions are disjoint.",
             groups={k:summary([i for i,r in enumerate(ref) if k=="all" or k==r["camera"]]) for k in ("all","left","right")},
             chronological_eighths=[dict(first=int(q[0]), last=int(q[-1]), regions=summary(q)) for q in np.array_split(np.arange(len(rows)),8)])
    save_json(receipt.with_name("region_gain.json"),out)
    print(json.dumps(out["groups"]["all"],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render_receipt",type=Path)
    analyze(parser.parse_args().render_receipt)
