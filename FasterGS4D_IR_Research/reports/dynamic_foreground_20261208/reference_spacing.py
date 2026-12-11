"""Evaluate frozen multiband fusion when only one in four source views per camera is retained."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE/"transport"))
sys.path.insert(0,str(ROOT))
from bands import Bank, apply
from experiment import ART, Camera, SUITE, decode, read, sha
from transport import Transport
import numpy as np
from reports.pourhotwater_rgb_repair.compare import geometry_error
from reports.pourhotwater_training_controls.verification import audit
from reports.dynamic_foreground_20261208.evaluation.evaluate import summarize
from reports.dynamic_foreground_20261208.virtual.prepare import save


def test(scene):
    bank=Bank(scene)
    track={}
    for i,r in enumerate(bank.rows["train"]):
        track.setdefault(r["rgb"].rsplit("_rgb_",1)[0],[]).append(i)
    keep=sorted(i for ids in track.values() for i in sorted(ids,key=lambda k:bank.cameras[k].t)[::4])
    bank.colors=[bank.colors[i] for i in keep]
    bank.cameras=[bank.cameras[i] for i in keep]
    bank.geom=Transport(bank.cameras,bank.colors,bank.geom.cloud)
    original=read(HERE/"transport"/f"{scene}_bands.json")
    fit_file=HERE/"transport"/f"{scene}_bands_fit.json"
    assert sha(fit_file)==original["fit_sha256"]
    weights=read(fit_file)["weights"]
    out=ROOT/".runtime/dynamic_foreground_20261208/spacing"/scene
    out.mkdir(parents=True,exist_ok=True)
    targets=bank.rows["test"]
    arrays={m:np.lib.format.open_memmap(out/(m+".npy"),mode="w+",dtype="u1",shape=(len(targets),240,320,3))
            for m in ("reference","faster","dtg")}
    started=time.monotonic()
    used=set()
    with ExitStack() as stack:
        archives={m:stack.enter_context(ZipFile(ART/scene/m/"base/test_rgb.zip")) for m in ("dtg","faster")}
        for i,r in enumerate(targets):
            cam=Camera.from_row(r)
            common,gates,idx,pose_conf=bank.refs(cam)
            assert all(abs(cam.t-bank.cameras[j].t)>1e-8 for j in idx)
            used.update(keep[j] for j in idx)
            for mode,array in arrays.items():
                native=None if mode=="reference" else decode(archives[mode].read(f"{i:05d}.png"))
                array[i]=apply(bank.options(common,native),gates,{"ir":weights[mode]["ir"]},pose_conf,native)["ir"]
    for pred in arrays.values():
        pred.flush()
    timing=time.monotonic()-started
    # Official test RGB/IR are first opened after the complete candidate arrays have been materialized.
    rgb_hash=read(SUITE/"geometry"/scene/"aligned_png_sha256.json")
    region=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    import gzip
    with gzip.open(SUITE/scene/"rows.json.gz","rt") as f:
        old=json.load(f)["test"]
    full=np.load(ROOT/".runtime/dynamic_foreground_20261208/transport/bands"/scene/"faster_ir.npy",mmap_mode="r")
    rows=[]
    for i,r in enumerate(targets):
        imgs=[]
        for band in ("rgb","thermal"):
            key=band+"/"+r[band]
            raw=(bank.data/key).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==rgb_hash[key]
            imgs.append(decode(raw))
        gt,ir=imgs
        mask=region(gt.astype("f4")/255,ir.astype("f4")/255)["dark_thermal_structure"]
        mx,my=mask[:,1:]&mask[:,:-1],mask[1:]&mask[:-1]
        n=3*int(mx.sum()+my.sum())
        assert n==old[i]["gradient_samples"]
        ms={k:geometry_error(gt,v[i],mx,my) for k,v in arrays.items()}
        ms["candidate"]=ms.pop("faster")
        ms["faster_full_bank"]=geometry_error(gt,full[i],mx,my)
        ms["dtg_native"]=old[i]["dtg_base"]
        rows.append(dict(index=i,gradient_samples=n,models=ms))
    result=summarize(rows)
    result.update(scene=scene,retained_reference_frames=len(keep),full_training_frames=len(bank.rows["train"]),
                  unique_used=len(used),strict_offtime=True,fit_sha256=sha(fit_file),
                  freeze="all Gaussian and fusion weights unchanged; thinning at inference only",
                  source_sha256=sha(Path(__file__)),seconds_three_arms=timing)
    save(HERE/"spacing"/f"{scene}.json",result)
    print(scene,result["models"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",nargs="+")
    for item in parser.parse_args().scene:
        test(item)
