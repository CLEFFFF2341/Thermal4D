"""Evaluate temporal source-anchor cleanup against optimization-only held-out RGB."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
if os.name == "nt":
    dll = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"deployment"))
import ir_temporal_anchors as a
import ir_pair_motion as motion

TARGETS = {"left": [48, 140, 232, 322, 414, 506, 596, 688],
           "right": [49, 141, 231, 323, 415, 507, 597, 689]}
ARMS = ("original", "rgb", "correct_ir", "wrongtime_ir")
REGIONS = ("dark", "full", "valid_dark")
VARIANCE = .03**2


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(p, hashes):
    with Image.open(p) as im:
        if im.size != (320,240) or im.mode not in ("RGB","RGBA"):
            raise ValueError(str(p))
        x = np.asarray(im.convert("RGB"),dtype=np.float32) / 255
    hashes[str(p)] = sha(p)
    return x


def similarity(anchor, neighbor):
    return np.exp(-.5 * np.mean((neighbor - anchor)**2, axis=-1) / VARIANCE)


def clean(anchor, others, thermal, wrong, directions):
    rgb = anchor
    accum = {n: rgb.copy() for n in ARMS[1:]}
    weight_total = {n: np.ones(rgb.shape[:2],np.float32) for n in ARMS[1:]}
    counts = []
    for i, ((flow, back), other) in enumerate(zip(directions,others,strict=True)):
        mapping, _, _, valid = a._fb(flow,back,a.GRID)
        other = a.warp(other,mapping)
        rgb_w = valid * similarity(rgb,other)
        weights = dict(rgb=rgb_w, correct_ir=rgb_w*similarity(thermal[0],a.warp(thermal[i+1],mapping)),
                       wrongtime_ir=rgb_w*similarity(wrong[0],a.warp(wrong[i+1],mapping)))
        counts.append(int(valid.sum()))
        for arm,w in weights.items():
            accum[arm] += w[...,None] * other
            weight_total[arm] += w
    outputs = {"original": rgb}
    effects = {}
    for arm in ARMS[1:]:
        outputs[arm] = accum[arm]/weight_total[arm][...,None]
        effects[arm] = dict(neighbor_weight_sum=float((weight_total[arm]-1).sum(dtype=np.float64)),
                            changed_rgb_mae=float(np.mean(np.abs(outputs[arm]-rgb),dtype=np.float64)))
    return outputs, dict(valid_neighbor_pixels=counts, arms=effects)


def error(pred, target, mask):
    residual = pred.astype(np.float64)-target.astype(np.float64)
    horizontal, vertical = mask[:,1:] & mask[:,:-1], mask[1:] & mask[:-1]
    pix = int(mask.sum())*3
    edges = int(horizontal.sum()+vertical.sum())*3
    pe = float(np.abs(residual[mask]).sum())
    ge = float(np.abs(np.diff(residual,axis=1)[horizontal]).sum() + np.abs(np.diff(residual,axis=0)[vertical]).sum())
    return dict(rgb_count=pix, gradient_count=edges, rgb_abs=pe, gradient_abs=ge,
                rgb_mae=pe/pix if pix else None, gradient_mae=ge/edges if edges else None)


def assess(rows, wrongrows, score_row, t, hashes):
    rgb = [load(row["rgb"], hashes) for row in rows]
    thermal = [load(row["thermal"],hashes) for row in rows]
    wrong = [load(row["thermal"],hashes) for row in wrongrows]
    # Compute each unique edge only once from original source RGB.
    l_lo = a._dis_pair(rgb[1],rgb[0])
    lr = a._dis_pair(rgb[1],rgb[2])
    r_ro = a._dis_pair(rgb[2],rgb[3])
    cleaned = []
    effects = []
    for ids, flows in (((1,0,2),(l_lo,lr)),((2,1,3),((lr[1],lr[0]),r_ro))):
        center, before, after = ids
        imgs,info = clean(rgb[center],(rgb[before],rgb[after]),
                          [thermal[i] for i in ids],[wrong[i] for i in ids],flows)
        cleaned.append(imgs)
        effects.append(info)
    predictions = {}
    for arm in ARMS:
        predictions[arm],counts = motion.predict_pair(cleaned[0][arm],cleaned[1][arm],lr,t)
    _,lv = a._inverse_fractional(*lr,t)
    _,rv = a._inverse_fractional(lr[1],lr[0],1-t)
    assert counts["both"] == int((lv&rv).sum())
    # First read of the evaluation target occurs after all predictions exist.
    truth = load(score_row["rgb"],hashes)
    dark = truth @ a.LUMA < .2
    masks = dict(dark=dark,full=np.ones_like(dark),valid_dark=dark & lv & rv)
    regions = {name:{arm:error(predictions[arm],truth,mask) for arm in ARMS} for name,mask in masks.items()}
    return dict(regions=regions, support=dict(counts, dark=int(dark.sum()),valid_dark=int((dark&lv&rv).sum())),
                cleaned_LR=effects)


def aggregate(rows):
    summary = {}
    for region in REGIONS:
        arms = {}
        for arm in ARMS:
            cells = [r["regions"][region][arm] for r in rows]
            armdata = {}
            for metric in ("rgb","gradient"):
                count=sum(c[metric+"_count"] for c in cells)
                vs=[c[metric+"_mae"] for c in cells if c[metric+"_mae"] is not None]
                armdata[metric+"_count"]=count
                armdata[metric+"_frame_mean"]=float(np.mean(vs)) if vs else None
                armdata[metric+"_pooled"]=sum(c[metric+"_abs"] for c in cells)/count if count else None
            arms[arm]=armdata
        comparisons = {}
        for ref in ("original","rgb","wrongtime_ir"):
            comps={}
            for metric in ("rgb","gradient"):
                k=metric+"_mae"
                diff=[r["regions"][region][ref][k]-r["regions"][region]["correct_ir"][k] for r in rows
                      if r["regions"][region][ref][k] is not None]
                comps[metric]=dict(mean=float(np.mean(diff)) if diff else None,better=sum(x>0 for x in diff),
                                   worse=sum(x<0 for x in diff),equal=sum(x==0 for x in diff))
            comparisons[ref+"_minus_correct"]=comps
        summary[region]=dict(arms=arms,comparisons=comparisons)
    return summary


def main():
    start=time.monotonic()
    files=[ROOT/"data/validation/alignment.json",ROOT/"data/validation_wrongtime/alignment.json"]
    reg,wr=(json.loads(p.read_text())["train"] for p in files)
    index={a.frame_key(row):row for row in reg}
    windex={a.frame_key(row):row for row in wr}
    assert len(index)==len(windex)==len(reg)==len(wr)==644
    chosen={(c,t) for c,ts in TARGETS.items() for t in ts}
    forbidden=chosen | {(c,(t+368)%736) for c,t in chosen}
    keys=set(index)-forbidden
    assert len(forbidden)==32 and len(keys)==612
    assert keys == {(c,(t+368)%736) for c,t in keys}
    for (c,t),row in windex.items():
        assert row["rgb"]==index[c,t]["rgb"] and row["thermal"]==index[c,(t+368)%736]["thermal"]
    hashes, rows = {}, []
    for c,targets in TARGETS.items():
        ordered=sorted(t for cam,t in keys if cam==c)
        for block,t in enumerate(targets,1):
            left=[v for v in ordered if v<t][-2:]
            right=[v for v in ordered if v>t][:2]
            ids=left+right
            assert len(ids)==4
            fraction=(t-ids[1])/(ids[2]-ids[1])
            data=assess([index[c,i] for i in ids],[windex[c,i] for i in ids],index[c,t],fraction,hashes)
            rows.append(dict(camera=c,block=block,target=t,anchors=ids,fraction=fraction,
                             wrong_ir_ids=[(v+368)%736 for v in ids],**data))
    assert not ({index[x]["thermal"] for x in chosen}&set(hashes))
    summaries={"all":aggregate(rows)}
    gates={}
    for c in TARGETS:
        summaries[c]=aggregate([r for r in rows if r["camera"]==c])
        scores=summaries[c]["dark"]["arms"]
        for ref in ("original","rgb","wrongtime_ir"):
            gates[c+"_gradient_vs_"+ref]=scores["correct_ir"]["gradient_frame_mean"]<scores[ref]["gradient_frame_mean"]
        gates[c+"_rgb_vs_original"]=scores["correct_ir"]["rgb_frame_mean"]<=scores["original"]["rgb_frame_mean"]
    result=dict(rows=rows,summaries=summaries,gates=gates,eligible=all(gates.values()),inputs_sha256=hashes,
                dependencies_sha256={str(p):sha(p) for p in files+[OUT/"PLAN_zh.md",Path(__file__),Path(a.__file__),Path(motion.__file__)]},
                seconds=time.monotonic()-start,pid=os.getpid())
    with (OUT/"result.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({"eligible":result["eligible"],"gates":gates,"inputs":len(hashes)}))


if __name__ == "__main__":
    main()
