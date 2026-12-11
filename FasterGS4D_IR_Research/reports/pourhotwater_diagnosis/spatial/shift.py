"""Cross-fit bounded integer translations to diagnose spatial residuals on the fixed probe views."""
import hashlib
import io
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROBE = HERE.parent/"fit/probe_result.json"
INPUTS = ROOT/"reports/generalization_20261124/PourHotWater/native_evaluation/quality/inputs.json"
ALIGN = ROOT/"reports/generalization_20261124/PourHotWater/data/alignment.json"
MODELS = ("dtg","faster_refined")
WIDTH, HEIGHT, BLOCK, RADIUS = 320, 240, 32, 3
SHIFTS = sorted(((y,x) for y in range(-RADIUS,RADIUS+1) for x in range(-RADIUS,RADIUS+1)),
                key=lambda s:(s[0]**2+s[1]**2,s[0],s[1]))
assert SHIFTS[0] == (0,0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_png(path, expected):
    raw = path.read_bytes()
    assert sha(raw) == expected
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size == (WIDTH, HEIGHT)
        return np.array(im.convert("RGB"), dtype=np.int32)


def tiles():
    yy, xx = np.indices((HEIGHT,WIDTH))
    x0 = (xx//BLOCK)*BLOCK
    y0 = (yy//BLOCK)*BLOCK
    inside = ((xx-x0>=RADIUS) & (yy-y0>=RADIUS) &
              (np.minimum(WIDTH,x0+BLOCK)-xx>RADIUS) & (np.minimum(HEIGHT,y0+BLOCK)-yy>RADIUS))
    y,x = np.nonzero(inside)
    ids = (y//BLOCK)*((WIDTH+BLOCK-1)//BLOCK) + x//BLOCK
    n = int(ids.max())+1
    return x,y,ids,[np.flatnonzero(ids==b) for b in range(n)]


def measure(gt,pred,x,y,ids,fold_a,n):
    # target[p] is compared with pred[p + (dy,dx)] at the SAME target coordinates for all 49 candidates.
    target = gt[y,x]
    energies = np.empty((2,n,len(SHIFTS)),np.int64)
    for i,(dy,dx) in enumerate(SHIFTS):
        diff = pred[y+dy,x+dx] - target
        sq = np.einsum("ij,ij->i",diff,diff)
        for f,choose in enumerate((fold_a,~fold_a)):
            # RGB code differences are squared and summed in int32; the integer bin sums fit exactly in float64.
            energies[f,:,i] = np.bincount(ids[choose],weights=sq[choose],minlength=n).astype(np.int64)
    zero = int(energies[:,:,0].sum())
    modes = {}
    for mode, costs in (("local",energies), ("global",energies.sum(axis=1,keepdims=True))):
        fitted = costs.argmin(axis=2)
        count = costs.shape[1]
        tested = int(sum(costs[1-fit,np.arange(count),fitted[fit]].sum() for fit in (0,1)))
        histogram = np.bincount(fitted.ravel(),minlength=len(SHIFTS))
        modes[mode] = {"sse":tested, "selected_histogram":histogram.tolist()}
    return {"zero_sse":zero, **modes}


def summarize(rows):
    models = {}
    for arm in MODELS:
        baseline = sum(r[arm]["zero_sse"] for r in rows)
        models[arm] = {"zero_sse":baseline}
        for mode in ("global","local"):
            sse = sum(r[arm][mode]["sse"] for r in rows)
            counts = np.sum([r[arm][mode]["selected_histogram"] for r in rows],axis=0)
            dxdy = np.array(SHIFTS)
            disp = np.sqrt(np.square(dxdy).sum(axis=1))
            models[arm][mode] = {
                "sse":sse, "fraction_model_sse_removed":1-sse/baseline,
                "selected_histogram":counts.tolist(), "zero_fraction":float(counts[0]/counts.sum()),
                "on_search_boundary_fraction":float(counts[np.abs(dxdy).max(axis=1)==RADIUS].sum()/counts.sum()),
                "mean_translation_norm_pixels":float(np.average(disp,weights=counts)),
            }
    gap = models["faster_refined"]["zero_sse"]-models["dtg"]["zero_sse"]
    assert gap>0
    fractions = {}
    for mode in ("global","local"):
        after = models["faster_refined"][mode]["sse"] - models["dtg"][mode]["sse"]
        fractions[mode] = {"remaining_gap_sse":after, "fraction_of_extra_sse_removed":(gap-after)/gap}
    return dict(frames=len(rows),models=models,unshifted_extra_sse=gap,relative_to_zero=fractions)


def main():
    inputs = json.loads(INPUTS.read_bytes())
    indices = json.loads(PROBE.read_bytes())["targets"]
    views = json.loads(ALIGN.read_bytes())["test"]
    assert indices == [i for s in range(0,800,32) for i in (s+15,s+16)]+[803,804]
    x,y,ids,groups = tiles()
    assert len(groups)==80 and all(len(v)%2==0 for v in groups)
    rows = []
    for i in indices:
        name = f"{i:05d}.png"
        gt = read_png(Path(inputs["folders"]["gt"])/name,inputs["png_sha256"]["gt"][name])
        rng = np.random.default_rng(np.random.SeedSequence([20261124,i]))
        fold_a = np.zeros(len(x),dtype=bool)
        for g in groups:
            fold_a[rng.permutation(g)[:len(g)//2]] = True
        assert fold_a.sum()==(~fold_a).sum()
        side = "left" if "_left_" in views[i]["rgb"] else "right"
        assert "_"+side+"_" in views[i]["rgb"]
        row = {"index":i, "camera":side, "input_fold_a_sha256":sha(fold_a.tobytes())}
        for arm in MODELS:
            pred = read_png(Path(inputs["folders"][arm])/name,inputs["png_sha256"][arm][name])
            row[arm] = measure(gt,pred,x,y,ids,fold_a,len(groups))
        rows.append(row)
    raw = json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n"
    (HERE/"rows.json").write_text(raw,encoding="utf8")
    result = {
        "source_sha256":{p.name:sha(p.read_bytes()) for p in (PROBE,INPUTS,ALIGN,Path(__file__))},
        "views":indices,"frames":len(rows),"blocks_per_frame":len(groups),"target_pixels_per_frame":len(x),
        "target_image_coverage":len(x)/(WIDTH*HEIGHT),"block":BLOCK,"radius":RADIUS,
        "units":"sum over RGB channels and held-out target pixels, 8-bit squared code values",
        "split":"within each tile a seeded random half, scored on the complement, then swapped; both model arms share both folds",
        "sampling_offset_dy_dx":SHIFTS, "per_view_sha256":sha((HERE/"rows.json").read_bytes()),
        "summary":summarize(rows),"by_camera":{s:summarize([r for r in rows if r["camera"]==s]) for s in ("left","right")}
    }
    (HERE/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(result["summary"]["relative_to_zero"],flush=True)


if __name__=="__main__":
    main()
