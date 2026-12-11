"""Decompose the measured RGB squared-error gap and test same-camera temporal interpolation."""
from collections import defaultdict
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE = "PourHotWater"
STUDY = "generalization_20261124"
ARMS = ("dtg", "faster_refined")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def image(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"Image provenance mismatch at {path}")
    with Image.open(BytesIO(raw)) as im:
        if im.size != (320, 240) or im.mode != "RGB":
            raise ValueError(path)
        return np.asarray(im, dtype=np.float32)


def side(row):
    return row["rgb"].rsplit("_rgb_", 1)[0].rsplit("_", 1)[1]


def psnr(mse_codes):
    return float(10 * np.log10(255.0**2 / mse_codes))


def main():
    data = ROOT / "data" / STUDY / SCENE
    reports = ROOT / "reports" / STUDY / SCENE
    evaluation = reports / "native_evaluation/quality"
    man = json.loads((data / "alignment.json").read_bytes())
    bound = json.loads((evaluation / "inputs.json").read_bytes())
    quality = json.loads((evaluation / "result.json").read_bytes())
    training = json.loads((reports / "faster/refine.json").read_bytes())["training_rgb_sha256"]
    assert sha((evaluation/"inputs.json").read_bytes()) == quality["inputs_sha256"]
    assert sha((data/"alignment.json").read_bytes()) == json.loads((reports/"data/validation.json").read_bytes())["alignment_sha256"]
    folders = {k:Path(p) for k,p in bound["folders"].items()}
    n = len(man["test"])
    totals = defaultdict(lambda:np.zeros(3, dtype=np.float64))  # scalar samples, DTG SSE, Faster SSE
    frames = []
    for i, test in enumerate(man["test"]):
        name = f"{i:05d}.png"
        gt = image(folders["gt"]/name, bound["png_sha256"]["gt"][name])
        source = [j for j in (i-1,i+1) if 0 <= j < n]
        adjacent = []
        for j in source:
            row = man["train"][j]
            assert side(row) == side(test) and abs((row["timestamp"]-test["timestamp"])*n-(j-i)) < 1e-5
            p = data/"rgb"/row["rgb"]
            adjacent.append(image(p, training[str(p)]))
        bracket = sum(adjacent)/len(adjacent)
        pred = [image(folders[arm]/name,bound["png_sha256"][arm][name]) for arm in ARMS]
        residual = [v-gt for v in pred]
        sse = np.stack([np.square(e).sum(axis=2,dtype=np.float64) for e in residual])
        totals["all"] += (gt.size, *sse.sum(axis=(1,2)))
        for e,arm_index in zip(residual, (1,2), strict=True):
            blocks = e.reshape(30,8,40,8,3).mean(axis=(1,3),dtype=np.float64)
            totals["block_mean"][arm_index] += 64*np.sum(blocks*blocks)
        totals["block_mean"][0] += gt.size
        # Adjacent-camera classification uses only the two training images.
        # At sequence boundaries only a single neighbor exists; omit them from these bins.
        if len(adjacent) == 2:
            change = np.abs(adjacent[0]-adjacent[1]).mean(axis=2)
            for label, mask in (("adjacent_le4",change<=4),
                                ("adjacent_4to16",(change>4)&(change<=16)),
                                ("adjacent_gt16",change>16)):
                totals[label] += (3*mask.sum(), *sse[:,mask].sum(axis=1))
        frames.append(dict(view=name,camera=side(test),training_neighbors=source,
                           psnr_midpoint=psnr(np.square(bracket-gt).mean(dtype=np.float64)),
                           **{arm:psnr(energy.sum()/gt.size) for arm,energy in zip(ARMS,sse,strict=True)}))
    totals["within_block"] = totals["all"]-totals["block_mean"]
    totals["within_block"][0] = totals["all"][0]
    pooled_sse = totals["all"][2]-totals["all"][1]
    two_neighbor_samples = sum(totals[k][0] for k in ("adjacent_le4","adjacent_4to16","adjacent_gt16"))
    two_neighbor_gap = sum(totals[k][2]-totals[k][1] for k in ("adjacent_le4","adjacent_4to16","adjacent_gt16"))
    cells={}
    for label,(count,dtg,faster) in totals.items():
        neighbor = label.startswith("adjacent_")
        cells[label]=dict(scalar_samples=int(count), fraction_pixels=count/(two_neighbor_samples if neighbor else totals["all"][0]),
                          dtg_mse=dtg/(count*255.**2),faster_mse=faster/(count*255.**2),
                          fraction_of_extra_sse=(faster-dtg)/(two_neighbor_gap if neighbor else pooled_sse))
    area="dark_thermal_structure"
    roi = [quality["table"][a]["regions"][area]["squared_error_sum"] for a in ARMS]
    total_gap = pooled_sse/(255.**2)
    groups={}
    for camera in ("all","left","right"):
        rows=[v for v in frames if camera=="all" or v["camera"]==camera]
        groups[camera]=dict(n=len(rows),**{k:float(np.mean([v[k] for v in rows])) for k in ("psnr_midpoint",*ARMS)},
                            midpoint_beats_faster=sum(v["psnr_midpoint"]>v["faster_refined"] for v in rows))
    for a in ARMS:
        assert abs(groups["all"][a]-quality["table"][a]["full"]["PSNR"])<1e-5
    assert abs(cells["block_mean"]["fraction_of_extra_sse"]+cells["within_block"]["fraction_of_extra_sse"]-1)<1e-10
    out = dict(scene=SCENE,frames=n,paired_bracket_frames=n-2,source_quality_sha256=sha((evaluation/"result.json").read_bytes()),
               metric_units="RGB in [0,1], pooled MSE and differences of total squared error; PSNR is the arithmetic mean of per-frame dB.",
               roi_fraction_of_extra_sse=(roi[1]-roi[0])/total_gap,roi_pixel_coverage=quality["table"][ARMS[0]]["regions"][area]["coverage"],
               image_error=cells,training_neighbor_psnr=groups,per_view=frames)
    (HERE/"image_errors.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in out.items() if k!="per_view"},indent=2))


if __name__=="__main__":
    main()
