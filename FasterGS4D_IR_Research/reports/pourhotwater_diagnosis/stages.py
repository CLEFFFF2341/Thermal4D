"""Measure the test-set gap before and after RGB center refinement from native PNGs."""
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "reports/generalization_20261124"
sys.path.insert(0, str(STUDY / "verification"))
sys.path.insert(0, str(ROOT / "deployment"))
from cameras import side
from compare_results import paired_block_bootstrap
from verify import METRIC_SOURCE, ROI, image, mean, read, reference_functions, residual_scores, sha

cv2.setNumThreads(1)
ARMS = ("dtg", "faster_base", "faster_refined")


def summary(rows):
    counts = [r["gradient_samples"] for r in rows]
    arms = {}
    for arm in ARMS:
        arms[arm] = {
            "psnr": mean([r[arm]["psnr"] for r in rows]),
            "gradient_mae": sum(r[arm]["error_sum"] for r in rows) / sum(counts),
        }
    contrasts = {}
    for ref, candidate in (("dtg", "faster_base"), ("faster_base", "faster_refined"), ("dtg", "faster_refined")):
        contrast = {}
        for field, denominator in (("psnr", [1]*len(rows)), ("error_sum", counts)):
            a, b = ([r[g][field] for r in rows] for g in (ref, candidate))
            bs = paired_block_bootstrap(a, b, denominator, block_size=32, repetitions=2000, seed=20261114)
            absolute = np.array(b) - a
            signed = absolute if field == "psnr" else -absolute
            name = "psnr" if field == "psnr" else "gradient_mae"
            contrast[name] = {
                "candidate_minus_reference": bs["difference_run_minus_reference"],
                "paired_block_ci95": bs["ci95_difference_run_minus_reference"],
                "better_frames": int((signed > 0).sum()), "worse_frames": int((signed < 0).sum()),
                "tied_frames": int((signed == 0).sum()),
            }
        contrasts[f"{candidate}_vs_{ref}"] = contrast
    return {"frames":len(rows), "gradient_samples":sum(counts), "scores":arms, "contrasts":contrasts}


def measure(scene):
    report = STUDY / scene
    paths = {"inputs": report/"native_evaluation/quality/inputs.json",
             "official": report/"native_evaluation/quality/result.json",
             "manifest": report/"data/alignment.json", "native_base": report/"faster/native.json",
             "native_refined": report/"faster/refined_native.json", "fit": report/"faster/refine.json"}
    rec = {k:read(p) for k,p in paths.items()}
    origin = {k:sha(p) for k,p in paths.items()}
    assert rec["official"]["inputs_sha256"] == origin["inputs"]
    assert rec["native_base"]["checkpoint_sha256"] == rec["fit"]["source_checkpoint_sha256"]
    assert rec["native_refined"]["checkpoint_sha256"] == rec["fit"]["checkpoint_sha256"]
    assert rec["native_base"]["manifest_sha256"] == rec["native_refined"]["manifest_sha256"] == origin["manifest"]
    folders = {k:Path(v) for k,v in rec["inputs"]["folders"].items()}
    folders["faster_base"] = Path(rec["native_base"]["pred_root"])
    hashes = dict(rec["inputs"]["png_sha256"], faster_base=rec["native_base"]["png_sha256"])
    assert hashes["faster_refined"] == rec["native_refined"]["png_sha256"]
    n = rec["official"]["frames"]
    names = [f"{i:05d}.png" for i in range(n)]
    assert all(sorted(hashes[g]) == names for g in ("gt", "thermal", *ARMS))
    funcs = reference_functions(METRIC_SOURCE.read_bytes())
    rows = []
    for i, (name, view) in enumerate(zip(names, rec["manifest"]["test"], strict=True)):
        gt, thermal = [image(folders[g]/name, hashes[g][name]) for g in ("gt","thermal")]
        mask = funcs["region_masks"](gt, thermal)[ROI]
        mx, my = mask[:,1:] & mask[:,:-1], mask[1:] & mask[:-1]
        row = dict(index=i, view=view["rgb"], camera=side(view["rgb"]), gradient_samples=3*int(mx.sum()+my.sum()))
        for arm in ARMS:
            psnr, error = residual_scores(image(folders[arm]/name, hashes[arm][name]), gt, mx, my)
            row[arm] = dict(psnr=psnr, error_sum=error)
        rows.append(row)
    pooled = summary(rows)
    for group in ("dtg","faster_refined"):
        official = rec["official"]["table"][group]
        assert pooled["scores"][group]["psnr"] == official["full"]["PSNR"]
        np.testing.assert_allclose(pooled["scores"][group]["gradient_mae"], official["regions"][ROI]["gradient_MAE"],
                                   atol=0, rtol=1e-13)
    cameras = {k:summary([r for r in rows if r["camera"] == k]) for k in ("left","right")}
    return {"scene":scene, "sources_sha256":origin, "metric_source_sha256":sha(METRIC_SOURCE),
            "all":pooled, "by_camera":cameras}, rows


if __name__ == "__main__":
    for scene_name in ("PourHotWater","Heatingtable"):
        result, views = measure(scene_name)
        per_view = HERE / f"stages_{scene_name}_per_view.json"
        per_view.write_text(json.dumps(views, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf8")
        result["per_view_sha256"] = sha(per_view)
        (HERE/f"stages_{scene_name}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(scene_name, result["all"]["scores"], flush=True)
