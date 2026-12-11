"""Replay the RGB arm without any thermal inputs to measure the effect of its common trust bound."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image
from fit_gaussian_ir_consensus import read_bound, train_pairs
from fit_rgb_thermal_centers import accumulate, accumulators, center_jacobian, read_npz, roots, solve_step
from gaussian_cpu_center_grad import center_grad
from gaussian_cpu_render import HEIGHT, WIDTH, _rgb_sh, blend, project, to_png_codes
from gaussian_rgb_base import load_rgb, rgb_paths
from run_center_mixture_split import sha, write


def compare(first, second):
    delta = first.astype(np.float64)-second
    return dict(distinct_points=int(np.any(delta!=0,axis=1).sum()),
                max_abs_component=float(np.max(np.abs(delta))), exact=np.array_equal(first,second))


def audit(split):
    root, artifacts = roots(split)
    out = root/"rgb_trust_audit"
    result = out/"result.json"
    if result.exists():
        raise FileExistsError(result)
    fit_file = root/"training.json"
    fit = json.loads(fit_file.read_bytes())
    checkpoint, _, manifest = rgb_paths(split)
    if (fit["status"]!="complete" or fit["checkpoint_sha256"]!=checkpoint["sha256"] or
            fit["manifest_sha256"]!=sha(manifest) or fit["optimization_epochs"]!=3):
        raise ValueError("Registered geometry result and starting checkpoint disagree")
    base = load_rgb(split)
    t0 = time.monotonic()
    # Pair metadata is checked by the existing splitter. The only image opened below is row["rgb"].
    pairs = train_pairs(manifest,split)
    digests, epochs = {}, []
    n = len(base["means"])
    delta = np.zeros((n,3),np.float32)
    first = read_npz(artifacts/"first_step/rgb_only.npz","delta_means",fit["first_step_sha256"]["rgb_only"],delta.shape)
    final = read_npz(artifacts/"centers/rgb_only.npz","delta_means",fit["weights_sha256"]["rgb_only"],delta.shape)
    for epoch in range(3):
        scene = base if epoch==0 else dict(base,means=np.add(base["means"],delta,dtype=np.float32))
        totals=accumulators(n,False)
        for i,(row,_,_,_) in enumerate(pairs,1):
            gt = read_bound(row["rgb"], digests)
            ids,splat,pos = project(scene,row)
            colors = _rgb_sh(scene,ids,pos)
            image,_ = blend(splat,colors,np.zeros(3,np.float32),HEIGHT,WIDTH)
            b,h,_ = center_grad(splat,colors,image,gt)
            accumulate(totals,ids,center_jacobian(scene,ids,row),b,h,(0,),False)
            if i%128==0 or i==len(pairs):
                print(f"RGB-only trust replay {epoch+1}: {i}/{len(pairs)}",flush=True)
        step, stats = solve_step(totals,None,"rgb_only",False)
        del totals
        delta = np.add(delta,step,dtype=np.float32)
        epochs.append(dict(step=stats, total_sha256=hashlib.sha256(memoryview(delta).cast("B")).hexdigest()))
        if epoch==0:
            first_delta=compare(delta,first)
            first_xyz=compare(base["means"]+delta,base["means"]+first)
            # Exact first state and identical RGB-only transition in the two subsequent steps.
            if first_delta["exact"]:
                break
    if (set(digests)!={row["rgb"] for row,_,_,_ in pairs} or
            any(fit["training_image_sha256"].get(p)!=d for p,d in digests.items())):
        raise ValueError("RGB optimization input differs from the registered arm")
    rec=dict(split=split, status="complete", pid=os.getpid(), source_sha256=sha(__file__), fit_sha256=sha(fit_file),
             checkpoint_sha256=checkpoint["sha256"],optimization_rgb_sha256=digests, thermal_images_opened=0,
             optimization_rows=len(pairs), first_delta=first_delta,first_native_xyz=first_xyz,epochs=epochs,
             final_delta_identical_by_exact_first_state_and_same_rgb_transition=first_delta["exact"])
    if len(epochs)==3:
        rec["final_delta"]=compare(delta,final)
        rec["final_native_xyz"]=compare(base["means"]+delta,base["means"]+final)
        if not rec["final_delta"]["exact"]:
            artifact=artifacts/"rgb_trust_audit/delta.npz"
            artifact.parent.mkdir(parents=True,exist_ok=True)
            if artifact.exists():
                raise FileExistsError(artifact)
            np.savez_compressed(artifact,delta_means=delta)
            rec["standalone_weights"]=dict(path=str(artifact),sha256=sha(artifact))
        if not rec["final_native_xyz"]["exact"]:
            from render_rgb_thermal_centers import rgb_frame
            from evaluate_rgb_thermal_alternation import OUTPUT
            from evaluate_temporal_anchor_filter import reference_functions, METRIC_SOURCE, ROI, psnr
            fun=reference_functions(METRIC_SOURCE.read_bytes())
            inputs=json.loads((root/"quality/inputs.json").read_bytes())
            render_dir=OUTPUT/split/"rgb_only"
            scene=dict(base,means=base["means"]+delta)
            rows={}
            for i,row in enumerate(json.loads(manifest.read_bytes())["test"]):
                name=f"{i:05d}.png"
                img,_=rgb_frame(scene,row)
                codes=to_png_codes(img)
                old=render_dir/name
                if sha(old)!=inputs["png_sha256"]["rgb_only"][name]:
                    raise ValueError("Registered RGB control changed")
                with Image.open(old) as im:
                    changed=int(np.any(np.asarray(im.convert("RGB"))!=codes,axis=2).sum())
                gt_path=Path(inputs["folders"]["gt"])/name
                ir_path=Path(inputs["folders"]["thermal"])/name
                if (sha(gt_path)!=inputs["png_sha256"]["gt"][name] or sha(ir_path)!=inputs["png_sha256"]["thermal"][name]):
                    raise ValueError("Scoring ground truth changed")
                gt, ir=fun["read_rgb"](gt_path), fun["read_rgb"](ir_path)
                rgb=codes.astype(np.float32)/255
                roi=fun["region_masks"](gt,ir)[ROI]
                rows[name]=dict(changed_pixels=changed, psnr=psnr(rgb,gt), gradient=fun["gradient_error"](rgb,gt,roi))
            rec["heldout"]=rows
    rec.update(seconds=time.monotonic()-t0, finished_utc=datetime.now(timezone.utc).isoformat())
    write(result,rec)
    print(f"{split} first-step differences {first_delta}; full extra epochs {len(epochs)-1}",flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--split",choices=("seed0","seed1","official"),required=True)
    audit(arg.parse_args().split)
