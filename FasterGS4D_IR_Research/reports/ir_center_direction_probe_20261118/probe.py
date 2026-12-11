"""Do nearby optimization observations drive the same stored Gaussian centers as independent masked RGB?"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
if os.name == "nt":
    dlls = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import fit_gaussian_center_update as fit
from evaluate_temporal_anchor_filter import METRIC_SOURCE, reference_functions
from ir_temporal_anchors import frame_key

EXPECTED = {"left": (48,140,232,322,414,506,596,688), "right": (49,141,231,323,415,507,597,689)}
NAMES = ("rgb","correct","wrong")
METRICS = ("rgb","correct","wrong","correct_minus_wrong","partial_correct","partial_wrong","partial_correct_minus_wrong")
LAST = ROOT/"reports/ir_visibility_teacher_20261118/PLAN_zh.md"


def schedule(manifest):
    pairs = fit.train_pairs(manifest,"seed0")
    if len(pairs) != 644:
        raise ValueError("Expected 644 optimization views")
    registered = json.loads((ROOT/"data/validation_wrongtime/alignment.json").read_bytes())["train"]
    lookup = {(cam,frame):(row,wrong) for row,cam,frame,wrong in pairs}
    for (row,_,_,wrong), alt in zip(pairs,registered,strict=True):
        if Path(alt["rgb"]) != Path(row["rgb"]) or Path(alt["thermal"]) != Path(wrong):
            raise ValueError("Wrong-time assignment differs from the registered optimization permutation")
    jobs = []
    for cam, expected in EXPECTED.items():
        times = sorted(i for c,i in lookup if c == cam)
        middle = times[1:-1]
        sampled = [int(block[len(block)//2]) for block in np.array_split(middle,8)]
        if len(middle) != 320 or tuple(sampled) != expected:
            raise ValueError("Temporal blocks differ from the frozen 16 optimization targets")
        for t in sampled:
            at = times.index(t)
            neighbors = [times[at-1],times[at+1]]
            shifts = [(i+368)%736 for i in neighbors]
            if t in neighbors+shifts or len(set(neighbors+shifts)) != 4:
                raise ValueError("Current held-out center or duplicate used as its teacher")
            for i,s in zip(neighbors,shifts,strict=True):
                if Path(lookup[cam,i][1]) != Path(lookup[cam,s][0]["thermal"]):
                    raise ValueError("Wrong-time teacher must be a same-camera optimization frame")
            jobs.append(dict(camera=cam, center=t, neighbors=neighbors, shifted=shifts,
                             cross_row_target_ids=sorted(set(neighbors+shifts).intersection(expected))))
    return jobs,lookup


def view(model, row, wrong, digests, mask_fn):
    ids, splats, position = fit.project(model,row)
    rgb = fit._rgb_sh(model,ids,position)
    gt = fit.read_bound(row["rgb"],digests)
    ir = fit.read_bound(row["thermal"],digests)
    if wrong is None:
        cmask = mask_fn(gt,ir)["dark_thermal_structure"]
        colors = rgb
    else:
        heat = np.maximum(0,.5+fit.C0*model["thermal_dc"][ids,0])
        colors = np.column_stack((rgb,heat,heat))
    k = colors.shape[1]
    image, _ = fit.blend(splats,colors,np.zeros(k,np.float32),fit.HEIGHT,fit.WIDTH)
    if wrong is None:
        target = np.where(cmask[:,:,None],gt,image)
    else:
        target = np.dstack((gt,ir,fit.read_bound(wrong,digests)))
    b,h,replay = fit.center_grad(splats,colors,image,target)
    world = np.einsum("nij,nmi->nmj",fit.center_jacobian(model,ids,row),b)
    trace = h[:,:,0]+h[:,:,2]
    if not np.isfinite(world).all() or not np.isfinite(trace).all() or np.min(trace,initial=0)<0:
        raise ArithmeticError("Invalid center response")
    active = np.all(trace>0,axis=1)
    facts = dict(projected=len(ids), rgb_geometry_points=int((trace[:,0]>0).sum()), replay=replay)
    if wrong is None:
        active &= np.any(world[:,0]!=0,axis=1)
        facts.update(mask_pixels=int(cmask.sum()),mask_fraction=float(cmask.mean()),
                     mask_rgb_nonzero_points=int(active.sum()),
                     total_mask_rgb_energy=float(np.sum(world[:,0]**2)))
    else:
        if not np.array_equal(h[:,1],h[:,2]):
            raise ValueError("The two thermal curvature fields differ")
        facts.update(thermal_geometry_points=int((trace[:,1]>0).sum()), joint_geometry_points=int(active.sum()))
    return ids[active],world[active],facts


def directions(target, teachers):
    fields = {"center":target.ravel(),**{name:teachers[:,i].ravel() for i,name in enumerate(NAMES)}}
    norms = {k:float(np.linalg.norm(v)) for k,v in fields.items()}
    near = [k for k,norm in norms.items() if norm<=1e-12]
    def cosine(a,b):
        if a in near or b in near:
            return None
        return float(np.clip(np.dot(fields[a],fields[b])/(norms[a]*norms[b]),-1,1))
    metrics = {name:cosine("center",name) for name in NAMES}
    ratios = {}
    for name in ("center","correct","wrong"):
        key = "partial_"+name
        if "rgb" in near:
            near.append(key)
            norms[key] = ratios[name] = None
            continue
        projection = np.dot(fields[name],fields["rgb"])/norms["rgb"]**2
        fields[key] = fields[name]-projection*fields["rgb"]
        norms[key] = float(np.linalg.norm(fields[key]))
        ratios[name] = norms[key]/norms[name] if norms[name] else None
        if norms[key] <= max(1e-12,1e-10*norms[name]):
            near.append(key)
    for name in ("correct","wrong"):
        metrics["partial_"+name] = cosine("partial_center","partial_"+name)
    for prefix in ("","partial_"):
        c,w = [metrics[prefix+name] for name in ("correct","wrong")]
        metrics[prefix+"correct_minus_wrong"] = None if c is None or w is None else c-w
    return dict(metrics=metrics,norms=norms,near_zero_or_undefined=near,residual_norm_ratio=ratios)


def score(mid,left,right):
    pairs, il, ir = np.intersect1d(left[0],right[0],assume_unique=True,return_indices=True)
    common, im, ip = np.intersect1d(mid[0],pairs,assume_unique=True,return_indices=True)
    target = mid[1][im,0]
    teachers = left[1][il[ip]]+right[1][ir[ip]]
    n = len(common)
    m = mid[2]
    return dict(**directions(target,teachers), middle=m,left=left[2],right=right[2],joint_points=n,
                both_neighbors_joint_points=len(pairs), fraction_middle_active=n/len(mid[0]) if len(mid[0]) else None,
                fraction_both_neighbors=n/len(pairs) if len(pairs) else None,
                fraction_middle_energy=float(np.sum(target**2))/m["total_mask_rgb_energy"] if m["total_mask_rgb_energy"] else None)


def summary(rows):
    result = dict(frames=len(rows), joint_points_sum=sum(r["joint_points"] for r in rows),
                  middle_active_sum=sum(r["middle"]["mask_rgb_nonzero_points"] for r in rows),
                  near_zero_frames=sum(bool(r["near_zero_or_undefined"]) for r in rows),metrics={})
    for k in METRICS:
        v = np.array([r["metrics"][k] for r in rows if r["metrics"][k] is not None],np.float64)
        result["metrics"][k] = dict(defined=len(v),mean=float(v.mean()) if len(v) else None,
                                    positive=int((v>0).sum()),equal=int((v==0).sum()),negative=int((v<0).sum()))
    return result


def probe():
    started = time.monotonic()
    checkpoint, _, manifest = fit.split_paths("seed0")
    jobs,lookup = schedule(manifest)
    inputs = fit.bindings_for("seed0",checkpoint,manifest)
    for p in (Path(__file__),OUT/"PLAN_zh.md",LAST,METRIC_SOURCE,ROOT/"deployment/evaluate_temporal_anchor_filter.py",
              ROOT/"deployment/ir_temporal_anchors.py", ROOT/"data/validation_wrongtime/alignment.json"):
        inputs[str(p)] = fit.sha(p)
    mask_fn = reference_functions(METRIC_SOURCE.read_text())["region_masks"]
    model = fit.load_model(checkpoint["path"],checkpoint["sha256"])
    digests,frames = {},[]
    for job in jobs:
        cam,t = job["camera"],job["center"]
        left,right = [view(model,*lookup[cam,i],digests,mask_fn) for i in job["neighbors"]]
        middle = view(model,lookup[cam,t][0],None,digests,mask_fn)
        frames.append(dict(**job,**score(middle,left,right)))
        del left,right,middle
        print(f"{cam} {t} finished at {time.monotonic()-started:.1f}s",flush=True)
    groups = {c:summary([r for r in frames if r["camera"]==c]) for c in EXPECTED}
    gate = all(v["metrics"][k]["defined"]==8 and v["metrics"][k]["mean"]>0
               for v in groups.values() for k in ("partial_correct","partial_correct_minus_wrong"))
    if any(fit.sha(k)!=v for k,v in inputs.items()):
        raise ValueError("Diagnostic inputs changed")
    return dict(status="complete",pid=os.getpid(),elapsed_seconds=time.monotonic()-started,
                finished_utc=datetime.now(timezone.utc).isoformat(),checkpoint=checkpoint,
                sources_sha256=inputs,training_images_sha256=digests,n_gaussians=len(model["means"]),
                diagnostic_gate_passed=gate,summary=dict(**groups,all=summary(frames)),frames=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true",help="Validate partition metadata and synthetic direction calculations only")
    options = parser.parse_args()
    if options.check_only:
        jobs,_ = schedule(ROOT/"data/validation/alignment.json")
        assert len(jobs)==16
        teachers = np.array([[[1.,0,0],[1,1,0],[1,-1,0]]])
        s = directions(np.array([[1.,1,0]]),teachers)
        np.testing.assert_allclose(s["metrics"]["partial_correct_minus_wrong"],2.)
        assert directions(np.zeros((1,3)),teachers)["metrics"]["partial_correct"] is None
        assert directions(np.ones((1,3)),np.zeros_like(teachers))["metrics"]["partial_wrong"] is None
        print(json.dumps(jobs))
    else:
        path = OUT/"result.json"
        if path.exists():
            raise FileExistsError(path)
        result = probe()
        with path.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
