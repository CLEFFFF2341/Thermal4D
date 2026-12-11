"""Fit four FasterGS4D center proposals without using 64 reserved optimization views."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import fit_gaussian_center_update as base

ARTIFACTS = base.ROOT/"artifacts/center_mixture"
REPORTS = base.ROOT/"reports/center_mixture_20261118"


def validate_separation(pairs, proposal_indices, calibration_indices):
    """Verify the complete partition and each subset's own RGB and thermal sources, using path metadata."""
    n = len(pairs)
    if (len(calibration_indices) != 64 or len(proposal_indices) != n-64
            or sorted(proposal_indices+calibration_indices) != list(range(n))):
        raise ValueError("Invalid optimization row partition")
    by_key = {(camera,frame):i for i,(_,camera,frame,_) in enumerate(pairs)}
    if len(by_key) != n:
        raise ValueError("Duplicate camera/timestamp")
    sources = []
    for indices in (proposal_indices,calibration_indices):
        allowed = set(indices)
        rgb, ir, wrong = set(), set(), set()
        for i in indices:
            row, camera, frame, shifted = pairs[i]
            partner = by_key[camera,(frame+368)%736]
            if partner not in allowed or Path(shifted) != Path(pairs[partner][0]["thermal"]):
                raise ValueError("Wrong-time assignment crosses a partition or changes source")
            rgb.add(Path(row["rgb"]))
            ir.add(Path(row["thermal"]))
            wrong.add(Path(shifted))
        if len(rgb) != len(indices) or len(ir) != len(indices) or wrong != ir or rgb & ir:
            raise ValueError("Optimization source identities are not one-to-one")
        sources.append(rgb | ir)
    if sources[0] & sources[1]:
        raise ValueError("Calibration pixel source also occurs in proposal fit")
    return {"proposal_unique_images":len(sources[0]), "calibration_unique_images":len(sources[1]),
            "shared_pixel_source_paths":0, "both_wrongtime_permutations_closed":True}


def select_indices(pairs):
    """Return sorted zero-based (proposal_indices, calibration_indices), for internal and official splits."""
    by_key = {(camera,frame):i for i,(_,camera,frame,_) in enumerate(pairs)}
    chosen = []
    for camera in ("left","right"):
        first_half = sorted(frame for cam,frame in by_key if cam == camera and frame < 368)
        for block in np.array_split(first_half,16):
            if not len(block):
                raise ValueError("Missing training times in a registered camera block")
            frame = int(block[len(block)//2])
            chosen.extend((by_key[camera,frame],by_key[camera,frame+368]))
    calibration = sorted(chosen)
    proposal = sorted(set(range(len(pairs))).difference(calibration))
    validate_separation(pairs,proposal,calibration)
    return proposal,calibration


def fit(split, weights_dir, report):
    start = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    if report.exists() or any((weights_dir/f"{arm}.npz").exists() for arm in base.ARMS):
        raise FileExistsError("Proposal report or output parameters already exist")
    checkpoint, _, manifest = base.split_paths(split)
    pairs = base.train_pairs(manifest,split)
    proposal, calibration = select_indices(pairs)
    partition = validate_separation(pairs,proposal,calibration)
    sources = base.bindings_for(split,checkpoint,manifest)
    sources[str(Path(__file__).resolve())] = base.sha(__file__)
    model = base.load_model(checkpoint["path"],checkpoint["sha256"])
    point_count = len(model["means"])
    totals = base.accumulators(point_count)
    images, inputs = {}, []
    for seq,index in enumerate(proposal,1):
        row,camera,frame,shifted = pairs[index]
        target = np.dstack([base.read_bound(p,images) for p in (row["rgb"],row["thermal"],shifted)])
        ids,splats,position = base.project(model,row)
        rgb = base._rgb_sh(model,ids,position)
        thermal = np.maximum(0,.5+base.C0*model["thermal_dc"][ids,0])
        colors = np.column_stack((rgb,thermal,thermal))
        rendered,_ = base.blend(splats,colors,np.zeros(9,np.float32),base.HEIGHT,base.WIDTH)
        b,h,stats = base.center_grad(splats,colors,rendered,target)
        if not np.isfinite([stats["forward_max_abs_difference"],stats["forward_rms_difference"]]).all():
            raise ArithmeticError("Nonfinite center-gradient replay")
        rgb_support, mixed_support = base.accumulate(totals,ids,base.center_jacobian(model,ids,row),b,h)
        inputs.append(dict(row=index,camera=camera,original_frame=frame,wrong_frame=(frame+368)%736,
                           rgb=row["rgb"],thermal=row["thermal"],wrong_thermal=shifted,projected=len(ids),
                           positive_curvature_rgb=rgb_support,positive_curvature_mixed=mixed_support,backend=stats))
        if seq%16 == 0 or seq == len(proposal):
            print(f"{split} {seq}/{len(proposal)} proposal views, {time.monotonic()-start:.1f}s",flush=True)
    allowed = {pairs[i][0][band] for i in proposal for band in ("rgb","thermal")}
    if set(images) != allowed:
        raise ValueError("Actual hashed fit image set differs from registered proposal sources")
    fit_seconds = time.monotonic()-start
    weights_dir.mkdir(parents=True,exist_ok=True)
    report.parent.mkdir(parents=True,exist_ok=True)
    summaries, hashes = {}, {}
    with tempfile.TemporaryDirectory(prefix="proposal-fit-",dir=weights_dir) as tmp:
        stage = Path(tmp)
        for arm in base.ARMS:
            delta, summaries[arm] = base.solve_arm(totals,arm)
            path = stage/f"{arm}.npz"
            np.savez_compressed(path,delta_means=delta)
            hashes[arm] = base.sha(path)
        if any(base.sha(p)!=d for p,d in sources.items()):
            raise ValueError("Proposal dependency changed during fit")
        for arm in base.ARMS:
            (stage/f"{arm}.npz").rename(weights_dir/f"{arm}.npz")
    result = dict(status="complete",split=split,weights_dir=str(weights_dir.resolve()),weights_sha256=hashes,
                  arms=base.ARMS,point_count=point_count,checkpoint_path=checkpoint["path"],checkpoint_sha256=checkpoint["sha256"],
                  manifest_path=str(manifest),manifest_sha256=sources[str(manifest)],source_sha256=sources,
                  optimization_views=len(proposal),optimization_epochs=1,full_optimization_views=len(pairs),
                  proposal_indices=proposal,calibration_indices=calibration,partition=partition,
                  calibration_excluded_from_new_fit=True,
                  selection="per camera: sorted original frame<368; numpy.array_split(16); block[len(block)//2] and frame+368",
                  inputs=inputs,training_image_sha256=images,step_summary=summaries,started_utc=utc,pid=os.getpid(),
                  seconds=time.monotonic()-start,seconds_through_last_view=fit_seconds,threads=1,numpy=np.__version__,
                  update_field="additive float32 delta_means [N,3]",modality_weight=base.IR_WEIGHT,step_multiplier=base.STEP,
                  trust_radius_px=base.TRUST,damping="0.05 * trace(H)/3 + 0.001",accumulator_bytes=sum(a.nbytes for a in totals),
                  max_replayed_forward_error=max(r["backend"]["forward_max_abs_difference"] for r in inputs))
    with report.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(f"Saved {len(base.ARMS)} {split} proposal heads after {result['seconds']:.1f}s",flush=True)


def self_check():
    counts = {}
    for split,manifest in (("seed0",base.ROOT/"data/validation/alignment.json"),
                           ("official",base.ROOT.parent/"FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json")):
        pairs = base.train_pairs(manifest,split)
        proposal,calibration = select_indices(pairs)
        checks = validate_separation(pairs,proposal,calibration)
        # Independent block-length reconstruction, including the extra entries
        # assigned to the first remainder blocks by numpy.array_split.
        for camera in ("left","right"):
            originals = [frame for _,cam,frame,_ in pairs if cam==camera and frame<368]
            whole,extra = divmod(len(originals),16)
            pos = 0
            centers = []
            for i in range(16):
                size = whole+int(i<extra)
                centers.append(originals[pos+size//2])
                pos += size
            observed = [pairs[i][2] for i in calibration if pairs[i][1] == camera]
            assert observed == centers + [k+368 for k in centers]
        assert len(proposal) == (672 if split=="official" else 580)
        counts[split] = dict(proposal=len(proposal),calibration=len(calibration),**checks,
                             calibration_indices_sha256_int64_le=hashlib.sha256(np.array(calibration,dtype="<i8").tobytes()).hexdigest())
    print(json.dumps(dict(passed=True,splits=counts,pixels_decoded=0),indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-check",action="store_true")
    mode.add_argument("--split",choices=("seed0","seed1","official"))
    cli.add_argument("--weights-dir",type=Path)
    cli.add_argument("--report",type=Path)
    args = cli.parse_args()
    if args.self_check:
        self_check()
    else:
        fit(args.split,args.weights_dir or ARTIFACTS/args.split/"proposals",args.report or REPORTS/args.split/"proposal_fit.json")
