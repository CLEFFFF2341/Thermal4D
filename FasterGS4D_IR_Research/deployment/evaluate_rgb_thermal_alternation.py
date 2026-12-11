"""Evaluate RGB-initialized thermal alternation with the frozen DTG-aligned RGB metrics and LPIPS."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import evaluate_temporal_anchor_filter as score
import evaluate_thermal_radiance_lpips as perception
from build_gaussian_cpu_blend import sha
from fit_gaussian_ir_consensus import train_pairs
import numpy as np

ROOT=score.ROOT
METHOD="rgb_thermal_alternation"
ARMS=("candidate","rgb_only","wrongtime")
NEW=(*ARMS,"rgb_base")
GUARDS=("identity","val_rgb","rgb_base","rgb_only","wrongtime")
REPORTS=ROOT/"reports/rgb_thermal_alternation_20261118"
OUTPUT=ROOT/"output/rgb_thermal_alternation_20261118"
PROTOCOL=ROOT/"reports/RGB_THERMAL_ALTERNATION_PROTOCOL_zh.md"


def number_of_views(split):
    return (736,736) if split=="official" else (644,92)


def groups(split):
    return ("identity","val_rgb","dtg" if split=="official" else "val_uniform",*NEW)


def gates(split, table):
    labels=groups(split)
    if set(table)!=set(labels):
        raise ValueError("Expected the same seven models for every view")
    e={g:table[g]["regions"][score.ROI]["gradient_MAE"] for g in labels}
    p={g:table[g]["full"]["PSNR"] for g in labels}
    if not all(math.isfinite(x) for x in (*e.values(),*p.values())):
        raise ValueError("Undefined endpoint or PSNR")
    return {**{f"E<{g}":e["candidate"]<e[g] for g in labels if g!="candidate"},
            **{f"PSNR-{g}>=-0.1":p["candidate"]-p[g]>=-.1 for g in GUARDS}}


def bound_new(split, root, hashes):
    from gaussian_rgb_base import rgb_paths, verified_calibration
    n_train,n=number_of_views(split)
    directory=REPORTS/split
    train_path,render_path=directory/"training.json",directory/"render/render.json"
    fit=score.read_record(train_path,hashes)
    render=score.read_record(render_path,hashes)
    checkpoint,native,manifest=rgb_paths(split)
    manifest=Path(manifest).resolve()
    ckpt=Path(checkpoint["path"]).resolve()
    data=score.read_record(manifest,hashes)
    cal_dir=ROOT/"reports/gaussian_rgb_base_20261118"
    calibration=verified_calibration(split)
    for cal_file in (cal_dir/f"{split}.json",cal_dir/f"{split}_process.json"):
        hashes[str(cal_file)]=sha(cal_file)
    if (fit["schema"]!=METHOD+".training.v1" or render["schema"]!=METHOD+".render.v1" or
            any(d["split"]!=split for d in (fit,render,calibration)) or fit["status"]!="complete" or
            render["status"]!="complete" or render["quality_claims_allowed"] is not True or render["cpu_native_failed_indices"] or
            calibration["pass"] is not True or not calibration["frames"] or not all(f["passed"] for f in calibration["frames"]) or
            render["weights_sha256"]!=fit["weights_sha256"] or set(fit["weights_sha256"])!=set(ARMS) or
            Path(fit["checkpoint_path"]).resolve()!=ckpt or Path(render["checkpoint"]["path"]).resolve()!=ckpt or
            sha(ckpt)!=checkpoint["sha256"] or fit["checkpoint_sha256"]!=checkpoint["sha256"] or
            render["checkpoint"]["sha256"]!=checkpoint["sha256"] or calibration["checkpoint_sha256"]!=checkpoint["sha256"] or
            any(d["manifest_sha256"]!=hashes[str(manifest)] for d in (fit,render,calibration)) or
            Path(fit["manifest_path"]).resolve()!=manifest or Path(render["manifest"]).resolve()!=manifest or
            Path(render["fit_receipt"]).resolve()!=train_path.resolve() or render["fit_receipt_sha256"]!=hashes[str(train_path)] or
            Path(render["pred_root"]).resolve()!=root or Path(render["native_render_root"]).resolve()!=Path(native).resolve() or
            (len(data["train"]),len(data["test"]))!=(n_train,n) or fit["optimization_views"]!=n_train or
            (data["width"],data["height"])!=(320,240)):
        raise ValueError("Training, pure-RGB checkpoint, CPU calibration, render or split binding failed")
    head_path=Path(fit["heads_receipt"]).resolve()
    heads=score.read_record(head_path,hashes)
    if (hashes[str(head_path)]!=fit["heads_receipt_sha256"] or heads.get("status","complete")!="complete" or
            any(heads[k]!=fit[k] for k in ("split","checkpoint_sha256","manifest_sha256")) or
            heads["optimization_views"]!=n_train or heads["weights_sha256"]!=fit["thermal_sidecars_sha256"] or
            set(heads["weights_sha256"])!={"candidate","wrongtime"}):
        raise ValueError("Fitted thermal heads disagree with the Gaussian center update")
    for arm,digest in heads["weights_sha256"].items():
        if sha(Path(heads["weights_dir"])/f"{arm}.npz")!=digest:
            raise ValueError(f"Fitted thermal head changed: {arm}")
    for arm,digest in fit["weights_sha256"].items():
        p=Path(fit["weights_dir"])/f"{arm}.npz"
        if sha(p)!=digest:
            raise ValueError(f"Final trained displacement changed: {arm}")
    pairs=train_pairs(manifest,split)
    allowed={row[band] for row,_,_,_ in pairs for band in ("rgb","thermal")}
    if set(fit["training_image_sha256"])!=allowed or any(wrong not in allowed for _,_,_,wrong in pairs):
        raise ValueError("Training image identities must be exactly the optimization partition")
    for i,((row,c,t,wrong),used) in enumerate(zip(pairs,fit["inputs"],strict=True)):
        if ((used["row"],used["camera"],used["original_frame"],used["wrong_frame"])!=(i,c,t,(t+368)%736) or
                (used["rgb"],used["thermal"],used["wrong_thermal"])!=(row["rgb"],row["thermal"],wrong)):
            raise ValueError(f"Incorrect training or control pairing at optimization row {i}")
    train_ir={Path(row["thermal"]).resolve():fit["training_image_sha256"][row["thermal"]] for row,_,_,_ in pairs}
    if {Path(p).resolve():d for p,d in heads["inputs_sha256"].items()}!=train_ir:
        raise ValueError("Thermal pretraining and geometry fitting received different optimization thermal files")
    if any(sha(Path(p))!=digest for p,digest in fit["training_image_sha256"].items()):
        raise ValueError("Optimization sensor bytes differ from the actual fit receipt")
    frames=render["frames"]
    if len(frames)!=n:
        raise ValueError("Incomplete held-out render set")
    expected={g:{} for g in (*NEW,"val_rgb")}
    for i,(view,f) in enumerate(zip(data["test"],frames,strict=True)):
        name=f"{i:05d}.png"
        if ((f["index"],f["filename"],f["manifest_rgb_identity"],f["timestamp"])!=(i,name,view["rgb"],view["timestamp"]) or
                f["native_audit"]["passed"] is not True or not 0<=f["native_audit"]["mean_code_difference"]<=.25 or
                not 0<=f["native_audit"]["fraction_over_two"]<=.001 or set(f["png_sha256"])!=set(NEW)):
            raise ValueError(f"Prediction identity, pure-RGB calibration or outputs differ at {name}")
        for g in NEW:
            expected[g][name]=f["png_sha256"][g]
        expected["val_rgb"][name]=f["native_audit"]["native_sha256"]
    for frame in calibration["frames"]:
        if expected["val_rgb"][f"{frame['index']:05d}.png"]!=frame["native_sha256"]:
            raise ValueError("Split-level calibration and per-view native RGB baselines differ")
    return {g:root/g for g in NEW},expected,manifest,data["test"]


def evaluate_views(renders, truth, expected, manifest, views, functions):
    names=[f"{i:05d}.png" for i in range(len(views))]
    folders={**truth,**renders}
    if any(sorted(p.name for p in path.glob("*.png"))!=names for path in folders.values()):
        raise ValueError("A model or truth folder has a different ordered PNG set")
    hashes={k:{} for k in folders}; target_hash={k:hashlib.sha256() for k in truth}
    originals={}; all_rows={}
    full_mask=np.ones((240,320),bool)
    for name,view in zip(names,views,strict=True):
        targets={}
        for k,band in (("gt","rgb"),("thermal","thermal")):
            gt=score.verified_image(folders[k],name,hashes[k],functions["read_rgb"])
            p=(manifest.parent/band/view[band]).resolve()
            raw=p.read_bytes()
            originals[str(p)]=score.digest(raw)
            if originals[str(p)]!=hashes[k][name] and not np.array_equal(gt,functions["read_rgb"](io.BytesIO(raw))):
                raise ValueError(f"Scoring reference is not the named held-out {band} view: {name}")
            targets[k]=gt
            target_hash[k].update(name.encode()); target_hash[k].update(gt.tobytes())
        gt=targets["gt"]
        masks=functions["region_masks"](gt,targets["thermal"])
        mean=score.window_mean(gt); var=score.window_mean(gt*gt)-mean*mean
        row={}
        for label,path in renders.items():
            pred=score.verified_image(path,name,hashes[label],functions["read_rgb"])
            if label in expected and expected[label][name]!=hashes[label][name]:
                raise ValueError(f"Scored PNG differs from its bound prediction: {label}/{name}")
            row[label]=dict(full=dict(PSNR=score.psnr(pred,gt),SSIM=score.ssim(pred,gt,mean,var)),
                            full_gradient=functions["gradient_error"](pred,gt,full_mask),
                            regions={m:functions["region_error"](pred,gt,v) for m,v in masks.items()})
        all_rows[name]=row
    n=len(views)
    table={g:score.summary_arm([r[g] for r in all_rows.values()],n*320*240,n*3*(319*240+239*320)) for g in renders}
    return table,all_rows,hashes,originals,tuple(target_hash[g].hexdigest() for g in ("gt","thermal"))


def quality(split, root, out):
    if out.exists():
        raise FileExistsError(out)
    start=time.monotonic()
    sources={str(p):sha(p) for p in (Path(__file__).resolve(),Path(score.__file__).resolve(),score.METRIC_SOURCE,PROTOCOL)}
    refs,old=score.references(split,sources)
    new,expected,manifest,views=bound_new(split,root,sources)
    functions=score.reference_functions(score.METRIC_SOURCE.read_bytes())
    truth={k:old["identity"][k] for k in ("gt","thermal")}
    renders={**{g:v["renders"] for g,v in old.items()},**new}
    table,rows,png,originals,decoded=evaluate_views(renders,truth,expected,manifest,views,functions)
    parity={g:score.check_reference(table[g],ref,decoded) for g,ref in refs.items()}
    conditions=gates(split,table)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix="alternation-score-") as tmp:
        stage=Path(tmp)/"quality"; stage.mkdir()
        score.write(stage/"inputs.json",dict(method=METHOD,split=split,folders={k:str(v) for k,v in {**truth,**renders}.items()},
                    png_sha256=png,manifest_ground_truth_sha256=originals,sources_sha256=sources,
                    gt_sha256=decoded[0],thermal_sha256=decoded[1]))
        score.write(stage/"per_view.json",functions["json_safe"](rows))
        score.write(stage/"result.json",functions["json_safe"](dict(method=METHOD,split=split,pid=os.getpid(),
                    seconds=time.monotonic()-start,numpy=np.__version__,opencv=score.cv2.__version__,
                    table=table,reference_parity_differences=parity,stage_gates=conditions,stage_all_pass=all(conditions.values()),
                    stage_passed=sum(conditions.values()),inputs_sha256=sha(stage/"inputs.json"),per_view_sha256=sha(stage/"per_view.json"))))
        stage.rename(out)
    print(f"{split} quality {sum(conditions.values())}/{len(conditions)}",flush=True)


def lpips(split, src, out, max_chunks=None):
    inputs=json.loads(src.read_bytes()); stage=json.loads(src.with_name("result.json").read_bytes())
    rows=src.with_name("per_view.json")
    if (inputs["method"]!=METHOD or stage["method"]!=METHOD or inputs["split"]!=split or stage["split"]!=split or
            stage["inputs_sha256"]!=sha(src) or stage["per_view_sha256"]!=sha(rows) or
            stage["stage_gates"]!=gates(split,stage["table"]) or not all(stage["stage_gates"].values())):
        raise ValueError("LPIPS requires a verified complete pass of all ROI and PSNR conditions")
    n=number_of_views(split)[1]
    actual=json.loads(rows.read_bytes())
    if list(actual)!=[f"{i:05d}.png" for i in range(n)] or any(set(r)!=set(groups(split)) for r in actual.values()):
        raise ValueError("LPIPS requires all registered paired quality rows")
    for g in groups(split):
        sample=[r[g]["regions"][score.ROI] for r in actual.values()]
        total=sum(r["gradient_samples"] for r in sample)
        light=stage["table"][g]
        if (total<=0 or sum(r["gradient_abs_error_sum"] for r in sample)/total!=light["regions"][score.ROI]["gradient_MAE"] or
                any(float(np.mean([r[g]["full"][key] for r in actual.values()],dtype=np.float32))!=light["full"][key]
                    for key in ("PSNR","SSIM"))):
            raise ValueError(f"LPIPS quality table cannot be reproduced from registered rows for {g}")
    # Register this method only in the calling process. Other experiments keep their archived evaluator hashes.
    perception.METHOD_ARMS[METHOD]=NEW
    perception.METHOD_GUARDRAILS[METHOD]=GUARDS
    with perception.exclusive_run(ROOT/".runtime/thermal_radiance_lpips.lock"):
        perception.evaluate(src,out,max_chunks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("quality","lpips"),required=True)
    parser.add_argument("--split",choices=("seed0","seed1","official"),required=True)
    parser.add_argument("--pred-root",type=Path,help="Prediction root for the quality stage")
    parser.add_argument("--inputs",type=Path,help="Bound quality/inputs.json for the LPIPS stage")
    parser.add_argument("--out",type=Path,help="Stage report directory")
    parser.add_argument("--max-chunks",type=int,help="Limit new eight-frame LPIPS chunks for resumable scoring")
    args=parser.parse_args()
    if args.max_chunks is not None and (args.stage!="lpips" or args.max_chunks<1):
        parser.error("--max-chunks is a positive count for the LPIPS stage")
    out=(args.out or REPORTS/args.split/args.stage).resolve()
    if args.stage=="quality":
        quality(args.split,(args.pred_root or OUTPUT/args.split).resolve(),out)
    else:
        lpips(args.split,(args.inputs or REPORTS/args.split/"quality/inputs.json").resolve(),out,args.max_chunks)
