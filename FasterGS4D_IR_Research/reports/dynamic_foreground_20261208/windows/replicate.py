"""Run the six registered replications serially and audit their full-test receipts."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read, save
from deployment.run_center_mixture_split import split_lock
from reports.dynamic_foreground_20261208.evaluation.evaluate import EDGE, PSNR, bound, require, summarize

SUITE = ROOT/"reports/dtg_cross_scene"
ART = ROOT/"artifacts/dynamic_foreground_20261208/windows"
STORE = ROOT/".runtime/dynamic_foreground_20261208/windows/replications"
RESULTS = HERE.parent/"results"
JOBS = (("HotPressMachine",0), ("Bacon",1), ("HotPressMachine",1), ("Covers",0), ("Heatingtable",0), ("HairDryerDark",0))


def grouped_frames(metric, path):
    f = bound(path.with_name(metric["per_frame"]["file"]), metric["per_frame"]["sha256"])
    return json.loads(gzip.decompress(f.read_bytes()))


def same_seed_faster(metric, metrics_path):
    scene, seed = metric["scene"], metric["seed"]
    if seed == 0:
        return metric["groups"]["all"]["candidate_minus"]["faster_ir"]
    ref_path = RESULTS/scene/"faster_ir_native"/f"seed{seed}"/"base/metrics.json"
    ref = read(ref_path)
    require(ref["references"] == metric["references"] and ref["seed"] == seed and ref["stage"] == "base",
            "same-seed Faster control geometry")
    candidate = grouped_frames(metric, metrics_path)
    for row, old in zip(candidate, grouped_frames(ref, ref_path), strict=True):
        require(all(row[k] == old[k] for k in ("index","rgb","thermal","timestamp","camera","gradient_samples","masked_pixels")),
                "pairing mismatch in same-seed control")
        row["models"] = {"candidate": row["models"]["candidate"], "same_seed_faster":old["models"]["candidate"]}
    return summarize(candidate)["candidate_minus"]["same_seed_faster"]


def git_record(path, authoritative=False):
    rel = path.relative_to(ROOT).as_posix()
    proc = subprocess.run(["git","log","-1","--format=%H","--",rel], cwd=ROOT, text=True, capture_output=True, check=True)
    rev = proc.stdout.strip()
    if not rev and not authoritative:
        return None
    require(bool(rev), f"no committed copy of {path}")
    blob = subprocess.check_output(["git","show",f"{rev}:{rel}"],cwd=ROOT)
    require(json.loads(blob) == read(path), f"changed uncommitted report {path}")
    return rev


def verify(scene, seed, committed=False, *, matched_dtg=True):
    report = HERE/scene/f"seed{seed}"
    score_path = RESULTS/scene/"time_windows"/f"seed{seed}"/"base/metrics.json"
    score = read(score_path)
    train_path, render_path = report/"train.json", report/"render_base.json"
    train = read(bound(train_path, read(render_path)["train_receipt_sha256"]))
    render = read(bound(render_path, score["source"]["render_receipt_sha256"]))
    require((train["method"],score["method"],score["scene"],score["stage"],score["seed"]) ==
            ("time_windows","time_windows",scene,"base",seed), "candidate identity")
    geom_file = SUITE/"geometry"/scene/"ready.json"
    ready = read(bound(geom_file, score["references"]["geometry_sha256"]))
    require(ready["alignment_sha256"] == render["cameras_sha256"] and ready["points_sha256"] == render["points_sha256"],
            "control geometry")
    prep = read(bound(HERE/scene/"prepare.json", train["preparation_sha256"]))
    require(prep["protocol_sha256"] == digest(HERE/"PROTOCOL_zh.md"), "protocol changed")
    root = ART/scene/f"seed{seed}"
    archive, weights = root/"test_rgb.zip", root/"experts.zip"
    bound(archive, score["source"]["archive_sha256"])
    bound(weights, score["source"]["checkpoint_sha256"])
    require(score["groups"]["all"]["frames"] == render["predictions"]["test"]["frames"] == ready["test_frames"], "test count")
    experts = train["experts"]
    require([e["expert"] for e in experts] == [0,1,2] and len(experts) == 3 and all(
        e["seed"] == seed and e["iterations"] == 10000 and e["limit"] == 500000 and e["gaussians"] <= e["limit"]
        and e["schedule_verified"] and e["thermal_weight"] == .1 for e in experts), "three native IR budgets")
    require(train["iterations"] == 30000 and train["total_gaussians"] == sum(e["gaussians"] for e in experts) <= 1500000,
            "total model budget")
    frames = grouped_frames(score, score_path)
    require([f["index"] for f in frames] == list(range(ready["test_frames"])), "incomplete official test")
    group = score["groups"]["all"]
    require(score["references"]["dtg_matched"] == matched_dtg, "wrong comparator cohort")
    if matched_dtg:
        require("dtg" in group["models"] and "dtg_refined" in group["models"], "missing paired DTG")
        differences = dict(candidate_minus_dtg_seed0=group["candidate_minus"]["dtg"],
                           candidate_minus_dtg_refined_seed0=group["candidate_minus"]["dtg_refined"])
    else:
        require(set(group["models"]) == {"candidate","faster_ir"} and set(group["candidate_minus"]) == {"faster_ir"},
                "unexpected comparator for Faster-only transfer")
        differences = {}
    ref = git_record(score_path, committed)
    if committed:
        for p,sig in ((archive,score["source"]["archive_sha256"]),(weights,score["source"]["checkpoint_sha256"])):
            rel = p.relative_to(ROOT).as_posix()
            pointer = subprocess.check_output(["git","show",f"{ref}:{rel}"],cwd=ROOT,text=True).splitlines()
            require(f"oid sha256:{sig}" in pointer and f"size {p.stat().st_size}" in pointer, "incomplete Git LFS archive")
    return dict(scene=scene, seed=seed, protocol_sha256=prep["protocol_sha256"], test_frames=len(frames),
                scores=group["models"], **differences,
                candidate_minus_faster_same_seed=same_seed_faster(score, score_path),
                total_steps=train["iterations"], total_gaussians=train["total_gaussians"],
                expert_gaussians=[e["gaussians"] for e in experts], training_seconds=train["seconds_including_preload_and_save"],
                native_test_forwards=render["native_test_forwards"], inference_seconds=render["inference_seconds_including_load_export_and_archive"],
                metrics=score_path.relative_to(ROOT).as_posix(), metrics_sha256=digest(score_path), commit=ref)


def execute_job(scene, seed, *, matched_dtg, log):
    cli = [sys.executable,"-B","-X","utf8","-X","faulthandler","-u",str(HERE/"run.py")]
    with log.open("ab") as out:
        def call(args,check=True):
            return subprocess.run(cli+args,cwd=ROOT,check=check,stdout=out,stderr=subprocess.STDOUT)
        call(["prepare",scene,str(seed)])
        for i in range(3):
            path = HERE/scene/f"seed{seed}"/f"w{i}"
            if (path/"train.json").is_file():
                continue
            for n in range(2):
                started = time.perf_counter()
                p = call(["expert",scene,str(seed),"--index",str(i)],check=False)
                if p.returncode == 0:
                    break
                last = sorted((path/"attempts").glob("[0-9]*"))[-1]
                # A loader failure creates the attempt directory before framework setup.
                # Only retry if the trainer could not have started an optimizer step.
                if p.returncode != 3221225477 or (last/"launch.json").exists() or (last/"iterations.jsonl").exists():
                    p.check_returncode()
                save(last/"exit.json",dict(exit_code=p.returncode, completed_optimizer_steps=0,
                     process_status="Windows access violation before native training launch receipt",
                     elapsed_seconds=time.perf_counter()-started))
                if n:
                    p.check_returncode()
        call(["run",scene,str(seed)] + ([] if matched_dtg else ["--faster-control-only"]))


def run_batch():
    handoff = HERE.parent/"virtual/Bacon/foreground_s0/render.json"
    rec = read(handoff)
    require((rec["scene"],rec["seed"],rec["method"],rec["status"]) == ("Bacon",0,"faster_ir_foreground","complete"),
            "predecessor render incomplete")
    bound(ROOT/rec["predictions"]["test"]["path"], rec["predictions"]["test"]["sha256"])
    with split_lock(STORE/"gpu.lock"):
        for scene, seed in JOBS:
            score = RESULTS/scene/"time_windows"/f"seed{seed}"/"base/metrics.json"
            if not score.is_file():
                log = STORE/f"{scene}_s{seed}.log"
                print(f"Training and scoring {scene} seed {seed}", flush=True)
                execute_job(scene,seed,matched_dtg=True,log=log)
            metrics = verify(scene,seed)
            print(f"Verified {scene} seed {seed}: {metrics['scores']['candidate']}",flush=True)


def finish():
    records = [verify(scene,seed,True) for scene,seed in JOBS]
    first = verify("Bacon",0,True)
    report = dict(status="complete", protocol_sha256=digest(HERE/"PROTOCOL_zh.md"), discovery=first,
                  replications=records, dtg_reference_seed=0,
                  bootstrap="2000 paired draws of contiguous 32-frame blocks within each scene; separate fixed fitted seeds")
    for label, key, direction in (("psnr",PSNR,1),("dark_edge",EDGE,-1)):
        delta = [r["candidate_minus_dtg_seed0"][key] for r in [first,*records]]
        report[label+"_wins_out_of_seven"] = sum(direction*d["difference"] > 0 for d in delta)
        report[label+"_ci_entirely_better_out_of_seven"] = sum(all(direction*x > 0 for x in d["ci95"]) for d in delta)
    save(HERE/"replication_results.json",report)


def archive(scene, seed):
    require((scene,seed) in JOBS, "job outside the replication plan")
    return archive_job(scene,seed,matched_dtg=True)


def archive_job(scene, seed, *, matched_dtg):
    metric = verify(scene,seed,matched_dtg=matched_dtg)
    report = HERE/scene/f"seed{seed}"
    results = (ROOT/metric["metrics"]).parent
    art = ART/scene/f"seed{seed}"
    files = [p.relative_to(ROOT).as_posix() for p in
             [HERE/scene/"prepare.json",report,results,art/"experts.zip",art/"test_rgb.zip"]]
    subprocess.run(["git","add","-f","--",*files],cwd=ROOT,check=True)
    delta = subprocess.run(["git","diff","--quiet","HEAD","--",*files],cwd=ROOT)
    if delta.returncode == 1:
        subprocess.run(["git","commit","--only","-m",f"Archive {scene} seed {seed} frozen three-window replication","--",*files],
                       cwd=ROOT,check=True)
    else:
        delta.check_returncode()
    print(verify(scene,seed,True,matched_dtg=matched_dtg)["commit"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","finish","verify","archive"))
    p.add_argument("scene",nargs="?")
    p.add_argument("seed",nargs="?",type=int,default=0)
    args = p.parse_args()
    if args.action == "run":
        run_batch()
    elif args.action == "finish":
        finish()
    elif args.action == "archive":
        archive(args.scene,args.seed)
    else:
        print(json.dumps(verify(args.scene,args.seed),indent=2))
