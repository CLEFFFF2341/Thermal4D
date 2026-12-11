"""Collect the exact native and refined test predictions and verify the two models and delta."""
import argparse
import hashlib
import tempfile
from datetime import datetime
from pathlib import Path
import zipfile

from generalization_faster import Run, digest, read


def archive(scene, failed_cpu_diagnostics=False):
    job=Run(scene)
    train,native,refine,render=[job.verify_stage(stage) for stage in ("train","native","refine","render")]
    failed = not render["native_parity_passed"]
    if failed != failed_cpu_diagnostics:
        raise ValueError("Native baseline parity failed")
    assets={job.base:train["checkpoint_sha256"],job.delta:refine["delta_sha256"],job.final:refine["checkpoint_sha256"]}
    for path,sha in assets.items():
        if digest(path)!=sha:
            raise ValueError(f"Modified model artifact: {path}")
    children={}
    timings=[]
    for stage in ("train","native","refine","render"):
        p=job.report/"process"/stage/"exit.json"
        ex=read(p)
        expected_exit = 1 if failed and stage == "render" else 0
        if ex["actual_exit_code"]!=expected_exit or ex["pid"]!=job.verify_stage(stage)["pid"]:
            raise ValueError(f"Unfinished {stage}")
        if any(digest(src)!=h for src,h in ex["streams_sha256"].items()):
            raise ValueError(f"Modified logged stream of {stage}")
        children[stage]=digest(p)
        if stage in ("train","refine"):
            timings.append((p,ex))
    for p in sorted((job.report/"attempts").glob("*/exit.json")):
        ex=read(p)
        if ex["stage"] in ("train","refine"):
            if ex["actual_exit_code"]==0 or any(digest(p.parent/Path(src).name)!=h for src,h in ex["streams_sha256"].items()):
                raise ValueError(f"Invalid discarded attempt: {p}")
            timings.append((p,ex))
    history=[]
    for p,ex in timings:
        seconds=(datetime.fromisoformat(ex["finished_utc"])-datetime.fromisoformat(ex["started_utc"])).total_seconds()
        history.append(dict(stage=ex["stage"],pid=ex["pid"],exit_code=ex["actual_exit_code"],seconds=seconds,
                            exit_receipt=str(p),exit_sha256=digest(p)))
    job.record("timing_lineage",all_attempts_process_seconds=sum(a["seconds"] for a in history),
               discarded_attempt_seconds=sum(a["seconds"] for a in history if a["exit_code"]!=0),
               effective_training_seconds=train["seconds"]+refine["seconds"],attempts=history,
               scope="Measured time covers initial training and RGB refinement. Process totals also include startup and the refinement process's export.")
    cpu_group = "refined_cpu_diagnostic" if failed else "refined"
    groups={"base":(Path(native["pred_root"]),native["png_sha256"]),
            cpu_group:(Path(render["pred_root"]),{n:f["sha256"] for n,f in render["frames"].items()})}
    names={f"{i:05d}.png" for i in range(train["test_frames"])}
    dest=job.artifacts/("rgb_cpu_diagnostic_predictions.zip" if failed else "rgb_predictions.zip")
    pack_predictions(dest, groups, names)
    job.record("archive",models_sha256={str(p):h for p,h in assets.items()},actual_exit_sha256=children,
               archive=str(dest),archive_sha256=digest(dest),archive_bytes=dest.stat().st_size,
               prediction_count=len(names)*len(groups),per_model_test_views=len(names),
               cpu_native_calibration_passed=not failed)


def pack_predictions(dest, groups, names):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged=Path(tmp)/dest.name
        members={}
        with zipfile.ZipFile(staged,"w",allowZip64=True) as z:
            for group,(folder,hashes) in groups.items():
                if set(hashes)!=names or {p.name for p in folder.glob("*.png")}!=names:
                    raise ValueError(f"Expected the exact official {group} filenames")
                for name in sorted(names):
                    raw=(folder/name).read_bytes()
                    if hashlib.sha256(raw).hexdigest()!=hashes[name]:
                        raise ValueError(f"Changed {group}/{name}")
                    member=f"{group}/{name}"
                    z.writestr(zipfile.ZipInfo(member,date_time=(1980,1,1,0,0,0)),raw)
                    members[member]=hashes[name]
        with zipfile.ZipFile(staged) as z:
            if set(z.namelist())!=set(members) or any(hashlib.sha256(z.read(k)).hexdigest()!=v for k,v in members.items()):
                raise ValueError("Packed prediction content mismatch")
        if dest.exists():
            if digest(dest)!=digest(staged):
                raise FileExistsError(dest)
        else:
            staged.rename(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--failed-cpu-diagnostics", action="store_true")
    args=parser.parse_args()
    archive(args.scene, args.failed_cpu_diagnostics)
