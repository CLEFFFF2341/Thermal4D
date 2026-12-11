"""Replay an existing native checkpoint as stock A, stock A, and deformation rematerialization B."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/"output/pourhotwater_sfm_dtg/base"
ARMS = (("A1","original"),("A2","original"),("B","remat"))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def command_for(folder, mode, start, end, checkpoints):
    package = read(ROOT/"reports/pourhotwater_rgb_repair/dtg_dataset_sparse.json")
    command = package["original_dtg_options_with_new_paths_fresh_start"].copy()
    wrapper = str(ROOT/"deployment/generalization_dtg_train.py")
    index = command.index(wrapper)
    command[index:index+1] = [str(HERE/"probe_worker.py"),mode,wrapper,str(start),str(end)]
    command[command.index("--model_path")+1] = str(folder/"model")
    for key,values in (("--save_iterations",["30000"]),("--checkpoint_iterations",list(map(str,checkpoints)))):
        at=command.index(key)+1
        after=at
        while after<len(command) and command[after].isdigit():
            after+=1
        command[at:after]=values
    command += ["--start_checkpoint",str(folder/"input"/f"chkpnt{start}.pth")]
    return command


def launch(folder, mode, start, end, checkpoints, digests):
    command = command_for(folder,mode,start,end,checkpoints)
    req = dict(start=start,end=end,mode=mode,command=command,checkpoints=checkpoints,source_sha256=digests,
               runner_sha256={f:sha(HERE/f) for f in ("remat.py","probe_worker.py","probe.py")})
    if folder.exists():
        if read(folder/"probe_request.json") == req and (folder/"probe.json").exists() and (folder/"exit.json").exists():
            assert read(folder/"exit.json")["returncode"] == 0
            return
        raise FileExistsError(f"Incomplete or conflicting previous probe: {folder}. Use a fresh --label.")
    inputs = folder/"input"
    inputs.mkdir(parents=True)
    save(folder/"probe_request.json", req)
    # Copy the input files: the native recovery wrapper writes a recovery receipt next to them.
    for name,digest in digests.items():
        shutil.copyfile(BASE/name, inputs/name)
        assert sha(inputs/name) == digest
    env = dict(os.environ,PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",DTG_DIAGNOSE_FINITE="0")
    print(f"Running {folder.name} from {start} through {end}",flush=True)
    with (folder/"stdout.log").open("xb") as out, (folder/"stderr.log").open("xb") as err:
        r = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err)
    save(folder/"exit.json",dict(returncode=r.returncode))
    r.check_returncode()
    assert (folder/"probe.json").is_file()


def leaves(obj, name=""):
    if isinstance(obj, dict):
        for k,v in obj.items():
            yield from leaves(v, f"{name}/{k}")
    elif isinstance(obj, (tuple,list)):
        for i,v in enumerate(obj):
            yield from leaves(v, f"{name}/{i}")
    else:
        yield name, obj


def compare_states(left, right, torch):
    import numpy as np
    a,b = dict(leaves(left)),dict(leaves(right))
    if set(a)!=set(b):
        return dict(exact=False,changed_keys=sorted(set(a)^set(b)))
    mismatches={}
    for name,x in a.items():
        y=b[name]
        if isinstance(x,(torch.Tensor,np.ndarray)) and isinstance(y,(torch.Tensor,np.ndarray)):
            x,y=torch.as_tensor(x),torch.as_tensor(y)
            if x.shape!=y.shape or x.dtype!=y.dtype:
                mismatches[name]=dict(left_shape=list(x.shape),right_shape=list(y.shape),
                                      left_dtype=str(x.dtype),right_dtype=str(y.dtype))
            elif not torch.equal(x,y):
                x,y=x.reshape(-1),y.reshape(-1)
                sse=max_abs=0.
                for first in range(0,x.numel(),262144):
                    delta=x[first:first+262144].double()-y[first:first+262144].double()
                    if not bool(torch.isfinite(delta).all()):
                        mismatches[name]={"nonfinite":True}
                        break
                    max_abs=max(max_abs,float(delta.abs().max()))
                    sse+=float(delta.square().sum())
                else:
                    mismatches[name]=dict(max_abs=max_abs,rms=(sse/x.numel())**.5)
        elif type(x) is not type(y) or x!=y:
            mismatches[name]=dict(left=str(x),right=str(y))
    return dict(exact=not mismatches,leaves_checked=len(a),mismatches=mismatches)


def compare(folder, start, end, checkpoints):
    if os.name == "nt":
        dll = Path(sys.prefix)/"Library/bin"
        handle = os.add_dll_directory(str(dll))
        os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
    import torch
    torch.set_num_threads(2)
    def load(p):
        return torch.load(p,map_location="cpu",weights_only=False,mmap=True)
    all_metrics={a:read(folder/a/"probe.json") for a,_ in ARMS}
    comparisons={}
    for left,right in (("A1","A2"),("A1","B"),("A2","B")):
        delta={}
        for step in checkpoints:
            l,r=folder/left,folder/right
            model_name=f"chkpnt{step}.pth"
            rng_name=f"chkpnt{step}.rng.pt"
            l_rng,r_rng=load(l/"model"/rng_name),load(r/"model"/rng_name)
            for record,base in ((l_rng,l),(r_rng,r)):
                assert record["model_sha256"] == sha(base/"model"/model_name)
                del record["model_sha256"],record["elapsed_seconds"]
            delta[str(step)]=dict(
                gradients_and_predictions=compare_states(load(l/f"gradients_{step}.pt"),load(r/f"gradients_{step}.pt"),torch),
                checkpoint_23_fields_and_iteration=compare_states(load(l/"model"/model_name),load(r/"model"/model_name),torch),
                four_rng_and_knn=compare_states(l_rng,r_rng,torch))
        records=list(zip(all_metrics[left]["steps"],all_metrics[right]["steps"],strict=True))
        assert len(records)==end-start
        comparisons[left+"_"+right]=dict(
            snapshots=delta,
            frame_mismatches=[x["step"] for x,y in records if x["frames"]!=y["frames"]],
            routing_mismatches=[x["step"] for x,y in records if x["routing_sha256"]!=y["routing_sha256"]],
            point_count_mismatches=[x["step"] for x,y in records if x["points"]!=y["points"]],
            max_abs_loss_difference={k:max(abs(x[k]-y[k]) for x,y in records) for k in ("loss","rgb_loss","thermal_loss")})
    timing={k:{kk:vv for kk,vv in r.items() if kk not in ("steps","mode","start_step","end_step")}
            for k,r in all_metrics.items()}
    all_exact=all(not r["frame_mismatches"] and not r["routing_mismatches"] and not r["point_count_mismatches"]
                  and not any(r["max_abs_loss_difference"].values())
                  and all(stat["exact"] for step_stats in r["snapshots"].values() for stat in step_stats.values())
                  for r in comparisons.values())
    save(folder/"comparison.json",dict(start=start,end=end,timing=timing,all_exact=all_exact,comparisons=comparisons))
    print("All checkpoints, gradients, per-view outputs, routing, RNG and frame choices exact:",all_exact)
    print(json.dumps(timing,indent=2))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--start-step",required=True,type=int)
    cli.add_argument("--steps",type=int,default=101,help="101 from e.g. a 2500-step checkpoint crosses the 2600 densification")
    cli.add_argument("--label",default="probe01")
    cli.add_argument("--plan",action="store_true",help="Print isolated commands; do not create files or run CUDA")
    cli.add_argument("--compare-only",action="store_true")
    a=cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.label) or not 0<a.start_step<a.start_step+a.steps<=30000:
        cli.error("Expected a simple label and a valid training interval")
    end=a.start_step+a.steps
    boundary=100*(a.start_step//100+1)
    checkpoints=sorted({a.start_step+1,end}|({boundary} if boundary<=end else set()))
    folder=HERE/"probes"/f"{a.label}_{a.start_step}_{end}"
    if a.plan:
        for arm,mode in ARMS:
            print(json.dumps(command_for(folder/arm,mode,a.start_step,end,checkpoints)))
        return
    if not a.compare_only:
        names=(f"chkpnt{a.start_step}.pth",f"chkpnt{a.start_step}.rng.pt")
        digests={n:sha(BASE/n) for n in names}
        for arm,mode in ARMS:
            launch(folder/arm,mode,a.start_step,end,checkpoints,digests)
        assert all(sha(BASE/n)==sig for n,sig in digests.items())
    compare(folder, a.start_step,end,checkpoints)


if __name__ == "__main__":
    main()
