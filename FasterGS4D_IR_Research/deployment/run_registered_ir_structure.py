"""Run the registered ten-arm comparison from one qualified split to its scientific endpoint."""
import argparse
import os
from pathlib import Path
import sys

from run_center_mixture_split import ROOT, launch, read, sha, split_lock, utc, verify_terminal, write

REPORTS=ROOT/"reports/registered_ir_structure_20261118"


def run_child(split,stage,script,args,result):
    proc=REPORTS/split/"process"/stage
    cmd=[sys.executable,"-B",str(ROOT/"deployment"/script),*args]
    terminal=proc/"exit.json"
    if not terminal.exists():
        if result.exists() or (proc/"launch.json").exists():
            raise RuntimeError(f"Existing {stage} has no verified process exit yet: {proc}")
        print(f"{split}: launching {stage}",flush=True)
        launch(cmd,proc,stage,split)
    exit_info=verify_terminal(terminal,cmd,stage,split)
    data=read(result)
    if "pid" in data and data["pid"]!=exit_info["pid"]:
        raise ValueError("Result belongs to a different child")
    if "split" in data and data["split"]!=split:
        raise ValueError("Result belongs to a different data partition")
    return data,dict(pid=exit_info["pid"],exit_sha256=sha(terminal),result_sha256=sha(result))


def run(split):
    from evaluate_registered_ir_structure import require_previous_pass, gates, GUARDS, completed_split
    from registered_ir_training_operator import verification_path
    root=REPORTS/split
    common=["--split",split]
    os.environ["PYTHONUNBUFFERED"]="1"
    with split_lock(ROOT/f".runtime/registered_ir_structure_{split}.lock"):
        prior=require_previous_pass(split)
        stages={}
        if split=="official":
            _,stages["registration"]=run_child(split,"registration","registered_ir_training_operator.py",
                                               ["--fit-official"],verification_path(split))
        base=root/"base_calibration.json"
        calibration,stages["calibration"]=run_child(split,"calibration","gaussian_cpu_render.py",[*common,"--out",str(base)],base)
        if calibration["pass"] is not True:
            raise ValueError("Starting model was not calibrated")
        train,stages["fit"]=run_child(split,"fit","fit_registered_ir_structure.py",common,root/"training.json")
        render,stages["render"]=run_child(split,"render","render_registered_ir_structure.py",common,root/"render/render.json")
        if (train["status"]!="complete" or render["status"]!="complete" or render["quality_claims_allowed"] is not True
                or render["fit_receipt_sha256"]!=stages["fit"]["result_sha256"]):
            raise ValueError("Incomplete or unbound rendering")
        q,stages["quality"]=run_child(split,"quality","evaluate_registered_ir_structure.py",[*common,"--stage","quality"],
                                      root/"quality/result.json")
        conditions=gates(split,q["table"])
        if conditions!=q["stage_gates"] or q["stage_passed"]!=sum(conditions.values()):
            raise ValueError("Light score does not match the registered conditions")
        failed=[g for g,passed in conditions.items() if not passed]
        endpoint="quality"
        if not failed:
            p,stages["lpips"]=run_child(split,"lpips","evaluate_registered_ir_structure.py",[*common,"--stage","lpips"],
                                        root/"lpips/result.json")
            table=p["table"]
            conditions={f"VGG<={g}":table["candidate"]["vgg"]<=table[g]["vgg"] for g in GUARDS}
            if conditions!=p["stage_gates"] or p["stage_passed"]!=sum(conditions.values()):
                raise ValueError("Perceptual score does not match the registered conditions")
            failed=[g for g,passed in conditions.items() if not passed]
            endpoint="lpips"
            if not failed:
                completed_split(split)
        status="scientific_stop" if failed else "complete"
        write(root/"status.json",dict(split=split,status=status,controller_pid=os.getpid(),finished_utc=utc(),
                                      stages=stages,endpoint=endpoint,failed=failed,prior_splits=prior))
        print(f"{split}: {status} after {endpoint}; failed {failed}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("seed0","seed1","official"),required=True)
    run(parser.parse_args().split)
