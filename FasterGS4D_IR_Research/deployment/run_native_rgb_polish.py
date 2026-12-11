"""Execute the fixed two-start, equal-budget benchmark and keep the terminal child records."""
import argparse
import os
import sys

from run_center_mixture_split import ROOT, launch, read, sha, split_lock, utc, verify_terminal, write

BASE=ROOT/"reports/native_rgb_polish_20261118"
PROTOCOL=ROOT/"reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md"
ORDER=("seed0","seed1","official")
STAGES=("pure_rgb","matched_ir","render","quality","lpips")


def tasks(split):
    common=["--split",split]
    root=BASE/split
    for arm in STAGES[:2]:
        yield arm,"fit_native_rgb_polish.py",[*common,"--arm",arm],root/arm/"training.json"
    yield "render","render_native_rgb_polish.py",common,root/"render/render.json"
    for stage in STAGES[3:]:
        yield stage,"evaluate_native_rgb_polish.py",[*common,"--stage",stage],root/stage/"result.json"


def completed(split):
    rec=read(BASE/split/"status.json")
    if (rec["status"]!="complete" or rec["protocol_sha256"]!=sha(PROTOCOL) or rec["split"]!=split
            or set(rec["stages"])!=set(STAGES)):
        raise ValueError(f"Incomplete {split} applied benchmark")
    for stage,script,args,result in tasks(split):
        command=[sys.executable,"-B",str(ROOT/"deployment"/script),*args]
        exit_file=BASE/split/"process"/stage/"exit.json"
        if (sha(result)!=rec["stages"][stage]["result_sha256"] or sha(exit_file)!=rec["stages"][stage]["exit_sha256"]):
            raise ValueError(f"Result changed after {split}/{stage}")
        verify_terminal(exit_file,command,stage,split)


def run(split):
    for previous in ORDER[:ORDER.index(split)]:
        completed(previous)
    os.environ["PYTHONUNBUFFERED"]="1"
    root=BASE/split
    with split_lock(ROOT/f".runtime/native_rgb_polish_{split}.lock"):
        stages={}
        for stage,script,args,result in tasks(split):
            command=[sys.executable,"-B",str(ROOT/"deployment"/script),*args]
            proc=root/"process"/stage
            exit_file=proc/"exit.json"
            if not exit_file.exists():
                if result.exists() or (proc/"launch.json").exists():
                    raise RuntimeError(f"Existing {split}/{stage} lacks a terminal process receipt")
                print(f"{split}: launching {stage}",flush=True)
                launch(command,proc,stage,split)
            ex=verify_terminal(exit_file,command,stage,split)
            data=read(result)
            if data.get("split",split)!=split or data.get("status","complete")!="complete":
                raise ValueError(f"Stage {stage} did not finish this split")
            if stage in STAGES[:2] and (data["arm"]!=stage or data["optimization_epochs"]!=3 or data["thermal_images_opened"]!=0):
                raise ValueError(f"Invalid three-pass RGB-only refinement at {stage}")
            if stage in ("quality","lpips"):
                expected={"native_ir","native_rgb","pure_rgb","matched_ir","dtg" if split=="official" else "val_uniform"}
                if set(data["table"])!=expected:
                    raise ValueError(f"Incomplete {stage} table")
            stages[stage]=dict(result_sha256=sha(result),exit_sha256=sha(exit_file),pid=ex["pid"])
        write(root/"status.json",dict(status="complete",split=split,protocol_sha256=sha(PROTOCOL),
                                      stages=stages,finished_utc=utc(),controller_pid=os.getpid()))
    completed(split)
    print(f"{split}: both native models and all five quality/perceptual comparisons completed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",required=True,choices=(*ORDER,"all"))
    split=parser.parse_args().split
    for part in ORDER if split=="all" else (split,):
        run(part)
