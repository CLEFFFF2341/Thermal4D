"""Run and verify the four measured stages for one scene, called after acquiring the GPU slot."""
import argparse
import os
from pathlib import Path
import sys

from generalization_faster import Run
from run_center_mixture_split import launch, verify_terminal


def run(scene):
    job=Run(scene)
    job.configure()
    job.split()
    entry=Path(__file__).with_name("generalization_faster.py").resolve()
    os.environ["PYTHONUNBUFFERED"]="1"
    os.environ["PYTHONIOENCODING"]="utf-8"
    for stage in ("train", "native", "refine", "render"):
        args=[sys.executable, "-B", str(entry), scene, stage]
        attempt=job.report/"process"/stage
        terminal=attempt/"exit.json"
        if not terminal.exists():
            if (attempt/"launch.json").exists() or (job.report/f"{stage}.json").exists():
                raise RuntimeError(f"A previous {scene}/{stage} attempt needs inspection")
            print(f"{scene}: starting {stage}",flush=True)
            launch(args,attempt,stage,scene)
        rec=verify_terminal(terminal,args,stage,scene)
        result=job.verify_stage(stage)
        if rec["pid"]!=result["pid"]:
            raise ValueError(f"{scene}/{stage} result PID differs from the measured child process")
        if stage=="render" and not result["native_parity_passed"]:
            raise ValueError("CPU/native mismatch requires inspection")
        print(f"{scene}: {stage} complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    run(parser.parse_args().scene)
