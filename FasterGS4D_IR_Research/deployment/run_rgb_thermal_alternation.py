"""Execute one registered pure-RGB/thermal split, recording child exits and scientific gates."""
import argparse
import os
from pathlib import Path
import sys

from run_center_mixture_split import ROOT, launch, read, write, utc, sha, split_lock

REPORT = ROOT / "reports/rgb_thermal_alternation_20261118"
PROTOCOL = ROOT / "reports/RGB_THERMAL_ALTERNATION_PROTOCOL_zh.md"
STAGES = {
    "heads": ("fit_rgb_thermal_heads.py", "heads.json"),
    "centers": ("fit_rgb_thermal_centers.py", "training.json"),
    "render": ("render_rgb_thermal_centers.py", "render/render.json"),
    "quality": ("evaluate_rgb_thermal_alternation.py", "quality/result.json"),
    "lpips": ("evaluate_rgb_thermal_alternation.py", "lpips/result.json"),
}


def decision(split, stage, rec):
    from evaluate_rgb_thermal_alternation import gates, GUARDS
    if stage == "quality":
        registered = gates(split, rec["table"])
    else:
        values = rec["table"]
        registered = {f"VGG<={g}": values["candidate"]["vgg"] <= values[g]["vgg"] for g in GUARDS}
    if (registered != rec["stage_gates"] or rec["stage_passed"] != sum(registered.values())
            or rec["stage_all_pass"] is not all(registered.values())):
        raise ValueError("Scientific gates differ from the registered comparisons")
    return [gate for gate,passed in registered.items() if not passed]


def qualified(split):
    base = REPORT / split
    status = read(base/"status.json")
    if status["status"] != "complete" or status["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError(f"{split} did not qualify the next split")
    for stage in ("quality", "lpips"):
        outcome = base / STAGES[stage][1]
        recorded = status["stages"][stage]
        ex = base / "process" / stage / "exit.json"
        if (recorded["result_sha256"] != sha(outcome) or recorded["exit_sha256"] != sha(ex)
                or read(ex)["actual_exit_code"] != 0 or decision(split,stage,read(outcome))):
            raise ValueError(f"{split}/{stage} did not verify")


def run_stage(split, stage):
    base = REPORT / split
    attempt = base/"process"/stage
    exe, name = STAGES[stage]
    result = base/name
    entry = (ROOT/"deployment"/exe).resolve()
    command = [sys.executable, "-B", str(entry), "--split", split]
    if stage in ("quality","lpips"):
        command.extend(["--stage",stage])
    exit_file = attempt/"exit.json"
    if not exit_file.exists():
        if (attempt/"launch.json").exists() or result.exists():
            raise RuntimeError(f"Existing stage has no verified exit yet: {attempt}")
        print(f"{split}: launching {stage}",flush=True)
        launch(command,attempt,stage,split)
    ex = read(exit_file)
    if ex.get("actual_exit_code") != 0 or ex["pid"] < 1:
        raise RuntimeError(f"Stage did not exit successfully: {exit_file}")
    # Seed 0 head training began under the recorded PowerShell supervisor.
    # Check that process by its actual script, argv, streams, PID and result.
    argv = ex["command"]
    if split == "seed0" and stage == "heads" and "entrypoint_sha256" not in ex:
        if (Path(argv[0]).resolve() != Path(sys.executable).resolve() or argv[1:3] != ["-B","-u"]
                or (ROOT/argv[3]).resolve()!=entry or argv[4:]!=["--split",split]
                or any(sha(ex[s])!=ex[s+"_sha256"] for s in ("stdout","stderr"))):
            raise ValueError("Unrecognized external heat training process")
    elif (argv!=command or ex["stage"]!=stage or ex["split"]!=split or ex["entrypoint_sha256"]!=sha(entry)
          or ex["executable_sha256"]!=sha(sys.executable)
          or any(sha(path)!=digest for path,digest in ex["streams_sha256"].items())):
        raise ValueError(f"Stale process evidence for {stage}")
    rec=read(result)
    if stage!="lpips" and (rec.get("pid")!=ex["pid"] or rec["split"]!=split):
        raise ValueError(f"Output did not come from the recorded {stage} child")
    if stage in ("heads","centers","render") and rec["status"]!="complete":
        raise ValueError(f"Incomplete output at {result}")
    if stage=="heads" and (rec["source_sha256"][str(entry)]!=sha(entry) or rec["protocol_sha256"]!=sha(PROTOCOL)):
        raise ValueError("Thermal fields belong to a different implementation or protocol")
    if stage=="render" and (not rec["quality_claims_allowed"] or rec["cpu_native_failed_indices"]):
        raise ValueError("RGB baseline did not match the native renders")
    failed=decision(split,stage,rec) if stage in ("quality","lpips") else []
    return dict(result_sha256=sha(result), exit_sha256=sha(exit_file), pid=ex["pid"], failed=failed)


def run(split):
    from gaussian_rgb_base import REPORT as CALIBRATIONS, verified_calibration
    base=REPORT/split
    os.environ["PYTHONUNBUFFERED"]="1"
    if split=="seed1":
        qualified("seed0")
    if split=="official":
        qualified("seed0")
        qualified("seed1")
    with split_lock(ROOT/f".runtime/rgb_thermal_alternation_{split}.lock"):
        if not (CALIBRATIONS/f"{split}.json").exists():
            launch([sys.executable,"-B",str(ROOT/"deployment/gaussian_rgb_base.py"),"--split",split],
                   base/"process/calibration","calibration",split)
        verified_calibration(split)
        stages={}
        for stage in STAGES:
            stages[stage]=run_stage(split,stage)
            if stages[stage]["failed"]:
                break
        record=dict(status="scientific_stop" if stages[stage]["failed"] else "complete",
                    split=split, stage=stage, stages=stages, protocol_sha256=sha(PROTOCOL),
                    finished_utc=utc(), controller_pid=os.getpid())
        write(base/"status.json",record)
        print(f"{split}: {record['status']} after {stage}; failed {stages[stage]['failed']}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("seed0","seed1","official"),required=True)
    run(parser.parse_args().split)
