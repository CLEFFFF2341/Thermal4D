"""Run the registered SHG queue after the November 16 host interruption."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / "FasterGS4D_IR/.conda/nerficg/python.exe"
OUT = ROOT / "reports/shg_training_pipeline_seed0_attempt3"
PRIOR = ROOT / "reports/shg_training_pipeline_seed0_attempt2/host_interruption.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    if Path(sys.executable).resolve() != PYTHON or Path.cwd() != ROOT:
        raise ValueError("Use the registered interpreter and repository directory")
    if digest(PRIOR) != "b33ef83d0754053e82922f8dacf4d1036c00ec43853a324b3bc5536e74d971cc":
        raise ValueError("Prior interruption evidence differs")
    stdout = OUT.with_suffix(".stdout.log")
    stderr = OUT.with_suffix(".stderr.log")
    receipt = OUT.with_name(OUT.name + "_process.json")
    launch = OUT.with_name(OUT.name + "_launch.json")
    if any(path.exists() for path in (OUT, stdout, stderr, launch, receipt)):
        raise FileExistsError("Attempt 3 already has output")
    command = [str(PYTHON), "-B", "-u", str(ROOT / "deployment/pipeline_shg.py"),
               "--seed", "0", "--out", str(OUT)]
    record = dict(schema="actual_process.v1", command=command, cwd=str(ROOT),
                  parent_pid=os.getpid(), started_utc=utc(),
                  git_at_launch=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  prior_interruption_sha256=digest(PRIOR))
    with stdout.open("xb") as so, stderr.open("xb") as se:
        process = subprocess.Popen(command, cwd=ROOT, stdout=so, stderr=se)
        record["pid"] = process.pid
        with launch.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
        print(f"queue pid={process.pid} supervisor={os.getpid()}", flush=True)
        code = process.wait()
    record.update(actual_exit_code=code, finished_utc=utc(), child_still_running=False,
                  stdout_path=str(stdout), stdout_sha256=digest(stdout),
                  stderr_path=str(stderr), stderr_sha256=digest(stderr))
    result = OUT / ("queue_receipt.json" if code == 0 else "status.json")
    if result.is_file():
        record.update(result_path=str(result), result_sha256=digest(result))
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
