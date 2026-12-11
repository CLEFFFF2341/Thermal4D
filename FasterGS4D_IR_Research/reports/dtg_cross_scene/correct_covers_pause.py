"""Preserve the measured Covers polish receipt and remove its documented user pause."""
import copy
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

HERE = Path(__file__).resolve().parent
REPORT = HERE / "Covers/dtg"
OUT = HERE.parents[1] / "output/dtg_cross_scene/queue"
RAW = REPORT / "polish_raw_with_user_pause.json"
ACTIVE = REPORT / "polish.json"
CERT = REPORT / "pause_timing.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,ensure_ascii=True,allow_nan=False,indent=2)+"\n").encode("utf8")


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(data)
        temporary=Path(stream.name)
    try:
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def ticks(stamp):
    m=re.fullmatch(r"(.*T\d{2}:\d{2}:\d{2})\.(\d{1,7})(Z|[+-]\d\d:\d\d)",stamp)
    if not m:
        raise ValueError(stamp)
    base=datetime.fromisoformat(m[1]+m[3].replace("Z","+00:00")).astimezone(timezone.utc)
    return int(base.timestamp())*10_000_000+int(m[2].ljust(7,"0"))


def freeze(source,target):
    data=source.read_bytes() if source.exists() else target.read_bytes()
    if target.exists():
        if target.read_bytes()!=data:
            raise ValueError(f"Changed pause evidence: {source}")
    else:
        atomic(target,data)
    return json.loads(data),sha(data)


def main():
    evidence=REPORT/"pause_evidence"
    pause,pause_sha=freeze(OUT/"paused_by_user.json",evidence/"paused_by_user.json")
    resume,resume_sha=freeze(OUT/"resumed_workers.json",evidence/"resumed_workers.json")
    task=pause["queue_status"]["active"]["cpu"]
    if task["task"]!=["Covers","dtg","polish"]:
        raise ValueError("Unexpected CPU task")
    worker,=[p for p in pause["suspended_processes"] if p["pid"]==task["pid"]]
    restored,=[p for p in resume["workers"] if p["pid"]==worker["pid"] and p["created"]==worker["created"]]
    if (worker["command"]!=restored["command"] or worker["paused"]!=restored["paused"] or
            not worker["command"].endswith("dtg.py Covers polish") or restored["qpc_after"]<restored["qpc_before"]):
        raise ValueError("Resumed process identity or clocks differ")
    pause_end=ticks(restored["resumed_utc"])
    pause_start=ticks(worker["paused"])
    interval=Decimal(pause_end-pause_start)/10_000_000
    if interval!=Decimal(str(restored["seconds"])):
        raise ValueError("Pause duration disagrees with UTC endpoints")
    # The coordinator was suspended immediately before the CPU worker. Its timestamp
    # and the two resume-call timestamps conservatively bound command latency.
    parent,=[p for p in pause["suspended_processes"] if p["pid"]==worker["parent"]]
    low=(ticks(restored["resume_call_started_utc"])-pause_start)/10_000_000
    high=(pause_end-ticks(parent["paused"]))/10_000_000
    if not (0 < low <= float(interval) <= high):
        raise ValueError("Invalid pause call bounds")
    delta=float(interval)
    raw=RAW.read_bytes() if RAW.exists() else ACTIVE.read_bytes()
    native=json.loads(raw)
    if native["scene"]!="Covers" or native["method"]!="DTG" or len(native["epochs"])!=3:
        raise ValueError("Unexpected polish receipt")
    active=copy.deepcopy(native)
    active["epochs"][1]["seconds"]-=delta
    active["seconds_including_export"]-=delta
    seconds=[e["seconds"] for e in active["epochs"]]
    if min(seconds)<=0 or sum(seconds)>active["seconds_including_export"]+1e-3:
        raise ValueError("Corrected pass durations disagree with corrected total")
    updated=encode(active)
    if ACTIVE.read_bytes() not in (raw,updated):
        raise ValueError("Existing polish receipt differs from both registered versions")
    if not RAW.exists():
        atomic(RAW,raw)
    if not CERT.exists():
        if ACTIVE.read_bytes()!=updated:
            atomic(ACTIVE,updated)
    record=dict(scene="Covers",method="DTG",stage="polish",affected_epoch=2,
        raw_receipt=RAW.name,raw_sha256=sha(raw),active_receipt=ACTIVE.name,active_sha256=sha(updated),
        worker_pid=worker["pid"],worker_created_utc=worker["created"],paused_utc=worker["paused"],
        resume_call_started_utc=restored["resume_call_started_utc"],resumed_utc=restored["resumed_utc"],
        pause_seconds=delta,pause_call_bounds_seconds=[low,high],qpc_frequency=restored["qpc_frequency"],
        resume_qpc_before=restored["qpc_before"],resume_qpc_after=restored["qpc_after"],
        observed_before_resume="DTG RGB center pass 2/3: 128/266 training views",
        raw_epoch_seconds=[e["seconds"] for e in native["epochs"]],active_epoch_seconds=seconds,
        raw_seconds_including_export=native["seconds_including_export"],
        active_seconds_including_export=active["seconds_including_export"],
        clock="time.monotonic() for both the nested pass and the enclosing polish/export",
        evidence_sha256={"paused_by_user.json":pause_sha,"resumed_workers.json":resume_sha})
    if ACTIVE.read_bytes()!=updated:
        raise ValueError("Previously corrected output changed")
    if CERT.exists():
        if json.loads(CERT.read_bytes())!=record:
            raise ValueError("Existing pause correction differs")
    else:
        atomic(CERT,encode(record))
    print(json.dumps(record))


if __name__=="__main__":
    main()
