"""Reconstruct one interrupted DTG wall-time receipt from durable local evidence."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from watch_dtg import HERE, OUT, PROGRESS, read


def digest(data):
    return hashlib.sha256(data).hexdigest()


def windows_records(after):
    # Inspect only the next boot and its Kernel-Power and WER bugcheck records.
    begin = after.isoformat()
    end = (after + timedelta(minutes=5)).isoformat()
    command = (
        "$ErrorActionPreference='Stop';"
        "$events=Get-WinEvent -FilterHashtable @{LogName='System';"
        f"StartTime=[datetimeoffset]::Parse('{begin}').LocalDateTime;"
        f"EndTime=[datetimeoffset]::Parse('{end}').LocalDateTime;Id=12,41,1001,6008}};"
        "ConvertTo-Json -Compress -InputObject @($events | ForEach-Object {$_.ToXml()})"
    )
    output = subprocess.check_output(["powershell","-NoProfile","-NonInteractive","-Command",command])
    rows = {}
    for xml in json.loads(output):
        root = ET.fromstring(xml)
        header = root.find("{*}System")
        provider = header.find("{*}Provider").get("Name")
        event_id = int(header.findtext("{*}EventID"))
        fields = {node.get("Name") or str(i):node.text for i,node in enumerate(root.findall("{*}EventData/{*}Data"))}
        rows[provider,event_id] = dict(provider=provider, event_id=event_id,
            record_id=int(header.findtext("{*}EventRecordID")), logged_utc=header.find("{*}TimeCreated").get("SystemTime"),
            data=fields)
    boot = rows["Microsoft-Windows-Kernel-General",12]
    power = rows["Microsoft-Windows-Kernel-Power",41]
    wer = rows["Microsoft-Windows-WER-SystemErrorReporting",1001]
    # Both the WER stop code and Kernel-Power code must refer to the same reboot.
    code = int(power["data"]["BugcheckCode"])
    if not code or not any((v or "").lower().startswith(f"0x{code:08x}") for v in wer["data"].values()):
        raise ValueError("Windows records do not identify a consistent bugcheck")
    return boot, power, wer


def recover(scene, attempt):
    native = OUT/scene/"dtg/attempts"/attempt
    report = HERE/scene/"dtg/attempts"/attempt
    if (report/"exit.json").exists():
        raise FileExistsError(report/"exit.json")
    process = read(native/"process.json")
    launch = read(report/"launch.json")
    started = datetime.fromisoformat(process["started_utc"])
    if process["command"] != launch["command"] or not (report/"launch.json").is_file():
        raise ValueError("Native process differs from the registered launch")
    stderr = native/"stderr.log"
    raw = stderr.read_bytes()
    matches = list(PROGRESS.finditer(raw))
    final = matches[-1]
    last = datetime.fromtimestamp(stderr.stat().st_mtime, timezone.utc)
    step = 30000 - int(final[2]) + int(final[1])
    stdout = (native/"stdout.log").read_bytes()
    checkpoints = [int(s) for s in re.findall(rb"\[ITER (\d+)\] Saving Checkpoint",stdout)]
    job = [scene,attempt,process["pid"]]
    rows = [json.loads(line) for line in (OUT/"watch_dtg/progress.jsonl").read_bytes().splitlines()]
    last_poll = next(row for row in reversed(rows) if row.get("job")==job)
    boot,power,wer = windows_records(last)
    boot_time = datetime.fromisoformat(boot["data"]["StartTime"].replace("Z","+00:00"))
    if not (started < last < boot_time and datetime.fromisoformat(last_poll["time"]) < boot_time):
        raise ValueError("Inconsistent reboot timeline")
    bounds = [(t-started).total_seconds() for t in (last,boot_time)]
    files = {name:digest((native/name).read_bytes()) for name in ("process.json","stdout.log","stderr.log","knn.jsonl")}
    evidence = dict(scene=scene,attempt=attempt,native_pid=process["pid"], native_started_utc=started.isoformat(),
        last_durable_stderr_write_utc=last.isoformat(),last_progress_step=step,
        last_progress_message=raw[raw.rfind(b"\r",0,final.start())+1:].decode("utf8").strip(),
        last_independent_poll=last_poll,last_saved_checkpoint_in_stdout=max(checkpoints),
        next_boot_utc=boot_time.isoformat(),windows_system_events=[boot,power,wer],
        native_launch_sha256=digest((report/"launch.json").read_bytes()),native_file_sha256=files,
        timing="Process exit was unobserved. Its last progress write and the next Windows kernel boot bound the estimate. Time after the boot is excluded.")
    evidence_path = report/"reboot_evidence.json"
    evidence_bytes = (json.dumps(evidence,ensure_ascii=False,indent=2)+"\n").encode("utf8")
    evidence_path.write_bytes(evidence_bytes)
    receipt = dict(exit=None,interrupted=True,status="interrupted_by_host_bugcheck",finished_utc=None,
        seconds=sum(bounds)/2,seconds_bounds=bounds,seconds_basis="midpoint_last_log_write_to_next_boot",
        stdout_sha256=files["stdout.log"],stderr_sha256=files["stderr.log"],
        evidence_sha256=digest(evidence_bytes))
    (report/"exit.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("attempt")
    args=parser.parse_args()
    if not args.scene.isalnum() or not re.fullmatch(r"\d{3}",args.attempt):
        parser.error("Expected an alphanumeric scene and a three-digit attempt")
    recover(args.scene,args.attempt)
