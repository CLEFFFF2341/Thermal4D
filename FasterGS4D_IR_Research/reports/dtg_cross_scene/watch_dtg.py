"""Read-only monitor for this suite's native training and comparison receipts."""
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output/dtg_cross_scene"
QUEUE = OUT / "queue"
WATCH = OUT / "watch_dtg"
PROGRESS = re.compile(rb"(\d+)/(\d+)\s*\[[^\r\n]*?Loss=([^,]+).*?point=(\d+)",re.I)
FASTER_PROGRESS = re.compile(rb"training:\s*\d+%\|[^\r\n]*?\|\s*(\d+)/(\d+)\s*\[")
NONFINITE = re.compile(rb"(?:Loss[^,]{0,9}|psnr[^,]{0,9})=\s*(?:[+-]?inf|nan)",re.I)


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    if os.name != "nt":
        return json.loads(path.read_bytes())
    import ctypes
    from ctypes import wintypes
    import msvcrt

    create=ctypes.WinDLL("kernel32",use_last_error=True).CreateFileW
    create.argtypes=(wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,
                     wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE)
    create.restype=wintypes.HANDLE
    # Readers must allow rename/unlink while the suite atomically replaces its heartbeat.
    handle=create(str(path),0x80000000,0x1|0x2|0x4,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    with os.fdopen(msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY),"rb") as stream:
        return json.load(stream)


def tail(path, size=16384):
    if not path.is_file():
        return b""
    with path.open("rb") as stream:
        length = stream.seek(0,2)
        stream.seek(max(length-size,0))
        return stream.read()


def append(path, value):
    with path.open("a",encoding="utf8") as stream:
        stream.write(json.dumps(value,ensure_ascii=False)+"\n")


def gpu_sample(pid):
    # Query just the suite-owned process recorded by the DTG launcher.
    ps = ('$x=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory '
          f'-Filter "Name LIKE \'pid_{int(pid)}_%\'" | Select-Object -First 1;'
          'if($x){@{dedicated=[double]$x.DedicatedUsage/1GB;shared=[double]$x.SharedUsage/1GB}|ConvertTo-Json -Compress}')
    try:
        result=subprocess.run(["powershell","-NoProfile","-NonInteractive","-Command",ps],
                              stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=10)
        if result.returncode==0 and result.stdout.strip():
            return json.loads(result.stdout)
    except (OSError,ValueError,subprocess.TimeoutExpired):
        pass
    return None


def main():
    WATCH.mkdir(parents=True, exist_ok=True)
    events=WATCH/"events.jsonl"
    seen=set()
    if events.exists():
        seen={json.loads(s)["key"] for s in events.read_text(encoding="utf8").splitlines() if s}

    def report(key, category, **detail):
        if key not in seen:
            stamp=dict(key=key,time=utc(),category=category,**detail)
            append(events,stamp)
            print(json.dumps(stamp,ensure_ascii=False),flush=True)
            seen.add(key)

    observations=deque()
    last_task=None
    last_step=None
    last_change=last_mem=0
    cached_mem=None
    while True:
        try:
            now=time.time()
            status=read(QUEUE/"status.json")
            heartbeat=datetime.fromisoformat(status["at"]).timestamp()
            if now-heartbeat>240 and status["completed"]<status["expected"]:
                report(f"heartbeat:{status['at']}","suite_heartbeat_stalled",last_status=status)
            for path in QUEUE.glob("*/*/*/failure*.json"):
                record=read(path)
                log=Path(record["log"])
                report(str(path.relative_to(OUT)),"stage_failure",failure=record,tail=tail(log,2100).decode("utf8","replace"))
            for path in HERE.glob("*/dtg/attempts/*/exit.json"):
                record=read(path)
                if record.get("exit"):
                    report(str(path.relative_to(HERE)),"native_training_exit",receipt=record)
            for path in OUT.glob("*/dtg/training/nonfinite_*.json"):
                record=read(path)
                report(str(path.relative_to(OUT)),"nonfinite_tensor",scene=path.parents[2].name,
                       step=record.get("iteration"),stage=record.get("stage"),components=record.get("components"),
                       affected_fields=list(record.get("invalid",{})),source=str(path))
            for path in QUEUE.glob("*/dtg/train/archived.json"):
                report(str(path.relative_to(OUT)),"dtg_30k_archived",receipt=read(path))
            for path in QUEUE.glob("*/compare/compare/archived.json"):
                report(str(path.relative_to(OUT)),"scene_comparison_archived",receipt=read(path))
            summary = "faster_summary.json" if (status.get("scope") or {}).get("summary")=="faster" else "summary.json"
            if (HERE/summary).exists() and status["completed"]==status["expected"]:
                report("finished:"+summary,"completed",completed=status["completed"],summary=str(HERE/summary))
                return
            item=status["active"].get("gpu",{}).get("task",[])
            if len(item)==3 and item[2]=="train" and item[1] in ("dtg","faster"):
                scene,method,_=item
                native_receipt="process.json" if method=="dtg" else "launch.json"
                attempts=sorted((OUT/scene/method/"attempts").glob("*/"+native_receipt))
                if attempts:
                    proc_file=attempts[-1]
                    rec=read(proc_file)
                    launch=proc_file.parent
                    if (launch/"exit.json").exists():
                        time.sleep(5)
                        continue
                    job=(scene,launch.name,int(rec["pid"]))
                    if job!=last_task:
                        observations.clear()
                        last_change=now
                        last_step=None
                        last_mem=0
                        cached_mem=None
                    last_task=job
                    logfile=launch/("stderr.log" if method=="dtg" else "stdout.log")
                    b=tail(logfile)
                    matches=list((PROGRESS if method=="dtg" else FASTER_PROGRESS).finditer(b))
                    if matches:
                        m=matches[-1]
                        step=30000-int(m[2])+int(m[1])
                        if step!=last_step:
                            last_change=now
                            last_step=step
                        if NONFINITE.search(m[0]):
                            report(f"nonfinite_loss:{job}","nonfinite_loss",job=job,step=step,log=m[0].decode("utf8","replace"))
                    else:
                        step=None
                    sample_interval=60 if method=="faster" else 180
                    if now-last_mem>=sample_interval:
                        cached_mem=gpu_sample(job[2])
                        last_mem=now
                    if step is not None:
                        observations.append((now,step))
                        while len(observations)>2 and observations[1][0]<now-180:
                            observations.popleft()
                    speed=None
                    if len(observations)>1 and now-observations[0][0]>120:
                        speed=(step-observations[0][1])/(now-observations[0][0]) if step is not None else None
                    if now-last_change>240 and (step or 0)<30000:
                        report(f"stalled:{job}:{step}","no_native_step_progress",job=job,step=step,
                               method=method,stagnant_seconds=round(now-last_change),gpu_gib=cached_mem,log=str(logfile))
                    if cached_mem and cached_mem["shared"]>.45 and cached_mem["dedicated"]>18 and speed is not None and speed<.3:
                        report(f"paging:{job}:{int(step)//1000}","slow_with_shared_gpu_memory",job=job,step=step,
                               method=method,iterations_per_second=round(speed,3),gpu_gib=cached_mem,log=str(logfile))
                    append(WATCH/"progress.jsonl",dict(time=utc(),job=job,method=method,step=step,
                           iterations_per_second=round(speed,3) if speed is not None else None,gpu_gib=cached_mem))
            else:
                last_task=None
        except (OSError,KeyError,ValueError) as exc:
            # Readers can coincide with the writer's atomic replacement or first checkpoint.
            append(WATCH/"read_errors.jsonl",dict(time=utc(),error=str(exc)))
        time.sleep(30)


if __name__=="__main__":
    main()
