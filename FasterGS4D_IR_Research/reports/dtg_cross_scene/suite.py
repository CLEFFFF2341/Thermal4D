"""Run the eleven-scene queue with a shared GPU lane, a CPU fitting lane and stage-wise Git archives."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
from generalization_faster import digest,read,save as atomic_save
from run_center_mixture_split import split_lock

SCENES=("Heatingtable","HairDryerDark","Covers","HotPressMachine","Bacon","Hotwind","DeliverIcePacks",
        "HairDryer","IroningClothes","LightTheCandles","WhiteFoamCovers")
DTG_BASE=ROOT/"artifacts/dtg_cross_scene"
QUEUE=ROOT/"output/dtg_cross_scene/queue"
PAUSED_TIMERS={
    "Covers": ("polish", "render-refined", "resumed_workers.json"),
    "Bacon": ("train", "render-base", "bacon_resume_20261203.json"),
}


def save(path,record):
    # Windows readers may briefly hold a handle without FILE_SHARE_DELETE.
    for attempt in range(20):
        try:
            return atomic_save(path,record)
        except PermissionError:
            if attempt==19:
                raise
            time.sleep(min(.025*(attempt+1),.35))


def save_status(path, record):
    try:
        atomic_save(path, record)
    except PermissionError:
        # A Windows reader can share writes while denying replace. Stage receipts
        # remain atomic. This polling snapshot can be refreshed through that handle.
        data = path.with_suffix(".tmp").read_bytes()
        with path.open("r+b") as stream:
            stream.write(data)
            stream.truncate()


def receipt(scene,method,stage):
    folder=HERE/scene
    if method=="faster" and stage=="score":
        return folder/method/"metrics.json"
    if method=="compare":
        return folder/"comparison.json"
    name=stage
    if stage.startswith("render") and method=="faster":
        name=stage.replace("-","_")
    return folder/method/(name+".json")


def stage_paths(scene,method,stage):
    folder=HERE/scene
    if method=="compare":
        return [folder/"comparison.json",folder/"rows.json.gz"]
    report=folder/method
    art=DTG_BASE/scene/method
    if stage=="score":
        return [receipt(scene,method,stage),report/"metric_rows.json.gz"]
    if stage=="train":
        files=[receipt(scene,method,stage)]
        if method=="dtg":
            files+=list((report/"attempts").rglob("*.json")) + list((art/"state").glob("*"))
            files += [p for p in (art/"base").rglob("*") if p.is_file() and p.suffix!=".zip"]
        else:
            files += [ROOT/"configs/dtg_cross_scene"/scene/"faster.yaml",report/"run.json",report/"launch.json",art/"base/final.pt"]
        return [f for f in files if f.is_file()]
    if stage=="polish":
        files=[receipt(scene,method,stage),art/"delta.npz"]
        files += [p for p in (art/"refined").rglob("*") if p.is_file() and p.suffix!=".zip"]
        if (report/"polish_forward_check.json").is_file():
            files.append(report/"polish_forward_check.json")
        return files
    return [receipt(scene,method,stage),*[art/stage.split("-")[1]/f"{s}_rgb.zip" for s in ("train","test")]]


def commit(paths,message):
    names=[p.relative_to(ROOT).as_posix() for p in paths]
    if not names or any(not p.is_file() for p in paths):
        raise FileNotFoundError(paths)
    def git(*args,check=True):
        return subprocess.run(["git",*args],cwd=ROOT,check=check,capture_output=True,text=True,errors="replace")
    for tries in range(6):
        try:
            git("add","-f","--",*names)
            different=git("diff","--quiet","HEAD","--",*names,check=False)
            if different.returncode==1:
                git("commit","--only","-m",message,"--",*names)
            elif different.returncode:
                raise RuntimeError(different.stderr)
            for path in names:
                git("cat-file","-e","HEAD:"+path)
            return git("rev-parse","HEAD").stdout.strip()
        except subprocess.CalledProcessError as exc:
            if "index.lock" not in (exc.stderr or "") or tries==5:
                raise RuntimeError(exc.stderr) from exc
            time.sleep(2)


def dependencies(scene,method,stage,finish_first=None):
    if stage=="score":
        return [HERE/"faster_results.py",receipt(scene,method,"render-base"),receipt(scene,method,"render-refined")]
    if stage=="compare":
        return [receipt(scene,m,"render-"+s) for m in ("dtg","faster") for s in ("base","refined")]
    if stage=="train":
        inputs=[HERE/"geometry"/scene/"ready.json"]
        if finish_first and method=="faster" and scene!=finish_first:
            inputs.append(receipt(finish_first,"compare","compare"))
        return inputs
    if stage=="render-base":
        return [receipt(scene,method,"train")]
    if stage=="polish":
        return [receipt(scene,method,"render-base")]
    return [receipt(scene,method,"polish")]


def tasks(scope=None):
    order=[]
    for scene in SCENES:
        for stage in ("compare","render-refined","polish","render-base","train"):
            for method in (("compare",) if stage=="compare" else ("faster","dtg")):
                if scope and method in ("dtg","compare") and scene not in scope["dtg_scenes"]:
                    continue
                order.append((scene,method,stage))
        if scope:
            order.append((scene,"faster","score"))
    return order


def stamp():
    return datetime.now(timezone.utc).isoformat()


def process_stamp(pid, affinity=None):
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    handle=kernel.OpenProcess(0x100000|0x1000|(0x0200 if affinity is not None else 0),False,pid)
    if not handle:
        return None
    try:
        handle=wintypes.HANDLE(handle)
        times=[wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle,*(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        created=(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime
        if affinity is not None and not kernel.SetProcessAffinityMask(handle,ctypes.c_size_t(affinity)):
            raise ctypes.WinError(ctypes.get_last_error())
        return created
    finally:
        kernel.CloseHandle(handle)


class ExistingWorker:
    def __init__(self,record):
        self.pid=record["pid"]
        self.created=record["process_created"]
        self.task=record["task"]
        self.returncode=None

    def poll(self):
        if process_stamp(self.pid)!=self.created:
            self.returncode=0 if receipt(*self.task).is_file() else 1
        return self.returncode


def run():
    scope_path=HERE/"execution_scope.json"
    scope=read(scope_path) if scope_path.exists() else None
    if scope and (scope["summary"]!="faster" or scope["faster_scenes"]!="all"
                  or not set(scope["dtg_scenes"])<=set(SCENES)
                  or scope["finish_dtg_before_new_training"] not in scope["dtg_scenes"]):
        raise ValueError(f"Invalid scope: {scope_path}")
    finish_first=scope["finish_dtg_before_new_training"] if scope else None
    queue=tasks(scope)
    active={}
    done=set()
    failed={}
    QUEUE.mkdir(parents=True,exist_ok=True)
    # Compare process creation times to protect against a recycled Windows PID.
    for state in QUEUE.glob("*/*/*/running.json"):
        record=read(state)
        key=tuple(record["task"])
        lane="cpu" if key[2] in ("compare","polish","score") else "gpu"
        if record.get("process_created") is not None and process_stamp(record["pid"])==record["process_created"]:
            if key not in queue:
                raise RuntimeError(f"Existing worker outside selected scope: {key}")
            if lane in active:
                raise RuntimeError(f"Two surviving stages on lane {lane}")
            active[lane]=(key,ExistingWorker(record),None,state.parent)
            print("ADOPT",key,record["pid"],flush=True)
        else:
            state.unlink(missing_ok=True)
    while len(done)<len(queue):
        for lane,(key,proc,handle,folder) in list(active.items()):
            if proc.poll() is None:
                continue
            if handle is not None:
                handle.close()
            del active[lane]
            (folder/"running.json").unlink(missing_ok=True)
            if proc.returncode or not receipt(*key).is_file():
                history=sorted(folder.glob("failure*.json"))
                save(folder/f"failure{len(history)+1:02d}.json",
                     dict(task=key,code=proc.returncode,time=stamp(),log=str(folder/"latest.log")))
                failed[key]=time.time()+min(1800,90*(2**min(len(history),4)))
                print("FAILED",key,proc.returncode,flush=True)
        for key in queue:
            if key in done or any(item[0]==key for item in active.values()):
                continue
            scene,method,stage=key
            path=receipt(*key)
            folder=QUEUE/scene/method/stage
            # The in-memory trainer's clock includes the pause. Publish its corrected
            # receipt before archiving that stage or launching its dependent render.
            if method=="dtg" and scene in PAUSED_TIMERS:
                timed,following,resume_log=PAUSED_TIMERS[scene]
                if (stage in (timed,following) and (QUEUE/resume_log).is_file()
                        and receipt(scene,method,timed).is_file()
                        and not (HERE/scene/method/"pause_timing.json").is_file()):
                    continue
            if path.is_file():
                if not (folder/"archived.json").is_file() or read(folder/"archived.json").get("sha256")!=digest(path):
                    revision=commit(stage_paths(*key),f"Archive {scene} {method} {stage} on corrected geometry")
                    save(folder/"archived.json",dict(task=key,sha256=digest(path),commit=revision,time=stamp()))
                done.add(key)
                print("ARCHIVED",key,flush=True)
                continue
            if not all(p.is_file() for p in dependencies(*key,finish_first)) or time.time()<failed.get(key,0):
                continue
            lane="cpu" if stage in ("polish","compare","score") else "gpu"
            if lane in active:
                continue
            folder.mkdir(parents=True,exist_ok=True)
            handle=(folder/"latest.log").open("ab")
            script=HERE/("faster_results.py" if stage=="score" else "evaluate_suite.py" if method=="compare" else method+".py")
            argv=[sys.executable,"-X","utf8","-B","-u",str(script),scene]
            if method!="compare" and stage!="score":
                argv.append(stage)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",PYTHONFAULTHANDLER="1")
            if lane=="cpu":
                for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
                    env[name]="1"
            proc=subprocess.Popen(argv,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,env=env)
            created=process_stamp(proc.pid,affinity=0x0c00 if lane=="cpu" else 0xff0000)
            save(folder/"running.json",dict(task=key,pid=proc.pid,process_created=created,command=argv,time=stamp()))
            active[lane]=(key,proc,handle,folder)
            print("START",key,proc.pid,flush=True)
        save_status(QUEUE/"status.json",dict(at=stamp(),pid=os.getpid(),completed=len(done),expected=len(queue),scope=scope,
             ready_geometry=[s for s in SCENES if (HERE/"geometry"/s/"ready.json").exists()],
             active={lane:dict(task=item[0],pid=item[1].pid) for lane,item in active.items()},
             awaiting_retry=[key for key in failed if key not in done]))
        if len(done)<len(queue):
            time.sleep(8)
    summary_script="faster_results.py" if scope else "evaluate_suite.py"
    outputs=("FASTER_RESULTS_zh.md","faster_summary.json") if scope else ("RESULTS_zh.md","summary.json")
    subprocess.run([sys.executable,"-X","utf8","-B",str(HERE/summary_script),"--summary"],cwd=ROOT,check=True)
    commit([HERE/name for name in outputs],"Archive cross-scene summary for the selected methods")


if __name__=="__main__":
    with split_lock(QUEUE/"suite.lock"):
        run()

