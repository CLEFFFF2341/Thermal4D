"""Resume the registered center-mixture seed1 or official CPU experiment."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

ROOT=Path(__file__).resolve().parents[1]
DEP=ROOT/"deployment"
MIX="center_mixture"
FULL="gaussian_center_update"
ARMS=("candidate","curvature_only","rgb_only","wrongtime")
GRP=(*ARMS,"cpu_base")
GUARDS=("identity","val_rgb","cpu_base","curvature_only","rgb_only","wrongtime",*("full_"+g for g in ARMS))


def need(condition,message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def hashes(paths):
    return {str(Path(p).resolve()):sha(p) for p in paths}


def verify(mapping):
    for p,d in mapping.items():
        need(sha(p)==d,f"Changed artifact {p}")


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def instant(text):
    value=datetime.fromisoformat(text.replace("Z","+00:00"))
    need(value.tzinfo is not None,"Expected unambiguous process timestamp")
    return value


@contextmanager
def split_lock(path):
    # The OS unlocks the file when this coordinator exits or is killed.
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def gate_record(record,gates):
    need(record["stage_gates"]==gates and all(type(v) is bool for v in record["stage_gates"].values())
         and record["stage_passed"]==sum(gates.values()) and record["stage_all_pass"] is all(gates.values()),
         "Recorded gates differ from the recomputed registered conditions")
    return sorted(k for k,v in gates.items() if not v)


def score_groups(split):
    return {"candidate",*GUARDS,"dtg" if split=="official" else "val_uniform"}


def quality(split,folder):
    folder=Path(folder)
    p,inp,views=[folder/name for name in ("result.json","inputs.json","per_view.json")]
    q,inputs=read(p),read(inp)
    n=736 if split=="official" else 92
    groups=score_groups(split)
    table=q["table"]
    need(q["split"]==inputs["split"]==split and q["method"]==inputs["method"]==MIX
         and q["inputs_sha256"]==sha(inp) and q["per_view_sha256"]==sha(views)
         and set(table)==groups and set(inputs["png_sha256"])==groups|{"gt","thermal"},
         "Invalid stage-one method, table or identities")
    names=[f"{i:05d}.png" for i in range(n)]
    need(all(sorted(m)==names for m in inputs["png_sha256"].values()),"Incomplete image manifest")
    import numpy as np
    rows=read(views)
    need(list(rows)==names and all(set(row)==groups for row in rows.values()),"Incomplete per-frame metrics")
    e={g:table[g]["regions"]["dark_thermal_structure"]["gradient_MAE"] for g in groups}
    psnr={g:table[g]["full"]["PSNR"] for g in groups}
    need(all(table[g]["frames"]==n and math.isfinite(e[g]) and math.isfinite(psnr[g]) for g in groups),"Invalid quality totals")
    for g in groups:
        stats=[row[g]["regions"]["dark_thermal_structure"] for row in rows.values()]
        counts=sum(r["gradient_samples"] for r in stats)
        need(counts>0 and counts==table[g]["regions"]["dark_thermal_structure"]["gradient_samples"]
             and sum(r["gradient_abs_error_sum"] for r in stats)/counts==e[g]
             and float(np.mean([row[g]["full"]["PSNR"] for row in rows.values()],dtype=np.float32))==psnr[g],
             f"Per-frame values do not support quality summary {g}")
    gates={f"E<{g}":e["candidate"]<e[g] for g in groups-{"candidate"}}
    gates.update({f"PSNR-{g}>=-0.1":psnr["candidate"]-psnr[g]>=-.1 for g in GUARDS})
    return hashes([p,inp,views]),gate_record(q,gates)


def perception(split,folder):
    folder=Path(folder)
    p,src=folder/"result.json",folder/"sources.json"
    r,s=read(p),read(src)
    n=736 if split=="official" else 92
    groups=score_groups(split)
    inp=folder.parent/"quality/inputs.json"
    need(s["schema"]=="center_mixture.lpips.sources.v1" and s["split"]==split and set(s["groups"])==groups
         and s["inputs_sha256"]==sha(inp) and s["stage_result_sha256"]==sha(inp.with_name("result.json"))
         and s["protocol_sha256"]==sha(ROOT/"reports/CENTER_MIXTURE_PROTOCOL_zh.md")
         and s["frames"]==r["frames"]==n and r["sources_sha256"]==sha(src)
         and set(r["table"])==groups and set(r["chunks_sha256"])=={f"frames_{i:03d}.json" for i in range(0,n,8)},
         "Invalid perceptual split, sources or chunk set")
    evidence=hashes([p,src])
    chunks={str(folder/name):digest for name,digest in r["chunks_sha256"].items()}
    verify(chunks)
    evidence.update(chunks)
    table=r["table"]
    need(all(math.isfinite(table[g][net]) for g in groups for net in ("vgg","alex")),"Nonfinite perceptual mean")
    import numpy as np
    inputs=read(inp)["png_sha256"]
    scores={g:{net:[] for net in ("vgg","alex")} for g in groups}
    for start in range(0,n,8):
        chunk=read(folder/f"frames_{start:03d}.json")
        batch=[f"{i:05d}.png" for i in range(start,min(start+8,n))]
        need(chunk["sources_sha256"]==r["sources_sha256"] and list(chunk["rows"])==batch,"LPIPS chunk identities changed")
        for name,row in chunk["rows"].items():
            need(set(row["groups"])==groups and row["gt_sha256"]==inputs["gt"][name],"LPIPS GT/groups differ")
            for g,v in row["groups"].items():
                need(v["render_sha256"]==inputs[g][name],"LPIPS render input differs")
                for net in scores[g]:
                    scores[g][net].append(v["scores"][net])
    need(all(float(np.mean(vals,dtype=np.float32))==table[g][net] for g in groups for net,vals in scores[g].items()),
         "LPIPS result differs from actual per-frame scores")
    gates={f"VGG<={g}":table["candidate"]["vgg"]<=table[g]["vgg"] for g in GUARDS}
    return evidence,gate_record(r,gates)


def exit_zero(path):
    rec=read(path)
    need(type(rec.get("actual_exit_code")) is int and rec["actual_exit_code"]==0
         and instant(rec["started_utc"])<=instant(rec["finished_utc"]),f"No measured successful exit at {path}")
    return rec


def prior_split_gate(prior):
    root=ROOT/f"reports/{MIX}_20261118"/prior
    proof={}
    for stage,external,validate,directory in (("quality","eval_process.json",quality,"quality"),("lpips","lpips_process.json",perception,"lpips")):
        own=root/"pipeline"/(stage+".json")
        record=root/external
        checked,failed=validate(prior,root/directory)
        if own.is_file():
            saved=read(own)
            need(saved["stage"]==stage and saved["split"]==prior and saved["artifacts_sha256"]==checked,
                 "Prior pipeline proof differs from its outcomes")
            record=Path(saved["process_receipt"])
            need(sha(record)==saved["process_sha256"],"Prior process receipt changed")
            proof.update(hashes([own]))
        exit_zero(record)
        proof.update(hashes([record]))
        proof.update(checked)
        if failed:
            return proof,failed
    return proof,[]


def previous_gate(split):
    proof={}
    for prior in (("seed0",) if split=="seed1" else ("seed0","seed1")):
        checked,failed=prior_split_gate(prior)
        proof.update(checked)
        if failed:
            return proof,failed
    return proof,[]


class Pipeline:
    def __init__(self,split):
        from gaussian_cpu_render import split_paths
        from fit_gaussian_ir_consensus import train_pairs
        self.split=split
        self.ckpt,self.native,self.manifest=split_paths(split)
        self.pairs=train_pairs(self.manifest,split)
        self.n=736 if split=="official" else 92
        self.root=ROOT/f"reports/{MIX}_20261118"/split
        self.full=ROOT/f"reports/{FULL}_20261118"/split
        self.fw=ROOT/"artifacts"/FULL/split
        self.mw=ROOT/"artifacts"/MIX/split
        self.base=ROOT/"reports/gaussian_cpu_render_20261118"/(split+".json")
        self.run=self.root/"pipeline"
        self.pred={m:ROOT/"output"/f"{m}_20261118"/split for m in (FULL,MIX)}

    def command(self,stage,calibration_path=None):
        s=self.split
        if stage=="calibration":
            args=["gaussian_cpu_render.py","--split",s,"--out",calibration_path or self.base]
        elif stage in ("full_fit","proposal_fit","mixture_fit"):
            entry={"full_fit":"fit_gaussian_center_update.py","proposal_fit":"fit_center_proposal_subset.py","mixture_fit":"train_center_mixture.py"}
            args=[entry[stage],"--split",s]
        elif stage in ("full_render","mixture_render"):
            full=stage=="full_render"
            root=self.full if full else self.root
            method=FULL if full else MIX
            args=["render_gaussian_center_update.py","--experiment",method,"--split",s,"--fit-receipt",root/"training.json",
                  "--weights",self.fw if full else self.mw/"fitted","--out",root/"render","--pred-root",self.pred[method]]
        elif stage=="quality":
            args=["evaluate_temporal_anchor_filter.py","--method",MIX,"--split",s,"--pred-root",self.pred[MIX],"--out",self.root/"quality"]
        else:
            need(stage=="lpips","Unknown stage")
            args=["evaluate_thermal_radiance_lpips.py","--inputs",self.root/"quality/inputs.json","--out",self.root/"lpips"]
        return [sys.executable,"-B",str(DEP/args[0]),*map(str,args[1:])]

    def outputs(self,stage,cmd):
        if stage=="calibration":
            return [Path(cmd[-1])]
        if stage in ("full_fit","proposal_fit"):
            full=stage=="full_fit"
            w=self.fw if full else self.mw/"proposals"
            return [self.full/"training.json" if full else self.root/"proposal_fit.json",*(w/f"{arm}.npz" for arm in ARMS)]
        if stage=="mixture_fit":
            return [self.mw/"fitted",self.root/"training.json"]
        if stage.endswith("_render"):
            method=FULL if stage=="full_render" else MIX
            root=self.full if method==FULL else self.root
            return [root/"render/render.json",*(self.pred[method]/g for g in GRP)]
        return [] if stage=="lpips" else [self.root/"quality"]

    def check_calibration(self,copy):
        record=read(self.base)
        def key(r):
            need(r["pass"] is True and r["split"]==self.split and r["manifest_sha256"]==sha(self.manifest)
                 and r["checkpoint_sha256"]==self.ckpt["sha256"] and [f["index"] for f in r["frames"]]==list(range(0,self.n,self.n//4)),
                 "Invalid four-view calibration")
            verify(r["sources"])
            for f in r["frames"]:
                need(f["passed"] is True and f["native_sha256"]==sha(self.native/f"{f['index']:05d}.png"),"Native calibration view changed")
            return {**r,"frames":[{k:v for k,v in f.items() if k!="seconds"} for f in r["frames"]]}
        need(key(record)==key(read(copy)),"Independent four-view recalibration differs")
        need(sha(self.ckpt["path"])==self.ckpt["sha256"],"Original checkpoint changed")
        return hashes([self.base,copy]),[]

    def check_fit(self,stage):
        from fit_center_proposal_subset import select_indices
        full=stage=="full_fit"
        subset=stage=="proposal_fit"
        root=self.full if full else self.root
        report=root/("proposal_fit.json" if subset else "training.json")
        weights=self.fw if full else self.mw/("proposals" if subset else "fitted")
        fit=read(report)
        proposal,calibration=select_indices(self.pairs)
        ids=proposal if subset else list(range(len(self.pairs)))
        need(fit["status"]=="complete" and fit["split"]==self.split and fit["checkpoint_sha256"]==self.ckpt["sha256"]
             and fit["manifest_sha256"]==sha(self.manifest) and fit["optimization_views"]==len(ids)
             and Path(fit["weights_dir"]).resolve()==weights.resolve() and set(fit["weights_sha256"])==set(ARMS)
             and Path(fit["checkpoint_path"]).resolve()==Path(self.ckpt["path"]).resolve()
             and Path(fit["manifest_path"]).resolve()==self.manifest.resolve() and fit["point_count"]>0,"Invalid fit identity")
        if not full:
            need(fit["proposal_indices"]==proposal and fit["calibration_indices"]==calibration,"Wrong training partition")
        verify(fit["source_sha256"])
        if full or subset:
            need(fit["optimization_epochs"]==1 and len(fit["inputs"])==len(ids),"Incomplete fit")
            need(full==("proposal_indices" not in fit),"Wrong fit kind")
            for row,i in zip(fit["inputs"],ids,strict=True):
                source,camera,t,wrong=self.pairs[i]
                need((row["row"],row["camera"],row["original_frame"],row["wrong_frame"],row["rgb"],row["thermal"],row["wrong_thermal"])
                     ==(i,camera,t,(t+368)%736,source["rgb"],source["thermal"],wrong),"Wrong optimization pairing")
            need(set(fit["training_image_sha256"])=={self.pairs[i][0][band] for i in ids for band in ("rgb","thermal")},
                 "Incomplete optimization image identity set")
            verify(fit["training_image_sha256"])
        else:
            need(fit["schema"]=="center_mixture.training.v1" and fit["calibration_views"]==64,"Invalid mixture fit")
            for key,src in (("full_proposals",self.full/"training.json"),("subset_proposals",self.root/"proposal_fit.json")):
                need(fit[key]["sha256"]==sha(src) and fit[key]["weights_sha256"]==read(src)["weights_sha256"],"Changed proposal dependency")
            verify(fit["calibration_rgb_sha256"])
        artifacts={str(weights/f"{arm}.npz"):fit["weights_sha256"][arm] for arm in ARMS}
        verify(artifacts)
        return {**hashes([report]),**artifacts},[]

    def check_render(self,stage):
        method=FULL if stage=="full_render" else MIX
        root=self.full if method==FULL else self.root
        path=root/"render/render.json"
        r=read(path)
        fit=root/"training.json"
        need(r["status"]=="complete" and r["quality_claims_allowed"] is True and r["split"]==self.split
             and r["schema"]==f"{method}.render.v1" and r["fit_receipt_sha256"]==sha(fit)
             and r["weights_sha256"]==read(fit)["weights_sha256"] and r["calibration_sha256"]==sha(self.base)
             and Path(r["pred_root"]).resolve()==self.pred[method].resolve() and len(r["frames"])==self.n
             and r["cpu_native_failed_indices"]==[],"Incomplete or mismatched render")
        verify(r["sources_sha256"])
        for i,f in enumerate(r["frames"]):
            name=f"{i:05d}.png"
            need(f["filename"]==name and f["index"]==i and f["native_audit"]["passed"] is True and set(f["png_sha256"])==set(GRP)
                 and sha(self.native/name)==f["native_audit"]["native_sha256"],"Invalid rendered view")
            verify({self.pred[method]/g/name:h for g,h in f["png_sha256"].items()})
        c=r["candidate_checkpoint"]
        need(c["load_model_means_equal"] and c["base_sha256"]==self.ckpt["sha256"] and sha(c["path"])==c["sha256"],"Invalid candidate checkpoint")
        return hashes([path,c["path"]]),[]

    def check(self,stage,cmd):
        if stage=="calibration":
            return self.check_calibration(Path(cmd[-1]))
        if stage.endswith("_fit"):
            return self.check_fit(stage)
        if stage.endswith("_render"):
            return self.check_render(stage)
        return (quality if stage=="quality" else perception)(self.split,self.root/stage)


STAGES=("calibration","full_fit","full_render","proposal_fit","mixture_fit","mixture_render","quality","lpips")


def launch(cmd,attempt,stage,split):
    attempt.mkdir(parents=True,exist_ok=True)
    need(not (attempt/"launch.json").exists(),"Attempt already launched")
    metadata=dict(stage=stage,split=split,command=cmd,cwd=str(ROOT),started_utc=utc(),controller_pid=os.getpid(),
                  executable_sha256=sha(cmd[0]),entrypoint_sha256=sha(cmd[2]),stdout=str(attempt/"stdout.log"),stderr=str(attempt/"stderr.log"))
    write(attempt/"launch.json",metadata)
    with (attempt/"stdout.log").open("xb") as out,(attempt/"stderr.log").open("xb") as err:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=err,stdin=subprocess.DEVNULL)
        metadata["pid"]=proc.pid
        write(attempt/"launch.json",metadata)
        try:
            code=proc.wait()
        except BaseException:
            proc.terminate()
            code=proc.wait()
            write(attempt/"exit.json",dict(metadata,actual_exit_code=code,finished_utc=utc(),
                                           streams_sha256=hashes([out.name,err.name])))
            raise
    record=attempt/"exit.json"
    write(record,dict(metadata,actual_exit_code=code,finished_utc=utc(),streams_sha256=hashes([out.name,err.name])))
    if code:
        raise RuntimeError(f"{stage} exited {code}: {err.name}")
    return record


def supervised_launch(cmd,attempt,stage,split):
    attempt.mkdir(parents=True,exist_ok=False)
    spec=attempt/"request.json"
    write(spec,dict(command=cmd,stage=stage,split=split))
    worker=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--supervise",str(spec)],cwd=ROOT)
    if worker.returncode or not (attempt/"exit.json").is_file():
        raise RuntimeError(f"{stage} supervisor exited {worker.returncode}: {attempt}")
    return attempt/"exit.json"


def supervise(spec):
    request=read(spec)
    need(spec.resolve().is_relative_to(ROOT/"reports") and spec.name=="request.json"
         and request["stage"] in STAGES and request["split"] in ("seed1","official"),"Invalid supervision request")
    want=Pipeline(request["split"])
    cmd=request["command"]
    need(spec.resolve().parent.parent.parent==want.run/"attempts" and spec.parent.parent.name==request["stage"],
         "Unexpected supervised attempt path")
    calibration_path=Path(cmd[-1]) if request["stage"]=="calibration" else None
    need((not calibration_path or calibration_path in (want.base,want.run/"calibration_recheck.json"))
         and cmd==want.command(request["stage"],calibration_path),"Unexpected supervised command")
    with split_lock(spec.parent/".supervisor.lock"):
        launch(cmd,spec.parent,request["stage"],request["split"])


def verify_terminal(path,cmd,stage,split):
    proc=exit_zero(path)
    if "command" in proc:
        need(proc["command"]==cmd and proc["stage"]==stage and proc["split"]==split and proc["pid"]>0
             and proc["entrypoint_sha256"]==sha(cmd[2]) and proc["executable_sha256"]==sha(cmd[0]),"Terminal process binding changed")
        verify(proc["streams_sha256"])
    return proc


def adopt_process(pipe,stage,external):
    proc=exit_zero(external)
    payload=read(pipe.full/("training.json" if stage=="full_fit" else "render/render.json"))
    t0,t1=instant(proc["started_utc"]),instant(proc["finished_utc"])
    t=instant(payload["started_utc"])
    # The stage's own recorded PID and time window independently identify the
    # completed process even with an older outer receipt that only stores exit/time.
    need(t0<=t<=t1 and int(payload["pid"])>0,"Outer receipt does not overlap the stage process")
    if "finished_utc" in payload:
        need(t<=instant(payload["finished_utc"])<=t1,"Render finished outside measured process window")
    else:
        need(0<=payload["seconds"]<=(t1-t0).total_seconds()+.05,"Fit elapsed time exceeds its measured process lifetime")
    if "pid" in proc:
        need(proc["pid"]==payload["pid"],"Inconsistent adopted process PID")
    return payload["pid"]


def record_stage(pipe,stage):
    path=pipe.run/(stage+".json")
    if path.is_file():
        saved=read(path)
        rec=Path(saved["process_receipt"])
        cal=Path(saved["command"][-1]) if stage=="calibration" else None
        cmd=pipe.command(stage,cal)
        need(saved["stage"]==stage and saved["split"]==pipe.split and saved["command"]==cmd
             and sha(rec)==saved["process_sha256"],"Stored stage identity or process changed")
        if saved["origin"]=="external_measured_exit":
            adopt_process(pipe,stage,rec)
        else:
            verify_terminal(rec,cmd,stage,pipe.split)
        artifacts,failed=pipe.check(stage,cmd)
        need(artifacts==saved["artifacts_sha256"] and failed==saved["failed_gates"],"Completed stage outputs changed")
        return failed

    attempts=pipe.run/"attempts"/stage
    previous=sorted(attempts.glob("[0-9][0-9][0-9][0-9]")) if attempts.exists() else []
    attempt=attempts/f"{len(previous)+1:04d}"
    old=previous[-1] if previous else None
    if old and (old/"request.json").is_file() and not (old/"exit.json").is_file() and (old/".supervisor.lock").exists():
        # Another coordinator may have exited while its independent stage
        # supervisor was still waiting for the child. Join by OS file lock.
        import time
        while not (old/"exit.json").is_file():
            try:
                with split_lock(old/".supervisor.lock"):
                    break
            except OSError:
                time.sleep(2)
    rerun_cal=pipe.run/"calibration_recheck.json"
    if stage=="calibration" and old and (old/"launch.json").exists():
        cal=Path(read(old/"launch.json")["command"][-1])
    else:
        cal=rerun_cal if stage=="calibration" and pipe.base.is_file() else pipe.base
    cmd=pipe.command(stage,cal)
    external=pipe.external.get(stage)
    origin="measured_child"
    pid=None
    if old and (old/"exit.json").is_file() and read(old/"exit.json")["actual_exit_code"]==0:
        # Killed after the child actually exited but before stage proof publication.
        process=old/"exit.json"
        verify_terminal(process,cmd,stage,pipe.split)
    elif external and external.is_file():
        pid=adopt_process(pipe,stage,external)
        process=external
        origin="external_measured_exit"
    else:
        if external and stage in pipe.explicit and not external.is_file():
            raise FileNotFoundError(external)
        if old and not (old/"exit.json").exists():
            # A launch record alone never establishes success. Only the LPIPS
            # operator can validate/reuse its partial chunks under its own OS lock.
            if stage!="lpips":
                raise RuntimeError(f"Unresolved child at {old}: supply an actual terminal receipt before resuming {stage}")
        if old and (old/"exit.json").is_file() and read(old/"exit.json")["actual_exit_code"]!=0 and stage!="lpips":
            failed=read(old/"exit.json")
            need(failed["command"]==cmd and failed["stage"]==stage,"Failed attempt belongs to another command")
            # Only canonical published paths owned by this failed stage can
            # move. Unique exported checkpoints and other splits remain intact.
            archive=old/"partial"
            for i,output in enumerate(pipe.outputs(stage,cmd)):
                if output.exists():
                    need(output.resolve().is_relative_to(ROOT) and not output.is_symlink(),"Unexpected output location")
                    archive.mkdir(exist_ok=True)
                    target=archive/f"{i:02d}_{output.name}"
                    need(not target.exists(),f"Partial backup already exists: {target}")
                    output.rename(target)
        # Preserve historical outputs if an externally launched process is still
        # active, completed without a measured exit, or has left partial files.
        if stage in ("full_fit","full_render"):
            existing=pipe.full/("training.json" if stage=="full_fit" else "render/render.json")
            need(not existing.exists(),f"Existing {stage} requires its measured outer process receipt: {existing}")
        print(f"{utc()} {pipe.split} starting {stage}; logs {attempt}",flush=True)
        for output in pipe.outputs(stage,cmd):
            need(not output.exists(),f"Existing output has no verified terminal record: {output}")
        process=supervised_launch(cmd,attempt,stage,pipe.split)
    artifacts,failed=pipe.check(stage,cmd)
    raw=exit_zero(process)
    proof=dict(stage=stage,split=pipe.split,command=cmd,origin=origin,pid=pid or raw.get("pid"),
               started_utc=raw["started_utc"],finished_utc=raw["finished_utc"],actual_exit_code=0,
               process_receipt=str(process.resolve()),process_sha256=sha(process),artifacts_sha256=artifacts,
               stdout=raw.get("stdout"),stderr=raw.get("stderr"),failed_gates=failed)
    if origin=="external_measured_exit":
        proof["historical_streams_note"]="Outer receipt provides exit and timing; prior console output was not reconstructed."
        proof["command_note"]="Canonical equivalent stage command; command line was not recorded by this external supervisor."
    write(path,proof)
    print(f"{utc()} {pipe.split} verified {stage}; failed gates {failed}",flush=True)
    return failed


def run(args):
    root=ROOT/f"reports/{MIX}_20261118"/args.split/"pipeline"
    with split_lock(root/".lock"):
        started=utc()
        attempts=root/"runs"
        attempts.mkdir(parents=True,exist_ok=True)
        audit=attempts/f"{len(list(attempts.glob('*.json')))+1:04d}.json"
        runinfo=dict(split=args.split,started_utc=started,controller_pid=os.getpid(),runner_sha256=sha(__file__),
                     registered_protocol_sha256=sha(ROOT/"reports/CENTER_MIXTURE_PROTOCOL_zh.md"),status="running")
        write(audit,runinfo)
        stage="previous_split"
        try:
            gates,failed=previous_gate(args.split)
            runinfo["prior_gate_receipts_sha256"]=gates
            if not failed:
                pipe=Pipeline(args.split)
                pipe.external={"full_fit":args.full_fit_process or pipe.full/"fit_process.json",
                               "full_render":args.full_render_process or pipe.full/"render_process.json"}
                pipe.explicit={k for k,v in (("full_fit",args.full_fit_process),("full_render",args.full_render_process)) if v}
                for stage in STAGES:
                    failed=record_stage(pipe,stage)
                    if failed:
                        break
            runinfo.update(status="scientific_stop" if failed else "complete",stage=stage,failed_gates=failed,
                           finished_utc=utc(),pipeline_exit_code=0)
            write(audit,runinfo)
            write(root/"status.json",runinfo)
            print(f"{args.split} {runinfo['status']}: {stage}, {failed}",flush=True)
            return 0
        except BaseException as exc:
            runinfo.update(status="technical_failure",stage=stage,error=f"{type(exc).__name__}: {exc}",
                           finished_utc=utc(),pipeline_exit_code=1)
            write(audit,runinfo)
            write(root/"status.json",runinfo)
            raise


def self_check():
    groups=score_groups("seed1")
    need(len(groups)==12 and len(GUARDS)==10,"Unexpected gate count")
    gs={f"E<{g}":True for g in groups-{"candidate"}}
    gs.update({f"PSNR-{g}>=-0.1":True for g in GUARDS})
    record=dict(stage_gates=dict(gs),stage_passed=21,stage_all_pass=True)
    need(not gate_record(record,gs),"Successful gate failed")
    gs["E<identity"]=False
    try:
        gate_record(record,gs)
    except ValueError:
        pass
    else:
        raise AssertionError("Inconsistent scientific gate accepted")
    record.update(stage_gates=dict(gs),stage_passed=20,stage_all_pass=False)
    need(gate_record(record,gs)==["E<identity"],"Scientific stop lost")
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        # Model a closed score stage with 92 frame-level sufficient statistics
        # and 12 groups, then force a genuine scientific failure on one gate.
        qdir=root/"quality"
        split="seed1"
        images=[f"{i:05d}.png" for i in range(92)]
        pixel_digest="1"*64
        manifest=dict(split=split,method=MIX,png_sha256={g:{name:pixel_digest for name in images} for g in groups|{"gt","thermal"}})
        write(qdir/"inputs.json",manifest)
        def qrow(g):
            return {"regions":{"dark_thermal_structure":{"gradient_abs_error_sum":1 if g=="candidate" else 2,
                       "gradient_samples":10}},"full":{"PSNR":30.}}
        rows={n:{g:qrow(g) for g in groups} for n in images}
        write(qdir/"per_view.json",rows)
        table={g:{"regions":{"dark_thermal_structure":{"gradient_MAE":.1 if g=="candidate" else .2,"gradient_samples":920}},
                  "full":{"PSNR":30.},"frames":92} for g in groups}
        fields={k:True for k in gs}
        write(qdir/"result.json",dict(method=MIX,split=split,inputs_sha256=sha(qdir/"inputs.json"),per_view_sha256=sha(qdir/"per_view.json"),
                                      table=table,stage_gates=fields,stage_passed=21,stage_all_pass=True))
        need(quality(split,qdir)[1]==[],"Realistic quality fixture failed")
        lp=root/"lpips"
        write(lp/"sources.json",dict(schema="center_mixture.lpips.sources.v1",split=split,groups=sorted(groups),frames=92,
              inputs_sha256=sha(qdir/"inputs.json"),stage_result_sha256=sha(qdir/"result.json"),
              protocol_sha256=sha(ROOT/"reports/CENTER_MIXTURE_PROTOCOL_zh.md")))
        src_sha=sha(lp/"sources.json")
        chunk_hash={}
        scores={g:{"vgg":.5,"alex":.25} for g in groups}
        for i in range(0,92,8):
            path=lp/f"frames_{i:03d}.json"
            rows={n:dict(gt_sha256=pixel_digest,groups={g:dict(render_sha256=pixel_digest,scores=scores[g]) for g in groups})
                  for n in images[i:i+8]}
            write(path,dict(sources_sha256=src_sha,rows=rows))
            chunk_hash[path.name]=sha(path)
        write(lp/"result.json",dict(frames=92,sources_sha256=src_sha,chunks_sha256=chunk_hash,table=scores,
                                     stage_gates={f"VGG<={g}":True for g in GUARDS},stage_passed=10,stage_all_pass=True))
        need(perception(split,lp)[1]==[],"Realistic LPIPS fixture failed")
        entry=root/"fixture.py"
        entry.write_text("import os,sys\nprint(os.getpid())\nprint('fixture-stderr',file=sys.stderr)\n",encoding="utf8")
        cmd=[sys.executable,"-B",str(entry)]
        rec=launch(cmd,root/"ok","fixture","fixture")
        r=verify_terminal(rec,cmd,"fixture","fixture")
        need(int(Path(r["stdout"]).read_text().strip())==r["pid"] and "fixture-stderr" in Path(r["stderr"]).read_text(),"Process streams not bound")
        class RecoveryFixture:
            split="seed1"
            run=root/"pipeline"
            base=root/"unused_calibration.json"
            external={}
            def command(self,stage,cal):
                return cmd
            def check(self,stage,command):
                return quality(self.split,qdir)
        fixture=RecoveryFixture()
        # Simulate a controller loss *after* the measured child exited. Neither
        # this recovery nor a subsequent restart may launch a second child.
        target=fixture.run/"attempts/quality/0001"
        launch(cmd,target,"quality","seed1")
        first=read(target/"exit.json")
        need(not record_stage(fixture,"quality") and not record_stage(fixture,"quality"),"Interrupted stage did not recover")
        need(read(fixture.run/"quality.json")["pid"]==first["pid"] and not (target.parent/"0002").exists(),"A completed child was rerun")
        accepted=read(fixture.run/"quality.json")
        accepted["artifacts_sha256"][str(qdir/"inputs.json")]="0"*64
        write(fixture.run/"quality.json",accepted)
        try:
            record_stage(fixture,"quality")
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered recovery proof was accepted")
        entry.write_text("raise SystemExit(7)\n",encoding="utf8")
        try:
            launch(cmd,root/"failure","fixture","fixture")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Real nonzero exit was hidden")
        need(read(root/"failure/exit.json")["actual_exit_code"]==7,"Wrong failure evidence")
    print("Synthetic 92-frame quality/LPIPS receipts, scientific stop, measured PID/streams, hash binding and nonzero exit checks passed.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",choices=("seed1","official"))
    mode.add_argument("--self-check",action="store_true")
    mode.add_argument("--supervise",type=Path,help=argparse.SUPPRESS)
    cli.add_argument("--full-fit-process",type=Path)
    cli.add_argument("--full-render-process",type=Path)
    args=cli.parse_args()
    if args.self_check:
        self_check()
    elif args.supervise:
        supervise(args.supervise)
    else:
        raise SystemExit(run(args))
