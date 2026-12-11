"""Prepare, train, resume or evaluate the isolated second-seed Bacon DTG control."""
import argparse
import ast
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/"native"))
from reports.dtg_cross_scene import dtg
from seed_cloud import digest, save_json


def original_child_is_live(record):
    """Compare the saved child PID and creation time with the operating system, without psutil."""
    pid=int(record["pid"])
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            error=ctypes.get_last_error()
            if error in (87,1168):
                return False
            raise OSError(error, f"Cannot inspect DTG training PID {pid}")
        try:
            exit_code=wintypes.DWORD()
            stamps=[wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(exit_code)):
                raise ctypes.WinError(ctypes.get_last_error())
            if exit_code.value!=259:
                return False
            if not kernel.GetProcessTimes(handle,*[ctypes.byref(s) for s in stamps]):
                raise ctypes.WinError(ctypes.get_last_error())
            created=((stamps[0].dwHighDateTime<<32)+stamps[0].dwLowDateTime)/1e7-11644473600
            observed=datetime.fromisoformat(record["started_utc"]).timestamp()
            return abs(created-observed)<15
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return False
    return True


class Independent(dtg.Experiment):
    def __init__(self):
        super().__init__("Bacon")
        self.seed=1
        self.seed_binding=HERE/"bind_seed.py"
        rel=Path("dynamic_foreground_20261208/dtg/Bacon/seed1")
        self.art=ROOT/"artifacts"/rel
        self.out=ROOT/"output"/rel
        self.report=ROOT/"reports"/rel
        self.seed_contract=self.report/"contract.json"

    def prepare(self):
        from bind_seed import seed_all
        original=dtg.HERE/self.scene/"dtg/train.json"
        previous=json.loads(original.read_bytes())
        initial_launch=json.loads((original.parent/"attempts/001/launch.json").read_bytes())
        # Verify all the archived upstream code, datasets, compiled CUDA forward/backward and KNN
        # inputs. The independent launcher has a new seed binding; the baseline data stays read-only.
        for source,sha in previous["source_sha256"].items():
            if Path(source).resolve()!=Path(dtg.__file__).resolve():
                assert digest(Path(source))==sha,source
        upstream=dtg.NATIVE/"utils/general_utils.py"
        train_script=dtg.NATIVE/"train.py"
        tree=ast.parse(train_script.read_bytes())
        order=[(node.lineno,node.func.id,[ast.unparse(v) for v in node.args]) for node in ast.walk(tree)
                 if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ("setup_seed","safe_state")]
        assert [k[1:] for k in sorted(order)]==[("setup_seed",["6666"]),("safe_state",["args.quiet"])]
        seen=seed_all(0,include_cuda=False)
        bound=seed_all(1,include_cuda=False)
        assert all(seen[k]!=bound[k] for k in ("python","numpy","torch_cpu"))
        payload=dict(scene=self.scene,seed=self.seed,stage="base",iterations=30000,checkpoint_interval=500,
             matched_effective_config=initial_launch["effective_config"],
             native_config_sha256=digest(self.config),native_config=str(self.config),geometry_sha256=digest(self.geometry),
             **self.hashes,previous_seed0_train_receipt_sha256=digest(original),native_seed_setup_calls=sorted(order),
             native_train_sha256=digest(train_script),upstream_seed_function_file_sha256=digest(upstream),
             seed_binding_sha256=digest(self.seed_binding),launcher_sha256=digest(Path(dtg.__file__)),
             independent_driver_sha256=digest(Path(__file__)),cpu_initial_rng_sha256=bound,
             training_directory=str((self.out/"training").resolve()),artifact_directory=str(self.art.resolve()),
             independent_report_directory=str(self.report.resolve()),native_model_optimization_sources_checked=
             len(previous["source_sha256"])-1,baseline_seed0_directory=str((dtg.HERE/self.scene/"dtg").resolve()),
             checkpoint_binding="All full RNG sidecars are stamped with this contract hash and seed, checked before recovery and final export.")
        # JSON turns tuples in the source-order evidence into lists.
        payload=json.loads(json.dumps(payload))
        if self.seed_contract.exists() and json.loads(self.seed_contract.read_bytes())==payload:
            return payload
        if (self.report/"attempts").exists() or (self.out/"training").exists():
            raise ValueError("An active or previous seed run has a different contract")
        else:
            save_json(self.seed_contract,payload)
        return payload

    def recover_interrupted(self):
        """Record timing bounds if the supervisor died before publishing the native exit receipt."""
        for path in sorted((self.report/"attempts").glob("*/launch.json")):
            if path.with_name("exit.json").exists():
                continue
            attempt=path.parent.name
            launch=json.loads(path.read_bytes())
            assert launch["seed"]==1 and launch["seed_contract_sha256"]==digest(self.seed_contract)
            logs=self.out/"attempts"/attempt
            process=logs/"process.json"
            if process.exists():
                identity=json.loads(process.read_bytes())
                if original_child_is_live(identity):
                    raise RuntimeError(f"Independent DTG process {identity['pid']} is still running; its checkpoints remain live")
            start=datetime.fromisoformat(launch["started_utc"]).timestamp()
            now=time.time()
            observed=max([start]+[p.stat().st_mtime for p in logs.glob("*") if p.is_file()])
            low=max(0.,min(now,observed)-start)
            high=max(low,now-start)
            save_json(path.with_name("exit.json"),dict(exit=None,interrupted=True,seconds=low,seconds_bounds=[low,high],
                 finished_utc=None,reconciled=datetime.now(timezone.utc).isoformat(),
                 duration_basis="Lower bound from the final seen attempt log write; upper bound at reconciliation. No exit was observed."))


def score(x):
    from reports.dynamic_foreground_20261208.evaluation.evaluate import load_references,score_scene,summarize,json_safe
    weights=x.endpoint("base")
    r=json.loads((x.report/"render-base.json").read_bytes())
    archive=x.art/"base/test_rgb.zip"
    assert r["model_files"]==weights["files"] and r["archives"]["test_rgb.zip"]==digest(archive)
    assert weights["seed"]==1 and weights["seed_contract_sha256"]==digest(x.seed_contract)
    test,refs,data,hashes,provenance=load_references(x.scene,False)
    assert r["camera_checks"]["verified_views"]==len(test)+len(x.manifest["train"])
    results,=score_scene([dict(stage="base",archive=archive)],test,refs,data,hashes)
    groups={s:summarize([r for r in results if s=="all" or r["camera"]==s]) for s in ("all","left","right")}
    path=x.report/"evaluated_frames.json.gz"
    path.write_bytes(gzip.compress(json.dumps(json_safe(results),separators=(",",":")).encode(),mtime=0))
    save_json(x.report/"metrics.json",json_safe(dict(scene=x.scene,seed=1,stage="base",method="original_DTG",
         reference_seed=0,frames=len(results),groups=groups,provenance=provenance,
         test_archive_sha256=digest(archive),evaluated_frames_sha256=digest(path),contract_sha256=digest(x.seed_contract))))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["prepare","train","render","score","run"])
    args=cli.parse_args()
    x=Independent()
    x.prepare()
    if args.stage!="prepare":
        with dtg.split_lock(x.out/"independent.lock"):
            if args.stage in ("train","run"):
                x.recover_interrupted()
                dtg.train(x)
            if args.stage in ("render","run"):
                dtg.render(x,"base")
            if args.stage in ("score","run"):
                score(x)
