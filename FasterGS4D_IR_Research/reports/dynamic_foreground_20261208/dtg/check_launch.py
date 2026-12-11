"""Verify the seed-1 launch chain before the subprocess boundary; starts no optimizer."""
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from independent import HERE,Independent,dtg,digest,original_child_is_live,save_json


class Inspected(Exception):
    pass


def main():
    x=Independent()
    x.prepare()
    x.recover_interrupted()
    with subprocess.Popen([sys.executable,"-c","import sys; sys.stdin.read()"],stdin=subprocess.PIPE) as child:
        identity=dict(pid=child.pid,started_utc=dtg.utc())
        assert original_child_is_live(identity)
        child.communicate(b"")
    assert not original_child_is_live(identity)
    snapshots=[]
    def before_run(logs,argv,env):
        assert logs.is_relative_to(x.out) and x.seed_binding.as_posix() in [Path(token).as_posix() for token in argv]
        assert Path(argv[argv.index("--model_path")+1]).resolve()==(x.out/"training").resolve()
        assert argv[argv.index("--expname")+1]=="Bacon_matched_dtg_s1"
        assert env["DTG_SEED_CONTRACT"]==str(x.seed_contract)
        assert Path(env["DTG_SEED_RECEIPT"]).is_relative_to(x.report)
        item=snapshots[-1]
        assert item["command"]==argv and item["seed"]==1 and item["seed_contract_sha256"]==digest(x.seed_contract)
        assert item["sources"][str(x.seed_binding)]==digest(x.seed_binding)
        raise Inspected
    with patch.object(dtg,"save",lambda path,value:snapshots.append(value)),patch.object(dtg,"run_native",before_run):
        try:
            dtg.train(x)
        except Inspected:
            pass
        else:
            raise RuntimeError("Expected a fresh launch inspection before training")
    save_json(HERE/"launch_check.json",dict(scene=x.scene,seed=x.seed,inspection="Captured immediately before subprocess creation",
             optimizer_processes_started=0,contract_sha256=digest(x.seed_contract),command=snapshots[0]["command"],
             patch_count=len(snapshots),model_and_rng_directories_are_isolated=True,
             fresh_recovery_path_checked=True,live_and_exited_native_pid_checked=True))
    print("Independent launch chain checked without starting training")


if __name__=="__main__":
    main()
