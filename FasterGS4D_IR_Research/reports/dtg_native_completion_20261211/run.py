"""Run the six missing native DTG base controls in series on the shared GPU."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import errno
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from reports.dtg_cross_scene import dtg
from reports.dynamic_foreground_20261208.dtg.independent import original_child_is_live
from generalization_dtg import inputs

SCENES = ("DeliverIcePacks", "HairDryer", "Hotwind", "IroningClothes", "LightTheCandles", "WhiteFoamCovers")
WORK = ROOT / ".runtime/dtg_native_completion_20261211"


def preflight():
    audits = dtg.read(dtg.HERE / "native_inputs/summary.json")["receipts"]
    frozen = dtg.read(ROOT / "reports/dynamic_foreground_20261208/windows/transfer_inventory.json")
    assert [r["scene"] for r in frozen["scenes"]] == list(SCENES)
    rows = []
    for scene, ref in zip(SCENES, frozen["scenes"], strict=True):
        run = dtg.Experiment(scene)
        audit_path = dtg.HERE / "native_inputs" / f"{scene}.json"
        assert dtg.digest(audit_path) == audits[scene]
        audit = dtg.read(audit_path)
        config, settings, views, _ = inputs(scene, run.source)
        assert dtg.digest(run.geometry) == ref["geometry_sha256"] == audit["geometry_receipt_sha256"]
        assert run.hashes["points_sha256"] == audit["points_sha256"] == ref["points_sha256"]
        assert run.hashes["alignment_sha256"] == audit["alignment_sha256"] == ref["cameras_sha256"]
        assert audit["status"] == "verified" and audit["initial_xyz_and_rgb_identical"]
        assert audit["maximum_supervision_pixel_difference"] == 0 and (audit["width"], audit["height"]) == (320, 240)
        assert views["val_ids"] == ref["official_test_frames"] == audit["splits"]["test"]["frames"]
        assert views["train_ids"] == settings["ModelHiddenParams"]["total_num_frames"] == audit["splits"]["train"]["frames"]
        assert settings["OptimizationParams"]["iterations"] == 30000 and settings["OptimizationParams"]["batch_size"] == 4
        rows.append(dict(scene=scene, geometry_sha256=dtg.digest(run.geometry), **run.hashes,
                         config=str(config.relative_to(dtg.NATIVE)), config_sha256=dtg.digest(config),
                         train_frames=views["train_ids"], test_frames=views["val_ids"], native_input_audit_sha256=audits[scene]))
    return dict(scenes=rows, method="original DTG", seed=0, iterations=30000, resolution=[320,240],
                stage="base", total_test_frames=sum(row["test_frames"] for row in rows),
                frozen_transfer_inventory_sha256=dtg.digest(ROOT / "reports/dynamic_foreground_20261208/windows/transfer_inventory.json"))


def reconcile_orphan(run):
    # The native child may briefly outlive its launcher after an interruption.
    for launch in sorted((run.report / "attempts").glob("*/launch.json")):
        exit_file = launch.with_name("exit.json")
        if exit_file.exists():
            continue
        logs = run.out / "attempts" / launch.parent.name
        process = logs / "process.json"
        if process.is_file():
            identity = dtg.read(process)
            while original_child_is_live(identity):
                time.sleep(15)
        started = datetime.fromisoformat(dtg.read(launch)["started_utc"]).timestamp()
        observed = max([started] + [p.stat().st_mtime for p in logs.glob("*") if p.is_file()])
        now = time.time()
        low = max(0., min(observed,now)-started)
        dtg.save(exit_file, dict(exit=None, interrupted=True, seconds=low, seconds_bounds=[low,max(low,now-started)],
                 finished_utc=None, reconciled_utc=datetime.now(timezone.utc).isoformat(),
                 timing_basis="Lower bound from last durable native log. Unobserved exit before reconciliation."))


def stage(scene, action):
    run = dtg.Experiment(scene)
    lock = ROOT / ".runtime/dtg_cross_scene" / scene / f"dtg-{action}.lock"
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(dtg.split_lock(lock))
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(10)
        if action == "train":
            reconcile_orphan(run)
            dtg.train(run)
        else:
            dtg.render(run,"base")


def run_stage(scene, action):
    script = HERE / ("score.py" if action == "score" else "run.py")
    args = [scene] if action == "score" else ["--stage",action,scene]
    command = [sys.executable,"-B","-X","utf8","-X","faulthandler","-u",str(script),*args]
    attempt_dir = dtg.HERE / scene / "dtg/attempts"
    native_windows_exits = {0xC0000005, 0xC000001D}
    for trial in range(3):
        previous = set(attempt_dir.glob("*/exit.json"))
        print(f"{datetime.now().isoformat(timespec='seconds')}  {scene}  {action}",flush=True)
        completed = subprocess.run(command,cwd=ROOT)
        if completed.returncode == 0:
            return
        codes = {completed.returncode & 0xFFFFFFFF}
        if action == "train":
            for exit_file in set(attempt_dir.glob("*/exit.json"))-previous:
                code = dtg.read(exit_file)["exit"]
                if isinstance(code,int):
                    codes.add(code & 0xFFFFFFFF)
        if trial == 2 or codes.isdisjoint(native_windows_exits):
            completed.check_returncode()
        print(f"{scene} {action} encountered Windows native exit {sorted(codes)}; reopening the verified stage",flush=True)
        time.sleep(10)


def queue():
    assert dtg.read(HERE / "inputs.json") == preflight()
    with dtg.split_lock(WORK / "queue.lock"):
        for scene in SCENES:
            for action in ("train","render-base","score"):
                run_stage(scene,action)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight",action="store_true")
    modes.add_argument("--queue",action="store_true")
    modes.add_argument("--stage",choices=("train","render-base"))
    cli.add_argument("scene",nargs="?",choices=SCENES)
    args = cli.parse_args()
    if args.stage:
        if not args.scene:
            cli.error("--stage requires a scene")
        stage(args.scene,args.stage)
    elif args.preflight:
        dtg.save(HERE / "inputs.json",preflight())
    else:
        queue()
