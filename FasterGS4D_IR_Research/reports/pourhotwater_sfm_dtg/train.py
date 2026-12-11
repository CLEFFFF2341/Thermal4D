"""Train the native 30k DTG recipe from the camera and cloud selected for the Faster RGB baseline."""
import argparse
import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOY = ROOT / "deployment"
sys.path.insert(0, str(DEPLOY))
from generalization_faster import digest, read, save
from generalization_dtg import inputs
from run_center_mixture_split import split_lock

MODEL = ROOT / "output/pourhotwater_sfm_dtg/base"
ARCHIVE = ROOT / "artifacts/pourhotwater_sfm_dtg/base"


def utc():
    return datetime.now(timezone.utc).isoformat()


def execute(resume, diagnose, recompute, isolate_knn, checkpoint_interval, cpu_mask, raster_adjoint=None):
    package = read(ROOT / "reports/pourhotwater_rgb_repair/dtg_dataset_sparse.json")
    data = Path(package["dataset"])
    command = package["original_dtg_options_with_new_paths_fresh_start"].copy()
    command[command.index("--model_path") + 1] = str(MODEL)
    config, settings, views, sources = inputs("PourHotWater", data)
    selected = read(ROOT / "reports/pourhotwater_rgb_repair/selection.json")
    chosen = selected["candidates"][selected["selected"]]
    assert package["variant"] == "sparse" and package["points"] == 6851
    assert package["source_alignment_sha256"] == chosen["cameras_sha256"]
    assert all(digest(data/band/"points3D.ply") == chosen["initial_points_sha256"] for band in ("rgb","thermal"))
    assert views == {"train_ids": 808, "val_ids": 808} and str(config) in command
    assert "--start_checkpoint" not in command
    attempts = len(list((HERE/"process").glob("attempt_*/launch.json")))
    if (HERE/"train.json").is_file():
        raise FileExistsError("Completed 30k training already recorded")
    if resume is None and (MODEL.exists() or attempts):
        raise FileExistsError("A prior run exists; use its verified full checkpoint to resume")
    if resume is not None:
        checkpoint = MODEL/f"chkpnt{resume}.pth"
        sidecar = checkpoint.with_suffix(".rng.pt")
        if not checkpoint.is_file() or not sidecar.is_file() or not 0 < resume < 30000:
            raise ValueError("Resume needs a complete native checkpoint and its RNG sidecar")
        first = read(HERE/"process/attempt_01/launch.json")
        assert first["camera_sha256"] == chosen["cameras_sha256"] and first["cloud_sha256"] == chosen["initial_points_sha256"]
        assert first["effective_config"] == settings
        for path, signature in sources.items():
            assert first["sources"][path] == signature
        command += ["--start_checkpoint", str(checkpoint)]
    if recompute:
        remat = HERE/"memory_code/remat.py"
        sources[str(remat)] = digest(remat)
        command.insert(command.index(str(DEPLOY/"generalization_dtg_train.py")), str(remat))
    if isolate_knn:
        entry = HERE/"knn_entry.py"
        sources.update({str(p):digest(p) for p in (entry,HERE/"knn_isolated.py")})
        command.insert(command.index(str(ROOT.parent/"DTG/deployment/run.py"))+1, str(entry))
    if raster_adjoint is not None:
        binary = raster_adjoint.resolve(strict=True)
        entry = HERE/"backward_entry.py"
        sources.update({str(p):digest(p) for p in (entry, binary)})
        at = command.index(str(ROOT.parent/"DTG/deployment/run.py"))+1
        command[at:at] = [str(entry), str(binary)]
    if checkpoint_interval:
        if checkpoint_interval <= 0 or 2500 % checkpoint_interval:
            raise ValueError("Additional checkpoint interval must divide 2500")
        at = command.index("--checkpoint_iterations")+1
        end = at
        while end < len(command) and command[end].isdigit():
            end += 1
        steps = set(map(int,command[at:end])) | set(range((resume or 0)+checkpoint_interval,30001,checkpoint_interval))
        command[at:end] = list(map(str,sorted(steps)))
    if cpu_mask:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), int(cpu_mask,0)):
            raise ctypes.WinError(ctypes.get_last_error())
    folder = HERE/"process"/f"attempt_{attempts+1:02d}"
    logs = MODEL.parent/"logs"/folder.name
    logs.mkdir(parents=True, exist_ok=True)
    sources[str(Path(__file__).resolve())] = digest(Path(__file__))
    git_head = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    launch = dict(command=command, sources=sources, repository_commit=git_head, camera_sha256=chosen["cameras_sha256"],
                  cloud_sha256=chosen["initial_points_sha256"], effective_config=settings, resume_step=resume,
                  diagnose_finite=diagnose, recompute_deformation=recompute, isolated_knn=isolate_knn,
                  checkpoint_interval=checkpoint_interval or 2500, cpu_affinity=cpu_mask,
                  raster_adjoint=str(binary) if raster_adjoint is not None else None,
                  started_utc=utc(), model=str(MODEL), logs=str(logs))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1",
               DTG_DIAGNOSE_FINITE="1" if diagnose else "0")
    with (logs/"stdout.log").open("xb") as out, (logs/"stderr.log").open("xb") as err:
        start = time.monotonic()
        job = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        save(folder/"launch.json", dict(launch, pid=job.pid))
        code = job.wait()
        elapsed = time.monotonic()-start
    save(folder/"exit.json", dict(return_code=code, seconds=elapsed, finished_utc=utc(),
                                  stdout_sha256=digest(logs/"stdout.log"), stderr_sha256=digest(logs/"stderr.log")))
    if code:
        raise RuntimeError(f"Native DTG exited {code}; inspect {logs}")
    runtime = read(MODEL/"runtime.json")
    assert digest(MODEL/"input.ply") == chosen["initial_points_sha256"]
    assert (MODEL/"chkpnt30000.pth").is_file() and (MODEL/"chkpnt30000.rng.pt").is_file()
    names = ["cfg_args", "point_cloud/iteration_30000/point_cloud.ply", "point_cloud/iteration_30000/deformation.pth"]
    signatures = {}
    for name in names:
        source, dest = MODEL/name, ARCHIVE/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.hardlink_to(source)
        signatures[name] = digest(source)
        assert digest(dest) == signatures[name]
    assert all(digest(Path(p)) == h for p,h in sources.items())
    all_seconds = sum(read(p)["seconds"] for p in (HERE/"process").glob("attempt_*/exit.json"))
    save(HERE/"train.json", dict(iterations=30000, seed=0, status="complete", method="DTG", train_frames=808,
                                 test_frames=808, corrected_camera_sha256=chosen["cameras_sha256"],
                                 initial_ply_sha256=chosen["initial_points_sha256"], archive=str(ARCHIVE),
                                 files=signatures, seconds_including_preload_and_save=runtime["wall_seconds_including_loading"],
                                 all_attempts_seconds=all_seconds, runtime=runtime, full_checkpoint_sha256=digest(MODEL/"chkpnt30000.pth"),
                                 rng_sidecar_sha256=digest(MODEL/"chkpnt30000.rng.pt"), attempts=attempts+1))
    print(f"Archived 30,000-step DTG model at {ARCHIVE}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-step", type=int)
    parser.add_argument("--diagnose-finite", action="store_true")
    parser.add_argument("--recompute-deformation", action="store_true",
                        help="Recompute native deformation activations in backward to fit the 4090")
    parser.add_argument("--isolate-knn", action="store_true",
                        help="Run the same Open3D neighbor query in a separate CPU process")
    parser.add_argument("--checkpoint-interval", type=int, help="Optional additional full-state checkpoint interval")
    parser.add_argument("--cpu-mask", help="Optional Windows processor affinity inherited by native DTG and KNN workers")
    parser.add_argument("--raster-adjoint", type=Path, help="Separate numerical backward extension; keeps the installed DTG forward")
    opts = parser.parse_args()
    with split_lock(ROOT/".runtime/pourhotwater_sfm_dtg_train.lock"):
        execute(opts.resume_step, opts.diagnose_finite, opts.recompute_deformation, opts.isolate_knn,
                opts.checkpoint_interval, opts.cpu_mask, opts.raster_adjoint)
