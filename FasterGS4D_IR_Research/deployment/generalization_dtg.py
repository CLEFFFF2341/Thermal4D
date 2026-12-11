"""Run the registered 30k native DTG recipe on a separate official scene."""
import argparse
import ctypes
import math
import os
from pathlib import Path
import re
import shutil
import sys

# The process-receipt module also sets BLAS limits for CPU refinement. Native DTG
# uses its own Torch thread settings through deployment/run.py.
THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
original_threads = {key:os.environ.get(key) for key in THREAD_KEYS}
from run_center_mixture_split import ROOT, hashes, launch, read, sha, split_lock, verify_terminal, write
for key, value in original_threads.items():
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value

DTG = ROOT.parent / "DTG"
sys.path.insert(0, str(DTG))
from utils.python_config import load_python_config

STAGES = ("train", "render", "metrics")
MODEL_FILES = ("chkpnt30000.pth", "point_cloud/iteration_30000/point_cloud.ply",
               "point_cloud/iteration_30000/deformation.pth", "cfg_args", "input.ply", "runtime.json")

def verified_artifact_loss(previous):
    """Allow recovery after a zero process exit only when archived endpoint bytes prove loss."""
    evidence = previous / "artifact_loss.json"
    if not evidence.is_file():
        return False
    proof = read(evidence)
    train = read(previous / "train.json")
    assert proof["train_receipt_sha256"] == sha(previous / "train.json")
    assert train["exit_sha256"] == sha(previous / "process/train/exit.json")
    files = proof["corrupted_output"]
    assert files
    for original, entry in files.items():
        assert train["model_sha256"][original] == entry["expected_sha256"]
        assert sha(entry["preserved_path"]) == entry["observed_sha256"] != entry["expected_sha256"]
    return True


def inputs(scene, source):
    if not scene.isalnum():
        raise ValueError(f"Invalid scene name: {scene}")
    configs = list((DTG / "arguments").glob(f"*/{scene}.py"))
    if len(configs) != 1 or configs[0].stem.lower() == "default":
        raise ValueError(f"Expected one published config for {scene}")
    config = configs[0]
    settings = load_python_config(config)
    assert settings["OptimizationParams"]["iterations"] == 30000
    assert settings["OptimizationParams"]["batch_size"] == 4
    rgb, thermal = [read(source / sensor / "dataset.json") for sensor in ("rgb", "thermal")]
    views = {}
    for key in ("train_ids", "val_ids"):
        # The native loader filters dataset['ids'] by split membership and preserves that order.
        rows = []
        for data in (rgb, thermal):
            selected = set(data[key])
            order = [i for i in data["ids"] if i in selected]
            assert len(order) == len(data[key]) == len(selected) and order
            rows.append(order)
        assert len(rows[0]) == len(rows[1])
        views[key] = len(rows[0])
    assert not set(rgb["train_ids"]) & set(rgb["val_ids"])
    assert not set(thermal["train_ids"]) & set(thermal["val_ids"])
    script_paths = [DTG / name for name in ("deployment/run.py", "train.py", "render.py", "metrics.py",
                    "scene/gaussian_model.py", "scene/deformation.py", "gaussian_renderer/__init__.py",
                    "scene/hyper_loader.py", "scene/dataset_readers.py", "utils/python_config.py")]
    dataset_paths = [source / sensor / name for sensor in ("rgb", "thermal") for name in
                     ("dataset.json", "metadata.json", "scene.json")]
    receipt = source / "download_manifest.json"
    if receipt.exists():
        dataset_paths.append(receipt)
    extensions = [p for module in ("diff_gaussian_rasterization", "simple_knn")
                  for p in (DTG / ".runtime/packages" / module).glob("*.pyd")]
    if len(extensions) != 2:
        raise ValueError("Missing the native CUDA extensions used for the DTG reproduction")
    fingerprint = hashes([*script_paths, *dataset_paths, *extensions, config, config.parent / "default.py",
                         Path(__file__).with_name("generalization_dtg_train.py"), Path(__file__).with_name("dtg_ply_stream.py"),
                         Path(__file__).with_name("dtg_knn_arrays.py"),Path(__file__).with_name("dtg_finite_probe.py")])
    return config, settings, views, fingerprint


def run(scene, source, through, resume_step=None, resume_receipts=None, cpu_affinity=None,
        diagnose_finite=False, extra_checkpoints=()):
    if cpu_affinity:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p,ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),int(cpu_affinity,0)):
            raise ctypes.WinError(ctypes.get_last_error())
    config, settings, views, fingerprint = inputs(scene, source)
    model = ROOT / "output/generalization_20261124" / scene / "dtg"
    evidence = ROOT / "reports/generalization_20261124" / scene / "dtg"
    evidence.mkdir(parents=True, exist_ok=True)
    args = {
        "train": [str(Path(__file__).with_name("generalization_dtg_train.py")), "-s", str(source),
                  "--configs", str(config), "--model_path", str(model),
                  "--expname", f"{scene}_dtg_30k_s0", "-r", "2", "--save_iterations", "7000", "15000",
                  "20000", "25000", "30000", "--checkpoint_iterations",
                  *map(str, sorted(set(range(2500,30001,2500)) | set(extra_checkpoints)))],
        "render": ["render.py", "--model_path", str(model), "--configs", str(config), "--iteration", "30000",
                   "--skip_train", "--skip_video"],
        "metrics": ["metrics.py", "--model_paths", str(model)],
    }
    run_info = dict(scene=scene, source=str(source), method="DTG", source_sha256=fingerprint,
                    config=str(config), effective_config=settings, views=views, resolution_divisor=2,
                    effective_seed=0, model=str(model), native_args=args, cpu_affinity_mask=cpu_affinity,
                    diagnose_finite=diagnose_finite)
    if resume_step is not None:
        if not resume_receipts or not 0 < resume_step < 30000:
            raise ValueError("Resume requires the failed run evidence and a retained intermediate checkpoint")
        previous = resume_receipts.resolve()
        if previous.parent != evidence.parent or previous == evidence:
            raise ValueError("Predecessor evidence must be an archived attempt in the same scene")
        old = read(previous/"protocol.json")
        terminal = read(previous/"process/train/exit.json")
        if (terminal["actual_exit_code"] == 0 and not verified_artifact_loss(previous)) or any(old[key]!=run_info[key] for key in
                ("scene","source","config","effective_config","views","resolution_divisor","effective_seed","model")):
            raise ValueError("Resume checkpoint does not belong to the failed native run")
        wrapper = str(Path(__file__).with_name("generalization_dtg_train.py").resolve())
        helpers = {str(Path(__file__).with_name(name).resolve()) for name in ("dtg_ply_stream.py","dtg_knn_arrays.py","dtg_finite_probe.py")}
        for name, signature in old["source_sha256"].items():
            if name != wrapper and name not in helpers and fingerprint[name]!=signature:
                raise ValueError(f"Upstream native code, data, extension, or config changed: {name}")
        trace = previous/"process/train/stderr.log"
        assert sha(trace) == terminal["streams_sha256"][terminal["stderr"]]
        matches = re.findall(rf"\b{resume_step}/30000\b[^\r\n]*?point=(\d+)",trace.read_text(encoding="utf8",errors="replace"))
        if matches:
            os.environ["DTG_RESUME_PRE_DENSIFY_POINTS"]=matches[0]
        checkpoint = model/f"chkpnt{resume_step}.pth"
        args["train"].extend(["--start_checkpoint",str(checkpoint)])
        run_info["recovery"]=dict(step=resume_step, source_attempt=str(previous),
                                  sources_sha256=hashes([checkpoint,checkpoint.with_suffix(".rng.pt"),
                                                        previous/"protocol.json",previous/"process/train/exit.json"]))
    spec = evidence / "protocol.json"
    if spec.exists() and read(spec) != run_info:
        raise ValueError("The original input binding or commands have changed")
    if not spec.exists():
        write(spec, run_info)
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONFAULTHANDLER"] = "1"
    os.environ["DTG_DIAGNOSE_FINITE"] = "1" if diagnose_finite else "0"
    for stage in STAGES[:STAGES.index(through)+1]:
        cmd = [sys.executable, "-B", str(DTG / "deployment/run.py"), *args[stage]]
        proc = evidence / "process" / stage
        result_path = evidence / f"{stage}.json"
        if not (proc / "exit.json").exists():
            if stage == "train" and model.exists() and resume_step is None:
                raise FileExistsError(f"No terminal train receipt for existing {model}")
            if stage == "render":
                assert read(evidence/"train.json")["model_sha256"] == hashes([model/name for name in MODEL_FILES])
            print(f"{scene}: launching {stage}", flush=True)
            launch(cmd, proc, stage, scene)
        ex = verify_terminal(proc / "exit.json", cmd, stage, scene)
        info = dict(stage=stage, pid=ex["pid"], protocol_sha256=sha(spec), exit_sha256=sha(proc/"exit.json"))
        if stage == "train":
            files = [model/name for name in MODEL_FILES]
            info.update(model_sha256=hashes(files), runtime=read(model/"runtime.json"))
            if (source/"rgb/points3D.ply").is_file():
                assert sha(model/"input.ply") == sha(source/"rgb/points3D.ply")
        elif stage == "render":
            names = [f"{i:05d}.png" for i in range(views["val_ids"])]
            folders = {}
            for modality in ("rgb", "thermal"):
                for kind in ("renders", "gt"):
                    folder = model / f"test/ours_30000/test_{modality}" / kind
                    if sorted(p.name for p in folder.glob("*.png")) != names:
                        raise ValueError(f"Incomplete official render: {folder}")
                    folders[f"{modality}_{kind}"] = {name:sha(folder/name) for name in names}
            info.update(frames=views["val_ids"], png_sha256=folders)
        else:
            filenames = [f"{name}_{sensor}.json" for name in ("results","per_view") for sensor in ("rgb","thermal")]
            for name in filenames:
                path = model/name
                if (evidence/name).exists() and sha(evidence/name) != sha(path):
                    raise ValueError(f"Changed official score output {path}")
                shutil.copyfile(path, evidence/name)
            summary = {s:read(model/f"results_{s}.json")["ours_30000"] for s in ("rgb","thermal")}
            assert all(math.isfinite(v) for m in summary.values() for v in m.values())
            info.update(table=summary, official_score_sha256=hashes([evidence/name for name in filenames]))
        if result_path.exists() and read(result_path) != info:
            raise ValueError(f"Recorded stage output changed: {stage}")
        if not result_path.exists():
            write(result_path, info)
        print(f"{scene}: {stage} complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", required=True)
    cli.add_argument("--source", type=Path, help="Official scene root containing rgb/ and thermal/")
    cli.add_argument("--through", choices=STAGES, default="metrics")
    cli.add_argument("--resume-step", type=int)
    cli.add_argument("--resume-receipts", type=Path)
    cli.add_argument("--cpu-affinity", help="Optional Windows process mask inherited by native workers")
    cli.add_argument("--diagnose-finite", action="store_true")
    cli.add_argument("--extra-checkpoints", type=int,nargs="*",default=[])
    a = cli.parse_args()
    origin = (a.source or ROOT.parent / "dataset/dtg" / a.scene).resolve()
    with split_lock(ROOT/f".runtime/generalization_dtg_{a.scene}.lock"):
        run(a.scene, origin, a.through, a.resume_step, a.resume_receipts, a.cpu_affinity,
            a.diagnose_finite,a.extra_checkpoints)
