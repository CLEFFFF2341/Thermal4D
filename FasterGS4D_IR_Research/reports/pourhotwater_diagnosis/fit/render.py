"""Render the 808 official training views with frozen native PourHotWater checkpoints."""
import argparse
import ctypes
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import ALIGNED, Run, digest, read
from run_center_mixture_split import launch, verify_terminal

JOB = Run("PourHotWater")
OUTPUT = ROOT / "output/pourhotwater_diagnosis/fit"
DTG = ROOT.parent / "DTG"


def pin():
    mask = int(read(JOB.report / "native.json")["cpu_affinity_mask"], 0)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
        raise ctypes.WinError(ctypes.get_last_error())


def dtg_command():
    evidence = JOB.report.parent / "dtg"
    source = JOB.output / "dtg"
    target = OUTPUT / "dtg"
    expected = read(evidence / "train.json")["model_sha256"]
    for relative in ("cfg_args", "point_cloud/iteration_30000/point_cloud.ply",
                     "point_cloud/iteration_30000/deformation.pth"):
        origin, destination = source / relative, target / relative
        if digest(origin) != expected[str(origin)]:
            raise ValueError(f"Unverified DTG model input {origin}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(origin, destination)
        if digest(destination) != expected[str(origin)]:
            raise ValueError(f"Corrupt isolated DTG model input {destination}")
    native = read(evidence / "protocol.json")["native_args"]["render"]
    assert native[native.index("--model_path") + 1] == str(source)
    native[native.index("--model_path") + 1] = str(target)
    native[native.index("--skip_train")] = "--skip_test"
    return [sys.executable, "-B", str(DTG / "deployment/run.py"), *native]


def faster(arm):
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(os.add_dll_directory(str(Path(sys.prefix) / "Library/bin")))
        os.environ["PATH"] = str(Path(sys.prefix) / "Library/bin") + os.pathsep + os.environ["PATH"]
        os.chdir(ALIGNED)
        sys.path.insert(0, str(ALIGNED / "src"))
        import torch
        import Framework
        from Implementations import Datasets, Methods
        from torchvision.utils import save_image

        torch.set_num_threads(8)
        torch.set_num_interop_threads(4)
        Framework.Directories.OUTPUT_DIR = OUTPUT / "faster_framework"
        Framework.setup(config_path=JOB.config, require_custom_config=True)
        stack.callback(Framework.teardown)
        cfg = Framework.config
        native = JOB.verify_stage("refined_native" if arm == "faster_refined" else "native")
        weights = JOB.final if arm == "faster_refined" else JOB.base
        assert digest(weights) == native["checkpoint_sha256"]
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        names = [r["rgb"] for r in JOB.split()["train"]]
        if [v._rgb.path.name for v in dataset.train()] != names:
            raise ValueError("Native training cameras differ from the official camera sequence")
        model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(weights)).eval()
        renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
        directory = OUTPUT / arm
        directory.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for i, view in enumerate(dataset.train()):
                image = renderer.render_image_inference(view, to_chw=True)["rgb"]
                assert image.is_cuda and torch.isfinite(image).all() and image.shape == (3, 240, 320)
                file = directory / f"{i:05d}.png"
                save_image(image.clamp(0, 1), file)
                with file.open("rb+") as handle:
                    os.fsync(handle.fileno())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("faster_base", "faster_refined"))
    args = parser.parse_args()
    pin()
    if args.worker:
        faster(args.worker)
    else:
        os.environ.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1",
                          PYTHONDONTWRITEBYTECODE="1")
        for arm in ("dtg", "faster_base", "faster_refined"):
            command = dtg_command() if arm == "dtg" else [
                sys.executable, "-B", str(Path(__file__).resolve()), "--worker", arm]
            directory = HERE / "process" / arm
            if not (directory / "exit.json").is_file():
                launch(command, directory, arm, JOB.scene)
            verify_terminal(directory / "exit.json", command, arm, JOB.scene)
            if arm == "dtg":
                for path in (OUTPUT / "dtg/train/ours_30000/train_rgb/renders").glob("*.png"):
                    with path.open("rb+") as f:
                        os.fsync(f.fileno())
