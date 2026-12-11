"""Render a reloaded refined FasterGS checkpoint through its original CUDA renderer."""
import argparse
import ctypes
import os
from pathlib import Path
import sys
import tempfile

from archive_generalization_faster import pack_predictions
from generalization_faster import ALIGNED, Run, digest
from run_center_mixture_split import launch, verify_terminal


STAGE = "refined_native"


def render(scene):
    job = Run(scene)
    data = job.split()
    fit = job.verify_stage("refine")
    base = job.verify_stage("native")
    if digest(job.final) != fit["checkpoint_sha256"] or fit["source_checkpoint_sha256"] != base["checkpoint_sha256"]:
        raise ValueError("Unexpected refined checkpoint or native source")
    affinity = base["cpu_affinity_mask"]
    if affinity:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), int(affinity, 0)):
            raise ctypes.WinError(ctypes.get_last_error())
    os.chdir(ALIGNED)
    dll = Path(sys.prefix) / "Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(ALIGNED / "src"))
    import torch
    from torchvision.utils import save_image
    import Framework
    from Implementations import Datasets, Methods

    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    Framework.Directories.OUTPUT_DIR = job.output / "faster_training"
    Framework.setup(config_path=job.config, require_custom_config=True)
    cfg = Framework.config
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    if [v._rgb.path.name for v in dataset.data["test"]] != [r["rgb"] for r in data["test"]]:
        raise ValueError("Native camera order differs from the official test split")
    model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(job.final)).eval()
    renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
    pred = job.output / "faster_native_refined/renders"
    pred.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=pred.parent) as temp, torch.no_grad():
        staged = Path(temp) / "renders"
        staged.mkdir()
        for i, view in enumerate(dataset.test()):
            image = renderer.render_image_inference(view, to_chw=True)["rgb"]
            if not image.is_cuda or tuple(image.shape) != (3, 240, 320) or not torch.isfinite(image).all():
                raise ValueError(f"Invalid native RGB prediction at index {i}")
            name = f"{i:05d}.png"
            save_image(image.clamp(0, 1), staged / name)
            hashes[name] = digest(staged / name)
        if set(hashes) != set(base["png_sha256"]):
            raise ValueError("Incomplete or unpaired native RGB rendering")
        staged.rename(pred)
    job.record(STAGE, checkpoint_sha256=fit["checkpoint_sha256"], source_checkpoint_sha256=base["checkpoint_sha256"],
               renderer="FasterGS4D native CUDA", gpu=torch.cuda.get_device_name(0), pred_root=str(pred),
               png_sha256=hashes, frames=len(hashes), cpu_affinity_mask=affinity,
               fit_receipt_sha256=digest(job.report/"refine.json"), cpu_audit_sha256=digest(job.report/"render.json"))
    Framework.teardown()
    dll_handle.close()


def run(scene):
    job = Run(scene)
    job.verify_stage("render")
    attempt = job.report / "process" / STAGE
    args = [sys.executable, "-B", str(Path(__file__).resolve()), scene, "--worker"]
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONFAULTHANDLER"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    if not (attempt / "exit.json").exists():
        launch(args, attempt, STAGE, scene)
    terminal = verify_terminal(attempt / "exit.json", args, STAGE, scene)
    base, refined = (job.verify_stage(s) for s in ("native", STAGE))
    if terminal["pid"] != refined["pid"] or digest(job.final) != refined["checkpoint_sha256"]:
        raise ValueError("Unverified native refined prediction")
    names = {f"{i:05d}.png" for i in range(len(job.split()["test"]))}
    groups = {g: (Path(r["pred_root"]), r["png_sha256"]) for g, r in [("base", base), ("refined", refined)]}
    dest = job.artifacts / "native_rgb_predictions.zip"
    pack_predictions(dest, groups, names)
    job.record("archive_native", archive=str(dest), archive_sha256=digest(dest), archive_bytes=dest.stat().st_size,
               prediction_count=2*len(names), per_model_test_views=len(names), checkpoint_sha256=refined["checkpoint_sha256"],
               native_base_receipt_sha256=digest(job.report/"native.json"),
               native_refined_receipt_sha256=digest(job.report/f"{STAGE}.json"),
               native_refined_exit_sha256=digest(attempt/"exit.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    (render if args.worker else run)(args.scene)
