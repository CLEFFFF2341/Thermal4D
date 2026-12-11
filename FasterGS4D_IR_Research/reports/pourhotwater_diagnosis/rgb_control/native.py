"""Reload and render both pure-RGB checkpoints through the repository CUDA renderer."""
import ctypes
import gc
import os
from pathlib import Path
import sys
import tempfile

from generalization_faster import ALIGNED, digest
from archive_generalization_faster import pack_predictions


def render(job):
    affinity = os.environ["GENERALIZATION_GPU_AFFINITY_MASK"]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), int(affinity, 0)):
        raise ctypes.WinError(ctypes.get_last_error())
    os.chdir(ALIGNED)
    dll = Path(sys.prefix) / "Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(ALIGNED/"src"))
    import torch
    from torchvision.utils import save_image
    import Framework
    from Implementations import Datasets, Methods
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    Framework.Directories.OUTPUT_DIR = job.output/"faster_training"
    Framework.setup(config_path=job.config, require_custom_config=True)
    cfg = Framework.config
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    views = job.split()["test"]
    assert [v._rgb.path.name for v in dataset.data["test"]] == [r["rgb"] for r in views]
    names = {f"{i:05d}.png" for i in range(len(views))}
    checkpoints = {}
    groups = {}
    with torch.no_grad():
        for arm, ckpt, stage in (("rgb_base",job.base,"train"), ("rgb_refined",job.final,"refine")):
            sha = job.verify_stage(stage)["checkpoint_sha256"]
            assert digest(ckpt) == sha
            model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(ckpt)).eval()
            renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
            pred = job.output/arm/"renders"
            pred.parent.mkdir(parents=True, exist_ok=True)
            hashes = {}
            with tempfile.TemporaryDirectory(dir=pred.parent) as tmp:
                staged = Path(tmp)/"renders"
                staged.mkdir()
                for i, view in enumerate(dataset.test()):
                    rgb = renderer.render_image_inference(view,to_chw=True)["rgb"]
                    assert rgb.is_cuda and rgb.shape == (3,240,320) and torch.isfinite(rgb).all()
                    name = f"{i:05d}.png"
                    save_image(rgb.clamp(0,1), staged/name)
                    hashes[name] = digest(staged/name)
                assert set(hashes) == names
                staged.rename(pred)
            groups[arm] = (pred, hashes)
            checkpoints[arm] = sha
            del rgb, renderer, model
            gc.collect()
            torch.cuda.empty_cache()
    Framework.teardown()
    dll_handle.close()
    archive = job.artifacts/"predictions.zip"
    pack_predictions(archive, groups, names)
    job.record("native", checkpoints=checkpoints, renderer="FasterGS4D native CUDA",
               frames=len(names), archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
               pred_roots={g:str(folder) for g,(folder,_) in groups.items()},
               png_sha256={g:hashes for g,(_,hashes) in groups.items()})
