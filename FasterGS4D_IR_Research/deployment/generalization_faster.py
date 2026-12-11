"""Train FasterGS4D+IR and apply the registered three RGB-only center updates on a DTG scene."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
ALIGNED = ROOT.parent / "FasterGS4D_DTG_Aligned"
EXPERIMENT = "generalization_20261124"
BASE_CONFIG = ALIGNED / "configs/ir.yaml"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


class Run:
    def __init__(self, scene):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", scene):
            raise ValueError("Expected a scene directory name")
        self.scene = scene
        self.data = ROOT / "data" / EXPERIMENT / scene
        self.manifest = self.data / "alignment.json"
        self.output = ROOT / "output" / EXPERIMENT / scene
        self.report = ROOT / "reports" / EXPERIMENT / scene / "faster"
        self.artifacts = ROOT / "artifacts" / EXPERIMENT / scene / "faster"
        self.config = self.report / "ir.yaml"
        self.base = self.artifacts / "base/final.pt"
        self.final = self.artifacts / "refined/final.pt"
        self.delta = self.artifacts / "delta.npz"

    def configure(self):
        import yaml
        config = yaml.safe_load(BASE_CONFIG.read_bytes())
        config["TRAINING"].update(MODEL_NAME=f"{self.scene}_ir", THERMAL_ROOT=str(self.data / "thermal"))
        config["DATASET"]["PATH"] = str(self.data)
        body = yaml.safe_dump(config, sort_keys=False)
        self.report.mkdir(parents=True, exist_ok=True)
        if self.config.exists() and self.config.read_text(encoding="utf8") != body:
            raise ValueError("Scene training configuration already exists and differs")
        if not self.config.exists():
            self.config.write_text(body, encoding="utf8")

    def split(self):
        data = read(self.manifest)
        if (data["width"], data["height"]) != (320, 240):
            raise ValueError("Expected the registered 320 × 240 evaluation resolution")
        subsets = []
        for key in ("train", "test"):
            rows = data[key]
            for field in ("rgb", "thermal"):
                names = [r[field] for r in rows]
                if (not names or len(set(names)) != len(names)
                        or any(Path(n).name != n for n in names)):
                    raise ValueError(f"Invalid {key}/{field} filenames")
            subsets.append({r["rgb"] for r in rows})
        if subsets[0] & subsets[1]:
            raise ValueError("Overlap between evaluation and training RGB images")
        return data

    def verify_stage(self, stage):
        rec = read(self.report / f"{stage}.json")
        if (rec["scene"] != self.scene or rec["manifest_sha256"] != digest(self.manifest)
                or rec["status"] != "complete" or rec["config_sha256"] != digest(self.config)):
            raise ValueError(f"{stage} provenance no longer matches scene")
        return rec

    def record(self, stage, **fields):
        save(self.report / f"{stage}.json", dict(scene=self.scene, status="complete",
             manifest_sha256=digest(self.manifest), config_sha256=digest(self.config), pid=os.getpid(), **fields))

    def gpu(self, native_render):
        self.configure()
        data = self.split()
        affinity = os.environ.get("GENERALIZATION_GPU_AFFINITY_MASK")
        if affinity is not None:
            import ctypes
            kernel = ctypes.WinDLL("kernel32",use_last_error=True)
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p,ctypes.c_size_t]
            if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),int(affinity,0)):
                raise ctypes.WinError(ctypes.get_last_error())
        print(f"{self.scene}: initialize FasterGS4D native runtime (CPU mask {affinity or 'host default'})", flush=True)
        os.chdir(ALIGNED)
        dll = Path(sys.prefix) / "Library/bin"
        dll_handle = os.add_dll_directory(str(dll))
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(ALIGNED / "src"))
        import torch
        torch.set_num_threads(8)
        torch.set_num_interop_threads(4)
        from torchvision.utils import save_image
        import Framework
        from Implementations import Datasets, Methods
        Framework.Directories.OUTPUT_DIR = self.output / "faster_training"
        Framework.setup(config_path=self.config, require_custom_config=True)
        cfg = Framework.config
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        for key in ("train", "test"):
            if [v._rgb.path.name for v in dataset.data[key]] != [r["rgb"] for r in data[key]]:
                raise ValueError(f"Loader changed official {key} ordering")
        if native_render:
            train = self.verify_stage("train")
            if digest(self.base) != train["checkpoint_sha256"]:
                raise ValueError("Changed 30k weights")
            model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(self.base)).eval()
            renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
            pred = self.output / "faster_base/renders"
            pred.mkdir(parents=True, exist_ok=True)
            hashes = {}
            with torch.no_grad():
                for i, view in enumerate(dataset.test()):
                    image = renderer.render_image_inference(view, to_chw=True)["rgb"]
                    if tuple(image.shape) != (3, 240, 320) or not torch.isfinite(image).all():
                        raise ValueError("Invalid native RGB render")
                    name = f"{i:05d}.png"
                    save_image(image.clamp(0, 1), pred / name)
                    hashes[name] = digest(pred / name)
            self.record("native", checkpoint_sha256=train["checkpoint_sha256"], png_sha256=hashes, pred_root=str(pred),
                        cpu_affinity_mask=affinity)
        else:
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            trainer = Methods.get_training_instance(cfg.GLOBAL.METHOD_TYPE)
            trainer.run(dataset)
            seconds = time.monotonic() - started
            if trainer.model.num_iterations_trained != 30000:
                raise ValueError("Incomplete 30k training")
            source = trainer.checkpoint_directory / "final.pt"
            self.base.parent.mkdir(parents=True, exist_ok=True)
            if self.base.exists():
                if digest(self.base) != digest(source):
                    raise FileExistsError(self.base)
            else:
                try:
                    os.link(source,self.base)
                except OSError:
                    shutil.copyfile(source,self.base)
            files = [BASE_CONFIG, ALIGNED / "src/Datasets/DTGAligned.py", *sorted((ALIGNED / "src/Methods/FasterGS4D").glob("*.py"))]
            self.record("train", iterations=30000, seed=cfg.GLOBAL.RANDOM_SEED, thermal_weight=cfg.TRAINING.THERMAL_WEIGHT,
                        seconds=seconds, checkpoint=str(self.base), checkpoint_sha256=digest(self.base),
                        source_model=str(source), point_count=len(trainer.model.gaussians.spatial_means),
                        initial_points_sha256=digest(self.data / "points3d.ply"),
                        source_sha256={str(p):digest(p) for p in [Path(__file__), *files]},
                        train_frames=len(data["train"]), test_frames=len(data["test"]),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, gpu=torch.cuda.get_device_name(0),
                        cpu_affinity_mask=affinity)
        Framework.teardown()

    def refine(self):
        import numpy as np
        from fit_native_rgb_polish import optimize, array_sha
        from gaussian_cpu_geometry import load_model
        from render_gaussian_center_update import export_candidate
        train = self.verify_stage("train")
        started = time.monotonic()
        rows = [dict(c2w=r["c2w"], focal=r["focal"], timestamp=r["timestamp"],
                     rgb=str(self.data / "rgb" / r["rgb"])) for r in self.split()["train"]]
        base = load_model(self.base, train["checkpoint_sha256"])
        rgb_hashes = {}
        delta, epochs = optimize(base, rows, rgb_hashes)
        if len(epochs)!=3 or len(rgb_hashes)!=len(rows) or any(digest(p)!=h for p,h in rgb_hashes.items()):
            raise ValueError("Incomplete three-pass RGB-only refinement")
        self.artifacts.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.artifacts) as tmp:
            staged = Path(tmp) / "delta.npz"
            np.savez_compressed(staged, delta_means=delta)
            with np.load(staged, allow_pickle=False) as weights:
                if not np.array_equal(weights["delta_means"], delta): raise ValueError("Delta serialization failed")
            delta_sha = digest(staged)
            staged.replace(self.delta)
        seconds = time.monotonic()-started
        means = np.add(base["means"], delta, dtype=np.float32)
        final_sha = array_sha(means)
        del base,delta
        gc.collect()
        # The exporter verifies every archived member and reopens the final checkpoint.
        with tempfile.TemporaryDirectory(dir=self.artifacts) as tmp:
            candidate = Path(tmp)/"export/final.pt"
            exported = export_candidate(self.base, train["checkpoint_sha256"], means, candidate)
            self.final.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(self.final)
        exported["path"]=str(self.final)
        self.record("refine", source_checkpoint_sha256=train["checkpoint_sha256"], delta_sha256=delta_sha,
                    final_centers_sha256=final_sha, checkpoint_sha256=exported["sha256"], export=exported, epochs=epochs,
                    training_rgb_sha256=rgb_hashes, rgb_view_visits=3*len(rows), thermal_images_opened=0,
                    optimization_epochs=3, seconds=seconds)

    def render(self):
        from PIL import Image
        from gaussian_cpu_geometry import load_model
        from gaussian_cpu_render import to_png_codes
        from render_rgb_thermal_centers import rgb_frame
        from render_native_rgb_polish import audit_codes
        fit, native = self.verify_stage("refine"), self.verify_stage("native")
        if native["checkpoint_sha256"] != fit["source_checkpoint_sha256"]:
            raise ValueError("Calibration checkpoint lineage differs")
        base=load_model(self.base,native["checkpoint_sha256"])
        new=load_model(self.final,fit["checkpoint_sha256"])
        dest=self.output/"faster_refined/renders"
        dest.mkdir(parents=True,exist_ok=True)
        frames={}
        for i,row in enumerate(self.split()["test"]):
            view={k:row[k] for k in ("timestamp","focal","c2w")}
            name=f"{i:05d}.png"
            base_codes=to_png_codes(rgb_frame(base,view)[0])
            audit=audit_codes(base_codes,Path(native["pred_root"])/name)
            if audit["native_sha256"]!=native["png_sha256"][name]: raise ValueError("Changed native reference")
            Image.fromarray(to_png_codes(rgb_frame(new,view)[0])).save(dest/name)
            frames[name]=dict(sha256=digest(dest/name),base_audit=audit)
            if (i+1)%100==0: print(f"Rendered {i+1}",flush=True)
        if set(native["png_sha256"])!=set(frames): raise ValueError("Incomplete native calibration")
        passed=all(v["base_audit"]["passed"] for v in frames.values())
        self.record("render", checkpoint_sha256=fit["checkpoint_sha256"], pred_root=str(dest),
                    native_parity_passed=passed, frames=frames)
        if not passed: raise ValueError("Review per-frame native calibration before using CPU predictions")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("stage",choices=("configure","train","native","refine","render"))
    args=parser.parse_args()
    run=Run(args.scene)
    if args.stage=="configure":
        run.configure()
    elif (run.report/f"{args.stage}.json").exists():
        raise FileExistsError(run.report/f"{args.stage}.json")
    elif args.stage in ("train","native"):
        run.gpu(args.stage=="native")
    else:
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
            os.environ[key]="1"
        getattr(run,args.stage)()
