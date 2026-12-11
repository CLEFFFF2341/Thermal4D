"""Train and render the matched FasterGS4D+IR arm on a prepared official DTG scene."""
import argparse
from contextlib import contextmanager
import gc
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, ZipInfo

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOY = ROOT / "deployment"
sys.path.insert(0, str(DEPLOY))
from generalization_faster import digest, read, save
from run_center_mixture_split import split_lock

TEMPLATE = ROOT / "configs/pourhotwater_sfm_ir_s0.yaml"


def bound(path, signature):
    if digest(path) != signature:
        raise ValueError(f"File digest changed: {path}")
    return path


class Experiment:
    def __init__(self, scene):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", scene):
            raise ValueError(f"Invalid scene ID: {scene}")
        self.scene = scene
        self.geometry = HERE / "geometry" / scene / "ready.json"
        ready = read(self.geometry)
        self.data = (ROOT / ready["faster_dataset"]).resolve()
        self.manifest = read(bound(self.data / "alignment.json", ready["alignment_sha256"]))
        self.png_hashes = read(bound(self.geometry.with_name("aligned_png_sha256.json"), ready["aligned_png_sha256"]))
        bound(self.data / "points3d.ply", ready["points_sha256"])
        self.bindings = dict(scene=scene, geometry_sha256=digest(self.geometry),
                             cameras_sha256=ready["alignment_sha256"], points_sha256=ready["points_sha256"])
        self.report = HERE / scene / "faster"
        self.art = ROOT / "artifacts/dtg_cross_scene" / scene / "faster"
        self.runtime = ROOT / "output/dtg_cross_scene" / scene / "faster"
        self.config_name = f"dtg_cross_scene/{scene}/faster"
        self.config = ROOT / "configs" / (self.config_name + ".yaml")
        self.base = self.art / "base/final.pt"
        self.refined = self.art / "refined/final.pt"
        if (self.manifest["width"], self.manifest["height"]) != (320, 240):
            raise ValueError("The trained geometry requires official 320×240 RGB and thermal images")
        names = []
        for split in ("train", "test"):
            rows = self.manifest[split]
            if not rows or len(rows) != ready[split + "_frames"]:
                raise ValueError(f"Missing {split} frames")
            for kind in ("rgb", "thermal"):
                files = [row[kind] for row in rows]
                if (len(set(files)) != len(files) or any(Path(n).name != n for n in files)
                        or any(not (self.data / kind / n).is_file() for n in files)):
                    raise ValueError(f"Missing or duplicated {split} {kind} frames")
            names.append({row["rgb"] for row in rows})
        if names[0] & names[1]:
            raise ValueError("Training and test frames overlap")

    def configure(self):
        config = yaml.safe_load(TEMPLATE.read_bytes())
        config["TRAINING"].update(MODEL_NAME=f"dtg_cross_{self.scene}_ir_s0",
                                  THERMAL_ROOT=str(self.data / "thermal"))
        config["DATASET"]["PATH"] = str(self.data)
        body = yaml.safe_dump(config, sort_keys=False)
        self.config.parent.mkdir(parents=True, exist_ok=True)
        if self.config.exists():
            if self.config.read_text(encoding="utf8") != body:
                raise ValueError(f"Existing configuration differs: {self.config}")
        else:
            self.config.write_text(body, encoding="utf8")

    def receipt(self, stage):
        record = read(self.report / (stage + ".json"))
        if record["status"] != "complete" or any(record[k] != v for k, v in self.bindings.items()):
            raise ValueError(f"{stage} belongs to different geometry")
        bound(self.config, record["config_sha256"])
        return record

    def record(self, name, **fields):
        save(self.report / (name + ".json"), dict(status="complete", **self.bindings, **fields,
             source_sha256=digest(__file__), config_sha256=digest(self.config), pid=os.getpid()))

    def train(self):
        if (self.report / "train.json").is_file():
            bound(self.base, self.receipt("train")["checkpoint_sha256"])
            return
        self.configure()
        native_report = self.report / "run.json"
        if not native_report.is_file():
            for row in self.manifest["train"]:
                for band in ("rgb", "thermal"):
                    key = band + "/" + row[band]
                    bound(self.data / key, self.png_hashes[key])
            previous = self.runtime / "attempts"
            previous.mkdir(parents=True, exist_ok=True)
            attempt = previous / f"{1 + len(list(previous.glob('[0-9]*'))):03d}"
            attempt.mkdir()
            argv = [sys.executable, "-X", "utf8", "-B", "-u", str(DEPLOY / "run.py"), "train", self.config_name]
            argv += ["--cuda-cache-log", str(attempt / "cuda_memory.jsonl")]
            start = time.monotonic()
            with (attempt / "stdout.log").open("xb") as out, (attempt / "stderr.log").open("xb") as err:
                process = subprocess.Popen(argv, cwd=ROOT, stdout=out, stderr=err)
                save(attempt / "launch.json", dict(pid=process.pid, argv=argv, **self.bindings,
                     config_sha256=digest(self.config), unix_time=time.time()))
                code = process.wait()
            save(attempt / "exit.json", dict(return_code=code, seconds=time.monotonic()-start))
            if code:
                raise RuntimeError(f"Native FasterGS4D exited {code}; see {attempt}")
        run = read(native_report)
        if (run["name"] != self.config_name or run["iterations"] != 30000 or run["seed"] != 0
                or run["resumed_from"] is not None or run["thermal_weight"] != .1
                or not run["config_unchanged"] or run["sources_changed_during_run"]
                or (run["train_views"], run["eval_views"]) != tuple(len(self.manifest[k]) for k in ("train","test"))):
            raise ValueError("Incomplete or mismatched native training receipt")
        bound(self.config, run["config_sha256"])
        source = bound(Path(run["checkpoint"]["path"]), run["checkpoint"]["sha256"])
        self.base.parent.mkdir(parents=True, exist_ok=True)
        if not self.base.exists():
            self.base.hardlink_to(source)
        signature = run["checkpoint"]["sha256"]
        bound(self.base, signature)
        attempts = [read(p) for p in sorted((self.runtime / "attempts").glob("*/exit.json"))]
        cuda_cache = None
        if "cuda_cache" in run:
            info = run["cuda_cache"]
            log = bound(Path(info["log"]), info["sha256"])
            policy, *samples = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
            if [row["iteration"] for row in samples] != list(range(0, 30000, policy["interval"])):
                raise ValueError("CUDA memory telemetry is incomplete")
            cuda_cache = dict(**info, policy=policy, samples=samples)
        self.record("train", checkpoint_sha256=signature, iterations=30000, seed=0, thermal_weight=.1,
                    gaussians=run["gaussians"], train_frames=run["train_views"], test_frames=run["eval_views"],
                    seconds_including_preload_and_save=run["seconds_including_preload_and_save"],
                    all_attempts_seconds=sum(a["seconds"] for a in attempts), attempts=attempts, cuda_cache=cuda_cache,
                    native_receipt_sha256=digest(native_report), initial_points_sha256=self.bindings["points_sha256"])

    def polish(self):
        from fit_native_rgb_polish import array_sha, dependencies, optimize
        from gaussian_cpu_geometry import load_model
        from render_gaussian_center_update import export_candidate
        import numpy as np

        started = time.monotonic()
        train = self.receipt("train")
        delta_file = self.art / "delta.npz"
        if (self.report / "polish.json").exists():
            done = self.receipt("polish")
            bound(self.refined, done["checkpoint_sha256"])
            bound(delta_file, done["delta_sha256"])
            bound(self.report / "train.json", done["training_receipt_sha256"])
            return
        base = load_model(self.base, train["checkpoint_sha256"])
        points = len(base["means"])
        if points != train["gaussians"]:
            raise ValueError("Native model point count changed")
        rows = [dict(c2w=r["c2w"], focal=r["focal"], timestamp=r["timestamp"],
                     rgb=str(self.data / "rgb" / r["rgb"])) for r in self.manifest["train"]]
        sources = dependencies(ROOT / "reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md")
        sources[str(DEPLOY / "render_gaussian_center_update.py")] = digest(DEPLOY / "render_gaussian_center_update.py")
        used = {}
        delta, epochs = optimize(base, rows, used)
        expected = {str(self.data/"rgb"/r["rgb"]): self.png_hashes["rgb/"+r["rgb"]] for r in self.manifest["train"]}
        if (used != expected or len(epochs) != 3 or delta.dtype != np.float32
                or array_sha(delta) != epochs[-1]["total_sha256"]
                or any(not 0 <= e["step"]["max_stored_bound_px"] <= .25 for e in epochs)):
            raise ValueError("RGB-only refinement did not use the registered three passes and trust bound")
        means = np.add(base["means"], delta, dtype=np.float32)
        means_sha = array_sha(means)
        del base
        gc.collect()
        with tempfile.TemporaryDirectory(dir=self.art) as temporary:
            temp = Path(temporary)
            np.savez_compressed(temp / "delta.npz", delta_means=delta)
            with np.load(temp / "delta.npz") as packed:
                if not np.array_equal(packed["delta_means"], delta):
                    raise ValueError("Delta archive differs from the solver")
            solver_seconds = time.monotonic()-started
            target = temp / "native/final.pt"
            exported = export_candidate(self.base, train["checkpoint_sha256"], means, target)
            self.refined.parent.mkdir(parents=True, exist_ok=True)
            target.replace(self.refined)
            (temp / "delta.npz").replace(delta_file)
        elapsed = time.monotonic()-started
        exported["path"] = str(self.refined)
        self.record("polish", iterations=30000, checkpoint_sha256=exported["sha256"], export=exported,
                    source_checkpoint_sha256=train["checkpoint_sha256"], final_centers_sha256=means_sha,
                    training_receipt_sha256=digest(self.report / "train.json"), delta_sha256=digest(delta_file),
                    changed_parameter="gaussians._spatial_means", point_count=points, optimization_epochs=3,
                    rgb_view_visits=3*len(rows), thermal_images_opened=0, test_images_opened=0,
                    training_rgb_sha256=used, epochs=epochs, solver_source_sha256=sources,
                    seconds=solver_seconds, seconds_including_export=elapsed,
                    cumulative_seconds=train["seconds_including_preload_and_save"]+elapsed)

    def render(self, stage):
        from PIL import Image
        import numpy as np

        origin = "train" if stage == "base" else "polish"
        rec = self.receipt(origin)
        output = self.art / stage
        checkpoint = bound(output / "final.pt", rec["checkpoint_sha256"])
        name = "render_" + stage
        if (self.report / (name + ".json")).is_file():
            done = self.receipt(name)
            bound(self.report / (origin + ".json"), done["weights_receipt_sha256"])
            for split, archive in done["predictions"].items():
                bound(output / (split + "_rgb.zip"), archive["sha256"])
            return
        archives = {}
        height, width = self.manifest["height"], self.manifest["width"]
        with native_framework(self.config) as (torch, framework, datasets, methods):
            dataset = datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE, self.data)
            model = methods.get_model("FasterGS4D", checkpoint=str(checkpoint)).eval()
            if model.num_iterations_trained != 30000 or model.gaussians.thermal_dc is None:
                raise ValueError("Rendering requires a completed native RGB+IR checkpoint")
            renderer = methods.get_renderer("FasterGS4D", model)
            with torch.no_grad(), tempfile.TemporaryDirectory(dir=output) as temporary:
                for split in ("train","test"):
                    target = Path(temporary) / (split + "_rgb.zip")
                    with ZipFile(target, "w") as archive:
                        for i,(v,row) in enumerate(zip(dataset.data[split], self.manifest[split], strict=True)):
                            if (v._rgb.path.name != row["rgb"] or abs(v.timestamp-row["timestamp"]) > 1e-7
                                    or not np.allclose(v.c2w_numpy[:3], np.asarray(row["c2w"])[:3], atol=1e-6, rtol=0)
                                    or abs(v.camera.focal_x - row["focal"]) > 1e-6):
                                raise ValueError(f"Native camera mismatch in {split} frame {i}")
                            image = renderer.render_image_inference(v, to_chw=True)["rgb"]
                            if not image.is_cuda or image.shape != (3,height,width) or not torch.isfinite(image).all():
                                raise ValueError(f"Invalid native CUDA RGB at {split} {i}")
                            rgb = image.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to(torch.uint8).cpu().numpy()
                            encoded = BytesIO()
                            Image.fromarray(rgb).save(encoded, format="PNG")
                            archive.writestr(ZipInfo(f"{i:05d}.png"), encoded.getvalue())
                    with ZipFile(target) as check:
                        if len(check.infolist()) != len(self.manifest[split]) or check.testzip() is not None:
                            raise ValueError(f"Incomplete {split} archive")
                    archives[split] = dict(path=(output/target.name).relative_to(ROOT).as_posix(),
                                           sha256=digest(target), frames=len(self.manifest[split]))
                for split in archives:
                    fn = split + "_rgb.zip"
                    (Path(temporary)/fn).replace(output/fn)
            self.record(name, stage=stage, checkpoint_sha256=rec["checkpoint_sha256"], predictions=archives,
                        weights_receipt_sha256=digest(self.report/(origin+".json")), renderer="FasterGS4D native CUDA",
                        gpu=torch.cuda.get_device_name())


@contextmanager
def native_framework(config):
    dll = Path(sys.prefix) / "Library/bin"
    os.chdir(ROOT)
    with os.add_dll_directory(str(dll)):
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(ROOT/"src"))
        import torch
        import Framework
        from Implementations import Datasets, Methods
        torch.set_num_threads(4)
        torch.set_num_interop_threads(2)
        Framework.setup(config_path=config, require_custom_config=True)
        try:
            yield torch, Framework, Datasets, Methods
        finally:
            Framework.teardown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("stage", choices=("train", "polish", "render-base", "render-refined"))
    opts = parser.parse_args()
    experiment = Experiment(opts.scene)
    with split_lock(experiment.runtime / (opts.stage + ".lock")):
        if opts.stage.startswith("render-"):
            experiment.render(opts.stage.removeprefix("render-"))
        else:
            getattr(experiment, opts.stage)()
