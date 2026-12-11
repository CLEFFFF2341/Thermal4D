"""Train through deployment/run.py and verify native PourHotWater train/test renders on versioned research sources."""
import argparse
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import yaml

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = HERE.parents[2]
DEPLOY = ROOT / "deployment"
ENTRYPOINT = DEPLOY / "run.py"
DIAG = ROOT / "reports/pourhotwater_diagnosis"
sys.path.insert(0, str(DEPLOY))
sys.path.insert(0, str(DIAG))
from capacity import control as native
from fit.render import pin
from generalization_faster import Run, digest, read
from run_center_mixture_split import launch, split_lock, verify_terminal, write

BASE = Run("PourHotWater")
MODULES = {f"Methods.FasterGS4D.{name}": ROOT / f"src/Methods/FasterGS4D/{name}.py"
           for name in ("Trainer", "Renderer", "Model")}
BACKEND = "FasterGS4DCudaBackend._C"
BACKEND_PATH = Path(sys.prefix) / "Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd"
BACKEND_SHA = "a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042"
STAGES = ("train", "native", "score")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def stable(path, payload):
    if path.exists():
        require(read(path) == payload, f"Changed recorded input: {path}")
    else:
        write(path, payload)


def copy_exact(source, dest, *, link=False):
    if dest.exists():
        require(digest(source) == digest(dest), f"Refusing to replace different bytes: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        staged = Path(work) / dest.name
        if link:
            try:
                os.link(source, staged)
            except OSError:
                shutil.copy2(source, staged)
        else:
            shutil.copy2(source, staged)
        with staged.open("rb+") as stream:
            os.fsync(stream.fileno())
        require(digest(source) == digest(staged), f"Archive differs: {dest}")
        staged.replace(dest)


def checkpoint_info(path):
    """Read versioned or older native FasterGS4D model metadata on CPU."""
    import torch
    model = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    rows, channels = model["model_state_dict"]["gaussians._spatial_means"].shape
    require(rows > 0 and channels == 3, "Invalid spatial means")
    return dict(path=str(path.resolve()), sha256=digest(path), bytes=path.stat().st_size,
                iterations=model["num_iterations_trained"], gaussians=rows)


def runtime_modules():
    bound = {}
    for key, wanted in {**MODULES, BACKEND: BACKEND_PATH}.items():
        module = sys.modules.get(key)
        require(module is not None, f"Native runtime did not import {key}")
        path = Path(module.__file__).resolve()
        require(path == wanted.resolve(), f"{key} was loaded from {path}, expected {wanted}")
        bound[key] = dict(path=str(path), sha256=digest(path))
    return bound


class Production(Run):
    def __init__(self, arm, config):
        super().__init__(BASE.scene)
        require(re.fullmatch(r"[a-zA-Z0-9][\w-]*", arm) and arm not in ("verification","deployment_check"),
                "Expected an arm directory name")
        path = Path(config)
        if len(path.parts) == 1:
            path = ROOT / "configs" / (path.name if path.suffix else path.name + ".yaml")
        path = path.resolve()
        require(path.parent == ROOT / "configs" and path.suffix == ".yaml" and path.is_file(),
                "Expected an existing standard configs/<name>.yaml")
        self.standard_config = path
        self.name = path.stem
        self.report = LAB / arm
        self.artifacts = ROOT / "artifacts/pourhotwater_training_controls" / arm
        self.output = ROOT / "output/pourhotwater_training_controls" / arm
        self.config = self.report / "ir.yaml"
        self.base = self.artifacts / "final.pt"
        self.registration = self.report / "registration.json"
        self.standard_report = ROOT / "reports" / self.name

    def register(self, checkpoint=None):
        cfg = yaml.safe_load(self.standard_config.read_bytes())
        t = cfg["TRAINING"]
        require(cfg["GLOBAL"]["METHOD_TYPE"] == "FasterGS4D" and cfg["GLOBAL"]["DATASET_TYPE"] == "DTGAligned",
                "This validation expects FasterGS4D and the DTGAligned loader")
        require(Path(cfg["DATASET"]["PATH"]).resolve() == self.data and Path(t["THERMAL_ROOT"]).resolve() == self.data / "thermal",
                "Config does not refer to the official PourHotWater data")
        require((t["NUM_ITERATIONS"], t["MAX_GAUSSIANS"], t["BATCH_SIZE"], t["THERMAL_WEIGHT"], t["LOAD_CHECKPOINT"],
                 t["RUN_VALIDATION"]) == (30000, 1500000, 4, .1, None, False), "Unexpected common training settings")
        if self.report.exists() and not self.registration.exists():
            require(not any(self.report.iterdir()), f"Arm contains unrelated results: {self.report}")
        revision = read(self.registration)["git_commit"] if self.registration.exists() else git("rev-parse", "HEAD")
        paths = [ENTRYPOINT, Path(__file__).resolve(), DIAG / "capacity/control.py", self.standard_config]
        tracked = ["src", *(p.relative_to(ROOT).as_posix() for p in paths)]
        git("ls-files", "--error-unmatch", "--", *tracked[1:])
        git("diff", "--exit-code", "--quiet", revision, "--", *tracked)
        sources = [ROOT / x for x in git("ls-tree", "-r", "--name-only", revision, "--", "src").splitlines()]
        signatures = {str(p): digest(p) for p in [*paths, *sources, BACKEND_PATH]}
        require(signatures[str(BACKEND_PATH)] == BACKEND_SHA, "Installed CUDA backend differs from the native controls")
        result = dict(experiment="versioned_training_entrypoint", arm=self.report.name, scene=self.scene,
                      config_path=str(self.standard_config), config_sha256=digest(self.standard_config), git_commit=revision,
                      backend_path=str(BACKEND_PATH), sources_sha256=signatures, seed=cfg["GLOBAL"]["RANDOM_SEED"],
                      manifest_sha256=digest(self.manifest), initial_points_sha256=digest(self.data / "points3d.ply"),
                      checkpoint_replay=checkpoint_info(Path(checkpoint).resolve()) if checkpoint else None)
        expected = read(BASE.report.parent / "data/validation.json")
        require(result["manifest_sha256"] == expected["alignment_sha256"] and
                result["initial_points_sha256"] == expected["initial_ply_sha256"], "Changed official scene inputs")
        stable(self.registration, result)
        if self.config.is_file():
            require(digest(self.config) == result["config_sha256"], "Archived config changed")
        else:
            shutil.copyfile(self.standard_config, self.config)

    def configure(self):
        self.protocol = read(self.registration)
        require(self.protocol["config_path"] == str(self.standard_config) and
                self.protocol["config_sha256"] == digest(self.standard_config) == digest(self.config),
                "Registered standard config differs")
        require(all(digest(key) == value for key, value in self.protocol["sources_sha256"].items()),
                "A registered source or the native binary has changed")
        require(digest(self.manifest) == self.protocol["manifest_sha256"], "Changed camera manifest")
        require(digest(self.data / "points3d.ply") == self.protocol["initial_points_sha256"], "Changed initial cloud")

    def verify_stage(self, stage):
        if stage == "train" and self.protocol["checkpoint_replay"] is not None:
            return {"checkpoint_sha256": self.protocol["checkpoint_replay"]["sha256"]}
        return super().verify_stage(stage)

    def record(self, stage, **fields):
        if stage in ("train", "native"):
            fields["loaded_modules"] = runtime_modules()
            for values in fields["loaded_modules"].values():
                require(self.protocol["sources_sha256"][values["path"]] == values["sha256"], "Changed loaded module")
            used = {}
            for name, mod in sys.modules.copy().items():
                if name.split(".")[0] not in ("Cameras", "Datasets", "Methods", "Optim", "Framework", "Implementations"):
                    continue
                source = getattr(mod, "__file__", None)
                if source:
                    path = Path(source).resolve()
                    require(path.is_relative_to(ROOT / "src") and str(path) in self.protocol["sources_sha256"],
                            f"Unversioned method or framework import: {name} from {source}")
                    used[name] = str(path)
            fields["loaded_research_sources"] = used
        obj = dict(scene=self.scene, status="complete", manifest_sha256=digest(self.manifest),
                   config_sha256=digest(self.config), registration_sha256=digest(self.registration),
                   pid=os.getpid(), **fields)
        write(self.report / f"{stage}.json", obj)

    def train(self):
        require(self.protocol["checkpoint_replay"] is None, "Checkpoint replay has no new training stage")
        require(not (self.standard_report / "run.json").exists() and not (self.standard_report / "launch.json").exists(),
                f"This standard training name already has a run: {self.name}")
        pin()
        sys.argv = [str(ENTRYPOINT), "train", self.name]
        runpy.run_path(str(ENTRYPOINT), run_name="__main__")
        run = read(self.standard_report / "run.json")
        started = read(self.standard_report / "launch.json")
        require(started["pid"] == os.getpid() and started["entrypoint_sha256"] == digest(ENTRYPOINT),
                "Wrong standard training process or entrypoint")
        require(run["name"] == self.name and not run["resumed_from"] and run["config_unchanged"] and
                not run["sources_changed_during_run"] and run["iterations"] == 30000 and run["train_views"] == run["eval_views"] == 808,
                "Standard training did not complete the registered run")
        require(run["config_sha256"] == started["config_sha256"] == self.protocol["config_sha256"] and
                run["source_hashes_at_launch"] == started["source_hashes"] and started["git_commit"] == run["git_commit"],
                "Standard receipts disagree")
        sources = {str(ROOT / k): h for k, h in started["source_hashes"].items()}
        registered_src = {p: h for p, h in self.protocol["sources_sha256"].items() if Path(p).is_relative_to(ROOT / "src")}
        require(sources == registered_src, "Standard training used other versioned sources")
        raw = Path(run["checkpoint"]["path"])
        check = checkpoint_info(raw)
        require(check["sha256"] == run["checkpoint"]["sha256"] and check["gaussians"] == run["gaussians"] and
                check["iterations"] == 30000, "Standard reported endpoint differs from saved tensors")
        copy_exact(raw, self.base, link=True)
        for name in ("launch", "run"):
            copy_exact(self.standard_report / f"{name}.json", self.report / f"standard_{name}.json")
        self.record("train", training_entrypoint="deployment/run.py", source_sha256=sources,
                    standard_launch_sha256=digest(self.report / "standard_launch.json"),
                    standard_run_sha256=digest(self.report / "standard_run.json"),
                    seed=run["seed"], thermal_weight=run["thermal_weight"], iterations=run["iterations"],
                    train_frames=run["train_views"], test_frames=run["eval_views"], point_count=run["gaussians"],
                    seconds=run["seconds_including_preload_and_save"], peak_allocated_gib=run["peak_allocated_gib"],
                    source_model=str(raw), checkpoint=str(self.base), checkpoint_sha256=check["sha256"],
                    initial_points_sha256=self.protocol["initial_points_sha256"])

    def render_both(self):
        old = self.protocol["checkpoint_replay"]
        if old is not None:
            require(checkpoint_info(Path(old["path"])) == old, "Replay checkpoint changed")
            copy_exact(Path(old["path"]), self.base, link=True)
        # Reuse the original dual-split renderer and pinning, while selecting this research checkout.
        # Native imports happen inside render(), after the workdir and source path are selected.
        with patch.object(native, "ALIGNED", ROOT):
            native.render(self)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("config", help="Config stem or an existing file directly under configs/")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--through", choices=STAGES)
    mode.add_argument("--worker", choices=STAGES)
    parser.add_argument("--checkpoint", type=Path, help="Register a frozen native checkpoint for render and score only")
    args = parser.parse_args()
    job = Production(args.arm, args.config)
    if args.register:
        job.register(args.checkpoint)
        return
    require(args.checkpoint is None, "Provide --checkpoint at registration")
    job.configure()
    replay = job.protocol["checkpoint_replay"] is not None
    selected = STAGES[1:] if replay else STAGES
    stage = args.worker or args.through
    require(stage in selected, "Frozen-checkpoint replay supports only native and score stages")
    if args.worker:
        require(not (job.report / (stage + ".json")).exists(), f"Completed stage already exists: {stage}")
        if stage == "train":
            job.train()
        elif stage == "native":
            job.render_both()
        else:
            native.score(job)
            with (job.artifacts / "native_rgb.zip").open("rb+") as stream:
                os.fsync(stream.fileno())
        return
    os.environ.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1",
                      PYTHONDONTWRITEBYTECODE="1")
    for step in selected[:selected.index(stage)+1]:
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), args.arm, job.name, "--worker", step]
        folder = job.report / "process" / step
        with split_lock(job.output / f"{step}.lock"):
            if not (folder / "exit.json").is_file():
                launch(cmd, folder, step, job.scene)
            require(verify_terminal(folder / "exit.json", cmd, step, job.scene)["pid"] == job.verify_stage(step)["pid"],
                    f"Unbound {step} receipt")


if __name__ == "__main__":
    main()
