"""Register and run the DTG-matched xyz schedule on the unrefined 30k PourHotWater IR arm."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import pickletools
import struct
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIAG = ROOT / "reports/pourhotwater_diagnosis"
sys.path.insert(0, str(ROOT / "deployment"))
sys.path.insert(0, str(DIAG))
from capacity.control import render, score
from generalization_faster import ALIGNED, Run, digest, read, save
from run_center_mixture_split import launch, verify_terminal
from temporal_split.control import MODEL, QUALNAME, SplitModule
from method import set_xyz_schedule

BASE = Run("PourHotWater")
STAGES = ("train", "native", "score")
DTG = ROOT.parent / "DTG"


def faster_schedule_metadata(path):
    # Inspect only numeric fields of the saved native LRDecayPolicy; skip CUDA tensor storage.
    with zipfile.ZipFile(path) as archive:
        member, = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        ops = list(pickletools.genops(archive.read(member)))
    fields = {}
    for key in ("training_cameras_extent", "lr_init", "lr_final", "lr_delay_steps", "lr_delay_mult", "max_steps"):
        i, = [i for i, (_, a, _) in enumerate(ops) if a == key]
        assert ops[i+1][0].name in ("BINPUT", "LONG_BINPUT") and isinstance(ops[i+2][1], (int, float))
        fields[key] = ops[i+2][1]
    return fields


def analytical_curve():
    import torch
    source = DTG / "utils/general_utils.py"
    tree = ast.parse(source.read_bytes())
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_expon_lr_func"]
    env = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), env)
    folder = BASE.output / "dtg"
    receipt = read(BASE.report.parent / "dtg/train.json")
    config = read(BASE.report.parent / "dtg/protocol.json")["effective_config"]["OptimizationParams"]
    final = folder / "chkpnt30000.pth"
    assert digest(final) == receipt["model_sha256"][str(final)]
    state, step = torch.load(final, map_location="cpu", mmap=True, weights_only=False)
    assert step == 30000
    extent = float(state[-1])
    initial = config["position_lr_init"] * extent
    decay = dict(initial=initial, final=config["position_lr_final"] * extent, max_steps=config["position_lr_max_steps"])
    native = env[fn.name](decay["initial"], decay["final"], lr_delay_mult=config["position_lr_delay_mult"],
                          max_steps=decay["max_steps"])
    expected = np.array([native(i) for i in range(1, 30001)], dtype="<f8")
    snapshots = {}
    for path in sorted(folder.glob("chkpnt*.pth")):
        params, step = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        rate, = [g["lr"] for g in params[-2]["param_groups"] if g["name"] == "xyz"]
        assert params[-1] == extent and rate == expected[step-1]
        snapshots[str(step)] = float(rate)
    original = BASE.verify_stage("train")
    fg = faster_schedule_metadata(Path(original["source_model"]).with_name("final.train"))
    sys.path.insert(0, str(ALIGNED / "src"))
    from Optim.lr_utils import LRDecayPolicy
    candidate = LRDecayPolicy(lr_init=decay["initial"], lr_final=decay["final"], max_steps=decay["max_steps"])
    assert np.array_equal(expected, np.array([candidate(i) for i in range(1, 30001)]))
    baseline = LRDecayPolicy(**{k: v for k, v in fg.items() if k != "training_cameras_extent"})
    return dict(dtg_radius=extent, dtg_xyz=decay, dtg_checkpoint_xyz_rates=snapshots, original_faster=fg,
                native_dtg_curve_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                rates={str(i): dict(original_faster=baseline(i), matched_faster=float(expected[i-1]))
                       for i in (1, 2500, 5000, 10000, 15000, 20000, 25000, 30000)})


def register():
    original = BASE.verify_stage("train")
    for path, signature in original["source_sha256"].items():
        assert digest(path) == signature
    config = HERE / "ir.yaml"
    if not config.exists():
        config.write_bytes(BASE.config.read_bytes())
    assert digest(config) == original["config_sha256"]
    sources = [MODEL, DTG / "utils/general_utils.py", DTG / "train.py", DTG / "scene/gaussian_model.py",
               ALIGNED / "src/Optim/lr_utils.py", ALIGNED / "src/Methods/Base/Trainer.py",
               ALIGNED / "src/Methods/FasterGS4D/Trainer.py", DIAG / "capacity/control.py",
               DIAG / "temporal_split/control.py", HERE / "method.py", Path(__file__)]
    protocol = dict(analytical_curve(), config_sha256=digest(config), baseline_train_sha256=digest(BASE.report / "train.json"),
                    manifest_sha256=original["manifest_sha256"], initial_ply_sha256=original["initial_points_sha256"],
                    sources_sha256={str(p): digest(p) for p in sources})
    target = HERE / "registration.json"
    if target.exists():
        assert read(target) == protocol
    else:
        save(target, protocol)


class MatchedModel(SplitModule):
    def __init__(self, protocol):
        super().__init__(MODEL.read_bytes())
        self.protocol = protocol
        self.trace = hashlib.sha256()
        self.steps = 0

    def exec_module(self, module):
        super().exec_module(module)
        gaussians = module.Gaussians
        setup = gaussians.training_setup
        update = gaussians.update_learning_rate

        def train_setup(gs, wrapper, radius):
            setup(gs, wrapper, radius)
            baseline = self.protocol["original_faster"]
            assert radius == gs.training_cameras_extent == baseline["training_cameras_extent"]
            assert vars(gs.lr_spatial_means_scheduler) == {k: v for k, v in baseline.items() if k != "training_cameras_extent"}
            groups = {g["name"]: g["lr"] for g in gs.optimizer.param_groups}
            assert groups["spatial_means"] == groups["temporal_means"] == baseline["lr_init"]
            self.unchanged = {k: v for k, v in groups.items() if k != "spatial_means"}
            set_xyz_schedule(gs, **self.protocol["dtg_xyz"])

        def update_lr(gs, step):
            update(gs, step)
            assert step == self.steps + 1
            groups = {g["name"]: g["lr"] for g in gs.optimizer.param_groups}
            self.trace.update(struct.pack("<d", groups.pop("spatial_means")))
            assert groups == self.unchanged and gs.training_cameras_extent == self.protocol["original_faster"]["training_cameras_extent"]
            self.steps = step

        gaussians.training_setup = train_setup
        gaussians.update_learning_rate = update_lr


class MatchedRun(Run):
    def __init__(self):
        super().__init__(BASE.scene)
        self.output = ROOT / "output/pourhotwater_training_controls/lr"
        self.report = self.artifacts = HERE
        self.config = HERE / "ir.yaml"
        self.base = HERE / "final.pt"

    def configure(self):
        self.protocol = read(HERE / "registration.json")
        assert digest(self.config) == self.protocol["config_sha256"] == digest(BASE.config)
        assert digest(self.manifest) == self.protocol["manifest_sha256"]
        assert digest(self.data / "points3d.ply") == self.protocol["initial_ply_sha256"]
        assert all(digest(path) == sha for path, sha in self.protocol["sources_sha256"].items())

    def record(self, stage, **fields):
        if stage == "train":
            assert self.loader.loads == 1 and self.loader.steps == 30000
            applied = self.loader.trace.hexdigest()
            assert applied == self.protocol["native_dtg_curve_sha256"]
            fields.update(xyz_steps=self.loader.steps, applied_xyz_curve_sha256=applied,
                          non_spatial_group_rates_verified_each_step=self.loader.unchanged)
        super().record(stage, registration_sha256=digest(HERE / "registration.json"), **fields)

    def train(self):
        assert QUALNAME not in sys.modules
        self.loader = MatchedModel(self.protocol)
        sys.meta_path.insert(0, self.loader)
        try:
            self.gpu(False)
        finally:
            sys.meta_path.remove(self.loader)
        with self.base.open("rb+") as stream:
            os.fsync(stream.fileno())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--through", choices=STAGES)
    mode.add_argument("--worker", choices=STAGES)
    args = parser.parse_args()
    if args.register:
        register()
        sys.exit(0)
    job = MatchedRun()
    job.configure()
    if args.worker:
        if (HERE / (args.worker + ".json")).exists():
            raise FileExistsError(f"Completed {args.worker} already exists")
        if args.worker == "train":
            job.train()
        elif args.worker == "native":
            render(job)
        else:
            score(job)
            with (HERE / "native_rgb.zip").open("rb+") as stream:
                os.fsync(stream.fileno())
    else:
        os.environ.update(GENERALIZATION_GPU_AFFINITY_MASK="0x00ff0000", PYTHONUNBUFFERED="1",
                          PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1", PYTHONDONTWRITEBYTECODE="1")
        for stage in STAGES[:STAGES.index(args.through)+1]:
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", stage]
            directory = HERE / "process" / stage
            if not (directory / "exit.json").exists():
                launch(cmd, directory, stage, job.scene)
            assert verify_terminal(directory / "exit.json", cmd, stage, job.scene)["pid"] == job.verify_stage(stage)["pid"]
