"""Keep the fourth principal-axis scale of split children in one native training process."""
import argparse
import ast
import hashlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_file_location
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
sys.path.insert(0, str(HERE.parent))
from generalization_faster import ALIGNED, Run, digest, read, save
from run_center_mixture_split import launch, verify_terminal
from capacity.control import render

SCENE = "PourHotWater"
BASE = Run(SCENE)
MODEL = ALIGNED / "src/Methods/FasterGS4D/Model.py"
QUALNAME = "Methods.FasterGS4D.Model"
ORIGINAL_LINE = "split_temporal_scales.mul(0.625).log()  # 1 / 1.6 = 0.625"
UPDATED_LINE = "split_temporal_scales.mul(1.0).log()"


def runtime_source():
    original = MODEL.read_bytes()
    base = BASE.verify_stage("train")
    for path, sha in base["source_sha256"].items():
        if digest(path) != sha:
            raise ValueError(f"Source changed since the baseline training: {path}")
    assert original.count(ORIGINAL_LINE.encode()) == 1
    modified = original.replace(ORIGINAL_LINE.encode(), UPDATED_LINE.encode())
    # Verify the effective Python edit is exactly one numeric constant on the time-scale assignment.
    original_ast, modified_ast = ast.parse(original), ast.parse(modified)
    owner, = [node for node in original_ast.body if isinstance(node, ast.ClassDef) and node.name == "Gaussians"]
    func, = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "adaptive_density_control"]
    binding, = [node for node in func.body if isinstance(node, ast.Assign) and
                ast.unparse(node).startswith("split_temporal_scales = split_temporal_scales.mul(")]
    factor, = [node for node in ast.walk(binding) if isinstance(node, ast.Constant)]
    assert factor.value == 0.625
    factor.value = 1.0
    assert ast.dump(original_ast) == ast.dump(modified_ast)
    compile(modified, str(MODEL), "exec")
    return modified


class SplitModule(MetaPathFinder, Loader):
    """Intercept only the native Gaussian model source; other modules use the normal importer."""
    def __init__(self, source):
        self.source = source
        self.loads = 0

    def find_spec(self, fullname, path=None, target=None):
        if fullname == QUALNAME:
            return spec_from_file_location(fullname, MODEL, loader=self)
        return None

    def exec_module(self, module):
        assert self.loads == 0
        exec(compile(self.source, str(MODEL), "exec"), vars(module))
        self.loads += 1


class TemporalSplit(Run):
    def __init__(self):
        super().__init__(SCENE)
        self.report = HERE
        self.output = ROOT / "output/pourhotwater_diagnosis/temporal_split"
        self.artifacts = ROOT / "artifacts/pourhotwater_diagnosis/temporal_split"
        self.config = HERE / "ir.yaml"
        self.base = self.artifacts / "final.pt"
        self.loader = None

    def configure(self):
        import yaml
        cfg = yaml.safe_load(BASE.config.read_bytes())
        assert (cfg["GLOBAL"]["RANDOM_SEED"], cfg["TRAINING"]["MAX_GAUSSIANS"],
                cfg["TRAINING"]["THERMAL_WEIGHT"], cfg["TRAINING"]["NUM_ITERATIONS"]) == (0, 1500000, .1, 30000)
        if self.config.exists():
            assert self.config.read_bytes() == BASE.config.read_bytes()
        else:
            self.config.write_bytes(BASE.config.read_bytes())
        edited = runtime_source()
        protocol = dict(base_train_sha256=digest(BASE.report / "train.json"), config_sha256=digest(self.config),
                        source_model_sha256=digest(MODEL), patched_module_sha256=hashlib.sha256(edited).hexdigest(),
                        manifest_sha256=digest(self.manifest), initial_ply_sha256=digest(self.data / "points3d.ply"))
        previous = BASE.verify_stage("train")
        assert protocol["initial_ply_sha256"] == previous["initial_points_sha256"]
        assert protocol["manifest_sha256"] == previous["manifest_sha256"]
        path = HERE / "protocol.json"
        if path.exists():
            assert read(path) == protocol
        else:
            save(path, protocol)

    def record(self, stage, **fields):
        if stage == "train":
            assert self.loader.loads == 1 and QUALNAME in sys.modules
            assert sys.modules[QUALNAME].__loader__ is self.loader
            sha = hashlib.sha256(self.loader.source).hexdigest()
            assert sha == read(HERE / "protocol.json")["patched_module_sha256"]
            fields.update(effective_model_sha256=sha, patched_module_loads=self.loader.loads)
        super().record(stage, protocol_sha256=digest(HERE / "protocol.json"), **fields)

    def train(self):
        assert QUALNAME not in sys.modules
        self.loader = SplitModule(runtime_source())
        sys.meta_path.insert(0, self.loader)
        try:
            self.gpu(False)
        finally:
            sys.meta_path.remove(self.loader)
        with self.base.open("rb+") as out:
            os.fsync(out.fileno())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("configure", "train", "native", "score"))
    stage = parser.parse_args().stage
    job = TemporalSplit()
    job.configure()
    if stage is None:
        os.environ.update(GENERALIZATION_GPU_AFFINITY_MASK="0x00ff0000", PYTHONUNBUFFERED="1",
                          PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1")
        for substage in ("train", "native", "score"):
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--stage", substage]
            directory = HERE / "process" / substage
            if not (directory / "exit.json").exists():
                launch(command, directory, substage, SCENE)
            assert verify_terminal(directory / "exit.json", command, substage, SCENE)["pid"] == job.verify_stage(substage)["pid"]
    elif stage == "train":
        job.train()
    elif stage == "native":
        render(job)
    elif stage == "score":
        from assess import score
        score(job)
