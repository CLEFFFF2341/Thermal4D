"""Matched IR-disabled control on the same PourHotWater split and 30k schedule."""
import argparse
import gc
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import Run, digest, read
from run_center_mixture_split import launch, verify_terminal

SCENE = "PourHotWater"
IR = ROOT / "reports/generalization_20261124" / SCENE / "faster"
LABEL = "pourhotwater_diagnosis/rgb_control"


class Control(Run):
    def __init__(self):
        super().__init__(SCENE)
        self.report = ROOT / "reports" / LABEL
        self.output = ROOT / "output" / LABEL
        self.artifacts = ROOT / "artifacts" / LABEL
        self.config = self.report / "rgb.yaml"
        self.base = self.artifacts / "base/final.pt"
        self.final = self.artifacts / "refined/final.pt"
        self.delta = self.artifacts / "delta.npz"

    def configure(self):
        import yaml
        original = read(IR / "train.json")
        assert digest(IR / "ir.yaml") == original["config_sha256"]
        assert digest(self.manifest) == original["manifest_sha256"]
        assert digest(self.data / "points3d.ply") == original["initial_points_sha256"]
        parameters = yaml.safe_load((IR / "ir.yaml").read_bytes())
        assert parameters["TRAINING"]["THERMAL_WEIGHT"] == .1
        assert parameters["TRAINING"]["MAX_GAUSSIANS"] == 1500000
        assert parameters["GLOBAL"]["RANDOM_SEED"] == 0
        parameters["TRAINING"]["THERMAL_WEIGHT"] = 0.0
        parameters["TRAINING"]["MODEL_NAME"] = SCENE + "_rgb_control"
        if self.config.is_file():
            assert parameters == yaml.safe_load(self.config.read_bytes())
        else:
            self.config.write_text(yaml.safe_dump(parameters, sort_keys=False),encoding="utf8")

    def refine_rgb(self):
        import numpy as np
        from gaussian_cpu_geometry import load_model
        from fit_native_rgb_polish import optimize, array_sha
        from render_rgb_thermal_centers import export_rgb
        train = self.verify_stage("train")
        assert train["thermal_weight"] == 0 and train["iterations"] == 30000
        start = time.monotonic()
        rows = [dict(rgb=str(self.data / "rgb" / r["rgb"]), c2w=r["c2w"],
                     timestamp=r["timestamp"], focal=r["focal"]) for r in self.split()["train"]]
        base = load_model(self.base, train["checkpoint_sha256"], rgb_only=True)
        hashes = {}
        delta, epochs = optimize(base, rows, hashes)
        assert len(epochs) == 3 and len(rows) == 808
        assert hashes == read(IR / "refine.json")["training_rgb_sha256"]
        assert all(digest(p)==h for p,h in hashes.items())
        np.savez_compressed(self.delta, delta_means=delta)
        with np.load(self.delta, allow_pickle=False) as weights:
            assert np.array_equal(weights["delta_means"], delta)
        seconds = time.monotonic() - start
        means = np.add(base["means"], delta, dtype=np.float32)
        del base, delta
        gc.collect()
        exported = export_rgb(self.base, train["checkpoint_sha256"], means, self.final)
        self.record("refine", source_checkpoint_sha256=train["checkpoint_sha256"], delta_sha256=digest(self.delta),
                    checkpoint_sha256=exported["sha256"], final_centers_sha256=array_sha(means), export=exported,
                    epochs=epochs, training_rgb_sha256=hashes, rgb_view_visits=3*len(rows),
                    thermal_images_opened=0, optimization_epochs=3, seconds=seconds)


def execute(stage):
    job = Control()
    job.configure()
    if stage == "train":
        job.gpu(False)
    elif stage == "refine":
        job.refine_rgb()
    else:
        from native import render
        render(job)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("configure", "train", "refine", "native"))
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    job = Control()
    job.configure()
    if args.stage == "configure":
        sys.exit(0)
    if args.worker:
        execute(args.stage)
    else:
        os.environ["PYTHONIOENCODING"] = "utf-8"
        os.environ["PYTHONFAULTHANDLER"] = "1"
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["GENERALIZATION_GPU_AFFINITY_MASK"] = read(IR/"train.json")["cpu_affinity_mask"]
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        proc = job.report/"process"/args.stage
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), args.stage, "--worker"]
        if not (proc/"exit.json").exists():
            launch(cmd, proc, args.stage, SCENE)
        receipt = verify_terminal(proc/"exit.json", cmd, args.stage, SCENE)
        assert job.verify_stage(args.stage)["pid"] == receipt["pid"]
