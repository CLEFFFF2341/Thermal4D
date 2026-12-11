"""Run a second native baseline from initialization to qualify any chosen change."""
import argparse
import os
from pathlib import Path
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
sys.path.insert(0, str(ROOT / "reports/pourhotwater_diagnosis"))
from generalization_faster import Run, digest
from capacity.control import render, score
from run_center_mixture_split import launch, verify_terminal


class Baseline(Run):
    def __init__(self):
        super().__init__("PourHotWater")
        self.report = HERE
        self.config = HERE / "ir.yaml"
        self.output = ROOT / "output/pourhotwater_training_controls/seed1_baseline"
        self.artifacts = ROOT / "artifacts/pourhotwater_training_controls/seed1_baseline"
        self.base = self.artifacts / "final.pt"

    def configure(self):
        original = Run(self.scene)
        reference = original.verify_stage("train")
        assert digest(original.config) == reference["config_sha256"]
        config = yaml.safe_load(original.config.read_bytes())
        assert config["GLOBAL"]["RANDOM_SEED"] == 0 and config["TRAINING"]["NUM_ITERATIONS"] == 30000
        config["GLOBAL"]["RANDOM_SEED"] = 1
        config["TRAINING"]["MODEL_NAME"] = "PourHotWater_ir_seed1_baseline"
        content = yaml.safe_dump(config, sort_keys=False)
        if self.config.exists():
            assert self.config.read_text(encoding="utf-8") == content
        else:
            self.config.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("configure", "train", "native", "score"))
    stage = parser.parse_args().stage
    job = Baseline()
    job.configure()
    if stage == "configure":
        return
    if stage == "train":
        job.gpu(False)
    elif stage == "native":
        render(job)
    elif stage == "score":
        score(job)
    else:
        os.environ.update(GENERALIZATION_GPU_AFFINITY_MASK="0x00ff0000", PYTHONUNBUFFERED="1",
                          PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1")
        for name in ("train", "native", "score"):
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--stage", name]
            directory = job.report / "process" / name
            if not (directory / "exit.json").exists():
                launch(command, directory, name, job.scene)
            receipt = verify_terminal(directory / "exit.json", command, name, job.scene)
            assert receipt["pid"] == job.verify_stage(name)["pid"]


if __name__ == "__main__":
    main()
