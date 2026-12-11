"""Score the two official scenes after both independent model runs publish the required inputs."""
import os
import sys
import time
from pathlib import Path

from run_center_mixture_split import ROOT, launch, read, verify_terminal

STUDY = "generalization_20261124"
SCENES = ("Heatingtable", "PourHotWater")
ENTRY = Path(__file__).with_name("generalization_score.py").resolve()


def wait_for(paths):
    while not all(p.is_file() for p in paths):
        time.sleep(10)


def score(scene, stage):
    report = ROOT / "reports" / STUDY / scene
    evaluation = report / "native_evaluation"
    manifest = ROOT / "data" / STUDY / scene / "alignment.json"
    if stage == "quality":
        terminals = [report / "dtg/process/render/exit.json", report / "faster/process/refined_native/exit.json"]
        wait_for([report / "dtg/render.json", report / "faster/refined_native.json", *terminals])
        assert all(read(p)["actual_exit_code"] == 0 for p in terminals)
    else:
        wait_for([evaluation / "quality/result.json"])
    process = evaluation / "score_process" / stage
    terminal = process / "exit.json"
    cmd = [sys.executable, "-B", str(ENTRY), scene, str(manifest), "--stage", stage, "--native"]
    if not terminal.exists():
        print(f"Scoring {scene} {stage}", flush=True)
        launch(cmd, process, stage, scene)
    verify_terminal(terminal, cmd, stage, scene)
    result = evaluation / stage / "result.json"
    if read(result)["scene"] != scene:
        raise ValueError(f"Unexpected result at {result}")


if __name__ == "__main__":
    os.environ["PYTHONUNBUFFERED"] = "1"
    for phase in ("quality", "lpips"):
        for scene_name in SCENES:
            score(scene_name, phase)
