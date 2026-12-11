"""Archive the corrected-camera, IR-supervised 30k checkpoint after verifying its training receipt."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import digest, read


def main():
    name = "pourhotwater_sfm_ir_s0"
    run = read(ROOT / "reports" / name / "run.json")
    assert run["iterations"] == 30000 and run["resumed_from"] is None
    assert run["thermal_weight"] == 0.1 and run["seed"] == 0
    assert run["train_views"] == run["eval_views"] == 808
    assert run["config_unchanged"] and not run["sources_changed_during_run"]
    assert run["config_sha256"] == digest(ROOT / "configs" / (name + ".yaml"))
    source = Path(run["checkpoint"]["path"])
    target = ROOT / "artifacts/pourhotwater_sfm_ir_refine/base/final.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        assert digest(source) == run["checkpoint"]["sha256"]
        try:
            target.hardlink_to(source)
        except OSError:
            temporary = target.with_suffix(".partial")
            shutil.copyfile(source, temporary)
            assert digest(temporary) == run["checkpoint"]["sha256"]
            temporary.replace(target)
    assert digest(target) == run["checkpoint"]["sha256"]
    print(target, run["checkpoint"]["sha256"])


if __name__ == "__main__":
    main()
