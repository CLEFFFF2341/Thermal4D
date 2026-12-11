"""Choose one complete 30k native FasterGS4D SfM initialization by training PSNR."""
import hashlib
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ("pourhotwater_sfm_rgb_s0","pourhotwater_sfm_dense_rgb_s0")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    entries = {}
    for name in NAMES:
        run = json.loads((ROOT/"reports"/name/"run.json").read_bytes())
        cfg = yaml.safe_load((ROOT/"configs"/(name+".yaml")).read_bytes())
        training = HERE/name/"train_30000.json"
        result = json.loads(training.read_bytes())
        assert result["iterations"] == run["iterations"] == 30000
        assert result["split"]=="train" and result["score"]["all"]["frames"]==808
        assert result["config_sha256"] == run["config_sha256"] and cfg["TRAINING"]["THERMAL_WEIGHT"]==0
        assert result["checkpoint_sha256"] == run["checkpoint"]["sha256"]
        data = Path(cfg["DATASET"]["PATH"])
        entries[name] = dict(train_psnr=result["score"]["all"]["psnr_db"],train_scores_sha256=digest(training),
                             config_sha256=result["config_sha256"],checkpoint_sha256=result["checkpoint_sha256"],
                             cameras_sha256=digest(data/"alignment.json"),initial_points_sha256=digest(data/"points3d.ply"))
    assert len({e["cameras_sha256"] for e in entries.values()})==1
    winner = max(entries,key=lambda name:entries[name]["train_psnr"])
    decision = dict(candidates=entries,selected=winner, criterion="highest mean training-view RGB PSNR of 808 frames",
                    protocol_sha256=digest(HERE/"SFM_PROTOCOL_zh.md"))
    out = HERE/"selection.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == decision
    else:
        out.write_text(json.dumps(decision, indent=2)+"\n",encoding="utf8")
    print(winner)


if __name__ == "__main__":
    main()
