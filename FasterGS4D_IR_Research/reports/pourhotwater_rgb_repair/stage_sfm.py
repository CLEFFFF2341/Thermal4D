"""Expose the archived RGB SfM cameras and selected seed cloud to the native data loader."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SFM = ROOT / "reports/pourhotwater_rgb_sfm"
ORIGINAL = ROOT / "data/generalization_20261124/PourHotWater"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stage(dense):
    dest = (ROOT / "output/pourhotwater_rgb_repair/dense_dataset" if dense else
            ROOT / ".runtime/pourhotwater_rgb_sfm/static_keyframes/ready")
    dest.mkdir(parents=True,exist_ok=True)
    solution = json.loads((SFM / "registration.json").read_bytes())
    calibration = SFM / "dataset/alignment.json"
    assert digest(calibration) == solution["alignment_sha256"]
    cloud = (ROOT / "reports/pourhotwater_sfm_anchors/points3d.ply" if dense else SFM / "dataset/points3d.ply")
    for name,path in (("alignment.json",calibration),("points3d.ply",cloud)):
        target = dest / name
        if target.exists():
            if digest(target) != digest(path):
                raise ValueError(f"Conflicting input already exists: {target}")
        else:
            target.hardlink_to(path)
    ref = ORIGINAL / "rgb"
    link = dest / "rgb"
    if not link.exists():
        if os.name == "nt":
            env = dict(os.environ, RGB_STAGE_LINK=str(link), RGB_STAGE_SOURCE=str(ref))
            subprocess.run(["powershell","-NoProfile","-Command",
                            "New-Item -ItemType Junction -Path $env:RGB_STAGE_LINK -Target $env:RGB_STAGE_SOURCE -ErrorAction Stop | Out-Null"],
                           env=env,check=True)
        else:
            link.symlink_to(ref,target_is_directory=True)
    assert link.samefile(ref)
    print(dest, digest(calibration), digest(cloud))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true")
    stage(parser.parse_args().dense)
