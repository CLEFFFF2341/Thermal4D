"""Verify the inference export against the terminal optimizer checkpoint and archive its recovery state."""
from pathlib import Path
import sys
import zipfile

import numpy as np
from plyfile import PlyData
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"deployment"))
from archive_generalization_dtg import verify_export
from audit_dtg_finite_checkpoint import audit
from generalization_faster import digest, read, save


def main():
    model = ROOT/"output/pourhotwater_sfm_dtg/base"
    archive = ROOT/"artifacts/pourhotwater_sfm_dtg"
    receipt = read(HERE/"train.json")
    assert receipt["iterations"] == 30000
    for rel, signature in receipt["files"].items():
        assert digest(archive/"base"/rel) == signature == digest(model/rel)
    checkpoint = model/"chkpnt30000.pth"
    rng = model/"chkpnt30000.rng.pt"
    finite = audit(checkpoint)
    assert finite["step"] == 30000 and finite["sha256"] == receipt["full_checkpoint_sha256"]
    invalid = {n:t["nonfinite"] for n,t in finite["tensors"].items() if t["nonfinite"]}
    for name, count in invalid.items():
        assert name.endswith("/exp_avg_sq") and finite["tensors"][name]["positive_infinity"] == count
    sidecar = torch.load(rng, weights_only=False, map_location="cpu")
    assert sidecar["iteration"] == 30000 and sidecar["model_sha256"] == finite["sha256"]
    assert digest(rng) == receipt["rng_sidecar_sha256"]
    points = PlyData.read(model/"point_cloud/iteration_30000/point_cloud.ply")["vertex"].data
    assert len(points) == finite["points"] and all(np.isfinite(points[n]).all() for n in points.dtype.names)
    exported = verify_export(model, points)
    folder = archive/"training_state"
    folder.mkdir(parents=True, exist_ok=True)
    for src in (checkpoint, rng):
        target = folder/src.name
        if not target.exists():
            target.hardlink_to(src)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
        assert digest(target) == digest(src)
    save(HERE/"state_audit.json", dict(train_receipt_sha256=digest(HERE/"train.json"),
         verified_export=exported, model_optimizer_and_stats_elements=finite["elements"],
         nonfinite_checkpoint_fields=invalid, checkpoint_sha256=finite["sha256"],
         rng_sidecar_sha256=receipt["rng_sidecar_sha256"], full_state_zip_crc_passed=True))
    print(exported, invalid)


if __name__ == "__main__":
    main()
