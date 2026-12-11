"""Verify candidate geometry, colors and scorer on archived native training predictions."""
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reports.dynamic_foreground_20261208.relocation.optimizer import select
from reports.dynamic_foreground_20261208.relocation.proposals import HERE, ROOT, SUITE, archive_path, read, save, sha, stereo


def verify(scene):
    geometry = read(SUITE/"geometry"/scene/"ready.json")
    data = Path(geometry["faster_dataset"])
    views = read(data/"alignment.json")["train"]
    receipt = read(SUITE/scene/"faster/render_base.json")["predictions"]["train"]
    archive = ROOT / "artifacts/dtg_cross_scene" / scene / "faster/base/train_rgb.zip"
    assert sha(archive) == receipt["sha256"]
    with np.load(archive_path(scene)) as stored:
        cloud = {name: stored[name] for name in stored.files}
    assert (np.diff(cloud["anchor"]) >= 0).all()
    errors = []
    for i in np.unique(cloud["anchor"]):
        lo, hi = np.searchsorted(cloud["anchor"], [i, i+1])
        pts = cloud["xyz"][lo:hi]
        xy = cloud["xy"][lo:hi]
        x, y = xy.T
        intrinsics, cam = stereo.camera(views[i])
        pp = (pts-cam[:3, 3]) @ cam[:3, :3] @ intrinsics.T
        assert (pp[:, 2] > 0).all() and (np.abs(cloud["t"][lo:hi]-views[i]["timestamp"])<1e-6).all()
        errors.append(np.abs(pp[:, :2]/pp[:, 2:]-xy).max())
        for band in ("rgb", "thermal"):
            with Image.open(data/band/views[i][band]) as im:
                assert np.array_equal(np.asarray(im.convert("RGB"))[y, x], cloud[band][lo:hi])
    assert max(errors) < .002
    probe = []
    with ZipFile(archive) as z:
        def prediction(i):
            with Image.open(BytesIO(z.read(f"{i:05d}.png"))) as im:
                return np.asarray(im.convert("RGB"))
        for group in range(4):
            ids, raw = select(cloud, np.unique(cloud["anchor"][cloud["batch"] == group]), prediction)
            assert np.all(raw >= 8) and (cloud["batch"][ids] == group).all()
            probe.append(dict(eligible=len(ids), raw_rms_u8_mean=float(raw.mean()),
                              dark_edge_fraction=float(cloud["dark"][ids].mean())))
    save(HERE/scene/"projection_check.json", dict(scene=scene, candidates=len(cloud["anchor"]),
        max_projection_error_pixels=float(max(errors)), both_training_colors_exact=True,
        train_archive_sha256=receipt["sha256"], final_frozen_native_scorer=probe, test_images_read=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    verify(cli.parse_args().scene)
