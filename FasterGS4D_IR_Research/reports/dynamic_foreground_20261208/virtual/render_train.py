"""Render the original training views of a frozen candidate for diagnostic and seed comparisons."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.dynamic_foreground_20261208.virtual.run import ROOT, SUITE, native_framework, read, save, sha


def render(receipt):
    r = read(receipt)
    destination = ROOT / r["predictions"]["test"]["path"]
    checkpoint = ROOT / r.get("checkpoint_path", destination.with_name("final.pt"))
    assert sha(checkpoint) == r["checkpoint_sha256"]
    target = destination.with_name("train_rgb.zip")
    result = receipt.with_name("render_train.json")
    if result.exists():
        assert sha(target) == read(result)["sha256"] and read(result)["checkpoint_sha256"] == sha(checkpoint)
        return
    geo = read(SUITE / "geometry" / r["scene"] / "ready.json")
    data = Path(geo["faster_dataset"])
    assert sha(data / "alignment.json") == r["cameras_sha256"]
    rows = read(data / "alignment.json")["train"]
    config = receipt.with_name("config.yaml")
    started = time.monotonic()
    with native_framework(config) as (torch, framework, datasets, methods):
        views = datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE,data).data["train"]
        model = methods.get_model("FasterGS4D",checkpoint=str(checkpoint)).eval()
        assert model.num_iterations_trained == 30000
        renderer = methods.get_renderer("FasterGS4D",model)
        with ZipFile(target.with_suffix(".pending"),"w") as out, torch.inference_mode():
            for i,(view,row) in enumerate(zip(views,rows,strict=True)):
                assert view._rgb.path.name == row["rgb"] and abs(view.timestamp-row["timestamp"]) < 1e-7
                assert np.allclose(view.c2w_numpy[:3],np.array(row["c2w"])[:3],atol=1e-6,rtol=0)
                assert abs(view.camera.focal_x-row["focal"]) < 1e-6
                image = renderer.render_image_inference(view,to_chw=True)["rgb"]
                assert image.shape == (3,240,320) and torch.isfinite(image).all()
                rgb = image.mul(255).add_(.5).clamp_(0,255).to(torch.uint8).permute(1,2,0).cpu().numpy()
                f = BytesIO()
                Image.fromarray(rgb).save(f,format="PNG")
                out.writestr(ZipInfo(f"{i:05d}.png"),f.getvalue())
    os.replace(target.with_suffix(".pending"),target)
    save(result,dict(scene=r["scene"],method=r["method"],seed=r["seed"],checkpoint_sha256=sha(checkpoint),
                     cameras_sha256=r["cameras_sha256"],split="train",frames=len(rows),
                     archive=target.relative_to(ROOT).as_posix(),sha256=sha(target),rgb_targets_opened=0,
                     seconds=time.monotonic()-started))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    render(p.parse_args().receipt.resolve())
