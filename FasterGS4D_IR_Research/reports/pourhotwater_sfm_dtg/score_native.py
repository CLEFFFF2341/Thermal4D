"""Run stock DTG/render.py, checking the cameras and tensors at the native rasterizer boundary."""
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch
import gaussian_renderer


def main():
    root = Path(__file__).resolve().parents[2]
    alignment = json.loads((root / "reports/pourhotwater_rgb_sfm/dataset/alignment.json").read_bytes())
    views = alignment["train"] + alignment["test"]
    native_render = gaussian_renderer.render
    count = 0
    background = None

    def verified_render(view, gaussians, pipeline, bg, **kwargs):
        nonlocal count, background
        row = views[count]
        assert Path(view.image_name).name == row["rgb"] and abs(view.time - row["timestamp"]) < 1e-7
        assert (view.image_width, view.image_height) == (320, 240)
        c2w = np.asarray(row["c2w"])
        assert np.allclose(view.R, c2w[:3,:3], atol=1e-6, rtol=0)
        assert np.allclose(view.T, -c2w[:3,3] @ c2w[:3,:3], atol=3e-6, rtol=0)
        assert abs(view.image_width / (2*math.tan(view.FoVx/2)) - row["focal"]) < 1e-4
        assert abs(view.image_height / (2*math.tan(view.FoVy/2)) - row["focal"]) < 1e-4
        assert kwargs["iter"] == 30000 and kwargs["modality_stage"] == "D"
        if count == 0:
            background = bg.detach().cpu().tolist()
        output = native_render(view, gaussians, pipeline, bg, **kwargs)
        for key in ("render_rgb", "render_thermal"):
            image = output[key]
            assert image.is_cuda and image.shape == (3, 240, 320) and torch.isfinite(image).all().item()
        count += 1
        return output

    destination = Path(sys.argv[sys.argv.index("--model_path")+1])
    with patch.object(gaussian_renderer, "render", verified_render):
        runpy.run_path(str(root.parent / "DTG/render.py"), run_name="__main__")
    assert count == len(views) == 1616
    (destination / "native_camera_checks.json").write_text(json.dumps(
        dict(verified_train_and_test_views=count, finite_rgb_and_thermal=True, background_rgb=background)
    )+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
