"""Verify every camera in the installed DTG renderer against the common alignment."""
import json
import math
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import gaussian_renderer
import numpy as np
import torch

alignment = json.loads(Path(os.environ["DTG_ALIGNMENT"]).read_bytes())
views = alignment["train"] + alignment["test"]
render = gaussian_renderer.render
count = 0
max_pose_error = 0.0


def verified(view, gaussians, pipeline, bg, **kwargs):
    global count, max_pose_error
    row = views[count]
    c2w = np.asarray(row["c2w"])
    rotation = np.asarray(view.R)
    translation = np.asarray(view.T)
    error = max(np.max(np.abs(rotation-c2w[:3,:3])),np.max(np.abs(translation+c2w[:3,3]@c2w[:3,:3])))
    max_pose_error = max(max_pose_error, float(error))
    assert error < 5e-6 and Path(view.image_name).name == row["rgb"] and abs(view.time-row["timestamp"]) < 1e-6
    assert (view.image_width,view.image_height)==(320,240) and kwargs["iter"]==30000 and kwargs["modality_stage"]=="D"
    for size,fov in ((320,view.FoVx),(240,view.FoVy)):
        assert abs(size/(2*math.tan(fov/2))-row["focal"]) < 2e-4
    result = render(view, gaussians, pipeline, bg, **kwargs)
    for key in ("render_rgb","render_thermal"):
        image=result[key]
        assert image.is_cuda and image.shape==(3,240,320) and torch.isfinite(image).all().item()
    count += 1
    return result


if __name__ == "__main__":
    dest=Path(sys.argv[sys.argv.index("--model_path")+1])
    with patch.object(gaussian_renderer,"render",verified):
        runpy.run_path(str(Path.cwd()/"render.py"),run_name="__main__")
    assert count == len(views)
    (dest/"native_camera_checks.json").write_text(json.dumps(dict(verified_views=count,max_pose_error=max_pose_error,
        finite_rgb_and_thermal=True)),encoding="utf8")

