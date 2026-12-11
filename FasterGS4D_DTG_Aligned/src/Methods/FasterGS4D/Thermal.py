"""Load only official training-side DTG thermal PNGs, rectified like the RGB baseline."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def load_targets(rgb_root, thermal_root, *, evaluation=False):
    rgb_root, thermal_root = Path(rgb_root), Path(thermal_root)
    subset = "test" if evaluation else "train"
    if (rgb_root / "alignment.json").is_file():
        manifest = json.loads((rgb_root / "alignment.json").read_text())
        images = []
        for frame in manifest[subset]:
            with Image.open(thermal_root / frame["thermal"]) as image:
                if image.size != (manifest["width"], manifest["height"]):
                    raise ValueError(f"Unexpected thermal image size for {frame['thermal']}")
                images.append(torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1))
        return torch.stack(images)
    frames = json.loads((rgb_root / f"transforms_{subset}.json").read_text())["frames"]
    permitted = set(json.loads((thermal_root / "dataset.json").read_text())["val_ids" if evaluation else "train_ids"])
    targets = []
    for frame in frames:
        name = Path(frame["file_path"]).name.replace("_rgb_", "_thermal_")
        if name not in permitted:
            raise ValueError(f"Unpaired training view: {name}")
        cam = json.loads((thermal_root / "camera" / (name + ".json")).read_text())
        f = cam["focal_length"] / 2
        cx, cy = np.array(cam["principal_point"]) / 2
        K = np.array([[f,cam["skew"]/2,cx],[0,f*cam["pixel_aspect_ratio"],cy],[0,0,1.]])
        k1,k2,k3 = cam["radial_distortion"]
        im = cv2.imread(str(thermal_root / "images/2x" / (name + ".png")))
        im = cv2.undistort(im,K,np.array([k1,k2,*cam["tangential_distortion"],k3]))[12:-12,12:-12]
        targets.append(torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1))
    if len(targets) != len(permitted):
        raise ValueError("Incomplete thermal split")
    return torch.stack(targets)
