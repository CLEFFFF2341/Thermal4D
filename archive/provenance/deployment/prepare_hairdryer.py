"""Prepare the published DTG RGB split for the PlenopticVideoBlender reader."""
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

source = Path("dataset/dtg/HairDryerDark/rgb")
out = Path("dataset/dtg_prepared/HairDryerDark")
(out / "images").mkdir(parents=True, exist_ok=True)
read = lambda p: json.loads(p.read_text())
split = read(source / "dataset.json")
times = read(source / "metadata.json")
scene = read(source / "scene.json")
def normalize(x):
    return (x - np.array(scene["center"])) * scene["scale"]

assert set(split["train_ids"]).isdisjoint(split["val_ids"])
assert set(split["train_ids"] + split["val_ids"]) == set(split["ids"])
for subset,key in [("train","train_ids"),("test","val_ids")]:
    frames = []
    intrinsics = None
    for name in split[key]:
        cam = read(source / "camera" / (name+".json"))
        f = cam["focal_length"]/2
        cx,cy = np.array(cam["principal_point"])/2
        K = np.array([[f,cam["skew"]/2,cx],[0,f*cam["pixel_aspect_ratio"],cy],[0,0,1.]])
        assert intrinsics is None or np.allclose(K,intrinsics)
        intrinsics = K
        k1,k2,k3 = cam["radial_distortion"]
        d = np.array([k1,k2,*cam["tangential_distortion"],k3])
        im = cv2.imread(str(source/"images/2x"/(name+".png")))
        assert im.shape[:2] == (240,320)
        # Crop to the valid rect so padding cannot inflate test PSNR.
        rectified = cv2.undistort(im,K,d,None,K)
        pad = 12
        image = rectified[pad:-pad,pad:-pad]
        assert cv2.imwrite(str(out/"images"/(name+".png")),image)
        pose = np.eye(4)
        pose[:3,:3] = np.array(cam["orientation"]).T @ np.diag([1.,-1.,-1.])
        pose[:3,3] = normalize(cam["position"])
        frames.append(dict(file_path="images/"+name,time=times[name]["time_id"]/735,transform_matrix=pose.tolist()))
    meta = dict(w=320-2*pad,h=240-2*pad,fl_x=f,fl_y=K[1,1],cx=cx-pad,cy=cy-pad,frames=frames)
    (out/f"transforms_{subset}.json").write_text(json.dumps(meta))

with (source/"points3D.bin").open("rb") as stream:
    n, = struct.unpack("<Q",stream.read(8))
    pts = np.empty(n,dtype=[(k,"f4") for k in ("x","y","z")]+[(k,"u1") for k in ("red","green","blue")])
    for i in range(n):
        _,x,y,z,r,g,b,_,track = struct.unpack("<QdddBBBdQ",stream.read(51))
        pts[i] = (*normalize([x,y,z]),r,g,b)
        stream.seek(8*track,1)
PlyData([PlyElement.describe(pts,"vertex")]).write(str(out/"points3d.ply"))
