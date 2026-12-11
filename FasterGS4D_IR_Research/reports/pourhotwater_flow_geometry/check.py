"""CPU direction, projection, visibility and gradient checks for the training-only flow objective."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"src/Methods/FasterGS4DFlow"),str(ROOT/"deployment")]
from Cameras.Perspective import PerspectiveCamera
from Datasets.utils import View
from observations import geometry_loss, project, visible_centers
from prepare_pourhotwater_flow import CACHE, DATA
from ir_temporal_anchors import GRID, warp


class Camera:
    cam_to_screen = PerspectiveCamera.cam_to_screen
    width, height, focal_x, focal_y = 320, 240, 400., 400.
    center_x, center_y = width/2, height/2
    near_plane, far_plane = .2, 100.
    distortion = None


class Pose:
    camera = Camera()
    project_points = View.project_points
    world_to_cam = View.world_to_cam
    def __init__(self,t,center,rotation):
        self.timestamp, self.position, self.rotation = t,center,rotation


def main():
    class Translation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.velocity = torch.nn.Parameter(torch.zeros(3))
        def forward(self,x,t):
            return x + t*self.velocity

    dtype = torch.float32
    a = Pose(0., torch.zeros(3), torch.eye(3))
    b = Pose(1., torch.tensor([.025,0.,0.]), torch.eye(3))
    xyz = torch.tensor([[.1,.05,5.],[.2,.1,10.],[.4,.2,5.]],dtype=dtype)
    uv, visible = visible_centers(a,xyz)
    assert visible.tolist()==[True,False,True]
    np.testing.assert_allclose(uv[0].numpy(), [167.5,123.5])
    grid = Translation()
    packed = torch.zeros(240,320,3,dtype=torch.int16)
    packed[...,0], packed[...,2] = 6*32, 1
    loss,count = geometry_loss(grid,xyz,torch.ones(3,1),a,b,packed,16,1)
    initial_penalty = loss.item()
    loss.backward()
    assert count == 2 and grid.velocity.grad[0] < 0
    grid.velocity.data[0] = .1
    exact,_ = geometry_loss(grid,xyz,torch.ones(3,1),a,b,packed,16,1)
    assert exact.item() < 1e-5

    manifest = json.loads((DATA/"alignment.json").read_bytes())["train"]
    cache = np.load(CACHE/"flow.npy",mmap_mode="r")
    meta = json.loads((CACHE/"manifest.json").read_bytes())
    checks = []
    generator = np.random.default_rng(18)
    worst_uv_error = 0.
    for i in (40,41,200,201,400,401,760,761):
        pose = np.asarray(manifest[i]["c2w"])
        view = Pose(manifest[i]["timestamp"], torch.from_numpy(pose[:3,3]), torch.from_numpy(pose[:3,:3]))
        view.camera = Camera()
        view.camera.focal_x = view.camera.focal_y = manifest[i]["focal"]
        camera_points = generator.normal(size=(256,3))
        camera_points[:,2] = generator.uniform(2,10,len(camera_points))
        world = camera_points @ pose[:3,:3].T + pose[:3,3]
        uv = project(view,torch.from_numpy(world))[0].numpy()
        truth = camera_points[:,:2]/camera_points[:,2:] * manifest[i]["focal"] + np.array([159.5,119.5])
        worst_uv_error = max(worst_uv_error,float(np.abs(uv-truth).max()))
        for sign in range(2):
            p,q = (i+2,i) if sign else (i,i+2)
            src,dst = [cv2.imread(str(DATA/"rgb"/manifest[k]["rgb"])).astype(np.float32) for k in (p,q)]
            field = cache[i,sign,:,:,:2].astype(np.float32)/32
            mask = cache[i,sign,:,:,2].astype(bool)
            def mae(x): return float(np.abs(x-src)[mask].mean())
            checks.append(dict(source=p,target=q,valid_fraction=float(mask.mean()),unchanged=mae(dst),
                               forward=mae(warp(dst,GRID+field)),reversed_sign=mae(warp(dst,GRID-field))))
    assert worst_uv_error < 2e-4
    assert all(r["forward"]<r["unchanged"] and r["forward"]<r["reversed_sign"] for r in checks)
    values = dict(initial_synthetic_penalty_pixels=initial_penalty,correct_synthetic_penalty_pixels=exact.item(),
                  retained_source_centers=count,analytic_projection_max_error_px=worst_uv_error,
                  flow_cache_sha256=meta["flow_sha256"],valid_fraction=meta["valid_fraction"],
                  prepare_script_sha256=meta["prepare_sha256"],training_pairs=checks)
    (HERE/"check.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("passed",count,initial_penalty,exact.item(),worst_uv_error)


if __name__ == "__main__":
    main()
