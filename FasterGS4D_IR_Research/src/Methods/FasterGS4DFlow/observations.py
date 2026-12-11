"""Project canonical primitives and compare their screen displacements with training optical flow."""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=1)
def flow_cache(path):
    # Kept outside the trainer so framework checkpoint pickles never embed the cache.
    return np.load(path, mmap_mode="r", allow_pickle=False)


def project(view, positions):
    uv, depth, valid = view.project_points(positions)
    # The rasterizer uses pixel centers at i+0.5; OpenCV DIS uses centers at i.
    return uv - .5, depth, valid


def visible_centers(view, positions):
    uv, z, inside = project(view, positions)
    h,w = view.camera.height, view.camera.width
    inside &= (uv[:,0]>=1) & (uv[:,0]<w-2) & (uv[:,1]>=1) & (uv[:,1]<h-2)
    # Approximate the front layer with opaque Gaussian centers in 3-pixel bins.
    tile_w, tile_h = (w+2)//3, (h+2)//3
    tiles = (uv / 3).floor().long()
    ids = tiles[:,0].clamp(0,tile_w-1) + tile_w*tiles[:,1].clamp(0,tile_h-1)
    nearest = z.new_full((tile_h*tile_w,), torch.inf)
    nearest.scatter_reduce_(0, ids, torch.where(inside, z, torch.inf), reduce="amin")
    near = nearest[ids]
    return uv, inside & (z <= near*1.015 + .015)


def sample_flow(packed, uv):
    h,w = packed.shape[:2]
    coords = 2 * uv / uv.new_tensor([w-1, h-1]) - 1
    sampled = F.grid_sample(packed.permute(2,0,1)[None].float(), coords.reshape(1,1,-1,2),
                            mode="bilinear", padding_mode="zeros", align_corners=True)[0,:,0].T
    return sampled[:,:2] / 32, sampled[:,2] > .99


def geometry_loss(grid, means, opacities, source, target, packed, count, seed):
    # Only the displacement grid receives this supervision. Geometry and opacity
    # remain optimized by the ordinary photometric objective.
    with torch.no_grad():
        xyz = means.detach()[opacities.detach().flatten() >= .1]
        if len(xyz) == 0:
            return None, 0
        uv0, front0 = visible_centers(source, grid(xyz, source.timestamp))
        _, front1 = visible_centers(target, grid(xyz, target.timestamp))
        observations, reliable = sample_flow(packed, uv0)
        keep = (front0 & front1 & reliable).nonzero().flatten()
        if len(keep) > count:
            generator = torch.Generator(device=keep.device).manual_seed(seed)
            keep = keep[torch.randperm(len(keep), generator=generator, device=keep.device)[:count]]
        if len(keep) == 0:
            return None, 0
        xyz, observations = xyz[keep], observations[keep]
    first = project(source, grid(xyz,source.timestamp))[0]
    second = project(target, grid(xyz,target.timestamp))[0]
    residual = second-first-observations
    # Charbonnier robust endpoint error, in pixels with a half-pixel transition.
    return ((residual.square().sum(dim=-1)+.25).sqrt()-.5).mean(), len(keep)
