"""Persistent Gaussian primitives moved by a shared continuous space-time displacement grid."""
import math

import torch
from torch.nn import functional as F


class CanonicalGrid(torch.nn.Module):
    def __init__(self, spatial_resolution: int, temporal_resolution: int):
        super().__init__()
        if min(spatial_resolution, temporal_resolution) < 2:
            raise ValueError("Each grid axis needs at least two control points")
        self.displacements = torch.nn.Parameter(torch.zeros(temporal_resolution, 3, spatial_resolution,
                                                             spatial_resolution, spatial_resolution))
        self.register_buffer("center", torch.zeros(3))
        self.register_buffer("half_extent", torch.ones(3))
        # Python scalars avoid device synchronization for each camera.
        self.register_buffer("time_range", torch.tensor([0., 1.]))
        self._time_bounds = (0., 1.)

    @torch.no_grad()
    def initialize(self, positions, start_time, end_time):
        if end_time <= start_time:
            raise ValueError("Canonical motion requires a nonempty time interval")
        bounds = torch.quantile(positions, positions.new_tensor([0.02, 0.98]), dim=0)
        self.center.copy_(bounds.mean(0))
        self.half_extent.copy_((bounds[1] - bounds[0]).clamp_min(1e-4) / 2)
        self.time_range.copy_(self.time_range.new_tensor([start_time, end_time]))
        self._time_bounds = (float(start_time), float(end_time))

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._time_bounds = tuple(self.time_range.detach().cpu().tolist())

    def forward(self, positions, timestamp):
        lo, hi = self._time_bounds
        t = min(1., max(0., (float(timestamp) - lo) / (hi - lo))) * (len(self.displacements) - 1)
        index = min(math.floor(t), len(self.displacements) - 2)
        grid = torch.lerp(self.displacements[index], self.displacements[index + 1], t - index)
        coordinates = ((positions - self.center) / self.half_extent).reshape(1, 1, 1, -1, 3)
        offsets = F.grid_sample(grid.unsqueeze(0), coordinates, mode="bilinear",
                                padding_mode="border", align_corners=True)
        return (positions + offsets.reshape(3, -1).T).contiguous()


def spatial_rotation_right(left):
    # For the native (x,y,z,t) isoclinic basis these conjugate factors
    # produce R[3,:] = R[:,3] = (0,0,0,1), leaving a full 3D rotation.
    return torch.cat((left[:, :3], -left[:, 3:4]), dim=1)
