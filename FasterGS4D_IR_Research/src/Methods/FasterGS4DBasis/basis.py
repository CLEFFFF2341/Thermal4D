"""Low-rank per-Gaussian deformation with time knots shared by all points."""
import math
import torch
from torch import nn


class TimeBasis(nn.Module):
    def __init__(self, rank, knots):
        super().__init__()
        if rank < 2 or knots < 2:
            raise ValueError("A temporal basis needs at least two components and knots")
        # Nonzero, smooth initial curves give zero-initialized per-point mixtures a first-step gradient.
        time = torch.linspace(0., 1., knots)[:, None, None]
        comp = torch.arange(rank, dtype=time.dtype)[None, :, None]
        channel = torch.arange(10, dtype=time.dtype)[None, None, :]
        angle = math.pi * (1 + comp % 8) * time + .67 * comp + 1.15 * channel
        scales = time.new_tensor([.25, .25, .25, 1., .2, .2, .2, .15, .15, .15])
        self.curves = nn.Parameter((angle.cos() * scales).contiguous())
        self.register_buffer("clock", torch.tensor([0., 1.]))
        self.bounds = (0., 1.)

    @torch.no_grad()
    def set_bounds(self, start, end):
        if end <= start:
            raise ValueError("Empty training timestamp range")
        self.bounds = (float(start), float(end))
        self.clock.copy_(self.clock.new_tensor(self.bounds))

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.bounds = tuple(self.clock.detach().cpu().tolist())

    def forward(self, coefficients, timestamp):
        lo, hi = self.bounds
        s = max(0., min(1., (float(timestamp) - lo) / (hi - lo))) * (len(self.curves) - 1)
        i = min(int(s), len(self.curves) - 2)
        return coefficients @ torch.lerp(self.curves[i], self.curves[i + 1], s - i)


def hamilton(a, b):
    aw, ax, ay, az = a.unbind(1)
    bw, bx, by, bz = b.unbind(1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by+ay*bw+az*bx-ax*bz, aw*bz+az*bw+ax*by-ay*bx), dim=1)


def conjugate_spatial(q):
    return torch.cat((q[:, :3], -q[:, 3:]), dim=1)


def child_indices(selection, spatial_log_scales, small_limit):
    small = spatial_log_scales.max(dim=1).values <= math.log(small_limit)
    cloned = (selection & small).nonzero().flatten()
    split = (selection & ~small).nonzero().flatten()
    # Native model appends clones, then its first set of split children, then the second set.
    return torch.cat((cloned, split, split))
