"""Differentiable SH-to-DC prototype, separate from the native geometry path.

The conditional position uses the native SO(4) convention and the full chain
through means, four log scales, and both normalized isoclinic rotations. Only
the covariance's last column is formed. This is a Torch arithmetic reference,
not a promise of bitwise equivalence with CUDA/FMA or a trained algorithm.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

C0 = 0.28209479177387814
C1 = 0.48860251190291987
ROTATION_NORM_SQUARED_MINIMUM = 1e-8


def _require(condition, message: str) -> None:
    # Validation may synchronize a CUDA Tensor. It never changes the returned
    # differentiable values, substitutes an epsilon, or supplies a gradient.
    if not bool(condition):
        raise ValueError(message)


def _normalized_rotation(rotation: Tensor, name: str) -> Tensor:
    norm_squared = (rotation * rotation).sum(dim=-1, keepdim=True)
    _require(torch.isfinite(norm_squared).all(), name + ' squared norm is nonfinite')
    _require((norm_squared >= ROTATION_NORM_SQUARED_MINIMUM).all(), name + ' squared norm is below 1e-8')
    return rotation / torch.sqrt(norm_squared)


def _conditional_position(spatial_means: Tensor, temporal_means: Tensor,
                          spatial_scales: Tensor, temporal_scales: Tensor,
                          left: Tensor, right: Tensor, timestamp: Tensor) -> Tensor:
    """Compute Sigma_xt and Sigma_tt from rows of L(left) @ R(right).

    Expanded entries exactly follow kernels_forward.cuh's matrix convention.
    Row-wise products avoid materializing either N x 4 x 4 covariance or R.
    """
    a, b, c, d = _normalized_rotation(left, 'left').unbind(-1)
    p, q, r, s = _normalized_rotation(right, 'right').unbind(-1)
    time_row = torch.stack((a*s+b*r-c*q+d*p, a*r-b*s-c*p-d*q,
                            -a*q+b*p-c*s-d*r, a*p+b*q+c*r-d*s), dim=-1)
    variance = torch.exp(2.0 * torch.cat((spatial_scales, temporal_scales), dim=-1))
    _require(torch.isfinite(variance).all(), 'Scale variance is nonfinite')
    weighted_time_row = variance * time_row
    temporal_variance = (time_row * weighted_time_row).sum(dim=-1, keepdim=True)
    _require(torch.isfinite(temporal_variance).all() and (temporal_variance > 0.).all(),
             'Conditional time variance must be finite and positive')
    row_x = torch.stack((a*p-b*q-c*r-d*s, -a*q-b*p+c*s-d*r,
                         -a*r-b*s-c*p+d*q, -a*s+b*r-c*q-d*p), dim=-1)
    row_y = torch.stack((a*q+b*p+c*s-d*r, a*p-b*q+c*r+d*s,
                         a*s-b*r-c*q-d*p, -a*r-b*s+c*p-d*q), dim=-1)
    row_z = torch.stack((a*r-b*s+c*p+d*q, -a*s-b*r-c*q+d*p,
                         a*p+b*q-c*r+d*s, a*q-b*p-c*s-d*r), dim=-1)
    cross = torch.stack(((row_x * weighted_time_row).sum(-1),
                         (row_y * weighted_time_row).sum(-1),
                         (row_z * weighted_time_row).sum(-1)), dim=-1)
    return spatial_means + (cross / temporal_variance) * (timestamp - temporal_means)


def _sh_color(direction: Tensor, sh0: Tensor, shrest: Tensor, active_bases: int) -> Tensor:
    color = 0.5 + C0 * sh0[:, 0, :]
    if active_bases == 1:
        return color
    x, y, z = (direction[:, i:i+1] for i in range(3))
    color = color - C1*y*shrest[:, 0] + C1*z*shrest[:, 1] - C1*x*shrest[:, 2]
    if active_bases > 4:
        xx, yy, zz, xy = x*x, y*y, z*z, x*y
        color = (color + 1.0925484305920792*xy*shrest[:, 3]
                 - 1.0925484305920792*y*z*shrest[:, 4]
                 + (0.94617469575755997*zz - 0.31539156525251999)*shrest[:, 5]
                 - 1.0925484305920792*x*z*shrest[:, 6]
                 + 0.54627421529603959*(xx-yy)*shrest[:, 7])
        if active_bases > 9:
            color = (color + y*(0.59004358992664352*yy - 1.7701307697799304*xx)*shrest[:, 8]
                     + 2.8906114426405538*xy*z*shrest[:, 9]
                     + y*(0.45704579946446572 - 2.2852289973223288*zz)*shrest[:, 10]
                     + z*(1.865881662950577*zz - 1.1195289977703462)*shrest[:, 11]
                     + x*(0.45704579946446572 - 2.2852289973223288*zz)*shrest[:, 12]
                     + 1.4453057213202769*z*(xx-yy)*shrest[:, 13]
                     + x*(1.7701307697799304*yy - 0.59004358992664352*xx)*shrest[:, 14])
    return color


def dc_coefficients(spatial_means: Tensor, temporal_means: Tensor,
                    spatial_scales: Tensor, temporal_scales: Tensor,
                    left: Tensor, right: Tensor, sh0: Tensor, shrest: Tensor,
                    camera_position: Tensor, timestamp: float | Tensor,
                    active_bases: int, mode: str) -> Tensor:
    """Return unclamped ``(SH_color - .5) / C0`` as contiguous [N, 1, 3].

    All tensor inputs must share float32/float64 dtype and device. Means/scales
    are [N,3] / [N,1], rotations [N,4], sh0 [N,1,3], shrest [N,K,3]
    with K >= active_bases-1, and camera_position [3]. Timestamp is a Python
    finite number or a scalar Tensor of the same dtype/device. Tensor camera
    and timestamp retain their derivatives; they can be constants at callers.

    Modes are 'raw' or 'conditional'; active_bases is 1, 4, 9, or 16. Raw uses
    only spatial_means, SH, and camera for color, leaving other input gradients
    unused (None). SH0-only uses only sh0, matching native's direction-free
    branch. In these unused branches covariance/rotation/direction operations
    are skipped, rather than manufacturing zero-gradient graph connections.

    Every provided tensor must be finite and have the declared shape. When a
    direction is needed, an exact zero or nonfinite norm raises ValueError.
    Conditional non-DC additionally rejects rotation norm squared < 1e-8,
    nonfinite exp(2*log_scale), and nonpositive/nonfinite temporal variance.
    No epsilon, detach, color clamp, opacity, or native geometry is involved.
    These errors reject a call; handling invalid primitives in training needs
    a separate caller policy. Empty batches are rejected explicitly.
    """
    _require(type(active_bases) is int and active_bases in (1, 4, 9, 16), 'Unsupported active_bases')
    _require(mode in ('raw', 'conditional'), "mode must be 'raw' or 'conditional'")
    _require(isinstance(spatial_means, Tensor) and spatial_means.ndim == 2
             and spatial_means.shape[1] == 3 and spatial_means.shape[0] > 0, 'Invalid spatial_means shape')
    n = spatial_means.shape[0]
    dtype, device = spatial_means.dtype, spatial_means.device
    _require(dtype in (torch.float32, torch.float64), 'Only float32 and float64 are supported')
    tensors = {'spatial_means': (spatial_means, (n, 3)), 'temporal_means': (temporal_means, (n, 1)),
               'spatial_scales': (spatial_scales, (n, 3)), 'temporal_scales': (temporal_scales, (n, 1)),
               'left': (left, (n, 4)), 'right': (right, (n, 4)), 'sh0': (sh0, (n, 1, 3)),
               'camera_position': (camera_position, (3,))}
    _require(isinstance(shrest, Tensor) and shrest.ndim == 3 and shrest.shape[0] == n
             and shrest.shape[1] >= active_bases-1 and shrest.shape[2] == 3, 'Invalid shrest shape')
    tensors['shrest'] = (shrest, tuple(shrest.shape))
    for name, (value, shape) in tensors.items():
        _require(isinstance(value, Tensor) and tuple(value.shape) == shape, 'Invalid shape: '+name)
        _require(value.dtype == dtype and value.device == device, 'dtype/device mismatch: '+name)
        _require(torch.isfinite(value).all(), 'Nonfinite input: '+name)
    if isinstance(timestamp, Tensor):
        _require(timestamp.ndim == 0 and timestamp.dtype == dtype and timestamp.device == device,
                 'timestamp must be a same-dtype/device scalar Tensor')
        _require(torch.isfinite(timestamp), 'Nonfinite timestamp')
    else:
        _require(type(timestamp) in (int, float) and math.isfinite(timestamp), 'Invalid timestamp')
        timestamp = spatial_means.new_tensor(timestamp)
        _require(torch.isfinite(timestamp), 'Timestamp overflows input dtype')
    if active_bases == 1:
        color = 0.5 + C0*sh0[:, 0, :]
    else:
        position = (spatial_means if mode == 'raw' else
                    _conditional_position(spatial_means, temporal_means, spatial_scales,
                                          temporal_scales, left, right, timestamp))
        vector = position - camera_position
        norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
        _require(torch.isfinite(norm).all() and (norm > 0.).all(), 'SH direction has zero or nonfinite norm')
        color = _sh_color(vector/norm, sh0, shrest, active_bases)
    result = ((color - 0.5) / C0).unsqueeze(1).contiguous()
    _require(torch.isfinite(result).all(), 'Nonfinite SH/DC output')
    return result
