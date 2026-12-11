"""Recycle capped density slots whose native temporal gate misses the training interval."""
import math

import torch

from Methods.FasterGS4D.utils import build_4d_rotation


def unreachable_indices(gaussians, time_range, limit):
    """Rank recently unseen points that fail the 0.05 marginal gate even at the closest time."""
    centers = gaussians.temporal_means.flatten()
    start, end = time_range
    outside = (centers < start) | (centers > end)
    info = gaussians.densification_info
    # The final density event discards this buffer. The whole-interval gate proof
    # below remains sufficient to exclude a point even after density recording ends.
    if info is not None:
        outside = outside & (info[0] == 0)
    candidates = torch.where(outside)[0]
    ids, distances = [], []
    for rows in candidates.split(65536):
        if rows.numel() == 0:
            continue
        left = gaussians.raw_left_isoclinic_rotations[rows].double()
        right = gaussians.raw_right_isoclinic_rotations[rows].double()
        valid = (left.square().sum(1) >= 1e-8) & (right.square().sum(1) >= 1e-8)
        rotation = build_4d_rotation(left, right)[:, 3, :]
        logs = torch.cat((gaussians.raw_spatial_scales[rows], gaussians.raw_temporal_scales[rows]), dim=1).double()
        # Enlarge the temporal variance to keep points near CUDA's FP32 rotation and gate boundaries.
        upper_variance = ((rotation.abs() + 1e-5).square() * (2 * logs).exp()).sum(1)
        mu = centers[rows].double()
        distance = torch.maximum(start - mu, mu - end)
        standardized = distance.square() / upper_variance
        dead = valid & torch.isfinite(standardized) & (standardized > 2 * math.log(20) * 1.0001)
        ids.append(rows[dead])
        distances.append(standardized[dead])
    if not ids:
        return candidates
    ids = torch.cat(ids)
    if len(ids) > limit:
        ids = ids[torch.topk(torch.cat(distances), limit, sorted=False).indices]
    return ids


@torch.no_grad()
def recycle_for_candidates(gaussians, point_budget, threshold, time_range):
    info = gaussians.densification_info
    wanted = int((info[1] >= threshold * info[0].clamp_min(1)).sum().item())
    shortage = wanted - (point_budget - info.shape[1])
    if shortage <= 0:
        return 0
    ids = unreachable_indices(gaussians, time_range, shortage)
    if ids.numel():
        prune_mask = torch.zeros_like(info[0], dtype=torch.bool)
        prune_mask[ids] = True
        gaussians.prune(prune_mask)
    return ids.numel()
