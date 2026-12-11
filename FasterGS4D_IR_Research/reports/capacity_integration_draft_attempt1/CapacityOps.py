"""Unwired capacity helpers prepared while the Phase11 source is frozen.

Imports are lazy. CPU selection checks do not import Framework, initialize
CUDA, or execute the auxiliary rasterizer. Actual native use remains untested.
"""
from __future__ import annotations

import math

C0 = 0.28209479177387814


def native_survival_and_size(gaussians, prune_large):
    """Read the exact current raw parent predicates, without changing anything."""
    import torch
    g = gaussians
    extent = g.training_cameras_extent
    if not math.isfinite(extent) or extent <= 0 or not 0 < g.percent_dense < .1:
        raise ValueError('Invalid native spatial thresholds')
    n = len(g._spatial_scales)
    fields = (g._spatial_scales, g._opacities, g._left_isoclinic_rotations, g._right_isoclinic_rotations)
    if any(len(value) != n or value.dtype != torch.float32 or not bool(torch.isfinite(value).all()) for value in fields):
        raise ValueError('Invalid native population inputs')
    max_scale = g._spatial_scales.max(dim=1).values
    small = max_scale <= math.log(g.percent_dense * extent)
    dead = g._opacities.flatten() < math.log(.005 / (1. - .005))
    dead |= g._left_isoclinic_rotations.square().sum(dim=1) < 1e-8
    dead |= g._right_isoclinic_rotations.square().sum(dim=1) < 1e-8
    if prune_large:
        dead |= max_scale > math.log(.1 * extent)
    return ~dead, small


def select_population(alive, small, score, screen_score, opacity, target):
    """Torch equivalent of the independent CPU population reference.

    Native Boolean indexing subsequently emits selected rows in original order.
    Ranking uses stable sorts to avoid a score-dependent tie-breaking lottery.
    """
    import torch
    n = alive.numel()
    if alive.dtype != torch.bool or small.dtype != torch.bool:
        raise ValueError('Predicates must be Boolean')
    if any(value.ndim != 1 or value.numel() != n or value.device != alive.device
           for value in (alive, small, score, screen_score, opacity)):
        raise ValueError('Population shapes or devices differ')
    if any(not bool(torch.isfinite(value).all()) for value in (score, screen_score, opacity)):
        raise ValueError('Nonfinite population ranking')
    if type(target) is not int or target < 0:
        raise ValueError('Invalid target count')
    survivors = torch.nonzero(alive, as_tuple=False).flatten()
    m = survivors.numel()
    if target > 2 * m:
        raise ValueError('Population target unreachable in one native operation per surviving parent')
    selected = torch.zeros_like(alive)
    extra = torch.zeros_like(alive)
    if target < m:
        order = torch.argsort(opacity[survivors], stable=True)
        extra[survivors[order[:m - target]]] = True
    elif target > m:
        order = torch.argsort(screen_score[survivors], descending=True, stable=True)
        order = order[torch.argsort(score[survivors][order], descending=True, stable=True)]
        selected[survivors[order[:target - m]]] = True
    clones = int((selected & small).sum().item())
    splits = int((selected & ~small).sum().item())
    extra_count = int(extra.sum().item())
    final = m + clones + splits - extra_count
    if final != target or bool((selected & extra).any()) or bool((selected & ~alive).any()):
        raise AssertionError('Population masks failed their count contract')
    return {'selected_mask': selected, 'extra_prune_mask': extra,
            'survivor_count': m, 'clone_count': clones, 'split_parent_count': splits,
            'extra_prune_count': extra_count, 'predicted_final_count': final}


def attribution_pixel_maps(prediction, target, support):
    """Construct the candidate's three detached upstream channels.

    support is already D*S for structured/darkness arms, or zero for W=1.
    Screen and RGB-error controls both execute the W=1 auxiliary operation.
    """
    import torch
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[0] != 3:
        raise ValueError('Expected aligned CHW RGB images')
    if support.shape != target[:1].shape:
        raise ValueError('Support shape differs from RGB')
    with torch.no_grad():
        if (not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(target).all()) or
                not bool(torch.isfinite(support).all()) or bool((support < 0).any()) or bool((support > 1).any())):
            raise ValueError('Invalid attribution image/support')
        support = support.to(target)
        error = (prediction.detach() - target.detach()).square().mean(dim=0, keepdim=True)
        weight = 1. + 2. * support
        weight = weight / weight.mean()
        return torch.cat((error * weight, torch.ones_like(error), support), dim=0).detach()


def visibility_adjoint(gaussians, view, maps):
    """Actual installed auxiliary forward/backward, NOT yet exercised here.

    The resulting weights belong to this auxiliary call's own native ordering.
    They need not equal a separate RGB call's weights for tied depths. The
    independent dummy is not an optimizer parameter and receives autograd.grad.
    """
    import torch
    from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
    from Methods.FasterGS4D.Renderer import extract_settings
    g = gaussians
    n = len(g._spatial_means)
    if maps.shape != (3, view.camera.height, view.camera.width) or not bool(torch.isfinite(maps).all()):
        raise ValueError('Invalid auxiliary upstream maps')
    with torch.enable_grad():
        dummy = torch.zeros((n, 1, 3), dtype=torch.float32, device=g._spatial_means.device, requires_grad=True)
        image = diff_rasterize(
            spatial_means=g._spatial_means.detach(), temporal_means=g._temporal_means.detach(),
            spatial_scales=g._spatial_scales.detach(), temporal_scales=g._temporal_scales.detach(),
            left_isoclinic_rotations=g._left_isoclinic_rotations.detach(),
            right_isoclinic_rotations=g._right_isoclinic_rotations.detach(),
            opacities=g._opacities.detach(), sh_coefficients_0=dummy,
            sh_coefficients_rest=dummy.new_empty((n, 0, 3)),
            densification_info=dummy.new_empty(0),
            rasterizer_settings=extract_settings(view, 1, torch.zeros_like(view.camera.background_color)),
        )
        gradient, = torch.autograd.grad((image * maps.detach().to(image)).sum(), dummy)
    score = gradient.detach()[:, 0, :] / C0
    if not bool(torch.isfinite(score).all()) or bool((score < 0).any()):
        raise ValueError('Invalid nonnegative visibility attribution')
    return score
