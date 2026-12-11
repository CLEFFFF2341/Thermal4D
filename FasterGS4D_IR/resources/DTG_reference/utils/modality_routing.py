import torch
import torch.nn.functional as F


def compute_modality_routing(logits, tau, hard=True):
    """
    Args:
        logits: [N, 3] modality identity logits (shared, rgb-only, thermal-only).
        tau: Gumbel-Softmax temperature.
        hard: Whether to return a straight-through hard one-hot for forward.
    Returns:
        s_hard: [N, 3] one-hot (straight-through if hard=True).
        s_soft: [N, 3] soft probabilities (for loss/stat).
    """
    s_soft = F.gumbel_softmax(logits, tau=tau, hard=False, dim=-1)
    if hard:
        s_hard = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
    else:
        s_hard = s_soft
    return s_hard, s_soft
