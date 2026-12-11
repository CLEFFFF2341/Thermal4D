import torch


def pack(base, time_center, time_sigma):
    """Store base RGB, its local-time RGB slope, and two fixed basis coordinates per row."""
    if base.ndim != 3 or base.shape[1:] != (1,3):
        raise ValueError("Expected one three-channel RGB SH0 coefficient per Gaussian")
    if time_center.shape != base.shape[:2] or time_sigma.shape != time_center.shape:
        raise ValueError("Each color row requires one center and one temporal standard deviation")
    if not torch.isfinite(time_sigma).all() or (time_sigma <= 0).any():
        raise ValueError("Temporal standard deviations must be finite and positive")
    return torch.cat([base, torch.zeros_like(base), time_center[:,None,:],
                      time_sigma.clamp_min(1e-4).reciprocal()[:,None,:]], dim=2).contiguous()


def at_time(coefficients, time, base):
    # Fixed basis coordinates receive no Adam updates. Splitting, cloning or reordering a
    # native row copies its entire color function, even if the child's geometry time shifts.
    center = coefficients[:,:,6:7].detach()
    inverse_sigma = coefficients[:,:,7:8].detach()
    # The native temporal opacity gate rejects a Gaussian beyond ~2.45 local sigmas.
    # For descendants with changed support the saturated field remains bounded and continuous.
    phase = ((time - center)*inverse_sigma).clamp(-3.,3.)
    return torch.addcmul(base, coefficients[:,:,3:6], phase).contiguous()
