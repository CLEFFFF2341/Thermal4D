"""Set only the spatial center group's exponential LR after native Gaussian training setup."""


def set_xyz_schedule(gaussians, *, initial, final, max_steps):
    if not 0 < final <= initial or max_steps < 1:
        raise ValueError("Expected positive decay endpoints and duration")
    spatial, = (g for g in gaussians.optimizer.param_groups if g["name"] == "spatial_means")
    scheduler_type = type(gaussians.lr_spatial_means_scheduler)
    gaussians.lr_spatial_means_scheduler = scheduler_type(lr_init=initial, lr_final=final, max_steps=max_steps)
    spatial["lr"] = initial
