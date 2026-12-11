"""RGB SH routing, independent of Framework and native rasterization imports.

The native and SH0 routes preserve the original coefficient tensors by identity.
This matters for the native zero rest-gradient and FusedAdam warmup clock.
"""
from torch import Tensor

from .ConditionalSH import dc_coefficients

RGB_SH_MODES = ('native', 'raw_bridge', 'conditional')


def validate_rgb_sh_mode(mode: str) -> str:
    if mode not in RGB_SH_MODES:
        raise ValueError(f'Unknown RGB_SH_MODE: {mode!r}; expected one of {RGB_SH_MODES}')
    return mode


def prepare_rgb_sh(spatial_means: Tensor, temporal_means: Tensor,
                   spatial_scales: Tensor, temporal_scales: Tensor,
                   left: Tensor, right: Tensor, sh0: Tensor, shrest: Tensor,
                   camera_position: Tensor, timestamp: float | Tensor,
                   active_bases: int, mode: str) -> tuple[Tensor, Tensor, int]:
    """Return the SH0/rest/active-bases arguments for the native RGB call.

    Inputs are the effective parameters of this render, including inference
    scale modification and diffuse/specular choices already applied by caller.
    Native bypasses the prototype. SH0 in either bridge mode also bypasses it:
    no DC round trip, no direction calculation, and original complete rest
    remains attached to the native path. Higher orders use the exact frozen
    prototype and an empty rest tensor, retaining the full color autograd chain.
    No mask, epsilon, cache, parameter, density statistic, or RNG is added.
    """
    validate_rgb_sh_mode(mode)
    if mode == 'native':
        return sh0, shrest, active_bases
    if type(active_bases) is not int or active_bases not in (1, 4, 9, 16):
        raise ValueError(f'Unsupported active SH bases for {mode}: {active_bases!r}')
    if active_bases == 1:
        return sh0, shrest, 1
    dc = dc_coefficients(spatial_means, temporal_means, spatial_scales, temporal_scales,
                         left, right, sh0, shrest, camera_position, timestamp, active_bases,
                         'raw' if mode == 'raw_bridge' else 'conditional')
    return dc, shrest.new_empty((shrest.shape[0], 0, 3)), 1
