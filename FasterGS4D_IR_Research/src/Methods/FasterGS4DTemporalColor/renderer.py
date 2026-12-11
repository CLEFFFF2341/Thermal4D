from Methods.Base.Renderer import BaseRenderer
from Methods.FasterGS4D.Renderer import FasterGS4DRenderer
from Methods.FasterGS4D.SHVisibilityGuard import new_guard_statistics
from .field import at_time
from .model import TemporalColorModel


class TemporalColorRenderer(FasterGS4DRenderer):
    def __init__(self, model):
        BaseRenderer.__init__(self, model, [TemporalColorModel])
        if self._rgb_sh_mode() != "native" or self._rgb_sh_direction_policy() != "strict":
            raise ValueError("Temporal RGB uses native SH evaluation and strict camera directions")
        self.sh_direction_guard_statistics = new_guard_statistics()

    def _prepare_rgb_sh(self, view, spatial_scales, temporal_scales, sh0, shrest, mode, bg_color):
        # The default RGB training and RGB inference paths both call this function.
        # The native thermal path bypasses it and keeps its existing IR coefficients.
        if self.model.training or self.RENDER_DIFFUSE:
            sh0 = at_time(self.model.gaussians._sh_coefficients_0, view.timestamp, sh0)
        return super()._prepare_rgb_sh(view,spatial_scales,temporal_scales,sh0,shrest,mode,bg_color)
