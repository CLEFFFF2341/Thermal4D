import math
import torch
from Methods.Base.Renderer import BaseRenderer
from Methods.FasterGS4D.Renderer import FasterGS4DRenderer, extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.utils import rgb_to_sh0
from .basis import conjugate_spatial, hamilton
from .Model import BasisModel


class BasisRenderer(FasterGS4DRenderer):
    def __init__(self, model):
        BaseRenderer.__init__(self, model, [BasisModel])
        if self._rgb_sh_mode() != "native":
            raise ValueError("Time basis rendering uses native RGB spherical harmonics")

    def splat(self, view, background, info, scale, diffuse, specular):
        g = self.model.gaussians
        change = self.model.time_basis(g.motion_mix, view.timestamp)
        shift, alpha, shape, rotation = torch.split(change, (3, 1, 3, 3), dim=1)
        # Postcompose the native 4D rotation with a 3D world rotation. The raw factors
        # need no normalization here; the native kernel normalizes each quaternion.
        delta = torch.cat((torch.ones_like(alpha), rotation), dim=1)
        left = hamilton(delta, g.raw_left_isoclinic_rotations)
        rate = self.model.BASIS_NATIVE_TIME_RATE
        if rate == 0:
            clock = torch.full_like(g.temporal_means, float(view.timestamp))
            temporal_scale = torch.zeros_like(g.raw_temporal_scales)
            right = conjugate_spatial(left)
        else:
            clock = g.temporal_means * rate + float(view.timestamp) * (1.-rate)
            temporal_scale = g.raw_temporal_scales + scale
            right = hamilton(g.raw_right_isoclinic_rotations, conjugate_spatial(delta))
        sh0 = g.sh_coefficients_0 if diffuse else torch.full_like(g.sh_coefficients_0, rgb_to_sh0(0.))
        shrest = g.sh_coefficients_rest if specular else torch.zeros_like(g.sh_coefficients_rest)
        return diff_rasterize(spatial_means=(g.spatial_means+shift).contiguous(), temporal_means=clock.contiguous(),
            spatial_scales=(g.raw_spatial_scales+shape.clamp(-2,2)+scale).contiguous(), temporal_scales=temporal_scale,
            left_isoclinic_rotations=left, right_isoclinic_rotations=right, opacities=(g.raw_opacities+alpha).contiguous(),
            sh_coefficients_0=sh0, sh_coefficients_rest=shrest, densification_info=info,
            rasterizer_settings=extract_settings(view, g.active_sh_bases, background))

    def render_image_training(self, view, update_densification_info, bg_color, thermal=False):
        if thermal:
            raise ValueError("Point motion basis uses RGB only")
        g = self.model.gaussians
        info = torch.zeros_like(g.densification_info) if update_densification_info else g.spatial_means.new_empty(0)
        return self.splat(view, bg_color, info, 0., True, True), info

    @torch.no_grad()
    def render_image_inference(self, view, to_chw=False):
        info = self.model.gaussians.spatial_means.new_empty(0)
        scale = math.log(max(self.SCALE_MODIFIER,1e-6))
        rgb = self.splat(view, view.camera.background_color, info, scale,
                         self.RENDER_DIFFUSE, self.RENDER_SPECULAR).clamp(0.,1.)
        return {"rgb": rgb if to_chw else rgb.permute(1,2,0)}
