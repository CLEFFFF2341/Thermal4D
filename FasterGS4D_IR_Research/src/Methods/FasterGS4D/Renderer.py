"""FasterGS4D/Renderer.py"""

import math

import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.utils import View
from Logging import Logger
from Methods.Base.Renderer import BaseModel
from Methods.Base.Renderer import BaseRenderer
from Methods.FasterGS4D.Model import FasterGS4DModel
from Methods.FasterGS4D.CanonicalGrid import spatial_rotation_right
from Methods.FasterGS4D.utils import rgb_to_sh0
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize, RasterizerSettings
from Methods.FasterGS4D.SHRendering import validate_rgb_sh_mode
from Methods.FasterGS4D.SHVisibilityGuard import (
    new_guard_statistics, prepare_rgb_sh_guarded, validate_sh_direction_policy,
)


def extract_settings(
    view: View,
    active_sh_bases: int,
    bg_color: torch.Tensor,
) -> RasterizerSettings:
    if not isinstance(view.camera, PerspectiveCamera):
        raise Framework.RendererError('FasterGS4D renderer only supports perspective cameras')
    if view.camera.distortion is not None:
        Logger.log_warning('found distortion parameters that will be ignored by the rasterizer')
    return RasterizerSettings(
        view.w2c,
        view.position,
        bg_color,
        active_sh_bases,
        view.camera.width,
        view.camera.height,
        view.camera.focal_x,
        view.camera.focal_y,
        view.camera.center_x,
        view.camera.center_y,
        view.camera.near_plane,
        view.camera.far_plane,
        view.timestamp,
    )


@Framework.Configurable.configure(
    SCALE_MODIFIER=1.0,
    RENDER_DIFFUSE=True,
    RENDER_SPECULAR=True,
    RGB_SH_MODE='native',
    RGB_SH_DIRECTION_POLICY='strict',
)
class FasterGS4DRenderer(BaseRenderer):
    """Wrapper around the rasterization module from 3DGS."""

    def __init__(self, model: 'BaseModel') -> None:
        super().__init__(model, [FasterGS4DModel])
        self._rgb_sh_mode()
        self._rgb_sh_direction_policy()
        self.sh_direction_guard_statistics = new_guard_statistics()
        if not Framework.config.GLOBAL.GPU_INDICES:
            raise Framework.RendererError('FasterGS4D renderer not implemented in CPU mode')
        if len(Framework.config.GLOBAL.GPU_INDICES) > 1:
            Logger.log_warning(f'FasterGS4D renderer not implemented in multi-GPU mode: using GPU {Framework.config.GLOBAL.GPU_INDICES[0]}')

    def _rgb_sh_mode(self) -> str:
        # Old pickled renderers did not have this field and retain native behavior.
        return validate_rgb_sh_mode(getattr(self, 'RGB_SH_MODE', 'native'))

    def _rgb_sh_direction_policy(self) -> str:
        return validate_sh_direction_policy(getattr(self, 'RGB_SH_DIRECTION_POLICY', 'strict'))

    def _sh_guard_statistics(self) -> dict:
        if not hasattr(self, 'sh_direction_guard_statistics'):
            self.sh_direction_guard_statistics = new_guard_statistics()
        return self.sh_direction_guard_statistics

    def _slice_geometry(self, view, temporal_scales):
        g = self.model.gaussians
        grid = getattr(self.model, 'motion_grid', None)
        if grid is None:
            return g.spatial_means, g.temporal_means, temporal_scales, g.raw_right_isoclinic_rotations
        # Center the native time kernel at this camera time. Together with
        # a block-diagonal 4D rotation this yields the unattenuated 3D splat.
        return (grid(g.spatial_means, view.timestamp), torch.full_like(g.temporal_means, float(view.timestamp)),
                torch.zeros_like(temporal_scales), spatial_rotation_right(g.raw_left_isoclinic_rotations))

    def _prepare_rgb_sh(self, view: View, spatial_scales: torch.Tensor,
                        temporal_scales: torch.Tensor, sh0: torch.Tensor,
                        shrest: torch.Tensor, mode: str,
                        bg_color: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        gaussians = self.model.gaussians
        policy = self._rgb_sh_direction_policy()
        probe_settings = (extract_settings(view, gaussians.active_sh_bases, bg_color)
                          if policy != 'strict' and mode != 'native' and gaussians.active_sh_bases > 1 else None)
        return prepare_rgb_sh_guarded(
            gaussians.spatial_means, gaussians.temporal_means,
            spatial_scales, temporal_scales,
            gaussians.raw_left_isoclinic_rotations, gaussians.raw_right_isoclinic_rotations,
            sh0, shrest, view.position, view.timestamp, gaussians.active_sh_bases, mode,
            policy=policy, opacities=gaussians.raw_opacities,
            rasterizer_settings=probe_settings,
            statistics=self._sh_guard_statistics(),
        )

    def render_image(self, view: View, to_chw: bool = False, benchmark: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        if self.model.training:
            raise Framework.RendererError('please directly call render_image_training() instead of render_image() during training')
        else:
            return self.render_image_inference(view, to_chw)

    def render_image_training(self, view: View, update_densification_info: bool, bg_color: torch.Tensor, thermal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Renders an image for a given view."""
        mode = self._rgb_sh_mode()
        densification_info = torch.zeros_like(self.model.gaussians.densification_info) if update_densification_info else torch.empty(0)
        spatial_scales = self.model.gaussians.raw_spatial_scales
        temporal_scales = self.model.gaussians.raw_temporal_scales
        thermal_coefficients = self.model.gaussians.thermal_dc
        if thermal and thermal_coefficients.shape[1] == 4:
            t = float(view.timestamp)
            basis = thermal_coefficients.new_tensor([1., 2*t-1, math.sin(math.pi*t), math.sin(2*math.pi*t)])
            thermal_coefficients = (thermal_coefficients * basis[None, :, None]).sum(1, keepdim=True)
        if thermal:
            sh0, shrest, active_bases = thermal_coefficients, self.model.gaussians.sh_coefficients_rest.detach(), 1
        else:
            sh0, shrest, active_bases = self._prepare_rgb_sh(
                view, spatial_scales, temporal_scales,
                self.model.gaussians.sh_coefficients_0, self.model.gaussians.sh_coefficients_rest, mode, bg_color,
            )
        means, times, temporal_scales, right = self._slice_geometry(view, temporal_scales)
        image = diff_rasterize(
            spatial_means=means,
            temporal_means=times,
            spatial_scales=spatial_scales,
            temporal_scales=temporal_scales,
            left_isoclinic_rotations=self.model.gaussians.raw_left_isoclinic_rotations,
            right_isoclinic_rotations=right,
            opacities=self.model.gaussians.raw_opacities,
            sh_coefficients_0=sh0,
            sh_coefficients_rest=shrest,
            densification_info=densification_info,
            rasterizer_settings=extract_settings(view, active_bases, bg_color),
        )
        return image, densification_info

    @torch.no_grad()
    def render_image_inference(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        mode = self._rgb_sh_mode()
        spatial_scales = self.model.gaussians.raw_spatial_scales + math.log(max(self.SCALE_MODIFIER, 1e-6))
        temporal_scales = self.model.gaussians.raw_temporal_scales + math.log(max(self.SCALE_MODIFIER, 1e-6))
        sh0 = (self.model.gaussians.sh_coefficients_0 if self.RENDER_DIFFUSE else
               torch.full_like(self.model.gaussians.sh_coefficients_0, fill_value=rgb_to_sh0(0.0)))
        shrest = (self.model.gaussians.sh_coefficients_rest if self.RENDER_SPECULAR else
                  torch.zeros_like(self.model.gaussians.sh_coefficients_rest))
        sh0, shrest, active_bases = self._prepare_rgb_sh(
            view, spatial_scales, temporal_scales, sh0, shrest, mode, view.camera.background_color,
        )
        means, times, temporal_scales, right = self._slice_geometry(view, temporal_scales)
        image = diff_rasterize(
            spatial_means=means,
            temporal_means=times,
            spatial_scales=spatial_scales,
            temporal_scales=temporal_scales,
            left_isoclinic_rotations=self.model.gaussians.raw_left_isoclinic_rotations,
            right_isoclinic_rotations=right,
            opacities=self.model.gaussians.raw_opacities,
            sh_coefficients_0=sh0,
            sh_coefficients_rest=shrest,
            densification_info=torch.empty(0),
            rasterizer_settings=extract_settings(view, active_bases, view.camera.background_color),
        )
        image = image.clamp(0.0, 1.0)
        return {'rgb': image if to_chw else image.permute(1, 2, 0)}

    def postprocess_outputs(self, outputs: dict[str, torch.Tensor], *_) -> dict[str, torch.Tensor]:
        """Postprocesses the model outputs, returning tensors of shape 3xHxW."""
        return {'rgb': outputs['rgb']}
