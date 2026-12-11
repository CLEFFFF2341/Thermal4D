"""A scalar thermal latent with a train-estimated pseudocolor observation map.

IR = palette(render(shared geometry, scalar thermal appearance)).
The latent coordinate is normalized luminance, NOT calibrated temperature.
"""
import math
from pathlib import Path
import numpy as np
import torch

from Methods.FasterGS4D.Renderer import FasterGS4DRenderer, extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.ResearchV3 import SharedDensityBranch


class PaletteRenderer(FasterGS4DRenderer):
    def render_image_training(self, view, update_densification_info, bg_color, thermal=False):
        if not thermal:
            return super().render_image_training(view, update_densification_info, bg_color, thermal=False)
        gs = self.model.gaussians
        info = torch.zeros_like(gs.densification_info) if update_densification_info else torch.empty(0)
        coefficients = gs.thermal_dc
        assert coefficients.shape[-1] == 1
        if coefficients.shape[1] == 4:
            t = float(view.timestamp)
            basis = coefficients.new_tensor([1.,2*t-1,math.sin(math.pi*t),math.sin(2*math.pi*t)])
            coefficients = (coefficients*basis[None,:,None]).sum(1,keepdim=True)
        latent = diff_rasterize(
            spatial_means=gs.spatial_means, temporal_means=gs.temporal_means,
            spatial_scales=gs.raw_spatial_scales, temporal_scales=gs.raw_temporal_scales,
            left_isoclinic_rotations=gs.raw_left_isoclinic_rotations,
            right_isoclinic_rotations=gs.raw_right_isoclinic_rotations,
            opacities=gs.raw_opacities,
            sh_coefficients_0=coefficients.expand(-1,-1,3).contiguous(),
            sh_coefficients_rest=gs.sh_coefficients_rest.detach(),
            densification_info=info, rasterizer_settings=extract_settings(view,1,bg_color))
        # The renderer repeats the same scalar in three channels; averaging ties
        # the observation adjoint exactly, without inventing colored heat values.
        value = latent.mean(0).mul(255)
        index = value.floor().long().clamp(0,254)
        fraction = value-index
        palette = self.model.thermal_palette
        image = palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]
        return image.permute(2,0,1).contiguous(),info


class PaletteBranch(SharedDensityBranch):
    def __init__(self, trainer, dataset, args, start):
        existing = any(g['name']=='thermal_dc' for g in trainer.model.gaussians.optimizer.param_groups)
        super().__init__(trainer,dataset,args,start)
        gs = trainer.model.gaussians
        if not existing:
            old = gs.thermal_dc
            # SH0 is affine in color. Luminance weights sum to one, so this is
            # exactly SH0(mean train-only pseudocolor luminance).
            scalar = (old.detach()*old.new_tensor([.2126,.7152,.0722])).sum(-1,keepdim=True)
            gs.thermal_dc = torch.nn.Parameter(scalar.contiguous())
            group, = [g for g in gs.optimizer.param_groups if g['name']=='thermal_dc']
            assert old not in gs.optimizer.state
            group['params'] = [gs.thermal_dc]
        else:
            assert gs.thermal_dc.shape[-1] == 1, 'Resume this branch only from RGB or scalar-palette checkpoints'
        if not hasattr(trainer.model,'thermal_palette'):
            path = Path('reports/thermal_v2/train_only_thermal_palette.npy')
            palette = torch.from_numpy(np.load(path)).to(gs.spatial_means.device)
            assert palette.shape == (256,3) and torch.isfinite(palette).all()
            trainer.model.register_buffer('thermal_palette',palette)
        old_renderer = trainer.renderer
        trainer.renderer = PaletteRenderer(trainer.model)
        for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:
            setattr(trainer.renderer,name,getattr(old_renderer,name))
        self.guard = args.mode == 'palette_fisher_guard'
        self.joint_growth = args.mode in ('palette_fisher','palette_fisher_guard')
