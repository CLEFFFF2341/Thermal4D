"""Shared FasterGS4D geometry/features with two entirely separate decoders.

Keeps the existing RGB SH base and shared Hermite feature rasterization. Neither
decoder contains a shared trunk, FiLM layer, cross-modal input, or tied weight.
"""
import torch

from Methods.FasterGS4D.Renderer import FasterGS4DRenderer
from Methods.FasterGS4D.SharedSpectralFeatures import SharedFeatureRenderer
from Methods.FasterGS4D.ResearchV6 import HermiteGaussians


class IndependentDecoders(torch.nn.Module):
    def __init__(self):
        super().__init__()
        def network():
            return torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.SiLU(),
                torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 3))
        self.rgb = network()
        self.ir = network()
        torch.nn.init.zeros_(self.rgb[-1].weight)
        torch.nn.init.zeros_(self.rgb[-1].bias)
        torch.nn.init.zeros_(self.ir[-1].weight)
        torch.nn.init.zeros_(self.ir[-1].bias)

    def decode_rgb(self, features):
        return features[5:6] * self.rgb(features.permute(1, 2, 0)).tanh().permute(2, 0, 1)

    def decode_ir(self, features):
        return self.ir(features.permute(1, 2, 0)).sigmoid().permute(2, 0, 1)


class IndependentRenderer(SharedFeatureRenderer):
    def render_pair(self, view, update_densification_info=False, ir_view=None):
        # Both losses reach the same geometry, opacity and dynamic feature tensor.
        features = self.latent_image(view, detach_geometry=False)
        ir_features = features if ir_view is None or ir_view.camera is view.camera else self.latent_image(ir_view, detach_geometry=False)
        base, info = FasterGS4DRenderer.render_image_training(self, view, update_densification_info, view.camera.background_color)
        decoder = self.model.independent_decoders
        return base + decoder.decode_rgb(features), decoder.decode_ir(ir_features), info

    def render_image_training(self, view, update_densification_info, bg_color, thermal=False):
        rgb, ir, info = self.render_pair(view, update_densification_info)
        return (ir if thermal else rgb), info

    @torch.no_grad()
    def render_image_inference(self, view, to_chw=False):
        rgb, ir, _ = self.render_pair(view)
        values = {'rgb': rgb.clamp(0, 1), 'ir': ir.clamp(0, 1)}
        return values if to_chw else {k: v.permute(1, 2, 0) for k, v in values.items()}


def attach(trainer, seed):
    gs = trainer.model.gaussians
    if hasattr(trainer.model, 'independent_decoders'):
        return
    device = gs.spatial_means.device
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(seed + 4810)
        rgb = (gs.sh_coefficients_0[:, 0].detach() * .28209479177387814 + .5).clamp(.01, .99)
        features = torch.cat([rgb, torch.rand((len(rgb), 2), device=device) * .6 + .2], dim=1)
        coefficients = torch.zeros((len(rgb), 4, 5), device=device)
        coefficients[:, 0] = torch.expm1(features).log()
        trainer.model.independent_decoders = IndependentDecoders().to(device)
    gs.thermal_dc = torch.nn.Parameter(coefficients)
    gs.optimizer.add_param_group(dict(params=[gs.thermal_dc], lr=trainer.OPTIMIZER.LEARNING_RATE_SH_COEFFICIENTS_0, name='thermal_dc'))
    gs.__class__ = HermiteGaussians
    trainer.decoder_optimizer = torch.optim.Adam(trainer.model.independent_decoders.parameters(), lr=.001)
    previous = trainer.renderer
    trainer.renderer = IndependentRenderer(trainer.model)
    for name in ('SCALE_MODIFIER', 'RENDER_DIFFUSE', 'RENDER_SPECULAR'):
        setattr(trainer.renderer, name, getattr(previous, name))

