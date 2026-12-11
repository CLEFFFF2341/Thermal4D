import numpy as np
import torch

from Methods.FasterGS4D.Model import FasterGS4DModel, Gaussians
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std
from .field import pack


class TemporalColorGaussians(Gaussians):
    @property
    def sh_coefficients_0(self):
        return self._sh_coefficients_0[:,:,:3]

    @property
    def sh_coefficients(self):
        return torch.cat([self.sh_coefficients_0, self.sh_coefficients_rest], dim=1)

    def training_setup(self, trainer, training_cameras_extent):
        with torch.no_grad():
            sigma = temporal_std(self.raw_left_isoclinic_rotations, self.raw_right_isoclinic_rotations,
                                 self.raw_spatial_scales, self.raw_temporal_scales)
            raw = pack(self._sh_coefficients_0, self.temporal_means, sigma)
        self._sh_coefficients_0 = torch.nn.Parameter(raw)
        return super().training_setup(trainer,training_cameras_extent)

    @torch.no_grad()
    def as_ply_dict(self):
        exported = super().as_ply_dict()
        if "vertex" not in exported:
            return exported
        vertices = exported["vertex"]
        names = ["rgb_time_slope_r","rgb_time_slope_g","rgb_time_slope_b","rgb_time_center","rgb_time_inverse_sigma"]
        values = self._sh_coefficients_0[:,0,3:8].detach().cpu().numpy()
        extended = np.empty(len(vertices), dtype=vertices.dtype.descr + [(name,"<f4") for name in names])
        for name in vertices.dtype.names:
            extended[name] = vertices[name]
        for i,name in enumerate(names):
            extended[name] = values[:,i]
        exported["vertex"] = extended
        return exported


class TemporalColorModel(FasterGS4DModel):
    def build(self):
        super().build()
        self.gaussians = TemporalColorGaussians(self.SH_DEGREE,self.num_iterations_trained>0,self.CANONICAL_GRID)
        return self
