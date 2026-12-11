import torch
import Framework
from Methods.FasterGS4D.Model import FasterGS4DModel, Gaussians
from Optim.adam_utils import extend_param_groups
from .basis import TimeBasis, child_indices


class BasisGaussians(Gaussians):
    def __init__(self, degree, pretrained, rank, persistent):
        super().__init__(degree, pretrained, persistent)
        self.rank = rank
        self.register_parameter("motion_mix", None)
        self._pending_children = None

    def training_setup(self, trainer, radius):
        super().training_setup(trainer, radius)
        self.motion_mix = torch.nn.Parameter(self.spatial_means.new_zeros((len(self.spatial_means), self.rank)))
        self.optimizer.add_param_group(dict(params=[self.motion_mix], lr=trainer.BASIS_MIX_LR, name="motion_mix"))

    def sync_mixture(self):
        group = next(g for g in self.optimizer.param_groups if g["name"] == "motion_mix")
        self.motion_mix = group["params"][0]

    def adaptive_density_control(self, grad_threshold, min_opacity, prune_large_gaussians, *,
                                 shape_mode="raw", audit_event=None, selection_mask=None, additional_prune_mask=None):
        if shape_mode != "raw":
            raise ValueError("Motion basis currently supports native raw-size topology")
        if selection_mask is None:
            if additional_prune_mask is not None:
                raise ValueError("Additional prune requires explicit selection")
            selection_mask = self.densification_info[1] >= grad_threshold * self.densification_info[0].clamp_min(1.)
            additional_prune_mask = torch.zeros_like(selection_mask)
        self._pending_children = child_indices(selection_mask, self._spatial_scales,
                                               self.percent_dense * self.training_cameras_extent)
        try:
            super().adaptive_density_control(grad_threshold, min_opacity, prune_large_gaussians, shape_mode=shape_mode,
                audit_event=audit_event, selection_mask=selection_mask, additional_prune_mask=additional_prune_mask)
        finally:
            self._pending_children = None

    def prune(self, prune_mask):
        children = self._pending_children
        if children is not None and len(children):
            if len(self.motion_mix) + len(children) != len(prune_mask):
                raise RuntimeError("Native Gaussian append order/length differs from point mixture")
            extend_param_groups(self.optimizer, {"motion_mix": self.motion_mix[children]})
        if self._pending_children is None and len(self.motion_mix) != len(prune_mask):
            raise RuntimeError("Gaussian prune length differs from point mixture")
        super().prune(prune_mask)
        self.sync_mixture()

    def sort(self, ordering):
        super().sort(ordering)
        self.sync_mixture()


@Framework.Configurable.configure(BASIS_RANK=16, BASIS_KNOTS=203, BASIS_NATIVE_TIME_RATE=.25)
class BasisModel(FasterGS4DModel):
    def build(self):
        speed = self.BASIS_NATIVE_TIME_RATE
        if not 0 <= speed <= 1:
            raise ValueError("Native clock rate must be in [0,1]")
        self.gaussians = BasisGaussians(self.SH_DEGREE, self.num_iterations_trained > 0, self.BASIS_RANK, speed == 0.)
        self.time_basis = TimeBasis(self.BASIS_RANK, self.BASIS_KNOTS)
        self.motion_grid = None
        return self
