import torch
import Framework
from Methods.Base.utils import pre_training_callback
from Methods.FasterGS4D.Trainer import FasterGS4DTrainer


@Framework.Configurable.configure(BASIS_MIX_LR=.004, BASIS_TABLE_LR=.004)
class BasisTrainer(FasterGS4DTrainer):
    @pre_training_callback(priority=39)
    def initialize_time_basis(self, _, dataset):
        if self.THERMAL_WEIGHT != 0:
            raise ValueError("Point motion basis requires pure RGB training")
        times = [float(v.timestamp) for v in dataset.data["train"]]
        basis = self.model.time_basis.to(self.model.gaussians.spatial_means.device)
        basis.set_bounds(min(times), max(times))
        self.motion_optimizer = torch.optim.Adam(basis.parameters(),lr=self.BASIS_TABLE_LR,fused=True)
