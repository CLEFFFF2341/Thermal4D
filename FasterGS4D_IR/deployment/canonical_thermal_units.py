"""Scene-unit-equivariant canonical deformation; the round-8 code stays frozen.

World displacement = scene length unit * dimensionless neural displacement.
The shared time state, hidden layers and radiometric/rotation/log-scale heads
therefore use a dimensionless learning-rate schedule, independent of scene units.
"""
import torch
import canonical_thermal as base
from canonical_thermal import (ROOT,REFERENCE,REVISION,RASTERIZER_REVISION,CanonicalModel,
    CanonicalRenderer,parameters,observation_buffers,named_parameters,thermal_private,
    density_step,spline_code,SplineDeformation,GaussianModel)
from utils.general_utils import get_expon_lr_func


class UnitSplineDeformation(SplineDeformation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('position_unit',torch.ones(()))

    def deform(self,hidden,pts,*args,**kwargs):
        # The upstream position head only adds its displacement to pts. Calling
        # it at zero avoids subtracting nearby world-space floating-point values.
        values=super().deform(hidden,torch.zeros_like(pts),*args,**kwargs)
        return (pts+self.position_unit*values[0],*values[1:])


def dimensionless_schedule(gs,optim):
    gs.deformation_scheduler_args=get_expon_lr_func(lr_init=optim.deformation_lr_init,
        lr_final=optim.deformation_lr_final,lr_delay_mult=optim.deformation_lr_delay_mult,
        max_steps=optim.deformation_lr_max_steps)


def create_gaussians(hidden,optim,dataset):
    # Reuse exactly the same initialization and random draws as the frozen arm.
    gs,extent=base.create_gaussians(hidden,optim,dataset)
    gs._deformation.__class__=UnitSplineDeformation
    gs._deformation.register_buffer('position_unit',gs._xyz.new_tensor(extent))
    dimensionless_schedule(gs,optim)
    for group in gs.optimizer.param_groups:
        if group['name']=='deformation':
            group['lr']=optim.deformation_lr_init
    return gs,extent


def restore_gaussians(state,hidden,optim):
    assert 'position_unit' in state[2], 'Unit-normalized runs require their own prefix/checkpoint'
    gs=GaussianModel(3,hidden)
    gs._deformation=UnitSplineDeformation(W=hidden.net_width,D=hidden.defor_depth,
        min_embeddings=hidden.min_embeddings,max_embeddings=hidden.max_embeddings,
        num_frames=hidden.total_num_frames,args=hidden).cuda()
    gs.restore(state,optim)
    gs.xyz_gradient_accum_rgb,gs.xyz_gradient_accum_th,gs.denom_rgb,gs.denom_th=state[17:21]
    dimensionless_schedule(gs,optim)
    return gs
