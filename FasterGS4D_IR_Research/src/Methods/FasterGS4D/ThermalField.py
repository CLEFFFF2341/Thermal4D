"""A shared continuous thermal proxy queried over conditional Gaussian regions."""
import math
import torch
from Methods.FasterGS4D.utils import build_4d_rotation


def conditional_region(gs,indices,timestamp):
    R=build_4d_rotation(gs.raw_left_isoclinic_rotations[indices],gs.raw_right_isoclinic_rotations[indices])
    log_scales=torch.cat([gs.raw_spatial_scales[indices],gs.raw_temporal_scales[indices]],dim=1)
    variance=log_scales.mul(2).exp()
    cross=(R*(variance*R[:,3])[:,None,:]).sum(-1)
    vt=cross[:,3:].clamp_min(1e-12)
    mean=gs.spatial_means[indices]+cross[:,:3]/vt*(float(timestamp)-gs.temporal_means[indices])
    diagonal=(R[:,:3].square()*variance[:,None,:]).sum(-1)-cross[:,:3].square()/vt
    return mean,diagonal.clamp_min(0)


class ContinuousThermalField(torch.nn.Module):
    def __init__(self,center,scale,initial_value,integrated=True):
        super().__init__()
        self.register_buffer('center',center.detach().clone())
        self.register_buffer('scale',scale.detach().clone())
        self.register_buffer('frequencies',math.pi*2**torch.arange(6,device=center.device,dtype=center.dtype))
        self.integrated=integrated
        self.layers=torch.nn.Sequential(torch.nn.Linear(52,64),torch.nn.SiLU(),
                                        torch.nn.Linear(64,64),torch.nn.SiLU(),torch.nn.Linear(64,1))
        self.to(center)
        torch.nn.init.zeros_(self.layers[-1].weight)
        initial_value=float(initial_value)
        torch.nn.init.constant_(self.layers[-1].bias,math.log(initial_value/(1-initial_value)))

    def forward(self,mean,diagonal,timestamp):
        x=(mean-self.center)/self.scale
        var=diagonal/self.scale.square()
        phase=x[:,:,None]*self.frequencies
        attenuation=torch.exp(-.5*var[:,:,None]*self.frequencies.square()) if self.integrated else torch.ones_like(phase)
        spatial=torch.cat([phase.sin()*attenuation,phase.cos()*attenuation],dim=-1).flatten(1)
        t=mean.new_full((len(mean),1),2*float(timestamp)-1)
        temporal_phase=t*self.frequencies
        features=torch.cat([x,t,spatial,temporal_phase.sin(),temporal_phase.cos()],dim=1)
        return self.layers(features).sigmoid()
