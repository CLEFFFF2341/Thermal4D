"""Local polynomial coordinates for a 4D Gaussian thermal field."""
import math
import torch
import torch.nn.functional as F


def temporal_std(left, right, spatial_scales, temporal_scales):
    """sqrt(Sigma_tt), using exactly the last row of the CUDA 4D rotation."""
    a,b,c,d=F.normalize(left,dim=1).unbind(1)
    p,q,r,s=F.normalize(right,dim=1).unbind(1)
    last=torch.stack([a*s+b*r-c*q+d*p, a*r-b*s-c*p-d*q,
                      -a*q+b*p-c*s-d*r, a*p+b*q+c*r-d*s],dim=1)
    log_scales=torch.cat([spatial_scales,temporal_scales],dim=1)
    return (last.square()*log_scales.mul(2).exp()).sum(1,keepdim=True).clamp_min(1e-12).sqrt()


def hermite_values(u):
    return torch.stack([torch.ones_like(u),u,(u.square()-1)/math.sqrt(2),
                        (u.pow(3)-3*u)/math.sqrt(6)],dim=1)


def local_coefficients(gs, timestamp):
    sigma=temporal_std(gs.raw_left_isoclinic_rotations,gs.raw_right_isoclinic_rotations,
                       gs.raw_spatial_scales,gs.raw_temporal_scales)
    # The rasterizer culls |u| > sqrt(-2 log .05) = 2.448. Clamping only
    # farther-away, invisible Gaussians prevents irrelevant polynomial overflow.
    u=((float(timestamp)-gs.temporal_means)/sigma).clamp(-3,3)
    return (gs.thermal_dc*hermite_values(u)).sum(1,keepdim=True)


def transport_hermite(coefficients, shift, scale):
    """Exact cubic change of coordinates: u_parent = scale*u_child + shift.

    Coefficients have shape N x 4 x C; shift and scale are N x 1.
    New optimizer moments are zero for split children, as in the base method.
    """
    h0,h1,h2,h3=coefficients.unbind(1)
    p0=h0-h2/math.sqrt(2)
    p1=h1-3*h3/math.sqrt(6)
    p2=h2/math.sqrt(2)
    p3=h3/math.sqrt(6)
    q0=p0+p1*shift+p2*shift.square()+p3*shift.pow(3)
    q1=scale*(p1+2*p2*shift+3*p3*shift.square())
    q2=scale.square()*(p2+3*p3*shift)
    q3=scale.pow(3)*p3
    return torch.stack([q0+q2,q1+3*q3,math.sqrt(2)*q2,math.sqrt(6)*q3],dim=1)
