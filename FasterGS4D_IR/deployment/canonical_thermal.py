"""Persistent canonical Gaussians with a common cubic-spline deformation state.

Uses the pinned DTG Gaussian/MLP implementation, not its released training recipe.
The shared temporal state and geometry are the RGB/IR coupling. Thermal appearance
and optional thermal opacity are private; RGB appearance has no IR gradient.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import BSpline

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'resources/DTG_reference'
REVISION = '70768baf6e6a3d6e62c5e718f3ea876b5cdbf3ab'
RASTERIZER_REVISION = '59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d'
sys.path[:0] = [str(ROOT/'.conda/gs3d_extra'), str(REFERENCE), str(ROOT/'src')]
from arguments import ModelHiddenParams, OptimizationParams
from scene.deformation import multiemb_thermal_deform_network
from scene.gaussian_model import GaussianModel
from diff_gaussian_rasterization import GaussianRasterizer, GaussianRasterizationSettings
from Methods.FasterGS4D.ResearchV5 import normalized_inverse


def spline_code(weight, timestamp):
    """Uniform cubic B-spline with replicated boundary coefficients, C2 inside [0,1]."""
    position = torch.as_tensor(timestamp, device=weight.device, dtype=weight.dtype) * (len(weight)-1)
    cell = position.floor()
    u = position-cell
    factors = torch.stack([(1-u)**3, 3*u**3-6*u**2+4, -3*u**3+3*u**2+3*u+1, u**3])/6
    indices = (cell.long()+torch.arange(-1,3,device=weight.device)).clamp(0,len(weight)-1)
    return (weight[indices]*factors[:,None]).sum(0)


class SplineDeformation(multiemb_thermal_deform_network):
    def get_temporal_embed(self,t,current_num_embeddings,align_corners=True):
        assert current_num_embeddings == self.min_embeddings == self.max_embeddings
        return spline_code(self.weight,t[0,0]).expand(t.shape[0],-1)


def parameters():
    parser = argparse.ArgumentParser()
    hidden = ModelHiddenParams(parser)
    optim = OptimizationParams(parser)
    args = parser.parse_args([])
    for filename in ['default.py','HairDryerDark.py']:
        conf = runpy.run_path(str(REFERENCE/'arguments/MeetingRoom'/filename))
        for group in ['ModelHiddenParams','OptimizationParams']:
            for key,value in conf.get(group,{}).items():
                setattr(args,key,value)
    # A new controlled backbone, not an unmodified official DTG reproduction.
    args.change_thermal_geo = False
    args.no_fine_deform = True
    args.no_do = True
    args.max_embeddings = args.min_embeddings = 74
    args.position_lr_max_steps = args.deformation_lr_max_steps = 30000
    return hidden.extract(args),optim.extract(args)


def create_gaussians(hidden,optim,dataset):
    gs = GaussianModel(3,hidden)
    gs._deformation = SplineDeformation(W=hidden.net_width,D=hidden.defor_depth,
        min_embeddings=hidden.min_embeddings,max_embeddings=hidden.max_embeddings,
        num_frames=hidden.total_num_frames,args=hidden)
    # Start from exactly the SfM geometry. Every arm receives these same weights.
    for name,module in gs._deformation.named_modules():
        if isinstance(module,torch.nn.Sequential) and name.startswith((
            'pos_deform','scales_deform','rotations_deform','opacity_deform',
            'rgb_deform','thermal_deform','thermal_opacity_deform')):
            torch.nn.init.zeros_(module[-1].weight)
            torch.nn.init.zeros_(module[-1].bias)
    centers = torch.stack([v.position for v in dataset.data['train']])
    radius = float(1.1*(centers-centers.mean(0)).norm(dim=1).max())
    cloud = SimpleNamespace(points=dataset.point_cloud.positions.cpu().numpy(),
                            colors=dataset.point_cloud.colors.cpu().numpy())
    gs.create_from_pcd(cloud,radius,736)
    gs.training_setup(optim)
    return gs,radius


def restore_gaussians(state,hidden,optim):
    gs = GaussianModel(3,hidden)
    gs._deformation = SplineDeformation(W=hidden.net_width,D=hidden.defor_depth,
        min_embeddings=hidden.min_embeddings,max_embeddings=hidden.max_embeddings,
        num_frames=hidden.total_num_frames,args=hidden).cuda()
    gs.restore(state,optim)
    # Upstream restore calls training_setup, which clears these extra counters.
    gs.xyz_gradient_accum_rgb,gs.xyz_gradient_accum_th,gs.denom_rgb,gs.denom_th=state[17:21]
    return gs


def observation_buffers(dataset):
    calibration = json.loads((ROOT/'reports/thermal_v2/observation_calibration.json').read_text())
    assert calibration['main_validation_or_test_images_used'] is False
    k=calibration['selected']['basis_count']
    knots=np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
    basis=BSpline.design_matrix(np.arange(736)/735,knots,3).toarray()
    S=np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
    affines=[]
    for rig in [0,1]:
        coeff=np.array(calibration['normalized_affine_spline_coefficients'][str(rig)])
        beta=(basis@coeff+S[:2].reshape(6)).reshape(736,2,3)
        affines.append(beta@np.linalg.inv(S))
    frames=json.loads((dataset.dataset_path/'transforms_train.json').read_text())['frames']
    return dict(affines=torch.from_numpy(normalized_inverse(np.stack(affines))).cuda(),
                rigs=[int('_right_' in f['file_path']) for f in frames],
                palette=torch.from_numpy(np.load(ROOT/'reports/thermal_v2/train_only_thermal_palette.npy')).cuda())


class CanonicalRenderer:
    def __init__(self,model,mode,observation=None):
        self.model=model
        self.mode=mode
        self.observation=observation

    def deform(self,view):
        gs=self.model.gaussians
        t=gs._xyz.new_full((len(gs._xyz),1),float(view.timestamp))
        return gs._deformation(gs._xyz,gs._scaling,gs._rotation,gs._opacity,gs._thermal_opacity,
            t,0,gs,None,None,gs.get_features,gs.get_thermal_features,
            iter=self.model.num_iterations_trained,num_down_emb_c=74,num_down_emb_f=74)

    def render(self,view,thermal=False):
        gs=self.model.gaussians
        xyz,scales,rotations,opacity,thermal_opacity,rgb_sh,thermal_sh,_=self.deform(view)
        screen=torch.zeros_like(xyz,requires_grad=True)+0
        if screen.requires_grad:
            screen.retain_grad()
        w2c=view.w2c.T
        settings=GaussianRasterizationSettings(image_height=view.camera.height,image_width=view.camera.width,
            tanfovx=view.camera.width/view.camera.focal_x*.5,tanfovy=view.camera.height/view.camera.focal_y*.5,
            bg=view.camera.background_color,scale_modifier=1.,viewmatrix=w2c,
            projmatrix=w2c@view.camera.get_projection_matrix().T,sh_degree=gs.active_sh_degree,
            campos=view.position,prefiltered=False,debug=False)
        colors=None
        coefficients=rgb_sh
        if thermal:
            assert self.mode in ('shared_opacity','private_opacity')
            # The private scalar head is the first SH0 coefficient; its unused
            # output channels receive no gradient and do not affect the image.
            colors=(thermal_sh[:,0,0:1]*.28209479177387814+.5).expand(-1,3).contiguous()
            coefficients=None
            if self.mode=='private_opacity':
                opacity=thermal_opacity
        result=GaussianRasterizer(settings)(means3D=xyz,means2D=screen,shs=coefficients,
            colors_precomp=colors,opacities=opacity.sigmoid(),scales=scales.exp(),
            rotations=F.normalize(rotations,dim=1),cov3D_precomp=None)
        image,radii=result[:2]
        if thermal:
            value=image.mean(0).clamp(0,1)*255
            index=value.floor().long().clamp(0,254)
            fraction=value-index
            palette=self.observation['palette']
            image=(palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]).permute(2,0,1)
            rig=self.observation['rigs'][view.frame_idx]
            theta=self.observation['affines'][rig,round(view.timestamp*735)]
            grid=F.affine_grid(theta[None],(1,*image.shape),align_corners=False)
            image=F.grid_sample(image[None],grid,align_corners=False)[0]
        return image,screen,radii

    @torch.no_grad()
    def render_image_inference(self,view,to_chw=False):
        image=self.render(view)[0].clamp(0,1)
        return {'rgb':image if to_chw else image.permute(1,2,0)}


class CanonicalModel:
    def __init__(self,gaussians,step=0):
        self.gaussians=gaussians
        self.num_iterations_trained=step
    def train(self):
        self.gaussians._deformation.train()
        return self
    def eval(self):
        self.gaussians._deformation.eval()
        return self


def named_parameters(gs):
    for group in gs.optimizer.param_groups:
        if group['name']=='deformation':
            yield from (('deformation.'+n,p) for n,p in gs._deformation.named_parameters() if n!='offsets')
        else:
            assert len(group['params'])==1
            yield group['name'],group['params'][0]


def thermal_private(name):
    return name.startswith(('thermal_dc','thermal_rest','thermal_opacity','thermal_embedding',
        'deformation.feature_out_c_2.','deformation.feature_out_f_2.',
        'deformation.thermal_deform_','deformation.thermal_opacity_deform_'))


@torch.no_grad()
def density_step(gs,extent,cap,threshold=.0002):
    scores=(gs.xyz_gradient_accum/gs.denom.clamp_min(1)).flatten()
    available=max(0,cap-len(gs._xyz))
    if int((scores>=threshold).sum())>available:
        keep=torch.zeros_like(scores,dtype=torch.bool)
        if available:
            keep[torch.topk(scores,available,sorted=False).indices]=True
        scores[~keep]=0
    gs.densify_and_clone(scores[:,None],threshold,extent)
    gs.densify_and_split(scores[:,None],threshold,extent)
    gs.prune(threshold,.005,extent,None,enable_modality_densify=False)
    assert len(gs._xyz)<=cap

