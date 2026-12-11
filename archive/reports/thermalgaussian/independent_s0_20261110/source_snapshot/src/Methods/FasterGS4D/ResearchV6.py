"""A locally conditioned thermal field on the shared 4D Gaussian geometry."""
import copy
import torch
import torch.nn.functional as F
from Methods.FasterGS4D.Model import Gaussians
from Methods.FasterGS4D.ResearchV5 import ObservationBranch,ObservationRenderer
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std,local_coefficients,transport_hermite
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize


class HermiteGaussians(Gaussians):
    def thermal_split_coefficients(self,mask,child_temporal_means,child_spatial_scales,child_temporal_scales):
        left=self.raw_left_isoclinic_rotations[mask]
        right=self.raw_right_isoclinic_rotations[mask]
        parent_sigma=temporal_std(left,right,self.raw_spatial_scales[mask],self.raw_temporal_scales[mask]).repeat(2,1)
        child_sigma=temporal_std(left.repeat(2,1),right.repeat(2,1),child_spatial_scales,child_temporal_scales)
        shift=(child_temporal_means-self.temporal_means[mask].repeat(2,1))/parent_sigma
        scale=child_sigma/parent_sigma
        return transport_hermite(self.thermal_dc[mask].repeat(2,1,1),shift,scale)


class HermiteObservationRenderer(ObservationRenderer):
    def render_image_training(self,view,update_densification_info,bg_color,thermal=False):
        if not thermal:
            return super().render_image_training(view,update_densification_info,bg_color,thermal=False)
        gs=self.model.gaussians
        info=torch.zeros_like(gs.densification_info) if update_densification_info else torch.empty(0)
        coefficients=local_coefficients(gs,view.timestamp)
        latent=diff_rasterize(spatial_means=gs.spatial_means,temporal_means=gs.temporal_means,
            spatial_scales=gs.raw_spatial_scales,temporal_scales=gs.raw_temporal_scales,
            left_isoclinic_rotations=gs.raw_left_isoclinic_rotations,right_isoclinic_rotations=gs.raw_right_isoclinic_rotations,
            opacities=gs.raw_opacities,sh_coefficients_0=coefficients.expand(-1,-1,3).contiguous(),
            sh_coefficients_rest=gs.sh_coefficients_rest.detach(),densification_info=info,
            rasterizer_settings=extract_settings(view,1,bg_color))
        value=latent.mean(0).mul(255)
        index=value.floor().long().clamp(0,254)
        fraction=value-index
        palette=self.model.thermal_palette
        image=(palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]).permute(2,0,1).contiguous()
        rig=int(self.model.thermal_observation_rigs[int(view.global_frame_idx)])
        time_index=round(float(view.timestamp)*735)
        theta=self.model.thermal_observation_affines[rig,time_index]
        grid=F.affine_grid(theta[None],(1,*image.shape),align_corners=False)
        return F.grid_sample(image[None],grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0],info


class HermiteBranch(ObservationBranch):
    def __init__(self,trainer,dataset,args,start):
        had_thermal=trainer.model.gaussians.thermal_dc is not None
        if had_thermal:
            assert hasattr(trainer.model,'thermal_local_hermite'), 'Resume local basis from RGB or a local-basis checkpoint only'
        proxy=copy.copy(args)
        proxy.mode='calibrated_palette'
        super().__init__(trainer,dataset,proxy,start)
        self.args=args
        gs=trainer.model.gaussians
        assert type(gs) in (Gaussians,HermiteGaussians)
        gs.__class__=HermiteGaussians
        if not hasattr(trainer.model,'thermal_local_hermite'):
            trainer.model.register_buffer('thermal_local_hermite',torch.tensor(1,device=gs.spatial_means.device))
        old_renderer=trainer.renderer
        trainer.renderer=HermiteObservationRenderer(trainer.model)
        for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:
            setattr(trainer.renderer,name,getattr(old_renderer,name))
