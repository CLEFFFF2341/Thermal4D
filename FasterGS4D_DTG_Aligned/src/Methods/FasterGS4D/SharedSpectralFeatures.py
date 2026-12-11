"""Dynamic shared features and a modality-conditioned RGB residual decoder.

The feature/FiLM concept follows ThermoSplat; this is a controlled 4D adaptation.
IR is a pseudocolor observation and has no direct gradient into geometry here.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import BSpline

from Methods.FasterGS4D.Model import Gaussians
from Methods.FasterGS4D.Renderer import FasterGS4DRenderer, extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.ResearchV5 import normalized_inverse
from Methods.FasterGS4D.ResearchV6 import HermiteGaussians
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std, hermite_values
from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.utils import rgb_to_sh0
from Optim.Losses.DSSIM import fused_dssim


class SharedSpectralDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=torch.nn.Sequential(torch.nn.Linear(6,32),torch.nn.SiLU(),torch.nn.Linear(32,32),torch.nn.SiLU())
        self.prior=torch.nn.Sequential(torch.nn.Linear(32,16),torch.nn.SiLU())
        self.film=torch.nn.Linear(16,64)
        self.rgb=torch.nn.Linear(32,3)
        self.thermal=torch.nn.Linear(16,1)
        torch.nn.init.zeros_(self.film.weight);torch.nn.init.zeros_(self.film.bias)
        torch.nn.init.zeros_(self.rgb.weight);torch.nn.init.zeros_(self.rgb.bias)
        torch.nn.init.zeros_(self.thermal.weight);torch.nn.init.zeros_(self.thermal.bias)

    def features(self,image):
        h=self.shared(image.permute(1,2,0))
        return h,self.prior(h)

    def rgb_residual(self,image):
        h,prior=self.features(image)
        gamma,beta=self.film(prior).chunk(2,dim=-1)
        residual=self.rgb((1+gamma.tanh())*h+beta).tanh().permute(2,0,1)
        return image[5:6]*residual

    def ir_scalar(self,image):
        _,prior=self.features(image)
        return self.thermal(prior).sigmoid()[...,0]


def install_observation(model,dataset):
    path=Path('reports/thermal_v2/observation_calibration.json')
    calibration=json.loads(path.read_text())
    assert not calibration['main_validation_or_test_images_used']
    k=calibration['selected']['basis_count']
    knots=np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
    basis=BSpline.design_matrix(np.arange(736)/735,knots,3).toarray()
    S=np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
    affine=[]
    for rig in [0,1]:
        coef=np.array(calibration['normalized_affine_spline_coefficients'][str(rig)])
        beta=(basis@coef+S[:2].reshape(6)).reshape(736,2,3)
        affine.append(beta@np.linalg.inv(S))
    known=[]
    for subset in ['train','test']:
        frames=json.loads((dataset.dataset_path/f'transforms_{subset}.json').read_text())['frames']
        known.extend(int('_right_' in f['file_path']) for f in frames)
    device=model.gaussians.spatial_means.device
    buffers=dict(thermal_observation_affines=torch.from_numpy(normalized_inverse(np.stack(affine))).to(device),
                 thermal_observation_rigs=torch.tensor(known,dtype=torch.long,device=device),
                 thermal_palette=torch.from_numpy(np.load('reports/thermal_v2/train_only_thermal_palette.npy')).to(device))
    for name,tensor in buffers.items():
        if hasattr(model,name):
            assert torch.equal(getattr(model,name),tensor),name
        else:
            model.register_buffer(name,tensor)


class SharedFeatureRenderer(FasterGS4DRenderer):
    def latent_image(self,view,detach_geometry=False):
        gs=self.model.gaussians
        g=lambda value:value.detach() if detach_geometry else value
        sigma=temporal_std(g(gs.raw_left_isoclinic_rotations),g(gs.raw_right_isoclinic_rotations),
                           g(gs.raw_spatial_scales),g(gs.raw_temporal_scales))
        u=((float(view.timestamp)-g(gs.temporal_means))/sigma).clamp(-3,3)
        raw=(gs.thermal_dc*hermite_values(u)).sum(1)
        feature=F.softplus(raw)
        feature=torch.cat([feature,torch.ones_like(feature[:,:1])],dim=1)
        images=[]
        for start in [0,3]:
            coefficients=rgb_to_sh0(feature[:,start:start+3])[:,None].contiguous()
            images.append(diff_rasterize(spatial_means=g(gs.spatial_means),temporal_means=g(gs.temporal_means),
                spatial_scales=g(gs.raw_spatial_scales),temporal_scales=g(gs.raw_temporal_scales),
                left_isoclinic_rotations=g(gs.raw_left_isoclinic_rotations),right_isoclinic_rotations=g(gs.raw_right_isoclinic_rotations),
                opacities=g(gs.raw_opacities),sh_coefficients_0=coefficients,
                sh_coefficients_rest=gs.sh_coefficients_rest.detach(),densification_info=torch.empty(0),
                rasterizer_settings=extract_settings(view,1,feature.new_zeros(3))))
        return torch.cat(images,dim=0)

    def render_image_training(self,view,update_densification_info,bg_color,thermal=False):
        decoder=self.model.shared_spectral_decoder
        features=self.latent_image(view,detach_geometry=thermal)
        if not thermal:
            base,info=super().render_image_training(view,update_densification_info,bg_color,False)
            return base+decoder.rgb_residual(features),info
        assert hasattr(self.model,'thermal_palette'),'IR observation model is installed only in an IR-supervised arm'
        value=decoder.ir_scalar(features)*255
        index=value.floor().long().clamp(0,254);fraction=value-index
        palette=self.model.thermal_palette
        image=(palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]).permute(2,0,1).contiguous()
        rig=int(self.model.thermal_observation_rigs[view.global_frame_idx])
        theta=self.model.thermal_observation_affines[rig,round(view.timestamp*735)]
        grid=F.affine_grid(theta[None],(1,*image.shape),align_corners=False)
        image=F.grid_sample(image[None],grid,align_corners=False)[0]
        return image,torch.empty(0)

    @torch.no_grad()
    def render_image_inference(self,view,to_chw=False):
        image,_=self.render_image_training(view,False,view.camera.background_color,False)
        image=image.clamp(0,1)
        return {'rgb':image if to_chw else image.permute(1,2,0)}


class SharedFeatureBranch:
    def __init__(self,trainer,dataset,args,start):
        self.trainer,self.dataset,self.args=trainer,dataset,args
        self.thermal=args.mode=='feature_ir'
        assert args.mode in ('feature_rgb','feature_ir')
        self.targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal') if self.thermal else None
        gs=trainer.model.gaussians
        if not hasattr(trainer.model,'shared_spectral_decoder'):
            assert gs.thermal_dc is None,'Attach only to an RGB prefix or resume this representation'
            rgb=(gs.sh_coefficients_0[:,0].detach()*.28209479177387814+.5).clamp(.01,.99)
            with torch.random.fork_rng(devices=[gs.spatial_means.device.index]):
                torch.manual_seed(args.seed+4810)
                extra=torch.rand((len(rgb),2),device=rgb.device)*.6+.2
                features=torch.cat([rgb,extra],dim=1)
                coefficients=torch.zeros((len(rgb),4,5),device=rgb.device)
                coefficients[:,0]=torch.expm1(features).log()
                trainer.model.shared_spectral_decoder=SharedSpectralDecoder().to(rgb.device)
            gs.thermal_dc=torch.nn.Parameter(coefficients)
            gs.optimizer.add_param_group(dict(params=[gs.thermal_dc],lr=trainer.OPTIMIZER.LEARNING_RATE_SH_COEFFICIENTS_0,name='thermal_dc'))
            gs.__class__=HermiteGaussians
            trainer.shared_feature_optimizer=torch.optim.Adam(trainer.model.shared_spectral_decoder.parameters(),lr=.001)
            trainer.shared_feature_start=start
            trainer.shared_feature_warmup_until=start+args.warmup
        else:
            assert isinstance(gs,HermiteGaussians) and gs.thermal_dc.shape[1:]==(4,5)
            assert hasattr(trainer,'shared_feature_optimizer') and hasattr(trainer,'shared_feature_warmup_until')
            assert trainer.shared_feature_thermal==self.thermal,'Resume the same experimental arm; initialize each arm from the shared RGB-only prefix'
        if self.thermal:
            install_observation(trainer.model,dataset)
            assert args.ir_crop_x>=48 and args.ir_crop_y>=40
        trainer.shared_feature_thermal=self.thermal
        previous=trainer.renderer
        trainer.renderer=SharedFeatureRenderer(trainer.model)
        for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:
            setattr(trainer.renderer,name,getattr(previous,name))
        (trainer.output_directory/'feature_architecture.json').write_text(json.dumps(dict(
            feature_channels=5,temporal_coefficients=4,encoder_width=32,prior_width=16,
            decoder_parameters=sum(p.numel() for p in trainer.model.shared_spectral_decoder.parameters()),
            decoder_learning_rate=.001,feature_learning_rate=trainer.OPTIMIZER.LEARNING_RATE_SH_COEFFICIENTS_0,
            warmup_until=trainer.shared_feature_warmup_until,direct_ir_geometry_gradients=False,
            density_statistic='Only explicit SH RGB rasterizer screen statistics; both arms identical rule.',
            inference_requires_target_ir=False),indent=2))

    def step(self,iteration):
        tr=self.trainer;gs=tr.model.gaussians;decoder=tr.model.shared_spectral_decoder
        tr.model.train();self.dataset.train();tr.loss.train();gs.update_learning_rate(iteration+1)
        info=torch.zeros_like(gs.densification_info) if iteration<tr.DENSIFICATION_END_ITERATION else None
        rgb_loss=0.
        for sample in range(tr.BATCH_SIZE):
            view=tr.train_sampler.get(dataset=self.dataset)['view']
            if sample==0:first=view
            image,one_info=tr.renderer.render_image_training(view,info is not None,view.camera.background_color)
            loss=tr.loss(image,view.rgb)/tr.BATCH_SIZE
            loss.backward();rgb_loss+=float(loss.detach())
            if info is not None:info+=one_info
            del image,loss,one_info
        ir_loss=None;audit={}
        if self.thermal:
            image,_=tr.renderer.render_image_training(first,False,first.camera.background_color,thermal=True)
            target=self.targets[first.frame_idx].to(image)/255
            px,py=self.args.ir_crop_x,self.args.ir_crop_y
            a,b=image[:,py:-py,px:-px],target[:,py:-py,px:-px]
            loss=.8*(a-b).abs().mean()+.2*fused_dssim(a,b)
            private=list(decoder.thermal.parameters())
            shared=[gs.thermal_dc]+list(decoder.shared.parameters())+list(decoder.prior.parameters())
            enabled=iteration>=tr.shared_feature_warmup_until
            params=private+(shared if enabled else [])
            gradients=torch.autograd.grad(loss,params)
            for n,(param,gradient) in enumerate(zip(params,gradients)):
                weight=1. if n<len(private) else self.args.thermal_weight
                if (iteration+1)%100==0 and n in (0,len(private)):
                    previous=param.grad
                    audit['private_ir_head' if n==0 else 'shared_features']=dict(
                        ir_norm=float(gradient.norm()),rgb_norm=0. if previous is None else float(previous.norm()))
                if param.grad is None:param.grad=weight*gradient
                else:param.grad.add_(gradient,alpha=weight)
            ir_loss=float(loss.detach())
            del image,target,a,b,loss,gradients,params
        if info is not None:
            visible=info[0]>0;info[1][visible]*=tr.BATCH_SIZE/info[0][visible];info[0].clamp_max_(1.)
            gs._densification_info+=info
        gs.optimizer.step();gs.optimizer.zero_grad(set_to_none=True)
        tr.shared_feature_optimizer.step();tr.shared_feature_optimizer.zero_grad(set_to_none=True)
        if (iteration+1)%100==0:
            with (tr.output_directory/'thermal_training.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=iteration+1,rgb_loss=rgb_loss,ir_loss=ir_loss,
                    shared_ir_enabled=self.thermal and iteration>=tr.shared_feature_warmup_until,
                    gradient_audit=audit))+'\n')

    def save(self,out):
        torch.save(dict(decoder=self.trainer.model.shared_spectral_decoder.state_dict(),
                        optimizer=self.trainer.shared_feature_optimizer.state_dict(),
                        warmup_until=self.trainer.shared_feature_warmup_until),Path(out)/'shared_decoder.pt')
