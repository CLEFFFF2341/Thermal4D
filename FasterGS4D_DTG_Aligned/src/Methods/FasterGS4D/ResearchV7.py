"""RGB geometry with a spatially shared, continuous thermal observation field."""
import copy
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from Methods.FasterGS4D.ResearchV5 import ObservationBranch,ObservationRenderer
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std
from Methods.FasterGS4D.ThermalField import ContinuousThermalField,conditional_region
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.utils import rgb_to_sh0
from Optim.Losses.DSSIM import fused_dssim


class FieldObservationRenderer(ObservationRenderer):
    def __init__(self,model,field):
        super().__init__(model)
        self.field=field

    def render_image_training(self,view,update_densification_info,bg_color,thermal=False):
        if not thermal:
            return super().render_image_training(view,update_densification_info,bg_color,thermal=False)
        assert not update_densification_info, 'Thermal field uses RGB-only density allocation'
        gs=self.model.gaussians
        # Conservative prefilter around CUDA's .05 cutoff avoids disagreement
        # from floating-point rounding. The backend performs the exact cull.
        with torch.no_grad():
            sigma=temporal_std(gs.raw_left_isoclinic_rotations,gs.raw_right_isoclinic_rotations,
                               gs.raw_spatial_scales,gs.raw_temporal_scales)
            marginal=torch.exp(-.5*((float(view.timestamp)-gs.temporal_means)/sigma).square())
            indices=torch.where(marginal[:,0]>=.0499)[0]
        assert len(indices)>0
        mean,diagonal=conditional_region(gs,indices,view.timestamp)
        value=self.field(mean,diagonal,view.timestamp)
        coefficients=rgb_to_sh0(value)[:,None,:].expand(-1,-1,3).contiguous()
        latent=diff_rasterize(spatial_means=gs.spatial_means[indices],temporal_means=gs.temporal_means[indices],
            spatial_scales=gs.raw_spatial_scales[indices],temporal_scales=gs.raw_temporal_scales[indices],
            left_isoclinic_rotations=gs.raw_left_isoclinic_rotations[indices],right_isoclinic_rotations=gs.raw_right_isoclinic_rotations[indices],
            opacities=gs.raw_opacities[indices],sh_coefficients_0=coefficients,
            sh_coefficients_rest=gs.sh_coefficients_rest[indices].detach(),densification_info=torch.empty(0),
            rasterizer_settings=extract_settings(view,1,bg_color))
        value=latent.mean(0).mul(255)
        index=value.floor().long().clamp(0,254)
        fraction=value-index
        palette=self.model.thermal_palette
        image=(palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]).permute(2,0,1).contiguous()
        rig=int(self.model.thermal_observation_rigs[int(view.global_frame_idx)])
        theta=self.model.thermal_observation_affines[rig,round(float(view.timestamp)*735)]
        grid=F.affine_grid(theta[None],(1,*image.shape),align_corners=False)
        return F.grid_sample(image[None],grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0],torch.empty(0)


class FieldBranch(ObservationBranch):
    def __init__(self,trainer,dataset,args,start):
        assert trainer.model.gaussians.thermal_dc is None, 'Start from RGB or an existing continuous-field checkpoint'
        proxy=copy.copy(args)
        proxy.mode='calibrated_palette'
        super().__init__(trainer,dataset,proxy,start)
        self.args=args
        gs=trainer.model.gaussians
        old_head=gs.thermal_dc
        initial_value=(old_head[0,0,0].detach()*.28209479177387814+.5).clamp(.01,.99)
        gs.optimizer.state.pop(old_head,None)
        gs.optimizer.param_groups[:]=[g for g in gs.optimizer.param_groups if g['name']!='thermal_dc']
        gs.thermal_dc=None
        integrated=args.mode=='field_integrated'
        assert integrated or args.mode=='field_point'
        if not hasattr(trainer,'thermal_field'):
            with torch.no_grad():
                quantiles=torch.quantile(gs.spatial_means.detach(),gs.spatial_means.new_tensor([.05,.95]),dim=0)
                center=quantiles.mean(0)
                scale=((quantiles[1]-quantiles[0])/2).max().clamp_min(.001)
            # Isolate network initialization from Gaussian split/random state.
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(args.seed+4819)
                trainer.thermal_field=ContinuousThermalField(center,scale,initial_value,integrated)
            trainer.thermal_field_optimizer=torch.optim.Adam(trainer.thermal_field.parameters(),lr=.001)
        else:
            assert trainer.thermal_field.integrated==integrated
        old_renderer=trainer.renderer
        trainer.renderer=FieldObservationRenderer(trainer.model,trainer.thermal_field)
        for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:
            setattr(trainer.renderer,name,getattr(old_renderer,name))
        (trainer.output_directory/'field_architecture.json').write_text(json.dumps(dict(
            parameters=sum(p.numel() for p in trainer.thermal_field.parameters()),integrated=integrated,
            coordinate_center=trainer.thermal_field.center.detach().cpu().tolist(),
            coordinate_scale=float(trainer.thermal_field.scale),field_learning_rate=.001,
            note='Thermal proxy, not calibrated temperature. The auxiliary field is in prefix.train / thermal_field.pt; final.pt remains the RGB model.'),indent=2))

    def step(self,iteration):
        tr=self.trainer
        gs=tr.model.gaussians
        tr.model.train();tr.thermal_field.train();self.dataset.train();tr.loss.train()
        gs.update_learning_rate(iteration+1)
        allow_geometry=iteration>=self.start+self.args.warmup
        new_info=torch.zeros_like(gs.densification_info) if iteration<tr.DENSIFICATION_END_ITERATION else None
        rgb_loss=0.
        for sample in range(tr.BATCH_SIZE):
            view=tr.train_sampler.get(dataset=self.dataset)['view']
            if sample==0:
                first_view=view
            image,info=tr.renderer.render_image_training(view,new_info is not None,view.camera.background_color)
            value=tr.loss(image,view.rgb)/tr.BATCH_SIZE
            value.backward();rgb_loss+=value.detach()
            if new_info is not None:
                new_info+=info
        image,_=tr.renderer.render_image_training(first_view,False,first_view.camera.background_color,thermal=True)
        target=self.targets[first_view.frame_idx].to(image)/255
        px,py=self.args.ir_crop_x,self.args.ir_crop_y
        a,b=image[:,py:-py,px:-px],target[:,py:-py,px:-px]
        loss=.8*(a-b).abs().mean()+.2*fused_dssim(a,b)
        geometry=[g['params'][0] for name in self.geometry_names for g in gs.optimizer.param_groups if g['name']==name]
        field_parameters=list(tr.thermal_field.parameters())
        before=[p.grad.clone() for p in geometry] if iteration==self.start else None
        gradients=torch.autograd.grad(loss,field_parameters+(geometry if allow_geometry else []))
        if before is not None:
            assert all(torch.equal(a,p.grad) for a,p in zip(before,geometry))
        for param,gradient in zip(field_parameters,gradients):
            param.grad=gradient
        audit={}
        if allow_geometry:
            for name,param,gradient in zip(self.geometry_names,geometry,gradients[len(field_parameters):]):
                rgb_gradient=param.grad
                if (iteration+1)%100==0:
                    axes=tuple(range(1,param.ndim))
                    rn=rgb_gradient.square().sum(axes);tn=gradient.square().sum(axes)
                    dot=(rgb_gradient*gradient).sum(axes)
                    active=(rn>1e-20)&(tn>1e-20)
                    audit[name]=dict(rgb_norm=float(rn.sum().sqrt()),thermal_norm=float(tn.sum().sqrt()),
                        cosine=float(dot.sum()/(rn.sum()*tn.sum()).sqrt().clamp_min(1e-20)),active_count=int(active.sum()),
                        active_conflict_fraction=float((dot[active]<0).float().mean()) if active.any() else None)
                param.grad=rgb_gradient+self.args.thermal_weight*gradient
        if new_info is not None:
            visible=new_info[0]>0
            new_info[1][visible]*=tr.BATCH_SIZE/new_info[0][visible]
            new_info[0].clamp_max_(1.)
            gs._densification_info+=new_info
        gs.optimizer.step();gs.optimizer.zero_grad()
        tr.thermal_field_optimizer.step();tr.thermal_field_optimizer.zero_grad(set_to_none=True)
        if (iteration+1)%100==0:
            with (tr.output_directory/'thermal_training.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=iteration+1,rgb_loss=float(rgb_loss),ir_loss=float(loss.detach()),
                    geometry_enabled=allow_geometry,gradient_audit=audit))+'\n')

    def save(self,out):
        super().save(out)
        torch.save(dict(field=self.trainer.thermal_field.state_dict(),optimizer=self.trainer.thermal_field_optimizer.state_dict(),
                        integrated=self.trainer.thermal_field.integrated),Path(out)/'thermal_field.pt')
