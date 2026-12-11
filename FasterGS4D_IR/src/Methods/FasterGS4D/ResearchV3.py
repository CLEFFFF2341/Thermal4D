"""Shared RGB/IR density with optional joint screen-gradient growth statistics.

The modalities share opacity as well as geometry, but have separate appearance.
The quadrature growth statistic is an empirical score, not an exact Fisher matrix.
"""
import json
import torch
from Methods.FasterGS4D.ResearchV2 import ThermalBranch
from Optim.Losses.DSSIM import fused_dssim


class SharedDensityBranch(ThermalBranch):
    def __init__(self, trainer, dataset, args, start):
        super().__init__(trainer, dataset, args, start)
        self.geometry_names.append('opacities')
        self.guard = args.mode == 'early_fisher_guard'
        self.joint_growth = args.mode in ('early_fisher', 'early_fisher_guard')

    def step(self, iteration):
        tr = self.trainer
        gs = tr.model.gaussians
        tr.model.train()
        self.dataset.train()
        tr.loss.train()
        gs.update_learning_rate(iteration+1)
        allow_geometry = iteration >= self.start+self.args.warmup
        first_view = None
        new_info = torch.zeros_like(gs.densification_info) if iteration < tr.DENSIFICATION_END_ITERATION else None
        rgb_loss = 0.
        for sample in range(tr.BATCH_SIZE):
            view = tr.train_sampler.get(dataset=self.dataset)['view']
            if sample == 0:
                first_view = view
            image, info = tr.renderer.render_image_training(view, new_info is not None, view.camera.background_color)
            value = tr.loss(image, view.rgb)/tr.BATCH_SIZE
            value.backward()
            rgb_loss += value.detach()
            if new_info is not None:
                new_info += info
        collect_ir = new_info is not None and allow_geometry and self.joint_growth
        thermal, ir_info = tr.renderer.render_image_training(first_view, collect_ir, first_view.camera.background_color, thermal=True)
        target = self.targets[first_view.frame_idx].to(thermal)/255
        # Defaults preserve rounds 2--4; observation-calibration controls can
        # declare a smaller common valid crop for both compared branches.
        padx = getattr(self.args,'ir_crop_x',40)
        pady = getattr(self.args,'ir_crop_y',32)
        prediction_crop = thermal[:,pady:-pady,padx:-padx]
        target_crop = target[:,pady:-pady,padx:-padx]
        loss = .8*(prediction_crop-target_crop).abs().mean() + .2*fused_dssim(prediction_crop,target_crop)
        geometry = [group['params'][0] for name in self.geometry_names for group in gs.optimizer.param_groups if group['name']==name]
        assert len(geometry) == len(self.geometry_names)
        parameters = [gs.thermal_dc] + (geometry if allow_geometry else [])
        audit_gradients = [p.grad.clone() for p in geometry] if iteration == self.start else None
        gradients = torch.autograd.grad(loss, parameters)
        if audit_gradients is not None:
            assert all(torch.equal(before, param.grad) for before, param in zip(audit_gradients, geometry))
        gs.thermal_dc.grad = gradients[0]
        audit = {}
        if allow_geometry:
            for name, param, thermal_gradient in zip(self.geometry_names, geometry, gradients[1:]):
                rgb_gradient = param.grad
                axes = tuple(range(1, param.ndim))
                dot = (rgb_gradient*thermal_gradient).sum(axes, keepdim=True)
                rn = rgb_gradient.square().sum(axes, keepdim=True)
                if (iteration+1)%100 == 0:
                    tn = thermal_gradient.square().sum(axes, keepdim=True)
                    active = (rn > 1e-20) & (tn > 1e-20)
                    audit[name] = dict(rgb_norm=float(rn.sum().sqrt()), thermal_norm=float(tn.sum().sqrt()),
                        cosine=float(dot.sum()/(rn.sum()*tn.sum()).sqrt().clamp_min(1e-20)),
                        active_count=int(active.sum()),
                        active_conflict_fraction=float((dot[active]<0).float().mean()) if active.any() else None)
                if self.guard:
                    thermal_gradient = thermal_gradient - dot.clamp_max(0)/rn.clamp_min(1e-20)*rgb_gradient
                param.grad = rgb_gradient+self.args.thermal_weight*thermal_gradient
        if new_info is not None:
            visible = new_info[0]>0
            new_info[1][visible] *= tr.BATCH_SIZE/new_info[0][visible]
            new_info[0].clamp_max_(1.)
            if collect_ir:
                # Independent observation scores add in quadrature. This is only a
                # density-allocation statistic; no IR gradient enters RGB SH.
                new_info[1] = (new_info[1].square()+(self.args.thermal_weight*ir_info[1]).square()).sqrt()
                new_info[0] = torch.maximum(new_info[0],ir_info[0].clamp_max(1.))
            gs._densification_info += new_info
        gs.optimizer.step()
        gs.optimizer.zero_grad()
        if (iteration+1)%100 == 0:
            record = dict(step=iteration+1, rgb_loss=float(rgb_loss), ir_loss=float(loss.detach()),
                          geometry_enabled=allow_geometry, joint_growth=collect_ir, gradient_audit=audit)
            with (tr.output_directory/'thermal_training.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
