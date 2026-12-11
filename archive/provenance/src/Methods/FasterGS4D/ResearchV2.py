"""Delayed RGB--thermal coupling and train-only per-rig observation alignment."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.utils import rgb_to_sh0
from Optim.Losses.DSSIM import fused_dssim


class ThermalBranch:
    def __init__(self, trainer, dataset, args, start):
        self.trainer, self.dataset, self.args, self.start = trainer, dataset, args, start
        self.aligned = args.mode in ('aligned', 'aligned_guard')
        self.guard = args.mode == 'aligned_guard'
        self.targets = load_targets(dataset.dataset_path, 'dataset/dtg/HairDryerDark/thermal')
        frames = json.loads((dataset.dataset_path/'transforms_train.json').read_text())['frames']
        self.rigs = [int('_right_' in f['file_path']) for f in frames]
        valid_ids = [v.frame_idx for v in dataset.data['train']]
        # Held-out RGB/IR images are never used for appearance initialization.
        color = self.targets[valid_ids].float().mean((0, 2, 3)) / 255
        gs = trainer.model.gaussians
        thermal_groups = [g for g in gs.optimizer.param_groups if g['name'] == 'thermal_dc']
        if not thermal_groups:
            gs.thermal_dc = torch.nn.Parameter(torch.zeros((len(gs.spatial_means), 4, 3), device=gs.spatial_means.device))
            with torch.no_grad():
                gs.thermal_dc[:, 0, :] = rgb_to_sh0(color.to(gs.thermal_dc))
            gs.optimizer.add_param_group(dict(params=[gs.thermal_dc], lr=trainer.OPTIMIZER.LEARNING_RATE_SH_COEFFICIENTS_0, name='thermal_dc'))
        else:
            assert len(thermal_groups) == 1 and thermal_groups[0]['params'][0] is gs.thermal_dc
        self.affine = torch.nn.Parameter(torch.zeros((2, 6), device=gs.spatial_means.device))
        self.affine_optimizer = torch.optim.Adam([self.affine], lr=0.001)
        if args.resume and (args.resume/'observation.pt').exists():
            state = torch.load(args.resume/'observation.pt', weights_only=False)
            with torch.no_grad():
                self.affine.copy_(state['affine'])
            self.affine_optimizer.load_state_dict(state['affine_optimizer'])
        self.geometry_names = ['spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales', 'left_isoclinic_rotations', 'right_isoclinic_rotations']

    def observation(self, prediction, rig):
        if not self.aligned:
            return prediction, torch.ones_like(prediction[:1])
        delta = self.affine[rig].tanh() * prediction.new_tensor([.10, .05, .15, .05, .10, .15])
        transform = delta.reshape(2,3) + prediction.new_tensor([[1.,0,0],[0,1.,0]])
        grid = F.affine_grid(transform[None], (1,*prediction.shape), align_corners=False)
        warped = F.grid_sample(prediction[None], grid, mode='bilinear', padding_mode='border', align_corners=False)[0]
        # Fixed central observation crop avoids changing the valid-pixel set to hide errors.
        mask = torch.zeros_like(prediction[:1])
        mask[:, 32:-32, 40:-40] = 1
        return warped, mask

    def step(self, iteration):
        tr = self.trainer
        gs = tr.model.gaussians
        tr.model.train()
        self.dataset.train()
        tr.loss.train()
        gs.update_learning_rate(iteration+1)
        first_view = None
        new_info = torch.zeros_like(gs.densification_info) if iteration < tr.DENSIFICATION_END_ITERATION else None
        for sample in range(tr.BATCH_SIZE):
            view = tr.train_sampler.get(dataset=self.dataset)['view']
            if sample == 0:
                first_view = view
            image, info = tr.renderer.render_image_training(view, new_info is not None, view.camera.background_color)
            (tr.loss(image, view.rgb)/tr.BATCH_SIZE).backward()
            if new_info is not None:
                new_info += info
        thermal, _ = tr.renderer.render_image_training(first_view, False, first_view.camera.background_color, thermal=True)
        prediction, mask = self.observation(thermal, self.rigs[first_view.frame_idx])
        target = self.targets[first_view.frame_idx].to(prediction)/255
        # The aligned and unaligned branches use the same crop for the controlled comparison.
        prediction_crop = prediction[:,32:-32,40:-40]
        target_crop = target[:,32:-32,40:-40]
        loss = .8*(prediction_crop-target_crop).abs().mean() + .2*fused_dssim(prediction_crop,target_crop)
        if self.aligned:
            loss = loss + .001*self.affine.square().mean()
        geometry = [group['params'][0] for name in self.geometry_names for group in gs.optimizer.param_groups if group['name']==name]
        allow_geometry = iteration >= self.start+self.args.warmup and self.args.mode != 'head_only'
        parameters = [gs.thermal_dc] + (geometry if allow_geometry else []) + ([self.affine] if self.aligned else [])
        audit_gradients = [p.grad.clone() for p in geometry] if iteration == self.start else None
        gradients = torch.autograd.grad(loss, parameters)
        if audit_gradients is not None:
            assert all(torch.equal(before, param.grad) for before, param in zip(audit_gradients, geometry)), 'Thermal autograd unexpectedly modified accumulated RGB gradients'
        gs.thermal_dc.grad = gradients[0]
        conflicts = []
        gradient_audit = {}
        if allow_geometry:
            for name, param, thermal_gradient in zip(self.geometry_names, geometry, gradients[1:1+len(geometry)]):
                rgb_gradient = param.grad
                if (iteration+1)%100 == 0:
                    axes = tuple(range(1, param.ndim))
                    dot = (rgb_gradient*thermal_gradient).sum(axes)
                    rn = rgb_gradient.square().sum(axes)
                    tn = thermal_gradient.square().sum(axes)
                    active = (rn > 1e-20) & (tn > 1e-20)
                    gradient_audit[name] = dict(
                        rgb_norm=float(rn.sum().sqrt()), thermal_norm=float(tn.sum().sqrt()),
                        cosine=float(dot.sum()/(rn.sum()*tn.sum()).sqrt().clamp_min(1e-20)),
                        active_count=int(active.sum()),
                        active_conflict_fraction=float((dot[active]<0).float().mean()) if active.any() else None)
                if self.guard and rgb_gradient is not None:
                    axes = tuple(range(1, rgb_gradient.ndim))
                    dot = (rgb_gradient*thermal_gradient).sum(axes, keepdim=True)
                    norm = rgb_gradient.square().sum(axes, keepdim=True)
                    thermal_gradient = thermal_gradient - dot.clamp_max(0)/norm.clamp_min(1e-20)*rgb_gradient
                    conflicts.append((dot<0).float().mean().detach())
                param.grad = self.args.thermal_weight*thermal_gradient if rgb_gradient is None else rgb_gradient+self.args.thermal_weight*thermal_gradient
        if self.aligned:
            self.affine.grad = gradients[-1]
            self.affine_optimizer.step()
            self.affine_optimizer.zero_grad(set_to_none=True)
        if new_info is not None:
            visible = new_info[0]>0
            new_info[1][visible] *= tr.BATCH_SIZE/new_info[0][visible]
            new_info[0].clamp_max_(1.)
            gs._densification_info += new_info
        gs.optimizer.step()
        gs.optimizer.zero_grad()
        if (iteration+1)%100 == 0:
            record = dict(step=iteration+1, ir_loss=float(loss.detach()), geometry_enabled=allow_geometry,
                          affine=self.affine.detach().cpu().tolist(), conflicts=[float(v) for v in conflicts],
                          gradient_audit=gradient_audit)
            with (tr.output_directory/'thermal_training.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')

    def save(self, out):
        torch.save(dict(affine=self.affine.detach(), affine_optimizer=self.affine_optimizer.state_dict()), Path(out)/'observation.pt')
