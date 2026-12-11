"""FasterGS4D/Trainer.py"""

from contextlib import nullcontext

import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, apply_background_color
from Logging import Logger
from Methods.Base.GuiTrainer import GuiTrainer
from Methods.Base.utils import pre_training_callback, training_callback, post_training_callback
from Methods.FasterGS4D.Loss import FasterGS4DLoss
from Methods.FasterGS4D.utils import enable_expandable_segments, carve
from Optim.Samplers.DatasetSamplers import DatasetSampler


@Framework.Configurable.configure(
    CAPACITY_MODE='none',
    CAPACITY_COUNT_PLAN=None,
    CAPACITY_SEQUENCE=None,
    THERMAL_WEIGHT=0.0,
    THERMAL_ROOT=None,
    THERMAL_DYNAMIC=False,
    THERMAL_PROJECT=False,
    THERMAL_PROJECT_INTERVAL=200,
    THERMAL_PROJECT_START=15000,
    THERMAL_ELIMINATE=True,
    THERMAL_BATCH_MODE='first',
    MOTION_GRID_LR=0.008,
    MOMENT_MODE='native',
    DENSIFICATION_SHAPE_MODE='raw',
    DENSIFICATION_SHAPE_AUDIT=False,
    DENSIFICATION_RECYCLE_INACTIVE_TIME=False,
    GUIDANCE_MODE='none',
    GUIDANCE_STRENGTH=2.0,
    GUIDANCE_GRADIENT_WEIGHT=0.1,
    GUIDANCE_L1_REWEIGHT=True,
    GUIDANCE_WARMUP_START=500,
    GUIDANCE_WARMUP_END=2500,
    GUIDANCE_FADE_START=None,
    GUIDANCE_FADE_END=None,
    RECOVERY_INTERVAL=5000,
    NUM_ITERATIONS=30_000,
    BATCH_SIZE=1,
    DENSIFICATION_START_ITERATION=600,  # while official code states 500, densification actually starts at 600 there
    DENSIFICATION_END_ITERATION=14_900,  # while official code states 15000, densification actually stops at 14900 there
    DENSIFICATION_INTERVAL=100,
    DENSIFICATION_GRAD_THRESHOLD=0.0002,
    DENSIFICATION_PERCENT_DENSE=0.01,
    MAX_GAUSSIANS=None,
    OPACITY_RESET_INTERVAL=3_000,
    EXTRA_OPACITY_RESET_ITERATION=500,
    MORTON_ORDERING_INTERVAL=5_000,  # lowering to 2500 or 1000 may improve performance when number of Gaussians is high
    MORTON_ORDERING_END_ITERATION=15_000,
    USE_RANDOM_BACKGROUND_COLOR=False,  # prevents the model from overfitting to the background color
    MIN_OPACITY_AFTER_TRAINING=1 / 255,
    RANDOM_INITIALIZATION=Framework.ConfigParameterList(
        FORCE=False,  # if True, the point cloud from the dataset will be ignored
        N_POINTS=100_000,  # number of random points to be sampled within the scene bounding box
        ENABLE_CARVING=True,  # removes points that are never in-frustum in any training view
        CARVING_IN_ALL_FRUSTUMS=False,  # removes points not in-frustum in all views
        CARVING_ENFORCE_ALPHA=False,  # removes points that project to a pixel with alpha=0 in any view where the point is in-frustum
    ),
    LOSS=Framework.ConfigParameterList(
        LAMBDA_L1=0.8,  # weight for the per-pixel L1 loss on the rgb image
        LAMBDA_DSSIM=0.2,  # weight for the DSSIM loss on the rgb image
    ),
    OPTIMIZER=Framework.ConfigParameterList(
        LEARNING_RATE_MEANS_INIT=0.00016,
        LEARNING_RATE_MEANS_FINAL=0.0000016,
        LEARNING_RATE_MEANS_MAX_STEPS=30_000,
        LEARNING_RATE_SH_COEFFICIENTS_0=0.0025,
        LEARNING_RATE_SH_COEFFICIENTS_REST=0.000125,  # 0.0025 / 20
        LEARNING_RATE_OPACITIES=0.05,
        LEARNING_RATE_SCALES=0.005,
        LEARNING_RATE_ROTATIONS=0.001,
    ),
)
class FasterGS4DTrainer(GuiTrainer):
    """Defines the trainer for the FasterGS4D variant."""

    def save_recovery(self):
        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':
            from Methods.FasterGS4D.CapacityTraining import before_recovery
            before_recovery(self)
        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'
                or getattr(self, 'DENSIFICATION_SHAPE_AUDIT', False)
                or getattr(self, 'shape_topology_audit', None) is not None):
            from Methods.FasterGS4D.ShapeTopology import before_recovery
            before_recovery(self)
        from Methods.FasterGS4D.Recovery import save_recovery
        save_recovery(self)

    def __init__(self, **kwargs) -> None:
        self.requires_empty_cache = True
        if not Framework.config.TRAINING.GUI.ACTIVATE:
            if enable_expandable_segments():
                self.requires_empty_cache = False
                Logger.log_info('using "expandable_segments:True" with the torch cuda memory allocator')
        super().__init__(**kwargs)
        self.train_sampler = None
        self.loss = FasterGS4DLoss(loss_config=self.LOSS)

    @pre_training_callback(priority=50)
    @torch.no_grad()
    def create_sampler(self, _, dataset: 'BaseDataset') -> None:
        """Creates the sampler."""
        self.train_sampler = DatasetSampler(dataset=dataset.train(), random=True)

    @pre_training_callback(priority=40)
    @torch.no_grad()
    def setup_gaussians(self, _, dataset: 'BaseDataset') -> None:
        """Sets up the model."""
        dataset.train()
        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':
            from Methods.FasterGS4D.CapacityTraining import validate_configuration
            validate_configuration(self, dataset)
        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'
                or getattr(self, 'DENSIFICATION_SHAPE_AUDIT', False)
                or getattr(self, 'shape_topology_audit', None) is not None):
            from Methods.FasterGS4D.ShapeTopology import validate_configuration
            validate_configuration(self, dataset)
        if getattr(self, 'MOMENT_MODE', 'native') != 'native':
            from Methods.FasterGS4D.MomentTraining import validate_configuration
            validate_configuration(self, dataset)
        from Methods.FasterGS4D.ThermalBatch import observation
        thermal_batch_mode = getattr(self, 'THERMAL_BATCH_MODE', 'first')
        observation(thermal_batch_mode, self.BATCH_SIZE, 0)
        if thermal_batch_mode != 'first':
            if self.THERMAL_WEIGHT <= 0 or self.THERMAL_PROJECT:
                raise ValueError('Thermal batch averaging requires positive thermal weight and the ordinary thermal loss')
            self.thermal_batch_audit = {
                'mode': thermal_batch_mode, 'batch_size': self.BATCH_SIZE,
                'thermal_weight': self.THERMAL_WEIGHT, 'steps': 0,
                'rgb_view_observations': 0, 'ir_view_observations': 0,
                'thermal_loss_coefficient_sum': 0., 'max_step_coefficient_error': 0.,
                'first_eight_steps': []}
        if self.THERMAL_WEIGHT > 0:
            from Methods.FasterGS4D.Thermal import load_targets
            self.thermal_targets = load_targets(dataset.dataset_path, self.THERMAL_ROOT)
        camera_centers = torch.stack([view.position for view in dataset])
        radius = (1.1 * torch.max(torch.linalg.norm(camera_centers - torch.mean(camera_centers, dim=0), dim=1))).item()
        Logger.log_info(f'training cameras extent: {radius:.2f}')

        timestamps_iterator = (view.timestamp for view in dataset)
        min_timestamp = max_timestamp = next(timestamps_iterator)
        for timestamp in timestamps_iterator:
            if timestamp < min_timestamp:
                min_timestamp = timestamp
            elif timestamp > max_timestamp:
                max_timestamp = timestamp
        if self.DENSIFICATION_RECYCLE_INACTIVE_TIME:
            self.density_time_range = (float(min_timestamp), float(max_timestamp))
        Logger.log_info(f'training temporal extent: {min_timestamp:.2f} to {max_timestamp:.2f}')

        if dataset.point_cloud is not None and not self.RANDOM_INITIALIZATION.FORCE:
            point_cloud = dataset.point_cloud
        else:
            samples = torch.rand((self.RANDOM_INITIALIZATION.N_POINTS, 3), dtype=torch.float32, device=Framework.config.GLOBAL.DEFAULT_DEVICE)
            positions = samples * dataset.bounding_box.size + dataset.bounding_box.min
            if self.RANDOM_INITIALIZATION.ENABLE_CARVING:
                positions = carve(positions, dataset, self.RANDOM_INITIALIZATION.CARVING_IN_ALL_FRUSTUMS, self.RANDOM_INITIALIZATION.CARVING_ENFORCE_ALPHA)
            point_cloud = BasicPointCloud(positions)
        self.model.gaussians.initialize_from_point_cloud(point_cloud, min_timestamp, max_timestamp)
        self.model.gaussians.training_setup(self, radius)
        grid = getattr(self.model, 'motion_grid', None)
        if grid is not None:
            if self.renderer._rgb_sh_mode() != 'native':
                raise ValueError('Persistent grid geometry requires native RGB spherical harmonic evaluation')
            grid.to(self.model.gaussians.spatial_means.device)
            grid.initialize(self.model.gaussians.spatial_means, min_timestamp, max_timestamp)
            self.motion_optimizer = torch.optim.Adam(grid.parameters(), lr=self.MOTION_GRID_LR, fused=True)
            Logger.log_info(f'canonical displacement grid: {tuple(grid.displacements.shape)}; lr={self.MOTION_GRID_LR}')
        self.model.gaussians.reset_densification_info()
        if self.GUIDANCE_MODE != 'none':
            from Methods.FasterGS4D.StructureGuidance import StructureGuidance
            self.structure_guidance = StructureGuidance(self, dataset)
        if getattr(self, 'MOMENT_MODE', 'native') != 'native':
            from Methods.FasterGS4D.MomentTraining import initialize
            initialize(self, dataset)
        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'
                or getattr(self, 'DENSIFICATION_SHAPE_AUDIT', False)):
            from Methods.FasterGS4D.ShapeTopology import initialize
            initialize(self, dataset)
        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':
            from Methods.FasterGS4D.CapacityTraining import initialize
            initialize(self, dataset)

    @training_callback(priority=110, start_iteration=1000, iteration_stride=1000)
    @torch.no_grad()
    def increase_sh_degree(self, *_) -> None:
        """Increase the number of used SH coefficients up to a maximum degree."""
        self.model.gaussians.increase_used_sh_degree()

    @training_callback(priority=100, start_iteration='DENSIFICATION_START_ITERATION', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='DENSIFICATION_INTERVAL')
    @torch.no_grad()
    def densify(self, iteration: int, _) -> None:
        """Apply densification."""
        if getattr(self, 'DENSIFICATION_RECYCLE_INACTIVE_TIME', False) and self.MAX_GAUSSIANS is not None:
            from Methods.FasterGS4D.TemporalCapacity import recycle_for_candidates
            freed = recycle_for_candidates(self.model.gaussians, self.MAX_GAUSSIANS,
                                           self.DENSIFICATION_GRAD_THRESHOLD, self.density_time_range)
            if freed:
                Logger.log_info(f'iteration {iteration}: recycled {freed} time-inactive Gaussians for density proposals')
        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':
            from Methods.FasterGS4D.CapacityTraining import densify
            densify(self, iteration)
            return
        shape_context = nullcontext()
        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'
                or getattr(self, 'DENSIFICATION_SHAPE_AUDIT', False)
                or getattr(self, 'shape_topology_audit', None) is not None):
            from Methods.FasterGS4D.ShapeTopology import density_event
            shape_context = density_event(self, iteration)
        with shape_context as shape_event:
            gaussians = self.model.gaussians
            threshold = self.DENSIFICATION_GRAD_THRESHOLD
            if self.MAX_GAUSSIANS is not None:
                available = self.MAX_GAUSSIANS - len(gaussians.spatial_means)
                if available <= 0:
                    threshold = float('inf')
                else:
                    scores = gaussians.densification_info[1] / gaussians.densification_info[0].clamp_min(1.0)
                    if (scores >= threshold).sum().item() > available:
                        selected = torch.topk(scores, available, sorted=False).indices
                        keep = torch.zeros_like(scores, dtype=torch.bool)
                        keep[selected] = True
                        gaussians.densification_info[1].masked_fill_(~keep, 0.0)
            if shape_event is None:
                gaussians.adaptive_density_control(threshold, 0.005, iteration > self.OPACITY_RESET_INTERVAL)
            else:
                gaussians.adaptive_density_control(threshold, 0.005, iteration > self.OPACITY_RESET_INTERVAL,
                                                  shape_mode=self.DENSIFICATION_SHAPE_MODE, audit_event=shape_event)
            if self.MAX_GAUSSIANS is not None:
                count = len(gaussians.spatial_means)
                if count > self.MAX_GAUSSIANS:
                    raise RuntimeError(f'Gaussian count {count} exceeded budget {self.MAX_GAUSSIANS}')
                if iteration % 1000 == 0:
                    Logger.log_info(f'iteration {iteration}: {count:,} Gaussians after density control')
            if iteration < self.DENSIFICATION_END_ITERATION:
                self.model.gaussians.reset_densification_info()
            if self.requires_empty_cache:
                torch.cuda.empty_cache()

    @training_callback(priority=99, end_iteration='MORTON_ORDERING_END_ITERATION', iteration_stride='MORTON_ORDERING_INTERVAL')
    @torch.no_grad()
    def morton_ordering(self, *_) -> None:
        """Apply morton ordering to all Gaussian parameters and their optimizer states."""
        self.model.gaussians.apply_morton_ordering()

    @training_callback(priority=90, start_iteration='OPACITY_RESET_INTERVAL', end_iteration='DENSIFICATION_END_ITERATION', iteration_stride='OPACITY_RESET_INTERVAL')
    @torch.no_grad()
    def reset_opacities(self, *_) -> None:
        """Reset opacities."""
        self.model.gaussians.reset_opacities()

    @training_callback(priority=90, start_iteration='EXTRA_OPACITY_RESET_ITERATION', end_iteration='EXTRA_OPACITY_RESET_ITERATION')
    @torch.no_grad()
    def reset_opacities_extra(self, _, dataset: 'BaseDataset') -> None:
        """Reset opacities one additional time when using a white background."""
        # original implementation only supports black or white background, this is an attempt to make it work with any color
        if dataset.default_camera.background_color.sum() != 0.0:
            Logger.log_info('resetting opacities one additional time because using non-black background')
            self.model.gaussians.reset_opacities()

    @training_callback(priority=80)
    def training_iteration(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Performs a training step."""
        if getattr(self, 'MOMENT_MODE', 'native') == 'native' and getattr(self, 'moment_training_audit', None) is not None:
            raise ValueError('Cannot switch saved moment history to the native training path')
        # init modes
        self.model.train()
        dataset.train()
        self.loss.train()
        # update learning rate
        self.model.gaussians.update_learning_rate(iteration + 1)

        moment_context = nullcontext()
        if getattr(self, 'MOMENT_MODE', 'native') != 'native':
            from Methods.FasterGS4D.MomentTraining import training_step
            moment_context = training_step(self, iteration)
        shape_context = nullcontext()
        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'
                or getattr(self, 'DENSIFICATION_SHAPE_AUDIT', False)
                or getattr(self, 'shape_topology_audit', None) is not None):
            from Methods.FasterGS4D.ShapeTopology import training_step
            shape_context = training_step(self, iteration)
        capacity_context = nullcontext()
        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':
            from Methods.FasterGS4D.CapacityTraining import TrainingStep
            capacity_context = TrainingStep(self, iteration)
        with moment_context as moment_step, shape_context as shape_step, capacity_context as capacity_step:
            new_densification_info = None
            if iteration < self.DENSIFICATION_END_ITERATION:
                new_densification_info = torch.zeros_like(self.model.gaussians.densification_info)

            from Methods.FasterGS4D.ThermalBatch import observation
            thermal_batch_mode = getattr(self, 'THERMAL_BATCH_MODE', 'first')
            first_thermal_view = first_thermal_background = None
            audit = getattr(self, 'thermal_batch_audit', None)
            rgb_frame_indices, ir_frame_indices, ir_coefficients = [], [], []
            for rgb_slot in range(self.BATCH_SIZE):
                # get random view
                view = self.train_sampler.get(dataset=dataset)['view']
                # render
                bg_color = torch.rand_like(view.camera.background_color) if self.USE_RANDOM_BACKGROUND_COLOR else view.camera.background_color
                if audit is not None:
                    rgb_frame_indices.append(int(view.frame_idx))
                image, densification_info_single = self.renderer.render_image_training(
                    view=view,
                    update_densification_info=iteration < self.DENSIFICATION_END_ITERATION,
                    bg_color=bg_color,
                )
                # calculate loss
                # compose gt with background color if needed  # FIXME: integrate into data model
                rgb_gt = view.rgb
                if (alpha_gt := view.alpha) is not None:
                    rgb_gt = apply_background_color(rgb_gt, alpha_gt, bg_color)
                loss = self.loss(image, rgb_gt) / self.BATCH_SIZE
                if self.GUIDANCE_MODE != 'none':
                    loss = loss + self.structure_guidance.loss(
                        image, rgb_gt, view.frame_idx, iteration, self.LOSS.LAMBDA_L1) / self.BATCH_SIZE
                # backward
                if moment_step is None:
                    loss.backward()
                else:
                    with moment_step.phase('rgb', view.frame_idx, 1.0 / self.BATCH_SIZE):
                        loss.backward()
                if shape_step is not None:
                    shape_step.record('rgb', view.frame_idx, 1.0 / self.BATCH_SIZE)
                if capacity_step is not None:
                    capacity_step.record('rgb', view.frame_idx, 1.0 / self.BATCH_SIZE)
                    if rgb_slot == 0 and iteration < self.DENSIFICATION_END_ITERATION:
                        capacity_step.observe(view, image, rgb_gt)
                thermal_observation = observation(thermal_batch_mode, self.BATCH_SIZE, rgb_slot)
                if self.THERMAL_WEIGHT > 0 and thermal_observation is not None:
                    source_slot, fraction = thermal_observation
                    if rgb_slot == 0:
                        first_thermal_view, first_thermal_background = view, bg_color
                    thermal_view = view if source_slot == rgb_slot else first_thermal_view
                    thermal_background = bg_color if source_slot == rgb_slot else first_thermal_background
                    thermal, _info = self.renderer.render_image_training(thermal_view, False, thermal_background, thermal=True)
                    target = self.thermal_targets[thermal_view.frame_idx].to(thermal).div_(255.)
                    if self.THERMAL_PROJECT:
                        grad, = torch.autograd.grad((thermal - target).square().mean(), self.model.gaussians.thermal_dc)
                        self.model.gaussians.thermal_dc.grad = grad
                    else:
                        if moment_step is None:
                            (self.THERMAL_WEIGHT * fraction * (thermal - target).abs().mean()).backward()
                        else:
                            with moment_step.phase('ir', thermal_view.frame_idx, self.THERMAL_WEIGHT * fraction):
                                (self.THERMAL_WEIGHT * fraction * (thermal - target).abs().mean()).backward()
                    if shape_step is not None:
                        shape_step.record('ir', thermal_view.frame_idx, self.THERMAL_WEIGHT * fraction)
                    if capacity_step is not None:
                        capacity_step.record('ir', thermal_view.frame_idx, self.THERMAL_WEIGHT * fraction)
                    if audit is not None:
                        ir_frame_indices.append(int(thermal_view.frame_idx))
                        ir_coefficients.append(self.THERMAL_WEIGHT * fraction)
                if new_densification_info is not None:
                    new_densification_info += densification_info_single

            if moment_step is not None:
                moment_step.finish_capture()

            if audit is not None:
                expected_indices = (rgb_frame_indices if thermal_batch_mode == 'paired'
                                    else [rgb_frame_indices[0]] * self.BATCH_SIZE)
                assert ir_frame_indices == expected_indices
                coefficient_error = abs(sum(ir_coefficients) - self.THERMAL_WEIGHT)
                assert coefficient_error <= 1e-12
                audit['steps'] += 1
                audit['rgb_view_observations'] += len(rgb_frame_indices)
                audit['ir_view_observations'] += len(ir_frame_indices)
                audit['thermal_loss_coefficient_sum'] += sum(ir_coefficients)
                audit['max_step_coefficient_error'] = max(audit['max_step_coefficient_error'], coefficient_error)
                if len(audit['first_eight_steps']) < 8:
                    audit['first_eight_steps'].append({'iteration': iteration,
                        'rgb_frame_indices': rgb_frame_indices, 'thermal_frame_indices': ir_frame_indices,
                        'ir_loss_coefficients': ir_coefficients})

            if new_densification_info is not None:
                batch_visibility_mask = new_densification_info[0] > 0
                new_densification_info[1][batch_visibility_mask] *= self.BATCH_SIZE / new_densification_info[0][batch_visibility_mask]
                new_densification_info[0].clamp_max_(1.0)
                self.model.gaussians._densification_info += new_densification_info

            # optimizer step
            if moment_step is None:
                self.model.gaussians.optimizer.step()
                self.model.gaussians.optimizer.zero_grad()
            else:
                moment_step.update()
                self.model.gaussians.optimizer.zero_grad(set_to_none=True)
            if getattr(self, 'motion_optimizer', None) is not None:
                self.motion_optimizer.step()
                self.motion_optimizer.zero_grad(set_to_none=True)
            if self.THERMAL_PROJECT and iteration >= self.THERMAL_PROJECT_START and iteration % self.THERMAL_PROJECT_INTERVAL == 0:
                from Methods.FasterGS4D.Fusion import fusion_step
                fusion_step(self, view, iteration)


    @training_callback(active='WANDB.ACTIVATE', priority=10, iteration_stride='WANDB.INTERVAL')
    @torch.no_grad()
    def log_wandb(self, iteration: int, dataset: 'BaseDataset') -> None:
        """Adds Gaussian count to default Weights & Biases logging."""
        Framework.wandb.log({
            '#Gaussians': self.model.gaussians.spatial_means.shape[0]
        }, step=iteration)
        # default logging
        super().log_wandb(iteration, dataset)

    @post_training_callback(priority=1000)
    @torch.no_grad()
    def finalize(self, *_) -> None:
        """Clean up after training."""
        if getattr(self, 'MOMENT_MODE', 'native') != 'native':
            from Methods.FasterGS4D.MomentTraining import finalize
            finalize(self)
        capacity_count_before_cleanup = len(self.model.gaussians._spatial_means)
        n_gaussians = self.model.gaussians.training_cleanup(min_opacity=self.MIN_OPACITY_AFTER_TRAINING)
        Logger.log_info(f'final number of Gaussians: {n_gaussians:,}')
        with open(str(self.output_directory / 'n_gaussians.txt'), 'w') as n_gaussians_file:
            n_gaussians_file.write(
                f'Final number of Gaussians: {n_gaussians:,}\n\n'
                f'N_Gaussians:{n_gaussians}'
            )
        audit = getattr(self, 'thermal_batch_audit', None)
        if audit is not None:
            import json
            assert audit['steps'] == self.model.num_iterations_trained
            assert audit['ir_view_observations'] == audit['steps'] * self.BATCH_SIZE
            (self.output_directory / 'thermal_batch_audit.json').write_text(json.dumps(audit, indent=2))
        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'
                or getattr(self, 'DENSIFICATION_SHAPE_AUDIT', False)
                or getattr(self, 'shape_topology_audit', None) is not None):
            from Methods.FasterGS4D.ShapeTopology import finalize
            finalize(self)
        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':
            from Methods.FasterGS4D.CapacityTraining import finalize
            finalize(self, capacity_count_before_cleanup)
