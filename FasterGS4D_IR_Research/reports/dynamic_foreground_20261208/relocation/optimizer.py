"""Relocate unreachable native Gaussians to surfaces with observed training residuals."""
from pathlib import Path
import numpy as np

from .proposals import HERE, archive_path, read, save, sha


def select(cloud, anchor_ids, render):
    proposals, scores, raw = [], [], []
    for frame in anchor_ids:
        ids = np.flatnonzero(cloud["anchor"] == frame)
        x, y = cloud["xy"][ids].T
        prediction = render(frame)[y, x].astype(np.float32, copy=False)
        residual = np.sqrt(np.mean((prediction - cloud["rgb"][ids])**2, axis=1))
        weighted = residual * (1 + .5*cloud["dark"][ids])
        order = np.argsort(-weighted, kind="stable")
        keep = order[residual[order] >= 8][:2200]
        proposals.append(ids[keep])
        scores.append(weighted[keep])
        raw.append(residual[keep])
    proposals, scores, raw = map(np.concatenate, (proposals, scores, raw))
    ordering = np.argsort(-scores, kind="stable")
    return proposals[ordering], raw[ordering]


def install(trainer, scene, torch, report, *, before_reset=False):
    from Methods.Base.utils import training_callback
    from Methods.FasterGS4D.TemporalCapacity import unreachable_indices
    from Methods.FasterGS4D.utils import rgb_to_sh0
    from Optim.adam_utils import reset_state
    path = archive_path(scene)
    receipt = read(HERE/scene/"proposals.json")
    assert sha(path) == receipt["sha256"]
    with np.load(path) as packed:
        cloud = {key: packed[key] for key in packed.files}
    events = []

    def rank(self, dataset, group):
        views = dataset.data["train"]
        anchors = np.unique(cloud["anchor"][cloud["batch"] == group])
        def render(frame):
            view = views[frame]
            assert abs(view.timestamp-float(cloud["t"][np.searchsorted(cloud["anchor"], frame)])) < 1e-6
            return self.renderer.render_image_inference(view)["rgb"].mul(255).cpu().numpy()
        candidates, residuals = select(cloud, anchors, render)
        return len(anchors), candidates, residuals

    pending = {}
    if before_reset:
        assert trainer.OPACITY_RESET_INTERVAL == 3000 and trainer.DENSIFICATION_END_ITERATION == 14900
        assert type(trainer).reset_opacities.priority < 91 < type(trainer).morton_ordering.priority

        @training_callback(priority=91, start_iteration=6000, end_iteration=12000, iteration_stride=6000)
        @torch.no_grad()
        def measure(self, iteration, dataset):
            assert not pending
            pending[iteration+1] = rank(self,dataset,iteration//6000-1)

        type(trainer).measure_before_reset = measure

    @training_callback(priority=105, start_iteration=6001, end_iteration=24002, iteration_stride=6000)
    @torch.no_grad()
    def relocate(self, iteration, dataset):
        views = dataset.data["train"]
        gs = self.model.gaussians
        if before_reset and iteration in (6001,12001):
            anchors, candidates, residuals = pending.pop(iteration)
            scored_step = iteration-1
        else:
            anchors, candidates, residuals = rank(self,dataset,(iteration-6001)//6000)
            scored_step = iteration
        rows = unreachable_indices(gs, (views[0].timestamp, views[-1].timestamp), len(candidates))
        count = len(rows)
        chosen = candidates[:count]
        if count:
            def take(name):
                return torch.as_tensor(cloud[name][chosen], device=rows.device, dtype=torch.float32)
            gs._spatial_means[rows] = take("xyz")
            gs._temporal_means[rows] = take("t")[:, None]
            gs._spatial_scales[rows] = take("sigma_xyz").log()[:, None].expand(-1, 3)
            gs._temporal_scales[rows] = take("sigma_t").log()[:, None]
            gs._sh_coefficients_0[rows] = rgb_to_sh0(take("rgb")[:, None, :]/255)
            gs._sh_coefficients_rest[rows] = 0
            gs.thermal_dc[rows] = rgb_to_sh0(take("thermal")[:, None, :]/255)
            gs._opacities[rows] = np.log(.1/.9)
            for rotation in (gs._left_isoclinic_rotations, gs._right_isoclinic_rotations):
                rotation[rows] = 0
                rotation[rows, 0] = 1
            if gs.densification_info is not None:
                gs.densification_info[:, rows] = 0
            reset_state(gs.optimizer, indices=rows)
            for item in gs.optimizer.param_groups:
                parameter, = item["params"]
                if parameter.grad is not None:
                    parameter.grad[rows] = 0
        events.append(dict(step=iteration, scored_step=scored_step, anchors=anchors, eligible=len(candidates), relocated=count,
                      dark_edge_slots=int(cloud["dark"][chosen].sum()), active_population=len(gs.spatial_means),
                      selected_train_residual_rms_u8_mean=float(residuals[:count].mean()) if count else None))
        save(report/"relocation.json", dict(scene=scene, proposals_sha256=receipt["sha256"],
             script_sha256=sha(Path(__file__)), events=events))
    type(trainer).relocate_unreachable = relocate
