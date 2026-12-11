"""Finite-difference, reduced-space appearance elimination for a real-data pilot.

Only sampled position directions and sampled DC appearance directions are covered.
This is a local least-squares experiment, not a full-scene Schur solver.
"""
import json
import torch
import torch.nn.functional as F


def eliminate(appearance, geometry, residual):
    u, singular, _ = torch.linalg.svd(appearance, full_matrices=False)
    keep = singular > max(float(singular.max()) * 1e-4, 1e-7)
    q = u[:, keep]
    return geometry - q @ (q.T @ geometry), residual - q @ (q.T @ residual), int(keep.sum())


@torch.no_grad()
def fusion_step(trainer, view, iteration):
    gaussians = trainer.model.gaussians
    position = gaussians.spatial_means
    rgb = gaussians._sh_coefficients_0
    thermal = gaussians.thermal_dc
    params = [position, rgb, thermal]
    saved = [p.clone() for p in params]
    # Independent random generator leaves the training-view sampling unchanged.
    generator = torch.Generator(device=position.device).manual_seed(81000 + iteration)
    centered = position - position.mean(0)
    extent = centered.square().mean().sqrt().clamp_min(1e-4)
    spatial = centered / extent
    position_step = float(gaussians.spatial_scales.median().clamp_min(1e-5)) * 0.05
    appearance_step = 0.03

    def directions(param, count, step):
        result = []
        for _ in range(count):
            frequency = torch.randn(3, device=position.device, generator=generator)
            phase = torch.rand((), device=position.device, generator=generator) * 6.283185
            mask = torch.sin(spatial @ frequency + phase)
            vector = torch.randn(param.shape[1:], device=param.device, generator=generator)
            vector /= vector.norm().clamp_min(1e-8)
            result.append(mask.reshape((-1,) + (1,) * (param.ndim - 1)) * vector * step)
        return result

    geometry_directions = directions(position, 6, position_step)
    appearance_directions = [directions(rgb, 8, appearance_step), directions(thermal, 8, appearance_step)]

    def flatten(image):
        # Identical observation operator for prediction and target.
        return F.avg_pool2d(image[None], 4)[0].flatten() / 0.03

    targets = [flatten(view.rgb), flatten(trainer.thermal_targets[view.frame_idx].to(position).float() / 255)]

    def render(modality):
        image, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color, thermal=bool(modality))
        return flatten(image)

    def restore():
        for param, value in zip(params, saved):
            param.copy_(value)

    def jacobian(param, basis, modality):
        columns = []
        original = param.clone()
        for direction in basis:
            param.copy_(original + direction)
            plus = render(modality)
            param.copy_(original - direction)
            minus = render(modality)
            columns.append((plus - minus) / 2)
        param.copy_(original)
        return torch.stack(columns, 1)

    accepted = False
    record = dict(iteration=iteration, frame_idx=view.frame_idx, timestamp=float(view.timestamp), position_step=position_step)
    try:
        residuals = [render(m) - targets[m] for m in range(2)]
        geometry = [jacobian(position, geometry_directions, m) for m in range(2)]
        appearance = [jacobian(params[m+1], appearance_directions[m], m) for m in range(2)]
        reduced = [eliminate(appearance[m], geometry[m], residuals[m]) for m in range(2)]
        if not trainer.THERMAL_ELIMINATE:
            reduced = [(geometry[m], residuals[m], 0) for m in range(2)]
        a = torch.cat([r[0] for r in reduced])
        e = torch.cat([r[1] for r in reduced])
        h = a.T @ a
        damping = h.diag().mean().clamp_min(1e-6) * 1e-3
        delta = torch.linalg.solve(h + damping * torch.eye(6, device=h.device), -a.T @ e)
        delta /= delta.norm().clamp_min(1.)
        appearance_delta = [torch.linalg.pinv(appearance[m], rtol=1e-4) @ -(residuals[m] + geometry[m] @ delta) for m in range(2)]
        shifts = [sum(d * v for d, v in zip(geometry_directions, delta))]
        shifts += [sum(d * v for d, v in zip(appearance_directions[m], appearance_delta[m])) for m in range(2)]
        # Bound the complete proposal, including appearance, by scaling all blocks together.
        largest = max(float(shifts[1].abs().max()), float(shifts[2].abs().max()))
        scale = min(1., 0.1 / max(largest, 1e-8))
        before = [float(r.square().mean()) for r in residuals]
        after = before
        for fraction in [1., 0.5, 0.25]:
            for param, value, shift in zip(params, saved, shifts):
                param.copy_(value + fraction * scale * shift)
            after = [float((render(m) - targets[m]).square().mean()) for m in range(2)]
            if all(torch.isfinite(p).all() for p in params) and sum(after) < sum(before):
                accepted = True
                break
        record.update(accepted=accepted, before=before, after=after, appearance_ranks=[r[2] for r in reduced], projected_information_trace=[float((r[0]**2).sum()) for r in reduced])
    finally:
        if not accepted:
            restore()
    with (trainer.output_directory / 'fusion.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
