"""Training-only thermal support for losses against real RGB observations.

No thermal intensity is used as an RGB target. Support maps are detached data,
and normalized per frame so the method does not merely scale the RGB loss.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def support(image):
    """Three-channel Sobel magnitude, top quintile, 5x5 support.

    Replicate padding matches scipy.ndimage's half-sample reflect for radius 1.
    """
    padded = F.pad(image, (1, 1, 1, 1), mode='replicate')
    horizontal = padded[:, :, 2:] - padded[:, :, :-2]
    vertical = padded[:, 2:, :] - padded[:, :-2, :]
    dx = (horizontal[:, :-2, :] + 2 * horizontal[:, 1:-1, :] + horizontal[:, 2:, :]) / 8
    dy = (vertical[:, :, :-2] + 2 * vertical[:, :, 1:-1] + vertical[:, :, 2:]) / 8
    magnitude = (dx.square() + dy.square()).mean(dim=-3, keepdim=True).sqrt()
    selected = torch.argsort(magnitude.flatten(), stable=True)[-math.ceil(0.2 * magnitude.numel()):]
    mask = torch.zeros_like(magnitude)
    mask.flatten()[selected] = (magnitude.flatten()[selected] > 0).to(image)
    return F.max_pool2d(mask.unsqueeze(0), 5, stride=1, padding=2).squeeze(0)


class StructureGuidance:
    def __init__(self, trainer, dataset):
        self.mode = trainer.GUIDANCE_MODE
        if self.mode not in ('uniform', 'thermal', 'rgbguide', 'shuffle', 'dark'):
            raise ValueError(f'Unknown guidance mode: {self.mode}')
        self.strength = trainer.GUIDANCE_STRENGTH
        self.gradient_weight = trainer.GUIDANCE_GRADIENT_WEIGHT
        self.reweight_l1 = getattr(trainer, 'GUIDANCE_L1_REWEIGHT', True)
        self.start = trainer.GUIDANCE_WARMUP_START
        self.end = trainer.GUIDANCE_WARMUP_END
        self.fade_start = getattr(trainer, 'GUIDANCE_FADE_START', None)
        self.fade_end = getattr(trainer, 'GUIDANCE_FADE_END', None)
        if (self.fade_start is None) != (self.fade_end is None):
            raise ValueError('Guidance fade requires both start and end, or neither')
        if self.fade_end is not None and not self.end <= self.fade_start < self.fade_end:
            raise ValueError('Guidance fade must start after warmup and have positive duration')
        self.maps = {}
        self.assignment = {}
        if self.mode == 'uniform':
            return
        frames = json.loads((dataset.dataset_path / 'alignment.json').read_text())['train']
        assigned = list(range(len(frames)))
        if self.mode == 'shuffle':
            groups = {}
            for index, frame in enumerate(frames):
                camera = 'left' if '_left_' in frame['rgb'] else 'right'
                groups.setdefault(camera, []).append(index)
            for indices in groups.values():
                offset = len(indices) // 2
                for j, index in enumerate(indices):
                    assigned[index] = indices[(j + offset) % len(indices)]
        with torch.no_grad():
            for index, view in enumerate(dataset.train()):
                rgb = view.rgb
                luminance = (rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]).sum(0, keepdim=True)
                darkness = (1.0 - luminance / 0.2).clamp(0, 1)
                if self.mode == 'dark':
                    structure = torch.ones_like(darkness)
                else:
                    source = rgb if self.mode == 'rgbguide' else trainer.thermal_targets[assigned[index]].to(rgb).div(255.)
                    structure = support(source)
                self.maps[view.frame_idx] = (darkness * structure).to(dtype=torch.float16)
                self.assignment[str(view.frame_idx)] = assigned[index]
        (trainer.output_directory / 'guidance_assignment.json').write_text(json.dumps(self.assignment, indent=2))

    def activation(self, iteration):
        """Fixed training-iteration schedule; old recovery objects keep no fade."""
        ramp = max(0.0, min(1.0, (iteration - self.start) / max(1, self.end - self.start)))
        fade_end = getattr(self, 'fade_end', None)
        if fade_end is not None:
            ramp *= max(0.0, min(1.0, (fade_end - iteration) / (fade_end - self.fade_start)))
        return ramp

    def loss(self, prediction, target, frame_idx, iteration, l1_coefficient):
        ramp = self.activation(iteration)
        if self.mode == 'uniform':
            weight = torch.ones_like(target[:1])
        else:
            weight = 1.0 + ramp * self.strength * self.maps[frame_idx].to(target)
            weight = weight / weight.mean()
        # Correct the existing L1 into normalized importance-weighted L1.
        correction = (l1_coefficient * ((prediction - target).abs() * (weight - 1.0)).mean()
                      if self.reweight_l1 else prediction.new_zeros(()))
        gradient = prediction.new_zeros(())
        for scale in (1, 2):
            p, t, w = prediction, target, weight
            if scale > 1:
                p = F.avg_pool2d(p, scale)
                t = F.avg_pool2d(t, scale)
                w = F.avg_pool2d(w, scale)
            dx = ((p[:, :, 1:] - p[:, :, :-1]) - (t[:, :, 1:] - t[:, :, :-1])).abs()
            dy = ((p[:, 1:, :] - p[:, :-1, :]) - (t[:, 1:, :] - t[:, :-1, :])).abs()
            wx = 0.5 * (w[:, :, 1:] + w[:, :, :-1])
            wy = 0.5 * (w[:, 1:, :] + w[:, :-1, :])
            gradient = gradient + 0.25 * ((dx * wx).mean() + (dy * wy).mean())
        return correction + ramp * self.gradient_weight * gradient
