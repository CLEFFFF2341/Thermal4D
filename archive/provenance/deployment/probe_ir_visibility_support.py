"""Measure frozen R10 IR errors where RGB geometry supplies no latent support."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.utils import rgb_to_sh0


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def state_hash(model):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, v in model.state_dict().items()}


def four_zero(alpha, grid):
    height, width = alpha.shape
    x = (grid[..., 0] + 1) * width / 2 - .5
    y = (grid[..., 1] + 1) * height / 2 - .5
    x0, y0 = x.floor().long(), y.floor().long()
    valid = (x0 >= 0) & (x0 + 1 < width) & (y0 >= 0) & (y0 + 1 < height)
    mask = valid.clone()
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        mask &= alpha[(y0 + dy).clamp(0, height - 1), (x0 + dx).clamp(0, width - 1)] == 0
    return mask, valid


def main():
    torch.set_num_threads(2)
    out = ROOT / 'reports/thermal_v2/round10_ir_support_probe_20261106'
    out.mkdir(exist_ok=False)
    run = ROOT / 'reports/thermal_v2/round10_feature_ir_s0'
    protocol = json.loads((run / 'protocol.json').read_text())
    assert not protocol['official_test_used']
    indices = protocol['training_indices']
    assert len(indices) == 640 and set(indices).isdisjoint(protocol['validation_indices'])
    for name, digest in protocol['source_sha256'].items():
        assert sha(ROOT / name) == digest, name
    design = dict(created_utc=datetime.now(timezone.utc).isoformat(), training_indices=indices,
        checkpoint_sha256=sha(run / 'prefix.train'), source_sha256=sha(Path(__file__)),
        optimization_steps=0, official_test_used=False, main_validation_used=False,
        alpha_bins=[0, .01, .05, .2, .5, .8, 1.00001],
        exact_zero_rule='All four bilinear source neighbors have exactly zero alpha; all neighbors must be in bounds.',
        high_opacity_rule='One read-only constant-one rendering with raw opacity 20; all other Gaussian geometry/time/visibility settings fixed.',
        high_opacity_sensor_support_rule='Actual grid_sample(alpha_high) > 0, rather than a positive source neighbor with potentially zero interpolation weight.',
        purpose='Test whether exact missing latent support materially contributes to IR fitting error; low nonzero alpha does not imply non-identifiability.',
        interpretation='High-opacity support is a counterfactual upper-support probe, not true visibility or a proposed RGB normalization. No reconstruction quality claim.')
    (out / 'protocol.json').write_text(json.dumps(design, indent=2))
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    views = {v.frame_idx: v for v in dataset.data['train']}
    # Loader reads official training-side IR; statistics below use only the fixed 640 optimization indices.
    targets = load_targets(dataset.dataset_path, 'dataset/dtg/HairDryerDark/thermal')
    trainer = torch.load(run / 'prefix.train', weights_only=False)
    assert trainer.model.num_iterations_trained == 30000
    trainer.model.eval()
    gs = trainer.model.gaussians
    before = state_hash(trainer.model)
    px, py = protocol['arguments']['ir_crop_x'], protocol['arguments']['ir_crop_y']
    names = ['exact_zero', 'zero_persists_at_high_opacity', 'zero_gains_some_high_opacity_support',
             '0_to_.01', '.01_to_.05', '.05_to_.2', '.2_to_.5', '.5_to_.8', '.8_to_1']
    totals = {name: dict(pixels=0, absolute_error_sum=0., squared_error_sum=0.) for name in names}
    histogram = np.zeros((3, 256), dtype=np.int64)
    rows = []
    full_pixels = 0
    full_abs = full_square = 0.
    zero_with_four_high_zero = 0
    zero_prediction_min, zero_prediction_max = np.full(3, np.inf), np.full(3, -np.inf)
    high_opacity = torch.full_like(gs.raw_opacities, 20.)
    constant_sh = rgb_to_sh0(torch.ones((len(gs.spatial_means), 3), device=high_opacity.device))[:, None].contiguous()
    with torch.no_grad():
        for position, frame in enumerate(indices):
            view = views[frame]
            features = trainer.renderer.latent_image(view, detach_geometry=True)
            alpha = features[5]
            assert torch.isfinite(features).all() and alpha.min() >= 0 and alpha.max() <= 1.00001
            assert torch.count_nonzero(features[:5, alpha == 0]) == 0, 'Zero alpha must also imply zero latent features'
            value = trainer.model.shared_spectral_decoder.ir_scalar(features) * 255
            index = value.floor().long().clamp(0, 254)
            fraction = value - index
            palette = trainer.model.thermal_palette
            image = (palette[index] * (1 - fraction[..., None]) + palette[index + 1] * fraction[..., None]).permute(2, 0, 1).contiguous()
            rig = int(trainer.model.thermal_observation_rigs[view.global_frame_idx])
            theta = trainer.model.thermal_observation_affines[rig, round(view.timestamp * 735)]
            grid = F.affine_grid(theta[None], (1, *image.shape), align_corners=False)
            sensor = F.grid_sample(image[None], grid, align_corners=False)[0][:, py:-py, px:-px].clamp(0, 1) * 255
            target = targets[frame, :, py:-py, px:-px].to(sensor)
            error = sensor - target
            absolute, square = error.abs().mean(0), error.square().mean(0)
            warped_alpha = F.grid_sample(alpha[None, None], grid, align_corners=False)[0, 0, py:-py, px:-px]
            high_alpha = diff_rasterize(spatial_means=gs.spatial_means, temporal_means=gs.temporal_means,
                spatial_scales=gs.raw_spatial_scales, temporal_scales=gs.raw_temporal_scales,
                left_isoclinic_rotations=gs.raw_left_isoclinic_rotations, right_isoclinic_rotations=gs.raw_right_isoclinic_rotations,
                opacities=high_opacity, sh_coefficients_0=constant_sh,
                sh_coefficients_rest=gs.sh_coefficients_rest.detach(), densification_info=torch.empty(0),
                rasterizer_settings=extract_settings(view, 1, high_opacity.new_zeros(3)))[0]
            source_grid = grid[0, py:-py, px:-px]
            zero, valid = four_zero(alpha, source_grid)
            high_zero, high_valid = four_zero(high_alpha, source_grid)
            assert torch.equal(valid, high_valid) and valid.all(), 'The fixed safe crop must exclude padding'
            assert torch.count_nonzero(warped_alpha[zero]) == 0, 'Manual four-neighbor zero mask disagrees with actual grid_sample'
            warped_high_alpha = F.grid_sample(high_alpha[None, None], grid, align_corners=False)[0, 0, py:-py, px:-px]
            masks = {'exact_zero': zero, 'zero_persists_at_high_opacity': zero & (warped_high_alpha == 0),
                     'zero_gains_some_high_opacity_support': zero & (warped_high_alpha > 0)}
            zero_with_four_high_zero += int((zero & high_zero).sum())
            edges = design['alpha_bins']
            for i, name in enumerate(names[3:]):
                masks[name] = (warped_alpha > edges[i]) & (warped_alpha <= edges[i + 1])
                assert not (masks[name] & zero).any()
            row = dict(frame=frame, mean_alpha=float(warped_alpha.mean()),
                mae=float(absolute.mean()), psnr=float(-10 * (square.mean() / 255**2).clamp_min(1e-12).log10()), bins={})
            for name, mask in masks.items():
                item = dict(pixels=int(mask.sum()), absolute_error_sum=float(absolute[mask].double().sum()),
                            squared_error_sum=float(square[mask].double().sum()))
                row['bins'][name] = item
                for key, value in item.items():
                    totals[name][key] += value
            if zero.any():
                selected = target[:, zero].byte().cpu().numpy()
                for channel in range(3):
                    histogram[channel] += np.bincount(selected[channel], minlength=256)
                prediction = sensor[:, zero]
                zero_prediction_min = np.minimum(zero_prediction_min, prediction.amin(1).cpu().numpy())
                zero_prediction_max = np.maximum(zero_prediction_max, prediction.amax(1).cpu().numpy())
            full_pixels += absolute.numel()
            full_abs += float(absolute.double().sum())
            full_square += float(square.double().sum())
            rows.append(row)
            if (position + 1) % 80 == 0:
                print(json.dumps(dict(processed=position + 1, exact_zero_pixels=totals['exact_zero']['pixels'])), flush=True)
    assert before == state_hash(trainer.model), 'Counterfactual probe changed model state'
    n = totals['exact_zero']['pixels']
    lower_bound = None
    if n:
        axis = np.arange(256, dtype=np.float64)
        means = (histogram * axis).sum(1) / n
        variance = (histogram * axis**2).sum(1) / n - means**2
        lower_bound = dict(best_unconstrained_constant_rgb=means.tolist(), minimum_mse=float(variance.mean()),
            minimum_sse=float(variance.mean() * n),
            fraction_of_total_observed_ir_sse=float(variance.mean() * n / full_square),
            prediction_range_255=[zero_prediction_min.tolist(), zero_prediction_max.tolist()],
            scope='Lower bound for a single arbitrary RGB-valued constant over exact-zero support; palette restriction could only increase this bound. It is not a bound for a changed geometry.')
    for item in totals.values():
        item.update(pixel_fraction=item['pixels'] / full_pixels,
                    absolute_error_fraction=item['absolute_error_sum'] / full_abs,
                    squared_error_fraction=item['squared_error_sum'] / full_square,
                    mae=item['absolute_error_sum'] / item['pixels'] if item['pixels'] else None)
    result = dict(checks_passed=True, optimization_steps=0, main_validation_used=False, official_test_used=False,
        frames=640, pixels=full_pixels, mean_frame_psnr=float(np.mean([x['psnr'] for x in rows])),
        mae=full_abs / full_pixels, bins=totals, exact_zero_constant_lower_bound=lower_bound,
        target_histogram_at_exact_zero=histogram.tolist(), model_state_unchanged=True,
        source_sha256=sha(Path(__file__)), checkpoint_sha256=design['checkpoint_sha256'], frame_rows=rows,
        zero_warped_alpha_without_four_zero_neighbors_pixels=full_pixels - sum(totals[k]['pixels'] for k in ['exact_zero'] + names[3:]),
        current_zero_with_all_four_high_opacity_neighbors_zero_pixels=zero_with_four_high_zero,
        scope=design['interpretation'])
    assert result['zero_warped_alpha_without_four_zero_neighbors_pixels'] >= 0
    (out / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ['frame_rows', 'target_histogram_at_exact_zero']}, indent=2))
    Framework.teardown()


if __name__ == '__main__':
    main()
