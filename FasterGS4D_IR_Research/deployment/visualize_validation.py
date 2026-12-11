"""CPU-only fixed-frame visual audit of completed 92-frame validation runs.

The five indices and error-map scale are fixed in source, never selected from
model residuals. This does not render models, initialize CUDA, or read official
test predictions. PNGs retain the supplied sRGB intensity without enhancement.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
INDICES = (0, 23, 46, 69, 91)
ERROR_LIMIT = 0.02

spec = importlib.util.spec_from_file_location('_validation_visual_evaluator', ROOT / 'deployment/evaluate.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

torch.set_num_threads(2)


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(name: str):
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Pass an experiment name, not a path')
    directory = ROOT / 'reports' / name
    info_path, metric_path = directory / 'run.json', directory / 'metrics.json'
    info, metric = json.loads(info_path.read_text()), json.loads(metric_path.read_text())
    if info['train_views'] != 644 or info['eval_views'] != 92 or info.get('rendered_views') != 92:
        raise ValueError(f'{name} is not the completed training-only holdout experiment')
    if not info.get('parameters_finite') or metric['frames'] != 92:
        raise ValueError(f'{name} lacks completed model/evaluation validation')
    image_path = Path(info['evaluation_path']).resolve()
    if not image_path.is_relative_to(ROOT / 'output') or image_path.name != 'evaluation':
        raise ValueError(f'Unexpected validation image directory: {image_path}')
    expected = {f'{index:05d}.png' for index in range(92)}
    for part in ('renders', 'gt', 'thermal'):
        if {p.name for p in (image_path / part).glob('*.png')} != expected:
            raise ValueError(f'{name}/{part} has an incomplete or mismatched frame set')
    return {'info': info, 'metric': metric, 'images': image_path,
            'report_sha256': sha256(info_path), 'metric_sha256': sha256(metric_path)}


def regional_gradient_map(pred, target, mask):
    """Average valid outgoing x/y edge error at each source pixel.

    Both endpoints must be in the same fixed ROI. Variable edge counts mean the
    unweighted mean of displayed pixels is not the pooled gradient_MAE metric.
    """
    residual = pred.astype(np.float64) - target.astype(np.float64)
    horizontal = mask[:, :-1] & mask[:, 1:]
    vertical = mask[:-1, :] & mask[1:, :]
    dx = np.abs(residual[:, 1:] - residual[:, :-1]).mean(axis=-1)
    dy = np.abs(residual[1:] - residual[:-1]).mean(axis=-1)
    sums = np.zeros(mask.shape, dtype=np.float64)
    counts = np.zeros(mask.shape, dtype=np.int16)
    sums[:, :-1] += dx * horizontal
    sums[:-1, :] += dy * vertical
    counts[:, :-1] += horizontal
    counts[:-1, :] += vertical
    values = np.full(mask.shape, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=values, where=counts > 0)
    return values, counts


def axes_image(axis, pixels, *, title=None):
    axis.imshow(pixels, interpolation='nearest', vmin=0, vmax=1)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    if title:
        axis.set_title(title, fontsize=12, pad=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', default=['val_ir_s0', 'val_uniform_s0', 'val_thermal_s0'])
    parser.add_argument('--labels', nargs='+', default=None)
    parser.add_argument('--reference', default='val_ir_s0')
    parser.add_argument('--candidate', default='val_thermal_s0')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/round1_visual')
    args = parser.parse_args()
    if not 2 <= len(args.runs) <= 4 or len(set(args.runs)) != len(args.runs):
        parser.error('Provide two to four distinct completed validation runs')
    if args.reference not in args.runs or args.candidate not in args.runs:
        parser.error('Reference and candidate must be listed in --runs')
    labels = args.labels or [{'val_ir_s0': 'IR 0.1', 'val_uniform_s0': 'Uniform structure',
                             'val_thermal_s0': 'TSG, strength 2'}.get(name, name) for name in args.runs]
    if len(labels) != len(args.runs):
        parser.error('Supply exactly one label per run')
    runs = {name: read_run(name) for name in args.runs}
    reference = runs[args.reference]
    for name, run in runs.items():
        for key in ('gt_sha256', 'thermal_sha256'):
            if run['metric'][key] != reference['metric'][key]:
                raise ValueError(f'Ground truth hashes differ for {name}: {key}')
        if run['metric']['protocol'] != reference['metric']['protocol']:
            raise ValueError(f'Metric protocols differ for {name}')
    manifest = json.loads((ROOT / 'data/validation/alignment.json').read_text())
    if len(manifest['train']) != 644 or len(manifest['test']) != 92:
        raise ValueError('Validation manifest has changed')
    columns = len(runs) + 1
    figure, axes = plt.subplots(5, columns, figsize=(min(18, 3.9 * columns), 14.6), dpi=100)
    figure.subplots_adjust(left=.028, right=.992, bottom=.035, top=.935, hspace=.12, wspace=.025)
    figure.suptitle('Fixed validation frames: 0, 23, 46, 69, 91 | 30,000 iterations\n'
                   'Native sRGB appearance; no brightness / contrast enhancement', fontsize=15, y=.985)
    figure.text(.5, .012, 'Examples are fixed by index, not selected for improvement. Aggregate conclusions use all 92 validation frames.',
                ha='center', fontsize=10)
    diagnostic, dax = plt.subplots(5, 4, figsize=(16.8, 15.4), dpi=100)
    diagnostic.subplots_adjust(left=.032, right=.988, bottom=.105, top=.935, hspace=.12, wspace=.025)
    diagnostic.suptitle(f'Error change: {args.candidate} minus {args.reference}\n'
                       'Blue = smaller error; red = larger error. Thermal palette is not physical temperature.',
                       fontsize=14, y=.985)
    colormap = matplotlib.colormaps['coolwarm'].copy()
    colormap.set_bad('#b8b8b8')
    norm = TwoSlopeNorm(vmin=-ERROR_LIMIT, vcenter=0, vmax=ERROR_LIMIT)
    evidence = {'selection': {'validation_indices': list(INDICES), 'metric_selected': False,
                              'optimization_views': 644, 'validation_views': 92,
                              'official_test_predictions_read': False},
                'reference': args.reference, 'candidate': args.candidate,
                'error_map': {'range': [-ERROR_LIMIT, ERROR_LIMIT], 'units': 'sRGB in [0,1]',
                              'sign': 'candidate absolute error minus reference absolute error',
                              'display_only': True,
                              'gradient_gray': 'No outgoing edge with both endpoints in fixed ROI',
                              'gradient_display_mean_is_not_pooled_metric': True},
                'runs': {name: {'evaluation_path': str(run['images']),
                                'run_json_sha256': run['report_sha256'], 'metrics_json_sha256': run['metric_sha256']}
                         for name, run in runs.items()}, 'frames': []}
    for row, index in enumerate(INDICES):
        filename = f'{index:05d}.png'
        gt = evaluation.read_rgb(reference['images'] / 'gt' / filename)
        thermal = evaluation.read_rgb(reference['images'] / 'thermal' / filename)
        mask = evaluation.region_masks(gt, thermal)['dark_thermal_structure']
        predictions = {name: evaluation.read_rgb(run['images'] / 'renders' / filename) for name, run in runs.items()}
        for name, run in runs.items():
            if not np.array_equal(gt, evaluation.read_rgb(run['images'] / 'gt' / filename)):
                raise ValueError(f'GT pixel mismatch at {name}/{filename}')
            if not np.array_equal(thermal, evaluation.read_rgb(run['images'] / 'thermal' / filename)):
                raise ValueError(f'Thermal pixel mismatch at {name}/{filename}')
        axes_image(axes[row, 0], gt, title='RGB ground truth' if row == 0 else None)
        axes[row, 0].text(-.01, .5, f'{index:02d}', transform=axes[row, 0].transAxes,
                          ha='right', va='center', fontsize=11, fontweight='bold')
        for col, (name, label) in enumerate(zip(args.runs, labels), 1):
            axes_image(axes[row, col], predictions[name], title=label if row == 0 else None)
        overlay = gt.copy()
        overlay[mask] = .72 * overlay[mask] + .28 * np.array([0., 1., 1.])
        axes_image(dax[row, 0], overlay, title='GT + fixed ROI (cyan)' if row == 0 else None)
        dax[row, 0].text(-.01, .5, f'{index:02d}', transform=dax[row, 0].transAxes,
                         ha='right', va='center', fontsize=11, fontweight='bold')
        axes_image(dax[row, 1], thermal, title='Thermal pseudo-color GT' if row == 0 else None)
        base, candidate = predictions[args.reference], predictions[args.candidate]
        pixel_delta = np.abs(candidate - gt).mean(-1) - np.abs(base - gt).mean(-1)
        candidate_gradient, counts = regional_gradient_map(candidate, gt, mask)
        reference_gradient, base_counts = regional_gradient_map(base, gt, mask)
        assert np.array_equal(counts, base_counts)
        gradient_delta = candidate_gradient - reference_gradient
        pixel_display = dax[row, 2].imshow(pixel_delta, cmap=colormap, norm=norm, interpolation='nearest')
        gradient_display = dax[row, 3].imshow(gradient_delta, cmap=colormap, norm=norm, interpolation='nearest')
        for col, title in ((2, 'RGB absolute error change'), (3, 'ROI gradient error change')):
            dax[row, col].set_xticks([]); dax[row, col].set_yticks([])
            for spine in dax[row, col].spines.values():
                spine.set_visible(False)
            if row == 0:
                dax[row, col].set_title(title, fontsize=12, pad=7)
        frame_record = {'validation_index': index, 'filename': filename,
                        'source_rgb_name': Path(manifest['test'][index]['rgb']).name,
                        'timestamp': manifest['test'][index]['timestamp'],
                        'roi_pixels': int(mask.sum()), 'roi_coverage': float(mask.mean()),
                        'pixel_delta_display_clipped_fraction': float((np.abs(pixel_delta) > ERROR_LIMIT).mean()),
                        'roi_gradient_delta_display_clipped_fraction': float((np.abs(gradient_delta[counts > 0]) > ERROR_LIMIT).mean()),
                        'gt_png_sha256': sha256(reference['images'] / 'gt' / filename),
                        'thermal_png_sha256': sha256(reference['images'] / 'thermal' / filename), 'runs': {}}
        for name, pred in predictions.items():
            inside = evaluation.region_error(pred, gt, mask)
            outside = evaluation.region_error(pred, gt, ~mask)
            frame_record['runs'][name] = {
                'render_png_sha256': sha256(runs[name]['images'] / 'renders' / filename),
                'roi_gradient_MAE': inside['gradient_MAE'], 'roi_pixel_MAE': inside['MAE'],
                'outside_pixel_MAE': outside['MAE'], 'roi_PSNR': inside['PSNR'], 'outside_PSNR': outside['PSNR']}
        # The weighted visual field must reproduce the independently implemented metric.
        for pred, field in ((base, reference_gradient), (candidate, candidate_gradient)):
            actual = evaluation.gradient_error(pred, gt, mask)['gradient_MAE']
            from_map = float(np.nansum(field * counts) / counts.sum())
            if not np.isclose(actual, from_map, rtol=1e-12, atol=1e-12):
                raise AssertionError('Diagnostic gradient map differs from evaluator')
        evidence['frames'].append(frame_record)
    for position, display, label in [([.526, .069, .205, .012], pixel_display, 'Change in mean RGB absolute error'),
                                      ([.770, .069, .205, .012], gradient_display, 'Change in valid-edge RGB gradient error')]:
        color_axes = diagnostic.add_axes(position)
        colorbar = diagnostic.colorbar(display, cax=color_axes, orientation='horizontal', ticks=[-.02, -.01, 0, .01, .02], extend='both')
        colorbar.ax.tick_params(labelsize=9)
        colorbar.set_label(label, fontsize=9)
    diagnostic.text(.02, .067, 'Gray: no valid ROI edge.\nError colors share a fixed scale.\nCyan is an annotation, not a render.', fontsize=10, va='top')
    diagnostic.text(.5, .012, 'Color maps are local diagnostics, not the aggregate PSNR/LPIPS ranking. Both edge endpoints must be in the fixed ROI.',
                    ha='center', fontsize=10)
    args.out.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out / 'rgb_fixed_validation.png', dpi=100)
    diagnostic.savefig(args.out / 'error_change_fixed_validation.png', dpi=100)
    plt.close(figure); plt.close(diagnostic)
    evidence['cuda_initialized'] = torch.cuda.is_initialized()
    assert not evidence['cuda_initialized'], 'This visualization must stay CPU-only'
    (args.out / 'visual_audit.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(args.out.resolve()), 'frames': list(INDICES),
                      'cuda_initialized': evidence['cuda_initialized'],
                      'gradient_map_matches_evaluator': True}))


if __name__ == '__main__':
    main()
