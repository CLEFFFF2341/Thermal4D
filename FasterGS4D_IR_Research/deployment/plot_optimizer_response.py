"""Plot every fixed-batch 04C scalar response, using only verified CPU JSON inputs.

Whiskers are min/max across eight fixed minibatches, never confidence intervals.
No Torch import, model load, training source change or algorithm selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
          'left_isoclinic_rotations', 'right_isoclinic_rotations', 'opacities', 'all_shared')
GROUP_LABELS = ('Spatial mean', 'Temporal mean', 'Spatial scale', 'Temporal scale',
                '4D rotation (left)', '4D rotation (right)', 'Opacity', 'All shared')
ITERATIONS = (15000, 30000)
ALPHAS = ('0.5', '1.0')
METRICS = ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load_verified_summary(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    assert data['all_required_complete_inputs_validated'] is True
    assert data['all_inputs_unchanged_after_analysis'] is True
    assert data['algorithm_auto_selection'] is False and data['original_strict_failure_unchanged'] is True
    assert data['confidence_intervals_or_independent_trained_model_claim'] is False
    assert data['analysis_script_sha256'] == sha256(ROOT / 'deployment/summarize_optimizer_response_repeated.py')
    assert set(data['snapshots']) == {str(i) for i in ITERATIONS}
    protected = {str(path.resolve()): sha256(path)}
    for snapshot_files in data['input_file_sha256'].values():
        for name, expected in snapshot_files.items():
            assert sha256(name) == expected, f'Summary provenance input changed: {name}'
            protected[name] = expected
    values = {}
    for iteration in ITERATIONS:
        snap = data['snapshots'][str(iteration)]
        assert snap['snapshot_iteration'] == iteration and list(snap['groups']) == list(GROUPS)
        values[str(iteration)] = {}
        for group in GROUPS:
            assert list(snap['groups'][group]) == list(ALPHAS)
            values[str(iteration)][group] = {}
            for alpha in ALPHAS:
                entry = snap['groups'][group][alpha]
                rows = entry['all_fixed_minibatches']
                assert len(rows) == 8 and [row['batch'] for row in rows] == list(range(8))
                assert len({index for row in rows for index in row['rgb_indices']}) == 32
                values[str(iteration)][group][alpha] = {}
                for metric in METRICS:
                    actual = [row['comparison']['aggregate'][metric]['signed_mean_difference'] for row in rows]
                    assert all(math.isfinite(value) for value in actual)
                    expected = entry['aggregate'][metric]['signed_mean_difference_across_fixed_minibatches']
                    assert expected['count'] == 8 and expected['mean'] == math.fsum(actual) / 8
                    assert expected['median'] == statistics.median(actual)
                    assert expected['min'] == min(actual) and expected['max'] == max(actual)
                    values[str(iteration)][group][alpha][metric] = actual
    return data, values, protected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory = ROOT / 'reports/optimizer_response_repeated_summary'
    parser.add_argument('--summary', type=Path, default=directory / 'summary.json')
    parser.add_argument('--out', type=Path, default=directory)
    args = parser.parse_args()
    summary_path, out = args.summary.resolve(), args.out.resolve()
    assert summary_path.is_relative_to(ROOT / 'reports') and out.is_relative_to(ROOT / 'reports')
    summary, values, protected = load_verified_summary(summary_path)
    out.mkdir(parents=True, exist_ok=True)
    paths = {suffix: out / f'response_plot.{suffix}' for suffix in ('png', 'pdf', 'json')}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError('Refusing to overwrite an existing response plot or its provenance')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5,
                         'axes.titlesize': 13, 'axes.labelsize': 11, 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white', 'axes.spines.top': False,
                         'axes.spines.right': False})
    colors, markers = {15000: '#0072B2', 30000: '#D55E00'}, {15000: 'o', 30000: 's'}
    shifts = {15000: -.16, 30000: .16}
    scales = {METRICS[0]: 1e6, METRICS[1]: 1e7}
    axis_labels = {METRICS[0]: 'Δ native RGB loss  (×10⁻⁶)', METRICS[1]: 'Δ fixed-ROI RGB gradient MAE  (×10⁻⁷)'}
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), sharey=True)
    fig.subplots_adjust(left=.155, right=.985, bottom=.13, top=.825, hspace=.26, wspace=.16)
    bounds = {}
    for row_number, metric in enumerate(METRICS):
        all_values = [value * scales[metric] for iteration in ITERATIONS for group in GROUPS
                      for alpha in ALPHAS for value in values[str(iteration)][group][alpha][metric]]
        lo, hi = min(0., min(all_values)), max(0., max(all_values))
        pad = .07 * (hi - lo) if hi > lo else 1.
        bounds[metric] = {'display_scale': scales[metric], 'display_limits': [lo - pad, hi + pad],
                          'unscaled_data_min': min(all_values) / scales[metric],
                          'unscaled_data_max': max(all_values) / scales[metric]}
        for column_number, alpha in enumerate(ALPHAS):
            ax = axes[row_number, column_number]
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#e1e5e9', linewidth=.7)
            ax.axvline(0., color='#5b6570', linewidth=1.05, linestyle='--', zorder=1)
            for group_index, group in enumerate(GROUPS):
                if group_index % 2 == 0:
                    ax.axhspan(group_index - .47, group_index + .47, facecolor='#f4f6f8', edgecolor='none', zorder=0)
                for iteration in ITERATIONS:
                    actual = values[str(iteration)][group][alpha][metric]
                    scaled = [value * scales[metric] for value in actual]
                    y = group_index + shifts[iteration]
                    low, high, mean = min(scaled), max(scaled), math.fsum(actual) / 8 * scales[metric]
                    ax.hlines(y, low, high, color=colors[iteration], linewidth=1.1, alpha=.9, zorder=2)
                    ax.vlines([low, high], y - .045, y + .045, color=colors[iteration], linewidth=1.0, zorder=2)
                    jitter = [(batch - 3.5) * .014 for batch in range(8)]
                    ax.scatter(scaled, [y + offset for offset in jitter], s=13, color=colors[iteration],
                               marker=markers[iteration], alpha=.45, edgecolors='none', zorder=3)
                    ax.plot(mean, y, marker=markers[iteration], color=colors[iteration], markersize=5.7,
                            markeredgecolor='white', markeredgewidth=.65, zorder=4)
            ax.set_xlim(lo - pad, hi + pad)
            assert all(ax.get_xlim()[0] < value < ax.get_xlim()[1] for value in all_values)
            ax.set_ylim(len(GROUPS) - .53, -.53)
            ax.set_yticks(range(len(GROUPS)), GROUP_LABELS)
            ax.tick_params(axis='y', length=0, pad=8)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.set_xlabel(axis_labels[metric], labelpad=8)
            if row_number == 0:
                ax.set_title(f'α = {alpha}', pad=13, fontweight='bold')
            ax.text(.012, .985, chr(ord('A') + row_number * 2 + column_number), transform=ax.transAxes,
                    ha='left', va='top', fontweight='bold', color='#48515a', fontsize=10)
    fig.suptitle('Saved-LR native Adam response to paired IR supervision', y=.977, fontsize=17, fontweight='bold')
    fig.text(.5, .94, 'val_ir_s1  ·  training-only observers  ·  Δ = intervention − θRGB reference  ·  negative is better',
             ha='center', fontsize=11.3, color='#37414b')
    handles = [Line2D([0], [0], color=colors[i], marker=markers[i], markersize=6, linewidth=1.2,
                      label=f'{i:,}-step snapshot') for i in ITERATIONS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .919), ncol=2, frameon=False, fontsize=11)
    fig.text(.5, .072, 'Large marker: mean   |   Whisker: min–max across the same 8 fixed gradient minibatches   |   Small markers: all 8 actual values',
             ha='center', fontsize=10.2)
    fig.text(.5, .044, 'These are descriptive ranges, not confidence intervals. Batches and observer frames are not independent trained models.',
             ha='center', fontsize=10.2, color='#4d5964')
    fig.text(.5, .019, 'All groups and both α values are shown; identical horizontal limits within each metric; no outlier clipping or algorithm selection.',
             ha='center', fontsize=9.8, color='#4d5964')
    fig.savefig(paths['png'], dpi=240)
    fig.savefig(paths['pdf'], metadata={'Title': 'Complete fixed-minibatch conditional Adam response',
                'Subject': 'Descriptive min-max ranges; no confidence intervals or independent model claims',
                'Creator': 'deployment/plot_optimizer_response.py'})
    plt.close(fig)
    assert 'torch' not in sys.modules
    assert all(sha256(path) == value for path, value in protected.items()), 'A source changed while plotting'
    metadata = {'complete': True, 'plot_script_sha256': sha256(Path(__file__)),
        'summary_path': str(summary_path), 'summary_sha256': protected[str(summary_path)],
        'verified_probe_artifact_sha256': summary['input_file_sha256'],
        'source_analysis_script_sha256': summary['analysis_script_sha256'],
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_dirty': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).splitlines(),
        'matplotlib_version': matplotlib.__version__, 'backend': matplotlib.get_backend(),
        'torch_imported': False, 'gpu_used': False, 'fixed_minibatches': 8,
        'scalar_definition': 'Mean of four intervention repeats minus mean of twelve theta_RGB reference repeats, eight fixed observers aggregated as in protocol04C',
        'whisker_definition': 'min/max across the fixed eight gradient minibatches, not a confidence interval',
        'mean_definition': 'Arithmetic mean across those same eight fixed minibatches; no independent-trained-model inference',
        'negative_is_better': True, 'all_required_groups_alphas_snapshots_metrics_shown': True,
        'confidence_intervals': False, 'algorithm_selection': False, 'outlier_clipping': False,
        'axis_bounds': bounds, 'groups': dict(zip(GROUPS, GROUP_LABELS)), 'alphas': list(ALPHAS),
        'snapshots': list(ITERATIONS), 'metrics': list(METRICS),
        'all_plotted_unscaled_deltas_in_fixed_batch_order': values,
        'output_sha256': {str(paths[key]): sha256(paths[key]) for key in ('png', 'pdf')}}
    paths['json'].write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'complete': True, 'outputs': {key: str(path) for key, path in paths.items()},
                      'gpu_used': False, 'torch_imported': False}, indent=2))


if __name__ == '__main__':
    main()
