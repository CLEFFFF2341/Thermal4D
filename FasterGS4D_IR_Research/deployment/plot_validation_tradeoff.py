"""Plot every run in a 92-frame compare_results JSON, without reading images.

Only the primary-axis temporal-block intervals already in the JSON are plotted.
No training, GPU use, new metric computation, or confidence-interval fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '2'
ROOT = Path(__file__).resolve().parents[1]
_DLL_HANDLES = []
if os.name == 'nt':
    dll = Path(sys.prefix) / 'Library/bin'
    if dll.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
        os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


def finite(value, label):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'Non-finite {label}')
    return result


def name_label(name):
    arm = re.sub(r'_s\d+$', '', name.removeprefix('val_'))
    return {'ir': 'IR baseline', 'uniform': 'Uniform', 'thermal': 'Thermal (R1)',
            'thermal_gradonly': 'Grad-only (R2)', 'thermal_weak': 'Weak (R2)',
            'thermal_anneal': 'Anneal (R3)', 'uniform_anneal': 'Uniform anneal',
            'irbatch': 'Paired IR mean4', 'irrepeat': 'Repeat first IR',
            'irwrongtime': 'Wrong-time IR'}.get(
                arm, arm.replace('_', ' ').capitalize())


def overlap_area(a, b):
    intersection = Bbox.intersection(a, b)
    return 0. if intersection is None else intersection.width * intersection.height


def place_labels(fig, ax, points, fixed_labels):
    """Greedy deterministic placement avoiding text, markers, and CI bars."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = [text.get_window_extent(renderer).expanded(1.05, 1.12) for text in fixed_labels]
    obstacles = []
    for point in points:
        x, y = ax.transData.transform((point['x'], point['y']))
        lo, hi = [ax.transData.transform((v, point['y']))[0] for v in point['ci']]
        obstacles.extend([Bbox.from_extents(x-8, y-8, x+8, y+8),
                          Bbox.from_extents(lo-3, y-5, hi+3, y+5)])
    placements, labels = {}, []
    for point in points:
        label = point['label']
        preferred = {'IR baseline': (-16, 15), 'Uniform': (16, 15),
                     'Thermal (R1)': (12, 18), 'Weak (R2)': (14, -18),
                     'Grad-only (R2)': (-14, -18)}.get(label, (12, 16))
        offsets = [preferred, (12, 12), (12, -18), (-12, 12), (-12, -18),
                   (30, 26), (-30, 26), (30, -32), (-30, -32),
                   (0, 40), (0, -48), (55, 10), (-55, 10), (65, 40), (-65, -40)]
        annotation = ax.annotate(label, (point['x'], point['y']), xytext=preferred,
                                 textcoords='offset points', fontsize=10,
                                 bbox={'boxstyle': 'round,pad=0.22', 'fc': 'white', 'ec': 'none', 'alpha': .95},
                                 arrowprops={'arrowstyle': '-', 'color': '#667085', 'lw': .7}, zorder=5)
        best = None
        for dx, dy in offsets:
            annotation.set_position((dx, dy))
            annotation.set_ha('left' if dx > 0 else 'right' if dx < 0 else 'center')
            annotation.set_va('bottom' if dy >= 0 else 'top')
            fig.canvas.draw()
            box = annotation.get_bbox_patch().get_window_extent(renderer)
            outside = box.width * box.height - overlap_area(box, ax.bbox)
            collisions = sum(overlap_area(box, other) for other in occupied + obstacles)
            score = 10 * max(0., outside) + collisions
            if best is None or score < best[0]:
                best = (score, dx, dy)
            if score < 1e-6:
                break
        score, dx, dy = best
        annotation.set_position((dx, dy))
        annotation.set_ha('left' if dx > 0 else 'right' if dx < 0 else 'center')
        annotation.set_va('bottom' if dy >= 0 else 'top')
        fig.canvas.draw()
        box = annotation.get_bbox_patch().get_window_extent(renderer)
        if score >= 1e-6:
            raise RuntimeError(f'No clear label placement for {label}; inspect layout before publishing.')
        occupied.append(box.expanded(1.05, 1.1))
        labels.append(annotation)
        placements[point['name']] = {'label': label, 'offset_points': [dx, dy]}
    return placements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, default=ROOT / 'reports/round2_validation.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/round2_tradeoff.png')
    args = parser.parse_args()
    source = args.comparison.resolve()
    output = args.out.resolve()
    if output.suffix.lower() != '.png':
        raise ValueError('--out must be a PNG path')
    raw = source.read_bytes()
    comparison = json.loads(raw)
    if comparison['frames'] != 92 or comparison['primary_metric'] != 'dark_thermal_structure.gradient_MAE':
        raise ValueError('This figure is restricted to the frozen 92-frame validation primary metric.')
    if not comparison['input_validation']['passed']:
        raise ValueError('Comparison input validation did not pass')
    runs = comparison['runs']
    reference = comparison['reference']
    seeds = {re.fullmatch(r'val_.+_s(\d+)', name).group(1)
             if re.fullmatch(r'val_.+_s(\d+)', name) else None for name in runs}
    if None in seeds or len(seeds) != 1:
        raise ValueError('Expected validation runs from one explicitly identified training seed.')
    seed = next(iter(seeds))
    if reference != f'val_ir_s{seed}':
        raise ValueError('The fixed quality gates require the same-seed IR reference.')
    uniform = f'val_uniform_s{seed}'
    if uniform not in runs:
        raise ValueError('Original full-schedule uniform is required as the primary threshold.')
    bootstrap = comparison['bootstrap_protocol']
    if bootstrap['confidence'] != .95:
        raise ValueError('Expected the supplied 95% temporal-block intervals.')
    psnr_ref = finite(runs[reference]['full']['PSNR'], 'reference PSNR')
    vgg_ref = finite(runs[reference]['full']['LPIPS_VGG'], 'reference VGG')
    points = []
    for name, run in runs.items():
        primary = run['primary_comparison']
        ci = [finite(value, f'{name} CI') for value in primary['ci95_improvement_percent']]
        if len(ci) != 2 or ci[0] > ci[1]:
            raise ValueError(f'Invalid primary CI for {name}')
        points.append({'name': name, 'label': name_label(name),
                       'x': finite(primary['improvement_percent'], f'{name} improvement'), 'ci': ci,
                       'y': finite(run['full']['PSNR'], f'{name} PSNR') - psnr_ref,
                       'vgg_worse': finite(run['full']['LPIPS_VGG'], f'{name} VGG') > vgg_ref})
    threshold = finite(runs[uniform]['primary_comparison']['improvement_percent'], 'uniform threshold')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 15,
                         'axes.labelsize': 11, 'savefig.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(11, 7), dpi=160)
    fig.subplots_adjust(left=.105, right=.975, bottom=.225, top=.79)
    fig.suptitle('Validation trade-off: RGB structure and full-image fidelity', y=.975, fontsize=15)
    fig.text(.5, .927, f'92 training-held-out frames  |  single seed {seed}  |  every supplied run shown',
             ha='center', color='#475467', fontsize=10)
    colors = {'worse': '#BB3E42', 'not_worse': '#176A91', 'reference': '#444C56'}
    handles = [Line2D([], [], marker='^', ls='', color=colors['worse'], label='VGG worse than IR', markersize=7),
               Line2D([], [], marker='o', ls='', color=colors['not_worse'], label='VGG not worse than IR', markersize=7),
               Line2D([], [], marker='D', ls='', color=colors['reference'], label='IR reference', markersize=6)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .90), ncol=3,
               frameon=False, fontsize=9, handletextpad=.5, columnspacing=2)
    xs = [v for point in points for v in [point['x'], *point['ci']]] + [0, threshold]
    ys = [point['y'] for point in points] + [-.1, 0]
    xspan = max(max(xs) - min(xs), .25)
    yspan = max(max(ys) - min(ys), .1)
    ax.set_xlim(min(xs) - .19*xspan, max(xs) + .17*xspan)
    ax.set_ylim(min(ys) - .24*yspan, max(ys) + .34*yspan)
    ax.grid(True, color='#E8EBEF', lw=.7, zorder=0)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.axhline(0, color='#A5ABB4', lw=.8, ls=':', zorder=1)
    ax.axvline(0, color='#A5ABB4', lw=.8, ls=':', zorder=1)
    ax.axhline(-.1, color='#4B5563', lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.axvline(threshold, color='#667085', lw=1.2, ls=(0, (3, 3)), zorder=1)
    gate_label = ax.text(.015, -.1 + .012*yspan, 'PSNR gate: −0.10 dB', transform=ax.get_yaxis_transform(),
                         fontsize=9, color='#374151', va='bottom',
                         bbox={'fc': 'white', 'ec': 'none', 'pad': 1.5})
    uniform_label = ax.text(threshold, .985, f'Uniform primary threshold\n{threshold:+.3f}%',
                            transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8.5,
                            color='#475467', bbox={'fc': 'white', 'ec': 'none', 'pad': 1.5})
    for point in points:
        is_ref = point['name'] == reference
        color = colors['reference'] if is_ref else colors['worse' if point['vgg_worse'] else 'not_worse']
        marker = 'D' if is_ref else '^' if point['vgg_worse'] else 'o'
        ax.hlines(point['y'], *point['ci'], color=color, linewidth=1.5, zorder=2)
        ax.plot(point['ci'], [point['y']]*2, marker='|', ls='', color=color, markersize=7, zorder=2)
        ax.scatter(point['x'], point['y'], s=60 if is_ref else 72, marker=marker,
                   color=color, edgecolor='white', linewidth=.8, zorder=4)
    ax.set_xlabel('Dark thermal-structure gradient MAE reduction vs IR (%) — higher is better', labelpad=10)
    ax.set_ylabel('Full-image PSNR change vs IR (dB) — higher is better', labelpad=10)
    block = bootstrap['block_size_evaluated_frames']
    repetitions = bootstrap['repetitions']
    notes = [f'95% paired temporal-block CI relative to IR ({block} evaluated frames/block; {repetitions:,} resamples).',
             'CI covers temporal-block variation of these trained models; no PSNR, seed, or cross-scene uncertainty is shown.',
             'Uniform line is a point-estimate threshold, not a test against Uniform. Blue points may still fail other gates.']
    for y, note in zip((.123, .088, .053), notes):
        fig.text(.105, y, note, ha='left', fontsize=8.5, color='#475467')
    placements = place_labels(fig, ax, points, [gate_label, uniform_label])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    metadata = {'comparison': source.as_posix(), 'comparison_sha256': hashlib.sha256(raw).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'figure': output.as_posix(), 'figure_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                'reference': reference, 'uniform_threshold_run': uniform, 'frames': 92, 'training_seed': int(seed),
                'all_runs_plotted': list(runs), 'ci_source': 'Unmodified primary_comparison.ci95_improvement_percent',
                'ci_scope': 'Temporal-block sampling conditional on trained models; not across training seeds.',
                'psnr_gate_db': -.1, 'vgg_color_rule': 'Red triangles iff LPIPS_VGG > same-seed IR LPIPS_VGG',
                'label_placement_no_text_or_data_overlap': True, 'label_placements': placements,
                'image_or_model_reads': 0, 'gpu_used': False}
    sidecar = output.with_suffix('.json')
    sidecar.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'figure': output.as_posix(), 'metadata': sidecar.as_posix(),
                      'runs': len(points), 'training_seed': int(seed)}, indent=2))


if __name__ == '__main__':
    main()
