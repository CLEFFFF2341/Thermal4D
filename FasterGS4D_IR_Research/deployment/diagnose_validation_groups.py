"""Descriptive camera/time diagnostics on all 92 held-out training views.

This does not define selection gates or read official test images. Outside-ROI
PSNR is approximate because full SSE is recovered from saved float32 PSNR.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from compare_results import make_comparison

ROOT = Path(__file__).resolve().parents[1]
REGION = 'dark_thermal_structure'


def aggregate(views, keys):
    records = [views[key] for key in keys]
    regions = [record['regions'][REGION] for record in records]
    samples = sum(region['gradient_samples'] for region in regions)
    roi_pixels = sum(region['pixels'] for region in regions)
    roi_sse = math.fsum(region['squared_error_sum'] for region in regions)
    total_pixels = sum(record['shape'][0] * record['shape'][1] for record in records)
    full_sse = math.fsum(3 * record['shape'][0] * record['shape'][1]
                         * 10 ** (-record['full']['PSNR'] / 10) for record in records)
    outside_sse = full_sse - roi_sse
    if samples <= 0 or outside_sse <= 0 or roi_sse <= 0:
        raise ValueError('Expected nonzero region and residuals in this dataset')
    return {
        'frames': len(records),
        'full_PSNR_mean': math.fsum(record['full']['PSNR'] for record in records) / len(records),
        'full_VGG_mean': math.fsum(record['full']['LPIPS_VGG'] for record in records) / len(records),
        'region_gradient_MAE': math.fsum(region['gradient_abs_error_sum'] for region in regions) / samples,
        'region_PSNR_pooled': -10 * math.log10(roi_sse / (3 * roi_pixels)),
        'outside_PSNR_pooled_approx': -10 * math.log10(outside_sse / (3 * (total_pixels - roi_pixels))),
        'region_coverage': roi_pixels / total_pixels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--reference', default='val_ir_s0')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    names = list(dict.fromkeys([args.reference, *args.runs]))
    runs = {}
    for name in names:
        if Path(name).name != name or not name.startswith('val_'):
            raise ValueError('This diagnostic accepts validation run names only')
        report = ROOT / 'reports' / name
        runs[name] = (json.loads((report / 'metrics.json').read_text()),
                      json.loads((report / 'metrics_per_view.json').read_text()))
    make_comparison(runs, args.reference, block_size=4)
    manifest_path = ROOT / 'data/validation/alignment.json'
    manifest = json.loads(manifest_path.read_text())
    frames = manifest['test']
    if len(frames) != 92 or len(manifest['train']) != 644:
        raise ValueError('Expected frozen 644/92 training-only split')
    expected = {f'{i:05d}.png' for i in range(92)}
    if any(set(views) != expected for _, views in runs.values()):
        raise ValueError('Expected all 92 validation images in acquisition order')
    groups = {'all': sorted(expected), 'left': [], 'right': [],
              **{f'time_quarter_{i + 1}': [] for i in range(4)}}
    for index, frame in enumerate(frames):
        key = f'{index:05d}.png'
        camera = 'left' if '_left_' in frame['rgb'] else 'right'
        groups[camera].append(key)
        groups[f'time_quarter_{min(3, int(frame["timestamp"] * 4)) + 1}'].append(key)
    result = {'purpose': 'Descriptive diagnostics only; no new selection gates',
              'official_test_used': False, 'reference': args.reference,
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'outside_psnr_note': 'Approximate: full SSE recovered from saved float32 full PSNR',
              'groups': {}}
    lines = ['# Validation camera and time diagnostics', '',
             'All groups are reported; these diagnostics do not replace the frozen aggregate selection gates.', '',
             '| Group | Run | Views | Primary reduction vs IR (%) | Full PSNR delta (dB) | VGG delta | ROI PSNR delta (dB) | Outside PSNR delta, approximate (dB) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for group, keys in groups.items():
        values = {name: aggregate(views, keys) for name, (_, views) in runs.items()}
        ref = values[args.reference]
        for name, value in values.items():
            value['primary_reduction_percent'] = 100 * (1 - value['region_gradient_MAE'] / ref['region_gradient_MAE'])
            lines.append(f'| {group} | {name} | {len(keys)} | {value["primary_reduction_percent"]:.4f} | '
                         f'{value["full_PSNR_mean"] - ref["full_PSNR_mean"]:+.6f} | '
                         f'{value["full_VGG_mean"] - ref["full_VGG_mean"]:+.8f} | '
                         f'{value["region_PSNR_pooled"] - ref["region_PSNR_pooled"]:+.6f} | '
                         f'{value["outside_PSNR_pooled_approx"] - ref["outside_PSNR_pooled_approx"]:+.6f} |')
        result['groups'][group] = {'frames': keys, 'runs': values}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print(f'Wrote {len(groups)} descriptive groups for {len(runs)} validation runs')


if __name__ == '__main__':
    main()
