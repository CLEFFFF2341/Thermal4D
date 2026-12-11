"""CPU-only, training-only inspection of fixed StructureGuidance coefficients.

No model, predictions, held-out images, or test outputs are loaded. Coefficient
mass describes allocation of the L1 weights, not realized loss contributions.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
_DLL_HANDLES = []
if os.name == 'nt':
    dll = Path(sys.prefix) / 'Library/bin'
    if dll.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
        os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')

import numpy as np
from PIL import Image
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_rgb(path):
    with Image.open(path) as image:
        arr = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alignment', type=Path, default=ROOT / 'data/validation/alignment.json')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/val_thermal_s0.yaml')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/guidance_design.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = importlib.util.spec_from_file_location('_training_structure_guidance', ROOT / 'src/Methods/FasterGS4D/StructureGuidance.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))['TRAINING']
    strength = float(cfg['GUIDANCE_STRENGTH'])
    if cfg['GUIDANCE_MODE'] != 'thermal':
        raise ValueError('This visualization is for correctly paired thermal guidance.')
    frames = json.loads(args.alignment.read_text(encoding='utf-8'))['train']
    selected = [0, 161, 322, 483]
    if len(frames) != 644:
        raise ValueError(f'Expected the fixed 644 training frames, found {len(frames)}')
    rows = []
    examples = {}
    aggregate = {}
    total_pixels = 0
    total_weight = 0.
    global_min, global_max = float('inf'), float('-inf')
    with torch.inference_mode():
        for index, frame in enumerate(frames):
            rgb_path, thermal_path = Path(frame['rgb']), Path(frame['thermal'])
            if not rgb_path.is_absolute():
                rgb_path = args.alignment.parent / 'rgb' / rgb_path
            if not thermal_path.is_absolute():
                thermal_path = args.alignment.parent / 'thermal' / thermal_path
            rgb, thermal = read_rgb(rgb_path), read_rgb(thermal_path)
            luminance = (rgb * torch.tensor([.2126, .7152, .0722])[:, None, None]).sum(0, keepdim=True)
            darkness = (1. - luminance / .2).clamp(0, 1)
            support = module.support(thermal)
            # Reproduce float16 stored map and full-ramp training conversion.
            guidance = (darkness * support).to(torch.float16).to(rgb)
            weight = 1. + strength * guidance
            weight = weight / weight.mean()
            weight_np = weight[0].numpy()
            masks = {'dark': (luminance < .2)[0].numpy(),
                     'thermal_support': (support > 0)[0].numpy(),
                     'dark_thermal_support': (guidance > 0)[0].numpy(),
                     'outside_dark_thermal_support': (guidance == 0)[0].numpy()}
            pixels = weight_np.size
            frame_weight = float(weight_np.sum(dtype=np.float64))
            total_pixels += pixels
            total_weight += frame_weight
            global_min = min(global_min, float(weight_np.min()))
            global_max = max(global_max, float(weight_np.max()))
            region_stats = {}
            for name, mask in masks.items():
                count = int(mask.sum())
                mass = float(weight_np[mask].sum(dtype=np.float64))
                region_stats[name] = {'pixels': count, 'pixel_fraction': count / pixels,
                                      'l1_coefficient_fraction': mass / frame_weight,
                                      'mean_normalized_weight': mass / count if count else None}
                values = aggregate.setdefault(name, {'pixels': 0, 'coefficient_sum': 0.})
                values['pixels'] += count
                values['coefficient_sum'] += mass
            rows.append({'train_index': index, 'rgb': str(rgb_path), 'thermal': str(thermal_path),
                         'mean_weight': frame_weight / pixels, 'min_weight': float(weight_np.min()),
                         'max_weight': float(weight_np.max()), 'regions': region_stats})
            if index in selected:
                examples[index] = {'RGB': rgb.permute(1, 2, 0).numpy(),
                                   'Thermal pseudo-color': thermal.permute(1, 2, 0).numpy(),
                                   'Thermal support': support[0].numpy(),
                                   'Darkness': darkness[0].numpy(), 'Normalized weight': weight_np}
    for values in aggregate.values():
        values['pixel_fraction'] = values['pixels'] / total_pixels
        values['l1_coefficient_fraction'] = values['coefficient_sum'] / total_weight
        values['mean_normalized_weight'] = values['coefficient_sum'] / values['pixels']
    report = {'scope': 'training-only; all 644 train frames; no validation/test images or predictions read',
              'device': 'cpu', 'alignment': str(args.alignment.resolve()), 'config': str(args.config.resolve()),
              'selected_training_indices': selected, 'thermal_note': 'Palette RGB is not physical temperature.',
              'formula': 'At full warmup ramp: g=float32(float16(clamp(1-Y/0.2,0,1)*support(thermal))); w=(1+strength*g)/mean(1+strength*g)',
              'strength': strength, 'warmup_start': cfg['GUIDANCE_WARMUP_START'], 'warmup_end': cfg['GUIDANCE_WARMUP_END'],
              'interpretation': 'L1 coefficient allocation only, not measured loss or evidence of improved reconstruction. RGB/thermal residuals are not inspected.',
              'summary': {'training_frames': len(frames), 'pixels': total_pixels, 'mean_weight': total_weight / total_pixels,
                          'max_abs_frame_mean_minus_one': max(abs(r['mean_weight'] - 1.) for r in rows),
                          'min_weight': global_min, 'max_weight': global_max, 'regions': aggregate},
              'per_frame': rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(4, 5, figsize=(16, 10.8), constrained_layout=True)
    columns = ['RGB', 'Thermal pseudo-color', 'Thermal support', 'Darkness', 'Normalized weight']
    for row, index in enumerate(selected):
        for col, name in enumerate(columns):
            ax = axes[row, col]
            array = examples[index][name]
            if col < 2:
                ax.imshow(array)
            elif col < 4:
                ax.imshow(array, cmap='gray', vmin=0, vmax=1)
            else:
                heat = ax.imshow(array, cmap='viridis', vmin=0, vmax=3)
            ax.set_title(f'train[{index}] {name}', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(heat, ax=axes[:, -1], shrink=.7, label='Normalized L1 coefficient (full ramp)')
    fig.suptitle('Training-only examples | Thermal pseudo-color is not temperature\n'
                 f'Correctly paired thermal support; strength={strength:g}; no model predictions used', fontsize=13)
    image_path = args.out.with_suffix('.png')
    fig.savefig(image_path, dpi=120)
    plt.close(fig)
    print(json.dumps(report['summary'], indent=2))
    print(f'Saved {args.out} and {image_path}')


if __name__ == '__main__':
    main()
