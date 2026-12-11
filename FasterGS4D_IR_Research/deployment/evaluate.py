"""DTG-compatible RGB metrics and preregistered thermal-structure regions.

The evaluator takes matching PNG basenames in all three input directories.
Only ground truth determines regions. Thermal data are palette RGB, so their
three-channel image gradient is used without interpreting values as temperature.
No region-specific LPIPS is computed. CPU is the default to avoid GPU contention.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DTG = ROOT.parent / 'DTG'
_DLL_HANDLES = []
if os.name == 'nt':
    dll_dir = Path(sys.prefix) / 'Library/bin'
    if dll_dir.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll_dir)))
        os.environ['PATH'] = str(dll_dir) + os.pathsep + os.environ.get('PATH', '')

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, sobel
import torch


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode not in ('RGB', 'RGBA'):
            raise ValueError(f'Expected RGB or RGBA image, got {image.mode}: {path}')
        return np.asarray(image, dtype=np.float32)[..., :3] / 255.


def region_masks(rgb: np.ndarray, thermal: np.ndarray) -> dict[str, np.ndarray]:
    """Fixed before new method training; never adapt to model residuals."""
    luma = np.einsum('hwc,c->hw', rgb, np.array([.2126, .7152, .0722], np.float32))
    gx = np.stack([sobel(thermal[..., c], axis=1, mode='reflect') / 8 for c in range(3)], -1)
    gy = np.stack([sobel(thermal[..., c], axis=0, mode='reflect') / 8 for c in range(3)], -1)
    magnitude = np.sqrt(np.mean(gx * gx + gy * gy, axis=-1))
    count = math.ceil(.2 * magnitude.size)
    selected = np.argsort(magnitude.ravel(), kind='stable')[-count:]
    seeds = np.zeros(magnitude.shape, dtype=bool)
    # Zero-gradient pixels do not represent a thermal boundary.
    seeds.ravel()[selected] = magnitude.ravel()[selected] > 0
    thermal_structure = binary_dilation(seeds, structure=np.ones((5, 5), bool), border_value=0)
    dark = luma < .2
    return {'dark': dark, 'thermal_structure': thermal_structure,
            'dark_thermal_structure': dark & thermal_structure}


def tensor(array: np.ndarray, device: torch.device):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0).to(device)


def region_error(pred: np.ndarray, target: np.ndarray, mask: np.ndarray):
    count = int(mask.sum())
    gradient = gradient_error(pred, target, mask)
    if count == 0:
        return {'pixels': 0, 'squared_error_sum': 0., 'absolute_error_sum': 0.,
                'PSNR': None, 'MAE': None, **gradient}
    residual = pred[mask].astype(np.float64) - target[mask].astype(np.float64)
    sse = float(np.sum(residual ** 2))
    sae = float(np.sum(np.abs(residual)))
    mse = sse / (3 * count)
    return {'pixels': count, 'squared_error_sum': sse, 'absolute_error_sum': sae,
            'PSNR': -10 * math.log10(mse) if mse else float('inf'), 'MAE': sae / (3 * count), **gradient}


def gradient_error(pred: np.ndarray, target: np.ndarray, mask: np.ndarray):
    """Forward RGB differences; both endpoints must belong to the region.

    Horizontal and vertical absolute errors are pooled across three channels.
    Each valid spatial edge therefore contributes exactly three scalar samples.
    """
    residual = pred.astype(np.float64) - target.astype(np.float64)
    horizontal = mask[:, 1:] & mask[:, :-1]
    vertical = mask[1:, :] & mask[:-1, :]
    dx = residual[:, 1:, :] - residual[:, :-1, :]
    dy = residual[1:, :, :] - residual[:-1, :, :]
    count = 3 * (int(horizontal.sum()) + int(vertical.sum()))
    error = float(np.abs(dx[horizontal]).sum() + np.abs(dy[vertical]).sum())
    return {'gradient_samples': count, 'gradient_abs_error_sum': error,
            'gradient_MAE': error / count if count else None}


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'Infinity' if value > 0 else '-Infinity' if value < 0 else None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--renders', type=Path, required=True)
    parser.add_argument('--gt', type=Path, required=True)
    parser.add_argument('--thermal', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Summary JSON; sibling *_per_view.json is also written.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--skip-lpips', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    names = sorted(p.name for p in args.renders.glob('*.png'))
    if not names:
        raise FileNotFoundError(f'No PNG images under {args.renders}')
    for label, path in [('gt', args.gt), ('thermal', args.thermal)]:
        found = {p.name for p in path.glob('*.png')}
        if found != set(names):
            raise ValueError(f'{label} filenames do not match renders: missing={sorted(set(names)-found)[:5]}, extra={sorted(found-set(names))[:5]}')
    losses = load_module('_dtg_official_loss_utils', DTG / 'utils/loss_utils.py')
    images = load_module('_dtg_official_image_utils', DTG / 'utils/image_utils.py')
    nets = {}
    if not args.skip_lpips:
        sys.path.insert(0, str(DTG / '.runtime/packages'))
        os.environ.setdefault('TORCH_HOME', str(DTG / '.runtime/torch'))
        import lpips
        nets = {name: lpips.LPIPS(net=net).to(device).eval() for name, net in [('LPIPS_VGG', 'vgg'), ('LPIPS_ALEX', 'alex')]}
    start = time.monotonic()
    per_view = {}
    full = {name: [] for name in ['PSNR', 'SSIM', *nets]}
    gt_digest = hashlib.sha256()
    thermal_digest = hashlib.sha256()
    total_pixels = 0
    total_gradient_samples = 0
    for index, name in enumerate(names):
        pred, gt, thermal = (read_rgb(path / name) for path in (args.renders, args.gt, args.thermal))
        if pred.shape != gt.shape or thermal.shape != gt.shape:
            raise ValueError(f'Image sizes differ for {name}')
        total_pixels += gt.shape[0] * gt.shape[1]
        height, width = gt.shape[:2]
        total_gradient_samples += 3 * (height * (width - 1) + (height - 1) * width)
        gt_digest.update(name.encode()); gt_digest.update(gt.tobytes())
        thermal_digest.update(name.encode()); thermal_digest.update(thermal.tobytes())
        p, g = tensor(pred, device), tensor(gt, device)
        with torch.inference_mode():
            scores = {'PSNR': images.psnr(p, g).item(), 'SSIM': losses.ssim(p, g)[0].item()}
            scores.update({key: net(p, g).mean().item() for key, net in nets.items()})
        for key, value in scores.items():
            full[key].append(value)
        regions = {key: region_error(pred, gt, mask) for key, mask in region_masks(gt, thermal).items()}
        full_gradient = gradient_error(pred, gt, np.ones(gt.shape[:2], bool))
        per_view[name] = {'shape': list(gt.shape), 'full': scores, 'full_gradient': full_gradient, 'regions': regions}
        if index % 100 == 0 or index + 1 == len(names):
            print(f'Evaluated {index + 1}/{len(names)}', flush=True)
    # DTG averages the individual frame scores in float32.
    summary = {'frames': len(names), 'device': str(device), 'seconds': time.monotonic() - start,
               'inputs': {key: str(getattr(args, key).resolve()) for key in ['renders', 'gt', 'thermal']},
               'gt_sha256': gt_digest.hexdigest(), 'thermal_sha256': thermal_digest.hexdigest(),
               'protocol': {'full': 'Unmodified DTG PSNR and SSIM functions; float32 mean of frame scores; LPIPS [0,1] normalize=False',
                            'dark': 'sRGB Rec.709 luma < 0.2',
                            'thermal_structure': 'Per-channel Sobel/8 reflect, RMS over channels of dx^2+dy^2; top ceil(20% H W), stable raster tie break, positive-gradient only; binary dilation 5x5 zero border',
                            'dark_thermal_structure': 'Intersection of dark and thermal_structure',
                            'regions': 'RGB residuals only, no regional LPIPS; pooled PSNR and mean-frame PSNR are distinct',
                            'gradient_MAE': 'Forward x/y differences of RGB render minus RGB GT; both edge endpoints must lie in mask; absolute error pooled over x/y and three channels, divided by 3 times valid spatial edge count',
                            'lpips_skipped': args.skip_lpips},
               'full': {key: float(torch.tensor(values, dtype=torch.float32).mean()) for key, values in full.items()},
               'regions': {}}
    summary['full']['gradient_MAE'] = sum(r['full_gradient']['gradient_abs_error_sum'] for r in per_view.values()) / total_gradient_samples
    summary['full_gradient_samples'] = total_gradient_samples
    for key in next(iter(per_view.values()))['regions']:
        records = [r['regions'][key] for r in per_view.values()]
        count = sum(r['pixels'] for r in records)
        sse = sum(r['squared_error_sum'] for r in records)
        sae = sum(r['absolute_error_sum'] for r in records)
        valid_psnrs = [r['PSNR'] for r in records if r['pixels']]
        gradient_count = sum(r['gradient_samples'] for r in records)
        gradient_sum = sum(r['gradient_abs_error_sum'] for r in records)
        summary['regions'][key] = {'pixels': count, 'coverage': count / total_pixels,
                                   'nonempty_frames': len(valid_psnrs),
                                   'PSNR_pooled': -10 * math.log10(sse / (3 * count)) if sse and count else float('inf') if count else None,
                                   'PSNR_mean_frame': float(np.mean(valid_psnrs)) if valid_psnrs else None,
                                   'MAE': sae / (3 * count) if count else None,
                                   'gradient_MAE': gradient_sum / gradient_count if gradient_count else None,
                                   'gradient_samples': gradient_count,
                                   'gradient_coverage': gradient_count / total_gradient_samples}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False), encoding='utf-8')
    per_view_path = args.out.with_name(args.out.stem + '_per_view.json')
    per_view_path.write_text(json.dumps(json_safe(per_view), indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(json_safe(summary), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
