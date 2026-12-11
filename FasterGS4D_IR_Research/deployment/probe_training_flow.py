"""CPU-only RGB/thermal DIS probe on the 644 optimization frames.

RGB warp MAE is a correspondence proxy, never optical-flow ground truth.
No held-out image or model is read, and no flow fields are persisted.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
_DLL_HANDLES = []
if os.name == 'nt':
    dll = Path(sys.prefix) / 'Library/bin'
    if dll.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
        os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')

import cv2
import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.ndimage import binary_dilation, sobel


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def load_region_function():
    """Use the frozen evaluator definition without importing its torch runtime."""
    source = (ROOT / 'deployment/evaluate.py').read_text(encoding='utf-8')
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == 'region_masks')
    namespace = dict(np=np, math=math, sobel=sobel, binary_dilation=binary_dilation)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<fixed-region-function>', 'exec'), namespace)
    return namespace['region_masks'], digest(ast.get_source_segment(source, node).encode())


def transport(flow, backward):
    """Forward coordinates and FB residual; four-neighbor interpolation is valid."""
    height, width = flow.shape[:2]
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    mx, my = xx + flow[..., 0], yy + flow[..., 1]
    boundary = np.isfinite(flow).all(2) & (mx >= 0) & (my >= 0) & (mx < width - 1) & (my < height - 1)
    warped_backward = cv2.remap(backward, mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    closure = flow + warped_backward
    fb = np.linalg.norm(closure, axis=2)
    # Also reject round trips that leave the source image. This is conservative
    # at the outermost pixels and identical for both modalities.
    bx, by = xx + closure[..., 0], yy + closure[..., 1]
    roundtrip = (bx >= 0) & (by >= 0) & (bx < width - 1) & (by < height - 1)
    accepted = boundary & roundtrip & np.isfinite(fb) & (fb < 1.0)
    return {'mx': mx, 'my': my, 'boundary': boundary, 'accepted': accepted,
            'fb': fb, 'magnitude': np.linalg.norm(flow, axis=2)}


def warp_error(source_rgb, target_rgb, mapping):
    warped = cv2.remap(target_rgb.astype(np.float32), mapping['mx'], mapping['my'],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.abs(source_rgb.astype(np.float32) - warped).mean(2, dtype=np.float64)


def self_test():
    # Analytic +2 x / +1 y transport verifies direction, boundary exclusion,
    # reverse sampling at p+f, and zero residual on a translated observation.
    height, width = 12, 16
    source = np.arange(height * width * 3, dtype=np.float32).reshape(height, width, 3)
    target = np.zeros_like(source)
    target[1:, 2:] = source[:-1, :-2]
    forward = np.zeros((height, width, 2), np.float32)
    forward[:] = (2, 1)
    reverse = -forward
    mapping = transport(forward, reverse)
    assert mapping['accepted'].sum() > 0
    assert np.all(mapping['fb'][mapping['boundary']] == 0)
    assert np.all(warp_error(source, target, mapping)[mapping['accepted']] == 0)
    assert not mapping['boundary'][-1].any() and not mapping['boundary'][:, -2:].any()
    # Spatially varying backward field: b(p+f), rather than b(p), matters.
    reverse2 = reverse.copy()
    reverse2[3, 5] = (8, 8)
    changed = transport(forward, reverse2)
    assert not changed['accepted'][2, 3]
    assert changed['accepted'][3, 5]
    return {'analytic_translation_direction': True, 'boundary_excluded': True,
            'backward_sampled_at_forward_landing': True, 'exact_zero_translation_residual': True}


def camera_and_id(frame):
    name = Path(frame['rgb']).stem
    camera = 'left' if '_left_' in name else 'right' if '_right_' in name else None
    if camera is None:
        raise ValueError(f'Unknown camera: {name}')
    frame_id = int(name.rsplit('_', 1)[1])
    if abs(float(frame['timestamp']) * 736 - frame_id) > 1e-6:
        raise ValueError(f'Unexpected timestamp: {name}')
    thermal_name = Path(frame['thermal']).stem
    assert f'_{camera}_' in thermal_name and int(thermal_name.rsplit('_', 1)[1]) == frame_id
    return camera, frame_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='Fixed evenly spaced 32 of the 550 legal pairs.')
    parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    checks = self_test()
    if args.self_test_only:
        print(json.dumps(checks))
        return

    manifest_path = ROOT / 'data/validation/alignment.json'
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    frames = manifest['train']  # Never use test image paths for the probe.
    assert len(frames) == 644 and (manifest['width'], manifest['height']) == (320, 240)
    split = json.loads((ROOT / 'reports/split.json').read_text())
    indexed = {camera_and_id(frame): frame for frame in frames}
    assert len(indexed) == len(frames)
    assert {key[1] for key in indexed} == set(split['train_ids'])
    pairs = [(key, (key[0], key[1] + 2)) for key in sorted(indexed)
             if (key[0], key[1] + 2) in indexed]
    assert len(pairs) == 550
    chosen = np.linspace(0, len(pairs) - 1, 32, dtype=int).tolist() if args.pilot else list(range(len(pairs)))
    output = ROOT / 'reports/training_flow_probe'
    if args.pilot:
        output = output / 'pilot32'
    output.mkdir(parents=True, exist_ok=True)
    regions, region_hash = load_region_function()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    getters = {name: getattr(dis, name)() for name in dir(dis)
               if name.startswith('get') and name != 'getDefaultName'}
    protocol = {
        'scope': '644 optimization frames only; both pair endpoints in optimization',
        'legal_pairs': 550, 'selected_pair_indices': chosen, 'pilot': args.pilot,
        'pair_rule': 'same camera, actual timestamp difference 2/736; no gap bridging',
        'input': 'original uint8 RGB PNG; cvtColor(COLOR_RGB2GRAY); no CLAHE, gamma or per-frame normalization',
        'flow': 'independent forward and backward OpenCV DIS medium; initial flow None; CPU only',
        'dis_parameters': getters,
        'normalization_note': 'DIS medium internal patch mean normalization remains its preset True; input frames are not independently normalized',
        'boundary': 'forward landing 0<=x<W-1, 0<=y<H-1 for a complete bilinear neighborhood; finite flow',
        'acceptance': 'boundary AND reverse-interpolated roundtrip inside same conservative domain AND norm(f01(p)+f10(p+f01(p)))<1 pixel',
        'warp': 'compare source RGB(p) to target RGB(p+forward_flow(p)); IR flow uses the same pixel coordinates with no fitted registration',
        'units': 'mean absolute error over 3 RGB channels in [0,255]; RGB correspondence proxy, not EPE',
        'regions': ['full', 'dark', 'dark_thermal_structure'],
        'region_definition_sha256': region_hash,
        'evaluation_sets': ['common_boundary', 'common_fb', 'rgb_fb_on_common_boundary',
                            'ir_fb_on_common_boundary', 'ir_only_fb_on_common_boundary',
                            'rgb_only_fb_on_common_boundary'],
        'native_coverage': 'raw per-modality boundary and FB acceptance before intersecting other modality',
        'selection_uses_rgb_errors': False,
        'manifest_sha256': digest(manifest_raw),
        'script_sha256': digest(Path(__file__).read_bytes()),
        'versions': {'python': platform.python_version(), 'opencv': cv2.__version__,
                     'numpy': np.__version__, 'scipy': scipy.__version__, 'pillow': PIL.__version__},
        'cv2_threads': cv2.getNumThreads(), 'opencl_enabled': cv2.ocl.useOpenCL(),
        'opencv_build_sha256': digest(cv2.getBuildInformation().encode()),
        'self_test': checks,
    }
    # Frozen on disk before reading probe images or computing any flow error.
    save_json(output / 'protocol.json', protocol)
    allowed_paths = {str(Path(frame[k]).resolve()) for frame in frames for k in ('rgb', 'thermal')}
    image_hashes = {}

    @lru_cache(maxsize=16)
    def image(path_string):
        path = Path(path_string).resolve()
        assert str(path) in allowed_paths
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as opened:
            assert opened.mode in ('RGB', 'RGBA') and opened.size == (320, 240)
            pixels = np.array(opened.convert('RGB'), dtype=np.uint8)
        image_hashes[str(path)] = {'file_sha256': digest(raw), 'rgb_uint8_sha256': digest(pixels.tobytes())}
        return pixels

    totals = {}
    per_pair = []
    started = time.monotonic()
    for step, pair_index in enumerate(chosen):
        source_key, target_key = pairs[pair_index]
        source_frame, target_frame = indexed[source_key], indexed[target_key]
        rgb0, rgb1, ir0, ir1 = [image(frame[k]) for frame, k in
                              ((source_frame, 'rgb'), (target_frame, 'rgb'),
                               (source_frame, 'thermal'), (target_frame, 'thermal'))]
        maps, own_matching = {}, {}
        for label, first, second in [('rgb', rgb0, rgb1), ('ir', ir0, ir1)]:
            gray0, gray1 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (first, second))
            forward = dis.calc(gray0, gray1, None)
            backward = dis.calc(gray1, gray0, None)
            maps[label] = transport(forward, backward)
            warped_gray = cv2.remap(gray1.astype(np.float32), maps[label]['mx'], maps[label]['my'],
                                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            own_matching[label] = np.abs(gray0.astype(np.float32) - warped_gray)
        errors = {'zero': np.abs(rgb0.astype(np.float32) - rgb1.astype(np.float32)).mean(2, dtype=np.float64)}
        errors.update({key: warp_error(rgb0, rgb1, mapping) for key, mapping in maps.items()})
        masks = regions(rgb0.astype(np.float32) / 255., ir0.astype(np.float32) / 255.)
        masks = {'full': np.ones(rgb0.shape[:2], bool), 'dark': masks['dark'],
                 'dark_thermal_structure': masks['dark_thermal_structure']}
        boundary = maps['rgb']['boundary'] & maps['ir']['boundary']
        accepted_rgb, accepted_ir = maps['rgb']['accepted'], maps['ir']['accepted']
        sets = {'common_boundary': boundary, 'common_fb': accepted_rgb & accepted_ir,
                'rgb_fb_on_common_boundary': boundary & accepted_rgb,
                'ir_fb_on_common_boundary': boundary & accepted_ir,
                'ir_only_fb_on_common_boundary': boundary & accepted_ir & ~accepted_rgb,
                'rgb_only_fb_on_common_boundary': boundary & accepted_rgb & ~accepted_ir}
        pair = {'pair_index': pair_index, 'camera': source_key[0], 'source_id': source_key[1],
                'target_id': target_key[1], 'source_timestamp': source_frame['timestamp'],
                'target_timestamp': target_frame['timestamp'],
                'images': {f'{end}_{kind}': frame[kind] for end, frame in
                           [('source', source_frame), ('target', target_frame)] for kind in ('rgb', 'thermal')},
                'regions': {}}
        for region, mask in masks.items():
            region_count = int(mask.sum())
            row = {'pixels': region_count, 'native': {}, 'sets': {}}
            total = totals.setdefault(region, {'pixels': 0, 'native': {}, 'sets': {}})
            total['pixels'] += region_count
            for modality in ('rgb', 'ir'):
                mapping = maps[modality]
                native = {'boundary_pixels': int((mask & mapping['boundary']).sum()),
                          'fb_pixels': int((mask & mapping['accepted']).sum())}
                valid = mask & mapping['accepted']
                native.update({
                    'zero_abs_error_sum': float(errors['zero'][valid].sum()),
                    'flow_abs_error_sum': float(errors[modality][valid].sum()),
                    'fb_residual_sum': float(mapping['fb'][valid].sum(dtype=np.float64)),
                    'flow_magnitude_sum': float(mapping['magnitude'][valid].sum(dtype=np.float64)),
                    'own_grayscale_abs_error_sum': float(own_matching[modality][valid].sum(dtype=np.float64))})
                row['native'][modality] = native
                acc = total['native'].setdefault(modality, defaultdict(float))
                for key, value in native.items():
                    acc[key] += value
            for set_name, set_mask in sets.items():
                valid = mask & set_mask
                count = int(valid.sum())
                sums = {method: float(error[valid].sum()) for method, error in errors.items()}
                row['sets'][set_name] = {'pixels': count, 'abs_error_sum': sums,
                                         'MAE': {method: value / count if count else None for method, value in sums.items()}}
                acc = total['sets'].setdefault(set_name, {'pixels': 0, 'abs_error_sum': defaultdict(float)})
                acc['pixels'] += count
                for method, value in sums.items():
                    acc['abs_error_sum'][method] += value
            pair['regions'][region] = row
        per_pair.append(pair)
        if step % 25 == 0 or step + 1 == len(chosen):
            print(f'CPU flow pairs {step + 1}/{len(chosen)}; {time.monotonic()-started:.1f}s', flush=True)

    for region, total in totals.items():
        for modality, native in total['native'].items():
            for field in ('boundary_pixels', 'fb_pixels'):
                native[field] = int(native[field])
                native[field.replace('_pixels', '_coverage')] = native[field] / total['pixels']
            count = native['fb_pixels']
            for field in ('zero_abs_error', 'flow_abs_error', 'fb_residual', 'flow_magnitude', 'own_grayscale_abs_error'):
                native[field + '_mean'] = native[field + '_sum'] / count if count else None
        for set_name, stats in total['sets'].items():
            count = stats['pixels']
            stats['coverage'] = count / total['pixels']
            stats['MAE'] = {method: value / count if count else None for method, value in stats['abs_error_sum'].items()}
    summary = {'complete': True, 'pilot': args.pilot, 'processed_pairs': len(per_pair), 'legal_pairs': 550,
               'seconds': time.monotonic() - started, 'regions': totals,
               'loaded_unique_images': len(image_hashes), 'torch_imported': 'torch' in sys.modules,
               'protocol_sha256': digest((output / 'protocol.json').read_bytes()),
               'limits': ['RGB warp error is biased toward RGB image matching and is not flow EPE.',
                          'Thermal images are palette RGB, not physical temperature.',
                          'No cross-sensor registration is fitted; residual misalignment can impair transfer.',
                          'FB consistency does not rule out temperature-front motion or occlusion.',
                          'All pairs are from one optimization sequence; no held-out reconstruction result is measured.']}
    save_json(output / 'per_pair.json', per_pair)
    save_json(output / 'image_hashes.json', image_hashes)
    save_json(output / 'summary.json', summary)
    lines = ['# 优化训练集 RGB / 红外光流可行性诊断', '',
             f'已完成 {len(per_pair)}/550 个合法同相机 t+2 配对。' + ('这是预先均匀选择的 32 对 pilot，不能称全量。' if args.pilot else '这是全部合法配对，未按误差筛选。'), '',
             '仅使用 644 个 optimization 帧；未读取 92 个验证图或官方测试图。OpenCV DIS medium、原始 8-bit 灰度，无 CLAHE、gamma 或输入逐帧归一；保留 DIS preset 的内部 patch mean normalization。CPU 1 线程、OpenCL 关闭、未导入 torch，未保存庞大 flow 文件。', '',
             '表中三种误差始终在同一源像素集合比较，单位为 RGB 0–255 的三通道平均绝对误差。前向流用于在目标 RGB 取样，与源 RGB 比较；“零流”在目标同坐标取样。区域只由源 RGB/IR 真值确定，不按误差选择。', '',
             '| 区域 | 有效集合 | 覆盖率 | 零流 MAE | RGB 流 MAE | IR 流 MAE |',
             '|---|---|---:|---:|---:|---:|']
    for region, total in totals.items():
        for set_name, stats in total['sets'].items():
            values = ['—' if stats['MAE'][name] is None else f"{stats['MAE'][name]:.6f}" for name in ('zero', 'rgb', 'ir')]
            lines.append(f"| {region} | {set_name} | {stats['coverage']:.3%} | " + ' | '.join(values) + ' |')
    lines += ['', '自身 FB 接受覆盖（未与另一模态求交；因此各自 MAE 不能直接跨行排名）：', '',
              '| 区域 | 模态 | FB 接受覆盖 | 自身有效集零流 MAE | 自身有效集 flow MAE | 平均 FB 残差 px |',
              '|---|---|---:|---:|---:|---:|']
    for region, total in totals.items():
        for modality, native in total['native'].items():
            lines.append(f"| {region} | {modality} | {native['fb_coverage']:.3%} | {native['zero_abs_error_mean']:.6f} | {native['flow_abs_error_mean']:.6f} | {native['fb_residual_mean']:.6f} |")
    lines += ['', '本探针不输出训练成效或真实光流精度。RGB warp proxy 本来更直接匹配 RGB 算法的输入；IR 伪彩的光度变化、跨传感器剩余错位和温度前沿都可能增大代理误差。FB 通过也不证明材料运动正确。`ir_only_fb_on_common_boundary` 只根据双向一致性选择，未按 IR 是否获胜选择；应与全部集合一起解读，不能单独当作 IR 真值可靠证据。', '',
              '历史 296×216/640 协议已观察到 IR DIS 优于零流但弱于 RGB DIS；预处理与校准不同，不能直接合并数值。本次独立重新诊断不会抹去那些负证据。任何光流训练应等待本结果审查，不因单像素或单配对获胜直接启动。', '',
              '完整参数、选定配对索引、版本及源脚本 hash 在 protocol.json；逐对各区域误差和覆盖在 per_pair.json；所有实际读取图像的文件及解码像素 hash 在 image_hashes.json。误差池化按有效像素加权，非每对等权平均。']
    (output / 'README_zh.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'processed_pairs': len(per_pair), 'seconds': summary['seconds'], 'output': str(output),
                      'torch_imported': summary['torch_imported']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
