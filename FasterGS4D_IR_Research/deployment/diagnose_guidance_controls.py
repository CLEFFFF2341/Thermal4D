"""CPU-only intervention statistics for all 644 optimization frames.

Reads image paths only from the fixed validation manifest's train list. No model,
predictions, held-out images, or test metrics are loaded. This is a measurement
of source-derived guidance coefficients, not of reconstruction effectiveness.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import time

# Process-local limits: never change the concurrent training process.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '2'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/guidance_control_probe'
ALIGNMENT = ROOT / 'data/validation/alignment.json'
STRENGTHS = (2.0, 0.5)
MODES = ('thermal', 'rgbguide', 'shuffle', 'dark')
_DLL_HANDLES = []
if os.name == 'nt':
    dll = Path(sys.prefix) / 'Library/bin'
    if dll.exists():
        _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
        os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')

import numpy as np
from PIL import Image
import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def camera(path):
    markers = [name for name in ('left', 'right') if f'_{name}_' in Path(path).name]
    if len(markers) != 1:
        raise ValueError(f'Ambiguous camera marker: {path}')
    return markers[0]


def resolve_image(name, modality):
    path = Path(name)
    return (path if path.is_absolute() else ALIGNMENT.parent / modality / path).resolve()


def read_image(path, allowed_paths, expected_shape, audit):
    if path not in allowed_paths:
        raise ValueError(f'Refusing image outside the optimization list: {path}')
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode != 'RGB':
            raise ValueError(f'Expected original RGB PNG: {path}, got {image.mode}')
        array = np.asarray(image, dtype=np.float32) / 255.
    if array.shape != expected_shape:
        raise ValueError(f'Unexpected image shape: {path}, {array.shape}')
    audit.append({'path': path.as_posix(), 'sha256': hashlib.sha256(raw).hexdigest()})
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
    assert tensor.device.type == 'cpu'
    return array, tensor


def overlap(first, second, domain=None):
    if domain is not None:
        first, second = first & domain, second & domain
    intersection = int((first & second).sum())
    union = int((first | second).sum())
    return {'intersection_pixels': intersection, 'union_pixels': union,
            'iou': intersection / union if union else None}


def weight_statistics(weight, primary):
    # Match float32 training arithmetic before accumulating in float64.
    array = weight.squeeze(0).numpy().astype(np.float64)
    total = float(array.sum())
    square_total = float(np.square(array).sum())
    region_total = float(array[primary].sum())
    pixels, region_pixels = array.size, int(primary.sum())
    mean = total / pixels
    outside_pixels = pixels - region_pixels
    return {'weight_sum': total, 'weight_square_sum': square_total,
            'weight_mean': mean, 'weight_std_population': float(array.std(ddof=0)),
            'weight_min': float(array.min()), 'weight_max': float(array.max()),
            'primary_weight_sum': region_total,
            'primary_l1_fraction_if_reweighted': region_total / total,
            'primary_l1_fraction_if_uniform': region_pixels / pixels,
            'primary_l1_fraction_change': region_total / total - region_pixels / pixels,
            'primary_mean_weight': region_total / region_pixels if region_pixels else None,
            'outside_primary_mean_weight': ((total - region_total) / outside_pixels
                                            if outside_pixels else None)}


def summarize(rows):
    pixels = sum(row['pixels'] for row in rows)
    primary_pixels = sum(row['primary_pixels'] for row in rows)
    result = {'frames': len(rows), 'pixels': pixels,
              'primary_pixels': primary_pixels, 'primary_coverage': primary_pixels / pixels,
              'dark_coverage': sum(row['dark_pixels'] for row in rows) / pixels,
              'overlap': {}, 'modes': {}}
    for name in rows[0]['overlap']:
        records = [row['overlap'][name] for row in rows]
        intersection = sum(item['intersection_pixels'] for item in records)
        union = sum(item['union_pixels'] for item in records)
        ious = [item['iou'] for item in records if item['iou'] is not None]
        result['overlap'][name] = {
            'intersection_pixels': intersection, 'union_pixels': union,
            'iou_pooled': intersection / union if union else None,
            'iou_mean_frame': math.fsum(ious) / len(ious) if ious else None,
            'iou_min_frame': min(ious) if ious else None,
            'iou_max_frame': max(ious) if ious else None,
            'empty_union_frames': len(records) - len(ious)}
    for mode in MODES:
        records = [row['modes'][mode] for row in rows]
        result['modes'][mode] = mode_result = {
            'support_coverage': sum(item['support_pixels'] for item in records) / pixels,
            'active_map_coverage': sum(item['active_map_pixels'] for item in records) / pixels,
            'map_mean_before_cache': math.fsum(item['map_sum_before_cache'] for item in records) / pixels,
            'map_mean_after_cache': math.fsum(item['map_sum_after_cache'] for item in records) / pixels,
            'cache_max_abs_error': max(item['cache_max_abs_error'] for item in records),
            'weights': {}}
        for strength in STRENGTHS:
            key = f'{strength:g}'
            weights = [item['weights'][key] for item in records]
            total = math.fsum(item['weight_sum'] for item in weights)
            squares = math.fsum(item['weight_square_sum'] for item in weights)
            region_total = math.fsum(item['primary_weight_sum'] for item in weights)
            mean = total / pixels
            mode_result['weights'][key] = {
                'weight_mean_pooled': mean,
                'weight_std_population_pooled': math.sqrt(max(0., squares / pixels - mean * mean)),
                'weight_std_population_mean_frame': math.fsum(item['weight_std_population'] for item in weights) / len(weights),
                'weight_min_global': min(item['weight_min'] for item in weights),
                'weight_max_global': max(item['weight_max'] for item in weights),
                'max_abs_frame_weight_mean_minus_one': max(abs(item['weight_mean'] - 1) for item in weights),
                'primary_l1_fraction_if_reweighted': region_total / total,
                'primary_l1_fraction_if_uniform': primary_pixels / pixels,
                'primary_l1_fraction_change': region_total / total - primary_pixels / pixels,
                'primary_mean_weight': region_total / primary_pixels if primary_pixels else None,
                'outside_primary_mean_weight': ((total - region_total) / (pixels - primary_pixels)
                                                if pixels != primary_pixels else None)}
    return result


def markdown(report):
    lines = ['# 训练引导干预强度诊断', '',
             '仅使用固定训练清单中的 644 个优化帧（左右相机各 322）。没有读取 92 帧验证图像、官方测试图像、模型或渲染结果；未计算任何重建指标。', '',
             '固定所有帧先按同相机分组，再循环错移该组长度的一半（各 161 个训练条目）。所有统计均在满启用 a=1 下计算，未据结果选择置换或超参数。strength=2 对应 R1/R3 满启用；strength=0.5 对应 R2 weak。R3 退火后这些权重会回到 1。', '',
             '引导支持 e 直接调用当前训练代码的 CPU torch support；dark 的 e 恒为 1。暗度 d=clamp(1−Y/.2,0,1)，按训练顺序先得到 float32 的 d×e，再缓存为 float16，转回 float32 后逐帧计算 w=(1+strength×m)/mean(1+strength×m)。统计的累加使用 float64。主区域 R 始终由正确配对 GT 的原 evaluator 定义（Y<.2 且正确 IR support），不会随对照改变。', '',
             'L1 系数占比是 sum_R(w)/sum_all(w)，不是实际残差或损失贡献；0.8 系数及 RGB 三通道因子在比例中抵消。它仅适用于开启 L1 重加权的情形。gradonly 的实际 L1 权重恒为 1，其区域占比等于面积比例；其新增梯度项才使用空间权重。', '']
    for group, summary in report['groups'].items():
        lines.extend([f'## {group}：{summary["frames"]} 帧', '',
                      f'固定主区域面积占比 {summary["primary_coverage"]:.6%}；暗区面积占比 {summary["dark_coverage"]:.6%}。', '',
                      '| 引导 | 支持覆盖 | 缓存后有效覆盖 | d×e 均值（缓存前） | 均值（缓存后） |',
                      '|---|---:|---:|---:|---:|'])
        for mode, item in summary['modes'].items():
            lines.append(f'| {mode} | {item["support_coverage"]:.6%} | {item["active_map_coverage"]:.6%} | {item["map_mean_before_cache"]:.8f} | {item["map_mean_after_cache"]:.8f} |')
        lines.extend(['', '| 正确 IR 与对照的支持 IoU | pooled IoU | 逐帧均值 IoU | 空并集帧 |',
                      '|---|---:|---:|---:|'])
        for name, item in summary['overlap'].items():
            fmt = lambda x: 'N/A' if x is None else f'{x:.6f}'
            lines.append(f'| {name} | {fmt(item["iou_pooled"])} | {fmt(item["iou_mean_frame"])} | {item["empty_union_frames"]} |')
        lines.extend(['', '| strength | 引导 | 权重总体 std | 全数据 min | 全数据 max | 主区域 L1 系数占比 | 相对均匀增量（百分点） | 区域内平均 w | 区域外平均 w |',
                      '|---:|---|---:|---:|---:|---:|---:|---:|---:|'])
        for strength in STRENGTHS:
            for mode, item in summary['modes'].items():
                w = item['weights'][f'{strength:g}']
                lines.append(f'| {strength:g} | {mode} | {w["weight_std_population_pooled"]:.6f} | {w["weight_min_global"]:.6f} | {w["weight_max_global"]:.6f} | {w["primary_l1_fraction_if_reweighted"]:.6%} | {100*w["primary_l1_fraction_change"]:+.6f} | {w["primary_mean_weight"]:.6f} | {w["outside_primary_mean_weight"]:.6f} |')
        lines.append('')
    checks = report['checks']
    lines.extend(['## 数值核验与解释边界', '',
                  f'- CPU torch IR support 对原 scipy evaluator 的全部 644 个训练帧核验：{checks["thermal_support_comparison"]}。',
                  f'- RGB support 在固定索引 {checks["rgb_support_checked_indices"]} 上核验：{checks["rgb_support_comparison"]}。',
                  f'- torch 线程数 {report["runtime"]["torch_threads"]}，interop 线程数 {report["runtime"]["torch_interop_threads"]}；CUDA 初始化状态 {report["runtime"]["cuda_initialized"]}。',
                  '- IoU 空并集记为 null；pooled IoU 按总交集/总并集计算，逐帧均值单独报告。权重总体 std 使用总体定义；逐帧 std 均值另外保存于 JSON，两者不混用。',
                  '- 不同引导支持面积、暗度交集、权重分布并不相同；均值归一只保证平均系数约为 1，不能保证相同梯度范数或优化强度。',
                  '- 错时 support 可以因背景、运动周期而保留重合；此诊断不改变置换，也不将 IoU 当作重建效果。热伪彩不是标定温度。',
                  '- 像素系数统计不是实际 L1 残差贡献、训练梯度范数或 3D 高斯预算。新增梯度项还有两尺度及相邻端点权重平均，不能直接由这些像素统计推导主指标变化。',
                  '- 结果仅描述真实训练源引导的干预强度，不能证明算法有效、正确配对具有因果贡献或超过任何基线。', '',
                  '完整逐帧统计见 `per_frame.json`，输入读取及固定置换记录见 `input_audit.json`，协议、来源哈希和分组汇总见 `summary.json`。', ''])
    return '\n'.join(lines)


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    assert not torch.cuda.is_initialized()
    guidance_path = ROOT / 'src/Methods/FasterGS4D/StructureGuidance.py'
    evaluator_path = ROOT / 'deployment/evaluate.py'
    guidance = load_module('_control_probe_guidance', guidance_path)
    evaluate = load_module('_control_probe_evaluator', evaluator_path)
    manifest = json.loads(ALIGNMENT.read_text(encoding='utf-8'))
    # Deliberately do not traverse or open manifest['test'].
    frames = manifest['train']
    assert len(frames) == 644, 'This probe is restricted to the fixed optimization split.'
    shape = (manifest['height'], manifest['width'], 3)
    assert shape == (240, 320, 3)
    frame_paths = [(resolve_image(frame['rgb'], 'rgb'), resolve_image(frame['thermal'], 'thermal'))
                   for frame in frames]
    allowed_paths = {path for pair in frame_paths for path in pair}
    assert len(allowed_paths) == 1288
    cameras = [camera(rgb) for rgb, _ in frame_paths]
    groups = {name: [i for i, value in enumerate(cameras) if value == name] for name in ('left', 'right')}
    assert all(len(indices) == 322 for indices in groups.values())
    assigned = list(range(len(frames)))
    for indices in groups.values():
        offset = len(indices) // 2
        for j, index in enumerate(indices):
            assigned[index] = indices[(j + offset) % len(indices)]
    assert sorted(assigned) == list(range(644))
    assert all(i != j and cameras[i] == cameras[j] for i, j in enumerate(assigned))
    sampled = np.linspace(0, 643, 8).astype(int).tolist()
    cache, audit = [], []
    checks = {'thermal_support_comparison': {'frames': 644, 'mismatch_pixels': 0, 'mismatch_frames': []},
              'rgb_support_checked_indices': sampled,
              'rgb_support_comparison': {'frames': len(sampled), 'mismatch_pixels': 0, 'mismatch_frames': []}}
    with torch.inference_mode():
        for index, (rgb_path, thermal_path) in enumerate(frame_paths):
            assert rgb_path.name.replace('_rgb_', '_thermal_') == thermal_path.name
            rgb_array, rgb = read_image(rgb_path, allowed_paths, shape, audit)
            thermal_array, thermal = read_image(thermal_path, allowed_paths, shape, audit)
            thermal_support = guidance.support(thermal).to(torch.bool)
            rgb_support = guidance.support(rgb).to(torch.bool)
            fixed = evaluate.region_masks(rgb_array, thermal_array)
            comparisons = [('thermal_support_comparison', thermal_support, fixed['thermal_structure'])]
            if index in sampled:
                comparisons.append(('rgb_support_comparison', rgb_support,
                                    evaluate.region_masks(rgb_array, rgb_array)['thermal_structure']))
            for name, actual, expected in comparisons:
                mismatch = int(np.count_nonzero(actual.squeeze(0).numpy() != expected))
                checks[name]['mismatch_pixels'] += mismatch
                if mismatch:
                    checks[name]['mismatch_frames'].append({'train_index': index, 'pixels': mismatch})
            luma = (rgb * rgb.new_tensor([.2126, .7152, .0722])[:, None, None]).sum(0, keepdim=True)
            cache.append({'darkness': (1. - luma / .2).clamp(0, 1),
                          'thermal': thermal_support, 'rgbguide': rgb_support,
                          'dark_eval': fixed['dark'], 'primary': fixed['dark_thermal_structure']})
            if (index + 1) % 128 == 0:
                print(f'CPU source supports: {index + 1}/644', flush=True)

        rows = []
        for index, item in enumerate(cache):
            thermal = item['thermal'].squeeze(0).numpy()
            rgb = item['rgbguide'].squeeze(0).numpy()
            shuffled = cache[assigned[index]]['thermal'].squeeze(0).numpy()
            pixels, primary_pixels = thermal.size, int(item['primary'].sum())
            row = {'train_index': index, 'camera': cameras[index], 'pixels': pixels,
                   'rgb': frame_paths[index][0].as_posix(), 'thermal': frame_paths[index][1].as_posix(),
                   'shuffle_train_index': assigned[index],
                   'shuffle_thermal': frame_paths[assigned[index]][1].as_posix(),
                   'primary_pixels': primary_pixels, 'dark_pixels': int(item['dark_eval'].sum()),
                   'overlap': {}, 'modes': {}}
            for label, other in (('thermal_vs_shuffle', shuffled), ('thermal_vs_rgbguide', rgb)):
                row['overlap'][label + '_full'] = overlap(thermal, other)
                row['overlap'][label + '_within_dark'] = overlap(thermal, other, item['dark_eval'])
            for mode in MODES:
                support = (torch.ones_like(item['thermal']) if mode == 'dark' else
                           cache[assigned[index]]['thermal'] if mode == 'shuffle' else item[mode])
                raw_map = item['darkness'] * support
                stored_map = raw_map.to(torch.float16).to(torch.float32)
                mode_stats = {'support_pixels': int(support.sum()),
                              'active_map_pixels': int((stored_map > 0).sum()),
                              'map_sum_before_cache': float(raw_map.double().sum()),
                              'map_sum_after_cache': float(stored_map.double().sum()),
                              'cache_max_abs_error': float((raw_map - stored_map).abs().max()),
                              'weights': {}}
                for strength in STRENGTHS:
                    weight = 1. + strength * stored_map
                    weight = weight / weight.mean()
                    assert torch.isfinite(weight).all() and (weight > 0).all()
                    stats = weight_statistics(weight, item['primary'])
                    assert abs(stats['weight_mean'] - 1.) < 2e-6
                    mode_stats['weights'][f'{strength:g}'] = stats
                row['modes'][mode] = mode_stats
            rows.append(row)
            if (index + 1) % 128 == 0:
                print(f'CPU coefficient statistics: {index + 1}/644', flush=True)

    assert len(audit) == 1288 and {Path(item['path']) for item in audit} == allowed_paths
    assert not torch.cuda.is_initialized()
    report = {
        'scope': 'Source-derived intervention strength only; no model, reconstruction metrics, or held-out images.',
        'alignment': ALIGNMENT.as_posix(), 'image_subset_read': 'train', 'image_reads': len(audit),
        'validation_image_reads': 0, 'official_test_image_reads': 0,
        'protocol': {'activation': 1., 'strengths': list(STRENGTHS),
                     'cache': 'float32 darkness*binary_support -> float16 -> float32 before weight arithmetic',
                     'weight': '(1 + strength*cached_map) / per_frame_mean(1 + strength*cached_map)',
                     'primary_roi': 'Unmodified evaluator.region_masks(correct RGB, correct IR)[dark_thermal_structure]',
                     'std': 'Population std; pooled pixels and mean frame std stored separately',
                     'l1_fraction': 'sum(weight[fixed_primary_roi])/sum(weight); only actual L1 coefficients if reweight_l1=True',
                     'gradonly_caveat': 'Actual RGB L1 stays uniform; guided pixel weights do not change its L1 coefficient fraction',
                     'iou': 'Global and dark-restricted support IoU; pooled intersection/union and mean frame ratio; empty union null',
                     'shuffle': 'Fixed same-camera half-list cyclic shift, built from all 644 optimization frames',
                     'shuffle_offsets_training_entries': {'left': 161, 'right': 161}},
        'runtime': {'device': 'cpu', 'torch_threads': torch.get_num_threads(),
                    'torch_interop_threads': torch.get_num_interop_threads(),
                    'cuda_initialized': torch.cuda.is_initialized(),
                    'elapsed_seconds': time.perf_counter() - started},
        'provenance': {'script_sha256': sha256(__file__), 'guidance_sha256': sha256(guidance_path),
                       'evaluator_sha256': sha256(evaluator_path), 'alignment_sha256': sha256(ALIGNMENT),
                       'optimization_frame_list_sha256': hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest(),
                       'ordered_image_hashes_sha256': hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()},
        'checks': checks,
        'groups': {'all': summarize(rows), **{name: summarize([rows[i] for i in indices])
                                            for name, indices in groups.items()}}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'per_frame.json').write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
    (OUT / 'input_audit.json').write_text(json.dumps({'image_reads': audit,
        'shuffle_assignment': [{'train_index': i, 'assigned_train_index': j, 'camera': cameras[i]}
                               for i, j in enumerate(assigned)]}, indent=2, allow_nan=False), encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    (OUT / 'README.md').write_text(markdown(report), encoding='utf-8')
    print(json.dumps({'out': OUT.as_posix(), 'runtime': report['runtime'], 'checks': checks}, indent=2))


if __name__ == '__main__':
    main()
