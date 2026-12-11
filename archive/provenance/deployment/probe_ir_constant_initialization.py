"""Fit-only exact palette-projected constant IR baseline; CPU, no reconstruction."""
import os
for _name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_name, '2')

import hashlib
import importlib.util
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
PROBE = REPORTS / 'ir_private_refit2000_20261106'
DESIGN = REPORTS / 'ir_constant_initialization_design_20261106.md'
JSON_OUT = REPORTS / 'ir_constant_initialization_20261106.json'
MD_OUT = REPORTS / 'ir_constant_initialization_20261106.md'
RGB_ROOT = ROOT / 'dataset/dtg_prepared/HairDryerDark'
THERMAL_ROOT = ROOT / 'dataset/dtg/HairDryerDark/thermal'
PALETTE = REPORTS / 'train_only_thermal_palette.npy'
LOADER = ROOT / 'src/Methods/FasterGS4D/Thermal.py'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def relative(path):
    return str(path.relative_to(ROOT)).replace('\\', '/')


def source_manifest(paths):
    return {relative(path): sha(path) for path in paths}


def data_manifest(frame_metadata, indices):
    result = {}
    for index in indices:
        name = Path(frame_metadata[index]['file_path']).name.replace('_rgb_', '_thermal_')
        result[str(index)] = source_manifest([
            THERMAL_ROOT / 'images/2x' / (name + '.png'),
            THERMAL_ROOT / 'camera' / (name + '.json')])
    return result


def moments(targets, indices):
    sums = np.zeros(3, dtype=np.int64)
    squares = np.zeros(3, dtype=np.int64)
    pixel_count = 0
    for index in indices:
        crop = targets[index, :, 40:176, 48:248].numpy().astype(np.int64)
        sums += crop.sum(axis=(1, 2), dtype=np.int64)
        squares += (crop * crop).sum(axis=(1, 2), dtype=np.int64)
        pixel_count += crop.shape[1] * crop.shape[2]
    mean = sums / pixel_count / 255
    second = squares / pixel_count / (255 ** 2)
    return dict(frames=len(indices), pixels_per_frame=27200, pixel_count=pixel_count,
        scalar_rgb_sample_count=3 * pixel_count, sum_rgb_uint8=sums.tolist(),
        sum_squared_rgb_uint8=squares.tolist(), mean_rgb_0_1=mean.tolist(),
        second_moment_rgb_0_1=second.tolist(), variance_rgb_0_1=(second - mean ** 2).tolist())


def select_constant(palette, fit_moments):
    mean = np.asarray(fit_moments['mean_rgb_0_1'])
    second = np.asarray(fit_moments['second_moment_rgb_0_1'])
    variance = float(np.mean(second - mean ** 2))
    start = palette[:-1]
    direction = palette[1:] - start
    length_squared = np.sum(direction ** 2, axis=1)
    numerator = np.sum(direction * (mean - start), axis=1)
    fraction = np.divide(numerator, length_squared, out=np.zeros(255), where=length_squared > 0).clip(0, 1)
    colors = start + fraction[:, None] * direction
    # Target variance is a constant term; enumerate every palette segment.
    objectives = variance + np.mean((colors - mean) ** 2, axis=1)
    endpoint_a = variance + np.mean((start - mean) ** 2, axis=1)
    endpoint_b = variance + np.mean((palette[1:] - mean) ** 2, axis=1)
    assert np.all(objectives <= np.minimum(endpoint_a, endpoint_b) + 1e-14)
    index = int(np.argmin(objectives))
    q = float((index + fraction[index]) / 255)
    assert 0 <= q <= 1
    return dict(q=q, segment=index, fraction=float(fraction[index]), color_rgb_0_1=colors[index].tolist(),
        color_rgb_0_255=(colors[index] * 255).tolist(), fit_mse_0_1=float(objectives[index]),
        fit_mse_0_255=float(objectives[index] * 255 ** 2),
        target_variance_term_0_1=variance, zero_length_segments=int((length_squared == 0).sum()),
        selection='Minimum fit-only pooled RGB MSE over all 255 projected line segments; exact ties use first segment.',
        segment_candidates=[dict(segment=i, fraction=float(fraction[i]), q=float((i + fraction[i]) / 255),
            fit_mse_0_1=float(objectives[i])) for i in range(255)])


def palette_color(palette, q):
    value = q * 255
    index = int(np.floor(value).clip(0, 254))
    fraction = value - index
    return palette[index] * (1 - fraction) + palette[index + 1] * fraction


def evaluate(targets, indices, color):
    rows = []
    absolute_sum, squared_sum, elements = 0., 0., 0
    for index in indices:
        target = targets[index, :, 40:176, 48:248].numpy().astype(np.float64)
        error = color[:, None, None] * 255 - target
        frame_squared_sum = float(np.square(error).sum(dtype=np.float64))
        frame_absolute_sum = float(np.abs(error).sum(dtype=np.float64))
        mse, mae = frame_squared_sum / error.size, frame_absolute_sum / error.size
        psnr = float(-10 * np.log10(max(mse / 255 ** 2, 1e-12)))
        rows.append(dict(frame=index, psnr=psnr, mae=mae, mse=mse))
        absolute_sum += frame_absolute_sum
        squared_sum += frame_squared_sum
        elements += error.size
    pooled_mse = squared_sum / elements
    return dict(frames=len(indices), mean_frame_psnr=float(np.mean([r['psnr'] for r in rows])),
        mean_frame_mae=float(np.mean([r['mae'] for r in rows])), pooled_mae=absolute_sum / elements,
        pooled_mse=pooled_mse, pooled_psnr=float(-10 * np.log10(max(pooled_mse / 255 ** 2, 1e-12))),
        mse_units='squared uint8 RGB units', mae_units='uint8 RGB units',
        rgb_scalar_count=elements, frame_rows=rows)


def main():
    started = time.monotonic()
    assert DESIGN.exists() and not JSON_OUT.exists() and not MD_OUT.exists(), 'Preserve design and previous results'
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    assert not torch.cuda.is_initialized(), 'This diagnostic must not initialize CUDA'
    probe = read(PROBE / 'protocol.json')
    complete = read(PROBE / 'complete.json')
    assert complete['checks_passed'] and complete['phase'] == 'full' and complete['steps_per_arm'] == 2000
    source_protocol_path = REPORTS / 'round10_feature_ir_s0/protocol.json'
    source = read(source_protocol_path)
    fit, check = probe['fit_indices'], probe['check_indices']
    assert fit == [i for i in source['training_indices'] if i % 64 >= 8]
    assert check == [i for i in source['training_indices'] if i % 64 < 8]
    assert len(fit) == 544 and len(check) == 96 and not set(fit) & set(check)
    assert set(fit + check) == set(source['training_indices'])
    assert not set(fit + check) & set(source['validation_indices'])
    assert not probe['main_validation_used'] and not probe['official_test_used']
    assert source['arguments']['ir_crop_x'] == 48 and source['arguments']['ir_crop_y'] == 40
    frozen_loader = {str(Path(k)).replace('\\', '/'): v for k, v in probe['source_sha256'].items()}
    frozen_source = {str(Path(k)).replace('\\', '/'): v for k, v in probe['frozen_training_source_sha256'].items()}
    assert sha(LOADER) == frozen_loader[relative(LOADER)]
    assert sha(PALETTE) == frozen_source[relative(PALETTE)]
    split = dict(fit_indices=fit, check_indices=check, excluded_main_validation_indices=source['validation_indices'])
    source_paths = [Path(__file__), DESIGN, LOADER, PALETTE, PROBE / 'protocol.json', PROBE / 'complete.json',
                    source_protocol_path, RGB_ROOT / 'transforms_train.json', THERMAL_ROOT / 'dataset.json']
    hashes = source_manifest(source_paths)
    frames = read(RGB_ROOT / 'transforms_train.json')['frames']
    assert len(frames) == 736
    inputs = data_manifest(frames, sorted(fit + check))
    spec = importlib.util.spec_from_file_location('thermal_targets_cpu', LOADER)
    thermal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(thermal)
    targets = thermal.load_targets(RGB_ROOT, THERMAL_ROOT, evaluation=False)
    assert targets.device.type == 'cpu' and targets.dtype == torch.uint8 and targets.shape == (736, 3, 216, 296)
    palette_original = np.load(PALETTE, allow_pickle=False)
    palette = palette_original.astype(np.float64)
    assert palette.shape == (256, 3) and np.isfinite(palette).all() and palette.min() >= 0 and palette.max() <= 1
    fit_moments = moments(targets, fit)
    selected = select_constant(palette, fit_moments)
    # The fitted q is now fixed. The check pixels enter only the evaluations below.
    constants = {'q_half': .5, 'fit_optimal': selected['q']}
    evaluations = {}
    for label, q in constants.items():
        color = palette_color(palette, q)
        evaluations[label] = dict(q=q, color_rgb_0_1=color.tolist(),
            fit=evaluate(targets, fit, color), check=evaluate(targets, check, color))
    direct_fit_mse = evaluations['fit_optimal']['fit']['pooled_mse'] / 255 ** 2
    objective_error = abs(direct_fit_mse - selected['fit_mse_0_1'])
    assert objective_error < 1e-12
    assert evaluations['fit_optimal']['fit']['pooled_mse'] <= evaluations['q_half']['fit']['pooled_mse'] + 1e-9
    assert data_manifest(frames, sorted(fit + check)) == inputs, 'Inputs changed during calculation'
    assert source_manifest(source_paths) == hashes, 'Sources or protocol changed during calculation'
    assert not torch.cuda.is_initialized()
    result = dict(checks_passed=True, created_utc=datetime.now(timezone.utc).isoformat(),
        diagnostic='Fit-only exact single-constant initialization baseline, without spatial reconstruction',
        fit_frames=544, check_frames=96, loaded_official_train_frames=736,
        statistics_and_evaluation_frames=640, main_validation_used_for_statistics_or_evaluation=False,
        official_test_pixels_loaded=False, check_used_to_select_q=False,
        check_scope='Holdout only for this constant fit and the completed external refit; the source reconstruction previously used all 640 optimization images.',
        crop_xyxy=[48, 40, 248, 176], prediction_rounding=False,
        palette_dtype=str(palette_original.dtype), palette_sha256=sha(PALETTE),
        split=split, split_sha256=json_sha(split), fit_target_moments=fit_moments,
        selected=selected, evaluations=evaluations, direct_analytic_fit_mse_error_0_1=objective_error,
        source_sha256=hashes, input_file_sha256=inputs, input_manifest_sha256=json_sha(inputs),
        cuda_initialized=False, reconstruction_checkpoint_loaded=False, optimizer_steps=0,
        existing_probe_modified=False, elapsed_seconds=time.monotonic() - started,
        runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
            opencv=cv2.__version__, torch_threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads()),
        limits=['This is a global constant in the observed IR target crop, not a reconstructed field.',
                'It diagnoses a cold-start baseline; it does not predict the outcome of a retrained better-initialized field.',
                'The optimum is for RGB MSE of pseudocolor IR, not the previous L1/SSIM loss or physical temperature.',
                'No result here establishes RGB reconstruction improvement.'])
    JSON_OUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
    text = [
        '# 红外单常量初始化诊断', '',
        '此诊断按计算前保存的设计，只用原探针的 544 个 fit 帧选取一个全局常量 q；96 个 check 帧仅做固定评估。读取方式与 Thermal.py 一致，使用 200×136 的原安全裁剪。未加载重建模型、未启动 CUDA，也未修改或重跑已完成的 2000 步探针。', '',
        f'对全部 255 条相邻 palette 线段求精确投影，得到 **q*={selected["q"]:.9f}**（线段 {selected["segment"]}，段内比例 {selected["fraction"]:.9f}）。目标为 fit 的 pooled RGB MSE；未用 check 选值。', '',
        '| 常量 | 数据 | 平均逐帧 PSNR ↑ | MAE ↓ | pooled MSE ↓ |',
        '|---|---|---:|---:|---:|']
    for label, title in [('q_half', 'q=0.5'), ('fit_optimal', 'fit-only q*')]:
        for subset in ['fit', 'check']:
            metrics = evaluations[label][subset]
            text.append(f'| {title} | {subset} | {metrics["mean_frame_psnr"]:.6f} | {metrics["pooled_mae"]:.6f} | {metrics["pooled_mse"]:.6f} |')
    text += ['',
        'PSNR 先按帧计算再平均，MAE 与 MSE 使用 0–255 RGB 数值单位；每帧裁剪尺寸相同，因此平均逐帧 MAE 等于 pooled MAE。预测保留连续 palette 数值，没有 uint8 舍入；JSON 另列 pooled PSNR，避免与平均逐帧 PSNR 混淆。', '',
        f'fit 目标均值（0–1 RGB）为 {fit_moments["mean_rgb_0_1"]}。解析目标与直接遍历像素的 fit MSE 差为 {objective_error:.3g}（0–1 尺度）。所有源码、palette、分割与 640 个受评估帧的 PNG/相机文件哈希均已记录。', '',
        '该结果是没有空间结构的常量基线，可用于判断 q=0.5 冷启动是否过差。它不能证明更好初始化后的可训练字段会取得何种结果，不能消除原 2000 步预算混淆，也不构成 RGB 重建收益。常量直接定义在目标裁剪区域；有完整插值支持时，坐标变换不会改变常量颜色。', '',
        f'- 预先固定设计：`{relative(DESIGN)}`',
        f'- 完整数值与可复现记录：`{relative(JSON_OUT)}`',
        f'- palette SHA256：`{sha(PALETTE)}`',
        f'- split SHA256：`{json_sha(split)}`',
        f'- source/input 文件在计算前后哈希一致；CUDA initialized = false；elapsed = {result["elapsed_seconds"]:.3f} s。', '']
    MD_OUT.write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps(dict(checks_passed=True, q=selected['q'], segment=selected['segment'], fraction=selected['fraction'],
        metrics={label: {subset: {k: values[subset][k] for k in ['mean_frame_psnr', 'pooled_mae', 'pooled_mse']}
            for subset in ['fit', 'check']} for label, values in evaluations.items()},
        output=str(JSON_OUT), elapsed_seconds=result['elapsed_seconds'])))


if __name__ == '__main__':
    main()
