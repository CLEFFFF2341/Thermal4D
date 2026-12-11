"""CPU-only adjudication of the complete frozen two-history forward matrix.

Reads all 512 stored raw renders, verifies LFS/input/actual-process provenance,
then computes the preregistered empirical bridge controls. No quality selection,
GPU, optimizer, official-test evaluation, or imports from the probe worker.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ('val_shape_raw_rgb_s0', 'val_shape_raw_ir_s0')
ROWS = (80, 240, 402, 564, 79, 241, 401, 563)
MODES = ('native', 'raw_dc', 'conditional_dc')
REPEATS = dict(zip(MODES, (16, 8, 8)))
SCALARS = ('MAE', 'MSE', 'ROI_gradient_MAE')
CONTRACT = {'bridge_floor': 1e-6, 'bridge_noise_multiplier': 10.,
            'direction_floor': 1e-8, 'direction_multiplier': 10.,
            'native_blocks': [[0, 4], [4, 12], [12, 16]],
            'interval': 'min(C)-max(B), max(C)-min(B); empirical, not a CI'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    require(len(x) > 0 and np.isfinite(x).all(), 'Invalid metric vector')
    return {'values': x.tolist(), 'mean': float(x.mean()), 'min': float(x.min()),
            'max': float(x.max()), 'range': float(np.ptp(x))}


def compare_scalars(vectors):
    """Compute all fields even if a later history-wide bridge check rejects."""
    require(set(vectors) == set(MODES) and all(np.shape(vectors[m]) == (REPEATS[m],) for m in MODES),
            'Scalar comparison must retain all 16/8/8 repetitions')
    summaries = {mode: stats(vectors[mode]) for mode in MODES}
    n, b, c = (summaries[mode] for mode in MODES)
    bias = b['mean'] - n['mean']
    limit = CONTRACT['bridge_floor'] + CONTRACT['bridge_noise_multiplier'] * max(n['range'], b['range'])
    native = np.asarray(vectors['native'], np.float64)
    blocks = [float(native[start:stop].mean()) for start, stop in CONTRACT['native_blocks']]
    drift = max(blocks)-min(blocks)
    e = max(n['range'], b['range'], c['range'], abs(bias), drift, CONTRACT['direction_floor'])
    delta = c['mean']-b['mean']
    observed = [c['min']-b['max'], c['max']-b['min']]
    resolvable = (observed[0] > 0. or observed[1] < 0.) and abs(delta) > CONTRACT['direction_multiplier']*e
    return {'modes': summaries, 'bridge_B_minus_N': bias, 'bridge_limit': limit,
            'bridge_passed': abs(bias) <= limit, 'native_block_means': blocks, 'native_block_drift': drift,
            'C_minus_B': delta, 'observed_difference_range': observed, 'e': e,
            'numeric_resolution_condition': resolvable, 'direction_label': None}


def difference_stats(a, b):
    delta = np.abs(np.asarray(a, np.float64)-np.asarray(b, np.float64))
    return {'mean_abs': float(delta.mean()), 'p99_abs': float(np.quantile(delta, .99)),
            'max_abs': float(delta.max()), 'changed_scalar_values': int(np.count_nonzero(delta))}


def quantized_difference(a, b):
    # Descriptive inference-like quantization only; raw metrics never use this.
    qa = np.floor(np.clip(a, 0., 1.)*255.+.5).astype(np.int16)
    qb = np.floor(np.clip(b, 0., 1.)*255.+.5).astype(np.int16)
    diff = np.abs(qa-qb)
    return {'changed_scalar_channels': int(np.count_nonzero(diff)),
            'changed_spatial_pixels': int(np.count_nonzero(np.any(diff != 0, axis=0))),
            'maximum_integer_step': int(diff.max())}


def verify_lfs(path, expected_sha, expected_bytes):
    p = Path(path).resolve()
    require(p.is_relative_to(ROOT/'artifacts/sh_direction_forward'), 'Raw archive outside designated artifacts')
    require(p.stat().st_size == expected_bytes and sha(p) == expected_sha, 'NPZ bytes differ')
    rel = p.relative_to(ROOT).as_posix()
    pointer = subprocess.check_output(['git', 'show', 'HEAD:'+rel], cwd=ROOT, text=True)
    require(pointer.splitlines() == ['version https://git-lfs.github.com/spec/v1',
        'oid sha256:'+expected_sha, 'size '+str(expected_bytes)], 'HEAD does not contain matching LFS pointer')
    git_dir = subprocess.check_output(['git', 'rev-parse', '--git-dir'], cwd=ROOT, text=True).strip()
    obj = (ROOT/git_dir/'lfs/objects'/expected_sha[:2]/expected_sha[2:4]/expected_sha)
    require(obj.is_file() and obj.stat().st_size == expected_bytes and sha(obj) == expected_sha, 'Local LFS object missing/different')
    return p


def verify_process(process, model_name, metadata_path, metadata_sha, output_dir):
    require(process['actual_exit_code'] == 0 and Path(process['cwd']).resolve() == ROOT,
            'Actual worker exit/cwd mismatch')
    command = process['command']
    require(isinstance(command, list) and len(command) == 16 and command[1:3] == ['-B', '-u']
            and command[4] == 'run', 'Unexpected actual worker command structure')
    require(Path(command[0]).resolve() == (ROOT.parent/'FasterGS4D_IR/.conda/nerficg/python.exe').resolve()
            and (ROOT/command[3]).resolve() == ROOT/'analysis_scripts/probe_sh_direction_forward.py',
            'Actual worker Python/entrypoint mismatch')
    options, index = {}, 5
    while index < len(command):
        key = command[index]
        require(key not in options, 'Duplicate worker command option')
        if key == '--gpu':
            options[key] = True
            index += 1
        else:
            require(key in ('--metadata', '--metadata-sha256', '--model', '--out', '--artifacts')
                    and index+1 < len(command), 'Unknown/incomplete worker option')
            options[key] = command[index+1]
            index += 2
    require(set(options) == {'--metadata', '--metadata-sha256', '--model', '--out', '--artifacts', '--gpu'},
            'Missing worker command option')
    require(options['--model'] == model_name and options['--metadata-sha256'] == metadata_sha
            and (ROOT/options['--metadata']).resolve() == Path(metadata_path).resolve()
            and (ROOT/options['--out']).resolve() == Path(output_dir).resolve(),
            'Actual worker model/metadata/output identity mismatch')
    artifacts = (ROOT/options['--artifacts']).resolve()
    require(artifacts.is_relative_to(ROOT/'artifacts/sh_direction_forward') and artifacts.name == model_name,
            'Actual worker artifact identity mismatch')
    return artifacts


def label(row, allowed):
    if not allowed:
        row['direction_label'] = 'uninterpretable_bridge_failed_for_history'
    elif not row['numeric_resolution_condition']:
        row['direction_label'] = 'unresolved_at_observed_precision'
    else:
        row['direction_label'] = 'lower' if row['C_minus_B'] < 0. else 'higher'


def calculate(metadata_path, run_dirs, out, result):
    metadata = read(metadata_path)
    metadata_sha = sha(metadata_path)
    bound = metadata['bound_sha256']
    required = [Path(__file__).resolve(), ROOT/'analysis_scripts/probe_sh_direction_forward.py',
        ROOT/'reports/SH_DIRECTION_FORWARD_PLAN.md', ROOT/'deployment/evaluate.py',
        ROOT/'analysis_scripts/audit_sh_direction_cpu.py', ROOT/'analysis_scripts/passive_recovery_reader.py',
        ROOT/'reports/sh_direction_cpu_metadata_attempt1/metadata.json', ROOT/'data/validation/alignment.json',
        ROOT/'src/Cameras/utils.py', ROOT/'src/Methods/FasterGS4D/Renderer.py']
    native = (ROOT.parent/'FasterGS4D_IR/.conda/nerficg/Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd').resolve()
    required.append(native)
    for model in metadata['models']:
        required.extend(Path(model[k]).resolve() for k in ('snapshot', 'run_json', 'config'))
    require(all(str(p) in bound for p in required), 'Missing required frozen code/model binding')
    require(bound[str(native)] == 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042',
            'Unexpected native binary')
    require([x['train_row'] for x in metadata['observers']] == list(ROWS), 'Observer order differs')
    require([x['run'] for x in metadata['models']] == list(RUNS), 'Model order differs')
    for path, digest in bound.items():
        require(sha(path) == digest, 'Frozen input differs: '+path)
    result['metadata_sha256'] = metadata_sha
    result['input_sha256'] = {str(Path(metadata_path).resolve()): metadata_sha, **bound}
    # Validate every complete actual process before decoding any model image.
    workers = []
    for name, directory in zip(RUNS, run_dirs):
        d = Path(directory)
        worker, process = read(d/'result.json'), read(d/'process.json')
        artifact_dir = verify_process(process, name, metadata_path, metadata_sha, d)
        require(worker['complete'] and worker['model_name'] == name,
                'Missing complete successful actual worker: '+name)
        require(worker['metadata_sha256'] == metadata_sha and worker['forward_count'] == 256,
                'Worker metadata/count mismatch')
        for key in ('inputs_unchanged', 'cpu_parameters_unchanged', 'gpu_parameters_unchanged', 'rng_unchanged'):
            require(worker[key] is True, 'Worker invariant failed: '+key)
        require([f['train_row'] for f in worker['frames']] == list(ROWS), 'Incomplete worker frame inventory')
        for p in (d/'result.json', d/'process.json'):
            result['input_sha256'][str(p.resolve())] = sha(p)
        for frame in worker['frames']:
            require(Path(frame['npz_path']).resolve() == artifact_dir/f'train_{frame["train_row"]:03d}.npz',
                    'Raw frame path differs from actual worker artifact identity')
            verify_lfs(frame['npz_path'], frame['npz_sha256'], frame['npz_bytes'])
            result['input_sha256'][str(Path(frame['npz_path']).resolve())] = frame['npz_sha256']
        workers.append(worker)
    # Reuse the frozen region/math definitions, without calling evaluator.main.
    spec = importlib.util.spec_from_file_location('sh_forward_frozen_evaluator', ROOT/'deployment/evaluate.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    import torch
    require(not torch.cuda.is_initialized(), 'Reporter must remain CPU-only')
    targets = {}
    for observer in metadata['observers']:
        rgb_path, ir_path = Path(observer['rgb_path']).resolve(), Path(observer['thermal_path']).resolve()
        require(str(rgb_path) in bound and str(ir_path) in bound, 'Unbound target image')
        rgb, ir = evaluator.read_rgb(rgb_path), evaluator.read_rgb(ir_path)
        require(rgb.shape == ir.shape == (240, 320, 3), 'Target resolution differs')
        targets[observer['train_row']] = (rgb, evaluator.region_masks(rgb, ir)['dark_thermal_structure'])
    result['models'] = []
    for name, worker in zip(RUNS, workers):
        model = {'model_name': name, 'frames': [], 'pooled': {}, 'bridge_passed_for_history': None}
        totals = {mode: {'abs': np.zeros(REPEATS[mode]), 'squared': np.zeros(REPEATS[mode]),
                         'gradient': np.zeros(REPEATS[mode])} for mode in MODES}
        pixel_samples, gradient_samples = 0, 0
        for frame in worker['frames']:
            print(f"CPU adjudication {name} row {frame['train_row']}", flush=True)
            with np.load(frame['npz_path'], allow_pickle=False) as archive:
                require(set(archive.files) == set(MODES), 'Unexpected NPZ fields')
                images = {mode: archive[mode] for mode in MODES}
            for mode, arrays in images.items():
                require(arrays.dtype == np.float32 and arrays.shape == (REPEATS[mode], 3, 240, 320)
                        and np.isfinite(arrays).all(), 'Unexpected raw render dtype/shape/nonfinite')
            gt, mask = targets[frame['train_row']]
            item = {'train_row': frame['train_row'], 'metrics': {}, 'pixel_diagnostics': {}}
            vectors = {metric: {} for metric in SCALARS}
            sample_count = None
            for mode in MODES:
                metrics = {metric: [] for metric in SCALARS}
                for index, image in enumerate(images[mode]):
                    prediction = image.transpose(1, 2, 0)
                    residual = prediction.astype(np.float64)-gt.astype(np.float64)
                    abs_sum, squared_sum = float(np.abs(residual).sum()), float((residual**2).sum())
                    gradient = evaluator.gradient_error(prediction, gt, mask)
                    count = gradient['gradient_samples']
                    require(count > 0 and (sample_count is None or sample_count == count), 'ROI empty/inconsistent')
                    sample_count = count
                    metrics['MAE'].append(abs_sum/residual.size)
                    metrics['MSE'].append(squared_sum/residual.size)
                    metrics['ROI_gradient_MAE'].append(gradient['gradient_MAE'])
                    totals[mode]['abs'][index] += abs_sum
                    totals[mode]['squared'][index] += squared_sum
                    totals[mode]['gradient'][index] += gradient['gradient_abs_error_sum']
                for key in SCALARS:
                    vectors[key][mode] = metrics[key]
            pixel_samples += gt.size
            gradient_samples += sample_count
            for key in SCALARS:
                item['metrics'][key] = compare_scalars(vectors[key])
            means = {mode: arrays.astype(np.float64).mean(axis=0) for mode, arrays in images.items()}
            ranges = {mode: np.ptp(arrays.astype(np.float64), axis=0) for mode, arrays in images.items()}
            bridge_diff = difference_stats(means['raw_dc'], means['native'])
            bridge_limit = CONTRACT['bridge_floor'] + CONTRACT['bridge_noise_multiplier']*max(
                float(ranges['native'].mean()), float(ranges['raw_dc'].mean()))
            item['image_bridge'] = {'mean_image_difference': bridge_diff, 'limit': bridge_limit,
                                    'passed': bridge_diff['mean_abs'] <= bridge_limit}
            item['bridge_passed_for_view'] = item['image_bridge']['passed'] and all(
                item['metrics'][key]['bridge_passed'] for key in SCALARS)
            for mode, arrays in images.items():
                item['pixel_diagnostics'][mode] = {
                    'pixel_range': {'mean': float(ranges[mode].mean()),
                                    'p99': float(np.quantile(ranges[mode], .99)), 'max': float(ranges[mode].max())},
                    'relative_to_own_first': [{'raw': difference_stats(x, arrays[0]),
                        'quantized': quantized_difference(x, arrays[0])} for x in arrays],
                    'relative_to_native_first': [{'raw': difference_stats(x, images['native'][0]),
                        'quantized': quantized_difference(x, images['native'][0])} for x in arrays]}
            item['mean_image_C_minus_B_abs'] = difference_stats(means['conditional_dc'], means['raw_dc'])
            item['mean_image_C_minus_N_abs'] = difference_stats(means['conditional_dc'], means['native'])
            item['ROI_gradient_samples'] = sample_count
            model['frames'].append(item)
        model['bridge_passed_for_history'] = all(x['bridge_passed_for_view'] for x in model['frames'])
        model['total_scalar_samples'] = pixel_samples
        model['total_ROI_gradient_samples'] = gradient_samples
        for key, total_key, denominator in (('MAE', 'abs', pixel_samples), ('MSE', 'squared', pixel_samples),
                                            ('ROI_gradient_MAE', 'gradient', gradient_samples)):
            row = compare_scalars({mode: totals[mode][total_key]/denominator for mode in MODES})
            label(row, model['bridge_passed_for_history'])
            model['pooled'][key] = row
        for item in model['frames']:
            for row in item['metrics'].values():
                label(row, model['bridge_passed_for_history'])
        result['models'].append(model)
    require(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    for path, digest in result['input_sha256'].items():
        require(sha(path) == digest, 'Input changed during adjudication')
    result['all_inputs_unchanged'] = True
    result['cuda_initialized'] = False
    result['complete'] = True
    markdown(result, out)


def markdown(result, out):
    lines = ['# 固定状态SH方向：原生前向诊断', '',
        '两历史×八训练视图，512次raw浮点forward；所有原始图像以Git LFS保存。N为native SH16，B为raw方向DC桥接，C为条件方向DC桥接。没有backward/optimizer或新训练，非验证/官方DTG比较。', '',
        '每视图N全部16遍（4 pre+8 inter+4 post），B/C各8遍。表中区间是完整观察范围，不是置信区间；“lower/higher”仅表示按预定重复与桥接噪声口径可分辨。', '',
        '## 各历史完整桥接检查', '', '| 历史 | 8视图全部32项桥接 |', '|---|---|']
    for model in result['models']:
        lines.append(f'| {model["model_name"]} | {"通过（经验聚合口径）" if model["bridge_passed_for_history"] else "失败：整个历史不可解释"} |')
    lines += ['', '## 八视图池化', '', '| 历史 | 指标 | N均值 | B均值 | C均值 | C−B | 观察范围 | 标签 |',
              '|---|---|---:|---:|---:|---:|---|---|']
    for model in result['models']:
        for metric, row in model['pooled'].items():
            n, b, c = (row['modes'][mode]['mean'] for mode in MODES)
            lo, hi = row['observed_difference_range']
            lines.append(f'| {model["model_name"]} | {metric} | {n:.12g} | {b:.12g} | {c:.12g} | {row["C_minus_B"]:+.12g} | [{lo:+.12g}, {hi:+.12g}] | {row["direction_label"]} |')
    lines += ['', '## 全部固定视图', '', '| 历史 | 行 | 桥接 | MAE的C−B | 标签 | MSE的C−B | 标签 | ROI梯度的C−B | 标签 |',
              '|---|---:|---|---:|---|---:|---|---:|---|']
    for model in result['models']:
        for frame in model['frames']:
            cells = [model['model_name'], str(frame['train_row']), '通过' if frame['bridge_passed_for_view'] else '失败']
            for key in SCALARS:
                row = frame['metrics'][key]
                cells.extend([f'{row["C_minus_B"]:+.12g}', row['direction_label']])
            lines.append('| '+' | '.join(cells)+' |')
    lines += ['', '## 边界', '',
        '完整result.json保留所有逐次标量、桥接偏差/限值、原生三个块漂移、e、像素max/p99、相对首遍差及量化差。桥接通过不保证逐像素或逐高斯等价；native调用间等深排序可变化。逐primitive的颜色max(color,0)由native blend处理，raw输出没有额外[0,1]裁剪，正式PNG指标不能与此拼表。', '',
        '旧SH已适配raw方向；这只是同一固定权重的即时读出效应。两训练历史之间不是IR因果对照，512次渲染不是训练重复，任何改善不自动放行长训，不证明IR特异性或DTG胜出。future float32/autograd条件梯度链仍未验证。', '',
        '- [冻结前向计划](../SH_DIRECTION_FORWARD_PLAN.md)', '- [全部数值与来源](result.json)', '']
    (out/'README_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--rgb-run', type=Path, required=True)
    parser.add_argument('--ir-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT/'reports') and out != ROOT/'reports', 'Output must be new reports subdirectory')
    out.mkdir(exist_ok=False)
    result = {'schema': 'sh_direction_forward.report.v1', 'complete': False, 'contract': CONTRACT,
              'started_utc': datetime.now(timezone.utc).isoformat(), 'official_test_used': False,
              'DTG_win_claimed': False, 'new_method_success_claimed': False}
    try:
        calculate(args.metadata.resolve(), (args.rgb_run.resolve(), args.ir_run.resolve()), out, result)
    except BaseException as exc:
        result['complete'] = False
        result['error'] = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write(out/'result.json', result)
    print(json.dumps({'complete': True, 'histories_bridge_passed': [m['bridge_passed_for_history'] for m in result['models']],
                      'result': str(out/'result.json')}), flush=True)


if __name__ == '__main__':
    main()
