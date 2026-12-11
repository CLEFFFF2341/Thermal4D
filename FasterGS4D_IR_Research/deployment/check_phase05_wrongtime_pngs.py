"""Recompute completed 05B primary ROI records from 184 saved PNGs, without Torch.

Only the four pure NumPy/PIL/SciPy evaluator functions are compiled from its AST.
No training, rendering, LPIPS, official-test data, or frozen artifact is modified.
Use --out with a fresh directory to repeat this audit.
"""
import os
for _variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '2'

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import scipy
from scipy.ndimage import binary_dilation, sobel
import yaml

from compare_results import make_comparison

ROOT = Path(__file__).resolve().parents[1]
REGION = 'dark_thermal_structure'
EVALUATOR_SHA = 'c495621462843fd987306f98720c9ae011395ab4260ee5fbe336f75681a7c740'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/phase05_wrongtime_review_cpu')
    args = parser.parse_args()
    output = args.out.resolve()
    assert output.is_relative_to(ROOT / 'reports') and not output.exists(), 'Use a fresh report directory'
    evaluator = ROOT / 'deployment/evaluate.py'
    assert sha(evaluator) == EVALUATOR_SHA, 'Frozen evaluator changed'
    functions = ('read_rgb', 'region_masks', 'region_error', 'gradient_error')
    tree = ast.parse(evaluator.read_text(encoding='utf-8'))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
    assert {node.name for node in selected} == set(functions)
    namespace = {'np': np, 'Image': Image, 'Path': Path, 'math': math,
                 'sobel': sobel, 'binary_dilation': binary_dilation}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(evaluator), 'exec'), namespace)
    hashes = {str(evaluator): sha(evaluator), str(Path(__file__)): sha(Path(__file__))}

    def read(path):
        path = Path(path).resolve()
        digest = sha(path)
        assert str(path) not in hashes or hashes[str(path)] == digest
        hashes[str(path)] = digest
        return json.loads(path.read_text(encoding='utf-8'))

    decision = read(ROOT / 'reports/phase05_wrongtime_controls.json')
    assert decision['status'] == 'rejected' and decision['rejection_scope'] == 'wrongtime_quality_gates'
    raw, checks = {}, {}
    names = [f'{i:05d}.png' for i in range(92)]
    for seed in (0, 1):
        name, paired_name = f'val_irwrongtime_s{seed}', f'val_irbatch_s{seed}'
        report = ROOT / 'reports' / name
        metric, views = read(report / 'metrics.json'), read(report / 'metrics_per_view.json')
        paired = read(ROOT / 'reports' / paired_name / 'metrics.json')
        paired_views = read(ROOT / 'reports' / paired_name / 'metrics_per_view.json')
        config_path = ROOT / 'configs' / f'{name}.yaml'
        hashes[str(config_path)] = sha(config_path)
        config = yaml.safe_load(config_path.read_text())
        manifest = read(Path(config['DATASET']['PATH']) / 'alignment.json')
        correct_validation = read(ROOT / 'data/validation/alignment.json')
        assert manifest['test'] == correct_validation['test'] and len(manifest['train']) == 644
        assert metric['frames'] == len(views) == len(manifest['test']) == 92 and sorted(views) == names
        inputs = {kind: Path(metric['inputs'][kind]) for kind in ('renders', 'gt', 'thermal')}
        assert all(sorted(p.name for p in directory.glob('*.png')) == names for directory in inputs.values())
        per_view, targets = {}, {'gt': hashlib.sha256(), 'thermal': hashlib.sha256()}
        for index, filename in enumerate(names):
            images = {}
            for kind, directory in inputs.items():
                path = directory / filename
                hashes[str(path)] = sha(path)
                images[kind] = namespace['read_rgb'](path)
                assert images[kind].shape == (240, 320, 3)
                if kind != 'renders':
                    row = manifest['test'][index]
                    source = (Path(config['DATASET']['PATH']) / 'rgb' / row['rgb'] if kind == 'gt'
                              else Path(config['TRAINING']['THERMAL_ROOT']) / row['thermal'])
                    assert path.read_bytes() == source.read_bytes(), 'Saved validation target differs from correct manifest source'
                    hashes[str(source)] = sha(source)
                    targets[kind].update(filename.encode())
                    targets[kind].update(images[kind].tobytes())
            mask = namespace['region_masks'](images['gt'], images['thermal'])[REGION]
            region = namespace['region_error'](images['renders'], images['gt'], mask)
            assert region == views[filename]['regions'][REGION], f'ROI sufficient statistics differ: {name}/{filename}'
            per_view[filename] = region
        assert all(targets[k].hexdigest() == metric[k + '_sha256'] for k in targets)
        count = sum(row['gradient_samples'] for row in per_view.values())
        error = sum(row['gradient_abs_error_sum'] for row in per_view.values())
        primary = error / count
        assert primary == metric['regions'][REGION]['gradient_MAE']
        gates = {'paired_primary_strictly_lower_than_wrongtime': paired['regions'][REGION]['gradient_MAE'] < primary,
                 'paired_psnr_at_least_wrongtime_minus_0_1_db': paired['full']['PSNR'] >= metric['full']['PSNR'] - .1,
                 'paired_vgg_not_higher_than_wrongtime': paired['full']['LPIPS_VGG'] <= metric['full']['LPIPS_VGG']}
        assert gates == decision['per_seed'][str(seed)]['gates']
        comparison = make_comparison({paired_name: (paired, paired_views), name: (metric, views)}, name,
                                     block_size=4, repetitions=2000, seed=20261114)
        assert comparison == decision['comparisons_by_seed'][str(seed)]
        raw[name] = {'gradient_abs_error_sum': error, 'gradient_samples': count,
                     'gradient_MAE': primary, 'per_view': per_view}
        checks[name] = {'all92_primary_roi_records_exact': True, 'correct_validation_targets_bytewise_equal': True,
                        'gt_sha256': targets['gt'].hexdigest(), 'thermal_sha256': targets['thermal'].hexdigest(),
                        'primary': primary, 'gates': gates, 'comparison_exact': True,
                        'paired_comparison': comparison['runs'][paired_name]['primary_comparison']}
    failed = [(name, gate) for name, values in checks.items() for gate, passed in values['gates'].items() if not passed]
    assert failed == [('val_irwrongtime_s1', 'paired_primary_strictly_lower_than_wrongtime')]
    assert all(sha(path) == digest for path, digest in hashes.items())
    assert 'torch' not in sys.modules, 'Torch must not be imported'
    output.mkdir()
    (output / 'raw_roi.json').write_text(json.dumps(raw, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    result = {'scope': 'Completed 05B saved validation PNGs only; no model, render, LPIPS, official images or paired PNG re-evaluation',
              'reproduce_argv': [sys.executable, '-B', str(Path(__file__).resolve()), '--out', '<fresh reports directory>'],
              'evaluator_functions_compiled_from_ast': list(functions), 'evaluator_sha256': EVALUATOR_SHA,
              'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
              'thread_environment': {key: os.environ[key] for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
              'torch_imported': False, 'gpu_used': False, 'checks': checks, 'only_failed_gate': failed,
              'raw_roi_sha256': sha(output / 'raw_roi.json'), 'input_sha256': hashes,
              'all_inputs_unchanged_after_check': True, 'decision': 'rejected; seed1 primary strict inequality fails'}
    (output / 'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'torch_imported': False, 'frames_recomputed': 184, 'exact_primary_records': True,
                      'only_failed_gate': failed, 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()
