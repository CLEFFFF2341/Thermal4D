"""Recheck completed repeat PNG evidence and frozen gates; CPU, no Torch/model load.

Run with the repository's Python: python -B reports/phase05_repeat_review_cpu/verify.py
The existing evaluate.py CPU outputs must already exist. Reproduction argv for
those calls are saved in verification.json; original artifacts are never written.
"""
from pathlib import Path
import hashlib
import json
import sys

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deployment'))
from compare_results import make_comparison


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    region = 'dark_thermal_structure'
    reports = ROOT / 'reports'
    gates_path = reports / 'phase05_repeat_controls.json'
    gates = read(gates_path)
    hashes = {str(gates_path): sha(gates_path)}
    result = {
        'scope': 'Completed repeat0/1 PNG re-evaluation on CPU; no LPIPS recomputation, model load, rendering, training or unfinished 05B results.',
        'evaluator_sha256': sha(ROOT / 'deployment/evaluate.py'),
        'comparator_sha256': sha(ROOT / 'deployment/compare_results.py'),
        'verifier_sha256': sha(Path(__file__)),
        'gate_artifact_sha256': hashes[str(gates_path)],
        'runs': {}, 'gate_checks': {},
    }
    for seed in (0, 1):
        name = f'val_irrepeat_s{seed}'
        directory = reports / name
        config = yaml.safe_load((ROOT / 'configs' / f'{name}.yaml').read_text())
        manifest_path = Path(config['DATASET']['PATH']) / 'alignment.json'
        manifest = read(manifest_path)
        assert len(manifest['test']) == 92
        paths = {'input_metrics': directory / 'metrics.json',
                 'input_per_view': directory / 'metrics_per_view.json',
                 'output_metrics': OUT / f'{name}.json',
                 'output_per_view': OUT / f'{name}_per_view.json'}
        original, views, cpu, cpu_views = (read(paths[k]) for k in paths)
        assert cpu['frames'] == original['frames'] == 92
        assert cpu['device'] == 'cpu' and cpu['protocol']['lpips_skipped']
        assert cpu['gt_sha256'] == original['gt_sha256']
        assert cpu['thermal_sha256'] == original['thermal_sha256']
        assert cpu['regions'][region] == original['regions'][region]
        names = [f'{i:05d}.png' for i in range(92)]
        assert sorted(views) == sorted(cpu_views) == names
        assert all(cpu_views[n]['regions'][region] == views[n]['regions'][region] for n in names)
        files = {}
        for kind in ('renders', 'gt', 'thermal'):
            image_dir = Path(original['inputs'][kind])
            assert sorted(p.name for p in image_dir.glob('*.png')) == names
            files[kind] = {}
            for i, filename in enumerate(names):
                path = image_dir / filename
                digest = sha(path)
                with Image.open(path) as image:
                    assert image.format == 'PNG' and image.size == (320, 240)
                    image.load()
                    pixels = image.convert('RGB').tobytes()
                files[kind][filename] = {'sha256': digest, 'rgb_bytes_sha256': hashlib.sha256(pixels).hexdigest()}
                hashes[str(path)] = digest
                if kind != 'renders':
                    row = manifest['test'][i]
                    source = (Path(config['DATASET']['PATH']) / 'rgb' / row['rgb'] if kind == 'gt'
                              else Path(config['TRAINING']['THERMAL_ROOT']) / row['thermal'])
                    assert source.read_bytes() == path.read_bytes()
                    hashes[str(source)] = digest
        for path in (*paths.values(), manifest_path):
            hashes[str(path)] = sha(path)
        run = {
            'reproduce_argv': [sys.executable, '-B', str(ROOT / 'deployment/evaluate.py'),
                              '--renders', original['inputs']['renders'], '--gt', original['inputs']['gt'],
                              '--thermal', original['inputs']['thermal'], '--out', str(paths['output_metrics']),
                              '--device', 'cpu', '--skip-lpips', '--threads', '2'],
            'environment': {'CUDA_VISIBLE_DEVICES': ''},
            'all_276_pngs_fully_decoded': True,
            'all92_saved_targets_equal_manifest_sources_bytewise': True,
            'all92_roi_records_and_pooled_summary_exactly_match': True,
            'primary': cpu['regions'][region]['gradient_MAE'],
            'gt_sha256': cpu['gt_sha256'], 'thermal_sha256': cpu['thermal_sha256'],
            'manifest_sha256': sha(manifest_path),
            'artifact_sha256': {k: sha(p) for k, p in paths.items()}, 'files': files,
        }
        if seed == 1:
            incident_path = directory / 'failures/completed_artifact_check.json'
            incident = read(incident_path)
            assert all(sha(p) == h for p, h in incident['input_sha256'].items())
            assert all(files[k][n] == {field: incident['files'][k][n][field] for field in files[k][n]}
                       for k in files for n in names)
            run['same_original_pngs_as_pre_evaluation_failure_audit'] = True
            run['all_incident_audit_input_hashes_unchanged'] = len(incident['input_sha256'])
            run['incident_artifact_check_sha256'] = sha(incident_path)
            hashes[str(incident_path)] = sha(incident_path)
        result['runs'][name] = run

        run_names = [f'val_{tag}_s{seed}' for tag in ('ir', 'uniform', 'irbatch', 'irrepeat')]
        all_runs = {n: (read(reports / n / 'metrics.json'), read(reports / n / 'metrics_per_view.json')) for n in run_names}
        ir, uniform, paired, repeat = (all_runs[n][0] for n in run_names)
        primary = lambda x: x['regions'][region]['gradient_MAE']
        original_gates = {
            'primary_better_than_ir': primary(paired) < primary(ir),
            'primary_better_than_uniform': primary(paired) < primary(uniform),
            'full_psnr_drop_no_more_than_0_1_db': paired['full']['PSNR'] - ir['full']['PSNR'] >= -.1,
            'full_vgg_not_worse_than_ir': paired['full']['LPIPS_VGG'] <= ir['full']['LPIPS_VGG'],
        }
        repeat_gates = {
            'primary_better_than_repeat_first': primary(paired) < primary(repeat),
            'full_psnr_at_least_repeat_first_minus_0_1_db': paired['full']['PSNR'] >= repeat['full']['PSNR'] - .1,
            'full_vgg_not_worse_than_repeat_first': paired['full']['LPIPS_VGG'] <= repeat['full']['LPIPS_VGG'],
        }
        assert original_gates == gates['per_seed'][str(seed)]['original_four_gates'] and all(original_gates.values())
        assert repeat_gates == gates['per_seed'][str(seed)]['repeat_first_gates'] and all(repeat_gates.values())
        for tag, reference in zip(('vs_ir', 'vs_uniform', 'vs_irrepeat'), (run_names[0], run_names[1], run_names[3])):
            comparison = make_comparison(all_runs, reference, block_size=4, repetitions=2000, seed=20261114)
            assert comparison == gates['comparisons_by_seed'][str(seed)][tag]
            if tag == 'vs_irrepeat':
                standalone_path = reports / f'phase05_repeat_s{seed}.json'
                standalone = read(standalone_path)
                assert comparison == {k: v for k, v in standalone.items() if k != 'artifacts'}
                for value in standalone['artifacts'].values():
                    assert sha(value['metrics_path']) == value['metrics_sha256']
                    assert sha(value['per_view_path']) == value['per_view_sha256']
                hashes[str(standalone_path)] = sha(standalone_path)
        result['gate_checks'][str(seed)] = {
            'original_four': original_gates, 'repeat_three': repeat_gates,
            'all_three_saved_comparisons_and_bootstrap_exactly_reproduced': True,
            'standalone_repeat_comparison_and_artifact_hashes_match': True,
        }
    assert all(sha(path) == digest for path, digest in hashes.items())
    assert 'torch' not in sys.modules
    result.update({'all_inputs_unchanged_after_check': True, 'torch_imported_by_verifier': False,
                   'gpu_used': False, 'input_sha256': hashes})
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'runs': list(result['runs']), 'all_14_point_gates': True,
                      'all_184_primary_roi_records_exact': True, 'all_552_pngs_decoded': True,
                      'output': str(OUT / 'verification.json')}))


if __name__ == '__main__':
    main()
