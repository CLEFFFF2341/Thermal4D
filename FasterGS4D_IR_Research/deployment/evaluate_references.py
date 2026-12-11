"""Rescore frozen official-split references with the new region evaluator.

Run only when the GPU is free; this script does not train or select a candidate.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ALIGNED = ROOT.parent / 'FasterGS4D_DTG_Aligned'


def main():
    paths = {'dtg': ALIGNED / 'output/dtg_reference'}
    for label in ('rgb', 'ir'):
        paths[label] = Path(json.loads((ALIGNED / f'deployment/{label}_run.json').read_text())['model_path'])
    thermal_gt = paths['dtg'] / 'test/ours_30000/test_thermal/gt'
    for label, model in paths.items():
        output = ROOT / 'reports' / f'reference_{label}'
        output.mkdir(parents=True, exist_ok=True)
        rgb = model / 'test/ours_30000/test_rgb'
        subprocess.run([sys.executable, '-B', str(ROOT / 'deployment/evaluate.py'),
                        '--renders', str(rgb / 'renders'), '--gt', str(rgb / 'gt'),
                        '--thermal', str(thermal_gt), '--out', str(output / 'metrics.json'),
                        '--device', 'cuda'], check=True)
        metadata = {'frozen_reference': True, 'source_model': str(model), 'seed': 0,
                    'iterations': 30000, 'train_views': 736, 'test_views': 736,
                    'source_comparison': str(ALIGNED / 'deployment/comparison.json')}
        (output / 'run.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
