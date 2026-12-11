"""Evaluate all three models using the exact DTG metric implementation."""
import json
from pathlib import Path
import shutil

from metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / 'DTG/output/hairdryer_dark_30k_s0'


def main():
    model_paths = {'DTG': ROOT / 'output/dtg_reference'}
    shutil.copytree(REFERENCE / 'test', model_paths['DTG'] / 'test', dirs_exist_ok=True)
    for arm in ['rgb', 'ir']:
        info = json.loads((ROOT / 'deployment' / f'{arm}_run.json').read_text())
        assert info['iterations'] == 30000 and info['test_views'] == 736
        model_paths[arm] = Path(info['model_path'])
    for label, model in model_paths.items():
        modalities = ['rgb'] if label == 'rgb' else ['rgb', 'thermal']
        for modality in modalities:
            prefix = f'test/ours_30000/test_{modality}'
            renders = {file.name for file in (model / prefix / 'renders').glob('*.png')}
            targets = {file.name for file in (model / prefix / 'gt').glob('*.png')}
            assert renders == targets == {f'{i:05d}.png' for i in range(736)}
        evaluate([str(model)], modalities)
    results = {}
    for label, model in model_paths.items():
        results[label] = {'model_path': str(model)}
        for modality in (['rgb'] if label == 'rgb' else ['rgb', 'thermal']):
            results[label][modality] = json.loads((model / f'results_{modality}.json').read_text())['ours_30000']
    old = json.loads((REFERENCE / 'audit.json').read_text())['metrics']
    for modality, scores in old.items():
        for metric, value in scores.items():
            assert abs(results['DTG'][modality][metric] - value) < 1e-5
    (ROOT / 'deployment/comparison.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
