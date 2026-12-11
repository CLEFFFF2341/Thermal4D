"""Check completed render artifacts after a process failure; no model/Torch load."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    assert Path(args.run).name == args.run
    output = args.out.resolve()
    assert output.is_relative_to(ROOT / 'reports') and not output.exists()
    info_path = ROOT / 'reports' / args.run / 'run.json'
    config_path = ROOT / 'configs' / f'{args.run}.yaml'
    info = json.loads(info_path.read_text())
    config = yaml.safe_load(config_path.read_text())
    assert info['name'] == args.run and info['iterations'] == 30000
    assert info['parameters_finite'] is True and info['rendered_views'] == info['eval_views'] == 92
    assert sha256(config_path) == info['config_sha256']
    manifest_path = Path(config['DATASET']['PATH']) / 'alignment.json'
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['test']) == 92 and (manifest['width'], manifest['height']) == (320, 240)
    checkpoint = Path(info['checkpoint']['path'])
    assert checkpoint.stat().st_size == info['checkpoint']['bytes']
    assert sha256(checkpoint) == info['checkpoint']['sha256']
    evaluation = Path(info['evaluation_path']).resolve()
    assert evaluation == Path(info['model_path']).resolve() / 'evaluation'
    names = [f'{index:05d}.png' for index in range(92)]
    files, hashes = {}, {}
    for path in (info_path, config_path, manifest_path, checkpoint):
        hashes[str(path.resolve())] = sha256(path)
    for kind in ('renders', 'gt', 'thermal'):
        directory = evaluation / kind
        assert sorted(path.name for path in directory.glob('*.png')) == names
        files[kind] = {}
        for index, name in enumerate(names):
            path = directory / name
            digest = sha256(path)
            with Image.open(path) as image:
                assert image.format == 'PNG' and image.size == (320, 240)
                image.load()
                pixels = image.convert('RGB').tobytes()
                mode = image.mode
            assert len(pixels) == 320 * 240 * 3
            if kind != 'renders':
                row = manifest['test'][index]
                source = (Path(config['DATASET']['PATH']) / 'rgb' / row['rgb'] if kind == 'gt'
                          else Path(config['TRAINING']['THERMAL_ROOT']) / row['thermal'])
                assert sha256(source) == digest
                hashes[str(source.resolve())] = digest
            hashes[str(path.resolve())] = digest
            files[kind][name] = {'sha256': digest, 'mode': mode,
                                'rgb_bytes_sha256': hashlib.sha256(pixels).hexdigest()}
    assert all(sha256(Path(path)) == value for path, value in hashes.items())
    assert 'torch' not in sys.modules
    result = {'run': args.run, 'complete92_png_decoding_passed': True,
              'all_saved_targets_bytewise_equal_manifest_sources': True,
              'checkpoint_hash_matches_completed_training_record': True,
              'all_inputs_unchanged_after_check': True, 'gpu_used': False,
              'model_loaded_or_rendered': False, 'quality_metrics_computed': False,
              'scope': 'Artifact integrity only; does not reclassify the process exit as successful or diagnose its cause.',
              'script_sha256': sha256(Path(__file__)), 'input_sha256': hashes, 'files': files}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'run': args.run, 'verified_pngs': 276, 'out': str(output)}))


if __name__ == '__main__':
    main()
