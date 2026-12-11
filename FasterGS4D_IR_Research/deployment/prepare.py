"""Create deterministic training-only validation and immutable experiment configs."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'FasterGS4D_DTG_Aligned'


def main():
    src = SOURCE / 'data/HairDryerDark'
    manifest = json.loads((src / 'alignment.json').read_text())
    # Two different parities retain both cameras; 92/736 train-side views.
    validation_ids = [i for i in range(736) if i % 16 in (6, 9)]
    train_ids = [i for i in range(736) if i not in validation_ids]
    val_data = ROOT / 'data/validation'
    val_data.mkdir(parents=True, exist_ok=True)
    reduced = {k: manifest[k] for k in ('width', 'height')}
    for subset, ids in [('train', train_ids), ('test', validation_ids)]:
        reduced[subset] = []
        for i in ids:
            frame = copy.deepcopy(manifest['train'][i])
            frame['rgb'] = (src / 'rgb' / frame['rgb']).as_posix()
            frame['thermal'] = (src / 'thermal' / frame['thermal']).as_posix()
            reduced[subset].append(frame)
    (val_data / 'alignment.json').write_text(json.dumps(reduced, indent=2))
    shutil.copyfile(src / 'points3d.ply', val_data / 'points3d.ply')
    protocol = {'train_ids': train_ids, 'validation_ids': validation_ids,
                'official_test_used_for_selection': False,
                'source_manifest_sha256': hashlib.sha256((src / 'alignment.json').read_bytes()).hexdigest(),
                'validation_manifest_sha256': hashlib.sha256((val_data / 'alignment.json').read_bytes()).hexdigest(),
                'validation_count': len(validation_ids), 'train_count': len(train_ids),
                'holdout_note': 'Camera/time held-out images from official training; provided initial PLY retained.'}
    (ROOT / 'reports/split.json').write_text(json.dumps(protocol, indent=2))
    template = yaml.safe_load((SOURCE / 'configs/ir.yaml').read_text())
    for phase in ('val', 'full'):
        for seed in (0, 1, 2):
            for arm in ('rgb', 'ir', 'uniform', 'thermal', 'rgbguide', 'shuffle'):
                cfg = copy.deepcopy(template)
                cfg['GLOBAL']['RANDOM_SEED'] = seed
                cfg['TRAINING'].update(MODEL_NAME=f'{phase}_{arm}_s{seed}',
                    THERMAL_WEIGHT=0.0 if arm == 'rgb' else 0.1,
                    THERMAL_ROOT=(src / 'thermal').as_posix(),
                    GUIDANCE_MODE=arm if arm in ('uniform', 'thermal', 'rgbguide', 'shuffle') else 'none',
                    GUIDANCE_STRENGTH=2.0, GUIDANCE_GRADIENT_WEIGHT=0.1,
                    GUIDANCE_WARMUP_START=500, GUIDANCE_WARMUP_END=2500)
                cfg['TRAINING']['BACKUP'].update(INTERVAL=-1, TRAINING_STATE=False)
                cfg['DATASET']['PATH'] = (val_data if phase == 'val' else src).as_posix()
                (ROOT / f'configs/{phase}_{arm}_s{seed}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    smoke = copy.deepcopy(cfg)
    smoke['TRAINING'].update(MODEL_NAME='smoke_thermal', NUM_ITERATIONS=20, GUIDANCE_MODE='thermal',
                             GUIDANCE_WARMUP_START=0, GUIDANCE_WARMUP_END=1)
    smoke['DATASET']['PATH'] = val_data.as_posix()
    (ROOT / 'configs/smoke_thermal.yaml').write_text(yaml.safe_dump(smoke, sort_keys=False))


if __name__ == '__main__':
    main()
