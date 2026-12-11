"""Adapt existing DTG RGB files to upstream Nerfies layout; preserve split/cameras."""
from pathlib import Path
import shutil
import json
import hashlib
import numpy as np
from scene.colmap_loader import read_points3D_binary
from scene.dataset_readers import storePly

root = Path(__file__).resolve().parents[1]
source = root.parent / 'dataset/dtg/HairDryerDark/rgb'
target = root / 'data/HairDryerDark'
target.mkdir(parents=True, exist_ok=True)
for name in ['dataset.json', 'metadata.json', 'scene.json']:
    shutil.copy2(source / name, target / name)
shutil.copytree(source / 'camera', target / 'camera', dirs_exist_ok=True)
shutil.copytree(source / 'images/2x', target / 'rgb/2x', dirs_exist_ok=True)
xyz, rgb, error = read_points3D_binary(str(source / 'points3D.bin'))
storePly(str(target / 'points3D_downsample.ply'), xyz, rgb)
dataset = json.loads((target / 'dataset.json').read_text())
manifest = {'source': str(source), 'train':len(dataset['train_ids']),
            'test':len(dataset['val_ids']), 'points':len(xyz),
            'split_sha256':hashlib.sha256((target / 'dataset.json').read_bytes()).hexdigest(),
            'initialization':'All supplied RGB COLMAP sparse points; no random replacement; full-sequence SfM',
            'protocol':'E-D3DGS on DTG RGB; not original ECCV benchmark replication'}
(root / 'deployment/data_manifest.json').write_text(json.dumps(manifest,indent=2))
print(manifest)
