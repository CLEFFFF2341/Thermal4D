"""Materialize the images and camera settings used by the completed DTG run."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from plyfile import PlyData
import yaml

ROOT = Path(__file__).resolve().parents[1]
DTG = ROOT.parent / 'DTG'
SOURCE = DTG / 'data/HairDryerDark'
REFERENCE = DTG / 'output/hairdryer_dark_30k_s0'
TARGET = ROOT / 'data/HairDryerDark'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare():
    splits = {kind: read(SOURCE / kind / 'dataset.json') for kind in ('rgb', 'thermal')}
    metadata = read(SOURCE / 'rgb/metadata.json')
    assert len(splits['rgb']['ids']) == 1472
    assert [name.replace('_rgb_', '_thermal_') for name in splits['rgb']['ids']] == splits['thermal']['ids']
    for kind in splits:
        assert len(set(splits[kind]['ids'])) == 1472
        assert set(splits[kind]['train_ids']).isdisjoint(splits[kind]['val_ids'])
        assert set(splits[kind]['train_ids']) | set(splits[kind]['val_ids']) == set(splits[kind]['ids'])
        (TARGET / kind).mkdir(parents=True, exist_ok=True)
    manifest = {'width': 320, 'height': 240, 'train': [], 'test': []}
    for subset, key in [('train', 'train_ids'), ('test', 'val_ids')]:
        names = set(splits['rgb'][key])
        ordered = [name for name in splits['rgb']['ids'] if name in names]
        assert len(ordered) == 736
        for index, name in enumerate(ordered):
            thermal_name = name.replace('_rgb_', '_thermal_')
            assert thermal_name in splits['thermal'][key]
            for kind, frame in [('rgb', name), ('thermal', thermal_name)]:
                with Image.open(SOURCE / kind / 'images/1x' / f'{frame}.png') as source_image:
                    assert source_image.size == (640, 480)
                    resized = source_image.resize((320, 240)).convert('RGB')
                if subset == 'test':
                    gt = REFERENCE / f'test/ours_30000/test_{kind}/gt/{index:05d}.png'
                    with Image.open(gt) as reference:
                        np.testing.assert_array_equal(np.asarray(resized), np.asarray(reference),
                                                      err_msg=f'{kind} {frame} vs DTG {index}')
                resized.save(TARGET / kind / f'{frame}.png')
            camera = read(SOURCE / 'rgb/camera' / f'{name}.json')
            assert camera['image_size'] == [640, 480]
            assert camera['principal_point'] == [320.0, 240.0], 'Check DTG off-center projection'
            c2w = np.eye(4)
            c2w[:3, :3] = np.asarray(camera['orientation']).T
            c2w[:3, 3] = camera['position']
            manifest[subset].append({
                'rgb': f'{name}.png', 'thermal': f'{thermal_name}.png',
                'timestamp': metadata[name]['warp_id'] / 736,
                'focal': camera['focal_length'] / 2,
                'c2w': c2w.tolist(),
            })
    shutil.copy2(REFERENCE / 'input.ply', TARGET / 'points3d.ply')
    points = TARGET / 'points3d.ply'
    assert PlyData.read(points)['vertex'].count == 14316
    (TARGET / 'alignment.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    evidence = {'train_pairs': 736, 'test_pairs': 736, 'resolution': [320, 240],
                'test_gt_equal_rgb': 736, 'test_gt_equal_thermal': 736,
                'initial_points': 14316,
                'point_cloud_sha256': hashlib.file_digest(points.open('rb'), 'sha256').hexdigest(),
                'manifest_sha256': hashlib.file_digest((TARGET / 'alignment.json').open('rb'), 'sha256').hexdigest()}
    (ROOT / 'deployment/data_validation.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence))


def configs():
    base = yaml.safe_load((ROOT.parent / 'FasterGS4D_IR/configs/fastergs4d_hairdryer_ir.yaml').read_text())
    base['GLOBAL']['DATASET_TYPE'] = 'DTGAligned'
    base['DATASET'].update(PATH='data/HairDryerDark', NEAR_PLANE=0.2, FAR_PLANE=100.0)
    base['DATASET'].pop('MAX_TIMESTAMP')
    base['TRAINING']['THERMAL_ROOT'] = 'data/HairDryerDark/thermal'
    base['TRAINING']['MAX_GAUSSIANS'] = 1_500_000
    base['TRAINING']['BACKUP'].update(RENDER_TESTSET=False, INTERVAL=10000)
    base['TRAINING']['GUI']['SKIP_GUI_SETUP'] = True
    for name, steps, weight in [('rgb', 30000, 0.0), ('ir', 30000, 0.1), ('smoke_ir', 20, 0.1)]:
        base['TRAINING'].update(MODEL_NAME=name, NUM_ITERATIONS=steps, THERMAL_WEIGHT=weight)
        (ROOT / 'configs' / f'{name}.yaml').write_text(yaml.safe_dump(base, sort_keys=False))


if __name__ == '__main__':
    prepare()
    configs()
