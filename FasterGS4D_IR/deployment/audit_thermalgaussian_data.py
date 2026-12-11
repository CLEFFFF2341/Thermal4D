"""Audit all released registered scenes without reading test image pixel targets."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'deployment')]
import Framework
from thermalgaussian_data import ThermalGaussianDataset, read_poses


def main():
    Framework.setup(config_path='configs/fastergs4d_thermalgaussian.yaml', require_custom_config=True)
    rows = []
    for kind, dirname in [('main', 'RGBT-Scenes'), ('extend', 'RGBT-Scenes-extend')]:
        root = ROOT/'dataset/thermalgaussian'/kind/dirname
        for path in sorted(p.parent for p in root.glob('*/rgb')):
            ds = ThermalGaussianDataset(str(path))
            rgb_grids = sorted({(v.camera.width, v.camera.height) for v in ds.data['train']+ds.data['test']})
            ir_grids = sorted({(v.camera.width, v.camera.height) for v in ds.thermal_views.values()})
            sparse = path/'colmap/sparse/0'
            # Check valid rigid transforms, COLMAP's X-right Y-down Z-forward rays,
            # positive-depth SfM support, and camera binary integrity.
            poses = read_poses(sparse/'images.bin')
            support = []
            xyz = ds.point_cloud.positions.numpy().astype(np.float64)
            for _, c2w in poses.values():
                assert np.allclose(c2w[:3,:3].T@c2w[:3,:3], np.eye(3), atol=1e-10)
                assert np.isclose(np.linalg.det(c2w[:3,:3]), 1.)
                w2c = np.linalg.inv(c2w)
                depth = (xyz@w2c[:3,:3].T+w2c[:3,3])[:,2]
                support.append(float((depth>0).mean()))
            assert min(support) > .25
            rows.append(dict(kind=kind, scene=path.name, path=str(path), splits=ds.split_audit,
                points=ds.point_cloud.n_points, rgb_grids=rgb_grids, ir_grids=ir_grids,
                intrinsics=ds.intrinsics, min_positive_depth_fraction=min(support),
                sparse_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sparse.glob('*.bin')}))
            print(json.dumps(dict(scene=path.name, train=len(ds.data['train']), test=len(ds.data['test']),
                points=ds.point_cloud.n_points, rgb_grids=rgb_grids, ir_grids=ir_grids)), flush=True)
    result = dict(checks_passed=True, scenes=rows, scene_count=len(rows),
        camera_rule='Released pinhole poses/intrinsics; intrinsics scaled independently to native RGB and IR grids. No new dual-sensor calibration is claimed.',
        static_timestamp=.5, all_three_archives_crc_verified=all(json.loads((ROOT/'dataset/thermalgaussian'/k/'download_manifest.json').read_text())['crc_verified'] for k in ['main','extend','unaligned']))
    output = ROOT/'reports/thermalgaussian/dataset_audit.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
