"""Registered RGBT-Scenes loader using the released splits and COLMAP poses.

Static views all use t=0.5. Camera acquisition order is never used as time.
Binary readers implement COLMAP's little-endian sparse model format.
"""
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, ImageData, View


def unpack(stream, fmt):
    return struct.unpack('<' + fmt, stream.read(struct.calcsize('<' + fmt)))


def read_cameras(path):
    cameras = {}
    with path.open('rb') as stream:
        for _ in range(unpack(stream, 'Q')[0]):
            identifier, model, width, height = unpack(stream, 'iiQQ')
            if model not in (0, 1):
                raise ValueError(f'Only released undistorted pinhole cameras are supported: model={model}')
            params = unpack(stream, 'd' * (3 if model == 0 else 4))
            fx, fy, cx, cy = (params[0], params[0], *params[1:]) if model == 0 else params
            cameras[identifier] = dict(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)
        assert not stream.read(1), 'Unexpected trailing camera data'
    return cameras


def read_poses(path):
    poses = {}
    with path.open('rb') as stream:
        for _ in range(unpack(stream, 'Q')[0]):
            values = unpack(stream, 'idddddddi')
            _, qw, qx, qy, qz, tx, ty, tz, camera_id = values
            name = bytearray()
            while True:
                character = stream.read(1)
                if character == b'\0':
                    break
                if not character:
                    raise ValueError('Truncated COLMAP image name')
                name.extend(character)
            stream.seek(24 * unpack(stream, 'Q')[0], 1)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            w2c[:3, 3] = [tx, ty, tz]
            key = Path(name.decode('utf8').replace('\\', '/')).name
            if key in poses:
                raise ValueError(f'Ambiguous COLMAP basename: {key}')
            poses[key] = (camera_id, np.linalg.inv(w2c))
        assert not stream.read(1), 'Unexpected trailing image data'
    return poses


def read_points(path):
    with path.open('rb') as stream:
        count = unpack(stream, 'Q')[0]
        xyz, rgb = np.empty((count, 3), np.float32), np.empty((count, 3), np.float32)
        for i in range(count):
            values = unpack(stream, 'QdddBBBd')
            xyz[i], rgb[i] = values[1:4], np.asarray(values[4:7]) / 255.
            stream.seek(8 * unpack(stream, 'Q')[0], 1)
        assert not stream.read(1), 'Unexpected trailing point data'
    if not np.isfinite(xyz).all() or count < 4:
        raise ValueError('Invalid SfM point cloud')
    return BasicPointCloud(torch.from_numpy(xyz), torch.from_numpy(rgb))


class ThermalGaussianDataset(BaseDataset):
    def load(self):
        sparse = self.dataset_path / 'colmap/sparse/0'
        if not sparse.exists():
            sparse = self.dataset_path / 'sparse/0'
        intrinsics, poses = read_cameras(sparse / 'cameras.bin'), read_poses(sparse / 'images.bin')
        data, cameras, camera_cache = {s: [] for s in self.subsets}, [], {}
        self.pairs, self.thermal_views, self.split_audit = {}, {}, {}
        all_names = set()
        for split in ('train', 'test'):
            rgb_files = {p.name: p for p in (self.dataset_path / 'rgb' / split).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
            ir_files = {p.name: p for p in (self.dataset_path / 'thermal' / split).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
            if rgb_files.keys() != ir_files.keys() or not rgb_files:
                raise ValueError(f'Unpaired or empty {split} set: {self.dataset_path}')
            if all_names.intersection(rgb_files):
                raise ValueError('Train/test filename overlap')
            all_names.update(rgb_files)
            missing = sorted(rgb_files.keys() - poses.keys())
            # Match the official loader: images not registered in COLMAP have no camera.
            names = sorted(rgb_files.keys() & poses.keys())
            self.split_audit[split] = dict(provided=len(rgb_files), registered=len(names), unregistered=missing, names=names)
            if not names:
                raise ValueError(f'No registered {split} views')
            for name in names:
                identifier, c2w = poses[name]
                intr = intrinsics[identifier]
                with Image.open(rgb_files[name]) as image:
                    width, height = image.size
                with Image.open(ir_files[name]) as image:
                    ir_width, ir_height = image.size
                factor = self.IMAGE_SCALE_FACTOR or 1.
                out_w, out_h = round(width * factor), round(height * factor)
                key = (identifier, out_w, out_h)
                if key not in camera_cache:
                    camera_cache[key] = len(cameras)
                    cameras.append(PerspectiveCamera(shared_settings=self._camera_settings, width=out_w, height=out_h,
                        focal_x=intr['fx'] * out_w / intr['width'], focal_y=intr['fy'] * out_h / intr['height'],
                        center_x=intr['cx'] * out_w / intr['width'], center_y=intr['cy'] * out_h / intr['height']))
                index = camera_cache[key]
                global_index = sum(len(v) for v in data.values())
                view = View(camera=cameras[index], camera_index=index, frame_idx=global_index, global_frame_idx=global_index,
                    c2w=c2w, timestamp=.5, rgb=ImageData(rgb_files[name], n_channels=3, scale_factor=factor))
                self.pairs[global_index] = ImageData(ir_files[name], n_channels=3, scale_factor=factor)
                ir_w, ir_h = round(ir_width * factor), round(ir_height * factor)
                ir_key = (identifier, ir_w, ir_h)
                if ir_key not in camera_cache:
                    camera_cache[ir_key] = len(cameras)
                    cameras.append(PerspectiveCamera(shared_settings=self._camera_settings, width=ir_w, height=ir_h,
                        focal_x=intr['fx'] * ir_w / intr['width'], focal_y=intr['fy'] * ir_h / intr['height'],
                        center_x=intr['cx'] * ir_w / intr['width'], center_y=intr['cy'] * ir_h / intr['height']))
                ir_index = camera_cache[ir_key]
                self.thermal_views[global_index] = View(camera=cameras[ir_index], camera_index=ir_index,
                    frame_idx=global_index, global_frame_idx=global_index, c2w=c2w, timestamp=.5)
                data[split].append(view)
        self.point_cloud = read_points(sparse / 'points3D.bin')
        self.bounding_box = self.point_cloud.get_aabb()
        self.intrinsics = intrinsics
        return cameras, data

