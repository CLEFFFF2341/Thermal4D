"""Geometry-guided motion interpolation with a native radiance correction. CPU, no optimization."""
from dataclasses import dataclass
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
from scipy.spatial import cKDTree

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


@dataclass
class Camera:
    pose: np.ndarray
    focal: float
    t: float

    @classmethod
    def from_row(cls, row):
        return cls(np.asarray(row["c2w"], dtype=np.float32), float(row["focal"]), float(row["timestamp"]))


def project(points, cam, center):
    local = (points - cam.pose[:3, 3]) @ cam.pose[:3, :3]
    z = local[:, 2]
    return local[:, :2] * (cam.focal / np.maximum(z, 0.01))[:, None] + center, z


def warp(values, mapping):
    return cv2.remap(values, mapping.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def length(vector):
    return np.hypot(vector[..., 0], vector[..., 1])


@dataclass
class Motion:
    indices: list
    maps: list
    weights: list
    reference: np.ndarray
    confidence: np.ndarray

    def hybrid(self, target_native, source_native):
        transported = sum(weight * warp(source_native[i], m).astype(np.float32)
                          for i, m, weight in zip(self.indices, self.maps, self.weights, strict=True))
        target = target_native.astype(np.float32)
        # Low-frequency source-to-target radiance differences from the native reconstruction.
        correction = cv2.GaussianBlur(target - transported, (0, 0), 2.0).clip(-24, 24)
        fused = target + self.confidence * (self.reference + 0.20 * correction - target)
        return np.rint(fused).clip(0, 255).astype(np.uint8)


class Transport:
    def __init__(self, cameras, colors, cloud):
        self.cameras, self.colors, self.cloud = cameras, colors, cloud
        self.times = np.asarray([cam.t for cam in cameras])
        self.temporal_order = np.argsort(self.times)
        self.step = np.median(np.diff(np.unique(self.times)))
        height, width = colors[0].shape[:2]
        self.center = np.array([(width - 1) / 2, (height - 1) / 2], np.float32)
        self.grid = np.dstack(np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)))
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow.setFinestScale(0)

    def inside(self, xy):
        size = 2 * self.center
        return ((xy >= 0) & (xy <= size)).all(axis=-1)

    def observations(self, query, projected, visible):
        # Search both temporal directions; geometry identifies suitable viewpoints without camera IDs.
        order = self.temporal_order
        sorted_t = self.times[order]
        left = order[:np.searchsorted(sorted_t, query.t - 1e-8, side="left")][-5:]
        right = order[np.searchsorted(sorted_t, query.t + 1e-8, side="right"):][:5]
        ids = np.flatnonzero(visible)
        ids = ids[::max(1, len(ids) // 512)]
        selected = []
        for candidates in (left, right):
            choices = []
            for i in candidates:
                if not len(ids):
                    continue
                xy, z = project(self.cloud[ids], self.cameras[i], self.center)
                valid = (z > 0.2) & self.inside(xy)
                if valid.mean() < .25:
                    continue
                shift = float(np.median(length(xy[valid] - projected[ids][valid])))
                dt = abs(self.times[i] - query.t) / self.step
                choices.append((shift + 1.5 * dt, i, shift, dt))
            if choices:
                _, i, shift, dt = min(choices)
                selected.append((i, shift, dt))
        if not selected:
            # The hybrid will use its native output. The reference-only control must still produce an image.
            valid = np.flatnonzero(abs(self.times - query.t) > 1e-8)
            if not len(valid):
                raise ValueError("No train RGB observation exists at a distinct time")
            i = valid[np.argmin(abs(self.times[valid] - query.t))]
            selected = [(i, 1e6, abs(self.times[i] - query.t) / self.step)]
        return selected

    def world_map(self, query, xy, z, visible):
        if visible.sum() < 4:
            depth = np.full(self.grid.shape[:2], 1.0, np.float32)
        else:
            # Interpolate inverse depth from calibrated training-only SfM supports.
            samples = self.grid[::4, ::4]
            d, idx = cKDTree(xy[visible]).query(samples, k=4, workers=1)
            w = 1 / (d + 2)**2
            inv_z = (w / z[visible][idx]).sum(axis=-1) / w.sum(axis=-1)
            y, x = self.grid.shape[:2]
            coordinates = self.grid / 4
            depth = 1 / warp(inv_z.astype(np.float32), coordinates).reshape(y, x)
        rays = np.dstack(((self.grid - self.center) / query.focal, np.ones_like(depth)))
        return (rays * depth[..., None]) @ query.pose[:3, :3].T + query.pose[:3, 3]

    def forward(self, query):
        h, w = self.grid.shape[:2]
        xy, z = project(self.cloud, query, self.center)
        visible = (z > .2) & self.inside(xy)
        chosen = self.observations(query, xy, visible)
        world = self.world_map(query, xy, z, visible).reshape(-1, 3)
        maps, aligned, view_conf = [], [], []
        indices = [item[0] for item in chosen]
        for i, shift, dt in chosen:
            uv, source_z = project(world, self.cameras[i], self.center)
            mapping = uv.reshape(h, w, 2)
            maps.append(mapping)
            aligned.append(warp(self.colors[i], mapping))
            view_conf.append(self.inside(mapping) * (source_z.reshape(h, w) > .2)
                             / (1 + (shift / 15)**2) / (1 + (max(dt - 1, 0) / 3)**2))
        if len(indices) == 1:
            return Motion(indices, maps, [np.float32(1)], aligned[0].astype(np.float32),
                          (.8 * view_conf[0])[..., None].astype(np.float32))
        u = (query.t - self.times[indices[0]]) / (self.times[indices[1]] - self.times[indices[0]])
        gray = [cv2.cvtColor(value, cv2.COLOR_RGB2GRAY) for value in aligned]
        ab = self.flow.calc(gray[0], gray[1], None)
        ba = self.flow.calc(gray[1], gray[0], None)
        flows, elapsed = (ab, ba), (u, 1 - u)
        sample_maps, reliability, sample_rgb = [], [], []
        for k in range(2):
            # Invert the interpolated flow by fixed-point iteration on the destination grid.
            at = self.grid
            for _ in range(3):
                at = self.grid - elapsed[k] * warp(flows[k], at)
            motion = warp(flows[k], at)
            end = at + motion
            closure = length(motion + warp(flows[1 - k], end))
            visibility = self.inside(at) & self.inside(end)
            quality = visibility * warp(view_conf[k].astype(np.float32), at) / (1 + (closure / 2.5)**2)
            reliability.append(quality)
            mapping = warp(maps[k], at)
            sample_maps.append(mapping)
            sample_rgb.append(warp(self.colors[indices[k]], mapping).astype(np.float32))
        raw = [(1 - u) * reliability[0], u * reliability[1]]
        total = raw[0] + raw[1]
        w0 = np.divide(raw[0], total, out=np.full_like(total, 1 - u), where=total > 1e-6)[..., None]
        ref = w0 * sample_rgb[0] + (1 - w0) * sample_rgb[1]
        disagreement = np.abs(sample_rgb[0] - sample_rgb[1]).mean(axis=-1)
        confidence = np.clip(total, 0, 1) / (1 + (disagreement / 32)**2)
        return Motion(indices, sample_maps, [w0, 1 - w0], ref, confidence[..., None].astype(np.float32))
