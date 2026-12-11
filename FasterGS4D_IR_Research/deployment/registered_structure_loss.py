"""Image-space, RGB-channel-preserving loss for registered training orientations."""
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
if os.name == "nt":
    _dll = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

GROUPS = ("candidate", "raw_ir", "wrongtime", "rgb_orientation", "isotropic", "rgb_pixel")
ARMS = GROUPS
EPS = np.float32((2 / 255) ** 2)
REC709 = np.array([.2126, .7152, .0722], dtype=np.float32)
X0, X1, Y0, Y1 = 64, 256, 40, 200


def _sensor(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError("Expected a native three-channel RGB image")
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255
    if (image.dtype != np.float32 or not np.isfinite(image).all()
            or image.min() < 0 or image.max() > 1):
        raise ValueError("Expected uint8 codes or normalized float32 RGB")
    return image


def _orientation(image):
    smooth = cv2.GaussianBlur(image, (13, 13), sigmaX=2, sigmaY=2, borderType=cv2.BORDER_REFLECT_101)
    deriv = dict(ksize=3, scale=1/8, borderType=cv2.BORDER_REFLECT_101)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, **deriv)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, **deriv)
    xx = np.mean(gx*gx, axis=2)
    yy = np.mean(gy*gy, axis=2)
    xy = np.mean(gx*gy, axis=2)
    denom = xx + yy + EPS
    return ((xx + .5*EPS)/denom, xy/denom, (yy + .5*EPS)/denom)


def _offset(pair):
    if len(pair) != 2 or any(isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)) for q in pair):
        raise ValueError("Thermal displacements must be integer (dx, dy) source pixels")
    return tuple(map(int, pair))


def make_metrics(rgb, paired_ir, wrong_ir, correct_offset, wrong_offset):
    """Return weighted (xx,xy,yy) fields at upper-left forward-difference origins; None for RGB pixels."""
    rgb, paired_ir, wrong_ir = map(_sensor, (rgb, paired_ir, wrong_ir))
    if rgb.shape != paired_ir.shape or rgb.shape != wrong_ir.shape:
        raise ValueError("RGB and both thermal sensor images must have the same shape")
    offsets = [_offset(correct_offset), _offset(wrong_offset)]
    h, w = rgb.shape[:2]
    xstop, ystop = min(X1-1, w-1), min(Y1-1, h-1)
    # Three endpoints must all have valid raw coordinates inside the fixed half-open window.
    ys, xs = slice(Y0, ystop), slice(X0, xstop)
    luma = np.einsum("hwc,c->hw", rgb, REC709)
    max_luma = np.maximum(np.maximum(luma[:-1, :-1], luma[:-1, 1:]), luma[1:, :-1])
    weight = np.clip(1 - max_luma[ys, xs]/np.float32(.2), 0, 1)

    def weighted(fields, offset):
        dx, dy = offset
        out = tuple(np.zeros((h-1, w-1), np.float32) for _ in range(3))
        if not weight.size:
            return out
        if min(X0+dx, Y0+dy) < 0 or xstop+dx > w or ystop+dy > h:
            raise ValueError("Displaced sensor sample lies outside its native image")
        for target, native in zip(out, fields, strict=True):
            target[ys, xs] = weight * native[Y0+dy:ystop+dy, X0+dx:xstop+dx]
        return out

    paired = _orientation(paired_ir)
    isotropic = tuple(np.zeros((h-1, w-1), np.float32) for _ in range(3))
    isotropic[0][ys, xs] = isotropic[2][ys, xs] = .5*weight
    return dict(candidate=weighted(paired, offsets[0]), raw_ir=weighted(paired, (0, 0)),
                wrongtime=weighted(_orientation(wrong_ir), offsets[1]),
                rgb_orientation=weighted(_orientation(rgb), (0, 0)), isotropic=isotropic, rgb_pixel=None)


def _residual(r):
    if not isinstance(r,np.ndarray) or r.ndim != 3 or r.shape[-1] != 3 or r.dtype not in (np.float32,np.float64):
        raise ValueError("Expected a float32 or float64 [H,W,3] RGB residual")
    return r


def _metric(metric, shape):
    if len(metric) != 3 or any(m.shape != shape or m.dtype != np.float32 for m in metric):
        raise ValueError("Expected three float32 metric components of shape [H-1,W-1]")
    return tuple(m[...,None] for m in metric)


def _forward(r):
    base = r[:-1, :-1]
    return r[:-1, 1:] - base, r[1:, :-1] - base


def _add_adjoint(out, x, y):
    out[:-1, :-1] -= x + y
    out[:-1, 1:] += x
    out[1:, :-1] += y


def normal_residual(residual, metric):
    """Apply I + 2 Dᵀ Q D, half the derivative of the quadratic RGB residual objective."""
    r = _residual(residual)
    out = r.copy(order="C")
    if metric is not None:
        xx, xy, yy = _metric(metric, (r.shape[0]-1,r.shape[1]-1))
        dx, dy = _forward(r)
        _add_adjoint(out, 2*(xx*dx + xy*dy), 2*(xy*dx + yy*dy))
    return out


def objective_terms(residual, metric):
    """Return (pixel SSE, twice the weighted directional energy) accumulated in float64."""
    r = _residual(residual).astype(np.float64, copy=False)
    pixel = np.einsum("hwc,hwc->",r,r,dtype=np.float64)
    if metric is None:
        return float(pixel), 0.
    xx, xy, yy = _metric(metric, (r.shape[0]-1,r.shape[1]-1))
    dx, dy = _forward(r)
    energy = np.sum(dx*(xx*dx+xy*dy) + dy*(xy*dx+yy*dy), dtype=np.float64)
    return float(pixel), float(2*energy)


def objective(residual, metric):
    pixel, direction = objective_terms(residual, metric)
    return pixel + direction
